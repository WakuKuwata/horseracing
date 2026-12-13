"""forward-v1: 精算(主 B)・予測の採点(主 A)・報告・再現の検査。

  training/.venv/bin/python scripts/roi_loop/forward/settle.py settle 2026-12-19   # 公式払戻が DB に入った後
  training/.venv/bin/python scripts/roi_loop/forward/settle.py report              # 毎週(記述)・チェックポイントの判定
  training/.venv/bin/python scripts/roi_loop/forward/settle.py verify 2026-12-19   # 朝の f と判断を作り直して一致を確認

結果は本番 DB(`horseracing`)を読むだけ: 出走状況・確定単勝オッズ(race_horses)・公式単勝払戻(official_win_payouts)。
主 A(forward-v1.json の A_detail と追補 1):
- 対象 = 朝に f̄ を固定したレースのうち、確定時点の出走馬が 5 頭以上・全頭に確定オッズ > 0・公式単勝払戻があるもの
  (研究の new_info_study.load と同じ条件)。TYB の有無は問わない。
- q = 1/確定オッズを出走馬で正規化。勝ち馬(払戻のある馬)に 1/勝ち馬数ずつ。
  差 = −Σ y log softmax(log q + f̄) − (−Σ y log softmax(log q + f0))。F0 の入力は研究と同じ列を確定オッズから作る。
- 出走馬に f̄ が無い(朝の KYI に無い)レースは除外して件数を報告。
主 B: 判断で買った馬ごとに、払戻が DB に入ったレースだけ精算。その馬が取消・除外なら返還(分子・分母から外す)。
  公式払戻をそのまま使う(同着も払戻どおり)。中止・失格は払戻 0。払戻がまだ無いレースは未精算のまま。
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import daily as D  # noqa: E402

J = D.J
DSN = "postgresql://aiuma:aiuma@localhost:15432/horseracing"
BOOT = 2000
CHECK_A = 1500
CHECK_B = (1500, 3000, 4500)


def results(day: dt.date) -> tuple[pd.DataFrame, pd.DataFrame]:
    import psycopg

    with psycopg.connect(DSN) as con, con.cursor() as cur:
        cur.execute("""select rh.race_id, rh.horse_number, rh.entry_status, rh.odds::float8, r.distance, r.track_type
                       from race_horses rh join races r using (race_id) where r.race_date = %s""", (day,))
        horses = pd.DataFrame(cur.fetchall(), columns=["race_id", "horse_number", "entry_status", "odds", "distance", "track_type"])
        cur.execute("""select o.race_id, o.horse_number, o.payout_yen::float8 from official_win_payouts o
                       join races r using (race_id) where r.race_date = %s""", (day,))
        pay = pd.DataFrame(cur.fetchall(), columns=["race_id", "horse_number", "payout_yen"])
    return horses, pay


def f0_matrix(h: pd.DataFrame, man: dict) -> pd.DataFrame:
    """研究の load() と同じ F0 の列(確定オッズから)。h は 1 レース分の出走馬を馬番順に。"""
    x = h.copy()
    inv = 1 / x.odds  # 研究と同じ groupby の合計(計算順で最後の桁が変わるため)
    x["q"] = inv / inv.groupby(x.race_id).transform("sum")
    x["log_q"] = np.log(x.q)
    x["q_rank"] = x.groupby("race_id").q.rank(ascending=False, method="first")
    x["field_n"] = x.groupby("race_id").race_id.transform("size")
    x["q_rel_max"] = x.q / x.groupby("race_id").q.transform("max")
    x["distance"] = x.distance.astype(float)
    return D.model_matrix(x, "f0", man)


def nll(z: np.ndarray, y: np.ndarray) -> float:
    z = z - z.max()
    logp = z - np.log(np.exp(z).sum())
    return float(-(y * logp).sum())


def settle(day: dt.date, *, out_root: Path = D.OUT, horses=None, pay=None) -> dict:
    man = D.manifest()
    root = out_root / day.isoformat()
    f = pd.read_parquet(root / "f.parquet")
    decisions = {json.loads(l)["race_id"]: json.loads(l) for l in (root / "decisions.jsonl").read_text().splitlines() if l.strip()} \
        if (root / "decisions.jsonl").exists() else {}
    if horses is None:
        horses, pay = results(day)
    path = root / "settle.jsonl"
    done = {json.loads(l)["race_id"] for l in path.read_text().splitlines() if l.strip()} if path.exists() else set()
    f0_model = [m for n, m in man["models"].items() if m["arm"] == "f0"]
    J.require(len(f0_model) == 1, "F0_MODEL")
    new = []
    for race_id in sorted(f.race_id.unique()):
        if race_id in done:
            continue
        hr, pr = horses[horses.race_id == race_id], pay[pay.race_id == race_id]
        if pr.empty:
            continue  # 払戻がまだ無い(または中止・不成立)= 未精算。後日もう一度呼ぶ
        row = {"race_id": race_id, "date": day.isoformat(), "version": man["version"]}
        # 主 A
        st = hr[hr.entry_status == "started"].sort_values("horse_number").reset_index(drop=True)
        fr = f[f.race_id == race_id].set_index("horse_number").f_main
        a = {"status": "OK"}
        if len(st) < 5 or not (st.odds > 0).all():
            a["status"] = "FIELD_OR_ODDS"
        elif not set(st.horse_number) <= set(fr.index.astype(int)):
            a["status"] = "STARTER_WITHOUT_F"
        else:
            y = st.horse_number.isin(pr.payout_yen.gt(0).pipe(lambda m: pr[m].horse_number)).astype(float).to_numpy()
            if y.sum() == 0:
                a["status"] = "NO_WINNER"
            else:
                y = y / y.sum()
                inv = 1 / st.odds.to_numpy(float)
                logq = np.log(inv / inv.sum())
                fbar = fr.loc[st.horse_number].to_numpy(float)
                f0 = D.raw_scores(f0_matrix(st, man), "f0", man).iloc[:, 0].to_numpy()
                a.update(nll_main=nll(logq + fbar, y), nll_f0=nll(logq + f0, y), nll_market=nll(logq, y),
                         n_starters=len(st), n_winners=int((y > 0).sum()))
        row["A"] = a
        # 主 B・副
        d = decisions.get(race_id)
        if d and d.get("status") == "OK":
            status = hr.set_index("horse_number").entry_status
            payout = pr.set_index("horse_number").payout_yen
            for arm in ("main", "sub"):
                bets = []
                for n in d[f"bets_{arm}"]:
                    s = status.get(n)
                    if s in ("cancelled", "excluded"):
                        bets.append({"horse_number": n, "refund": True})
                    else:
                        bets.append({"horse_number": n, "refund": False, "payout_yen": float(payout.get(n, 0.0))})
                row[f"B_{arm}"] = bets
        else:
            row["B_status"] = d.get("status") if d else "NOT_DECIDED"
        new.append(row)
    with open(path, "a") as fh:
        for r in new:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    return {"date": day.isoformat(), "settled_new": len(new), "settle_sha256": D.sha(path) if path.exists() else None,
            "unsettled": int(f.race_id.nunique() - len(done) - len(new))}


# ---------- 報告と判定 ----------
def _boot(values: pd.Series, days: pd.Series, stat="mean", seed=11):
    t = pd.DataFrame({"v": values.to_numpy(float), "n": 1.0, "d": days.to_numpy()}).groupby("d")[["v", "n"]].sum().to_numpy()
    w = np.random.default_rng(seed).multinomial(len(t), np.full(len(t), 1 / len(t)), BOOT)
    s, c = (w @ t).T
    return s / c


def load_all(out_root: Path = D.OUT) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    a_rows, b_rows, dec_rows = [], [], []
    for day_dir in sorted(p for p in out_root.iterdir() if p.is_dir() and p.name[:2] == "20"):
        sp, dp = day_dir / "settle.jsonl", day_dir / "decisions.jsonl"
        if dp.exists():
            dec_rows += [json.loads(l) for l in dp.read_text().splitlines() if l.strip()]
        if not sp.exists():
            continue
        for r in (json.loads(l) for l in sp.read_text().splitlines() if l.strip()):
            a_rows.append({"race_id": r["race_id"], "date": r["date"], **r["A"]})
            for arm in ("main", "sub"):
                for b in r.get(f"B_{arm}", []):
                    b_rows.append({"race_id": r["race_id"], "date": r["date"], "arm": arm, **b})
    return pd.DataFrame(a_rows), pd.DataFrame(b_rows), pd.DataFrame(dec_rows)


def report(out_root: Path = D.OUT) -> dict:
    A, B, dec = load_all(out_root)
    rep = {"version": "forward-v1", "generated_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")}
    if len(A):
        ok = A[A.status == "OK"].sort_values(["date", "race_id"])
        diff = ok.nll_main - ok.nll_f0
        boot = _boot(diff, ok.date)
        rep["A"] = {"races": len(ok), "excluded": A[A.status != "OK"].status.value_counts().to_dict(),
                    "diff_vs_f0": float(diff.mean()) if len(ok) else None,
                    "ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))] if len(ok) else None,
                    "diff_vs_market": float((ok.nll_main - ok.nll_market).mean()) if len(ok) else None,
                    "checkpoint": CHECK_A}
        if len(ok) >= CHECK_A:
            day_at = ok.date.iloc[CHECK_A - 1]
            cp = ok[ok.date <= day_at]
            d = cp.nll_main - cp.nll_f0
            b = _boot(d, cp.date)
            hi = float(np.quantile(b, .975))
            rep["A"]["verdict"] = "PASS" if hi < 0 else ("STOP" if d.mean() > -0.002 else "INCONCLUSIVE")
            rep["A"]["verdict_basis"] = {"through": day_at, "races": len(cp), "diff": float(d.mean()), "ci_hi": hi}
    for arm in ("main", "sub"):
        if B.empty or (B.arm == arm).sum() == 0:
            continue
        b = B[(B.arm == arm) & ~B.refund].sort_values(["date", "race_id"]).reset_index(drop=True)
        ret = b.payout_yen / 100.0
        boot = _boot(ret, b.date)
        r = {"bets": len(b), "refunds": int(((B.arm == arm) & B.refund).sum()), "roi": float(ret.mean()),
             "ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))], "hits": int((ret > 0).sum()),
             "roi_ex_top10": float(ret.sort_values().iloc[:-10].sum() / len(b)) if len(b) > 10 else None,
             "by_month": b.assign(m=b.date.str[:7], r=ret).groupby("m").r.agg(["size", "mean"]).round(4).to_dict("index")}
        for cp in CHECK_B:
            if len(b) >= cp:
                day_at = b.date.iloc[cp - 1]
                sub = b[b.date <= day_at]
                sret = sub.payout_yen / 100.0
                sb = _boot(sret, sub.date)
                r[f"checkpoint_{cp}"] = {"through": day_at, "bets": len(sub), "roi": float(sret.mean()),
                                         "ci_hi": float(np.quantile(sb, .975)),
                                         "futility_stop": bool(np.quantile(sb, .975) < 1.0)}
                if cp == CHECK_B[-1] and arm == "main":
                    null = _boot(sret - sret.mean() + 1.0, sub.date, seed=12)
                    p = float((null >= sret.mean()).mean())
                    ex = float(sret.sort_values().iloc[:-10].sum() / len(sret))
                    a_pass = rep.get("A", {}).get("verdict") == "PASS"
                    r["efficacy"] = {"p_one_sided": p, "roi_ex_top10": ex, "A_passed": a_pass,
                                     "verdict": "ADOPT" if (a_pass and p < 0.05 and ex > 1.0) else "NOT_SHOWN"}
        rep[f"B_{arm}"] = r
    if len(dec):
        rep["decisions"] = {"races": len(dec), "decided": int((dec.status == "OK").sum()),
                            "excluded": dec[dec.status != "OK"].status.value_counts().to_dict()}
    rep["note"] = "副(B_sub)は判定に使わない探索的な並走。主と同じ表に必ず並べる(forward-v1.json sub_reporting)"
    (out_root / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    return rep


# ---------- 再現の検査 ----------
def verify(day: dt.date, *, out_root: Path = D.OUT) -> dict:
    """朝の f を同じ入力から作り直して全馬一致、判断を同じ保存庫から作り直して全レース一致を確認する。"""
    import shutil
    import tempfile

    import decide as X

    root = out_root / day.isoformat()
    rec = [json.loads(l) for l in (out_root / "freeze.jsonl").read_text().splitlines() if l.strip()]
    rec = [r for r in rec if r["date"] == day.isoformat()][0]
    tmp = Path(tempfile.mkdtemp(prefix="forward-verify-"))
    try:
        again = D.build(day, out_root=tmp)
        same_inputs = {k: again["inputs"][k]["sha256"] == rec["inputs"][k]["sha256"] for k in ("KYI", "BAC", "UKC")}
        same_sed = [x["sha256"] for x in again["inputs"]["SED"]] == [x["sha256"] for x in rec["inputs"]["SED"]]
        a, b = pd.read_parquet(root / "f.parquet"), pd.read_parquet(tmp / day.isoformat() / "f.parquet")
        f_equal = a.equals(b)
        # 当日に判断を呼んだ時刻(tyb_seen.jsonl の at)を同じ順に再生する=発走時刻の変更や後着の版も当日どおり
        seen = root / "tyb_seen.jsonl"
        times = [dt.datetime.fromisoformat(json.loads(l)["at"]) for l in seen.read_text().splitlines() if l.strip()] \
            if seen.exists() else [dt.datetime.combine(day + dt.timedelta(days=1), dt.time(), tzinfo=X.JST)]
        for at in times:
            X.decide(day, out_root=tmp, now=at)
        def rows(p):
            return {json.loads(l)["race_id"]: {k: v for k, v in json.loads(l).items()}
                    for l in p.read_text().splitlines() if l.strip()} if p.exists() else {}
        old, new = rows(root / "decisions.jsonl"), rows(tmp / day.isoformat() / "decisions.jsonl")
        mismatch = sorted(r for r in old if old[r] != new.get(r))
        return {"date": day.isoformat(), "inputs_same": same_inputs, "sed_same": same_sed, "f_bit_equal": f_equal,
                "decisions_checked": len(old), "decisions_mismatch": mismatch}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "settle":
        print(json.dumps(settle(dt.date.fromisoformat(sys.argv[2])), ensure_ascii=False, indent=1))
    elif cmd == "report":
        print(json.dumps(report(), ensure_ascii=False, indent=1, default=str))
    elif cmd == "verify":
        print(json.dumps(verify(dt.date.fromisoformat(sys.argv[2])), ensure_ascii=False, indent=1))
