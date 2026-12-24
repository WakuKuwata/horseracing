"""limited-v1 の実行(参考表示の判断・停止・精算)。お金は動かさない。本番 DB は読むだけ。

  training/.venv/bin/python scripts/roi_loop/limited/run.py cycle [--now ISO]   # launchd から 1 分ごと
  training/.venv/bin/python scripts/roi_loop/limited/run.py morning 2026-12-19
  training/.venv/bin/python scripts/roi_loop/limited/run.py settle 2026-12-19

spec: specs/207-limited-display/spec.md。forward-v1 とはプロセス・ロック・出力・状態を分ける(読むのは TYB の保存だけ)。
- 朝: 主の列(1999 年からの履歴)と、各馬の直前 5 走の体重平均を作り、golden を再計算して固定する。
- 日中: TYB の版を受領順に見て、レースごとに最初の適格版で 1 回だけ判断して公開する(発走 3 分前まで待たない)。
- 夜: 公式単勝払戻で精算し、仮想記録(監視用)を更新する。前向きの結果では表示を止めない・変えない
  (採否・継続は過去データだけで決める。利用者が 2026-12-11〜13 に 3 回明言)。
公開の前に、lock.json の期待 sha と現物を照合する。1 つでも違えば判断を書かず、状態を停止にする。
入力の整合: 当日の UKC(性別の出どころ)が KYI の出走馬を 1 頭でも欠けば、朝の特徴を作らず状態を停止にする
(2026-12-14 追加。欠けると性別が「不明」として黙って点数が出るため。普段は欠け 0 頭)。
予測年: その日の年の束(years.py)を使う。束が登録されていない年は朝を作らず停止(NO_MODEL_FOR_YEAR)。前の年のモデルで
代わりに出さない。精算は年に関係なく続ける(2026-12-14 追加)。
"""
from __future__ import annotations

import datetime as dt
import fcntl
import hashlib
import io
import json
import os
import sys
import traceback
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import entry as EN  # noqa: E402
import reading as RD  # noqa: E402
import flow as FL  # noqa: E402
import live as L  # noqa: E402
import more as MR  # noqa: E402
import years as Y  # noqa: E402

D, J = L.D, L.J
import decide as DC  # noqa: E402  (forward の版の読み取りと選び方を読み出しだけ使う)

ROOT = L.ROOT
OUT = ROOT / "artifacts/roi_loop/limited"
LOCK = HERE / "lock.json"
JST = dt.timezone(dt.timedelta(hours=9))
LEAD = DC.LEAD
MIN_FIELD = 5
STAKE = 100
RECORD_FROM = dt.date(2026, 12, 19)  # 仮想記録の開始日(lock に書く値が正)


def now_jst() -> dt.datetime:
    return dt.datetime.now(JST)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def _write_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True))
    os.replace(tmp, path)


class _Lock:
    """cycle・morning・settle が共有する排他ロック(二重起動しない)。取れなければ BlockingIOError。"""

    def __init__(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        self.f = (out / "run.lock").open("w")

    def __enter__(self):
        fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


# ---------- 整合 ----------
def integrity(lock_path: Path = LOCK) -> list[str]:
    """lock の期待 sha と現物の照合。違う項目の名前を返す(空なら合格)。"""
    if not lock_path.exists():
        return ["LOCK_MISSING"]
    try:
        lock = json.loads(lock_path.read_text())
        files = dict(lock["files"])
    except (ValueError, KeyError, TypeError):
        return ["LOCK_INVALID"]
    bad = []
    for rel, want in files.items():
        p = ROOT / rel
        if not p.exists() or sha(p) != want:
            bad.append(f"SHA:{rel}")
    return bad


# ---------- TYB の版(体重は正しく読む) ----------
def read_version(v: dict, day: dt.date) -> pd.DataFrame:
    """forward の read_version(単勝オッズ・取消・時刻)に、体重・増減を位置 89〜94 から正しく読んで足す。"""
    from horseracing_scrape.jrdb.decode import split_records
    from horseracing_scrape.jrdb.ids import race_id_from_key
    t = DC.read_version(v, day).drop(columns=["tyb_weight", "tyb_weight_diff"])
    raw = Path(v["raw_path"]).read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        body = z.read([n for n in z.namelist() if n.upper().startswith("TYB")][0])
    recs, _rej, _ = split_records(body, DC.RECORD_TYB)
    w = []
    for _l, _r, d in recs:
        rid = race_id_from_key(d[:8].decode("ascii"), file_year=day.year)
        if rid is None:
            continue
        wt, wd = L.tyb_weights(d)
        w.append((rid, J.number(d, 9, 2), wt, wd))
    wdf = pd.DataFrame(w, columns=["race_id", "horse_number", "weight", "weight_diff"])
    return t.merge(wdf, on=["race_id", "horse_number"], how="left", validate="one_to_one")


# ---------- 入力の整合 ----------
def ukc_gap(day: dt.date) -> dict | None:
    """当日の KYI の出走馬のうち、当日の UKC に無い頭数。KYI・UKC のどちらかが未着なら None(待つ)。"""
    paths = {k: D.day_file(k, day) for k in ("KYI", "UKC")}
    if not all(paths.values()):
        return None
    kyi = set(D.read_kyi_day(paths["KYI"], day).horse_id.dropna())
    ukc = set(D.read_ukc_rows(paths["UKC"], day).horse_id.dropna())
    return {"kyi": len(kyi), "missing": len(kyi - ukc), "kyi_path": str(paths["KYI"]), "ukc_path": str(paths["UKC"]),
            "kyi_sha256": sha(paths["KYI"]), "ukc_sha256": sha(paths["UKC"])}


def input_reasons(day: dt.date, root: Path) -> list[str]:
    """朝の特徴を作る前の入力検査。凍結済み(morning.json あり)の日は再検査しない。"""
    if (root / "morning.json").exists():
        return []
    g = ukc_gap(day)
    if g is None:
        return []
    if g["kyi"] == 0:
        return ["INPUT_KYI_EMPTY"]
    if g["missing"]:
        return [f"INPUT_UKC_INCOMPLETE:{g['missing']}/{g['kyi']}"]
    return []


# ---------- 朝 ----------
def _bundle(day: dt.date) -> Y.Bundle:
    b = Y.for_year(day.year)
    J.require(b is not None, f"NO_MODEL_FOR_YEAR:{day.year}")
    return b


def morning(day: dt.date, out: Path = OUT) -> dict:
    b = _bundle(day)
    man = L.manifest(b)
    J.require(day.year == man["predict_year"], f"PREDICT_YEAR_MISMATCH:{man['predict_year']}")
    root = out / day.isoformat()
    J.require(not (root / "morning.json").exists(), "MORNING_ALREADY_FROZEN")  # 判断済みの日を上書きしない
    root.mkdir(parents=True, exist_ok=True)
    gap = ukc_gap(day)
    J.require(gap is not None and gap["kyi"] > 0, "INPUT_KYI_OR_UKC_MISSING")
    J.require(gap["missing"] == 0, f"INPUT_UKC_INCOMPLETE:{gap['missing']}/{gap['kyi']}")
    feats = L.main_features(day, b=b)
    flow = {}
    if "flow" in man:  # 過去走の流れの 18 列を使う年の束(specs/233)
        feats, flow["flow"] = FL.attach(feats, day, b, man["flow"])
    if "more" in man:  # 調教分析の 16 列と、文章の分(specs/234)
        feats, flow["more"] = MR.attach(feats, day, b, man["more"])
    if "entry" in man:  # 出走条件と実績の 45 列(specs/239)
        feats, flow["entry"] = EN.attach(feats, day, b, man["entry"])
    if "reading" in man:  # 過去走 8 走を 1 走ずつ読む点数(specs/240)
        feats, flow["reading"] = RD.attach(feats, day, b, man["reading"])
    J.require(ukc_gap(day) == gap, "INPUT_CHANGED_DURING_MORNING")  # 検査と特徴の生成が同じ版を読んだこと
    J.require(len(feats) > 0 and feats.sex.notna().all(), f"INPUT_SEX_MISSING:{int(feats.sex.isna().sum())}")
    hist, info = L.history_for(day, b=b)
    hist = hist[hist.race_date < pd.Timestamp(day)]
    hist = hist[hist.horse_id.isin(feats.horse_id)].sort_values(["horse_id", "race_date", "race_id"])
    prior5 = hist.groupby("horse_id").tail(5).groupby("horse_id").weight.mean().rename("prior5").reset_index()
    # golden: 凍結時の入力で raw score が再現すること
    gx = pd.read_parquet(b.out / "golden_x.parquet")
    gold = pd.read_parquet(b.out / "golden_raw_scores.parquet")
    r = L.raw_scores(gx.set_index(["race_id", "horse_id"]), man, b)
    J.require(np.array_equal(r.to_numpy(), gold[[f"raw_{s}" for s in range(1, 6)]].to_numpy()), "GOLDEN_MISMATCH")
    feats.to_parquet(root / "features.parquet", index=False)
    prior5.to_parquet(root / "prior5.parquet", index=False)
    row = {"date": day.isoformat(), "at": now_jst().isoformat(timespec="seconds"),
           "features_sha256": sha(root / "features.parquet"), "prior5_sha256": sha(root / "prior5.parquet"),
           "horses": int(len(feats)), "history": info, "manifest_sha256": sha(b.manifest),
           "predict_year": b.year, "inputs": {k: gap[k] for k in ("kyi_path", "kyi_sha256", "ukc_path", "ukc_sha256", "kyi")}, **flow}
    _write_atomic(root / "morning.json", row)
    return row


def _morning_ok(root: Path, b: Y.Bundle) -> bool:
    m = root / "morning.json"
    if not m.exists():
        return False
    r = json.loads(m.read_text())
    return (sha(root / "features.parquet") == r["features_sha256"] and sha(root / "prior5.parquet") == r["prior5_sha256"]
            and r["manifest_sha256"] == sha(b.manifest))


# ---------- 判断 ----------
def decide(day: dt.date, now: dt.datetime, out: Path = OUT, store: Path = DC.STORE, own: Path | None = DC.OWN,
           clock=None) -> list[dict]:
    """now: 見てよい版の上限(受領時刻)。公開時刻は書き込んだ直後の時計(clock)で測り、発走前かどうかを決める。"""
    clock = clock or now_jst
    b = _bundle(day)
    man = L.manifest(b)
    J.require(day.year == man["predict_year"], f"PREDICT_YEAR_MISMATCH:{man['predict_year']}")
    root = out / day.isoformat()
    J.require(_morning_ok(root, b), "MORNING_NOT_FROZEN_OR_CHANGED")
    feats = pd.read_parquet(root / "features.parquet")
    prior5 = pd.read_parquet(root / "prior5.parquet").set_index("horse_id").prior5
    path = root / "decisions.jsonl"
    done = {r["race_id"] for r in _rows(path)}
    versions = [v for v in DC.tyb_versions(day, store, own) if v["acquired_at"] <= now]
    versions = [(v, read_version(v, day)) for v in versions]
    new = []
    for race_id in sorted(feats.race_id.unique()):
        if race_id in done:
            continue
        fr = feats[feats.race_id == race_id]
        roster = set(fr.horse_number.astype(int))
        v, live, why = DC.pick(versions, race_id, roster)
        if v is None:
            post = DC._latest_post(versions, race_id, fr.post_min.dropna() if "post_min" in fr else pd.Series(dtype=float))
            if post is not None and now >= DC._at(day, post) - dt.timedelta(minutes=LEAD[0]):
                r = {"race_id": race_id, "date": day.isoformat(), "version": man["version"], "status": why,
                     "decided_at": now.isoformat(timespec="seconds")}
                _append(path, r)
                new.append(r)
            continue  # まだ適格版が来うる
        post_at = DC._at(day, float(live.post_min.iloc[0]))
        row = {"race_id": race_id, "date": day.isoformat(), "version": man["version"],
               "tyb_receipt_sha": v["receipt_sha"], "tyb_raw_sha256": v["raw_sha256"],
               "tyb_acquired_at": v["acquired_at"].isoformat(timespec="seconds"),
               "decided_at": now.isoformat(timespec="seconds"), "post_at": post_at.isoformat(timespec="minutes")}
        if len(live) < MIN_FIELD:
            row["status"] = "FIELD_UNDER_5"
            _append(path, row)
            new.append(row)
            continue
        live = live.sort_values("horse_number")
        nums = live.horse_number.astype(int).to_numpy()
        ff = fr.set_index("horse_number").loc[nums].reset_index()
        tgt = ff[["race_id", "horse_id"]].assign(weight=live.weight.to_numpy(float), weight_diff=live.weight_diff.to_numpy(float))
        w = tgt.weight.where(tgt.weight.between(300, 700))
        wc = tgt[["race_id", "horse_id"]].assign(weight=w.to_numpy(float), weight_diff=tgt.weight_diff.to_numpy(float),
                                                 w_dev5=(w - tgt.horse_id.map(prior5)).to_numpy(float),
                                                 w_rate=(tgt.weight_diff / (w - tgt.weight_diff)).to_numpy(float))
        x = L.matrix(ff, wc, man)
        f = L.raw_scores(x, man, b).mean(axis=1).to_numpy() + MR.add(ff, man) + RD.add(ff, man)
        odds = live.odds.to_numpy(float)
        inv = pd.Series(1.0 / odds)
        logq = np.log((inv / inv.groupby(np.zeros(len(inv))).transform("sum")).to_numpy())
        p = DC.softmax(logq + f)
        ev = p * odds
        row.update({"status": "OK", "horses": [int(n) for n in nums], "odds": [float(o) for o in odds],
                    "p": [float(q) for q in p], "ev": [float(e) for e in ev],
                    "candidates": [int(n) for n, e in zip(nums, ev) if e > 1.0],
                    "weight_missing": int(np.isnan(wc.weight).sum())})
        _append(path, row)  # 判断の行(fsync 済み)
        published_at = clock()
        pub = {"race_id": race_id, "date": day.isoformat(), "version": man["version"], "status": "PUBLISHED",
               "published_at": published_at.isoformat(timespec="seconds"),
               "published_before_post": bool(published_at < post_at)}
        _append(path, pub)  # 公開の印は書き込み後の時計で。発走後なら記録にも表示にも入れない
        new.append({**row, **pub, "status": "OK"})
    return new


def decisions(path: Path) -> list[dict]:
    """判断の行に公開の印をつけて返す(印の無い判断は発走前公開と扱わない)。"""
    rows = _rows(path)
    pub = {r["race_id"]: r for r in rows if r.get("status") == "PUBLISHED"}
    out = []
    for r in rows:
        if r.get("status") == "PUBLISHED":
            continue
        p = pub.get(r["race_id"], {})
        out.append({**r, "published_at": p.get("published_at"), "published_before_post": bool(p.get("published_before_post"))})
    return out


# ---------- 精算と停止 ----------
def settle(day: dt.date, out: Path = OUT) -> list[dict]:
    import settle as ST  # forward の DB 読み取り(results)だけを使う。採否の report は使わない
    root = out / day.isoformat()
    done = {r["race_id"] for r in _rows(root / "settle.jsonl")}
    horses, pay = ST.results(day)
    new = []
    for r in decisions(root / "decisions.jsonl"):
        if r.get("status") != "OK" or r["race_id"] in done or not r["candidates"]:
            continue
        if r["race_id"] not in set(pay.race_id):
            continue  # 払戻がまだ DB に無い
        hr = horses[horses.race_id == r["race_id"]]
        if hr.horse_number.duplicated().any():
            continue  # DB の行が壊れている間は未精算のまま
        hs = hr.set_index("horse_number").entry_status
        if any(n not in hs.index or hs[n] not in ("started", "cancelled", "excluded") for n in r["candidates"]):
            continue  # 候補馬の行が無い・状態が不明なら未精算のまま(返還にしない)
        pr = pay[pay.race_id == r["race_id"]].set_index("horse_number").payout_yen
        bets = []
        for n in r["candidates"]:
            refund = hs[n] in ("cancelled", "excluded")
            bets.append({"horse": n, "refund": bool(refund), "return": 0.0 if refund else float(pr.get(n, 0.0)) * STAKE / 100})
        row = {"race_id": r["race_id"], "date": day.isoformat(), "bets": bets,
               "counted": bool(r["published_before_post"]), "at": now_jst().isoformat(timespec="seconds")}
        _append(root / "settle.jsonl", row)
        new.append(row)
    return new


def record(out: Path = OUT, since: dt.date = RECORD_FROM) -> dict:
    """仮想記録の累積(監視用)。採否には使わない。発走前に公開した判断だけ数える。"""
    stake = ret = 0.0
    n = hits = pending = 0
    for d in sorted(p for p in out.iterdir() if p.is_dir() and p.name[:2] == "20"):
        day = dt.date.fromisoformat(d.name)
        if day < since:
            continue
        settled = {r["race_id"]: r for r in _rows(d / "settle.jsonl")}
        for r in decisions(d / "decisions.jsonl"):
            if r.get("status") != "OK" or not r.get("published_before_post") or not r["candidates"]:
                continue
            s = settled.get(r["race_id"])
            if s is None:
                pending += len(r["candidates"])
                continue
            for b in s["bets"]:
                if b["refund"]:
                    continue
                n += 1
                stake += STAKE
                ret += b["return"]
                hits += int(b["return"] > 0)
    return {"since": since.isoformat(), "bets": n, "hits": hits, "stake": stake, "return": ret, "pnl": ret - stake,
            "pending": pending, "roi": (ret / stake) if stake else None}


# ---------- 状態 ----------
def state(out: Path, reasons: list[str], rec: dict | None, now: dt.datetime) -> dict:
    """表示の可否は整合だけで決める(理由が 1 つでもあれば display=false)。仮想記録は監視用で、可否に使わない。"""
    if rec is None:
        reasons = reasons + ["RECORD_UNAVAILABLE"]
        rec = {"since": RECORD_FROM.isoformat(), "bets": 0, "hits": 0, "stake": 0.0, "return": 0.0, "pnl": 0.0,
               "pending": 0, "roi": None}
    st = {"version": "limited-v1", "heartbeat": now.isoformat(timespec="seconds"), "integrity": reasons,
          "display": not reasons, "record": rec}
    _write_atomic(out / "state.json", st)
    return st


def _fail_closed(out: Path, now: dt.datetime, why: str) -> None:
    try:
        state(out, [why], None, now)
    except Exception:  # noqa: BLE001  状態すら書けないときは古い状態を消す(API は not_generated で出さない)
        (out / "state.json").unlink(missing_ok=True)


def cycle(now: dt.datetime | None = None, out: Path = OUT) -> dict:
    now = now or now_jst()
    try:
        with _Lock(out):
            return _cycle(now, out)
    except BlockingIOError:
        return {"action": "skip_locked"}
    except Exception as e:  # noqa: BLE001
        _fail_closed(out, now, f"ERROR:{type(e).__name__}")
        _append(out / "run.jsonl", {"at": now.isoformat(timespec="seconds"), "error": traceback.format_exc()[-2000:]})
        return {"error": type(e).__name__}


def _cycle(now: dt.datetime, out: Path) -> dict:
    day = now.date()
    did = {}
    root = out / day.isoformat()
    reasons = integrity()
    if not reasons and Y.for_year(day.year) is None:
        reasons = [f"NO_MODEL_FOR_YEAR:{day.year}"]  # その年の束が無い(前の年のモデルで代わりに出さない)
    if not reasons:
        reasons = input_reasons(day, root)  # 最初の状態を書く前に入力も検査する(表示が一瞬戻らないように)
    rec = record(out)
    # 判断の前に表示の可否を確定する(整合違反なら判断を書かない)
    st = state(out, reasons, rec, now)
    try:
        if st["display"]:
            if not (root / "morning.json").exists() and all(D.day_file(k, day) for k in ("KYI", "BAC", "UKC")) and MR.ready(day, now):
                did["morning"] = morning(day, out)["horses"]
            if (root / "morning.json").exists():
                did["decided"] = len(decide(day, now, out))
        if now.hour >= 21 and now.minute < 5:
            for k in range(14):
                d = day - dt.timedelta(days=k)
                if (out / d.isoformat() / "decisions.jsonl").exists():
                    did["settled"] = did.get("settled", 0) + len(settle(d, out))
    except Exception as e:  # noqa: BLE001
        reasons = reasons + [f"ERROR:{type(e).__name__}:{str(e)[:200]}"]
        _append(out / "run.jsonl", {"at": now.isoformat(timespec="seconds"), "error": traceback.format_exc()[-2000:]})
    st = state(out, reasons, record(out), now)
    if did or reasons:
        _append(out / "run.jsonl", {"at": now.isoformat(timespec="seconds"), "did": did, "integrity": reasons,
                                    "display": st["display"]})
    return {"did": did, "display": st["display"], "integrity": reasons}


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "cycle":
        t = dt.datetime.fromisoformat(sys.argv[3]).astimezone(JST) if len(sys.argv) > 3 and sys.argv[2] == "--now" else None
        print(json.dumps(cycle(t), ensure_ascii=False))
    else:
        with _Lock(OUT):
            if cmd == "morning":
                print(json.dumps(morning(dt.date.fromisoformat(sys.argv[2])), ensure_ascii=False, default=str))
            elif cmd == "settle":
                print(len(settle(dt.date.fromisoformat(sys.argv[2]))))
