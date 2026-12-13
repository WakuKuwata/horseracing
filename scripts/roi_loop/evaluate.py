"""回収率ループ: 1 ラウンドを採点する(研究用)。

  python scripts/roi_loop/evaluate.py scripts/roi_loop/rounds/round_01.py --dev-only   # 提案づくり(D だけ・台帳に書かない)
  python scripts/roi_loop/evaluate.py scripts/roi_loop/rounds/round_01.py              # 本番の採点(D+V・台帳に追記)

同じラウンドを 2 回 V で採点しない(台帳にあれば拒否)。ラウンドの中身を変えたら新しいラウンド番号にする。
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402

STRESS_SIGMAS = (0.10, 0.20)
STRESS_REPS = 5


def load_round(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ledger_rows() -> list[dict]:
    if not C.LEDGER.exists():
        return []
    return [json.loads(x) for x in C.LEDGER.read_text().splitlines() if x.strip()]


def self_checks(h: pd.DataFrame, ex: pd.DataFrame, races: pd.DataFrame) -> dict:
    w = h[h.win_payout > 0]
    rel = (w.win_payout / (w.odds * 100) - 1).abs()
    per_race_sold = ex.groupby(["race_id", "bet_type"]).size().unstack().notna().mean().to_dict()
    return {
        "winner_payout_vs_odds_median_absrel": float(rel.median()),
        "winner_payout_vs_odds_p99_absrel": float(rel.quantile(0.99)),
        "races_with_any_payout": float(races.has_payout.mean()),
        "bet_type_sold_share": {k: round(v, 4) for k, v in per_race_sold.items()},
    }


def run_select(p: C.Pattern, h: pd.DataFrame) -> pd.DataFrame:
    bets = p.select(h)
    if bets.empty:
        return bets
    bets = bets[["race_id", "key"]].drop_duplicates()
    worst = bets.groupby("race_id").size().max()
    if worst > C.MAX_POINTS_PER_RACE and not p.control and p.bet_type not in ("win", "place"):
        raise ValueError(f"{p.name}: {worst} points in one race > {C.MAX_POINTS_PER_RACE}")
    return bets


def leak_check(p: C.Pattern, h: pd.DataFrame, bets: pd.DataFrame) -> None:
    blind = h.copy()
    for c in C.CLOSE_COLUMNS:
        if c in blind:
            blind[c] = np.nan
    again = run_select(p, blind)
    a = set(map(tuple, bets[["race_id", "key"]].to_numpy()))
    b = set(map(tuple, again[["race_id", "key"]].to_numpy())) if not again.empty else set()
    if a != b:
        raise ValueError(f"{p.name}: price_basis=pre but selection depends on close/future columns ({len(a ^ b)} diffs)")


def fmt(x, pct=True, nd=1):
    if x is None:
        return "—"
    return f"{100 * x:.{nd}f}%" if pct else f"{x:,}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("round_file", type=Path)
    ap.add_argument("--dev-only", action="store_true")
    ap.add_argument("--boot", type=int, default=4000)
    a = ap.parse_args(argv)

    round_file = a.round_file.resolve()
    sha = C.file_sha(round_file)
    mod = load_round(round_file)
    round_id = mod.ROUND
    patterns: list[C.Pattern] = mod.PATTERNS
    names = [p.name for p in patterns]
    if len(set(names)) != len(names):
        raise SystemExit("duplicate pattern names")

    prior = ledger_rows()
    if not a.dev_only:
        done = {r["round"] for r in prior}
        if round_id in done:
            raise SystemExit(f"round {round_id} is already in the ledger: V is scored once per round")
        prev_names = {r["name"] for r in prior}
        clash = prev_names & set(names)
        if clash:
            raise SystemExit(f"pattern names already scored in earlier rounds: {sorted(clash)}")

    t0 = time.time()
    h0, ex, races = C.load_panel()
    h = C.derive(h0)
    period_r = C.period_of(races.race_date)
    n_races = {"D": int((period_r == "D").sum()), "V": int((period_r == "V").sum())}
    checks = self_checks(h, ex, races)
    print(json.dumps({"round": round_id, "sha": sha[:12], "n_races": n_races, "checks": checks}, ensure_ascii=False))

    # 1 周目: 全パターンの選定・リーク検査・D の採点。D>1 の足切りを通った型だけが候補になり得るので、
    # 多重比較の本数 M はそれ(+過去ラウンドの同条件の本数)だけを数える。
    staged = []
    for p in patterns:
        bets = run_select(p, h)
        if p.price_basis == "pre":
            leak_check(p, h, bets)
        s = C.settle(bets, p.bet_type, ex, races)
        per = C.period_of(s.race_date) if not s.empty else pd.Series(dtype=str)
        sD = s[per == "D"] if not s.empty else s
        staged.append((p, s, per, C.metrics(sD, n_races["D"], boot=500)))
    eligible = lambda roi: roi is not None and roi > 1.0  # noqa: E731
    m_cum = (sum(1 for r in prior if not r.get("control") and eligible(r["D"].get("roi")))
             + sum(1 for p, _s, _per, mD in staged if not p.control and eligible(mD.get("roi"))))
    m_cum = max(m_cum, 1)
    results = []
    for p, s, per, mD in staged:
        rec = {"round": round_id, "round_sha": sha, "name": p.name, "angle": p.angle, "bet_type": p.bet_type,
               "price_basis": p.price_basis, "hypothesis": p.hypothesis, "control": p.control, "D": mD}
        if not a.dev_only:
            sV = s[per == "V"]
            mV = C.metrics(sV, n_races["V"], boot=a.boot)
            mV["n_hit_races"] = int(sV[sV.payout > 0].race_id.nunique()) if not sV.empty else 0
            mV["points_per_race"] = (mV["n_bets"] / mV["n_races"]) if mV.get("n_races") else None
            years = C.year_rois(sV) if not sV.empty else [None] * 3
            stress = {}
            if p.price_basis == "close" and mV.get("roi") and mV["roi"] > 0.95:
                for sig in STRESS_SIGMAS:
                    vals = []
                    for rep in range(STRESS_REPS):
                        hn = C.derive(h0, noise_sigma=sig, seed=1000 + rep)
                        sn = C.settle(run_select(p, hn), p.bet_type, ex, races)
                        sn = sn[C.period_of(sn.race_date) == "V"]
                        vals.append(sn.payout.sum() / sn.stake.sum() if sn.stake.sum() > 0 else np.nan)
                    stress[f"{sig:.2f}"] = float(np.nanmean(vals))
            v, fails = C.verdict(mV, dev_roi=mD.get("roi"), years=years, stress10=stress.get("0.10"),
                                 price_basis=p.price_basis, m_cum=m_cum)
            if p.control:
                v, fails = "CONTROL", []
            rec.update({"V": mV, "V_years": years, "stress": stress, "verdict": v, "fails": fails, "m_cum": m_cum,
                        "scored_at": dt.datetime.now().isoformat(timespec="seconds")})
        results.append(rec)
        vr = rec.get("V", {})
        print(f"{p.name:42s} D {fmt(mD.get('roi'))} n={mD.get('n_bets', 0):>7}  "
              + (f"V {fmt(vr.get('roi'))} [{fmt(vr.get('ci_lo'))},{fmt(vr.get('ci_hi'))}] n={vr.get('n_bets', 0):>6} "
                 f"cov={fmt(vr.get('coverage'))} yrs={[None if y is None else round(y, 3) for y in rec['V_years']]} "
                 f"{rec['verdict']}" if not a.dev_only else ""), flush=True)

    if a.dev_only:
        print(f"dev-only done in {time.time() - t0:.0f}s (ledger untouched)")
        return 0

    C.DOCS.mkdir(parents=True, exist_ok=True)
    with C.LEDGER.open("a") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_report(round_id, sha, results, checks, n_races, m_cum)
    print(f"done in {time.time() - t0:.0f}s")
    return 0


def write_report(round_id, sha, results, checks, n_races, m_cum):
    order = {"CANDIDATE": 0, "WATCH": 1, "REJECT": 2, "CONTROL": 3}
    rows = sorted(results, key=lambda r: (order[r["verdict"]], -(r["V"].get("roi") or 0)))
    lines = [
        f"# ラウンド {round_id} の結果", "",
        f"- ラウンド定義の sha256: `{sha[:16]}`(V の採点前に凍結)",
        f"- 検証 V: {C.V_START.date()}〜{C.V_END.date()} の {n_races['V']:,} レース / 開発 D: {C.D_START.date()}〜{C.D_END.date()} の {n_races['D']:,} レース",
        f"- 累積の検定本数 M = {m_cum}(D で 100% 超の足切りを通った非対照の型だけを数える・Bonferroni の片側水準 {0.05 / m_cum:.2g})",
        f"- 精算の自己検査: 勝馬の単勝払戻と確定オッズ×100 の相対差 中央値 {checks['winner_payout_vs_odds_median_absrel']:.4f}・"
        f"払戻のあるレース {100 * checks['races_with_any_payout']:.2f}%", "",
        "| 判定 | パターン | 角度 | 券種 | 価格 | V 回収率 [95%] | 年別 (Y1/Y2/Y3) | 賭け数 | 購入レース(被覆) | 的中 | 上位10除く | ノイズ0.1/0.2 | D 回収率 | 落ちた条件 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        V, D = r["V"], r["D"]
        yrs = "/".join(fmt(y, nd=0) for y in r["V_years"])
        st = r["stress"]
        stxt = f"{fmt(st.get('0.10'), nd=0)}/{fmt(st.get('0.20'), nd=0)}" if st else "—"
        lines.append(
            f"| {r['verdict']} | {r['name']} | {r['angle']} | {r['bet_type']} | {r['price_basis']} | "
            f"{fmt(V.get('roi'))} [{fmt(V.get('ci_lo'), nd=0)}, {fmt(V.get('ci_hi'), nd=0)}] | {yrs} | "
            f"{V.get('n_bets', 0):,} | {V.get('n_races', 0):,} ({fmt(V.get('coverage'), nd=0)}) | {V.get('n_hits', 0):,} | "
            f"{fmt(V.get('roi_ex_top10'))} | {stxt} | {fmt(D.get('roi'))} | {'・'.join(r['fails'])} |")
    lines += ["", "## 仮説", ""]
    for r in results:
        lines.append(f"- **{r['name']}**: {r['hypothesis']}")
    (C.DOCS / f"round_{round_id:02d}.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
