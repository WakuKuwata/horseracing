"""回収率ループ: 時点別の採点(研究用)。ラウンドファイルが TIMINGS を持つときに使う。

  training/.venv/bin/python scripts/roi_loop/evaluate_timed.py scripts/roi_loop/rounds/round_04.py --dev-only
  training/.venv/bin/python scripts/roi_loop/evaluate_timed.py scripts/roi_loop/rounds/round_04.py

- 各パターンを TIMINGS の全時点で採点する。台帳のキーは「パターン名@時点」。
- 時点どうしは同じレース集合(全時点で価格がそろい、t10 は発走まで 30 分以上)で比べる。
- D は 2019-01-01〜2023-11-08(v5 の時点別再予測がある範囲)。D の足切りは同じ時点の D で判定する。
- final(確定オッズ)は事後の対照: 判定は REFERENCE で候補にしない。M は prev/t10 の D 合格の組だけ数える。
- 時点差は開催日で対にした ROI 差(t − final)の 95% 区間。t10 は発走までの分の帯別(記述のみ・判定に使わない)。
- リーク検査: その時点より後の列(LATER[t]+着順・払戻)を消して選び直し、買い目が同一であること。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402
from evaluate import fmt, ledger_rows, load_round, run_select  # noqa: E402

D_START_TIMED = pd.Timestamp("2019-01-01")
X_BANDS = [(30, 90), (90, 180), (180, 600)]


def period(dates: pd.Series) -> pd.Series:
    out = pd.Series("", index=dates.index)
    out[(dates >= D_START_TIMED) & (dates <= C.D_END)] = "D"
    out[(dates >= C.V_START) & (dates <= C.V_END)] = "V"
    return out


def leak_check(p, h0, timing, bets, elig):
    blind = h0.copy()
    for c in C.LATER[timing] + C.RESULT_COLUMNS:
        if c in blind:
            blind[c] = np.nan
    again = run_select(p, C.derive_timed(blind, timing))
    if not again.empty:
        again = again[again.race_id.isin(elig)]
    a = set(map(tuple, bets[["race_id", "key"]].to_numpy())) if not bets.empty else set()
    b = set(map(tuple, again[["race_id", "key"]].to_numpy())) if not again.empty else set()
    if a != b:
        raise ValueError(f"{p.name}@{timing}: selection depends on later columns ({len(a ^ b)} diffs)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("round_file", type=Path)
    ap.add_argument("--dev-only", action="store_true")
    ap.add_argument("--boot", type=int, default=4000)
    a = ap.parse_args(argv)

    round_file = a.round_file.resolve()
    sha = C.file_sha(round_file)
    mod = load_round(round_file)
    round_id, patterns, timings = mod.ROUND, mod.PATTERNS, list(mod.TIMINGS)
    keys = [f"{p.name}@{t}" for p in patterns for t in timings]
    prior = ledger_rows()
    if not a.dev_only:
        if round_id in {r["round"] for r in prior}:
            raise SystemExit(f"round {round_id} is already in the ledger")
        clash = {r["name"] for r in prior} & set(keys)
        if clash:
            raise SystemExit(f"names already scored: {sorted(clash)}")

    t0 = time.time()
    h0, ex, races = C.load_panel(timed=True)
    elig = C.eligible_races(h0, timings)
    rp = period(races.race_date)
    n_races = {k: int(((rp == k) & races.race_id.isin(elig)).sum()) for k in ("D", "V")}
    n_all_v = int((rp == "V").sum())
    x_by_race = h0.groupby("race_id").x_t10_min.first()
    print(json.dumps({"round": round_id, "sha": sha[:12], "common_races": n_races, "all_V_races": n_all_v}))
    derived = {t: C.derive_timed(h0, t) for t in timings}

    staged = []
    for p in patterns:
        for t in timings:
            bets = run_select(p, derived[t])
            if not bets.empty:
                bets = bets[bets.race_id.isin(elig)]
            leak_check(p, h0, t, bets, elig)
            s = C.settle(bets, p.bet_type, ex, races)
            per = period(s.race_date) if not s.empty else pd.Series(dtype=str)
            mD = C.metrics(s[per == "D"] if not s.empty else s, n_races["D"], boot=500)
            staged.append((p, t, s, per, mD))

    ok = lambda r: r is not None and r > 1.0  # noqa: E731
    m_cum = (sum(1 for r in prior if not r.get("control") and r.get("timing", "x") != "final" and ok(r["D"].get("roi")))
             + sum(1 for p, t, _s, _per, mD in staged if not p.control and t != "final" and ok(mD.get("roi"))))
    m_cum = max(m_cum, 1)

    finals = {p.name: s[per == "V"] for p, t, s, per, _ in staged if t == "final" and not s.empty}
    results = []
    for p, t, s, per, mD in staged:
        rec = {"round": round_id, "round_sha": sha, "name": f"{p.name}@{t}", "pattern": p.name, "timing": t,
               "angle": p.angle, "bet_type": p.bet_type, "price_basis": "timed", "hypothesis": p.hypothesis,
               "control": p.control, "D": mD}
        if not a.dev_only:
            sV = s[per == "V"] if not s.empty else s
            mV = C.metrics(sV, n_races["V"], boot=a.boot)
            mV["n_hit_races"] = int(sV[sV.payout > 0].race_id.nunique()) if not sV.empty else 0
            mV["coverage_all_V"] = (mV.get("n_races", 0) / n_all_v)
            years = C.year_rois(sV) if not sV.empty else [None] * 3
            vs_final = C.paired_diff(sV, finals[p.name], boot=2000) if (t != "final" and p.name in finals and not sV.empty) else {}
            bands = {}
            if t == "t10" and not sV.empty:
                xs = sV.race_id.map(x_by_race)
                for lo, hi in X_BANDS:
                    part = sV[(xs >= lo) & (xs < hi)]
                    bands[f"{lo}-{hi}"] = {"roi": float(part.payout.sum() / part.stake.sum()) if len(part) else None,
                                           "n": int(len(part))}
            if p.control:
                v, fails = "CONTROL", []
            elif t == "final":
                v, fails = "REFERENCE", ["確定オッズ=買えない価格"]
            else:
                v, fails = C.verdict(mV, dev_roi=mD.get("roi"), years=years, stress10=None, price_basis="timed", m_cum=m_cum)
            rec.update({"V": mV, "V_years": years, "vs_final": vs_final, "x_bands": bands, "verdict": v,
                        "fails": fails, "m_cum": m_cum, "stress": {},
                        "scored_at": dt.datetime.now().isoformat(timespec="seconds")})
        results.append(rec)
        vr = rec.get("V", {})
        print(f"{rec['name']:44s} D {fmt(mD.get('roi'))} n={mD.get('n_bets', 0):>6}  "
              + (f"V {fmt(vr.get('roi'))} [{fmt(vr.get('ci_lo'))},{fmt(vr.get('ci_hi'))}] n={vr.get('n_bets', 0):>6} "
                 f"cov={fmt(vr.get('coverage'))} Δfinal={fmt(rec['vs_final'].get('diff'))} {rec['verdict']}"
                 if not a.dev_only else ""), flush=True)

    if a.dev_only:
        print(f"dev-only done in {time.time() - t0:.0f}s (ledger untouched)")
        return 0
    with C.LEDGER.open("a") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_report(round_id, sha, results, n_races, n_all_v, m_cum, timings)
    print(f"done in {time.time() - t0:.0f}s")
    return 0


def write_report(round_id, sha, results, n_races, n_all_v, m_cum, timings):
    label = {"prev": "前日(基準オッズ)", "t10": "当日 10 時", "tyb": "直前(発走 3〜30 分前)", "final": "確定(対照)"}
    lines = [
        f"# ラウンド {round_id} の結果(時点別)", "",
        f"- ラウンド定義の sha256: `{sha[:16]}`(V の採点前に凍結)",
        f"- 時点: {' / '.join(label[t] for t in timings)}。精算はすべて公式払戻。",
        f"- 共通レース: V {n_races['V']:,}(V 全体 {n_all_v:,} のうち、全時点で価格がそろうレース。10 時は発走まで 30 分以上・直前は発走 3〜30 分前の取得)/ D {n_races['D']:,}(2019-01〜2023-11 のうち同条件。直前オッズは 2023 年からなので直前を含むラウンドの D は 2023-01〜11 だけ)",
        f"- 累積の検定本数 M = {m_cum}(確定以外の時点で D>100% の組だけ数える・片側水準 {0.05 / m_cum:.2g})",
        "- 確定オッズの行は買えない価格での参考値(REFERENCE)。時点差は開催日で対にした (時点 − 確定) の差と 95% 区間。", "",
        "## パターン × 時点の回収率(V)", "",
        "| パターン | " + " | ".join(label[t] for t in timings) + " | 判定(確定以外の時点の順) |",
        "|---|" + "---|" * len(timings) + "---|",
    ]
    by = {}
    for r in results:
        by.setdefault(r["pattern"], {})[r["timing"]] = r
    for name, d in by.items():
        cells = []
        for t in timings:
            r = d.get(t)
            V = r["V"]
            cells.append(f"{fmt(V.get('roi'))} [{fmt(V.get('ci_lo'), nd=0)}, {fmt(V.get('ci_hi'), nd=0)}]<br>"
                         f"n={V.get('n_bets', 0):,}・被覆 {fmt(V.get('coverage'), nd=0)}")
        verdicts = "/".join(d[t]["verdict"] for t in timings if t != "final")
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {verdicts} |")
    lines += ["", "## 確定との差と、10 時の発走までの分の帯別(記述のみ)", "",
              "| パターン@時点 | 確定との差 [95%] | 年別 Y1/Y2/Y3 | 上位10除く | D 回収率 | 30〜90 分 | 90〜180 分 | 180 分以上 | 落ちた条件 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if r["timing"] == "final":
            continue
        vf = r["vs_final"]
        diff = f"{100 * vf['diff']:+.1f}pt [{100 * vf['ci_lo']:+.0f}, {100 * vf['ci_hi']:+.0f}]" if vf.get("diff") is not None else "—"
        b = r["x_bands"]
        bt = [f"{fmt(b[k]['roi'], nd=0)} (n={b[k]['n']})" if b.get(k) else "—" for k in ("30-90", "90-180", "180-600")]
        lines.append(f"| {r['name']} | {diff} | {'/'.join(fmt(y, nd=0) for y in r['V_years'])} | "
                     f"{fmt(r['V'].get('roi_ex_top10'))} | {fmt(r['D'].get('roi'))} | " + " | ".join(bt)
                     + f" | {'・'.join(r['fails'])} |")
    lines += ["", "## 仮説", ""]
    for name, d in by.items():
        lines.append(f"- **{name}**: {next(iter(d.values()))['hypothesis']}")
    (C.DOCS / f"round_{round_id:02d}.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
