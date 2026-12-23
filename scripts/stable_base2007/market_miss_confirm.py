"""市場が外している分を学んだ補正の値 f(馬体重なし・ROI 第 20 回)を、v44 の 1 着に足すと良くなるか(2026-12-23・確認)。

候補:1 着の確率 ∝ (今の形の確率)^a × exp(b × f)。a と b は 2022〜25 年の v44 の形で 1 組だけ決め、どちらの期間にもそのまま使う。
f は「確定の市場 × exp(f)」が着順に合うように、その年より前の年だけで学んだ値。入力に当日のオッズと馬体重はない。
2 着以内・3 着以内は動かさない。1 着の確率が 2 着以内の確率を超える馬がいるレース・f の無い馬がいるレースは、相手の値のままにする。

2 つの期間(相手の作り方は winner_confirm と同じ):
- old = 2012〜2018 年・相手は v42 の形(2019〜25 年で学んだ 1 組)。
- recent = 2026-01〜2026-11-01・登録版(v33)の上・相手は v44 の形。

次をすべて満たせば IMPROVES、そうでなければ NOT_CONFIRMED:
1. old で 1 着の差の 95% 上端が 0 未満。
2. old で、芝・ダートのどちらでも 95% 下端が 0 を超えず、7 年のうち 5 年以上で点推定が 0 未満。
3. recent で 1 着の差の点推定が 0 未満。
4. old で、f を使わず今の形の確率の目盛りだけを直した形(a だけを 2022〜25 年で決める)との差の 95% 上端も 0 未満。

注意:f の形は 2010〜18 年の結果を見て選ばれ、2019〜26 年で採点されている。v44 と f を混ぜる考えは 2022〜25 年の点検から出た。old は、相手の係数を学んだ期間より前。

    live/.venv/bin/python -m scripts.stable_base2007.market_miss_confirm freeze
    live/.venv/bin/python -m scripts.stable_base2007.market_miss_confirm score --output artifacts/stable-base2007/market-miss/confirm-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import flow_measure as F
from . import place_stage as P
from . import run_split as S
from . import second_stage_registered as R
from . import sire_measure as Q
from . import winner_confirm as W
from .build import require

ROOT = vl.ROOT
MISS = ROOT / "artifacts/roi_loop/info_screen/r20/table/oos_prev.parquet"
PROTOCOL = ROOT / "docs/validation-ledger/market-miss-confirm-2012-2018-2026.json"
ID = "market-miss-score-on-the-winner-2012-2018-and-2026"
CODE = (*W.CODE, "scripts/stable_base2007/run_split.py", "scripts/stable_base2007/market_miss_confirm.py")


def miss(rows, path=MISS):
    """f of every row (nan where the table has none), centred in the race."""
    key = ["race_id", "horse_number"]
    text = lambda d: d.assign(race_id=d.race_id.astype(str), horse_number=d.horse_number.astype(float).astype(int))  # noqa: E731
    f = text(rows[key]).merge(text(pd.read_parquet(path, columns=[*key, "f"])), on=key, how="left", validate="one_to_one").f
    require(len(f) == len(rows), "MISS_ROWS")
    return (f - f.groupby(rows.race_id.to_numpy()).transform("mean")).to_numpy(float)


def fitted(x, won, race):
    """Weights of a conditional logit by Newton's method; races with exactly one winner."""
    code = pd.factorize(race)[0]
    first = np.r_[0, np.flatnonzero(np.diff(code)) + 1]
    require(len(first) == code[-1] + 1, "MISS_RACE_ORDER")
    use, y, w = (np.add.reduceat(won, first) == 1).astype(float), won.astype(float), np.r_[1.0, np.zeros(x.shape[1] - 1)]
    for _ in range(50):
        z = x @ w
        e = np.exp(z - np.maximum.reduceat(z, first)[code])
        p = e / np.add.reduceat(e, first)[code]
        mean = np.add.reduceat(x * p[:, None], first)
        step = np.linalg.solve((x * (p * use[code])[:, None]).T @ x - (mean * use[:, None]).T @ mean, x.T @ ((y - p) * use[code]))
        w = w + step
        if np.abs(step).max() < 1e-10:
            return w
    raise SystemExit("MISS_NOT_CONVERGED")


def weights():
    """{"mix": (a, b), "scale": (a,)} from v44's form of 2022-2025."""
    data, _ = P.frame()
    data = data.loc[data.half.isin(S.HALVES)].reset_index(drop=True)
    v = S.values(data, "", S.HALVES, {"base": S.keyed([pd.read_parquet(S.COMMON / f"{h}.parquet") for h in S.HALVES])})[0]["base"][:, 0]
    f = miss(data)
    ok = pd.Series(np.isfinite(f)).groupby(data.race_id.to_numpy()).transform("all").to_numpy()
    x, won, race = np.column_stack([np.log(v), f])[ok], data.win.to_numpy(float)[ok], data.race_id.to_numpy()[ok]
    return {"mix": fitted(x, won, race).tolist(), "scale": fitted(x[:, :1], won, race).tolist(), "races": int(pd.unique(race).size)}


def moved(q, base, f, w):
    """(`base` with the winner ∝ winner^a x exp(b f), races left as the base)."""
    race = q.race_id.to_numpy()
    known = pd.Series(np.isfinite(f)).groupby(race).transform("all").to_numpy()
    z = pd.Series(w[0] * np.log(base[:, 0]) + (w[1] * np.nan_to_num(f) if len(w) > 1 else 0.0))
    e = np.exp(z - z.groupby(race).transform("max"))
    win = (e / e.groupby(race).transform("sum")).to_numpy() * pd.Series(base[:, 0]).groupby(race).transform("sum").to_numpy()
    out, crossed = Q.shown(q, base, np.column_stack([np.where(known, win, base[:, 0]), base[:, 1:]]))
    return out, {"crossed": crossed, "without_f": int(pd.unique(race[~known]).size)}


def freeze(path=PROTOCOL, today=None):
    require(not path.exists(), "MISS_PROTOCOL_EXISTS")
    before = F.protocol(W.PROTOCOL)
    p = seal({
        "schema": "stable-base2007-market-miss-confirm-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "confirmation",
        "question": "does the score of what the market misses, learned without today's odds, improve the winner probabilities of the deep reading",
        "weights": weights(), "old": list(W.OLD), "recent": list(W.RECENT), "form_and_rule": __doc__.split("\n\n    live/")[0], "tape": R.tape()[1], "comparisons": 1,
        "files": {**before["files"], str(MISS.relative_to(ROOT)): file_sha(MISS), **{str(f.relative_to(ROOT)): file_sha(f) for f in (S.COMMON / f"{h}.parquet" for h in S.HALVES)}},
        "code": {c: file_sha(ROOT / c) for c in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(p, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": p["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "confirmation", "question": p["question"],
        "periods": [{"from": "2012-01-01", "until": "2019-01-01"}, {"from": "2026-01-01", "until": "2026-11-02"}], "comparisons": 1, "protocol": p["protocol_sha"],
        "frozen_before_scoring": True, "result": None, "decision": None, "source": "artifacts/stable-base2007/market-miss/confirm-v1", "approximate": False,
        "note": "winner only; the score's own form was chosen on 2010-2018 and scored on 2019-2026; both periods were used by earlier candidates"})
    return p["protocol_sha"], p["weights"]


def verdict(old, years, recent, scaled):
    return "IMPROVES" if W.verdict(old, years, recent) == "IMPROVES" and scaled["winner_nll"]["ci95"][1] < 0 else "NOT_CONFIRMED"


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists() and R.tape()[1] == p["tape"], "MISS_OUTPUT")
    out, kept, races = {}, {}, {}
    for period, rows in (("old", W.old_rows), ("recent", W.recent_rows)):
        q, form, s, _ = rows()
        base = W.winner_only(q, form, s, np.zeros(len(q)))[0]
        new, kept[period] = moved(q, base, miss(q), p["weights"]["mix"])
        out[period], races[period] = F.compared(q, {"base": base, "miss": new}, ("base", "miss"))["miss"], int(q.race_id.nunique())
        if period == "old":
            year = q.half.str[:4].to_numpy()
            years = {y: P.compare(q.loc[year == y].reset_index(drop=True), base[year == y], new[year == y])[0] for y in sorted(set(year))}
            scaled = P.compare(q, moved(q, base, np.zeros(len(q)), p["weights"]["scale"])[0], new)[0]
    result = verdict(out["old"], years, out["recent"], scaled)
    report = seal({"schema": "stable-base2007-market-miss-confirm-report-v1", "protocol_sha": p["protocol_sha"], "verdict": result, "weights": p["weights"], "races": races,
                   "races_kept_as_base": kept, "old_by_year": years, "old_versus_scale_only": scaled, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    label = vl.close(ID, result, {f"{k}:winner_nll": [v["versus_base"]["winner_nll"]["delta"], *v["versus_base"]["winner_nll"]["ci95"]] for k, v in out.items()},
                     "goes on to a production design" if result == "IMPROVES" else "closed")
    return report, label


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    sub.add_parser("score").add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "freeze":
        print(*freeze())
        return
    r, label = score(a.output)
    line = lambda v: f"{v['winner_nll']['delta']:+.5f} [{v['winner_nll']['ci95'][0]:+.5f}, {v['winner_nll']['ci95'][1]:+.5f}]"  # noqa: E731
    print(r["verdict"], label, r["races"], r["races_kept_as_base"], r["weights"])
    for k in ("old", "recent"):
        print(k, *(f"\n   {n} {line(v)}" for n, v in r[k].items() if n != "by_half"))
    print("old, versus the scale alone", line(r["old_versus_scale_only"]), {y: round(v["winner_nll"]["delta"], 5) for y, v in r["old_by_year"].items()})


if __name__ == "__main__":
    main()
