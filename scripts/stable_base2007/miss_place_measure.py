"""市場が外している分を学んだ補正の値 f(馬体重なし・ROI 第 20 回)を、v50 の形の 1 着と着内に足すと良くなるか(2026-12-24・開発)。

f は「確定の市場 × exp(f)」が 1 着に合うように、その年より前の年だけで学んだ値。入力に当日のオッズと馬体重はない。レースの中の平均を引く。
1 着に足す形は v44 の上で確認済み(market_miss_confirm)。**着内に足した数字はまだ誰も見ていない。**

足し方は ability_more_measure の people と同じで、列が増えるだけ。係数はどの形も、採点する半期より前の 2021-01 以降の半期だけで、v44 の形の上に全部まとめて決め直す。
着内の分は 2 着以内と 3 着以内の両方を動かす。

- base(相手):目盛り + 能力の点数 + people = v50 の形。期間内に走った馬が 1 頭もいないレースは v44 の形のまま(v50 の本番の扱い)。
- one(案):base + f。走った馬がいないレースは、v44 の形 + 目盛り + f(係数は別に決める)。
- surface(案):f の重みを芝とダートで分けた one。

確率の順序が崩れるレースは base の値のままにする。採点は 2022-01〜2025-12。

案が 2 つなので、下の「広げた上端」は 97.5% 相当(95% の幅の 1.1436 倍)で見る。

1 着の条件(W):
W1. 1 着の差の広げた上端が 0 未満。 W2. 全体・芝・ダートのどれでも 95% 下端が 0 を超えない。
W3. 4 年のうち 3 年以上で 0 未満。 W4. 登録版(v33)の上の 2024〜25 年でも 0 未満。
着内の条件(Q):
Q1. 3 着以内の差の広げた上端が 0 未満、2 着以内の差の点推定が 0 未満。 Q2. 2 着以内・3 着以内とも、全体・芝・ダートのどれでも 95% 下端が 0 を超えない。
Q3. 3 着以内の差が 4 年のうち 3 年以上で 0 未満。 Q4. 登録版の上の 2024〜25 年でも、3 着以内の差が 0 未満。

W と Q の両方を満たせば CONTINUE_ALL(3 つとも動かす形で確認へ)、W だけなら CONTINUE_WIN(1 着だけ動かす形で確認へ)、W を満たさなければ CLOSED。
両方の案が同じ段まで通ったら one を選ぶ。ただし surface が one と直接比べて(ALL は 3 着以内・WIN は 1 着の)差の 95% 上端が 0 未満のときだけ surface。

注意:2022〜25 年は、f・能力の点数・people を v44 の上で見た年と同じ。ここは開発で、通っても 2012〜18 年と 2026 年での確かめが 1 回要る。

    live/.venv/bin/python -m scripts.stable_base2007.miss_place_measure freeze
    live/.venv/bin/python -m scripts.stable_base2007.miss_place_measure score --output artifacts/stable-base2007/miss-place/measure-v1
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

from . import ability_measure as M
from . import ability_more as AM
from . import ability_more_measure as MO
from . import ability_people_confirm as PC
from . import entry_measure as E
from . import flow_measure as F
from . import market_miss_confirm as MM
from . import place_stage as P
from . import run_split as S
from . import second_stage_registered as R
from . import sire_measure as Q
from . import skb_after
from . import skb_measure as SK
from . import weight_measure as WM
from .build import require

ROOT = vl.ROOT
TABLES = (MO.PLAIN, AM.HOME / "people.parquet")
PROTOCOL = ROOT / "docs/validation-ledger/miss-place-develop-2022-2025.json"
ID = "market-miss-score-on-three-heads-over-v50-form-2022-2025"
OUTPUT = "artifacts/stable-base2007/miss-place/measure-v1"
HALVES, LATE, WARM, WIDER = M.HALVES, M.LATE, M.WARM, 1.1436
CANDIDATES = ("one", "surface")
CODE = (*PC.CODE, "scripts/stable_base2007/miss_place_measure.py")
FOUNDATION, REGISTERED = "foundation_2022_2025", "registered_2024_2025"


def score_columns(q, arm):
    """f as one column, or as one column per surface (0 on the other one)."""
    f = MM.miss(q)
    require(np.isfinite(f).all(), "MISS_PLACE_ROWS")
    turf = q.track.eq("turf").to_numpy()
    return f[:, None] if arm == "one" else np.column_stack([np.where(turf, f, 0.0), np.where(turf, 0.0, f)])


def designs(q):
    """{form: columns}: `*_alone` serves the races without a run in the days that are read."""
    x = np.column_stack([M.column(q, pd.read_parquet(t)) for t in TABLES])
    out = {"base": x}
    for a in CANDIDATES:
        out |= {a: np.column_stack([x, score_columns(q, a)]), f"{a}_alone": score_columns(q, a)}
    return out


def direct(q, under, s):
    return skb_after.direct(q, under, pd.DataFrame(s, columns=["win", "top3"]), 1.0)


def added(q, under, s, now, x, w):
    """(value with the weights, rows of races where the form was given back)."""
    v = direct(q, under, s + M.added(q, now, x, w))
    return v, pd.Series(v[:, 0] == under[:, 0]).groupby(q.race_id.to_numpy()).transform("all").to_numpy()


def values(q, under, s, on, x, w):
    """({"v44", "base", candidates}, {candidate: races left as the base}) for rows that share the weights."""
    now = direct(q, under, s)
    v, back = added(q, under, s, now, x["base"], w["base"])
    v = Q.shown(q, now, np.where((back | ~on)[:, None], now, v))[0]
    out, kept = {"v44": now, "base": v}, {}
    for a in CANDIDATES:
        (runs, b1), (alone, b2) = (added(q, under, s, now, x[k], w[k]) for k in (a, f"{a}_alone"))
        new, back = np.where(on[:, None], runs, alone), np.where(on, b1, b2)
        out[a], crossed = Q.shown(q, v, np.where(back[:, None], v, new))
        kept[a] = {"crossed": crossed, "gave_the_form_back": int(pd.unique(q.race_id.to_numpy()[back]).size)}
    return out, kept


def by_half(d, prefix, halves, old, runs, weights):
    s, h, x, on = old.reindex(R._key(d)).to_numpy(float), d.half.to_numpy(str), designs(d), PC.seen(d, runs)
    under = F.values(d, prefix, halves, {"base": SK.home("base")}, WM.text(d))["base"]
    v, kept = {a: np.full((len(d), 3), np.nan) for a in ("v44", "base", *CANDIDATES)}, {a: {"crossed": 0, "gave_the_form_back": 0} for a in CANDIDATES}
    for k in halves:
        i = h == k
        part, n = values(d[i].reset_index(drop=True), under[i], s[i], on[i], {a: z[i] for a, z in x.items()}, {a: w[k] for a, w in weights.items()})
        for a, z in part.items():
            v[a][i] = z
        kept = {a: {c: kept[a][c] + n[a][c] for c in n[a]} for a in CANDIDATES}
    require(all(np.isfinite(z).all() for z in v.values()), "MISS_PLACE_VALUES")
    return v, kept | {"without_a_run": int(d.race_id[~on].nunique())}


def freeze(path=PROTOCOL, today=None):
    require(not path.exists(), "MISS_PLACE_PROTOCOL_EXISTS")
    body = seal({
        "schema": "stable-base2007-miss-place-develop-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "selection",
        "question": "does the score of what the market misses add to the three probabilities of v50's form", "candidates": list(CANDIDATES), "reference": "v50's form",
        "interval_wider": WIDER, "halves": list(HALVES), "form_and_rule": __doc__.split("\n\n    live/")[0], "tape": R.tape()[1],
        "files": {str(f.relative_to(ROOT)): file_sha(f) for f in (*TABLES, AM.RUNS, MM.MISS, *(E.scored(h) for h in (*WARM, *HALVES)))},
        "code": {c: file_sha(ROOT / c) for c in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection", "question": body["question"],
        "periods": [{"from": "2021-01-01", "until": "2026-01-01"}], "comparisons": len(CANDIDATES), "protocol": body["protocol_sha"], "frozen_before_scoring": True,
        "result": None, "decision": None, "source": OUTPUT, "approximate": False,
        "note": "seen period; development only. The score was already seen on the winner of these years over v44's form; not yet on the place"})
    return body["protocol_sha"]


def stage(own, late, years):
    """"ALL", "WIN" or None."""
    v = own["versus_base"]
    low, high = lambda k, m: own[k][m]["ci95"][0], lambda m: v[m]["delta"] + (v[m]["ci95"][1] - v[m]["delta"]) * WIDER  # noqa: E731
    parts = ("versus_base", "turf", "dirt")
    enough = lambda m: sum(z[m]["delta"] < 0 for z in years.values()) >= 3 and late["versus_base"][m]["delta"] < 0  # noqa: E731
    if not (high("winner_nll") < 0 and not any(low(k, "winner_nll") > 0 for k in parts) and enough("winner_nll")):
        return None
    place = (high("top3_bce") < 0 and v["top2_bce"]["delta"] < 0 and not any(low(k, m) > 0 for k in parts for m in ("top2_bce", "top3_bce")) and enough("top3_bce"))
    return "ALL" if place else "WIN"


def choose(stages, surface_versus_one):
    """(verdict, chosen)."""
    for s, m in (("ALL", "top3_bce"), ("WIN", "winner_nll")):
        good = [a for a in CANDIDATES if stages[a] == s]
        if len(good) == 2:
            return f"CONTINUE_{s}", "surface" if surface_versus_one[m]["ci95"][1] < 0 else "one"
        if good:
            return f"CONTINUE_{s}", good[0]
    return "CLOSED", None


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists() and R.tape()[1] == p["tape"], "MISS_PLACE_OUTPUT")
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    q = data.loc[data.half.isin((*WARM, *HALVES))].reset_index(drop=True)
    old, runs, half = S.keyed([pd.read_parquet(E.scored(h)) for h in (*WARM, *HALVES)]), AM.runs(), q.half.to_numpy(str)
    form = S.values(q, "", (*WARM, *HALVES), {"base": old})[0]["base"]
    weights = {a: {h: M.learned(q[half < h].reset_index(drop=True), form[half < h], x[half < h]) for h in HALVES} for a, x in designs(q).items()}
    r = R.tape()[0]
    r = r.loc[r.track.ne("obstacle") & r.half.isin(LATE)].reset_index(drop=True)
    out, kept = {}, {}
    for name, d, prefix, halves in ((FOUNDATION, data.loc[data.half.isin(HALVES)].reset_index(drop=True), "", HALVES), (REGISTERED, r, "new_", LATE)):
        v, kept[name] = by_half(d, prefix, halves, old, runs, weights)
        out[name] = F.compared(d, v, ("base", *CANDIDATES))
        if name == FOUNDATION:
            year = d.half.str[:4].to_numpy()
            years = {a: {y: P.compare(d.loc[year == y].reset_index(drop=True), v["base"][year == y], v[a][year == y])[0] for y in sorted(set(year))} for a in CANDIDATES}
            surface = P.compare(d, v["one"], v["surface"])[0]
            v44 = {a: P.compare(d, v["v44"], v[a])[0] for a in ("base", *CANDIDATES)}
            keep = d[["race_date", *PC.KEY, "track", "half", "win", "top2", "top3"]].assign(**{f"{a}_{h}": z[:, i] for a, z in v.items() for i, h in enumerate(("win", "top2", "top3"))})
    stages = {a: stage(out[FOUNDATION][a], out[REGISTERED][a], years[a]) for a in CANDIDATES}
    verdict, chosen = choose(stages, surface)
    report = seal({"schema": "stable-base2007-miss-place-measure-v1", "protocol_sha": p["protocol_sha"], "verdict": verdict, "chosen": chosen, "stages": stages,
                   "races": int(q.race_id[q.half.isin(HALVES)].nunique()), "races_kept": kept, "by_year": years, "surface_versus_one": surface, "versus_v44": v44,
                   "weights": {a: {h: [np.round(z, 5).tolist() for z in w] for h, w in v.items()} for a, v in weights.items()}, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    keep.to_parquet(output / "values.parquet", index=False)
    vl.close(ID, "OTHER", {f"{a}:{m}": [z["delta"], *z["ci95"]] for a in CANDIDATES for m, z in out[FOUNDATION][a]["versus_base"].items()},
             f"goes on: {chosen} ({verdict})" if chosen else "closed in development")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    sub.add_parser("score").add_argument("--output", default=OUTPUT)
    a = p.parse_args(argv)
    if a.command == "freeze":
        print(freeze())
        return
    r = score(a.output)
    print(r["verdict"], r["chosen"], r["stages"], r["races"], r["races_kept"])
    for name in (FOUNDATION, REGISTERED):
        for arm, v in r[name].items():
            print(name, arm, *(f"\n   {k} {P.brief(z)}" for k, z in v.items() if k != "by_half"))
    for arm in CANDIDATES:
        print(arm, *(f"\n  {y} {P.brief(v)}" for y, v in r["by_year"][arm].items()))
    print("surface versus one", P.brief(r["surface_versus_one"]), *(f"\nversus v44 {a} {P.brief(v)}" for a, v in r["versus_v44"].items()))
    for arm, w in r["weights"].items():
        print(arm, w[HALVES[0]], w[HALVES[-1]])


if __name__ == "__main__":
    main()
