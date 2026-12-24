"""全部の馬の過去走を一度に解いた「能力の点数」を、v44 の形の上に足すと良くなるか(2026-12-24・開発)。

点数の作り方は ability.py(設定は 2009〜2011 年の着差だけで選んだ)。レースの中の平均を引き、案ごとに 1 列だけを足す。
足し方:1 着の点数に (a−1)·log(今の 1 着) + b·点数、着内の点数に (c−1)·logit(今の 3 着以内) + d·点数。
a・b・c・d は、採点する半期より前の 2021-01 以降の半期だけで決める(2021 年は v42 の形の値)。着内の分は 2 着以内と 3 着以内の両方を動かす(v44 と同じ扱い)。

- base(相手):v44 の形。
- plain / full / wide(案):馬の力と芝ダートのずれ / + 斤量と年齢 / + 馬ごとの距離の傾き。
- scale(対照):点数を入れず、a と c だけを決め直した形。
- own(対照):相手を見ず、自分の着差だけで解いた点数を足した形。

確率の順序が崩れるレースは base の値のままにする。採点は 2022-01〜2025-12。

合格の条件(案が 3 つなので、1 着の区間は 98.3% 相当に広げて見る。95% の幅の 1.2215 倍):
1. 1 着の差の、広げた上端が 0 未満。2 着以内・3 着以内の差の点推定が 0 以下。
2. 全体・芝・ダートのどれでも、3 つの指標の 95% 下端が 0 を超えない。
3. 1 着の差が、4 年のうち 3 年以上で 0 未満。
4. 登録版(v33)の上の 2024〜25 年でも、1 着の差が 0 未満。
5. scale との 1 着の差の 95% 上端が 0 未満。own との 1 着の差の点推定が 0 未満。
6. 補正の値 f を足した形(準備済みの v46 と同じ重み)どうしで比べても、1 着の差の 95% 上端が 0 未満。
合格した中で 1 着の差が一番小さい案を選ぶ。合格がなければ採らない。

注意:**同じ 2022〜25 年で、plain に近い点数(設定は別)を先に 1 度見ている**(1 着 −0.0015・2024 年は 0・3 着以内 −0.0003)。ここは開発で、通っても別の期間での確かめが要る。

    live/.venv/bin/python -m scripts.stable_base2007.ability_measure freeze
    live/.venv/bin/python -m scripts.stable_base2007.ability_measure score --output artifacts/stable-base2007/ability/measure-v1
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

from . import ability as A
from . import entry_measure as E
from . import flow_measure as F
from . import market_miss_confirm as MM
from . import place_stage as P
from . import run_split as S
from . import run_years as Y
from . import second_stage_registered as R
from .build import require

ROOT = vl.ROOT
HOME = A.HOME
PROTOCOL = ROOT / "docs/validation-ledger/ability-develop-2022-2025.json"
ID = "ability-solved-over-all-runs-on-v44-form-2022-2025"
HALVES, LATE, WARM, WIDER = Y.HALVES, Y.LATE, ("2021-01", "2021-07"), 1.2215
CANDIDATES, CONTROLS = ("plain", "full", "wide"), ("scale", "own")
ARMS = (*CANDIDATES, *CONTROLS)
CODE = (*MM.CODE, "scripts/stable_base2007/ability.py", "scripts/stable_base2007/ability_measure.py")


def column(rows, table):
    """The score of every row minus the mean of its race (0 where the horse is unknown to the table)."""
    key = ["race_id", "horse_id"]
    s = rows[key].astype(str).merge(table[[*key, "ability"]].astype(dict.fromkeys(key, str)), on=key, how="left", validate="one_to_one").ability
    require(len(s) == len(rows) and s.notna().mean() > .99, "ABILITY_ROWS")
    return (s - s.groupby(rows.race_id.to_numpy()).transform("mean")).fillna(0.0).to_numpy(float)


def centred(x, race):
    return x - pd.DataFrame(x).groupby(race).transform("mean").to_numpy()


def parts(q, base, x):
    """(winner's columns, place's columns): the present value's own scale, then the score (when there is one)."""
    race, p = q.race_id.to_numpy(), np.clip(base[:, 2], 1e-9, 1 - 1e-9)
    more = [] if x is None else [x]
    return centred(np.column_stack([np.log(base[:, 0]), *more]), race), centred(np.column_stack([np.log(p / (1 - p)), *more]), race)


def place_weights(x, offset, y):
    """Logistic weights by Newton's method: offset + x @ w."""
    w = np.zeros(x.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-(offset + x @ w)))
        step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x, x.T @ (y - p))
        w = w + step
        if np.abs(step).max() < 1e-10:
            return w
    raise SystemExit("ABILITY_PLACE_NOT_CONVERGED")


def learned(q, base, x):
    """(win weights, place weights), both as what is added to the scores of the base."""
    win, place = parts(q, base, x)
    p = np.clip(base[:, 2], 1e-9, 1 - 1e-9)
    w = MM.fitted(win, q.win.to_numpy(float), q.race_id.to_numpy())
    return np.r_[w[0] - 1, w[1:]], place_weights(place, np.log(p / (1 - p)), q.top3.to_numpy(float))


def added(q, base, x, weights):
    return np.column_stack([z @ w for z, w in zip(parts(q, base, x), weights, strict=True)])


def freeze(path=PROTOCOL, today=None):
    require(not path.exists(), "ABILITY_PROTOCOL_EXISTS")
    body = seal({
        "schema": "stable-base2007-ability-develop-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "selection",
        "question": "does an ability solved over every horse's past runs at once add to v44's form", "arms": {"candidates": list(CANDIDATES), "controls": list(CONTROLS), "reference": "v44's form"},
        "setting": json.loads((HOME / "setting.json").read_text()), "miss_weights": F.protocol(MM.PROTOCOL)["weights"]["mix"], "interval_wider": WIDER, "halves": list(HALVES),
        "form_and_rule": __doc__.split("\n\n    live/")[0],
        "files": {str(f.relative_to(ROOT)): file_sha(f) for f in (
            HOME / "setting.json", *(HOME / f"{a}.parquet" for a in A.ARMS), A.RP.FORM, A.RP.CARD, MM.MISS, *(E.scored(h) for h in (*WARM, *HALVES)))},
        "code": {c: file_sha(ROOT / c) for c in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection", "question": body["question"],
        "periods": [{"from": "2021-01-01", "until": "2026-01-01"}], "comparisons": len(CANDIDATES), "protocol": body["protocol_sha"], "frozen_before_scoring": True,
        "result": None, "decision": None, "source": "artifacts/stable-base2007/ability/measure-v1", "approximate": False,
        "note": "seen period; development only. A score close to `plain` was looked at once on the same years before this was frozen"})
    return body["protocol_sha"]


def passes(own, late, years, scale, alone, miss):
    v, w = own["versus_base"], lambda z: z["winner_nll"]
    delta, (low, high) = w(v)["delta"], w(v)["ci95"]
    require(low <= delta <= high, "ABILITY_INTERVAL")
    return bool(delta + (high - delta) * WIDER < 0 and all(v[m]["delta"] <= 0 for m in R.METRICS)
                and not any(own[k][m]["ci95"][0] > 0 for k in ("versus_base", "turf", "dirt") for m in R.METRICS)
                and sum(w(z)["delta"] < 0 for z in years.values()) >= 3 and w(late["versus_base"])["delta"] < 0
                and w(scale)["ci95"][1] < 0 and w(alone)["delta"] < 0 and w(miss)["ci95"][1] < 0)


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists(), "ABILITY_OUTPUT_EXISTS")
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    q = data.loc[data.half.isin((*WARM, *HALVES))].reset_index(drop=True)
    old = S.keyed([pd.read_parquet(E.scored(h)) for h in (*WARM, *HALVES)])
    base = S.values(q, "", (*WARM, *HALVES), {"base": old})[0]["base"]
    tables = {a: pd.read_parquet(HOME / f"{a}.parquet") for a in A.ARMS}
    x, half = {a: column(q, tables[a]) if a in tables else None for a in ARMS}, q.half.to_numpy(str)
    weights = {a: {h: learned(q[half < h].reset_index(drop=True), base[half < h], None if x[a] is None else x[a][half < h]) for h in HALVES} for a in ARMS}
    r = R.tape()[0]
    r = r.loc[r.track.ne("obstacle") & r.half.isin(LATE)].reset_index(drop=True)
    out, kept, years, versus, over = {}, {}, {}, {}, {}
    for name, d, prefix, halves in (("foundation_2022_2025", data.loc[data.half.isin(HALVES)].reset_index(drop=True), "", HALVES), ("registered_2024_2025", r, "new_", LATE)):
        s0, h = old.reindex(R._key(d)), d.half.to_numpy(str)
        b = S.values(d, prefix, halves, {"base": s0})[0]["base"]
        s = {"base": s0}
        for a in ARMS:
            z, more = None if x[a] is None else column(d, tables[a]), np.full((len(d), 2), np.nan)
            for k in halves:
                i = h == k
                more[i] = added(d[i].reset_index(drop=True), b[i], None if z is None else z[i], weights[a][k])
            s[a] = pd.DataFrame(s0.to_numpy(float) + more, index=s0.index, columns=s0.columns)
        v, kept[name] = S.values(d, prefix, halves, s)
        out[name] = F.compared(d, v, ("base", *ARMS))
        if not years:
            year = d.half.str[:4].to_numpy()
            years = {a: {y: P.compare(d.loc[year == y].reset_index(drop=True), v["base"][year == y], v[a][year == y])[0] for y in sorted(set(year))} for a in ARMS}
            versus = {a: {c: P.compare(d, v[c], v[a])[0] for c in CONTROLS} for a in CANDIDATES}
            f = MM.miss(d)
            m = {a: MM.moved(d, v[a], f, p["miss_weights"])[0] for a in ("base", *CANDIDATES)}
            over = {a: P.compare(d, m["base"], m[a])[0] for a in CANDIDATES}
    own, late = out["foundation_2022_2025"], out["registered_2024_2025"]
    good = [a for a in CANDIDATES if passes(own[a], late[a], years[a], versus[a]["scale"], versus[a]["own"], over[a])]
    chosen = min(good, key=lambda a: own[a]["versus_base"]["winner_nll"]["delta"]) if good else None
    report = seal({"schema": "stable-base2007-ability-measure-v1", "protocol_sha": p["protocol_sha"], "passed": good, "chosen": chosen, "verdict": "CONTINUE" if good else "CLOSED",
                   "races": int(data.race_id[data.half.isin(HALVES)].nunique()), "races_kept_as_base": kept, "by_year": years, "versus_controls": versus, "over_the_miss_score": over,
                   "weights": {a: {h: [np.round(z, 5).tolist() for z in w] for h, w in v.items()} for a, v in weights.items()}, **out}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.close(ID, "OTHER", {f"{a}:{m}": [v["delta"], *v["ci95"]] for a in CANDIDATES for m, v in own[a]["versus_base"].items()},
             f"goes on: {chosen}" if chosen else "closed in development")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    sub.add_parser("score").add_argument("--output", required=True)
    a = p.parse_args(argv)
    if a.command == "freeze":
        print(freeze())
        return
    r = score(a.output)
    print(r["verdict"], r["chosen"], r["passed"], r["races"], r["races_kept_as_base"])
    for name in ("foundation_2022_2025", "registered_2024_2025"):
        for arm, v in r[name].items():
            print(name, arm, *(f"\n   {k} {P.brief(z)}" for k, z in v.items() if k != "by_half"))
    for arm in ARMS:
        print(arm, r["weights"][arm][HALVES[0]], r["weights"][arm][HALVES[-1]], *(f"\n  {y} {P.brief(v)}" for y, v in r["by_year"][arm].items()))
    for arm in CANDIDATES:
        print(arm, *(f"\n  versus {c} {P.brief(v)}" for c, v in r["versus_controls"][arm].items()), "\n  over the miss score", P.brief(r["over_the_miss_score"][arm]))


if __name__ == "__main__":
    main()
