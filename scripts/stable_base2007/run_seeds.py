"""v44 の後ろの木を、乱数の種を変えて 5 つ学んで平均すると良くなるか(2026-12-23・開発)。

v44 の形(run_years の long_more)= 足し算の点数 + 木の点数。木は、種 7 の 1 組だけで学んでいる(列と行を 7 割ずつ抜き出すので、種で結果が変わる)。

- one(相手):v44 の形そのまま(種 7)。
- mean(案):足し算の点数はそのまま。木の点数を、種 7・101・102・103・104 の 5 つの平均にする。

木の設定・本数(半期ごとに v44 で選んだ本数)・学ぶ年(2012 年〜採点する半期の前)は v44 と同じ。種のほかは何も変えない。
確率の順序が崩れるレースは one の値のままにする。採点は 2022-01〜2025-12(8 半期)。

全部を満たせば合格:
1. 1 着の差の 95% 上端が 0 未満。2 着以内・3 着以内の差の点推定が 0 以下。
2. 全体・芝・ダートのどれでも、3 つの指標の 95% 下端が 0 を超えない。
3. 1 着の差が、4 年のうち 3 年以上で 0 未満。
4. 登録版(v33)の上の 2024〜25 年でも、1 着の差が 0 未満。

参考に、種 1 つずつの形と one の差、2〜5 個の平均の差も出す(合否には使わない)。

    live/.venv/bin/python -m scripts.stable_base2007.run_seeds check                # 種 7 で v44 の点数がそのまま出るか
    live/.venv/bin/python -m scripts.stable_base2007.run_seeds freeze
    live/.venv/bin/python -m scripts.stable_base2007.run_seeds fit --halves 2022-01 ...
    live/.venv/bin/python -m scripts.stable_base2007.run_seeds score --output artifacts/stable-base2007/run-seeds/measure-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, seal

from . import deep_measure as DM
from . import flow_measure as F
from . import place_stage as P
from . import run_deep as D
from . import run_split as S
from . import run_years as Y
from . import second_stage_registered as R
from .build import require

ROOT = vl.ROOT
HOME = ROOT / "artifacts/stable-base2007/run-seeds"
PROTOCOL = ROOT / "docs/validation-ledger/run-seeds-develop-2022-2025.json"
ID = "run-trees-mean-of-five-seeds-2022-2025"
HALVES, LATE, SEEDS = Y.HALVES, Y.LATE, (101, 102, 103, 104)
CODE = (*S.CODE, "scripts/stable_base2007/run_seeds.py")


def boost(seed, x, tree, loss, curve, size, rounds, threads):
    """run_deep.boost with another seed."""
    step = tree.objective(loss, curve, size)
    model = lgb.Booster({**D.TREE, "seed": seed, "objective": "none", "num_threads": threads}, lgb.Dataset(x, label=np.zeros(len(x))))
    for _ in range(rounds):
        model.update(fobj=step)
    return model


def grown(half, seeds, threads=4):
    """(rows of `half`, additive scores n x 2, tree scores {seed: n x 2}) with v44's coefficients and rounds of that half."""
    rows, form, x, t, today = Y.material()
    a, b = np.searchsorted(rows.half.to_numpy(str), [half, half + "~"])
    kept = json.loads((S.COMMON / f"{half}.json").read_text())
    tb, xb = tuple(np.asarray(z[:b]) for z in t), np.asarray(x[:b])
    row, run, pairs = D.pairs(tb, today[:b], tb[3] > 0)
    start, share = {}, {}
    for k, w in kept["coefficients"].items():
        start[k] = S.in_blocks(np.asarray(w), tb, xb)
        share[k] = D.shares(np.asarray(w)[xb.shape[1]:], tb)[row, run]
    del tb
    n = int(np.searchsorted(row, a))  # the pairs are in the order of the rows
    require((row[:n] < a).all() and (row[n:] >= a).all(), "SEEDS_ORDER")
    losses, out = Y.losses(rows.iloc[:a].reset_index(drop=True), np.asarray(form[:a]), np.ones(a)), {}
    for seed in seeds:
        columns = []
        for k in DM.KINDS:
            loss, size, curve = losses[k]
            m = boost(seed, pairs[:n], D.Tree(row[:n], share[k][:n], a), DM.from_(loss, start[k][:a]), curve, size, kept["rounds"][k], threads)
            columns.append(D.Tree(row[n:] - a, share[k][n:], b - a).score(m.predict(pairs[n:], raw_score=True, num_threads=threads)))
        out[seed] = np.column_stack(columns)
        print(dt.datetime.now().strftime("%H:%M:%S"), half, seed, flush=True)
    return rows.iloc[a:b][["race_id", "horse_id", "horse_number"]].astype(str), np.column_stack([start[k][a:] for k in DM.KINDS]), out


def check(half="2024-07", threads=4):
    """v44's own scores must come back from seed 7."""
    q, start, made = grown(half, (D.TREE["seed"],), threads)
    s = S.keyed([pd.read_parquet(S.COMMON / f"{half}.parquet")]).reindex(R._key(q)).to_numpy(float)
    return float(np.abs(start + made[D.TREE["seed"]] - s).max())


def fit(halves, threads=4):
    (HOME / "develop").mkdir(parents=True, exist_ok=True)
    for half in halves:
        f = HOME / "develop" / f"{half}.parquet"
        require(not f.exists(), "SEEDS_FIT_EXISTS")
        q, start, made = grown(half, SEEDS, threads)
        q.assign(**{f"start_{k}": start[:, i] for i, k in enumerate(DM.KINDS)},
                 **{f"{k}_{s}": v[:, i] for s, v in made.items() for i, k in enumerate(DM.KINDS)}).to_parquet(f, index=False)


def freeze(path=PROTOCOL, today=None):
    require(not path.exists() and not HOME.exists(), "SEEDS_PROTOCOL_EXISTS")
    body = seal({
        "schema": "stable-base2007-run-seeds-develop-v1", "frozen": True, "frozen_on": (today or dt.date.today()).isoformat(), "role": "selection",
        "question": "does the mean of five seeds of the trees improve v44's form", "arms": {"candidates": ["mean"], "reference": "one"}, "seeds": [D.TREE["seed"], *SEEDS],
        "halves": list(HALVES), "form_and_rule": __doc__.split("\n\n    live/")[0],
        "files": {str(f.relative_to(ROOT)): file_sha(f) for f in (
            *(Y.HOME / f"{k}.npy" for k in Y.PARTS), Y.HOME / "rows.parquet", *(S.COMMON / f"{h}.{e}" for h in HALVES for e in ("json", "parquet")))},
        "code": {p: file_sha(ROOT / p) for p in CODE},
    }, "protocol_sha")
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
    vl.register({
        "id": ID, "recorded": body["frozen_on"], "family": "stable-flat", "surfaces": ["turf", "dirt"], "role": "selection", "question": body["question"],
        "periods": [{"from": "2012-01-01", "until": "2026-01-01"}], "comparisons": 1, "protocol": body["protocol_sha"], "frozen_before_scoring": True,
        "result": None, "decision": None, "source": "artifacts/stable-base2007/run-seeds/measure-v1", "approximate": False, "note": "seen period; development only"})
    return body["protocol_sha"]


def arms(one, table):
    """{arm: scores (win, place)}: `one` (v44's own), the mean of the first 2..5 seeds, and each new seed alone. `mean` is all five."""
    start = table[[f"start_{k}" for k in DM.KINDS]].to_numpy(float)
    each = [one.to_numpy(float) - start, *(table[[f"{k}_{s}" for k in DM.KINDS]].to_numpy(float) for s in SEEDS)]
    made = {f"first_{n}": np.mean(each[:n], axis=0) for n in range(2, len(each))} | {"mean": np.mean(each, axis=0)} | dict(zip((f"seed_{s}" for s in SEEDS), each[1:], strict=True))
    return {"base": one, **{a: pd.DataFrame(start + z, index=one.index, columns=one.columns) for a, z in made.items()}}


def passes(own, late, years):
    v = own["versus_base"]
    return bool(v["winner_nll"]["ci95"][1] < 0 and all(v[m]["delta"] <= 0 for m in R.METRICS)
                and not any(own[k][m]["ci95"][0] > 0 for k in ("versus_base", "turf", "dirt") for m in R.METRICS)
                and sum(z["winner_nll"]["delta"] < 0 for z in years.values()) >= 3 and late["versus_base"]["winner_nll"]["delta"] < 0)


def score(output):
    p, output = F.protocol(PROTOCOL), Path(output).resolve()
    require(not output.exists(), "SEEDS_OUTPUT_EXISTS")
    data, _ = P.frame()
    data["track"] = data.track_code.map({1: "turf", 2: "dirt"})
    data = data.loc[data.half.isin(HALVES)].reset_index(drop=True)
    one = S.keyed([pd.read_parquet(S.COMMON / f"{h}.parquet") for h in HALVES])
    table = pd.concat([pd.read_parquet(HOME / "develop" / f"{h}.parquet") for h in HALVES], ignore_index=True)
    table = table.set_index(R._key(table)).reindex(one.index)
    scores = arms(one, table)
    v, kept = S.values(data, "", HALVES, scores)
    own, year = F.compared(data, v, ("base", "mean"))["mean"], data.half.str[:4].to_numpy()
    years = {y: P.compare(data.loc[year == y].reset_index(drop=True), v["base"][year == y], v["mean"][year == y])[0] for y in sorted(set(year))}
    r = R.tape()[0]
    r = r.loc[r.track.ne("obstacle") & r.half.isin(LATE)].reset_index(drop=True)
    late = F.compared(r, S.values(r, "new_", LATE, {k: scores[k] for k in ("base", "mean")})[0], ("base", "mean"))["mean"]
    good = passes(own, late, years)
    report = seal({"schema": "stable-base2007-run-seeds-measure-v1", "protocol_sha": p["protocol_sha"], "passed": good, "races": int(data.race_id.nunique()),
                   "races_kept_as_base": kept, "foundation_2022_2025": own, "registered_2024_2025": late, "by_year": years,
                   "others": {a: P.compare(data, v["base"], v[a])[0] for a in scores if a not in ("base", "mean")}}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.close(ID, "OTHER", {f"mean:{m}": [z["delta"], *z["ci95"]] for m, z in own["versus_base"].items()}, "goes on: mean" if good else "closed in development")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    sub.add_parser("freeze")
    sub.add_parser("fit").add_argument("--halves", required=True, nargs="+", choices=HALVES)
    sub.add_parser("score").add_argument("--output", required=True)
    a, threads = p.parse_args(argv), int(os.environ.get("OMP_NUM_THREADS", 4))
    if a.command == "check":
        print("largest difference", check(threads=threads))
    elif a.command == "freeze":
        print(freeze())
    elif a.command == "fit":
        F.protocol(PROTOCOL)
        fit(a.halves, threads)
    else:
        r = score(a.output)
        print("PASSED" if r["passed"] else "CLOSED", r["races"], r["races_kept_as_base"])
        for name in ("foundation_2022_2025", "registered_2024_2025"):
            print(name, *(f"\n   {k} {P.brief(z)}" for k, z in r[name].items() if k != "by_half"))
        print(*(f"  {k} {P.brief(v)}" for k, v in (*r["by_year"].items(), *r["others"].items())), sep="\n")


if __name__ == "__main__":
    main()
