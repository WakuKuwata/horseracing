"""障害の v9 の係数を、学び直さず次の半期へ延長するとどうなるかを過去で測る(2026-12-22)。

2027 年前半の障害は、7 月版の v8 と v9 をそのまま使う案。ここでは v9 の段の係数だけを 1 つ前の半期のものに替える
(土台の v8 はその半期に学び直した値のまま。v8 自体の延長の影響はここには入らない)。

- 採点する半期は 2024-07〜2026-07 の 5 つ。レースは平地の 1/20 ほどしかないので、小さな差は決められない。
- 決め方(採点の前に固定):延長した v9 が v8 に対して、1 着の点推定で悪くならず、どの指標でも悪化が確定
  (95% 区間の下端が 0 より上)しなければ、延長を採る。
- 同じ関数にその半期の係数を渡すと、保存済みの v9 と一致すること(1e-9)を先に確かめる。

    live/.venv/bin/python -m scripts.stable_rollover2027.obstacle_extension_check --output artifacts/stable-rollover2027/obstacle-extension-check-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha, require, seal

from .extension_check import ANCHORS, OUT3, _following

ID = "obstacle-v9-layer-extended-one-half"
K = ["race_date", "race_id", "horse_id", "horse_number"]


@threadpool_limits.wrap(limits=1)
def values(job):
    """v9's values of one scored half under the coefficients of the half `used`."""
    from horseracing_training import field_anchor as a

    from scripts.hurdle_rolling import history, model, train

    scored, used = job
    proof, gate, _ = train.approved()
    prepared, study = a.prepare(history.build({})), train.study
    z = pd.read_parquet(study.pool.OUT / "panel.parquet")
    base = pd.read_parquet(study.inp.b.OUT / "panel.parquet", columns=[*study.n.K, *OUT3])
    pd.testing.assert_frame_equal(z[study.n.K], base[study.n.K])
    z[OUT3] = base[OUT3]
    q = z.loc[z.race_date.between(scored, _following(scored), inclusive="left")].reset_index(drop=True)
    models, params = train.pack(used, proof, gate), train.export.export_anchor(used)
    done = []
    for _, field in q.groupby("race_id", sort=False):
        frame = a.features(field, prepared)
        raw = q.loc[field.index, OUT3].to_numpy(float)
        try:
            out = model.predict(frame, a.anchor(frame, raw, params), models)
        except ValueError as error:  # production then keeps v8 for the race
            require(str(error) == "HURDLE_FIELD_JOINT_CONVERGENCE", "EXTENSION_OBSTACLE_ERROR")
            print("kept as v8:", scored, used, field.race_id.iloc[0], flush=True)
            out = raw.copy()
        if len(field) < 8:
            out[:, 2] = out[:, 1]
        done.append(field[["race_id", "horse_id"]].assign(**dict(zip(OUT3, out.T, strict=True))))
    return pd.concat(done, ignore_index=True)


def main(argv=None):
    from scripts.stable_base2007 import second_stage_registered as R

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True)
    output = p.parse_args(argv).output.resolve()
    require(not output.exists(), "EXTENSION_OUTPUT_EXISTS")
    own = [(k, k) for k in ANCHORS[1:]]
    extended = list(zip(ANCHORS[1:], ANCHORS[:-1], strict=True))
    with ProcessPoolExecutor(max_workers=5) as pool:
        parts = list(pool.map(values, own + extended))
    table, shas = R.tape()
    table = table.loc[table.track.eq("obstacle") & table.half.ne("2024-01")].reset_index(drop=True)
    want = table.race_id.astype(str) + "#" + table.horse_id.astype(str)

    def lined(frames):
        f = pd.concat(frames, ignore_index=True)
        key = f.race_id.astype(str) + "#" + f.horse_id.astype(str)
        require(not key.duplicated().any(), "EXTENSION_DUPLICATES")
        return f.set_index(key)[OUT3].reindex(want).to_numpy(float)

    mine, ext = lined(parts[:5]), lined(parts[5:])
    old, new = (table[[f"{arm}_{h}" for h in R.HEADS]].to_numpy(float) for arm in ("old", "new"))
    gap = float(np.abs(mine - new).max())
    print("own coefficients vs saved v9:", gap, "races", table.race_id.nunique(), flush=True)
    require(np.isfinite(ext).all() and gap < 1e-9, "EXTENSION_DOES_NOT_REPRODUCE")
    entry = next((e for e in vl.read()["entries"] if e["id"] == ID), None)
    if entry is None:  # a run that stopped before scoring has registered it already
        vl.register({
        "id": ID, "recorded": dt.date.today().isoformat(), "family": "stable-obstacle", "surfaces": ["obstacle"],
        "role": "diagnostic", "question": "v9's layer with the previous half-year's coefficients vs v8 (and vs refitted v9)",
        "periods": [{"from": "2024-07-01", "until": "2026-11-02"}], "comparisons": 2, "protocol": None,
        "frozen_before_scoring": True, "result": None, "decision": None, "source": str(output.relative_to(vl.ROOT)),
        "approximate": False, "note": "rule fixed in the module's docstring before scoring; seen period; v8 itself is not extended",
    })

    def compare(before):
        t = table[[*K, "half", "track", *R.LABELS]].copy()
        for i, h in enumerate(R.HEADS):
            t[f"now_{h}"], t[f"cand_{h}"] = before[:, i], ext[:, i]
        return R.stage2.compare(t)

    result = {"extended_vs_v8": compare(old), "extended_vs_refit": compare(new)}
    against = result["extended_vs_v8"]
    passed = against[R.METRICS[0]]["delta"] <= 0 and all(against[m]["ci95"][0] <= 0 for m in R.METRICS)
    report = seal({"schema": "stable-rollover2027-obstacle-extension-check-v1", "tape": shas, "races": int(table.race_id.nunique()),
                   "code": {"scripts/stable_rollover2027/obstacle_extension_check.py": file_sha(__file__)},
                   "reproduction_gap": gap, "passed": passed, "result": result}, "report_sha")
    ArtifactStore(output).write_json("report.json", report)
    vl.close(ID, "OTHER" if passed else "NOT_CONFIRMED", {m: [x["delta"], *x["ci95"]] for m, x in against.items()},
             "extend v9's 2026-07 layer into 2027-H1" if passed else "do not extend v9's layer")
    for name, r in result.items():
        print(name, {m: [round(x["delta"], 5), *[round(y, 5) for y in x["ci95"]]] for m, x in r.items()})
    print("passed", passed)


if __name__ == "__main__":
    main()
