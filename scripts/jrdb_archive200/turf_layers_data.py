"""Create the dated, price-free correction history and cached JRDB designs."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import turf_transfer_chain as prev
from .turf_transfer_chain import a, KEYS, LABELS, HEADS

OUT = prev.OUT.with_name("turf-layers-v1")
PLAN = Path(__file__).with_name("turf_layers.json")


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def annual(year):
    w = dict(np.load(prev.OUT / f"{year}.npz"))
    w["v15_ledger"] = pd.read_parquet(prev.OUT / f"{year}-ledger.parquet")
    return w


def dated(pins):
    receipt = json.loads((prev.OUT / "production_recipe.json").read_text())
    for path, digest in receipt["pins"].items():
        if Path(path).parent == prev.OUT:
            assert a.c.file_sha(Path(path)) == digest
            pins[path] = digest
    panels, _, _, _, _ = a.previous._sources(pins)
    rows = []
    for year in range(2018, 2027):
        if 2021 <= year <= 2023:
            p = panels[str(year)]
            data = a._with_predictions(p.rows[[*KEYS, *LABELS]], p.p, "v7_control")
        else:
            data = pd.read_parquet(prev.OUT / f"{year}.parquet")
        rows.append(data[[*KEYS, *LABELS, *["v7_control_" + h for h in HEADS]]])
    root = a.flat._order(pd.concat(rows, ignore_index=True))
    assert not root.duplicated(KEYS).any()
    root["training_anchor"] = root.race_date.str[:4] + np.where(
        root.race_date.str[5:7].lt("07"), "-01-01", "-07-01"
    )
    return a._with_predictions(root, a._forecast(root, "v7_control"), "raw_control")


@threadpool_limits.wrap(limits=1)
def main():
    OUT.mkdir(exist_ok=True)
    pins = {
        str(p.resolve()): a.c.file_sha(p)
        for p in [PLAN, Path(__file__), Path(prev.__file__)]
    }
    (OUT / "protocol.json").write_bytes(PLAN.read_bytes())
    root = dated(pins)
    print(root.groupby(root.race_date.str[:4]).race_id.nunique(), flush=True)
    ctx = prev.Context(True, root, pins)
    full = prev.panelize(root, a._forecast(root, "v7_control"))
    cfg = a.v16.RECIPE
    x16 = a.v16.research._features(full, ctx.cards, ctx.facts)[cfg["half_life"]][
        cfg["family"]
    ]
    history = []
    audit = {}
    for year in range(2019, 2027):
        y = str(year)
        idx = np.flatnonzero(root.race_date.str.startswith(y))
        print(y, flush=True)
        if year < 2024:
            old = np.flatnonzero(root.race_date.str.startswith(str(year - 1)))
            w = prev.fit_front(ctx, old, full.p[old])
        else:
            w = annual(year)
            np.testing.assert_allclose(ctx.x10[idx], w["x10"], rtol=0, atol=1e-10)
        vals, s14 = prev.apply_front(ctx, idx, False, w)
        if year == 2019:
            s15 = s14
        else:
            if year < 2024:
                w["v15_fit"], w["v15_ledger"] = a._fit_v15(
                    pd.concat(history, ignore_index=True), y
                )
            s15, held, _ = a._v15_apply(s14, w["v15_ledger"], w["v15_fit"])
            assert not held
        history.append(s14)
        for key, values in [
            ("p10", vals["v10"]),
            ("p14", vals["v14"]),
            ("p15", a._forecast(s15)),
        ]:
            root.loc[idx, [key + "_" + h for h in HEADS]] = values
        if year >= 2024:
            prev.apply_back(ctx, idx, vals, s14, w)
            if year < 2026:
                witness = a._forecast(
                    pd.read_parquet(prev.OUT / f"{y}.parquet"), "witness"
                )
            else:
                witness = a._forecast(
                    a._year(pd.read_parquet(prev.OUT / "production_recipe.parquet"), y),
                    "corrected_control",
                )
            audit[y] = a._assert_vectors(vals["corrected"], witness)
            root.loc[idx, ["final_" + h for h in HEADS]] = vals["corrected"]
    # Dated pair evidence, stored separately from the parent-dependent design.
    keys = np.array(sorted(ctx.cache))
    counts = np.array([ctx.cache[k][0].size for k in keys])
    flat = [np.concatenate([ctx.cache[k][j].ravel() for k in keys]) for j in range(2)]
    np.savez(
        OUT / "design.npz",
        keys=keys,
        counts=counts,
        w=flat[0],
        obs=flat[1],
        x10=ctx.x10,
        x16=x16,
    )
    root.to_parquet(OUT / "base.parquet", index=False)
    ctx.cards.to_parquet(OUT / "cards.parquet", index=False)
    save(
        "source.json",
        dict(
            pins=pins,
            witness_gap=audit,
            files={
                f: a.c.file_sha(OUT / f)
                for f in ["design.npz", "base.parquet", "cards.parquet"]
            },
        ),
    )


if __name__ == "__main__":
    main()
