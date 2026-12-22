"""Recreate missing v24 foundation vintages. Do not refit different roots per arm."""

from unittest.mock import patch
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts.jrdb_archive200 import step23_market_dirt as m

f, a = m.frozen, m.witness
c, flat = m.c, m.flat
out = f.OUT.parent / "rolling-surfaces-v1" / "dirt"
out.mkdir(exist_ok=True, parents=True)
keys, labels, heads = f.KEYS, f.LABELS, f.HEADS


@threadpool_limits.wrap(limits=1)
def run():
    pins = {}
    directions = flat.production._doc(
        f.turn.OUT / "coverage-audit.json", "audit_sha", pins
    )["fixed_pre_training_venue_turn"]
    config = f.parent.train.policy()
    base = f.parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    spec = {
        **base,
        "numeric": [
            *base["numeric"],
            *f.peer.FEATURES,
            *f.v20.FEATURES.values(),
            *f.ukc.AGE,
        ],
        "categorical": [k for k in base["categorical"] if k not in f.v20.ROLES],
    }
    spec_turn = {**spec, "numeric": [*spec["numeric"], *f.turn.FEATURES]}
    data = out / "projected.parquet"
    if not data.exists():
        print("loading", flush=True)
        with patch.multiple(f, YEAR=2025, STOP="2026-01-01"):
            train, people, ledger, _, _ = f._training_source(pins, directions)
        print("projection", len(train), flush=True)
        target = f._project(train, people, ledger, directions)
        target.to_parquet(data, index=False)
        c.write(out / "projection.json", dict(inputs=pins, sha=c.file_sha(data)))
    else:
        doc = c.read(out / "projection.json")
        assert c.file_sha(data) == doc["sha"]
        pins.update(doc["inputs"])
        target = pd.read_parquet(data)
    from scripts.jrdb_archive200 import stable_goal_annual_dirt_latest_stock as stock

    g = stock.graph
    source = g.p.forecast.dirt.t.HISTORY
    reg = flat.production._doc(g.p.INPUT / "report.json", "report_sha", pins)
    truth = g.sources._archive(
        source,
        reg["sources"][str(source)],
        pins,
        columns=[*keys, *labels],
        filters=[("track_code", "=", 2), ("race_date", ">=", "2023-01-01")],
    )
    held = target.loc[target.track_code.eq(2) & target.race_date.ge("2023-01-01")]
    complete = held.merge(
        truth, on=keys, validate="one_to_one", suffixes=("", "_actual")
    )
    assert len(complete) == len(held)
    pd.testing.assert_series_equal(
        complete.finish_order,
        complete.finish_order_actual,
        check_dtype=False,
        check_names=False,
    )
    for stamp in pd.date_range("2023-01-01", "2025-07-01", freq="2QS-JAN"):
        anchor = stamp.date()
        path = out / (str(anchor) + "-v24.parquet")
        if path.exists() and path.with_suffix(".json").exists():
            continue
        bounds = f.parent.train.period(anchor, config)
        learn, tune = f.parent.train._split(
            target, "flat", bounds, config, target.race_date.max()
        )
        rows = f.fitting._rows_for_fold(complete, bounds)
        print(anchor, len(learn), len(tune), len(rows), flush=True)
        models = []
        for kind, gate, contract in [
            ("root", None, spec),
            ("turn", f._gate, spec_turn),
            ("exposure", a.gate.novice_fields, spec),
        ]:
            left, right = (
                flat._order(z.loc[gate(z)]) if gate else z for z in (learn, tune)
            )
            models.append(f.peer._fit_components(left, right, contract, anchor, pins))
            print(anchor, kind, len(left), flush=True)
        result = a._mix(rows, *models)
        pd.testing.assert_frame_equal(
            result,
            a._mix(rows.assign(**f.parent.ODDS_PROBES), *models),
            check_exact=True,
        )
        result.to_parquet(path, index=False)
        c.write(
            path.with_suffix(".json"),
            dict(
                bounds=bounds,
                latest=tune.race_date.max(),
                forecast=rows.race_date.min(),
                sha=c.file_sha(path),
                inputs=pins,
                odds_probe=True,
                code=c.file_sha(__file__),
            ),
        )


if __name__ == "__main__":
    run()
