"""Dirt stage-specific heads for 2024/25, trained without race-day market information."""

from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import dirt_direct as direct, gap_fit_dirt_root as root

OUT = root.OUT.parents[1] / "four-check-v1/dirt"
c, K, H = root.c, root.K, root.H
ARMS = {"plain": (0,), "locked": (0,), "combo": (1, 2)}
EXTRAS = {"plain": [], "locked": root.SLOPE, "combo": []}


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    path = root.r.out / "projected.parquet"
    extra = OUT.parent / "inputs.parquet"
    sha = {"projection": c.file_sha(path), "extra": c.file_sha(extra)}
    assert sha["projection"] == c.read(path.with_name("projection.json"))["sha"]
    assert sha["extra"] == c.sealed(c.read(extra.with_suffix(".json")), "input_sha")["sha"]
    rows = pd.read_parquet(path, filters=[("race_date", "<", "2026-01-01")])
    extras = pd.read_parquet(extra, columns=K + root.SLOPE)
    assert extras.cyb_course_slope.dropna().isin([0, 1]).all()
    joined = rows.merge(extras, on=K, how="left", indicator=True, validate="1:1")
    assert joined.pop("_merge").eq("both").all()
    np.testing.assert_array_equal(rows[K], joined[K])
    rows = joined
    config = direct.train.policy()
    contract = direct.root.contracts({}, config)[0][2]
    for year in ("2024", "2025"):
        for mo in ("01", "07"):
            key = f"{year}-{mo}-01"
            day = pd.Timestamp(key).date()
            rules = direct.train.period(day, config)
            fit, tune = direct.train._split(
                rows, "flat", rules, config, rows.race_date.max()
            )
            test = rows[
                rows.track_code.eq(2)
                & rows.race_date.between(key, rules["next_anchor"], inclusive="left")
            ]
            assert (
                fit.race_date.max()
                < tune.race_date.min()
                <= tune.race_date.max()
                <= rules["results_through"]
                < test.race_date.min()
            )
            output = test[K + ["field_size"]].copy()
            report = dict(
                source=sha,
                code=c.file_sha(Path(__file__)),
                rules=rules,
                first=fit.race_date.min(),
                last=fit.race_date.max(),
                calibration=tune.race_date.max(),
                races=test.race_id.nunique(),
                n_fit=len(fit),
                n_tune=len(tune),
                n_test=len(test),
                models={},
            )
            for arm, stages in ARMS.items():
                spec = {**contract, "numeric": contract["numeric"] + EXTRAS[arm]}
                names = spec["numeric"] + spec["categorical"]
                probes = set(direct.root.f.parent.ODDS_PROBES) | {"odds10_place"}
                assert not set(names).intersection(probes)
                feed = test[K + names]
                for idx in stages:
                    tag = f"{arm}_{idx + 1}"
                    model, meta = direct.train._fit_flat(
                        fit, tune, spec, day, objective=direct.stage_loss(fit, idx)
                    )
                    assert model.feature_name() == names
                    path = OUT / (key + "-" + tag + ".txt")
                    model.save_model(str(path))
                    c.write(path.with_suffix(".json"), meta)
                    score = direct.score(model, meta, feed, idx)
                    for val in (1.1, 999.9):
                        probe = feed.assign(**{k: val for k in probes})
                        np.testing.assert_array_equal(
                            score, direct.score(model, meta, probe, idx)
                        )
                    output[tag] = score
                    counts = dict(
                        zip(names, model.feature_importance().tolist(), strict=True)
                    )
                    splits = {k: counts[k] for k in EXTRAS[arm]}
                    report["models"][tag] = dict(
                        sha=c.file_sha(path),
                        spec=c.file_sha(path.with_suffix(".json")),
                        splits=splits,
                    )
                    print(key, tag, splits, flush=True)
            path = OUT / (key + ".parquet")
            output.to_parquet(path, index=False)
            c.write(
                path.with_suffix(".json"),
                c.seal(
                    dict(**report, sha=c.file_sha(path), odds_invariant=True),
                    "stage_sha",
                ),
            )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
