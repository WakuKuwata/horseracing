"""Dirt stage-specific heads for 2022/23, trained without race-day market information."""

from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import dirt_direct as direct, gap_fit_dirt_root as root

OUT = root.OUT.parents[1] / "gap-five-v1/dirt"
c, K, H = root.c, root.K, root.H
ARMS = {"four": (0,), "five": (1, 2), "four_plain": (0,), "five_plain": (1, 2)}
EXTRAS = {"four": root.SLOPE, "five": root.ENTRY, "four_plain": [], "five_plain": []}


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    rows, sha = root.source("both")
    assert (
        sha["extra"]
        == c.sealed(c.read(root.EXTRA.with_suffix(".json")), "input_sha")["sha"]
    )
    config = direct.train.policy()
    contract = direct.root.contracts({}, config)[0][2]
    for year in ("2023", "2022"):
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
