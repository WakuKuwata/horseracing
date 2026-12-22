"""Earlier PL heads for independent end5 check."""

from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .dirt_direct import OUT as DIRECT, K, c, root, train, stage_loss, score

OUT = DIRECT.parent / "rolling-dirt-end5-v1/history"


def rootfits():
    OUT.mkdir(exist_ok=True, parents=True)
    assert (
        c.file_sha(root.out / "projected.parquet")
        == c.read(root.out / "projection.json")["sha"]
    )
    original = c.sealed(c.read(DIRECT / "stage.json"), "stage_sha")
    receipt = c.seal(
        dict(
            arm="end5",
            fraction=0.05,
            source="Three-year Jan/July correction refits, full 2022-2023 evaluation. 2019-20 legacy inputs shared for warmup. Compare v33 and joint5. Strict lower all and by year. No same-day quotes.",
            dates="2022 only",
            parent=original["stage_sha"],
            code=c.file_sha(Path(__file__)),
        ),
        "plan_sha",
    )
    plan = OUT / "confirm-plan.json"
    if plan.exists():
        assert c.read(plan) == receipt
    else:
        c.write(plan, receipt)
    config = train.policy()
    spec = root.contracts({}, config)[0][2]
    features = spec["numeric"] + spec["categorical"]
    assert features == original["features"]
    assert not set(features) & set(root.f.parent.ODDS_PROBES)
    fields = K + ["finish_order"] + features
    outputs = []
    records = {}
    year = 2022
    rows = pd.read_parquet(root.out / "projected.parquet", columns=fields)
    test = rows[rows.track_code.eq(2) & rows.race_date.str.startswith("2022")]
    assert test.race_id.nunique() > 1400
    through = rows.race_date.max()
    for month in [1, 7]:
        day = pd.Timestamp(year, month, 1).date()
        rules = train.period(day, config)
        key = rules["anchor"]
        fit, tune = train._split(rows, "flat", rules, config, through)
        target = test[
            test.race_date.between(key, rules["next_anchor"], inclusive="left")
        ]
        assert (
            fit.race_date.max()
            < tune.race_date.min()
            <= tune.race_date.max()
            <= rules["results_through"]
            < target.race_date.min()
        )
        assert len(fit) > 0 and target.race_id.nunique() > 0
        report = dict(
            bounds=rules,
            learn=len(fit),
            calibration=len(tune),
            first=fit.race_date.min(),
            last=tune.race_date.max(),
            evaluation=target.race_date.min(),
            test=len(target),
            races=target.race_id.nunique(),
            heads={},
        )
        block = target[K + ["finish_order", "field_size"]].copy()
        feed = target[K + features]
        for ix in (0, 1, 2):
            model, meta = train._fit_flat(
                fit, tune, spec, day, objective=stage_loss(fit, ix)
            )
            assert model.feature_name() == features
            outpath = OUT / f"{key}-p{ix + 1}.txt"
            model.save_model(str(outpath))
            c.write(outpath.with_suffix(".json"), meta)
            logits = score(model, meta, feed, ix)
            for v in (1.1, 999.9):
                probe = feed.assign(
                    **{k: v for k in set(root.f.parent.ODDS_PROBES) | {"odds10_place"}}
                )
                np.testing.assert_array_equal(logits, score(model, meta, probe, ix))
            block[f"logit{ix + 1}"] = logits
            report["heads"][str(ix + 1)] = dict(
                model=c.file_sha(outpath),
                spec=c.file_sha(outpath.with_suffix(".json")),
                temperature=meta["temperatures"][ix],
            )
            print(key, ix + 1, len(fit), len(tune), len(target), flush=True)
        outputs.append(block)
        records[key] = report
    path = OUT / "confirm-stage.parquet"
    pd.concat(outputs, ignore_index=True).to_parquet(path, index=False)
    c.write(
        OUT / "confirm-stage.json",
        c.seal(
            dict(
                folds=records,
                features=features,
                sha=c.file_sha(path),
                plan=c.file_sha(plan),
                odds_invariant=True,
            ),
            "stage_sha",
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        rootfits()
