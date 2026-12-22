"""Refit stage 1 on the archived v24 flat root projections."""

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import age_root as root, dirt_second as prior

c, K, EVENTS, cols = prior.c, prior.K, prior.EVENTS, prior.cols
train = root.f.parent.train
refine = train.flat.refinement
rank = refine.rank
OUT = prior.OUT.parent / "rolling-dirt-win33-v1"
PLAN = dict(
    dates="2023 check and 2024-01-01 to 2026-11-01, eight rolling half years, 2016+ from v24 before corrections",
    objectives="LightGBM, PL winner only, temperature calibration",
    architecture="Flat root projection only. v33 = direct_fixed_10; ratio offset correction stabilized over 2, 4, 6 fits with 50/100 percent; win-only redistribution and upstream replay with/without stabilization.",
    blends=[5, 10, 20, 30, 100],
    upstream=[10, 20, 30],
    decision="Compare 2024, 2025, 2026 YTD, all, 2025+, late from July 2025 and trailing year. Require lower top2, place, group overall, win NLL or unchanged win, and lower late exact second group error vs v33. Report strict 3 score improvement separately. 2023 secondary for direct predictions.",
    direct="Weight raw winner scores at 5,10,20,30,100 percent on win margin (field step limited by top2). Also blend the full winner,second,third PL forecast at 5,10,20,30 percent.",
    policy="No same-day prices, fields below eight unchanged, no deployment.",
)


def freeze():
    OUT.mkdir(exist_ok=True)
    old = c.sealed(c.read(prior.OUT / "fits.json"), "fit_sha")
    assert (
        old["sha"] == c.file_sha(prior.OUT / "predictions.parquet")
        and old["odds_invariant"]
    )
    raw = c.read(root.out / "projection.json")
    modern = c.sealed(c.read(root.OUT / "source.json"), "source_sha")
    sources = {
        str(root.out / "projected.parquet"): raw["sha"],
        **{
            str(root.OUT / (tag + ".parquet")): sha
            for tag, sha in modern["files"].items()
        },
    }
    for path, sha in sources.items():
        assert c.file_sha(path) == sha
    receipt = c.seal(
        dict(
            plan=PLAN,
            code=c.file_sha(Path(__file__)),
            sources=sources,
            prior=old["fit_sha"],
        ),
        "plan_sha",
    )
    p = OUT / "plan.json"
    if p.exists():
        assert c.read(p) == receipt
    else:
        c.write(p, receipt)
    return modern


def stage_loss(rows, idx):
    ranks, counts, starts, stages = rank._stage_layout(rows)
    risk, y = stages[idx]

    def loss(score, dataset):
        assert np.array_equal(dataset.get_label(), ranks)
        p = rank._stage_prob(score, risk, counts, starts)
        return p - y, np.maximum(p * (1 - p), rank.race.PROFILE["hessian_floor"])

    return ranks, loss


def score(model, spec, target, idx):
    offset = refine._offset(target)
    x = train.design_matrix(target, spec)
    return (model.predict(x, raw_score=True, num_threads=1) + offset) / spec[
        "temperatures"
    ][idx]


def rootfits():
    modern = freeze()
    config = train.policy()
    spec = root.contracts({}, config)[0][2]
    features = spec["numeric"] + spec["categorical"]
    assert not set(features) & set(root.f.parent.ODDS_PROBES)
    fields = K + ["finish_order"] + features
    outputs = []
    records = {}
    for year in [2024, 2025, 2026, 2023]:
        if year in (2024, 2023):
            rows = pd.read_parquet(root.out / "projected.parquet", columns=fields)
            test = rows[rows.track_code.eq(2)]
            through = rows.race_date.max()
        if year == 2026:
            rows = pd.read_parquet(root.OUT / "train.parquet", columns=fields)
            test = pd.read_parquet(root.OUT / "test.parquet", columns=fields)
            through = modern["through"]
        assert test.track_code.eq(2).all()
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
            for ix in (0,):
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
                        **{
                            k: v
                            for k in set(root.f.parent.ODDS_PROBES) | {"odds10_place"}
                        }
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
        if year == 2026:
            pd.concat(outputs, ignore_index=True).to_parquet(
                OUT / "main.parquet", index=False
            )
    path = OUT / "stage.parquet"
    pd.concat(outputs, ignore_index=True).to_parquet(path, index=False)
    c.write(
        OUT / "stage.json",
        c.seal(
            dict(
                folds=records,
                features=features,
                sha=c.file_sha(path),
                plan=c.file_sha(OUT / "plan.json"),
                odds_invariant=True,
            ),
            "stage_sha",
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        rootfits()
