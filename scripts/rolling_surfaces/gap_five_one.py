"""Turf conditional second- and third-place trees with a fixed winner distribution."""

from datetime import date
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits

from .gap_fit_turf import read_train, add_features, INPUT, K, c, PROBE, e, EXTRA, study
from .dirt_direct import stage_loss, score

OUT = study.AR / "gap-five-v1/one"
ARMS = {"one": EXTRA["both"], "plain": []}
STAMPS = ["2023-01-01", "2023-07-01", "2022-01-01", "2022-07-01"]
STREAM = "all_rival_and_pace"
WEIGHT = 0.25


@threadpool_limits.wrap(limits=1)
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = e.train.policy()
    cfg = {**cfg, "history_from": {**cfg["history_from"], "flat": "2007-01-01"}}
    pins = {}
    rows, arch = read_train(pins)
    rows = add_features(rows[rows.track_code.eq(1)].reset_index(drop=True), pins)
    assert (
        pins[str(INPUT)]
        == c.sealed(c.read(INPUT.with_suffix(".json")), "input_sha")["sha"]
    )
    spec = arch[STREAM]
    for key in STAMPS:
        day = date.fromisoformat(key)
        window = e.train.period(day, cfg)
        fit, cal = e.train._split(rows, "flat", window, cfg, rows.race_date.max())
        test = rows[
            rows.race_date.between(key, window["next_anchor"], inclusive="left")
        ]
        assert (
            fit.race_date.max()
            < cal.race_date.min()
            <= cal.race_date.max()
            <= window["results_through"]
            < test.race_date.min()
        )
        out = test[K + ["field_size"]].copy()
        meta = dict(
            window=window,
            first=fit.race_date.min(),
            last=fit.race_date.max(),
            nfit=len(fit),
            first_cal=cal.race_date.min(),
            last_cal=cal.race_date.max(),
            ncal=len(cal),
            test=test.race_date.min(),
            n=len(test),
            races=test.race_id.nunique(),
            stream=STREAM,
            weight=WEIGHT,
            inputs=pins,
            code=c.file_sha(__file__),
            models={},
        )
        for arm, extra in ARMS.items():
            contract = dict(spec, numeric=spec["numeric"] + extra)
            features = contract["numeric"] + contract["categorical"]
            assert not set(features).intersection(PROBE)
            feed = test[K + features]
            for index in (1, 2):
                start = monotonic()
                model, info = e.train._fit_flat(
                    fit, cal, contract, day, objective=stage_loss(fit, index)
                )
                assert model.feature_name() == features
                name = arm + "_logit" + str(index + 1)
                path = OUT / (key + "-" + name + ".txt")
                model.save_model(str(path))
                c.write(path.with_suffix(".json"), info)
                y = score(model, info, feed, index)
                assert np.isfinite(y).all()
                for value in (1.1, 999.9):
                    fake = feed.assign(**dict.fromkeys(PROBE, value))
                    np.testing.assert_array_equal(y, score(model, info, fake, index))
                out[name] = y
                splits = dict(
                    zip(features, model.feature_importance().tolist(), strict=True)
                )
                meta["models"][name] = dict(
                    sha=c.file_sha(path),
                    spec=c.file_sha(path.with_suffix(".json")),
                    temperature=info["temperatures"][index],
                    splits={k: splits[k] for k in extra},
                )
                print(
                    key,
                    name,
                    round(monotonic() - start, 1),
                    meta["models"][name]["splits"],
                    flush=True,
                )
        file = OUT / (key + ".parquet")
        out.to_parquet(file, index=False)
        meta.update(sha=c.file_sha(file), odds_invariant=True)
        c.write(file.with_suffix(".json"), c.seal(meta, "fit_sha"))


if __name__ == "__main__":
    main()
