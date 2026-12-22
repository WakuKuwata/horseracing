"""Fit the January 2023 missing foundation vintage under the locked recipe."""

from datetime import date
from pathlib import Path
from threadpoolctl import threadpool_limits
from . import stable_goal_annual_turf_early as e
from . import turf_layers as fit

a = e.annual
PLAN = Path(__file__).with_name("turf_three_year_2023.json")
OUT = fit.OUT.with_name("turf-three-year-2023-v1")


def lock():
    doc = e.c.read(PLAN)
    prior = fit.OUT / "all_3.json"
    assert e.c.file_sha(prior) == doc["previous_fit_sha"]
    receipt = e.c.read(prior)
    assert (
        receipt["source"]
        == doc["previous_source_sha"]
        == e.c.file_sha(fit.OUT / "source.json")
    )
    assert receipt["script"] == e.c.file_sha(Path(fit.__file__))
    assert receipt["protocol"] == e.c.file_sha(fit.PLAN)
    assert fit.PLAN_DATA["variants"]["all"] == [10, 13, 15, 16]
    return doc


@threadpool_limits.wrap(limits=1)
def main():
    lock()
    OUT.mkdir(exist_ok=True)
    (OUT / "plan.json").write_bytes(PLAN.read_bytes())
    store = e.ArtifactStore(OUT)
    pins = {
        str(Path(p).resolve()): e.c.file_sha(Path(p))
        for p in [__file__, PLAN, e.train.__file__, e.branch.__file__]
    }
    plan, training, _, _, category, _ = e._docs(pins)
    config = e.train.policy()
    stamp = date(2023, 1, 1)
    window = e.train.period(stamp, config)
    cfg = {**config, "history_from": {**config["history_from"], "flat": "2007-01-01"}}
    learn, tune = e.train._split(
        training, "flat", window, cfg, training.race_date.max()
    )
    modern = e.flat._order(
        training.loc[training.track_code.eq(1) & training.race_date.ge("2016-01-01")]
    )
    cat, cal = e.train._split(modern, "flat", window, config, modern.race_date.max())
    assert max(tune.race_date.max(), cal.race_date.max()) <= window["results_through"]
    hashes = {}
    for stream, recipe in plan["architecture"].items():
        model, inputs = e.train._fit_flat(learn, tune, recipe, stamp)
        paths = [
            store.write_bytes(f"{stream}/model.txt", model.model_to_string().encode()),
            store.write_json(f"{stream}/model-inputs.json", inputs),
        ]
        for p in paths:
            hashes[str(p.relative_to(OUT))] = e.c.file_sha(p)
        print(stream, learn.race_date.max(), tune.race_date.max(), flush=True)
    vocab = e.branch._vocab(cat, category["categorical_features"])
    w, temp, used, steps = e.branch._fit(
        cat, cal, category["added_rival_features"], vocab
    )
    p = store.write_json(
        "category.json",
        dict(
            weights=[x.tolist() for x in w],
            temperature=temp,
            encoding=used,
            adam_steps=steps,
        ),
    )
    hashes[p.name] = e.c.file_sha(p)
    store.write_json(
        "fit.json",
        e.c.seal(
            dict(
                pins=pins,
                files=hashes,
                window=window,
                train_last=learn.race_date.max(),
                cat_last=cat.race_date.max(),
                calibration_last=[tune.race_date.max(), cal.race_date.max()],
            ),
            "fit_sha",
        ),
    )
    print("fitted category", flush=True)


if __name__ == "__main__":
    main()
