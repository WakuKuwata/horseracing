"""Compare the archived dirt specialist to semiannual fits with and without age fields."""

import datetime as dt
from pathlib import Path
import lightgbm as lgb
from threadpoolctl import threadpool_limits
import pandas as pd
import numpy as np
from . import age_specialist_inputs as src

OUT, c, early, age = src.OUT, src.c, src.early, src.age
d, learner = age.d, early.vintage.previous
KEYS, HEADS = age.keys, age.heads
SHARE = early.season.SHARE
ANCHORS = [dt.date(y, m, 1) for y in (2024, 2025, 2026) for m in (1, 7)]


def train(rows, config, latest, extra):
    data = rows.loc[rows.race_date.le(latest)].reset_index(drop=True)
    assert data.race_date.min().startswith("2016")
    numeric = config["numeric"] + (age.FEATURES if extra else [])
    cats = config["categorical"]
    maps, observed = learner.a.category_maps(data, cats)
    spec = dict(
        numeric=numeric, categorical=cats, cat_maps=maps, observed_categories=observed
    )
    assert not set(numeric + cats).intersection(
        [*age.f.parent.ODDS_PROBES, *age.labels]
    )
    ranks, loss, _ = learner.s._loss(data, "joint")
    sample = lgb.Dataset(
        np.asfortranarray(learner.a.design_matrix(data, spec)),
        label=ranks,
        init_score=learner.d.refine._offset(data),
        feature_name=numeric + cats,
        categorical_feature=cats,
    )
    model = lgb.train(
        {
            **learner.d.rank.PARAMS,
            "objective": loss,
            "num_leaves": 25,
            "learning_rate": 0.08,
            "min_data_in_leaf": 100,
            "lambda_l2": 10,
            "num_threads": 1,
        },
        sample,
        num_boost_round=50,
    )
    folder = OUT / ("age" if extra else "base")
    folder.mkdir(exist_ok=True)
    path = folder / (latest + ".txt")
    model.save_model(str(path))
    c.write(path.with_suffix(".json"), spec)
    saved = lgb.Booster(model_file=str(path))
    assert saved.num_trees() == 50
    counts = dict(
        zip(saved.feature_name(), saved.feature_importance().tolist(), strict=True)
    )
    proof = dict(
        through=latest,
        last=data.race_date.max(),
        races=data.race_id.nunique(),
        runners=len(data),
        model=c.file_sha(path),
        contract=c.file_sha(path.with_suffix(".json")),
        splits={k: counts[k] for k in age.FEATURES if k in counts},
    )
    print("trained", extra, latest, data.race_date.max(), flush=True)
    return saved, spec, proof


def predict(model, spec, test):
    sizes = early.vintage.refine.prev._fast_layout(test)[0]

    def one(frame):
        logits = early.vintage.residual._raw(
            model, frame, spec
        ) + early.vintage.refine._offset(frame)
        return early.vintage.refine._marginals(
            logits, sizes, early.vintage.mix.release.TEMPERATURES
        )

    p = one(test)
    np.testing.assert_array_equal(p, one(test.assign(**age.f.parent.ODDS_PROBES)))
    return p


def annual(year):
    return [f"{year - 2}-12-28", f"{year - 1}-12-{27 if year == 2026 else 28}"]


def through(anchor):
    return [
        (a - dt.timedelta(days=8)).isoformat()
        for a in (anchor.replace(year=anchor.year - 1), anchor)
    ]


@threadpool_limits.wrap(limits=1)
def run():
    proof = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert proof["sha"] == c.file_sha(OUT / "inputs.parquet") and proof[
        "code"
    ] == c.file_sha(src.__file__)
    rows = pd.read_parquet(OUT / "inputs.parquet")
    stock = d.out / "stock.parquet"
    assert c.file_sha(stock) == c.read(d.out / "source.json")["sha"]["stock"]
    current = pd.read_parquet(stock)
    split = {}
    models = {}
    files = {}
    for anchor in ANCHORS:
        until = (
            anchor.replace(month=7)
            if anchor.month == 1
            else dt.date(anchor.year + 1, 1, 1)
        )
        test = rows.loc[
            rows.race_date.between(str(anchor), str(until), inclusive="left")
        ].reset_index(drop=True)
        targets = current.loc[
            current.race_date.between(str(anchor), str(until), inclusive="left")
        ].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            test[KEYS], targets[KEYS], check_dtype=False, check_exact=True
        )
        weight = np.asarray(d.g.distance.WEIGHTS)[
            np.searchsorted(d.g.distance.LIMITS, test.distance.to_numpy(), side="left")
        ][:, None]
        expected = (
            targets[d.cols("stock")].to_numpy()
            - (1 - weight) * targets[d.cols("old")].to_numpy()
        ) / weight
        batch = test[KEYS].copy()
        audit = dict(
            rows=len(batch),
            races=test.race_id.nunique(),
            first=test.race_date.min(),
            last=test.race_date.max(),
            models={},
        )
        for prefix, limits in [
            ("current_", annual(anchor.year)),
            ("base_", through(anchor)),
            ("", through(anchor)),
        ]:
            vectors = []
            for latest in limits:
                key = ("age_" if not prefix else "base_") + latest
                if key not in models:
                    models[key] = train(rows, proof["spec"], latest, not prefix)
                m, spec, details = models[key]
                assert dt.date.fromisoformat(details["last"]) + dt.timedelta(
                    days=8
                ) <= dt.date.fromisoformat(test.race_date.min())
                vectors.append(predict(m, spec, test))
            combined = (1 - SHARE) * vectors[0] + SHARE * vectors[1]
            if prefix == "current_":
                audit["max_reference_error"] = float(np.abs(combined - expected).max())
                print(anchor, "reference", audit["max_reference_error"], flush=True)
                np.testing.assert_allclose(combined, expected, atol=1e-12, rtol=0)
            batch[[prefix + k for k in HEADS]] = combined
            audit["models"][prefix or "age"] = limits
        path = OUT / (str(anchor) + ".parquet")
        batch.to_parquet(path, index=False)
        files[str(anchor)] = c.file_sha(path)
        split[str(anchor)] = audit
        print("done", anchor, len(test), flush=True)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                folds=split,
                files=files,
                models={k: info for k, (_, _, info) in models.items()},
                inputs=proof["input_sha"],
                code=c.file_sha(Path(__file__)),
                stock=c.file_sha(stock),
                odds_probe=True,
                share=SHARE,
                temperatures=early.vintage.mix.release.TEMPERATURES,
                rule="Fit through Jan/Jul minus eight days for recent component and previous-year Jan/Jul minus eight days for older component; reuse identical chronological fits.",
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()
