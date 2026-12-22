"""Reconstruct early dated forecasts and compare fixed third30 using full 3/5/7-year windows."""

from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import dirt_second as f, dirt_second_warmup as prior

h = f.replay.prev
lower = h.ri.d.f.graph.upper.lower
c, K, EVENTS, cols = f.c, f.K, f.EVENTS, f.cols
OUT = f.OUT.parent / "rolling-dirt-windows-v1"
PLAN = dict(
    years=[3, 5, 7],
    recipe="third30",
    periods="2024-01-01 through 2026-11-01, Jan/July refits, through anchor minus 8 days.",
    prior="2017 flat root from 2016 with 6 months calibration at first fold, no podium tilt; 2018 v7 and 2019-20 v13 plus dated retention and joint models; 2021 previous warmup; from 2022 previous tape",
    gates="All arms on identical evaluation forecast inputs and fields; v32 win fixed; no same-day prices in training or prediction.",
)


def freeze():
    OUT.mkdir(exist_ok=True)
    reg = c.sealed(c.read(h.OUT / "plan.json"), "plan_sha")
    files = reg["sources"].copy()
    file = lower.OUT / "v7-2018.parquet"
    proof = c.sealed(c.read(lower.OUT / "report.json"), "report_sha")
    assert proof["same_day_odds_mutation_bitwise"]
    files[str(file)] = proof["files"][file.name]
    files[str(f.OUT / "predictions.parquet")] = c.sealed(
        c.read(f.OUT / "fits.json"), "fit_sha"
    )["sha"]
    for k, v in files.items():
        assert c.file_sha(k) == v, k
    plan = c.seal(
        dict(
            plan=PLAN,
            inputs=files,
            code={
                str(p): c.file_sha(p)
                for p in [Path(__file__), Path(f.__file__), Path(prior.__file__)]
            },
        ),
        "plan_sha",
    )
    doc = OUT / "plan.json"
    if doc.exists():
        assert c.read(doc) == plan
    else:
        c.write(doc, plan)


def first_year():
    train = lower.peer.parent.train
    config = train.policy()
    pins = {}
    contract = train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    assert not set(contract["numeric"] + contract["categorical"]) & set(
        lower.peer.parent.ODDS_PROBES
    )
    frame = lower.flat._order(
        pd.read_parquet(h.HISTORY, filters=[("race_date", "<", "2018-01-01")])
    )
    labs = pd.read_parquet(
        h.old.F,
        columns=K + h.ri.d.labels,
        filters=[
            ("race_date", ">=", "2017"),
            ("race_date", "<", "2018"),
            ("track_code", "=", 2),
        ],
    )
    assert frame.field_size.eq(
        frame.groupby("race_id").horse_id.transform("size")
    ).all()
    out = []
    info = {}
    for stamp in pd.date_range("2017-01-01", "2017-07-01", freq="6MS"):
        rules = train.period(stamp.date(), config)
        # 2016 is the first feature year and the first fold lacks 12 calibration months.
        rules["calibration_from"] = max("2016-07-01", rules["calibration_from"])
        learn, tune = train._split(frame, "flat", rules, config, frame.race_date.max())
        test = frame[
            frame.race_date.between(
                rules["anchor"], rules["next_anchor"], inclusive="left"
            )
            & frame.track_code.eq(2)
        ]
        assert (
            learn.race_date.max()
            < tune.race_date.min()
            <= tune.race_date.max()
            <= rules["results_through"]
            < test.race_date.min()
        )
        model, spec = train._fit_flat(learn, tune, contract, stamp.date())
        feed = test.drop(columns=["finish_order"])
        block = lower.flat._predict(model, feed, spec)
        pd.testing.assert_frame_equal(
            block,
            lower.flat._predict(
                model, feed.assign(**lower.peer.parent.ODDS_PROBES), spec
            ),
            check_exact=True,
        )
        out.append(block)
        name = rules["anchor"]
        path = OUT / (name + ".txt")
        model.save_model(str(path))
        info[name] = dict(
            rules=rules,
            params=spec,
            model=c.file_sha(path),
            fit_races=learn.race_id.nunique(),
            calibration=tune.race_id.nunique(),
            through=tune.race_date.max(),
            races=test.race_id.nunique(),
        )
        print("flat", name, len(test), flush=True)
    rows = labs.merge(pd.concat(out), on=K, validate="one_to_one")
    assert len(rows) == len(labs)
    c.write(OUT / "flat.json", c.seal(dict(pins=pins, folds=info), "flat_sha"))
    return rows


def early():
    root = first_year()
    old = pd.read_parquet(lower.OUT / "v7-2018.parquet")
    blocks = []
    for df, names in [(root, lower.flat.HEADS), (old, h.ri.d.cols("v7_current"))]:
        p = df[names].to_numpy(float)
        b = h.ri.v.projections(df, p, p)
        b[["opp_shift", "opp_top2_shift", "conversion_shift"]] = 0.0
        blocks.append(b)
    z = pd.concat(blocks, ignore_index=True)
    fields = "field_size distance age idm idm_vs_field previous_finish_order previous_days_ago form_early_pos_frac_mean3 form_finish_gain_frac_mean3 form_time_gap_km_mean3 form_last3f_frac_mean3 form_last_same_surface cyb_finish_index form_last_distance_gap".split()
    card = pd.read_parquet(
        h.old.F,
        columns=K + fields,
        filters=[
            ("track_code", "=", 2),
            ("race_date", ">=", "2017"),
            ("race_date", "<", "2019"),
        ],
    )
    z = z.merge(card, on=K, validate="one_to_one")
    assert len(z) == len(root) + len(old)
    hist = pd.read_parquet(
        h.HISTORY, columns=h.ri.age_root.RAW, filters=[("race_date", "<", "2019")]
    )
    hist = hist[hist.track_code.eq(2) & hist.finish_order.ge(1)]
    z = z.join(h.ri.cv.features(z, hist).add_prefix("form_"))
    first = h.ri.age_root.project(z.assign(track_code=2), hist)
    later = h.warmup()
    assert set(first) == set(later)
    rows = (
        pd.concat([first, later], ignore_index=True)
        .sort_values(K)
        .reset_index(drop=True)
    )
    rows = rows.join(h.upstream.mistakes(rows))
    more = [
        k
        for k in h.old.FORM
        if k not in set(rows) | set(h.BASE) | {"logwin", "gap", "top3rank"}
    ]
    features = pd.read_parquet(
        h.old.F,
        columns=K + more,
        filters=[
            ("track_code", "=", 2),
            ("race_date", ">=", "2017"),
            ("race_date", "<", "2021"),
        ],
    )
    result = rows.merge(features, on=K, validate="one_to_one")
    assert result[K].equals(rows[K])
    return result


def older():
    z = early()
    tape = z[z.race_date < "2018"].copy()
    for names in [f.old.V30, f.old.V32]:
        tape[names] = tape[h.ri.BASE].to_numpy(float)
    result = [tape[f.FEATURES + EVENTS]]
    folds = {}
    for day in pd.date_range("2018-01-01", "2020-07-01", freq="6MS"):
        key = str(day.date())
        first = str((day - pd.DateOffset(years=3)).date())
        last = str((day - pd.Timedelta(days=8)).date())
        end = str((day + pd.DateOffset(months=6)).date())
        train = z[z.race_date.between(first, last) & z.field_size.ge(8)]
        test = z[z.race_date.between(key, end, inclusive="left")]
        assert train.race_date.max() <= last < test.race_date.min()
        params = h.upstream.train(train)
        feed = h.prediction(test, params)
        model, raw = h.fit_joint(h.extend(train), feed)
        feed[h.parent.FULL] = raw
        p, n = h.parent.adjust(feed, h.parent.ARMS[h.CURRENT])
        q = test[K + EVENTS + f.old.EXTRA].copy()
        q[f.old.V30] = feed[h.BASE].to_numpy(float)
        q[f.old.V32] = p
        result.append(q[f.FEATURES + EVENTS])
        folds[key] = dict(
            train_first=train.race_date.min(),
            train_last=train.race_date.max(),
            train=train.race_id.nunique(),
            test=test.race_id.nunique(),
            history=params,
            podium=model,
            clamp=n,
        )
        print(key, folds[key]["train"], folds[key]["test"], flush=True)
    warm, info = prior.warmup()
    result.append(warm[f.FEATURES + EVENTS])
    a = pd.concat(result, ignore_index=True)
    path = OUT / "early.parquet"
    a.to_parquet(path, index=False)
    c.write(
        OUT / "early.json",
        c.seal(
            dict(
                sha=c.file_sha(path),
                folds=folds,
                warm=info,
                flat=c.file_sha(OUT / "flat.json"),
            ),
            "early_sha",
        ),
    )
    return a


def run():
    freeze()
    if (OUT / "early.json").exists():
        receipt = c.sealed(c.read(OUT / "early.json"), "early_sha")
        assert receipt["sha"] == c.file_sha(OUT / "early.parquet")
        assert receipt["flat"] == c.file_sha(OUT / "flat.json")
        early_data = pd.read_parquet(OUT / "early.parquet")
    else:
        early_data = older()
    z = pd.concat([early_data, f.history()[f.FEATURES + EVENTS]], ignore_index=True)
    assert not z.duplicated(K).any() and z.race_date.is_monotonic_increasing
    assert not any("odds" in k for k in z)
    assert z.field_size.eq(z.groupby("race_id").horse_id.transform("size")).all()
    eligible = z[z.field_size.ge(8)]
    p = eligible[f.old.V32].to_numpy(float)
    assert (p > 0).all() and np.diff(p, axis=1).min() > 0
    np.testing.assert_allclose(
        np.add.reduceat(p, np.flatnonzero(~eligible.race_id.duplicated()), axis=0),
        np.broadcast_to([1, 2, 3], (eligible.race_id.nunique(), 3)),
        atol=1e-10,
        rtol=0,
    )
    outputs = []
    folds = {}
    for day in pd.date_range("2024-01-01", "2026-07-01", freq="6MS"):
        key = str(day.date())
        last = str((day - pd.Timedelta(days=8)).date())
        end = str((day + pd.DateOffset(months=6)).date())
        test = z[z.race_date.between(key, end, inclusive="left")]
        feed = test[f.FEATURES]
        folds[key] = {}
        block = test[K].copy()
        for yrs in PLAN["years"]:
            tag = "window" + str(yrs)
            start = str((day - pd.DateOffset(years=yrs)).date())
            train = eligible[eligible.race_date.between(start, last)]
            assert train.race_date.str[:7].nunique() == 12 * yrs
            assert (
                start
                <= train.race_date.min()
                <= train.race_date.max()
                <= last
                < key
                <= test.race_date.min()
            )
            second = f.old.fit_second(train)
            third = f.exact_train(train, 2)

            def forecast(x):
                assert not set(EVENTS).intersection(x)
                pred = f.old.predict_second(x, second)
                ix = x.field_size.ge(8).to_numpy()
                two = pred[ix, 1]
                pred[ix, 2] += 0.3 * (
                    two + f.Field(x[ix]).exact(2, third, 1 - two) - pred[ix, 2]
                )
                return pred

            pred = forecast(feed)
            f.check(test, {"third30": pred})
            for v in (1.1, 999.9):
                np.testing.assert_array_equal(
                    pred, forecast(f.old.parent.probe(feed, v))
                )
            block[cols(tag)] = pred
            folds[key][tag] = dict(
                first=train.race_date.min(),
                last=train.race_date.max(),
                races=train.race_id.nunique(),
                test=test.race_id.nunique(),
                second=second,
                third=third,
            )
        print(key, [m["races"] for m in folds[key].values()], flush=True)
        outputs.append(block)
    final = pd.concat(outputs, ignore_index=True)
    ref = pd.read_parquet(f.OUT / "predictions.parquet", columns=K + cols("third30"))
    pd.testing.assert_frame_equal(final[K], ref[K], check_exact=True)
    mask = final.race_date.ge("2025")
    np.testing.assert_allclose(
        final.loc[mask, cols("window3")],
        ref.loc[mask, cols("third30")],
        rtol=0,
        atol=1e-13,
    )
    path = OUT / "predictions.parquet"
    final.to_parquet(path, index=False)
    c.write(
        OUT / "fits.json",
        c.seal(
            dict(
                sha=c.file_sha(path),
                plan=c.file_sha(OUT / "plan.json"),
                early=c.file_sha(OUT / "early.json"),
                folds=folds,
                odds_invariant=True,
                rows=len(final),
                races=final.race_id.nunique(),
            ),
            "fit_sha",
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
