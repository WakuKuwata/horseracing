"""Frozen follow-up on 2022 and 2023, before all dirt podium selection dates."""

from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import dirt_podium as parent, retention_dirt as upstream, retention_inputs as ri

old, c, K, EVENTS, BASE = parent.old, parent.c, parent.K, parent.EVENTS, parent.BASE
OUT = old.AR / "rolling-dirt-holdout-v1"
CURRENT = "w50_t30"
CANDIDATE = "high_win_w25_t25"
ARMS = ["v30", CURRENT, parent.LOCK, CANDIDATE]
PLAN = dict(
    from_date="2022-01-01",
    stop="2024-01-01",
    arms=ARMS,
    config={k: parent.ARMS[k] for k in (CURRENT, CANDIDATE)},
    training="As before, pre-retention forecasts for pre-2024 joint training; history_simple and form_multi_48 fitted on three years through D-8 Jan and July. Include dated 2019-20 v13 as prior with no conversion. Also estimate with only 2021+ priors.",
    groups="1.5x frozen v30 10am groups; sensitivity to w50_t30 groups. Prices only after predictions.",
    adoption="vs w50_t30: lower winner NLL, top2 Brier, market error and identical place (fixed by design) for both years and pooled. Require four improvements vs v30. No production change.",
)
HISTORY = ri.d.f.fitting.OUT / "training_full.parquet"
LEGACY = ri.d.out / "legacy.parquet"
INPUT = ri.OUT / "inputs.parquet"


def freeze():
    early = c.sealed(c.read(ri.d.f.graph.upper.OUT / "report.json"), "report_sha")
    assert early["same_day_odds_mutation_bitwise"]
    for year in ("2019", "2020"):
        phase = early["phases"][year]
        assert phase["training_day_cutoff"] < phase["target"]["from"]
    proof = c.sealed(c.read(ri.OUT / "inputs.json"), "input_sha")
    assert proof["odds_invariant"]
    sources = {
        str(LEGACY): c.read(ri.d.out / "source.json")["sha"]["legacy"],
        str(INPUT): proof["sha"],
        str(old.F): proof["sources"][str(old.F)],
        str(HISTORY): proof["sources"][str(HISTORY)],
    }
    prior = c.sealed(c.read(parent.OUT / "plan.json"), "plan_sha")
    assert prior["plan"] == parent.PLAN and prior["plan"]["arms"][CANDIDATE] == dict(
        rule="high_win", w=25, t=25
    )
    assert prior["plan"]["arms"][CURRENT] == dict(rule="global", w=50, t=30)
    for path, sha in {**sources, **prior["code"]}.items():
        assert c.file_sha(path) == sha, path
    receipt = c.seal(
        dict(
            plan=PLAN,
            code={
                str(p): c.file_sha(p) for p in [Path(__file__), Path(upstream.__file__)]
            },
            sources=sources,
            parent=prior["plan_sha"],
            early=early["report_sha"],
        ),
        "plan_sha",
    )
    OUT.mkdir(exist_ok=True)
    path = OUT / "plan.json"
    if path.exists():
        assert c.read(path) == receipt
    else:
        c.write(path, receipt)


def warmup():
    rows = pd.read_parquet(LEGACY)
    proof = c.read(ri.d.f.graph.upper.OUT / "report.json")
    for year in ("2019", "2020"):
        name = f"corrected-{year}.parquet"
        p = ri.d.f.graph.upper.OUT / name
        assert proof["files"][name] == c.file_sha(p)
        a = pd.read_parquet(p).rename(columns=lambda k: k.replace("_current_", "_"))
        pd.testing.assert_frame_equal(
            a.reset_index(drop=True),
            rows[rows.race_date.str.startswith(year)].reset_index(drop=True),
            check_dtype=False,
            check_exact=True,
        )
    p = rows[ri.d.cols("v13")].to_numpy(float)
    z = ri.v.projections(rows, p, p)
    z["opp_shift"] = rows.v12_win_probability - rows.v9_win_probability
    z["opp_top2_shift"] = rows.v12_top2_probability - rows.v9_top2_probability
    z["conversion_shift"] = 0.0
    fields = "field_size distance age idm idm_vs_field previous_finish_order previous_days_ago form_early_pos_frac_mean3 form_finish_gain_frac_mean3 form_time_gap_km_mean3 form_last3f_frac_mean3 form_last_same_surface cyb_finish_index form_last_distance_gap".split()
    card = pd.read_parquet(
        old.F,
        columns=K + fields,
        filters=[
            ("track_code", "=", 2),
            ("race_date", ">=", "2019-01-01"),
            ("race_date", "<", "2021-01-01"),
        ],
    )
    z = z.merge(card, on=K, validate="one_to_one")
    assert len(z) == len(rows)
    hist = pd.read_parquet(
        HISTORY, columns=ri.age_root.RAW, filters=[("race_date", "<", "2021-01-01")]
    )
    hist = hist[hist.track_code.eq(2) & hist.finish_order.ge(1)]
    z = z.join(ri.cv.features(z, hist).add_prefix("form_"))
    return ri.age_root.project(z.assign(track_code=2), hist)


def extend(z):
    z = z.copy()
    z[BASE] = z[ri.BASE].to_numpy(float)
    group = z.groupby("race_id")
    z["logwin"] = np.log(z.base_win)
    z["gap"] = z.base_win - group.base_win.transform("max")
    z["top3rank"] = (
        group.base_win.rank(ascending=False, method="min").le(3).astype(float)
    )
    return z


def prediction(test, params):
    feed = test.drop(columns=EVENTS)
    result = upstream.predict(feed, params)["history_simple"]
    for value in (1.1, 999.9):
        np.testing.assert_array_equal(
            result,
            upstream.predict(parent.probe(feed, value), params)["history_simple"],
        )
    feed[ri.BASE] = result
    return extend(feed)


def fit_joint(train, target):
    joint = parent.joint
    card = joint.Podium(train.race_id)
    start = card.anchor(train[BASE].to_numpy(float))
    spec = joint.h.spec(train, old.FORM)
    assert spec["features"] == old.FORM
    model = card.fit(
        joint.n.matrix(train, spec),
        start,
        train[EVENTS].to_numpy(float),
        joint.pool.BASIS["multi"][:, :3],
        0.48,
    )
    model["spec"] = spec
    sel = target.field_size.ge(8)
    before = target[BASE].to_numpy(float)
    result = before.copy()
    query = target.loc[sel, K + old.FORM]
    offset = joint.Podium(query.race_id).anchor(before[sel])
    result[sel] = old.forecast(query, offset, model)
    for v in (1.1, 999.9):
        np.testing.assert_array_equal(
            result[sel], old.forecast(parent.probe(query, v), offset, model)
        )
    return model, result


def cols(tag):
    return [tag + "_" + k for k in EVENTS]


def fit_scope(rows, scope):
    rows = rows.sort_values(K).reset_index(drop=True)
    rows = rows.join(upstream.mistakes(rows))
    assert rows.race_date.max() < PLAN["stop"]
    folds = {}
    outputs = []
    for day in pd.date_range(PLAN["from_date"], "2023-07-01", freq="6MS"):
        begin = (day - pd.DateOffset(years=3)).date().isoformat()
        last = (day - pd.Timedelta(days=8)).date().isoformat()
        key = day.date().isoformat()
        end = (day + pd.DateOffset(months=6)).date().isoformat()
        train = rows[rows.race_date.between(begin, last) & rows.field_size.ge(8)]
        test = rows[rows.race_date.between(key, end, inclusive="left")]
        assert train.race_date.max() <= last < key <= test.race_date.min()
        if scope == "full":
            assert train.race_date.str[:7].nunique() == 36
        params = upstream.train(train)
        feed = prediction(test, params)
        model, raw = fit_joint(extend(train), feed)
        feed[parent.FULL] = raw
        b = feed[BASE].to_numpy(float)
        block = test[K + EVENTS + ["field_size"]].copy()
        block[cols("v30")] = b
        first = np.flatnonzero(~test.race_id.duplicated())
        sums = np.add.reduceat(test[EVENTS].to_numpy(float), first, axis=0)
        np.testing.assert_allclose(
            np.add.reduceat(b, first, axis=0), sums, atol=1e-11, rtol=0
        )
        block[cols("raw")] = raw
        for name in ARMS[1:]:
            rule = PLAN["config"].get(name)
            p, clamped = parent.adjust(feed, rule)
            assert (
                not clamped
                and p.min() > 0
                and p.max() < 1
                and np.diff(p, axis=1).min() >= 0
            )
            for v in (1.1, 999.9):
                np.testing.assert_array_equal(
                    p, parent.adjust(parent.probe(feed, v), rule)[0]
                )
            small = feed.field_size.lt(8)
            np.testing.assert_array_equal(p[small], b[small])
            np.testing.assert_allclose(
                np.add.reduceat(p, first, axis=0), sums, atol=1e-11, rtol=0
            )
            block[cols(name)] = p
        np.testing.assert_array_equal(
            block[CURRENT + "_place"], block[CANDIDATE + "_place"]
        )
        outputs.append(block)
        folds[key] = dict(
            first=train.race_date.min(),
            last=train.race_date.max(),
            training=train.race_id.nunique(),
            races=test.race_id.nunique(),
            active=test[test.field_size.ge(8)].race_id.nunique(),
            retention=params,
            podium=model,
        )
        print(scope, key, folds[key]["training"], folds[key]["races"], flush=True)
    path = OUT / (scope + ".parquet")
    z = pd.concat(outputs, ignore_index=True)
    assert len(z) == 45022 and z.race_date.max() < PLAN["stop"]
    z.to_parquet(path, index=False)
    return dict(folds=folds, sha=c.file_sha(path))


def run():
    freeze()
    z = pd.read_parquet(INPUT, filters=[("race_date", "<", PLAN["stop"])])
    earlier = warmup()
    assert set(earlier) == set(z)
    allrows = pd.concat([earlier[z.columns], z], ignore_index=True)
    more = [
        k
        for k in old.FORM
        if k not in set(z) | set(BASE) | {"logwin", "gap", "top3rank"}
    ]
    features = pd.read_parquet(
        old.F,
        columns=K + more,
        filters=[("track_code", "=", 2), ("race_date", "<", PLAN["stop"])],
    )
    panel = allrows.merge(features, on=K, validate="one_to_one")
    assert len(panel) == len(allrows)
    full = fit_scope(panel, "full")
    short = fit_scope(panel[panel.race_date.ge("2021")], "short")
    c.write(
        OUT / "fits.json",
        c.seal(
            dict(
                full=full,
                short=short,
                plan=c.file_sha(OUT / "plan.json"),
                odds_invariant=True,
            ),
            "fit_sha",
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
