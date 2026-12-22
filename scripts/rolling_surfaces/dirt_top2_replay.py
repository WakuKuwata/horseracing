"""Rebuild out-of-time dirt v32 predictions for the three top-two experiments."""

from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import dirt_holdout as prev

c, K, EVENTS, BASE, cols = prev.c, prev.K, prev.EVENTS, prev.BASE, prev.cols
up, parent = prev.upstream, prev.parent
OUT = prev.old.AR / "rolling-dirt-top2-v1"
PLAN = dict(
    replay="Jan/July 2022 to Nov 1 2026, trailing three years through D-8; refit history_simple and form_multi_48 on archived time-ordered forecasts. Same historical warmup as the reference runs.",
    comparison="All arms vs v32 Jan 2024 through Nov 1 2026. Additional cap-only check 2022-23. These periods have been used for prior research.",
    cap="Only v32 win >.20 and positive v32 top2 shift: cap top2 at 25% instead of 30%. Offset via negative shifts in proportion. Win and place locked.",
    repeat="For each head (win and top2), restrict positive shifts to 25% when v32 win >.20 and overprediction recurs. Split by v32 win <=.30 vs >.30 and age >=4. Require >=30 upward cases in each preceding half, overestimate in >=3 of 4 and pooled. D-8 cutoff.",
    second="Train conditional second vs third with v32 offset, ridge logistic, trailing up to three years of out-of-time predictions since 2022 through D-8. Allocate one second per race within place minus win. Blend 30%.",
    policy="No same-day prices. Only fields >=8. Keep win/top2/place order, field totals. Market audit after scoring, fixed v32 groups, secondary v30 groups.",
    decision="Compare 2024, 2025, 2026 YTD, 2025+, latest year and pooled. Lower top2 Brier and market error in each, lower win NLL for repeat, exact parity for fixed heads. Also report strict all-three improvement separately. No deployment.",
)
EXTRA = [
    "age",
    "field_size",
    "distance",
    "idm_vs_field",
    "form_last_second",
    "form_near_misses",
    "form_all_win_given_2",
    "form_all_win_given_3",
    "form_all_top2_support",
    "form_early_pos_frac_mean3",
    "form_finish_gain_frac_mean3",
    "form_time_gap_km_mean3",
    "form_last3f_frac_mean3",
    "previous_days_ago",
    "previous_finish_order",
]


def freeze():
    OUT.mkdir(exist_ok=True)
    early = c.sealed(c.read(prev.OUT / "plan.json"), "plan_sha")
    recent = c.sealed(c.read(parent.OUT / "plan.json"), "plan_sha")
    sources = dict(early["sources"])
    sources[str(prev.ri.OUT / "predictions.parquet")] = c.sealed(
        c.read(prev.ri.OUT / "report.json"), "report_sha"
    )["predictions"]
    sources[str(prev.OUT / "full.parquet")] = c.sealed(
        c.read(prev.OUT / "fits.json"), "fit_sha"
    )["full"]["sha"]
    sources[str(parent.OUT / "predictions.npz")] = c.sealed(
        c.read(parent.OUT / "fit.json"), "fit_sha"
    )["predictions"]
    for path, sha in {**sources, **early["code"], **recent["code"]}.items():
        assert c.file_sha(path) == sha, path
    data = c.seal(
        dict(plan=PLAN, sources=sources, code=c.file_sha(Path(__file__))), "plan_sha"
    )
    path = OUT / "plan.json"
    if path.exists():
        assert c.read(path) == data
    else:
        c.write(path, data)


def prepare(early):
    z = pd.read_parquet(prev.INPUT)
    if early:
        z = z[z.race_date.lt("2024")]
        z = pd.concat([prev.warmup()[z.columns], z], ignore_index=True)
    z["source_order"] = np.arange(len(z))
    z = z.sort_values(K).reset_index(drop=True)
    z = z.join(up.mistakes(z))
    more = [
        k
        for k in prev.old.FORM
        if k not in set(z) | set(BASE) | {"logwin", "gap", "top3rank"}
    ]
    features = pd.read_parquet(
        prev.old.F,
        columns=K + more,
        filters=[
            ("track_code", "=", 2),
            ("race_date", ">=", z.race_date.min()),
            ("race_date", "<=", z.race_date.max()),
        ],
    )
    p = z.merge(features, on=K, validate="one_to_one")
    assert p[K].equals(z[K])
    # v32 training uses archived, out-of-time v30 values from 2024 onward.
    p[BASE] = p[prev.ri.BASE].to_numpy(float)
    if not early:
        old = pd.read_parquet(prev.ri.OUT / "predictions.parquet").sort_values(K)
        idx = p.race_date.ge("2024")
        np.testing.assert_array_equal(p.loc[idx, K], old[K])
        p.loc[idx, BASE] = old[cols("history_simple")].to_numpy(float)
    return p


def run():
    freeze()
    blocks = []
    folds = {}
    for early in (True, False):
        panel = prepare(early)
        start, finish = ("2022-01", "2023-07") if early else ("2024-01", "2026-07")
        for day in pd.date_range(start, finish, freq="6MS"):
            since = (day - pd.DateOffset(years=3)).date().isoformat()
            last = (day - pd.Timedelta(days=8)).date().isoformat()
            key = day.date().isoformat()
            end = (day + pd.DateOffset(months=6)).date().isoformat()
            train = panel[panel.race_date.between(since, last) & panel.field_size.ge(8)]
            test = panel[panel.race_date.between(key, end, inclusive="left")]
            assert (
                train.race_date.str[:7].nunique() == 36
                and train.race_date.max() <= last < test.race_date.min()
            )
            # The v30 fit used horse-number order from 2024 on, the joint fit used K.
            params = up.train(train if early else train.sort_values("source_order"))
            if not early:
                archived = c.read(prev.ri.OUT / "report.json")["folds"][key]["params"]
                assert params == archived
            feed = prev.prediction(test, params)
            if not early:
                np.testing.assert_allclose(feed[BASE], test[BASE], atol=1e-11, rtol=0)
            # Training offsets must be the historic parent forecast, never a fit on this fold.
            prior = train.copy()
            prior[prev.ri.BASE] = train[BASE].to_numpy(float)
            model, raw = prev.fit_joint(prev.extend(prior), feed)
            feed[parent.FULL] = raw
            current, n = parent.adjust(feed, parent.ARMS[prev.CURRENT])
            assert n == 0
            out = test[K + EVENTS + EXTRA].copy()
            out[cols("v30")] = feed[BASE].to_numpy(float)
            out[cols("raw")] = raw
            out[cols("v32")] = current
            blocks.append(out)
            folds[key] = dict(
                start=train.race_date.min(),
                last=train.race_date.max(),
                races=train.race_id.nunique(),
                test=test.race_id.nunique(),
                params=params,
                model=model,
            )
            print(key, folds[key]["races"], folds[key]["test"], flush=True)
    z = pd.concat(blocks, ignore_index=True)
    ref = pd.read_parquet(prev.OUT / "full.parquet")
    recent = pd.read_parquet(prev.old.OUT / "dirt.parquet")
    np.testing.assert_array_equal(z[K], pd.concat([ref[K], recent[K]]))
    with np.load(parent.OUT / "predictions.npz") as data:
        target = np.vstack(
            [ref[cols(prev.CURRENT)].to_numpy(float), data[prev.CURRENT]]
        )
    diff = float(abs(z[cols("v32")].to_numpy(float) - target).max())
    assert diff < 1e-10, diff
    path = OUT / "history.parquet"
    z.to_parquet(path, index=False)
    c.write(
        OUT / "history.json",
        c.seal(
            dict(
                folds=folds,
                plan=c.file_sha(OUT / "plan.json"),
                sha=c.file_sha(path),
                max_diff=diff,
                odds_invariant=True,
            ),
            "history_sha",
        ),
    )
    print("v32", len(z), diff)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
