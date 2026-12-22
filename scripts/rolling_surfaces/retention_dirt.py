"""Walk-forward residual specialists on the frozen 8+ conversion forecasts."""

import datetime as dt

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from .retention_inputs import BASE, EVENTS, K, LIVE, OUT, PLAN, ROOT, c, d

ARMS = {
    "age": ("age", None, None),
    "history": ("history", None, None),
    "second": (None, "full", None),
    "third": (None, None, "full"),
    "retain": (None, "full", "full"),
    "simple": (None, "simple", "simple"),
    "age_retain": ("age", "full", "full"),
    "history_retain": ("history", "full", "full"),
    "age_simple": ("age", "simple", "simple"),
    "history_simple": ("history", "simple", "simple"),
}


def mistakes(rows):
    """Smoothed errors from up to five starts of the same horse through D-7."""
    assert not rows.duplicated(["horse_id", "race_date"]).any()
    horse = pd.factorize(rows.horse_id)[0]
    date = rows.race_date.to_numpy("datetime64[D]").astype(int)
    assert horse.min() >= 0 and np.ptp(date) < 90000
    key = horse.astype(np.int64) * 100000 + date
    order = key.argsort()
    end = np.searchsorted(key[order], key - 7, side="right")
    pos = end[:, None] - np.arange(1, 6)
    idx = order[pos.clip(min=0)]
    seen = (pos >= 0) & (horse[idx] == horse[:, None])
    assert ((date[:, None] - date[idx])[seen] >= 7).all()
    errors = rows[EVENTS].to_numpy(float) - rows[BASE].to_numpy(float)
    values = (errors[idx] * seen[:, :, None]).sum(1) / (3 + seen.sum(1)[:, None])
    return pd.DataFrame(values, index=rows.index, columns=["err_" + k for k in EVENTS])


def odds(p):
    return logit(p.clip(1e-10, 1 - 1e-10))


def design(z):
    a, b, t = z[BASE].to_numpy(float).T
    offsets = [odds(a), odds((b - a) / (1 - a)), odds((t - b) / (1 - b))]
    small = z[
        [
            "field_size",
            "form_all_win_given_2",
            "form_all_win_given_3",
            "form_recent_win_given_2",
            "form_recent_win_given_3",
            "form_all_top2_support",
            "form_all_top3_support",
        ]
    ].copy()
    for i, value in enumerate(offsets):
        small["logit_" + str(i)] = value
    mature = z[
        [
            "age",
            "opp_shift",
            "conversion_shift",
            "age4_peak_idm_drop",
            "age4_idm_trend",
            "age4_finish_trend",
            "age4_starts_since_win",
            "form_last_second",
            "form_near_misses",
            "idm_vs_field",
        ]
    ].copy()
    mature["age_win"] = (z.age - 4) * a
    mature["opp_win"] = z.opp_shift * a
    mature["decline_win"] = z.age4_peak_idm_drop * a
    mature["spell_win"] = z.age4_starts_since_win * a
    compact = small.join(mature)
    broad = compact.join(
        z[
            [
                "err_win",
                "err_top2",
                "err_place",
                "distance",
                "form_finish_gain_frac_mean3",
                "form_last3f_frac_mean3",
                "form_time_gap_km_mean3",
                "form_last_same_surface",
                "previous_days_ago",
                "cyb_finish_index",
                "opp_top2_shift",
            ]
        ]
    )
    early = z.form_early_pos_frac_mean3
    broad["pace"] = early - early.groupby(z.race_id).transform("mean")
    broad["pressure"] = broad.pace * early.lt(0.25).groupby(z.race_id).transform("sum")
    return offsets, {"age": compact, "history": broad, "full": broad, "simple": small}


def matrix(x, params):
    assert list(x) == params["features"]
    vals = np.nan_to_num(
        (x.to_numpy(float) - params["mean"]) / params["scale"], nan=0.0
    )
    return np.ascontiguousarray(np.column_stack([np.ones(len(x)), vals.clip(-4, 4)]))


def fit(x, offset, y):
    m = x.mean().fillna(0)
    sd = x.std(ddof=0).fillna(1).clip(lower=1e-6)
    p = dict(
        features=list(x),
        mean=m.tolist(),
        scale=sd.tolist(),
        samples=len(x),
        hits=int(y.sum()),
    )
    a = matrix(x, p)

    def loss(w):
        z = offset + a @ w
        return (
            np.mean(np.logaddexp(0, z) - y * z) + 0.01 * (w @ w),
            a.T @ (expit(z) - y) / len(x) + 0.02 * w,
        )

    res = minimize(
        loss,
        np.zeros(a.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-13, "gtol": 1e-9},
    )
    assert res.success and np.isfinite(res.x).all(), res.message
    return dict(p, weights=res.x.tolist())


def train(z):
    offsets, designs = design(z)
    allowed = [z.age.ge(4), ~z.win, ~z.top2]
    params = {}
    for head, mask in enumerate(allowed):
        for name in ("age", "history") if head == 0 else ("full", "simple"):
            params[f"{head}_{name}"] = fit(
                designs[name].loc[mask],
                offsets[head][mask],
                z.loc[mask, EVENTS[head]].to_numpy(float),
            )
    return params


def predict(z, params):
    assert not set(EVENTS).intersection(z)
    take = z.field_size.ge(8).to_numpy()
    x = z.loc[take]
    offsets, designs = design(x)
    scores = {}
    for k, p in params.items():
        i, name = k.split("_")
        add = matrix(designs[name], p) @ p["weights"]
        if i == "0":
            add[x.age.lt(4).to_numpy()] = 0.0
        scores[k] = offsets[int(i)] + add
    counts = x.groupby("race_id", sort=False).size().to_numpy()
    starts = counts.cumsum() - counts
    ix = np.repeat(np.arange(len(counts)), counts)
    assert (x.race_id.to_numpy()[starts][ix] == x.race_id.to_numpy()).all()

    def allocate(score, room, cap):
        lo = np.full(len(counts), -60.0)
        hi = -lo
        for _ in range(55):
            mid = (lo + hi) / 2
            mass = np.minimum(room * expit(score + mid[ix]), cap)
            below = np.add.reduceat(mass, starts) < 1.0
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        return mass

    a, b, t = x[BASE].to_numpy(float).T
    same_age = x.age.ge(4).groupby(x.race_id).transform("any").to_numpy()
    win = {None: a}
    for name in ("age", "history"):
        win[name] = np.where(same_age, allocate(scores["0_" + name], 1.0, b), a)
    values = {}
    for name, (first, second, third) in ARMS.items():
        w = win[first]
        r = (
            b
            if second is None
            else w
            + allocate(scores["1_" + second], 1 - w, t - w if third is None else 1.0)
        )
        p = t if third is None else r + allocate(scores["2_" + third], 1 - r, 1.0)
        pred = np.column_stack([w, r, p])
        assert (
            (pred > 0).all()
            and (pred <= 1).all()
            and (np.diff(pred, axis=1) >= -1e-14).all()
        )
        np.testing.assert_allclose(
            np.add.reduceat(pred, starts, axis=0),
            np.tile([1, 2, 3], (len(counts), 1)),
            rtol=0,
            atol=1e-12,
        )
        out = z[BASE].to_numpy(float, copy=True)
        out[take] = pred
        np.testing.assert_array_equal(out[~take], z.loc[~take, LIVE].to_numpy(float))
        values[name] = out
    return values


@threadpool_limits.wrap(limits=1)
def run():
    source = OUT / "inputs.parquet"
    proof = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert PLAN.read_bytes() == (ROOT / PLAN.name).read_bytes()
    assert (
        proof["plan"] == c.file_sha(PLAN)
        and proof["sha"] == c.file_sha(source)
        and proof["odds_invariant"]
    )
    rows = pd.read_parquet(source)
    assert rows.race_date.is_monotonic_increasing
    prior = mistakes(rows)
    rows = rows.join(prior)
    report = dict(
        plan=proof["plan"],
        source=proof["sha"],
        code=c.file_sha(__file__),
        arms=ARMS,
        folds={},
    )
    parts = []
    for year in range(2024, 2027):
        for month in (1, 7):
            day = dt.date(year, month, 1)
            until = dt.date(year + (month == 7), 7 if month == 1 else 1, 1)
            learn = rows.loc[
                rows.race_date.between(
                    str(day.replace(year=year - 3)), str(day - dt.timedelta(days=8))
                )
                & rows.field_size.ge(8)
            ]
            test = rows.loc[
                rows.race_date.between(str(day), str(until), inclusive="left")
            ]
            assert (
                learn.race_date.str[:7].nunique() == 36
                and learn.race_date.max() < test.race_date.min()
            )
            for target in [test.race_date.min(), test.race_date.max()]:
                censored = rows.loc[rows.race_date.le(target)].copy()
                censored.loc[censored.race_date.eq(target), EVENTS] = False
                ii = censored.index[censored.race_date.eq(target)]
                pd.testing.assert_frame_equal(
                    mistakes(censored).loc[ii], prior.loc[ii], check_exact=True
                )
            params = train(learn)
            features = test.drop(columns=EVENTS)
            result = predict(features, params)
            probe = predict(features.assign(**d.f.parent.ODDS_PROBES), params)
            block = test[K + EVENTS + LIVE + BASE + ["age"]].copy()
            for model, arr in result.items():
                np.testing.assert_array_equal(arr, probe[model])
                block[[model + "_" + e for e in EVENTS]] = arr
            parts.append(block)
            report["folds"][str(day)] = dict(
                start=learn.race_date.min(),
                last=learn.race_date.max(),
                races=learn.race_id.nunique(),
                test_races=test.race_id.nunique(),
                params=params,
            )
            print(day, len(test), flush=True)
    path = OUT / "predictions.parquet"
    pd.concat(parts, ignore_index=True).to_parquet(path, index=False)
    report.update(
        predictions=c.file_sha(path), odds_invariant=True, history_checked=True
    )
    c.write(OUT / "report.json", c.seal(report, "report_sha"))


if __name__ == "__main__":
    run()
