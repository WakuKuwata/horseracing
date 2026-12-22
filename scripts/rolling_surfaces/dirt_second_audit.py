"""Independent race-level checks for the follow-up dirt placement experiments."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from .dirt_top2_audit import OUT as PREVIOUS, KEY, Y, METRICS, c, cols, period_mask


def reference():
    receipt = c.sealed(c.read(PREVIOUS / "audit.json"), "audit_sha")
    history = c.sealed(c.read(PREVIOUS / "history.json"), "history_sha")
    assert history["sha"] == c.file_sha(PREVIOUS / "history.parquet")
    assert receipt["predictions"] == c.file_sha(PREVIOUS / "predictions.parquet")
    prices = PREVIOUS.parent / "rolling-surfaces-v1/market/market.parquet"
    assert receipt["prices"] == c.file_sha(prices)
    src = pd.read_parquet(PREVIOUS / "history.parquet")
    assert not src.duplicated(KEY).any() and src.race_date.is_monotonic_increasing
    ref = pd.read_parquet(PREVIOUS / "predictions.parquet")
    common = KEY + Y + cols("v32")
    pd.testing.assert_frame_equal(src[common], ref[common], check_exact=True)
    src[cols("second")] = ref[cols("second")]
    return src, prices


def check_fit(train, valid, model, target):
    """Verify a penalized Bernoulli fit and score with the training moments only."""
    features = model["features"]
    assert not any("odds" in f or f in Y for f in features)
    assert len(train) == model["samples"] and model["hits"] == target.sum()
    mean = train[features].mean().fillna(0)
    scale = train[features].std(ddof=0).fillna(1).clip(lower=1e-6)
    np.testing.assert_allclose(mean, model["mean"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(scale, model["scale"], rtol=0, atol=1e-12)

    def design(rows):
        x = ((rows[features] - mean) / scale).clip(-4, 4).fillna(0).to_numpy(float)
        return np.column_stack((np.ones(len(rows)), x))

    x = design(train)
    w = np.asarray(model["weights"])
    residual = expit(train.offset.to_numpy(float) + x @ w) - target.to_numpy(float)
    grad = float(np.abs(x.T @ residual / len(train) + 0.02 * w).max())
    assert grad < 1e-6, grad
    return valid.offset.to_numpy(float) + design(valid) @ w, grad


def allocate(rows, logits, room):
    result = np.empty(len(rows))
    for ix in rows.groupby("race_id", sort=False).indices.values():

        def probabilities(bias):
            return room[ix] * expit(logits[ix] + bias)

        bias = brentq(lambda b: probabilities(b).sum() - 1, -60, 60, xtol=1e-14)
        result[ix] = probabilities(bias)
    return result


OUT = PREVIOUS.parent / "rolling-dirt-second-v1"
DOC = c.ROOT / "docs/research/dirt-second.csv"
WEIGHTS = range(10, 31, 5)
DIRECTIONS = {
    f"u{u}_d{d}": (u / 100, d / 100) for u in WEIGHTS for d in WEIGHTS if u != d
}


def verify_direction(rows, tag, rates=None):
    """Recover the unique per-field shift from unconstrained runners; check active bounds."""
    up, down = DIRECTIONS[tag] if rates is None else rates
    old = (rows.v32_top2 - rows.v32_win).to_numpy(float)
    room = (rows.v32_place - rows.v32_win).to_numpy(float)
    change = (rows.second_top2 - rows.v32_top2).to_numpy(float) / 0.30
    requested = old + change * np.where(change > 0, up, down)
    actual = (rows[tag + "_top2"] - rows.v32_win).to_numpy(float)
    assert ((actual - old) * change >= -1e-14).all()
    shifts = np.log(actual / (room - actual)) - np.log(requested / (room - requested))
    free = abs(actual - old) > 1e-12
    assert free.any()
    # The free runner with the largest logit derivative denominator is
    # least susceptible to roundoff in the computed intercept.
    ids = (
        pd.Series(actual * (1 - actual / room) * free)
        .groupby(rows.race_id)
        .transform("idxmax")
    )
    active = free[ids]
    # All upward changes may be blocked when history0 applies to every
    # positive revision in a field, in which case the only solution is v32.
    assert np.max(np.where(active, 0.0, requested - old)) < 1e-12
    assert np.max(np.where(active, 0.0, abs(actual - old))) < 1e-12
    projected = room * expit(np.log(requested / (room - requested)) + shifts[ids])
    expected = np.where(
        change > 0, np.maximum(projected, old), np.minimum(projected, old)
    )
    diff = float(abs(expected[active] - actual[active]).max())
    assert diff < 1e-11, (tag, diff)
    return diff


def check_predictions(src, panel):
    ref = src[src.race_date.ge("2024")].reset_index(drop=True)
    keys = KEY + Y + cols("v32") + cols("v30") + ["field_size", "distance"]
    pd.testing.assert_frame_equal(panel[keys], ref[keys], check_exact=True)
    np.testing.assert_allclose(
        panel[cols("second")], ref[cols("second")], atol=1e-11, rtol=0
    )
    assert panel.race_id.nunique() == 4417 and len(panel) == 62636
    first = np.flatnonzero(~panel.race_id.duplicated())
    target = np.add.reduceat(panel[Y].to_numpy(float), first, axis=0)
    assert (
        panel.groupby("race_id", sort=False)
        .size()
        .eq(panel.field_size.iloc[first].to_numpy())
        .all()
    )
    arms = [
        x[:-4] for x in panel if x.endswith("_win") and x not in ("v30_win", "v32_win")
    ]
    small = panel.field_size.lt(8)
    active = panel[~small].reset_index(drop=True)
    assert set(arms) >= set(DIRECTIONS) | {
        "second",
        "mix10",
        "mix15",
        "mix20",
        "mix25",
        "distance30",
        "separate30",
    }
    base = panel[cols("v32")].to_numpy(float)
    errors = {}
    for tag in arms:
        p = panel[cols(tag)].to_numpy(float)
        assert p.min() > 0 and p.max() < 1 and np.diff(p, axis=1).min() >= 0
        np.testing.assert_allclose(
            np.add.reduceat(p, first, axis=0), target, rtol=0, atol=1e-10
        )
        np.testing.assert_array_equal(p[small], base[small])
        np.testing.assert_array_equal(p[:, 0], base[:, 0])
        if not tag.startswith(("separate", "third")):
            np.testing.assert_array_equal(p[:, 2], base[:, 2])
        if tag in DIRECTIONS:
            errors[tag] = verify_direction(active, tag)
        if tag.startswith("mix"):
            expected = (
                base + (ref[cols("second")].to_numpy(float) - base) * int(tag[3:]) / 30
            )
            errors[tag] = float(abs(expected - p).max())
    assert max(errors.values()) < 1e-11
    return arms, errors


def check_scores(panel, table, prices, arms):
    odds = (
        panel[KEY]
        .merge(pd.read_parquet(prices), on=KEY, how="left", validate="one_to_one")
        .odds10_win
    )
    assert odds.notna().groupby(panel.race_id).nunique().eq(1).all()
    q = 1 / odds
    ratio = panel.v32_win * q.groupby(panel.race_id).transform("sum") / q
    assert panel.race_id[ratio.notna()].nunique() == 2683
    assert not table.duplicated(["reference", "arm", "period"]).any()
    dates = panel.race_date
    by_period = set(table.period)
    assert by_period == {"all", "2025+", "latest_year", "late"} | {
        f"{y}{s}" for y in range(2024, 2027) for s in ("", "H1", "H2")
    }
    worst = 0.0
    for key, rows in table.groupby("period"):
        active = dates.ge("2025-07-01") if key == "late" else period_mask(dates, key)
        z = panel.loc[active]
        y = z[Y].to_numpy(float)
        groups = [(ratio[active] > 1.5).to_numpy(), (ratio[active] < 2 / 3).to_numpy()]
        assert rows.races.eq(z.race_id.nunique()).all()
        assert rows.rows.eq(len(z)).all() and rows.days.eq(z.race_date.nunique()).all()
        assert rows.market_races.eq(z.race_id[ratio[active].notna()].nunique()).all()
        measured = {}
        for tag in ["v32", *arms]:
            p = z[cols(tag)].to_numpy(float)
            nll = -np.log(p[y[:, 0] == 1, 0]).mean()
            brier = ((p[:, 1:] - y[:, 1:]) ** 2).mean(axis=0)
            gap = np.abs(np.stack([p[g].mean(0) - y[g].mean(0) for g in groups])).mean()
            err = p[:, 1] - p[:, 0] - (y[:, 1] - y[:, 0])
            second_brier = (err**2).mean()
            second_gap = np.mean([abs(err[g].mean()) for g in groups])
            measured[tag] = np.array(
                [nll, *brier, gap * 100, second_brier, second_gap * 100]
            )
        for ref in ("v32", "second"):
            assert set(rows[rows.reference == ref].arm) == set(arms) - {ref}
        for _, row in rows.iterrows():
            old, new = measured[row.reference], measured[row.arm]
            for label, want in [("base", old), ("new", new), ("delta", new - old)]:
                actual = row[
                    [
                        k + "_" + label
                        for k in METRICS + ["exact2_brier", "exact2_market_pp"]
                    ]
                ].to_numpy(float)
                if label == "delta":
                    worst = max(worst, float(abs(want - actual).max()))
                np.testing.assert_allclose(actual, want, rtol=0, atol=1e-11)
    return dict(score_rows=len(table), max_delta_error=worst)


def model_logits(train, active, model, event):
    if event == "podium":
        obs = train[train.place & ~train.win].copy()
        label = "top2"
    else:
        label = event
        obs = train[~train[Y[Y.index(event) - 1]]].copy()
    valid = active.copy()
    for q in (obs, valid):
        if event == "podium":
            low = q.v32_win
            high = q.v32_place
        else:
            low = q["v32_" + Y[Y.index(event) - 1]]
            high = 1.0
        q["offset"] = np.log((q["v32_" + label] - low) / (high - q["v32_" + label]))
        q["shift"] = q["v32_" + label] - q["v30_" + label]
    assert model["hits"] == train.race_id.nunique()
    return check_fit(obs, valid, model, obs[label])


def distance(rows):
    return np.select([rows.distance <= 1400, rows.distance <= 1800], [0, 1], default=2)


def cells(rows):
    base = rows.v32_top2 - rows.v32_win
    return 3 * distance(rows) + np.select([base < 0.05, base < 0.10], [0, 1], default=2)


def recurring(rows):
    eligible = rows[rows.second_top2 > rows.v32_top2]
    keys = eligible.race_date.str[:4] + np.where(
        eligible.race_date.str[5:7] < "07", "A", "B"
    )
    rs = []
    for i in range(9):
        gaps = []
        for _, q in eligible[cells(eligible) == i].groupby(keys):
            if len(q) >= 30:
                gaps.append(
                    (q.second_top2 - q.v32_win).sum() - int((q.top2 & ~q.win).sum())
                )
        rs.append(
            len(gaps) >= 2
            and np.sum(np.array(gaps) > 0) * 3 >= 2 * len(gaps)
            and sum(gaps) > 0
        )
    return np.array(rs)


def check_models(src, panel, proof):
    source = src[src.field_size >= 8].copy()
    active = panel[panel.field_size >= 8].reset_index(drop=True)
    gradients = []
    errors = {}
    selected = []
    for day in pd.date_range("2023-01-01", "2026-07-01", freq="6MS"):
        key = str(day.date())
        end = str((day + pd.DateOffset(months=6)).date())
        stop = str((day - pd.Timedelta(days=8)).date())
        start = str((day - pd.DateOffset(years=3)).date())
        t = source[source.race_date.between(start, stop)]
        v = source[source.race_date.between(key, end, inclusive="left")]
        m = proof["folds"][key]
        assert (
            t.race_date.min() == m["first"]
            and t.race_date.max() == m["last"]
            and t.race_id.nunique() == m["races"]
        )
        win, two, place = v[cols("v32")].to_numpy(float).T
        scores, g = model_logits(t, v, m["second"], "podium")
        gradients.append(g)
        anchor = two * 0.7 + 0.3 * (win + allocate(v, scores, place - win))
        if key < "2024":
            source.loc[v.index, "second_top2"] = anchor
            continue
        check = active[active.race_date.between(key, end, inclusive="left")]
        np.testing.assert_array_equal(check[KEY], v[KEY])
        errors["second"] = max(
            errors.get("second", 0), float(abs(check.second_top2 - anchor).max())
        )
        prev = t[
            t.race_date.ge(str((day - pd.DateOffset(years=2)).date()))
            & t.race_date.ge("2023")
        ]
        rules = recurring(prev)
        np.testing.assert_array_equal(rules, [r["allow"] for r in m["rules"]])
        selected.extend(rules[cells(v)])
        split = np.empty(len(v))
        for j, model in enumerate(m["distance"]):
            ix = distance(v) == j
            scores, g = model_logits(t[distance(t) == j], v[ix], model, "podium")
            gradients.append(g)
            split[ix] = win[ix] + allocate(v[ix], scores, (place - win)[ix])
        s2, g = model_logits(t, v, m["nonwin"], "top2")
        gradients.append(g)
        s3, g = model_logits(t, v, m["outside"], "place")
        gradients.append(g)
        exact = win + allocate(v, s2, 1 - win)
        final = exact + allocate(v, s3, 1 - exact)
        fixed = anchor + allocate(v, s3, 1 - anchor)
        for w in (10, 20, 30):
            rate = w / 100
            for family, p, u in (
                ("distance", split, place),
                ("separate", exact, final),
                ("third", anchor, fixed),
            ):
                arm = family + str(w)
                a = p if family == "third" else rate * p + (1 - rate) * two
                b = rate * u + (1 - rate) * place
                expected = np.column_stack([win, a, b])
                observed = check[cols(arm)].to_numpy(float)
                errors[arm] = max(
                    errors.get(arm, 0), float(abs(observed - expected).max())
                )
    x = (active.v32_top2 - active.v32_win).to_numpy()
    for prefix, mask in [
        ("history", selected),
        ("p2", (x > 0.10) & (x <= 0.15)),
        ("win", active.v32_win.to_numpy() > 0.20),
    ]:
        for w in (10, 0):
            tag = prefix + str(w)
            errors[tag] = verify_direction(
                active, tag, (np.where(mask, w / 100, 0.3), 0.3)
            )
    assert max(errors.values()) < 1e-11, errors
    return dict(
        errors=errors, max_gradient=max(gradients), checked_models=len(gradients)
    )


def main():
    src, prices = reference()
    proof = c.sealed(c.read(OUT / "fits.json"), "fit_sha")
    path = OUT / "predictions.parquet"
    assert c.file_sha(path) == proof["sha"] and proof["odds_invariant"]
    panel = pd.read_parquet(path)
    arms, errors = check_predictions(src, panel)
    data = check_models(src, panel, proof)
    data["errors"].update(errors)
    assert len(data["errors"]) == len(arms) == 40
    print(
        "verified predictions",
        len(arms),
        max(data["errors"].values()),
        data["max_gradient"],
        flush=True,
    )
    data.update(check_scores(panel, pd.read_csv(DOC), prices, arms))
    report = c.seal(
        dict(
            **data,
            code=c.file_sha(Path(__file__)),
            predictions=c.file_sha(path),
            prices=c.file_sha(prices),
            scores=c.file_sha(DOC),
        ),
        "audit_sha",
    )
    c.write(OUT / "audit.json", report)
    print("verified score rows", data["score_rows"], data["max_delta_error"])


if __name__ == "__main__":
    main()
