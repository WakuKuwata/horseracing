"""Independent checks of the frozen dirt reference, stabilized slopes and scores."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from .dirt_second_audit import (
    KEY,
    Y,
    METRICS,
    OUT as OLD,
    c,
    cols,
    period_mask,
    reference,
)

OUT = OLD.parent / "rolling-dirt-stability-v1"
DOC = c.ROOT / "docs/research/dirt-stability.csv"
NAMES = METRICS + ["exact2_brier", "exact2_market_pp"]
PERIODS = {"all", "late", "latest_year", "2025+"} | {
    f"{y}{h}" for y in (2024, 2025, 2026) for h in ("", "H1", "H2")
}
REFS = {"v32", "third30"}


def archive():
    history, prices = reference()
    receipt = c.sealed(c.read(OLD / "audit.json"), "audit_sha")
    assert receipt["predictions"] == c.file_sha(OLD / "predictions.parquet")
    assert receipt["prices"] == c.file_sha(prices)
    x = history[history.race_date.ge("2024")].reset_index(drop=True)
    ref = pd.read_parquet(
        OLD / "predictions.parquet", columns=KEY + Y + cols("v32") + cols("third30")
    )
    fields = KEY + Y + cols("v32")
    pd.testing.assert_frame_equal(ref[fields], x[fields], check_exact=True)
    x[cols("third30")] = ref[cols("third30")]
    assert len(x) == 62636 and x.race_id.nunique() == 4417
    return x, prices


def load_predictions(src, path):
    p = pd.read_parquet(path)
    assert not p.duplicated(KEY).any()
    common = [k for k in KEY + Y + cols("v32") + cols("third30") if k in p]
    ref = src.merge(p[KEY], on=KEY, how="inner", validate="one_to_one")
    if path.name == "predictions.parquet":
        assert len(p) == len(src)
        assert set(common) == set(KEY + Y + cols("v32") + cols("third30"))
    assert len(ref) == len(p)
    pd.testing.assert_frame_equal(
        ref[common], p[common], check_exact=True, check_dtype=False
    )
    ids = ref.groupby("race_id", sort=False)
    assert ids.horse_id.transform("size").eq(ref.field_size).all()
    starts = np.flatnonzero(~ref.race_id.duplicated())
    sums = np.add.reduceat(ref[Y].to_numpy(float), starts, axis=0)
    tags = [
        k[:-4] for k in p if k.endswith("_win") and k[:-4] not in REFS | {"v30", "raw"}
    ]
    assert tags
    small = ref.field_size.lt(8).to_numpy()
    for tag in tags:
        values = p[cols(tag)].to_numpy(float)
        assert np.isfinite(values).all() and values.min() > 0 and values.max() < 1
        assert np.diff(values, axis=1).min() >= 0
        np.testing.assert_allclose(
            np.add.reduceat(values, starts, axis=0), sums, atol=1e-10, rtol=0
        )
        np.testing.assert_array_equal(
            values[small], ref.loc[small, cols("v32")].to_numpy(float)
        )
        if path.name != "direct.parquet":
            np.testing.assert_array_equal(values[:, 0], ref.v32_win.to_numpy(float))
    return pd.concat([ref, p[[k for tag in tags for k in cols(tag)]]], axis=1), tags


def measure(q, ratio, tag):
    truth = q[Y].to_numpy(float)
    prediction = q[cols(tag)].to_numpy(float)
    second = (prediction[:, 1] - prediction[:, 0]) - (truth[:, 1] - truth[:, 0])
    nll = -np.log(prediction[truth[:, 0] == 1, 0]).mean()
    brier = ((prediction[:, 1:] - truth[:, 1:]) ** 2).mean(axis=0)
    masks = [ratio > 1.5, ratio < 2 / 3]
    errors = np.array(
        [prediction[mask].mean(axis=0) - truth[mask].mean(axis=0) for mask in masks]
    )
    gap = np.mean(np.abs(errors)) * 100
    second_gap = np.mean([abs(second[mask].mean()) for mask in masks]) * 100
    return np.array([nll, *brier, gap, np.mean(second**2), second_gap])


def check_scores(panel, tags, prices, table):
    market = panel[KEY].merge(
        pd.read_parquet(prices), on=KEY, how="left", validate="one_to_one"
    )
    assert market[KEY].equals(panel[KEY])
    raw = 1 / market.odds10_win
    assert raw.isna().groupby(panel.race_id).nunique().eq(1).all()
    ratio = panel.v32_win * (raw.groupby(panel.race_id).transform("sum") / raw)
    if len(panel) == 62636:
        assert panel[ratio.notna()].race_id.nunique() == 2683
    worst = 0.0
    assert not table.duplicated(["arm", "reference", "period"]).any()
    assert set(table.period) == PERIODS
    for key, rows in table.groupby("period"):
        dates = panel.race_date
        mask = dates.ge("2025-07-01") if key == "late" else period_mask(dates, key)
        q = panel[mask]
        x = ratio[mask].to_numpy(float)
        assert (
            rows.days.eq(q.race_date.nunique()).all()
            and rows.races.eq(q.race_id.nunique()).all()
        )
        assert rows.rows.eq(len(q)).all()
        assert (
            rows.higher.eq((x > 1.5).sum()).all()
            and rows.lower.eq((x < 2 / 3).sum()).all()
        )
        assert rows.market_races.eq(q.race_id[np.isfinite(x)].nunique()).all()
        actual = {k: measure(q, x, k) for k in set(tags) | REFS}
        for arm in tags:
            assert set(rows[rows.arm.eq(arm)].reference) == REFS - {arm}
        for _, r in rows.iterrows():
            base = actual[r.reference]
            trial = actual[r.arm]
            for suffix, want in (
                ("base", base),
                ("new", trial),
                ("delta", trial - base),
            ):
                observed = r[[name + "_" + suffix for name in NAMES]].to_numpy(float)
                np.testing.assert_allclose(observed, want, rtol=0, atol=1e-11)
                worst = max(worst, float(abs(observed - want).max()))
    return dict(rows=len(table), max_error=worst)


def design(frame, third=False):
    label = "place" if third else "top2"
    z = frame.copy()
    low = z.v32_top2 if third else z.v32_win
    high = 1.0 if third else z.v32_place
    z["offset"] = np.log((z["v32_" + label] - low) / (high - z["v32_" + label]))
    z["shift"] = z["v32_" + label] - z["v30_" + label]
    return z


def slopes(model):
    return np.asarray(model["weights"][1:]) / model["scale"]


def score(z, model, weights):
    # Raw-unit slope × training-mean-centered observation, clipped on the original scale.
    centered = z[model["features"]].to_numpy(float) - np.asarray(model["mean"])
    upper = 4 * np.asarray(model["scale"])
    x = np.clip(np.nan_to_num(centered, nan=0.0), -upper, upper)
    return z.offset.to_numpy(float) + x @ weights


def check_allocation(q, logits, room, assigned):
    """Check that all implied intercepts for each race represent the same distribution."""
    assert (assigned > 0).all() and (assigned < room).all()
    sizes = q.groupby("race_id", sort=False).size().to_numpy()
    starts = sizes.cumsum() - sizes
    anchor = assigned * (1 - assigned / room)
    largest = np.repeat(np.maximum.reduceat(anchor, starts), sizes)
    idx = np.minimum.reduceat(
        np.where(anchor == largest, np.arange(len(q)), len(q)), starts
    )
    bias = np.log(assigned[idx] / (room[idx] - assigned[idx])) - logits[idx]
    expected = room * expit(logits + np.repeat(bias, sizes))
    delta = float(abs(expected - assigned).max())
    assert delta < 1e-11, delta
    return delta


def check_arm(q, tag, s2, s3):
    w, b, t = q[cols("v32")].to_numpy(float).T
    _, two, three = q[cols(tag)].to_numpy(float).T
    mass2 = (two - 0.7 * b) / 0.3 - w
    mass3 = (three - 0.7 * t) / 0.3 - two
    return max(
        check_allocation(q, s2, t - w, mass2), check_allocation(q, s3, 1 - two, mass3)
    )


def verify_anchor(panel):
    proof = c.sealed(c.read(OLD / "fits.json"), "fit_sha")
    active = panel[panel.field_size.ge(8)]
    errors = []
    for key, fold in proof["folds"].items():
        if key < "2024":
            continue
        v = active[
            active.race_date.between(
                key,
                str((pd.Timestamp(key) + pd.DateOffset(months=6)).date()),
                inclusive="left",
            )
        ]
        assert fold["last"] <= str((pd.Timestamp(key) - pd.Timedelta(days=8)).date())
        s2 = score(design(v), fold["second"], slopes(fold["second"]))
        s3 = score(design(v, True), fold["outside"], slopes(fold["outside"]))
        errors.append(check_arm(v, "third30", s2, s3))
    return max(errors)


def verify_form(sources):
    """Reconstruct the six latest starts with grouped shifts and a dated join."""
    paths = {Path(k).name: k for k in sources}
    rows = pd.read_parquet(
        paths["training_full.parquet"],
        columns=["horse_id", "race_date", "idm"],
        filters=[("track_code", "=", 2), ("finish_order", ">=", 1)],
    )
    rows = rows.sort_values("race_date")
    assert not rows.duplicated(["race_date", "horse_id"]).any()
    hist = rows.groupby("horse_id", sort=False).idm
    lags = pd.concat([hist.shift(j) for j in range(6)], axis=1)
    rows["recent"] = lags.iloc[:, :3].mean(axis=1)
    rows["before"] = lags.iloc[:, 3:].mean(axis=1)
    rows["day"] = pd.to_datetime(rows.race_date)
    cards = pd.read_parquet(
        paths["features.parquet"],
        columns=KEY + ["idm", "last5_clock_trend", "form_time_gap_km_last"],
        filters=[("track_code", "=", 2), ("race_date", ">=", "2022")],
    )
    z = pd.read_parquet(OLD / "replay/history.parquet")
    z = z.merge(cards, on=KEY, validate="one_to_one")
    z["bound"] = pd.to_datetime(z.race_date) - pd.Timedelta(days=7)
    z = pd.merge_asof(
        z,
        rows[["horse_id", "day", "recent", "before"]],
        left_on="bound",
        right_on="day",
        by="horse_id",
    )
    assert (z.day.isna() | z.day.le(z.bound)).all()
    z["idm_change"] = z.idm - z.recent
    z["idm_recent"] = z.recent - z.before
    z["clock_gain"] = -z.last5_clock_trend
    z["clock_last_gain"] = z.form_time_gap_km_mean3 - z.form_time_gap_km_last
    p = z.v32_top2 - z.v32_win
    z["diverge"] = z.idm_change.clip(lower=0) * z.last5_clock_trend.clip(lower=0)
    z["stale_high"] = z.idm_vs_field.clip(lower=0) * (z.before - z.recent).clip(lower=0)
    z["weak_clock"] = p * z.last5_clock_trend.clip(lower=0)
    z["flat_idm"] = p * (z.recent - z.idm).clip(lower=0)
    z["overlap"] = (
        p.between(0.10, 0.15, inclusive="right")
        & z.idm_vs_field.between(0.0, 5.0, inclusive="right")
    ).astype(float)
    z["trend_missing"] = (
        z[["idm_change", "idm_recent", "clock_gain", "clock_last_gain"]]
        .isna()
        .sum(axis=1)
    )
    return z


def check_stabilized(panel, tags):
    from .dirt_second_audit import model_logits

    recipe = c.sealed(c.read(OUT / "plan.json"), "plan_sha")
    spec = recipe["plan"]
    proof = c.sealed(c.read(OUT / "fits.json"), "fit_sha")
    assert proof["sha"] == c.file_sha(OUT / "predictions.parquet")
    assert proof["plan"] == c.file_sha(OUT / "plan.json") and proof["odds_invariant"]
    old = c.sealed(c.read(OLD / "fits.json"), "fit_sha")
    assert recipe["base"] == old["fit_sha"]
    original = old["folds"]
    assert set(tags) == set(spec["coefficients"]) | set(spec["form"])
    source = verify_form(recipe["sources"])
    features = proof["folds"]["2024-01-01"]["signal"]["two"]["features"][-10:]
    check = pd.read_parquet(OUT / "predictions.parquet", columns=KEY + features)
    ref = source[source.race_date.ge("2024")].reset_index(drop=True)
    pd.testing.assert_frame_equal(check[KEY], ref[KEY], check_exact=True)
    actual = check[features].to_numpy(float)
    rebuilt = ref[features].to_numpy(float)
    np.testing.assert_allclose(actual, rebuilt, rtol=0, atol=1e-12, equal_nan=True)
    feature_error = float(np.nanmax(abs(actual - rebuilt)))
    active = source[source.field_size.ge(8)]
    history = []
    errors = {}
    grads = []
    for key, fold in sorted(proof["folds"].items()):
        day = pd.Timestamp(key)
        train = active[
            active.race_date.between(
                str((day - pd.DateOffset(years=3)).date()),
                str((day - pd.Timedelta(days=8)).date()),
            )
        ]
        assert (
            train.race_date.min(),
            train.race_date.max(),
            train.race_id.nunique(),
        ) == (fold["first"], fold["last"], fold["races"])
        assert fold["orig"]["two"] == original[key]["second"]
        if key >= "2024":
            assert fold["orig"]["three"] == original[key]["outside"]
        end = str((day + pd.DateOffset(months=6)).date())
        val = active[active.race_date.between(key, end, inclusive="left")]
        orig = fold["orig"]
        history.append(orig)
        checked = {}
        for kind in ("orig",) if key < "2024" else ("orig", "trend", "signal"):
            for head, event in [("two", "podium"), ("three", "place")]:
                result, grad = model_logits(train, val, fold[kind][head], event)
                grads.append(grad)
                checked[kind, head] = result
        if key < "2024":
            continue
        q = panel[
            panel.field_size.ge(8) & panel.race_date.between(key, end, inclusive="left")
        ]
        np.testing.assert_array_equal(q[KEY], val[KEY])
        x2, x3 = design(val), design(val, True)
        for tag, (kind, heads, n, pct) in spec["coefficients"].items():

            def tilted(head):
                model = orig[head]
                w = slopes(model)
                names = set(cols("v32")) if kind != "ratio" else set()
                if kind != "prob" and head == "two":
                    names.add("offset")
                if head == "two" or heads == "joint":
                    chosen = np.isin(model["features"], list(names))
                    avg = np.mean([slopes(h[head]) for h in history[-n:]], axis=0)
                    w[chosen] = (w[chosen] * (100 - pct) + avg[chosen] * pct) / 100
                return score(x2 if head == "two" else x3, model, w)

            error = check_arm(q, tag, tilted("two"), tilted("three"))
            errors[tag] = max(errors.get(tag, 0.0), error)
        for tag, (kind, heads) in spec["form"].items():
            third = kind if heads == "joint" else "orig"
            error = check_arm(q, tag, checked[kind, "two"], checked[third, "three"])
            errors[tag] = max(errors.get(tag, 0.0), error)
    assert len(errors) == 34
    return dict(
        errors=errors,
        feature_error=feature_error,
        checked_models=len(grads),
        max_gradient=max(grads),
        anchor_error=verify_anchor(panel),
    )


def check_direct(panel, folder):
    """Enumerate all eligible i,j,k triples using saved conditional scores."""
    stage = c.sealed(c.read(folder / "stage.json"), "stage_sha")
    assert (
        stage["sha"] == c.file_sha(folder / "stage.parquet") and stage["odds_invariant"]
    )
    rows = panel[KEY].merge(
        pd.read_parquet(folder / "stage.parquet"), on=KEY, validate="one_to_one"
    )
    assert rows[KEY].equals(panel[KEY])
    base = panel[cols("v32")].to_numpy(float)
    l2, l3 = rows[["logit2", "logit3"]].to_numpy(float).T
    ref = base.copy()
    for ix in rows.groupby("race_id", sort=False).indices.values():
        n = len(ix)
        if n < 8:
            continue
        mask = np.eye(n, dtype=bool)
        b2 = np.exp(l2[ix] - l2[ix].max()) * (~mask)
        p2 = b2 / b2.sum(axis=1, keepdims=True)
        order = base[ix, 0, None] * p2
        b3 = np.exp(l3[ix] - l3[ix].max()) * (~mask[:, None, :]) * (~mask[None, :, :])
        p3 = b3 / b3.sum(axis=2, keepdims=True)
        ref[ix, 1] = ref[ix, 0] + order.sum(axis=0)
        ref[ix, 2] = ref[ix, 1] + (order[:, :, None] * p3).sum(axis=(0, 1))
    errors = {
        "direct_raw": float(abs(ref - panel[cols("direct_raw")].to_numpy(float)).max())
    }
    for ref_name, tag in [("v32", "v32"), ("third30", "fixed")]:
        for w in (10, 20, 30):
            name = f"direct_{tag}_{w}"
            want = (1 - w / 100) * panel[cols(ref_name)].to_numpy(float) + w / 100 * ref
            errors[name] = float(abs(want - panel[cols(name)].to_numpy(float)).max())
    assert max(errors.values()) < 1e-11
    return errors


def check_windows(panel, folder):
    """Validate the 3/5/7-year fit intervals and extract both model scores."""
    fit = c.sealed(c.read(folder / "fits.json"), "fit_sha")
    assert fit["odds_invariant"] and fit["sha"] == c.file_sha(
        folder / "predictions.parquet"
    )
    errors = {}
    for key, fold in fit["folds"].items():
        day = pd.Timestamp(key)
        end = str((day + pd.DateOffset(months=6)).date())
        stop = str((day - pd.Timedelta(days=8)).date())
        q = panel[
            panel.race_date.between(key, end, inclusive="left") & panel.field_size.ge(8)
        ]
        for n in (3, 5, 7):
            tag = f"window{n}"
            cur = fold[tag]
            assert cur["first"][:7] == str((day - pd.DateOffset(years=n)).date())[:7]
            assert cur["last"] <= stop
            assert cur["races"] == cur["second"]["hits"] == cur["third"]["hits"]
            s2 = score(design(q), cur["second"], slopes(cur["second"]))
            s3 = score(design(q, True), cur["third"], slopes(cur["third"]))
            errors[tag] = max(errors.get(tag, 0.0), check_arm(q, tag, s2, s3))
    return errors


def decisions(table, panel, summary):
    file = DOC.with_name("dirt-stability-decisions.csv")
    assert c.file_sha(file) == summary["table"]
    flags = pd.read_csv(file).set_index("arm")
    assert set(flags.index) == set(table.arm) and not flags.index.duplicated().any()
    horizons = {"all", "2024", "2025", "2026", "2025+", "latest_year", "late"}
    passed = []
    strict = []
    for arm, rows in table[table.period.isin(horizons)].groupby("arm"):
        production = rows[rows.reference.eq("v32")].set_index("period")
        assert set(production.index) == horizons
        fixed = panel[arm + "_win"].to_numpy() == panel.v32_win.to_numpy()
        ok = 0
        all_three = True
        for k, row in production.iterrows():
            s = (
                panel.race_date.ge("2025-07-01")
                if k == "late"
                else period_mask(panel.race_date, k)
            )
            rank = row.win_nll_delta < 0
            place = row.top2_brier_delta < 0 and row.place_brier_delta < 0
            all_three &= rank and place
            assert (row.max_win_change == 0) == fixed[s].all()
            ok += int((fixed[s].all() or rank) and place and row.market_pp_delta < 0)
        lock = rows[rows.period.eq("all") & rows.reference.eq("third30")]
        no_worse = bool(
            len(lock) == 1 and max(lock.iloc[0][k + "_delta"] for k in METRICS) <= 0
        )
        allow = (
            ok == len(horizons)
            and no_worse
            and production.loc["late", "exact2_market_pp_delta"] < 0
        )
        result = flags.loc[arm]
        assert result.passed == ok and result.overall_vs_lock == no_worse
        assert result.strict_three == all_three and result.eligible == allow
        if allow:
            passed.append(arm)
        if all_three:
            strict.append(arm)
    assert set(passed) == set(summary["eligible"])
    return dict(eligible=passed, strict=strict, arms=len(flags))


def main():
    src, prices = archive()
    panel, tags = load_predictions(src, OUT / "predictions.parquet")
    verify = check_stabilized(panel, tags)
    print(
        "checked stabilization",
        len(tags),
        max(verify["errors"].values()),
        verify["max_gradient"],
        flush=True,
    )
    summary = c.sealed(c.read(OUT / "scores.json"), "score_sha")
    assert summary["scores"] == c.file_sha(DOC) and summary["prices"] == c.file_sha(
        prices
    )
    files = {"predictions": c.file_sha(OUT / "predictions.parquet")}
    for source, sha in summary["inputs"].items():
        path = OUT / (source + ".parquet")
        raw = OLD.parent / ("rolling-dirt-" + source + "-v1") / "predictions.parquet"
        assert c.file_sha(raw) == sha
        extra, names = load_predictions(src, path)
        new = [k for name in names for k in cols(name)]
        orig = src[KEY].merge(
            pd.read_parquet(raw, columns=KEY + new), on=KEY, validate="one_to_one"
        )
        pd.testing.assert_frame_equal(extra[KEY + new], orig, check_exact=True)
        assert not set(tags) & set(names)
        panel = pd.concat([panel, extra[new]], axis=1)
        tags += names
        files[source] = c.file_sha(path)
        if source == "direct":
            verify["direct_errors"] = check_direct(extra, raw.parent)
        if source == "windows":
            verify["window_errors"] = check_windows(extra, raw.parent)
    table = pd.read_csv(DOC, float_precision="round_trip")
    assert set(table.arm) == set(tags) | {"third30"}
    metrics = check_scores(panel, tags + ["third30"], prices, table)
    print("metrics", metrics, flush=True)
    report = c.seal(
        dict(
            **verify,
            metrics=metrics,
            decision=decisions(table, panel, summary),
            files=files,
            scores=summary["score_sha"],
            code=c.file_sha(Path(__file__)),
        ),
        "audit_sha",
    )
    c.write(OUT / "audit.json", report)


if __name__ == "__main__":
    main()
