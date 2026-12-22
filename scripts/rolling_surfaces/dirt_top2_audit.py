"""Check v32, both caps and the score table without importing the candidate code."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from scripts.jrdb_morning184 import common as c
from . import flat_podium as archive

AR = archive.AR
OUT = AR / "rolling-dirt-top2-v1"
DOC = c.ROOT / "docs/research/dirt-top2.csv"
KEY = ["race_date", "race_id", "horse_id", "horse_number"]
Y = ["win", "top2", "place"]
METRICS = ["win_nll", "top2_brier", "place_brier", "market_pp"]


def cols(tag):
    return [f"{tag}_{name}" for name in Y]


def reference():
    """Load pre-experiment OOF outputs and prices from separate sealed files."""
    old = AR / "rolling-dirt-holdout-v1"
    recent = AR / "rolling-dirt-podium-v1"
    market = AR / "rolling-surfaces-v1"
    paths = {
        old / "full.parquet": c.sealed(c.read(old / "fits.json"), "fit_sha")["full"][
            "sha"
        ],
        archive.OUT / "dirt.parquet": c.sealed(
            c.read(archive.OUT / "dirt.json"), "fit_sha"
        )["predictions"],
        recent / "predictions.npz": c.sealed(c.read(recent / "fit.json"), "fit_sha")[
            "predictions"
        ],
        market / "market/market.parquet": c.sealed(
            c.read(market / "dirt/scores.json"), "scores_sha"
        )["prices"],
    }
    for path, sha in paths.items():
        assert c.file_sha(path) == sha
    a = pd.read_parquet(old / "full.parquet")
    b = pd.read_parquet(archive.OUT / "dirt.parquet")
    with np.load(recent / "predictions.npz") as data:
        b[cols("w50_t30")] = data["w50_t30"]
    b[cols("v30")] = b[cols("base")].to_numpy(float)
    b[cols("raw")] = b[cols("form_multi_48")].to_numpy(float)
    src = pd.concat([a, b], ignore_index=True)[
        KEY + Y + cols("w50_t30") + cols("v30") + cols("raw")
    ]
    age = pd.read_parquet(
        archive.F,
        columns=KEY + ["age"],
        filters=[("track_code", "=", 2), ("race_date", ">=", "2022")],
    )
    src = src.merge(age, on=KEY, validate="one_to_one")
    assert (
        src.race_date.is_monotonic_increasing
        and len(src) == 107658
        and src.race_id.nunique() == 7590
    )
    src["field_size"] = src.groupby("race_id").win.transform("size")
    return src, market / "market/market.parquet"


def recurrent(z, current, base):
    """Recalculate qualifying segments solely from the four preceding half-years."""
    win = current[:, 0]
    eligible = (win > 0.2) & z.field_size.ge(8).to_numpy()
    group = 2 * (win > 0.3).astype(int) + z.age.ge(4).to_numpy(int)
    selection = np.zeros((len(z), 2), bool)
    date = pd.to_datetime(z.race_date)
    halves = (date.dt.year * 2 + date.dt.month.gt(6)).to_numpy()
    y = z[Y].to_numpy(float)
    for day in pd.date_range("2024-01-01", "2026-07-01", freq="6MS"):
        h = day.year * 2 + int(day.month == 7)
        hist = (
            (halves >= h - 4)
            & (halves < h)
            & date.le(day - pd.Timedelta(days=8)).to_numpy()
        )
        for group_id in range(4):
            for k in (0, 1):
                active = eligible & (group == group_id) & (current[:, k] > base[:, k])
                counts, errors = [], []
                for t in range(h - 4, h):
                    m = active & hist & (halves == t)
                    counts.append(m.sum())
                    errors.append(current[m, k].sum() - y[m, k].sum())
                if (
                    min(counts) >= 30
                    and np.sum(np.array(errors) > 0) >= 3
                    and sum(errors) > 0
                ):
                    selection[active & (halves == h), k] = True
    return selection


def cap_by_race(z, base, raw, current, mask):
    # Solve for a single coefficient on all downward shifts in each race
    # so that the new positive shifts and losses match exactly.
    out = current.copy()
    for idx in z.groupby("race_id", sort=False).indices.values():
        if not mask[idx].any():
            continue
        for k in np.flatnonzero(mask[idx].any(0)):
            shift = raw[idx, k] - base[idx, k]
            positive = np.maximum(shift, 0) * np.where(
                mask[idx, k], 0.25, (0.5, 0.3)[k]
            )
            loss = np.maximum(-shift, 0)
            out[idx, k] = base[idx, k] + positive - loss * (positive.sum() / loss.sum())
    assert (np.diff(out, axis=1) >= 0).all()
    return out


def check_predictions(z, panel):
    pd.testing.assert_frame_equal(
        z[KEY + Y + ["age", "field_size"]],
        panel[KEY + Y + ["age", "field_size"]],
        check_dtype=False,
        check_exact=True,
    )
    # Compare fresh fits to the sealed predictions. The raw head is mixed at
    # 50% or 30%, so compare each fit before checking the new rules separately.
    base, raw = [panel[cols(tag)].to_numpy(float) for tag in ("v30", "raw")]
    current = base * [0.5, 0.7, 0.5] + raw * [0.5, 0.3, 0.5]
    archive_errors = {}
    for tag, p, tol in (
        ("v30", base, 1e-11),
        ("raw", raw, 2e-10),
        ("w50_t30", current, 1e-10),
    ):
        archived = z[cols(tag)].to_numpy(float)
        archive_errors[tag] = float(abs(archived - p).max())
        np.testing.assert_allclose(archived, p, atol=tol, rtol=0)
    gate = np.zeros((len(z), 2), bool)
    gate[:, 1] = (
        (current[:, 0] > 0.2)
        & (current[:, 1] > base[:, 1])
        & z.field_size.ge(8).to_numpy()
    )
    recurring = recurrent(z, current, base)
    pred = {
        "v32": current,
        "cap": cap_by_race(z, base, raw, current, gate),
        "repeat": cap_by_race(z, base, raw, current, recurring),
    }
    recent = z.race_date.ge("2024").to_numpy()
    first = np.flatnonzero(~z.race_id.duplicated())
    sums = np.add.reduceat(z[Y].to_numpy(float), first, axis=0)
    errors = {}
    for tag in (*pred, "second"):
        p = panel[cols(tag)].to_numpy(float)
        valid = recent if tag in ("repeat", "second") else np.ones(len(z), bool)
        assert np.isnan(p[~valid]).all()
        assert (
            p[valid].min() > 0
            and p[valid].max() < 1
            and np.diff(p[valid], axis=1).min() >= 0
        )
        np.testing.assert_allclose(
            np.add.reduceat(p, first, axis=0)[valid[first]],
            sums[valid[first]],
            atol=1e-10,
            rtol=0,
        )
        small = valid & z.field_size.lt(8).to_numpy()
        np.testing.assert_array_equal(p[small], base[small])
        if tag in ("cap", "repeat", "second"):
            np.testing.assert_array_equal(
                p[valid, 2], panel.v32_place.to_numpy()[valid]
            )
            if tag != "repeat":
                np.testing.assert_array_equal(
                    p[valid, 0], panel.v32_win.to_numpy()[valid]
                )
        if tag in pred:
            err = float(abs(p[valid] - pred[tag][valid]).max())
            assert err < 1e-11, (tag, err)
            errors[tag] = err
    breakdown = {}
    change = pred["cap"][:, 1] - current[:, 1]
    target = z.top2.to_numpy(float)
    loss = (pred["cap"][:, 1] - target) ** 2 - (current[:, 1] - target) ** 2
    for label, mask in (("all", recent), ("2022-23", ~recent)):
        breakdown[label] = {}
        for segment, rows in (("cap", change < -1e-14), ("refund", change > 1e-14)):
            idx = mask & rows
            breakdown[label][segment] = dict(
                races=int(z.race_id[idx].nunique()),
                rows=int(idx.sum()),
                actual=float(target[idx].mean()),
                baseline=float(current[idx, 1].mean()),
                new=float(pred["cap"][idx, 1].mean()),
                contribution=float(loss[idx].sum() / mask.sum()),
            )
    return dict(
        archive_errors=archive_errors,
        breakdown=breakdown,
        max_errors=errors,
        cap_rows=int(gate.sum()),
        repeat_rows=recurring.sum(axis=0).tolist(),
    )


def audit_second(panel):
    """Check fit stationarity and solve the one-slot constraint per race."""
    fit = c.sealed(c.read(OUT / "fits.json"), "fit_sha")
    history = c.sealed(c.read(OUT / "history.json"), "history_sha")
    assert fit["source"] == history["history_sha"] and fit["sha"] == c.file_sha(
        OUT / "predictions.parquet"
    )
    assert history["sha"] == c.file_sha(OUT / "history.parquet")
    h = pd.read_parquet(OUT / "history.parquet")
    pd.testing.assert_frame_equal(
        h[KEY + Y + cols("v32")], panel[KEY + Y + cols("v32")], check_exact=True
    )
    h["offset"] = np.log((h.v32_top2 - h.v32_win) / (h.v32_place - h.v32_top2))
    h["shift"] = h.v32_top2 - h.v30_top2
    worst, grad = 0.0, 0.0
    for key, params in fit["folds"].items():
        if key < "2024":
            assert not params
            continue
        day = pd.Timestamp(key)
        start = str((day - pd.DateOffset(years=3)).date())
        stop = str((day - pd.Timedelta(days=8)).date())
        end = str((day + pd.DateOffset(months=6)).date())
        past = h[h.race_date.between(start, stop) & h.field_size.ge(8)]
        assert (
            past.race_date.min() == params["start"]
            and past.race_date.max() == params["last"]
        )
        train = past[past.place & ~past.win]
        active = h[h.race_date.between(key, end, inclusive="left") & h.field_size.ge(8)]
        model = params["model"]
        features = model["features"]
        assert not any("odds" in f or f in Y for f in features)
        assert (
            len(train)
            == model["samples"]
            == 2 * model["hits"]
            == 2 * past.race_id.nunique()
        )
        mu = train[features].mean()
        sd = train[features].std(ddof=0).clip(lower=1e-6)
        np.testing.assert_allclose(mu, model["mean"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(sd, model["scale"], atol=1e-12, rtol=0)
        w = np.array(model["weights"])

        def design(q):
            x = ((q[features] - mu) / sd).clip(-4, 4).fillna(0).to_numpy(float)
            return np.column_stack((np.ones(len(q)), x))

        x = design(train)
        risk = expit(x @ w + train.offset.to_numpy()) - train.top2.to_numpy(float)
        grad = max(grad, float(np.abs(x.T @ risk / len(x) + 0.02 * w).max()))
        score = design(active) @ w + active.offset.to_numpy()
        room = (active.v32_place - active.v32_win).to_numpy()
        second = np.empty(len(active))
        for idx in active.groupby("race_id", sort=False).indices.values():

            def mass(bias):
                return expit(score[idx] + bias) * room[idx]

            bias = brentq(lambda b: mass(b).sum() - 1.0, -60.0, 60.0, xtol=1e-14)
            second[idx] = mass(bias)
        top2 = active.v32_top2 * 0.7 + 0.3 * (active.v32_win + second)
        worst = max(
            worst, float(abs(panel.loc[active.index, "second_top2"] - top2).max())
        )
    assert worst < 1e-11 and grad < 1e-6, (worst, grad)
    return dict(max_second_error=worst, max_gradient=grad)


def period_mask(d, key):
    if key == "all":
        return d.ge("2024")
    if key == "2025+":
        return d.ge("2025")
    if key == "latest_year":
        return d.ge("2025-11-02")
    if key == "2022-23":
        return d.lt("2024")
    half = d.str[:4] + np.where(d.str[5:7].lt("07"), "H1", "H2")
    return half.str.startswith(key)


def check_scores(panel, table, prices):
    x = panel[KEY].merge(
        pd.read_parquet(prices), on=KEY, how="left", validate="one_to_one"
    )
    odds = 1 / x.odds10_win
    market = odds / odds.groupby(x.race_id).transform("sum")
    assert x.groupby("race_id").odds10_win.count().isin([0, *range(5, 19)]).all()
    assert x.odds10_win.isna().groupby(x.race_id).nunique().eq(1).all()
    assert not table.duplicated(["period", "cohort", "arm"]).any()
    assert len(table) == 86 and set(table.cohort) == {"v32", "v30"}
    worst = 0.0
    for (cohort, key), rows in table.groupby(["cohort", "period"]):
        active = period_mask(panel.race_date, str(key))
        q = panel.loc[active]
        y = q[Y].to_numpy(float)
        ratio = (q[cohort + "_win"] / market[active]).to_numpy()
        groups = (ratio > 1.5, ratio < 2 / 3)
        assert rows.races.eq(q.race_id.nunique()).all()
        assert rows.rows.eq(len(q)).all() and rows.days.eq(q.race_date.nunique()).all()
        assert (
            rows.higher.eq(groups[0].sum()).all()
            and rows.lower.eq(groups[1].sum()).all()
        )
        assert rows.market_races.eq(q.race_id[market[active].notna()].nunique()).all()

        def measure(tag):
            p = q[cols(tag)].to_numpy(float)
            nll = -np.log(p[y[:, 0] == 1, 0]).mean()
            brier = ((p[:, 1:] - y[:, 1:]) ** 2).mean(axis=0)
            gap = np.abs(np.stack([p[g].mean(0) - y[g].mean(0) for g in groups])).mean()
            return np.array([nll, *brier, 100 * gap])

        baseline = measure("v32")
        for _, row in rows.iterrows():
            candidate = measure(row.arm)
            for suffix, want in [
                ("base", baseline),
                ("new", candidate),
                ("delta", candidate - baseline),
            ]:
                actual = row[[tag + "_" + suffix for tag in METRICS]].to_numpy(float)
                if suffix == "delta":
                    worst = max(worst, float(np.abs(want - actual).max()))
                np.testing.assert_allclose(want, actual, rtol=0, atol=1e-11)
    return dict(score_rows=len(table), max_delta_error=worst)


def main():
    src, prices = reference()
    path = OUT / "predictions.parquet"
    panel = pd.read_parquet(path)
    data = check_predictions(src, panel)
    data.update(audit_second(panel))
    data.update(check_scores(panel, pd.read_csv(DOC), prices))
    report = c.seal(
        dict(
            **data,
            code=c.file_sha(Path(__file__)),
            predictions=c.file_sha(path),
            scores=c.file_sha(DOC),
            prices=c.file_sha(prices),
        ),
        "audit_sha",
    )
    c.write(OUT / "audit.json", report)
    print(data)


if __name__ == "__main__":
    main()
