"""Frozen v30 model. Only settled prior dirt runners and pre-race columns enter the design."""

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts.jrdb_morning184.common import require

EVENTS = ["win", "top2", "place"]
BASE = ["new_" + k for k in EVENTS]
H = ["win_probability", "top2_probability", "top3_probability"]
INPUTS = [
    "race_date",
    "race_id",
    "horse_id",
    "horse_number",
    "track_code",
    "field_size",
    "distance",
    "age",
    "idm",
    "idm_vs_field",
    "form_early_pos_frac_mean3",
    "form_finish_gain_frac_mean3",
    "form_time_gap_km_mean3",
    "form_last3f_frac_mean3",
    "form_last_same_surface",
    "previous_days_ago",
    "cyb_finish_index",
]
PARAMS = ("0_history", "1_simple", "2_simple")


def features(q, hist):
    past = hist.sort_values(["horse_id", "race_date"]).reset_index(drop=True)
    names = pd.Index(past.horse_id.unique())

    def serial(z):
        return names.get_indexer(z.horse_id) * 100000 + pd.to_datetime(
            z.race_date
        ).to_numpy("datetime64[D]").astype(np.int64)

    k = serial(past)
    require((np.diff(k) > 0).all(), "DIRT_RETENTION_CONSTRAINT")
    today = serial(q)
    i = np.searchsorted(k, today - 7, side="right")[:, None] - np.arange(1, 11)
    present = i >= 0
    i = i.clip(min=0)
    valid = present & (
        names.get_indexer(past.horse_id)[i] == names.get_indexer(q.horse_id)[:, None]
    )
    gap = today[:, None] - k[i]
    require(np.all(gap[valid] >= 7), "DIRT_RETENTION_CONSTRAINT")
    rank = past.finish_order.to_numpy(float)[i]
    wins = valid & (rank == 1)
    score = {}
    for name, weight in [
        ("all", valid.astype(float)),
        ("recent", np.exp2(-np.where(valid, gap, 0) / 150) * valid),
    ]:
        w = (weight * wins).sum(1)
        for depth in (2, 3):
            support = (weight * (rank <= depth)).sum(1)
            # Four pseudo starts at a neutral conversion probability.
            rate = (w + 4 / depth) / (support + 4) - 1 / depth
            score[f"{name}_win_given_{depth}"] = rate
            score[f"{name}_top{depth}_support"] = np.log1p(support)
    score["starts"] = np.log1p(valid.sum(1))
    score["last_second"] = ((rank[:, 0] == 2) & valid[:, 0]).astype(float)
    score["last_first"] = wins[:, 0].astype(float)
    score["near_misses"] = ((rank[:, :3] == 2) & valid[:, :3]).sum(1)
    score["dry_spell"] = np.where(wins.any(1), wins.argmax(1), valid.sum(1))
    score["age4"] = q.age.ge(4).to_numpy(float)
    for depth in (2, 3):
        score[f"older_win_given_{depth}"] = (
            score["age4"] * score[f"all_win_given_{depth}"]
        )
    x = pd.DataFrame(score)
    require(np.isfinite(x.to_numpy()).all(), "DIRT_RETENTION_CONSTRAINT")
    return x


def podium(q, x, fit):
    p = np.ascontiguousarray(q[H].to_numpy(float))
    x = np.ascontiguousarray(x)
    size = q.groupby("race_id", sort=False).size().to_numpy()
    starts = np.r_[0, size.cumsum()[:-1]]
    np.testing.assert_array_equal(
        np.repeat(q.race_id.to_numpy()[starts], size), q.race_id
    )
    # Keep the reduction order identical on sliced and freshly projected cards.
    score = (((x - fit["mean"]) / fit["scale"]) * fit["coef"]).sum(axis=1)

    def allocate(amount, offset, mass):
        target = np.add.reduceat(amount, starts)
        lo, hi = np.full(len(size), -40.0), np.full(len(size), 40.0)
        for _ in range(53):
            mid = (lo + hi) / 2
            cand = mass * expit(offset + np.repeat(mid, size))
            small = np.add.reduceat(cand, starts) < target
            lo, hi = np.where(small, mid, lo), np.where(small, hi, mid)
        return cand

    out = p.copy()
    mass = p[:, 2]
    out[:, 0] = allocate(p[:, 0], logit(p[:, 0] / mass) + score, mass)
    # Preserve the second-versus-third odds up to a common field offset.
    second = allocate(
        p[:, 1] - p[:, 0],
        logit((p[:, 1] - p[:, 0]) / (mass - p[:, 0])),
        mass - out[:, 0],
    )
    out[:, 1] = out[:, 0] + second
    require(
        np.isfinite(out).all()
        and (np.diff(out, axis=1) >= 0).all()
        and np.all((out >= 0) & (out <= 1)),
        "DIRT_RETENTION_PODIUM",
    )
    np.testing.assert_allclose(
        np.add.reduceat(out, starts, axis=0),
        np.add.reduceat(p, starts, axis=0),
        atol=1e-10,
        rtol=0,
    )
    return out


FEATURES = [
    "age4_" + key
    for key in (
        "starts",
        "peak_idm_drop",
        "days_since_peak",
        "idm_trend",
        "finish_trend",
        "recent_finish",
        "last_vs_prior_finish",
        "win_rate",
        "win_if_top2",
        "win_if_top3",
        "starts_since_win",
        "days_since_win",
    )
]
RAW = ["race_date", "horse_id", "track_code", "field_size", "finish_order", "idm"]
LAG = 7


def divide(x, y):
    return np.divide(x, y, out=np.full(x.shape, np.nan), where=y > 0)


def project(cards, history):
    active = cards.track_code.eq(2) & cards.age.ge(4)
    q = cards.loc[active].copy()
    ref = (
        history.loc[history.track_code.eq(2) & history.finish_order.ge(1), RAW]
        .sort_values(["horse_id", "race_date"])
        .reset_index(drop=True)
    )
    require(
        not ref.duplicated(["horse_id", "race_date"]).any(), "DIRT_RETENTION_CONSTRAINT"
    )
    hkey = pd.Index(ref.horse_id.unique())

    def day(z):
        return pd.to_datetime(z.race_date).to_numpy("datetime64[D]").astype(np.int64)

    def serial(z):
        return hkey.get_indexer(z.horse_id) * 100000 + day(z)

    sorted_key = serial(ref)
    require((np.diff(sorted_key) > 0).all(), "DIRT_RETENTION_CONSTRAINT")
    index = np.searchsorted(sorted_key, serial(q) - LAG, side="right")[
        :, None
    ] - np.arange(1, 11)
    present = index >= 0
    index = index.clip(min=0)
    found = present & (
        hkey.get_indexer(ref.horse_id)[index] == hkey.get_indexer(q.horse_id)[:, None]
    )
    gap = day(q)[:, None] - day(ref)[index]
    require((gap[found] >= LAG).all(), "DIRT_RETENTION_CONSTRAINT")
    n = found.sum(1)
    idm = ref.idm.to_numpy(float)[index]
    finish = ref.finish_order.to_numpy(float)[index]
    merit = 1 - (finish - 1) / (ref.field_size.to_numpy(float)[index] - 1)

    def mean(x, start, end):
        mask = found[:, start:end]
        return divide(np.where(mask, x[:, start:end], 0.0).sum(1), mask.sum(1))

    best = np.argmax(np.where(found, idm, -np.inf), axis=1)
    idx = np.arange(len(q))
    won = found & (finish == 1)
    wins = won.sum(1)
    last = np.argmax(won, axis=1)
    values = np.column_stack(
        [
            n,
            np.where(
                n, idm[idx, best] - q.idm.to_numpy(float, na_value=np.nan), np.nan
            ),
            np.where(n, gap[idx, best], np.nan),
            mean(idm, 0, 3) - mean(idm, 3, 10),
            mean(merit, 0, 3) - mean(merit, 3, 10),
            mean(merit, 0, 3),
            mean(merit, 0, 1) - mean(merit, 1, 4),
            divide(wins, n),
            divide(wins, (found & (finish <= 2)).sum(1)),
            divide(wins, (found & (finish <= 3)).sum(1)),
            np.where(wins, last, n),
            np.where(wins, gap[idx, last], np.nan),
        ]
    )
    return cards.join(pd.DataFrame(values, columns=FEATURES, index=q.index))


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
    require(list(x) == params["features"], "DIRT_RETENTION_FEATURES")
    vals = np.nan_to_num(
        (x.to_numpy(float, na_value=np.nan) - params["mean"]) / params["scale"], nan=0.0
    )
    return np.ascontiguousarray(np.column_stack([np.ones(len(x)), vals.clip(-4, 4)]))


def predict(z, params):
    require(not set(EVENTS).intersection(z), "DIRT_RETENTION_LABELS")
    take = z.field_size.ge(8).to_numpy()
    x = z.loc[take]
    offsets, designs = design(x)
    scores = {}
    for k, p in params.items():
        i, name = k.split("_")
        add = matrix(designs[name], p) @ p["weights"]
        if i == "0":
            add[x.age.lt(4).to_numpy(bool)] = 0.0
        scores[k] = offsets[int(i)] + add
    counts = x.groupby("race_id", sort=False).size().to_numpy()
    starts = counts.cumsum() - counts
    ix = np.repeat(np.arange(len(counts)), counts)
    require(
        (x.race_id.to_numpy()[starts][ix] == x.race_id.to_numpy()).all(),
        "DIRT_RETENTION_CONSTRAINT",
    )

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
    same_age = x.age.ge(4).groupby(x.race_id).transform("any").to_numpy(bool)

    win = np.where(same_age, allocate(scores["0_history"], 1.0, b), a)
    top2 = win + allocate(scores["1_simple"], 1 - win, 1.0)
    place = top2 + allocate(scores["2_simple"], 1 - top2, 1.0)
    out = np.column_stack((win, top2, place))
    require(
        len(out) == len(z)
        and np.isfinite(out).all()
        and (out > 0).all()
        and (out <= 1).all()
        and (np.diff(out, axis=1) >= 0).all()
        and np.allclose(
            np.add.reduceat(out, starts, axis=0), [1, 2, 3], rtol=0, atol=1e-12
        ),
        "DIRT_RETENTION_MASS",
    )
    return out


def enrich(rows, history):
    # The release ledger contains only completed past fields. Apply the date
    # lag again for each query, including when replaying older collection dates.
    q = rows[INPUTS].reset_index(drop=True).copy()
    require(
        q.track_code.eq(2).all() and q.field_size.ge(8).all() and q.age.notna().all(),
        "DIRT_RETENTION_FIELD",
    )
    hist = history.loc[history.track_code.eq(2)]
    require(hist.finish_order.ge(1).any(), "DIRT_RETENTION_NO_HISTORY")
    x = features(q, hist.loc[hist.finish_order.ge(1)])
    z = project(q, hist).join(x.add_prefix("form_"))
    past = hist.loc[hist.new_win.notna()].sort_values(["horse_id", "race_date"])
    names = pd.Index(past.horse_id.unique())

    def key(frame):
        return names.get_indexer(frame.horse_id) * 100000 + frame.race_date.to_numpy(
            "datetime64[D]"
        ).astype(np.int64)

    k = key(past)
    require(len(k) > 0 and (np.diff(k) > 0).all(), "DIRT_RETENTION_HISTORY_ORDER")
    pos = np.searchsorted(k, key(q) - 7, side="right")[:, None] - np.arange(1, 6)
    idx = pos.clip(min=0)
    seen = (pos >= 0) & (
        names.get_indexer(past.horse_id)[idx] == names.get_indexer(q.horse_id)[:, None]
    )
    err = past[EVENTS].to_numpy(float) - past[BASE].to_numpy(float)
    z[["err_" + k for k in EVENTS]] = (err[idx] * seen[:, :, None]).sum(1) / (
        3 + seen.sum(1)[:, None]
    )
    return z, x.to_numpy(float)
