"""As-of jump histories and the frozen two-start anchor for field prediction.

The anchor consumes actual top-three CDFs. Only the intermediate paid-place
heads collapse that CDF to top two for fields of fewer than eight.
"""

import numpy as np
import pandas as pd
from scipy.special import expit, logit

CARD = ["race_date", "race_id", "horse_id", "horse_number", "idm", "op"]


def _memory(q, history):
    """Last three starts through D-7, including nonfinishers, newest first."""
    ids = pd.Index(history.horse_id.unique())
    horses = ids.get_indexer(history.horse_id)
    runners = ids.get_indexer(q.horse_id)
    days = q.race_date.to_numpy("datetime64[D]").astype(np.int64)
    dates = horses * 100000 + history.when.to_numpy()
    if np.any(np.diff(dates) <= 0):
        raise ValueError("Jump history must be distinct and sorted by horse and date")
    end = np.searchsorted(dates, runners * 100000 + days - 7, side="right")
    pos = end[:, None] - np.arange(1, 4)
    idx = pos.clip(min=0)
    valid = (pos >= 0) & (horses[idx] == runners[:, None])

    def take(key):
        return np.where(valid, history[key].to_numpy(float, na_value=np.nan)[idx], np.nan)

    return take, days


def _opponents(a, counts, take):
    a["form"] = (np.nansum(take("merit"), axis=1) + 1) / (counts + 2)
    a["proven"] = np.nansum(take("established"), axis=1) / (counts + 2)
    speed = take("clock_edge")
    a["speed"] = np.nansum(speed, axis=1) / (np.isfinite(speed).sum(axis=1) + 2)
    for col in ("idm", "form", "proven", "speed"):
        group = a.groupby("race_id", sort=False)[col]
        a["r_" + col] = (group.transform("sum") - a[col]) / (group.transform("size") - 1)
    rank = a.groupby("race_id").idm.rank(method="first", ascending=False)
    best = a.idm.where(rank <= 3, 0).groupby(a.race_id).transform("sum")
    fourth = a.idm.where(rank == 4, 0).groupby(a.race_id).transform("sum")
    a["r_best"] = (best + (fourth - a.idm).where(rank <= 3, 0)) / 3


def prepare(history: pd.DataFrame) -> pd.DataFrame:
    """Prepare the release ledger from completed JRDB jump cards and results."""
    cols = [
        "distance",
        "course",
        "seconds",
        "finish_order",
        "merit",
        "clock_edge",
        "late",
        "closing",
        "done",
    ]
    h = history[CARD + cols].sort_values(["horse_id", "race_date"]).reset_index(drop=True)
    if h.empty or h[CARD].isna().any().any():
        raise ValueError("Incomplete jump history")
    h["idm"] = h.idm.astype(float)
    h["when"] = h.race_date.to_numpy("datetime64[D]").astype(np.int64)
    sec = h.seconds.where(h.seconds.between(140, 430))
    win = sec.where(h.finish_order.eq(1)).groupby(h.race_id).transform("min")
    second = sec.where(h.finish_order.eq(2)).groupby(h.race_id).transform("min")
    rival = win.where(~h.finish_order.eq(1).fillna(False), second)
    h["margin"] = ((rival - sec) * 1000 / h.distance).clip(-12, 12)
    h["gap2"] = ((second - sec) * 1000 / h.distance).clip(-12, 12)

    # Course/trip par uses medians of prior fields, excluding the past six days.
    pace = sec * 1000 / h.distance
    races = h[["race_id", "when", "course", "distance"]].drop_duplicates("race_id").copy()
    races["pace"] = races.race_id.map(pace.groupby(h.race_id).median())
    par = {}
    for _, g in races.groupby(["course", "distance"]):
        days = g.when.to_numpy()
        for race, day in zip(g.race_id, days, strict=True):
            sample = g.loc[(days >= day - 1095) & (days <= day - 7), "pace"].dropna()
            if len(sample) >= 3:
                par[race] = sample.median()
    h["par"] = (h.race_id.map(par) - pace).clip(-10, 10)
    h["cumulative"] = h.groupby("horse_id").cumcount() + 1
    h["established"] = h.finish_order.le(3).fillna(False).astype(float) * h.op
    take, _ = _memory(h, h)
    _opponents(h, np.isfinite(take("when")).sum(axis=1), take)
    return h[
        [
            "horse_id",
            "when",
            "cumulative",
            "op",
            "idm",
            "merit",
            "clock_edge",
            "late",
            "closing",
            "done",
            "established",
            "margin",
            "gap2",
            "par",
            "r_idm",
            "r_best",
            "r_form",
            "r_proven",
            "r_speed",
        ]
    ]


def _mean(x):
    count = np.isfinite(x).sum(axis=1)
    return np.divide(np.nansum(x, axis=1), count, out=np.full(len(x), np.nan), where=count > 0)


def features(q: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Pre-race field features. The allowlist excludes prices and current results."""
    a = q[CARD].copy()
    if (
        a.empty
        or a.isna().any().any()
        or a.race_id.nunique() != 1
        or a.race_date.nunique() != 1
        or a.horse_id.duplicated().any()
        or a.op.nunique() != 1
        or not a.op.isin([0, 1]).all()
    ):
        raise ValueError("Expected one complete jump card")
    a["idm"] = a.idm.astype(float)
    take, days = _memory(a, history)

    def last(k):
        return take(k)[:, 0]

    def diff(k):
        x = take(k)
        return x[:, 0] - x[:, 1]

    count = np.nan_to_num(last("cumulative"))
    a["jump_starts"] = count
    a["log_starts"] = np.log1p(count)
    for j, key in enumerate(["debut", "one", "two", "three"]):
        a[key] = (count == j).astype(float)
    _opponents(a, np.minimum(count, 3), take)
    rank = a.idm.rank(method="min", ascending=False)
    a["band"] = np.select([rank <= 3, rank <= 7], [0, 1], default=2)
    a["middle"] = (a.band == 1).astype(float)
    a["tied"] = a.idm.duplicated(keep=False).astype(float)
    a["promoted"] = (a.op.eq(1) & (last("op") == 0)).astype(float)
    a["last_merit"] = last("merit")
    a["mean_merit"] = _mean(take("merit"))
    a["last_clock"] = last("clock_edge")
    a["mean_clock"] = _mean(take("clock_edge"))
    a["last_late"] = last("late")
    a["closing"] = last("closing")
    a["completion"] = _mean(take("done"))
    a["clock_change"] = diff("clock_edge")
    a["rank_change"] = diff("merit")
    a["log_rest"] = np.log((days - last("when")) / 28)
    for key, col in [("opp", "idm"), ("best", "best"), ("form", "form"), ("proven", "proven")]:
        a[key + "_step"] = a["r_" + col] - last("r_" + col)
    a["last_margin"] = last("margin")
    a["step_margin"] = a.last_margin * a.opp_step
    a["open_form"] = _mean(take("established"))
    a["idm_change"] = a.idm - last("idm")
    a["idm_gap"] = a.idm - a.r_idm

    # Inputs used only by the two-start heads.
    a["second_gap"] = last("gap2")
    a["kick_last"] = a.closing
    a["margin_last"] = a.last_margin
    a["speed_recent"] = a.last_clock
    speed = take("clock_edge")[:, :2]
    a["speed_mean"] = _mean(speed)
    a["speed_trend"] = a.clock_change
    a["speed_edge"] = a.speed_mean - a.r_speed
    a["par_recent"] = last("par")
    a["par_trend"] = diff("par")
    a["discord"] = (a.speed_trend - a.par_trend).abs()
    a["support"] = np.isfinite(speed).sum(axis=1)
    fast = a.speed_recent > 0
    joint = np.minimum(a.speed_trend, a.par_trend)
    a["faded"] = (-a.closing).clip(lower=0)
    a["fast_fade"] = a.faded.where(fast, 0.0)
    a["fast_unconfirmed"] = (fast & ~(joint > 0)).astype(float)
    a["fast_repeat"] = np.where(a.support == 2, (speed > 0).all(axis=1), np.nan)
    for col in ("idm", "best", "form", "speed", "proven"):
        name = "strength" if col == "form" else col
        a["change_" + name] = diff("r_" + col)
    a["field_trend"] = a.change_strength
    a["tough_gain"] = a.change_idm * a.speed_trend
    a["field_idm_gap"] = a.idm_gap
    return a


def _design(frame, mask, spec, intercept=False):
    values = frame[spec["features"]].to_numpy(float)
    x = np.nan_to_num((values - spec["center"]) / spec["scale"]).clip(-3, 3)
    if intercept:
        x = np.column_stack([np.ones(len(x)), x])
    x[~mask] = 0
    return x


def _balance(raw, scores):
    """Tilt each rank, preserving all column totals and each runner's unit mass."""
    if not scores.any():
        return raw.copy()
    mass = np.diff(np.column_stack([np.zeros(len(raw)), raw, np.ones(len(raw))]), axis=1)
    target = mass.sum(axis=0)
    p = mass * np.exp(scores)
    for _ in range(250):
        p *= target / p.sum(axis=0)
        p /= p.sum(axis=1, keepdims=True)
        if np.max(np.abs(p.sum(axis=0) - target)) < 1e-13:
            return p[:, :3].cumsum(axis=1)
    raise ValueError("Jump rank balancing failed")


def _ordered(base, trial):
    gap = np.diff(base, axis=1)
    new = np.diff(trial, axis=1)
    bad = new < 0
    if not bad.any():
        return trial
    fraction = (1 - 1e-9) * gap[bad] / (gap[bad] - new[bad])
    return base + fraction.min() * (trial - base)


def _near(p, active):
    distance = np.abs(np.log(p[~active, None] / p[active])).min(axis=1)
    return p[~active] / (1 + distance)


def _transfer(p, active, net, capacity):
    """Share the net change across similar rivals, saturating at individual caps."""
    amount = np.zeros((~active).sum())
    weights = _near(p, active)
    for _ in range(len(amount)):
        left = abs(net) - amount.sum()
        if left < 1e-14:
            break
        if weights.sum() <= 0:
            raise ValueError("Insufficient jump transfer capacity")
        proposal = left * weights / weights.sum()
        hit = proposal > capacity - amount
        if not hit.any():
            amount += proposal
            break
        amount[hit] = capacity[hit]
        weights[hit] = 0
    return np.sign(net) * amount


def _reassign(base, p, active, maiden):
    if not active.any() or active.all():
        return p
    other = ~active
    # Preserve room for the original win vector before assigning new win mass.
    bad = p[:, 1] < base[:, 0]
    if bad.any():
        factor = (1 - 1e-9) * (base[bad, 1] - base[bad, 0]) / (base[bad, 1] - p[bad, 1])
        p = base + factor.min() * (p - base)
    net = (base[active, 0] - p[active, 0]).sum()
    q = base[other, 0]
    cap = p[other, 1] - q if net >= 0 else q * (1 - 1e-10)
    p[other, 0] = q + _transfer(base[:, 0], active, net, cap)
    if maiden:
        # On maiden cards, reassign the other heads as well, bounded by adjacent CDFs.
        for j in range(1, 3 if len(p) >= 8 else 2):
            b = base[other, j]
            w = _near(base[:, j], active)
            lower = p[other, j - 1]
            upper = p[other, 2] if j == 1 and len(p) >= 8 else np.ones_like(b)
            total = p[other, j].sum()
            lo, hi = ((lower - b) / w).min(), ((upper - b) / w).max()
            for _ in range(52):
                mid = (lo + hi) / 2
                q = np.clip(b + mid * w, lower, upper)
                if q.sum() < total:
                    lo = mid
                else:
                    hi = mid
            p[other, j] = q
        if len(p) < 8:
            p[:, 2] = p[:, 1]
    return p


def _clock(frame, raw, params, two, bands):
    small = len(raw) < 8
    base = raw.copy()
    if small:
        base[:, 2] = base[:, 1]
    maiden = frame.op.iloc[0] == 0
    use = two if maiden else two & frame.promoted.eq(1).to_numpy()
    mix = np.zeros_like(base)
    for key, weight, mask in [("lower", 0.75, use & (bands > 0)), ("all", 0.25, use)]:
        fit = params["clock"][key]["fixed" if maiden else "promoted"]
        p = _balance(raw, _design(frame, mask, fit) @ fit["beta"])
        if small:
            p[:, 2] = p[:, 1]
        mix += weight * _reassign(base, p, mask, maiden)
    if maiden:
        return mix
    factor = np.array(params["promo_scale"])
    if small:
        factor[2] = factor[1]
    return _ordered(base, base + factor * (mix - base))


def _rank_delta(frame, prior, rank, fit, masks):
    """Project rank-only probability onto the original field total."""
    blocks = [
        _design(frame, mask, spec, True) for mask, spec in zip(masks, fit["scaler"], strict=True)
    ]
    delta = np.column_stack(blocks) @ fit["beta"]
    cap = 1 - prior[:, rank - 1]
    extra = prior[:, rank] - prior[:, rank - 1]
    score = logit(extra / cap) + delta
    lo, hi = -delta.max() - 1, -delta.min() + 1
    total = extra.sum()
    for _ in range(52):
        mid = (lo + hi) / 2
        p = cap * expit(score + mid)
        if p.sum() < total:
            lo = mid
        else:
            hi = mid
    return p - extra


def _limit(delta, ceiling):
    room = 1 - ceiling
    hit = delta > room
    if hit.any():
        delta *= (1 - 1e-10) * np.min(room[hit] / delta[hit])
    return delta


def anchor(frame: pd.DataFrame, raw: np.ndarray, params: dict) -> np.ndarray:
    """Apply clock blend, second/third heads and promoted × middle IDM intersection."""
    raw = np.asarray(raw, dtype=float)
    two = frame.jump_starts.eq(2).to_numpy()
    if not two.any():
        return raw.copy()
    bands = frame.band.to_numpy()
    locked = _clock(frame, raw, params, two, bands)
    prior = locked.copy()
    if len(raw) >= 8:
        for key in ("fast", "opponents"):
            prior[:, 2] += 0.5 * _rank_delta(frame, locked, 2, params[key], [two])
    masks = [two & (bands == j) for j in range(3)]
    delta = _rank_delta(frame, locked, 1, params["second"], masks)
    prior[:, 1:] += _limit(delta, np.maximum(prior[:, 2], locked[:, 2]))[:, None]

    mid = masks[1]
    active = mid & frame.promoted.eq(1).to_numpy()
    if active.any():
        tied = frame.tied.to_numpy(bool)
        delta = _rank_delta(frame, prior, 1, params["ties"], [mid & ~tied, mid & tied])
        delta = _limit(delta, prior[:, 2])
        second = prior[:, 1] - prior[:, 0]
        net = -delta[active].sum()
        cap = 1 - prior[:, 2] if net > 0 else second
        delta[~active] = _transfer(second, active, net, cap[~active] * (1 - 1e-10))
        prior[:, 1:] += delta[:, None]
    if len(raw) < 8:
        prior[:, 2] += raw[:, 2] - raw[:, 1]
    return prior
