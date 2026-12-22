"""Research-only one-batch morning policies with daily ticket budgets."""

from dataclasses import dataclass

import numpy as np

from scripts.jrdb_10am_dual_metrics import PanelMetrics, STAKE_YEN


MODES = ("edge", "shrinkage", "spread", "single", "conditional")


@dataclass(frozen=True)
class Market:
    probability: np.ndarray
    payout: np.ndarray
    relative: np.ndarray
    race: np.ndarray
    day: np.ndarray
    horse: np.ndarray
    starters: np.ndarray
    race_days: np.ndarray
    calibration_cell: np.ndarray
    regime_cell: np.ndarray


def morning_market(rows, rule):
    """Use only the primitive inputs that are known in the morning batch."""
    if rows.empty or rows.duplicated(["race_id", "horse_number"]).any():
        raise ValueError("CROSSRACE_EMPTY_OR_DUPLICATE_FIELD")
    p = rows.current.to_numpy(dtype=float)
    payout = rows.payout.to_numpy(dtype=float)
    odds = rows.odds.to_numpy(dtype=float)
    if (not np.isfinite(p).all() or not np.isfinite(payout).all() or not np.isfinite(odds).all()
            or np.any(p <= 0) or np.any(p > 1) or np.any(payout <= 0) or np.any(odds < 1)):
        raise ValueError("CROSSRACE_INVALID_MARKET")
    race_ids = rows.race_id.to_numpy()
    starts = np.r_[0, np.flatnonzero(race_ids[1:] != race_ids[:-1]) + 1]
    sizes = np.diff(starts, append=len(rows))
    if len(np.unique(race_ids)) != len(starts) or np.any(sizes < 2):
        raise ValueError("CROSSRACE_NONCONTIGUOUS_FIELD")
    race = np.repeat(np.arange(len(starts)), sizes)
    _, day = np.unique(rows.race_date.to_numpy(dtype=str), return_inverse=True)
    race_days = day[starts]
    if not np.array_equal(race_days[race], day):
        raise ValueError("CROSSRACE_MIXED_RACE_DATE")
    rank = rows.odds.groupby(rows.race_id, sort=False).rank(method="min").to_numpy()
    threshold = np.where(rank >= rule["longshot_rank_inclusive"], rule["longshot_threshold"], rule["default_threshold"])
    relative = p * payout / threshold
    rank_band = np.searchsorted([3, 6, 9], rank, side="left")
    favorite = np.maximum.reduceat(p, starts)[race]
    return Market(probability=p, payout=payout, relative=relative, race=race, day=day,
                  horse=rows.horse_number.to_numpy(dtype=int), starters=starts, race_days=race_days,
                  calibration_cell=rank_band * 4 + np.searchsorted([.90, 1, 1.12], relative),
                  regime_cell=rank_band * 3 + np.searchsorted([.24, .40], favorite))


def _settlement_ratio(cell, expected, observed, bins):
    ticket_count = np.bincount(cell, minlength=bins)
    pred = np.bincount(cell, weights=expected, minlength=bins)
    actual = np.bincount(cell, weights=observed, minlength=bins)
    # Stabilize scarce cells and cap movement of the independent morning score.
    ratio = np.clip((actual + 250) / (pred + 250), .55, 1.55)
    return ratio.tolist(), ticket_count.tolist()


def fit(train, rule, profile):
    """Estimate the budget and empirical reliability solely in the training prefix."""
    mode = profile["mode"]
    strength = float(profile.get("strength", 1.0))
    budget_scale = float(profile.get("budget_scale", 1.0))
    if mode not in MODES or not np.isfinite(strength) or strength < 0 or not np.isfinite(budget_scale) or budget_scale <= 0:
        raise ValueError("CROSSRACE_INVALID_PROFILE")
    market = morning_market(train, rule)
    settled = train.actual_return_yen.to_numpy(dtype=float) / STAKE_YEN
    won = train.won.to_numpy(dtype=bool)
    if (not np.isfinite(settled).all() or np.any(settled < 0) or not np.array_equal(settled > 0, won)
            or not np.all(np.add.reduceat(won, market.starters) == 1)):
        raise ValueError("CROSSRACE_INVALID_TRAINING_LABELS")
    density = float(np.sum(market.relative > 1) / len(market.starters))
    # Apply the same cash cap to the realized and expected amounts in training only.
    # Ordinary settlement in evaluate() remains uncapped.
    cap = float(np.quantile(settled[won], .995))
    future_expectation = market.probability * np.minimum(cap, market.payout)
    observed = np.minimum(cap, settled)
    calibration, calibration_counts = _settlement_ratio(market.calibration_cell, future_expectation, observed, 16)
    regime, regime_counts = _settlement_ratio(market.regime_cell, future_expectation, observed, 12)
    return {"profile": {"mode": mode, "budget_scale": budget_scale, "strength": strength},
            "fit_start": str(train.race_date.min()), "fit_end": str(train.race_date.max()),
            "fit_races": len(market.starters), "bet_density": density, "training_cash_cap_units": cap,
            "calibration": calibration, "calibration_counts": calibration_counts,
            "regime": regime, "regime_counts": regime_counts}


def _group_rank(group, order):
    sorted_groups = group[order]
    starts = np.flatnonzero(np.r_[True, sorted_groups[1:] != sorted_groups[:-1]])
    sizes = np.diff(starts, append=len(order))
    return np.arange(len(order)) - np.repeat(starts, sizes)


def _select(market, state):
    mode = state["profile"]["mode"]
    strength = state["profile"]["strength"]
    relative = market.relative
    risk = np.log1p(np.sqrt((1 - market.probability) / market.probability))
    # These methods all preserve the incumbent win and projected payout arrays.
    # They differ in how competition for the same batch budget is resolved.
    if mode == "shrinkage":
        utility = relative * np.asarray(state["calibration"])[market.calibration_cell] ** strength
    elif mode == "conditional":
        utility = relative * np.asarray(state["regime"])[market.regime_cell] ** strength
    elif mode == "spread":
        utility = relative.copy()
    elif mode == "single":
        utility = relative - .055 * strength * risk
    else:
        utility = relative - .025 * strength * risk
    by_race = np.lexsort((market.horse, -utility, market.race))
    ordinal = np.empty(len(relative), dtype=int)
    ordinal[by_race] = _group_rank(market.race, by_race)

    if mode == "spread":
        utility -= .055 * strength * ordinal
    layer = ordinal if mode == "single" else np.zeros(len(relative), dtype=int)
    by_day = np.lexsort((market.horse, market.race, -utility, layer, market.day))
    base_bets = np.bincount(market.day[relative > 1], minlength=market.day.max() + 1)
    day_races = np.bincount(market.race_days, minlength=len(base_bets))
    expected = state["bet_density"] * day_races
    if mode == "conditional":
        # Use the volume of credible prices observed on that morning to adapt supply.
        amount = .5 * expected + .5 * base_bets
    else:
        amount = expected
    limit = np.rint(state["profile"]["budget_scale"] * amount).astype(int)
    selected = np.zeros(len(relative), dtype=bool)
    allowed = relative >= .87
    if mode == "single":
        allowed &= ordinal == 0
    eligible = by_day[allowed[by_day]]
    if len(eligible):
        selected[eligible] = _group_rank(market.day, eligible) < limit[market.day[eligible]]
    matched = np.zeros(len(relative), dtype=bool)
    # Single-race caps can spill to later layers only to preserve the comparison budget.
    matched[by_day] = _group_rank(market.day, by_day) < base_bets[market.day[by_day]]
    return selected, matched


def predict_pair(held, rule, state):
    if str(held.race_date.min()) <= state["fit_end"]:
        raise ValueError("CROSSRACE_TRAIN_TEST_CHRONOLOGY_VIOLATION")
    return _select(morning_market(held, rule), state)


def predict(held, rule, state, matched=False):
    return predict_pair(held, rule, state)[int(matched)]


def evaluate(rows, rule, selected, *, same_count, keep_daily=False):
    """Plug cash from explicit morning policies into the existing metric report."""
    metric = PanelMetrics(rows, rule)
    selected = np.asarray(selected, dtype=bool)
    same_count = np.asarray(same_count, dtype=bool)
    if selected.shape != (len(rows),) or same_count.shape != selected.shape:
        raise ValueError("CROSSRACE_TICKET_SHAPE_INVALID")
    daily_live, daily_cash = metric._daily_purchase(selected)
    same_daily, same_cash = metric._daily_purchase(same_count)
    np.testing.assert_array_equal(same_daily, metric.base_daily_bets)
    live_counts = np.add.reduceat(selected, metric.starts)
    same_counts = np.add.reduceat(same_count, metric.starts)
    output = metric.evaluate(rows.current, rows.payout, keep_daily=keep_daily)

    def update(score, block):
        if score is None:
            return
        keep, keep_races, baseline = block
        for name, mask, counts in (("live", selected, live_counts), ("same_count", same_count, same_counts)):
            cash = metric._purchase(mask, counts, keep, keep_races)
            cash.update(delta_bets=cash["bets"] - baseline["bets"],
                        delta_profit_yen=cash["profit_yen"] - baseline["profit_yen"],
                        delta_roi=(None if cash["roi"] is None or baseline["roi"] is None else cash["roi"] - baseline["roi"]))
            score[name] = cash

    update(output["overall"], metric.overall)
    for year, block in metric.by_year.items():
        update(output["by_year"][year], block)
    for name, (block, _dates) in metric.without_top.items():
        update(output[name], block)
    output["same_count_scope"] = "Same total ticket count within each calendar date, free allocation across races."
    if keep_daily:
        output["daily"].update(live_bets=daily_live, live_return_yen=daily_cash,
                               same_count_bets=same_daily, same_count_return_yen=same_cash)
    return output
