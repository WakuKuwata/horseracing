"""One common price for selection; official and proxy settlement stay separate."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .records import ContractError


def make_ledger(rows, *, settlement="official", threshold=1.2):
    if settlement not in {"official", "closing_proxy"} or threshold != 1.2:
        raise ContractError("fixed settlement/policy contract")
    df = rows.copy()
    if df.duplicated(["race_id", "horse_id"]).any():
        raise ContractError("duplicate full horse key")
    if "entry_status" in df:
        df = df[~df.entry_status.isin(["cancelled", "excluded"])].copy()
    if "odds" not in df and "odds_used" in df:
        df["odds"] = df.odds_used
    p, price = pd.to_numeric(df.p_raw), pd.to_numeric(df.odds)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ContractError("invalid raw probability")
    valid_price = np.isfinite(price) & (price >= 1)
    eligible = valid_price.groupby(df.race_id).transform("all")
    known = df.won.isin([0, 1])
    for column in ("complete_results", "label_known"):
        if column in df:
            known &= df[column].eq(True)
    eligible &= known.groupby(df.race_id).transform("all")
    if settlement == "official":
        payout = pd.to_numeric(
            df.get("official_payout_yen", pd.Series(np.nan, index=df.index)), errors="coerce"
        )
        positive_payout = np.isfinite(payout) & payout.gt(0)
        valid_amount = payout.isna() | (np.isfinite(payout) & payout.ge(0))
        winner_known = positive_payout.eq(df.won.eq(1)) & valid_amount
        has_winner = df.groupby("race_id").won.transform("sum") >= 1
        eligible &= winner_known.groupby(df.race_id).transform("all") & has_winner
        returns = payout.where(df.won == 1, 0).fillna(0)
    else:
        eligible &= df.groupby("race_id").won.transform("sum") == 1
        returns = df.won * price * 100
    df["eligible"] = eligible
    df["ev"] = p * price
    df["stake"] = np.where(eligible & (df.ev > threshold), 100, 0)
    df["payout"] = np.where(df.stake > 0, returns, 0)
    df["profit"] = df.payout - df.stake
    df["settlement"] = settlement
    df["race_day_proxy_order"] = "post_time" not in df or df.post_time.isna().any()
    order_fields = (
        ("race_date", "race_id", "horse_number")
        if df.race_day_proxy_order.any()
        else ("race_date", "post_time", "race_id", "horse_number")
    )
    ordering = [c for c in order_fields if c in df]
    return df.sort_values(ordering, kind="stable").reset_index(drop=True)


def economic_report(ledger):
    if ledger.empty:
        return {
            "roi": None,
            "profit": 0.0,
            "stake": 0.0,
            "payout": 0.0,
            "n_days": 0,
            "n_bets": 0,
            "n_eligible_races": 0,
            "settlement": None,
        }
    proxy_order = "post_time" not in ledger or ledger.post_time.isna().any()
    ordering = (
        ("race_date", "race_id", "horse_number")
        if proxy_order
        else ("race_date", "post_time", "race_id", "horse_number")
    )
    ledger = ledger.sort_values([c for c in ordering if c in ledger], kind="stable")
    stake, payout = float(ledger.stake.sum()), float(ledger.payout.sum())
    race_profit = ledger.groupby("race_id", sort=False).profit.sum().to_numpy(float)
    curve = np.r_[0.0, np.cumsum(race_profit)]
    dd = np.maximum.accumulate(curve) - curve
    bets = ledger[ledger.stake > 0]
    streak = longest = 0
    for won in bets.payout > 0:
        streak = 0 if won else streak + 1
        longest = max(longest, streak)
    return {
        "roi": payout / stake if stake else None,
        "profit": payout - stake,
        "stake": stake,
        "payout": payout,
        "n_days": int(ledger.race_date.nunique()),
        "n_races": int(ledger.race_id.nunique()),
        "n_eligible_races": int(ledger.loc[ledger.eligible, "race_id"].nunique()),
        "n_bets": len(bets),
        "hit_rate": float((bets.payout > 0).mean()) if len(bets) else None,
        "skip_rate": float(
            1 - ledger.loc[ledger.stake > 0, "race_id"].nunique() / ledger.race_id.nunique()
        ),
        "max_drawdown": float(dd.max()),
        "max_losing_streak": longest,
        "profit_without_top5_payouts": float(payout - stake - bets.payout.nlargest(5).sum()),
        "race_day_proxy_order": bool(ledger.race_day_proxy_order.any()),
        "settlement": str(ledger.settlement.iloc[0]),
    }


def paired_economic_report(
    candidate_ledger, control_ledger, *, b=20000, seed=20261110, bootstrap=True, scheduled_days=None
):
    """Compare common-price policies by synchronously resampling whole days.

    Zero-purchase days remain in the horizon. A single zero-investment arm in
    any replicate makes the ROI interval undefined; profit uses every draw.
    """
    keys = ["race_id", "horse_id"]
    ca, co = [
        x.sort_values(keys).reset_index(drop=True) for x in (candidate_ledger, control_ledger)
    ]
    if any(x.duplicated(keys).any() for x in (ca, co)) or not ca[keys].equals(co[keys]):
        raise ContractError("economic full field differs")
    if any(
        name not in ca or name not in co
        for name in ("race_date", "eligible", "settlement", "odds", "won")
    ):
        raise ContractError("economic ledger metadata missing")
    for name in (
        "race_date",
        "horse_number",
        "won",
        "eligible",
        "settlement",
        "post_time",
        "official_payout_yen",
        "quote_id",
        "quote_sha",
        "price_source",
        "complete_results",
        "label_known",
    ):
        if (name in ca) != (name in co) or (name in ca and not ca[name].equals(co[name])):
            raise ContractError("economic common field/settlement differs: " + name)
    if not ca.odds.equals(co.odds):
        raise ContractError("economic common price differs")
    if len(ca) and (ca.settlement.nunique() != 1 or co.settlement.nunique() != 1):
        raise ContractError("economic settlement types must not mix")
    observed = sorted(pd.to_datetime(ca.race_date).dt.strftime("%Y-%m-%d").unique())
    days = (
        observed
        if scheduled_days is None
        else sorted({str(pd.Timestamp(day).date()) for day in scheduled_days})
    )
    if set(observed) - set(days):
        raise ContractError("economic observed day outside scheduled horizon")
    reports = [economic_report(x) for x in (ca, co)]
    out = {
        "candidate": reports[0],
        "control": reports[1],
        "n_days": len(days),
        "scheduled_days": days,
        "b": b,
        "bootstrap_seed": seed,
        "confidence": 0.95,
        "delta_roi": None
        if any(r["roi"] is None for r in reports)
        else reports[0]["roi"] - reports[1]["roi"],
        "delta_profit": reports[0]["profit"] - reports[1]["profit"],
        "roi_difference_ci": None,
        "profit_difference_ci": None,
        "zero_stake_replicates": None,
        "interval_status": "NOT_REQUESTED",
    }
    if not bootstrap:
        return out
    if not isinstance(b, int) or b < 2:
        raise ContractError("bootstrap replication count must be an integer >= 2")
    if len(days) < 2:
        out["interval_status"] = "INSUFFICIENT_DAYS"
        return out
    arrays = []
    for ledger in (ca, co):
        daily = ledger.assign(_day=pd.to_datetime(ledger.race_date).dt.strftime("%Y-%m-%d"))
        daily = daily.groupby("_day")[["stake", "payout"]].sum().reindex(days, fill_value=0.0)
        arrays.append(daily.to_numpy(float))
    rng = np.random.default_rng(seed)
    profits, ratios, zero_count = [], [], 0
    for start in range(0, b, 256):
        indexes = rng.integers(0, len(days), size=(min(256, b - start), len(days)))
        ac, cc = [values[indexes].sum(axis=1) for values in arrays]
        invalid = (ac[:, 0] == 0) | (cc[:, 0] == 0)
        zero_count += int(invalid.sum())
        profits.extend((ac[:, 1] - ac[:, 0] - cc[:, 1] + cc[:, 0]).tolist())
        valid = ~invalid
        ratios.extend((ac[valid, 1] / ac[valid, 0] - cc[valid, 1] / cc[valid, 0]).tolist())

    def interval(values):
        low, high = np.quantile(values, [0.025, 0.975])
        return {"low": float(low), "high": float(high)}

    out["zero_stake_replicates"] = zero_count
    out["profit_difference_ci"] = interval(profits)
    out["roi_difference_ci"] = None if zero_count else interval(ratios)
    out["interval_status"] = "ZERO_STAKE_REPLICATE" if zero_count else "COMPLETE"
    return out
