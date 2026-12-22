"""Audit payout concentration, daily drawdown and morning popularity at threshold 1.20."""

import numpy as np
import pandas as pd

from scripts import jrdb_long_10am_purchase_threshold as threshold


PRIOR = threshold.prior
METHODS = (threshold.METHODS[0], threshold.METHODS[2])
COUNTS = (1, 5, 10, 20)
REPORT = threshold.OUT / "risk-audit.json"


def metrics(tickets, stake):
    gross = int(tickets.actual_return_yen.sum())
    cost = len(tickets) * stake
    return {"bets": len(tickets), "hits": int(tickets.won.sum()), "stake_yen": cost,
            "return_yen": gross, "profit_yen": gross - cost, "roi": gross / cost if cost else None}


def sorted_wins(tickets):
    return tickets.loc[tickets.won].sort_values(
        ["actual_return_yen", "race_date", "race_id", "horse_number"], ascending=[False, True, True, True],
    )


def top_removal(winners, profit, *, method=None):
    result = {}
    for n in COUNTS:
        largest = winners.head(n)
        if method is not None:
            largest = largest.loc[largest[method]]
        removed = int(largest.actual_return_yen.sum())
        result[str(n)] = {"winning_tickets_zeroed": len(largest), "excluded_return_yen": removed,
                          "profit_yen": profit - removed}
    return result


def drawdown(tickets, days, stake):
    grouped = tickets.groupby("race_date").actual_return_yen.agg(["size", "sum"]).reindex(days, fill_value=0)
    daily = grouped["sum"] - grouped["size"] * stake
    cumulative = np.r_[0, daily.cumsum().to_numpy()]
    peaks = np.maximum.accumulate(cumulative)
    trough = int(np.argmax(peaks - cumulative))
    peak = int(np.flatnonzero(cumulative[:trough + 1] == peaks[trough])[-1])
    rebounds = np.flatnonzero(cumulative[trough + 1:] >= cumulative[peak])
    dates = [None, *days]
    recovered = dates[trough + 1 + rebounds[0]] if len(rebounds) else None
    return {
        "max_drawdown_yen": int(cumulative[peak] - cumulative[trough]),
        "peak_date": dates[peak], "trough_date": dates[trough], "recovered_previous_peak_on": recovered,
        "peak_profit_yen": int(cumulative[peak]), "trough_profit_yen": int(cumulative[trough]),
        "ending_profit_yen": int(cumulative[-1]),
        "daily_profit_yen": {day: int(value) for day, value in daily.items()},
    }


def summarize(rows, baseline, stake):
    days = sorted(rows.race_date.unique())
    union = sorted_wins(rows.loc[rows[list(METHODS)].any(axis=1)])
    result = {}
    for method in METHODS:
        tickets = rows.loc[rows[method]]
        total = metrics(tickets, stake)
        assert all(total[key] == baseline["methods"][method][key] for key in total)
        bands = {band: metrics(tickets.loc[tickets.morning_band.eq(band)], stake) for band in PRIOR.churn.BANDS}
        for key in ("bets", "hits", "stake_yen", "return_yen", "profit_yen"):
            assert sum(b[key] for b in bands.values()) == total[key]
        downside = drawdown(tickets, days, stake)
        assert downside["ending_profit_yen"] == total["profit_yen"]
        result[method] = {
            "metrics": total, "own_top_payoffs_removed": top_removal(sorted_wins(tickets), total["profit_yen"]),
            "shared_top_payoffs_removed": top_removal(union, total["profit_yen"], method=method),
            "drawdown": downside, "by_10am_popularity": bands,
        }
    assert rows.race_id.nunique() == baseline["races"]
    return {"races": baseline["races"], "race_days": len(days), "dates": [days[0], days[-1]], "methods": result}


def main():
    C, E = PRIOR.C, PRIOR.E
    source = C.sealed(C.read(threshold.REPORT), "report_sha")
    rows = pd.read_parquet(E.verified(source["threshold_decisions"]))
    frozen_fields = PRIOR.META + ["p_win_10am", "won", "actual_return_yen"]
    original = pd.read_parquet(E.verified(source["predictions"]), columns=frozen_fields)
    pd.testing.assert_frame_equal(rows[frozen_fields], original, check_exact=True)
    assert source["threshold"] == 1.20 and source["stake_yen"] == 100
    assert rows.race_id.nunique() == 37605 and len(rows) == 525967 and not rows.duplicated(PRIOR.KEYS).any()
    for method in METHODS:
        assert rows[method].equals(rows[f"{method}_score"].gt(source["threshold"]))
    rows["morning_band"] = PRIOR.morning_bands(rows)
    assert rows.morning_band.notna().all()
    recent = rows.loc[rows.year.isin(source["recent"]["years"])]
    report = C.seal({
        "code": E.as_ref(__file__), "threshold_report": E.as_ref(threshold.REPORT), "tickets": source["threshold_decisions"],
        "threshold": source["threshold"], "stake_yen": source["stake_yen"],
        "payout_removal": "Zero the specified winning payoffs and retain all original stakes. "
                          "Sort by actual payout descending, then race date, race ID and horse number ascending.",
        "drawdown": "Largest difference between cumulative P&L at a prior race-day close and a subsequent close. "
                    "Zero balance before the first day of each period is eligible as a peak.",
        "popularity": "Rank all runners in each race from the lowest 10am odds, shared lowest rank for ties.",
        "pooled": summarize(rows, source["pooled"], source["stake_yen"]),
        "recent": summarize(recent, source["recent"], source["stake_yen"]),
    }, "audit_sha")
    print(C.write(REPORT, report, immutable=True))


if __name__ == "__main__":
    main()
