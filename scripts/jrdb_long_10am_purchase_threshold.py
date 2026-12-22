"""Replay the three 10am purchase methods at the production strict 1.20 threshold."""

import numpy as np
import pandas as pd

from scripts import jrdb_long_10am_purchase_policies as prior


OUT = prior.OUT / "threshold-120"
REPORT = OUT / "report.json"
METHODS = ("display_10am", "up_50_down_100", "winner_hjc")
RECENT = (2024, 2025, 2026)


def summarize(rows):
    result = {}
    for method in METHODS:
        metrics, _ = prior.ROI["result"](rows, rows.index[rows[method]], rows.actual_return_yen, prior.STAKE)
        result[method] = metrics
    return {"races": rows.race_id.nunique(), "methods": result}


def compare_days(rows):
    daily = pd.DataFrame({"race_date": rows.race_date})
    for method in METHODS:
        daily[f"{method}_stake"] = rows[method].astype(int) * prior.STAKE
        daily[f"{method}_return"] = rows.actual_return_yen.where(rows[method], 0)
    daily = daily.groupby("race_date").sum()
    rng = np.random.default_rng(20261123)
    sampled = rng.integers(len(daily), size=(10000, len(daily)))
    stakes, returns = {}, {}
    for method in METHODS:
        stakes[method] = daily[f"{method}_stake"].to_numpy()[sampled].sum(axis=1)
        returns[method] = daily[f"{method}_return"].to_numpy()[sampled].sum(axis=1)
        assert (stakes[method] > 0).all()
    differences = {}
    for candidate, reference in ((METHODS[1], METHODS[0]), (METHODS[2], METHODS[0]), (METHODS[2], METHODS[1])):
        roi = returns[candidate] / stakes[candidate] - returns[reference] / stakes[reference]
        profit = (returns[candidate] - stakes[candidate]) - (returns[reference] - stakes[reference])
        differences[f"{candidate}_vs_{reference}"] = {
            "roi_delta_ci95": np.quantile(roi, (0.025, 0.975)).tolist(),
            "profit_delta_ci95_yen": np.quantile(profit, (0.025, 0.975)).tolist(),
        }
    return {"race_days": len(daily), "paired_bootstrap": differences}


def main():
    C, E = prior.C, prior.E
    registration = prior.load_registration()
    report = C.sealed(C.read(prior.REPORT), "report_sha")
    rows = pd.read_parquet(E.verified(report["predictions"]))
    original = pd.read_parquet(E.verified(registration["fixed_forecasts_and_settlement"]))
    pd.testing.assert_frame_equal(rows[original.columns], original, check_exact=True)
    assert rows.race_id.nunique() == 37605 and len(rows) == 525967
    assert not rows.duplicated(prior.KEYS).any()
    np.testing.assert_array_equal(rows.actual_return_yen, np.where(rows.won, rows.win_payoff_yen, 0))
    assert registration["movement_powers_up_down"]["up_50"] == [0.5, 1.0]
    threshold = prior.source.THRESHOLD
    assert threshold == 1.20
    related = rows.predicted_close.div(rows.odds)
    scores = {
        METHODS[0]: rows.p_win_10am.mul(rows.odds),
        METHODS[1]: rows.p_win_10am.mul(rows.odds).mul(related.pow(np.where(related.gt(1), 0.5, 1.0))),
        METHODS[2]: rows.p_win_10am.mul(rows.winner_payout_multiplier),
    }
    decisions = rows[prior.META + ["p_win_10am", "won", "actual_return_yen"]].copy()
    for method, values in scores.items():
        assert np.isfinite(values).all() and values.gt(0).all()
        decisions[f"{method}_score"] = values
        decisions[method] = values.gt(threshold)
    assert decisions[METHODS[0]].equals(rows.selected_10am)
    yearly = {str(year): summarize(group) for year, group in decisions.groupby("year")}
    pooled = summarize(decisions)
    recent = decisions.loc[decisions.year.isin(RECENT)]
    for method in METHODS:
        for measure in ("bets", "stake_yen", "return_yen", "profit_yen"):
            assert pooled["methods"][method][measure] == sum(v["methods"][method][measure] for v in yearly.values())
    for measure in ("bets", "roi", "profit_yen"):
        assert pooled["methods"][METHODS[0]][measure] == report["pooled"]["selected_10am"][measure]
    qualifies = [method for method in METHODS[1:] if all(
        yearly[str(year)]["methods"][method][measure] > yearly[str(year)]["methods"][METHODS[0]][measure]
        for year in RECENT for measure in ("roi", "profit_yen")
    )]
    OUT.mkdir(exist_ok=True, mode=0o700)
    tickets = OUT / "threshold-purchase-decisions.parquet"
    if tickets.exists():
        pd.testing.assert_frame_equal(pd.read_parquet(tickets), decisions, check_exact=True)
    else:
        decisions.to_parquet(tickets, index=False)
    record = {
        "code": E.as_ref(__file__), "source_report": E.as_ref(prior.REPORT), "predictions": report["predictions"],
        "threshold_decisions": E.as_ref(tickets), "period": report["period"],
        "threshold": threshold, "comparison": "strictly greater than 1.20", "stake_yen": prior.STAKE,
        "fixed_probability_exact_match": True, "yearly": yearly,
        "pooled": {**pooled, **compare_days(decisions)},
        "recent": {"years": RECENT, **summarize(recent), **compare_days(recent)},
        "selection_basis": "Strictly improve both ROI and profit over the baseline in each of 2024, 2025, and 2026.",
        "qualifying_10am_methods": qualifies,
        "official_payout_model_2026": report["fits"]["2026"],
        "historical_exact_delivery_proven": registration["historical_exact_delivery_proven"],
    }
    print(C.write(REPORT, C.seal(record, "report_sha"), immutable=True))


if __name__ == "__main__":
    main()
