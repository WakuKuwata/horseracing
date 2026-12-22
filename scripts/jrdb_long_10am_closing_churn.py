"""Explain changes in the sealed equal-points 10am closing-odds backtest."""

import numpy as np
import pandas as pd

from scripts import jrdb_long_10am_predicted_closing as prior


BANDS = ("1", "2-3", "4-6", "7-9", "10-12", "13+")
STATUSES = ("kept", "removed", "added")
OUTPUT = prior.OUT / "selection-audit.json"


def price_error(rows, column):
    return float(np.log(rows[column].div(rows.close)).abs().mean())


def ticket_metrics(rows):
    winners = rows.loc[rows.won]
    points = len(rows)
    stake = points * prior.STAKE
    gross = int(rows.actual_return_yen.sum())
    return {
        "points": points,
        "hits": len(winners),
        "real_return_yen": gross,
        "profit_yen": gross - stake,
        "roi": gross / stake if points else None,
        "hit_rate": len(winners) / points if points else None,
        "mean_fixed_win_probability": float(rows.p_win_10am.mean()) if points else None,
        "mean_morning_odds": float(rows.odds.mean()) if points else None,
        "mean_predicted_close": float(rows.predicted_close.mean()) if points else None,
        "mean_actual_close": float(rows.close.mean()) if points else None,
        "mean_predicted_score": float(rows.p_win_10am.mul(rows.predicted_close).mean()) if points else None,
        "mean_score_at_actual_close": float(rows.p_win_10am.mul(rows.close).mean()) if points else None,
        "mean_predicted_return_on_winners_yen": float(winners.predicted_close.mean() * prior.STAKE) if len(winners) else None,
        "mean_real_return_on_winners_yen": gross / len(winners) if len(winners) else None,
    }


def summarize(tickets):
    totals = {status: ticket_metrics(tickets.loc[tickets.selection.eq(status)]) for status in STATUSES}
    bands = {}
    for band in BANDS:
        group = tickets.loc[tickets.morning_rank_band.eq(band)]
        bands[band] = {status: ticket_metrics(group.loc[group.selection.eq(status)]) for status in STATUSES}
        bands[band]["net_points_change"] = bands[band]["added"]["points"] - bands[band]["removed"]["points"]
        bands[band]["gross_return_delta_yen"] = bands[band]["added"]["real_return_yen"] - bands[band]["removed"]["real_return_yen"]
    for status in STATUSES:
        for measure in ("points", "hits", "real_return_yen"):
            assert totals[status][measure] == sum(bands[band][status][measure] for band in BANDS)
    return {"totals": totals, "by_morning_rank_band": bands}


def main():
    report = prior.C.sealed(prior.C.read(prior.REPORT), "report_sha")
    rows = pd.read_parquet(prior.E.verified(report["predictions"]))
    fixed = pd.read_parquet(prior.E.verified(prior.registration()["fixed_predictions"]))
    pd.testing.assert_frame_equal(rows[fixed.columns], fixed, check_exact=True)
    assert rows.race_id.nunique() == 37605 and len(rows) == 525967
    assert not rows.duplicated(["race_id", "horse_id"]).any()
    np.testing.assert_array_equal(rows.actual_return_yen, np.where(rows.won, rows.win_payoff_yen, 0))

    keys = rows.race_id
    budgets = rows.selected_10am.groupby(keys).sum()
    assert budgets.equals(rows.pred_equal.groupby(keys).sum())
    morning_rank = rows.odds.groupby(keys).rank(method="min")
    rows["morning_rank_band"] = pd.cut(morning_rank, [0, 1, 3, 6, 9, 12, np.inf], labels=BANDS)
    assert rows.morning_rank_band.notna().all()
    rows["selection"] = np.select(
        [rows.selected_10am & rows.pred_equal, rows.selected_10am, rows.pred_equal],
        STATUSES, default="unselected",
    )
    tickets = rows.loc[rows.selection.ne("unselected")]
    summary = summarize(tickets)
    totals = summary["totals"]
    assert totals["added"]["points"] == totals["removed"]["points"]
    for status, prior_policy in (("removed", "10am_odds"), ("added", "predicted_equal_points")):
        old = report["results"]["pooled"][prior_policy]
        for field, old_field in (("points", "bets"), ("hits", "hits"), ("real_return_yen", "return_yen")):
            assert totals["kept"][field] + totals[status][field] == old[old_field]

    # Diagnostic only. Closing odds would be unavailable at decision time.
    hindsight = prior.ROI["choose"](rows, rows.p_win_10am.mul(rows.close), budgets)
    pooled = rows.groupby("morning_rank_band", observed=True)
    audit = {
        "source_report": prior.E.as_ref(prior.REPORT),
        "source_predictions": report["predictions"],
        "code": prior.E.as_ref(__file__),
        "races": len(budgets),
        "runners": len(rows),
        "date_range_inclusive": [rows.race_date.min(), rows.race_date.max()],
        "fixed_probability_exact_match": True,
        "same_number_of_points_in_each_race": True,
        "morning_rank_definition": "Ascending 10am odds across all runners, minimum rank on ties",
        "changed_races": int(tickets.loc[tickets.selection.eq("added"), "race_id"].nunique()),
        "purchases": summary,
        "by_year": {str(year): summarize(group) for year, group in tickets.groupby("year")},
        "actual_close_reranking_hindsight_only": ticket_metrics(rows.loc[hindsight]),
        "all_runners_price_errors_by_morning_rank": {
            band: {column: price_error(group, column) for column in ("odds", "predicted_close")}
            for band, group in pooled
        },
    }
    print(prior.C.write(OUTPUT, prior.C.seal(audit, "audit_sha"), immutable=True))


if __name__ == "__main__":
    main()
