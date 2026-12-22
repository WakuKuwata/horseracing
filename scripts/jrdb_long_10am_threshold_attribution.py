"""Attribute strict-threshold purchase changes and measure payout concentration."""

import numpy as np
import pandas as pd

from scripts import jrdb_long_10am_purchase_threshold as threshold


P = threshold.prior
BASE, _, CANDIDATE = threshold.METHODS
OUTPUT = threshold.OUT / "pnl-attribution.json"
SCORE_BUCKETS = ("1.20-1.30", "1.30-1.50", "1.50-2.00", "2.00-3.00", "3.00+")
REMOVAL_COUNTS = (0, 1, 3, 5, 10)
DAY_ORDERS = ("new_ticket_max_payout_yen", "delta_profit_yen")


def purchase_stats(points, hits, returned):
    stake = int(points) * P.STAKE
    return {"points": int(points), "hits": int(hits), "stake_yen": stake, "returned_yen": int(returned),
            "profit_yen": int(returned) - stake, "roi": returned / stake if stake else None}


def group_stats(rows):
    return purchase_stats(len(rows), rows.won.sum(), rows.actual_return_yen.sum())


def compare(base, candidate):
    return {BASE: base, CANDIDATE: candidate, "delta_profit_yen": candidate["profit_yen"] - base["profit_yen"],
            "delta_roi": candidate["roi"] - base["roi"] if base["points"] and candidate["points"] else None}


def by_band(rows, col, bands):
    result = {}
    for band in bands:
        subset = rows.loc[rows[col].eq(band)]
        removed = group_stats(subset.loc[subset.change.eq("removed")])
        added = group_stats(subset.loc[subset.change.eq("added")])
        result[band] = {"removed": removed, "added": added, "delta_profit_yen": added["profit_yen"] - removed["profit_yen"]}
    return result


def attribution(rows):
    base = group_stats(rows.loc[rows[BASE]])
    candidate = group_stats(rows.loc[rows[CANDIDATE]])
    changes = {status: group_stats(rows.loc[rows.change.eq(status)]) for status in ("kept", "removed", "added")}
    for policy, status in ((base, "removed"), (candidate, "added")):
        for metric in ("points", "hits", "returned_yen", "profit_yen"):
            assert policy[metric] == changes["kept"][metric] + changes[status][metric]
    summary = compare(base, candidate)
    popular = by_band(rows, "morning_band", P.churn.BANDS)
    score = by_band(rows, "score_band", SCORE_BUCKETS)
    for group in (popular, score):
        assert sum(item["delta_profit_yen"] for item in group.values()) == summary["delta_profit_yen"]
        for status in ("removed", "added"):
            for metric in ("points", "hits", "returned_yen"):
                assert sum(item[status][metric] for item in group.values()) == changes[status][metric]
    return {"races": rows.race_id.nunique(), "days": rows.race_date.nunique(), "methods": summary, "changes": changes,
            "by_morning_band": popular, "by_decision_score_band": score}


def daily_totals(rows):
    points = rows[[BASE, CANDIDATE]].astype(int).add_suffix("_points")
    hits = points.mul(rows.won.astype(int), axis=0).rename(columns=lambda c: c.replace("_points", "_hits"))
    returned = points.mul(rows.actual_return_yen, axis=0).rename(columns=lambda c: c.replace("_points", "_returned"))
    grouped = pd.concat([points, hits, returned], axis=1).groupby(rows.race_date).sum()
    grouped["races"] = rows.groupby("race_date").race_id.nunique()
    grouped["new_ticket_max_payout_yen"] = rows.actual_return_yen.where(rows.change.eq("added"), 0).groupby(rows.race_date).max()
    grouped["delta_profit_yen"] = ((grouped[f"{CANDIDATE}_returned"] - grouped[f"{BASE}_returned"])
                                    - P.STAKE * (grouped[f"{CANDIDATE}_points"] - grouped[f"{BASE}_points"]))
    return grouped


def summarize_days(days):
    totals = days.sum()
    metrics = [purchase_stats(*(totals[f"{key}_{field}"] for field in ("points", "hits", "returned")))
               for key in (BASE, CANDIDATE)]
    compared = compare(*metrics)
    assert compared["delta_profit_yen"] == totals.delta_profit_yen
    return {"days": len(days), "races": int(totals.races), **compared}


def exclusions(days):
    result = {}
    for order in DAY_ORDERS:
        # Groupby returns ascending dates, so a stable sort breaks ties by earliest date.
        ranked = days.loc[days[order].gt(0)].sort_values(order, ascending=False, kind="stable")
        result[order] = {}
        for n in REMOVAL_COUNTS:
            excluded = ranked.head(n)
            observed = summarize_days(days.drop(excluded.index))
            result[order][str(n)] = {
                **observed, "excluded_delta_profit_yen": int(excluded.delta_profit_yen.sum()),
                "excluded_dates": excluded.reset_index()[["race_date", "new_ticket_max_payout_yen", "delta_profit_yen"]].to_dict("records"),
            }
    return result


def main():
    C, E = P.C, P.E
    reference = C.sealed(C.read(threshold.REPORT), "report_sha")
    rows = pd.read_parquet(E.verified(reference["threshold_decisions"]))
    sealed_inputs = pd.read_parquet(E.verified(reference["predictions"]), columns=[
        *P.META, "p_win_10am", "won", "actual_return_yen", "win_payoff_yen", "selected_10am", "winner_payout_multiplier",
    ])
    identity = P.META + ["p_win_10am", "won", "actual_return_yen"]
    pd.testing.assert_frame_equal(rows[identity], sealed_inputs[identity], check_exact=True)
    assert rows.race_id.nunique() == 37605 and len(rows) == 525967 and reference["threshold"] == 1.20
    assert not rows.duplicated(P.KEYS).any()
    np.testing.assert_array_equal(rows.actual_return_yen, np.where(rows.won, sealed_inputs.win_payoff_yen, 0))
    np.testing.assert_array_equal(rows[f"{BASE}_score"], rows.p_win_10am * rows.odds)
    np.testing.assert_array_equal(rows[f"{CANDIDATE}_score"], rows.p_win_10am * sealed_inputs.winner_payout_multiplier)
    for key in (BASE, CANDIDATE):
        assert rows[key].equals(rows[f"{key}_score"].gt(reference["threshold"]))
    assert rows[BASE].equals(sealed_inputs.selected_10am)

    rows["morning_band"] = P.morning_bands(rows)
    assert rows.morning_band.notna().all()
    rows["change"] = np.select([rows[BASE] & rows[CANDIDATE], rows[BASE], rows[CANDIDATE]],
                               ["kept", "removed", "added"], default="neither")
    purchase_score = rows[f"{BASE}_score"].where(rows.change.eq("removed"), rows[f"{CANDIDATE}_score"])
    rows["score_band"] = pd.cut(purchase_score, [1.2, 1.3, 1.5, 2, 3, np.inf], right=False, labels=SCORE_BUCKETS)
    assert rows.loc[rows.change.isin(["removed", "added"]), "score_band"].notna().all()

    recent_rows = rows.loc[rows.year.isin(threshold.RECENT)]
    pooled, recent = attribution(rows), attribution(recent_rows)
    yearly = {str(year): attribution(group) for year, group in rows.groupby("year")}
    for now, prior in [(pooled, reference["pooled"]), (recent, reference["recent"]),
                       *((item, reference["yearly"][year]) for year, item in yearly.items())]:
        for key in (BASE, CANDIDATE):
            for current, original in (("points", "bets"), ("returned_yen", "return_yen"), ("profit_yen", "profit_yen"), ("roi", "roi")):
                assert now["methods"][key][current] == prior["methods"][key][original]

    days = daily_totals(recent_rows)
    assert len(days) == 306 and recent["races"] == 6249
    recent_exclusions = exclusions(days)
    per_year_exclusions = {year: exclusions(days.loc[days.index.str.startswith(year)]) for year in map(str, threshold.RECENT)}
    for amount in REMOVAL_COUNTS:
        for order in DAY_ORDERS:
            item = recent_exclusions[order][str(amount)]
            assert item["excluded_delta_profit_yen"] + item["delta_profit_yen"] == recent["methods"]["delta_profit_yen"]
    body = {
        "data": reference["threshold_decisions"], "source_report": E.as_ref(threshold.REPORT),
        "code": E.as_ref(__file__), "period": reference["period"], "threshold": reference["threshold"],
        "stake_yen": P.STAKE, "pooled": pooled, "recent": recent, "annual": yearly,
        "score_bands": "Score of the policy that would place the ticket: morning price for removed, estimated winning payout multiplier for added.",
        "morning_bands": "Odds rank on the 10am quote within each race; ties share the lowest rank.",
        "day_definition": "All venues on the same JST calendar date. Both methods lose all races on every removed date.",
        "exclusion_semantics": "Retrospective concentration diagnostic; retains fixed scores and threshold. Dates tied on rank use chronological order.",
        "recent_day_exclusions": recent_exclusions, "per_year_day_exclusions": per_year_exclusions,
        "recent_daily_totals": days.reset_index().to_dict("records"),
    }
    print(C.write(OUTPUT, C.seal(body, "attribution_sha"), immutable=True))


if __name__ == "__main__":
    main()
