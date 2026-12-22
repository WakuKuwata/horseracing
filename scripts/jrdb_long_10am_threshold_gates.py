"""Replay purchase rules restricted by morning rank or a decision-score band."""

import numpy as np
import pandas as pd

from scripts import jrdb_long_10am_threshold_attribution as attribution


BASE, FULL = attribution.BASE, attribution.CANDIDATE
RANK, SCORE, BOTH = "morning_rank_4_to_6", "candidate_score_in_band", "changed_side_score_in_band"
METHODS = (BASE, FULL, RANK, SCORE, BOTH)
COUNTS = (5, 10)
P = attribution.P
OUTPUT = attribution.OUTPUT.with_name("restricted-purchase-policies.json")


def summarize(rows, methods=METHODS):
    support = {"races": rows.race_id.nunique(), "days": rows.race_date.nunique()}
    metrics = {method: attribution.group_stats(rows.loc[rows[method]]) for method in methods}
    base = metrics[BASE]
    for method, item in metrics.items():
        item["delta_profit_yen"] = item["profit_yen"] - base["profit_yen"]
        item["delta_roi"] = item["roi"] - base["roi"]
        item["added"] = int((rows[method] & ~rows[BASE]).sum())
        item["removed"] = int((~rows[method] & rows[BASE]).sum())
        assert item["points"] - base["points"] == item["added"] - item["removed"]
    return {**support, "methods": metrics}


def verify_preexisting(result, original, fields):
    for method in (BASE, FULL):
        for current, prior in fields:
            assert result["methods"][method][current] == original[method][prior]


def evaluate(rows, previous, threshold_report):
    assert rows.race_id.nunique() == 37605 and len(rows) == 525967 and not rows.duplicated(P.KEYS).any()
    for method in (BASE, FULL):
        assert rows[method].equals(rows[f"{method}_score"].gt(1.20))

    base, full = rows[BASE], rows[FULL]
    rank_condition = P.morning_bands(rows).eq("4-6")
    base_band = rows[f"{BASE}_score"].between(1.30, 1.50, inclusive="left")
    full_band = rows[f"{FULL}_score"].between(1.30, 1.50, inclusive="left")
    rows[RANK] = full.where(rank_condition, base)
    rows[SCORE] = full.where(full_band, base)
    # Match the prior attribution cells: keep changes whose purchasing method's score is in the band.
    rows[BOTH] = full.where((base & base_band) | (full & full_band), base)
    assert not (base & ~rows[SCORE]).any()
    assert rows.loc[~rank_condition, RANK].equals(base.loc[~rank_condition])
    assert rows.loc[~base_band & ~full_band, BOTH].equals(base.loc[~base_band & ~full_band])

    recent_rows = rows.loc[rows.year.isin(attribution.threshold.RECENT)]
    pooled, recent = summarize(rows), summarize(recent_rows)
    yearly = {str(year): summarize(group) for year, group in rows.groupby("year")}
    for new, saved in [(pooled, threshold_report["pooled"]), (recent, threshold_report["recent"]),
                       *((new, threshold_report["yearly"][year]) for year, new in yearly.items())]:
        verify_preexisting(new, saved["methods"], (("points", "bets"), ("returned_yen", "return_yen"), ("profit_yen", "profit_yen")))
    for new, old in [(pooled, previous["pooled"]), (recent, previous["recent"])]:
        for method, band, axis in ((RANK, "4-6", "by_morning_band"), (BOTH, "1.30-1.50", "by_decision_score_band")):
            assert new["methods"][method]["delta_profit_yen"] == old[axis][band]["delta_profit_yen"]
    for method in METHODS:
        for field in ("points", "returned_yen", "profit_yen"):
            assert pooled["methods"][method][field] == sum(y["methods"][method][field] for y in yearly.values())

    shared, by_method = {}, {}
    for n in COUNTS:
        source = previous["recent_day_exclusions"]["new_ticket_max_payout_yen"][str(n)]
        dates = [row["race_date"] for row in source["excluded_dates"]]
        outcome = summarize(recent_rows.loc[~recent_rows.race_date.isin(dates)])
        assert outcome["days"] == recent["days"] - n and outcome["races"] == source["races"]
        verify_preexisting(outcome, source, (("points", "points"), ("returned_yen", "returned_yen"), ("profit_yen", "profit_yen")))
        shared[str(n)] = {"excluded_days": dates, **outcome}
    for method in METHODS[1:]:
        added = recent_rows.loc[recent_rows[method] & ~recent_rows[BASE] & recent_rows.won]
        ranked = added.groupby("race_date").actual_return_yen.max().sort_values(ascending=False, kind="stable")
        by_method[method] = {}
        for n in COUNTS:
            dates = ranked.head(n).index.tolist()
            by_method[method][str(n)] = {"excluded_days": dates, **summarize(
                recent_rows.loc[~recent_rows.race_date.isin(dates)], (BASE, method),
            )}
    return {"pooled": pooled, "recent": recent, "yearly": yearly,
            "common_high_payout_day_exclusions": shared, "own_high_payout_day_exclusions": by_method}


def main():
    C, E = P.C, P.E
    previous = C.sealed(C.read(attribution.OUTPUT), "attribution_sha")
    report = C.sealed(C.read(E.verified(previous["source_report"])), "report_sha")
    assert report["threshold"] == previous["threshold"] == 1.20 and previous["data"] == report["threshold_decisions"]
    rows = pd.read_parquet(E.verified(previous["data"]))
    assert np.isfinite(rows[[f"{BASE}_score", f"{FULL}_score"]].to_numpy()).all()
    results = evaluate(rows, previous, report)
    body = {"code": E.as_ref(__file__), "source_report": E.as_ref(attribution.OUTPUT), "data": previous["data"],
            "threshold_strictly_greater_than": 1.20, "score_band": [1.30, 1.50], "score_upper_bound_exclusive": True,
            "rank_policy": "Direct payout selection only for JS morning ranks 4–6. Ties share the lowest rank.",
            "score_policy": "Direct payout selection for direct scores in the band; baseline elsewhere.",
            "auxiliary_score_policy": "Remove switches only when the morning score is in the band, and add switches only when the direct score is in the band.",
            "own_day_exclusions": "Within each candidate, rank by the day's highest single winning payout among newly purchased horses.",
            "results": results}
    print(C.write(OUTPUT, C.seal(body, "report_sha"), immutable=True))


if __name__ == "__main__":
    main()
