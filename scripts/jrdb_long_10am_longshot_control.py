"""Replay fixed restrictions on purchases of horses ranked tenth or lower at 10am."""

import numpy as np
import pandas as pd

from scripts import jrdb_long_10am_purchase_risk as risk


PRIOR = risk.PRIOR
ROOT = risk.threshold.OUT
REGISTRATION = ROOT / "longshot-control-registration.json"
REPORT = ROOT / "longshot-control-report.json"
BASE, HIGHER, EXCLUDE = "winner_hjc", "longshot_threshold_140", "exclude_longshots"
METHODS = (BASE, HIGHER, EXCLUDE)
LONGSHOT_RANK, LONGSHOT_THRESHOLD = 10, 1.40


def register(source):
    C, E = PRIOR.C, PRIOR.E
    record = C.seal({
        "code": E.as_ref(__file__), "threshold_report": E.as_ref(risk.threshold.REPORT),
        "prior_risk_audit": E.as_ref(risk.REPORT), "tickets": source["threshold_decisions"],
        "score": "Frozen 10am win probability times the winner-only predicted return multiplier",
        "threshold": source["threshold"], "longshot_threshold": LONGSHOT_THRESHOLD,
        "longshot_rank_inclusive": LONGSHOT_RANK,
        "longshot_definition": "rank of observed 10am win odds in ascending order across the whole field, minimum rank on ties",
        "sensitivity_top_counts": risk.COUNTS, "stake_yen": source["stake_yen"],
        "recent_years": source["recent"]["years"],
    }, "registration_sha")
    C.write(REGISTRATION, record, immutable=True)
    return record


def summarize(rows, stake):
    days = sorted(rows.race_date.unique())
    shared_wins = risk.sorted_wins(rows.loc[rows[BASE]])
    results = {}
    for name in METHODS:
        selected = rows.loc[rows[name]]
        totals = risk.metrics(selected, stake)
        downside = risk.drawdown(selected, days, stake)
        assert totals["profit_yen"] == downside["ending_profit_yen"]
        skipped = rows.loc[rows[BASE] & ~rows[name]]
        removed = risk.metrics(skipped, stake)
        assert skipped.is_longshot.all()
        assert totals["bets"] + removed["bets"] == int(rows[BASE].sum())
        results[name] = {
            "totals": totals, "drawdown": downside,
            "tenth_or_lower": risk.metrics(selected.loc[selected.is_longshot], stake),
            "removed_from_base": removed,
            "own_top_payoffs_removed": risk.top_removal(risk.sorted_wins(selected), totals["profit_yen"]),
            "shared_top_payoffs_removed": risk.top_removal(shared_wins, totals["profit_yen"], method=name),
        }
    for name in METHODS:
        assert results[name]["totals"]["profit_yen"] + results[name]["removed_from_base"]["profit_yen"] == results[BASE]["totals"]["profit_yen"]
    return {"races": rows.race_id.nunique(), "race_days": len(days), "period": [days[0], days[-1]], "methods": results}


def main():
    C, E = PRIOR.C, PRIOR.E
    source = C.sealed(C.read(risk.threshold.REPORT), "report_sha")
    previous = C.sealed(C.read(risk.REPORT), "audit_sha")
    assert source["threshold"] == 1.20 and source["stake_yen"] == 100
    assert previous["threshold_report"] == E.as_ref(risk.threshold.REPORT) and previous["tickets"] == source["threshold_decisions"]
    registration = register(source)
    rows = pd.read_parquet(E.verified(registration["tickets"]))
    assert rows.race_id.nunique() == 37605 and len(rows) == 525967 and not rows.duplicated(PRIOR.KEYS).any()
    score = rows.winner_hjc_score
    assert score.gt(registration["threshold"]).equals(rows[BASE])
    rows["is_longshot"] = rows.odds.groupby(rows.race_id, sort=False).rank(method="min").ge(registration["longshot_rank_inclusive"])
    rows[HIGHER] = score.gt(np.where(rows.is_longshot, registration["longshot_threshold"], registration["threshold"]))
    rows[EXCLUDE] = rows[BASE] & ~rows.is_longshot
    assert (rows[EXCLUDE] <= rows[HIGHER]).all() and (rows[HIGHER] <= rows[BASE]).all()

    recent = rows.loc[rows.year.isin(registration["recent_years"])]
    results = {"pooled": summarize(rows, registration["stake_yen"]), "recent": summarize(recent, registration["stake_yen"])}
    for period, result in results.items():
        saved = previous[period]["methods"][BASE]
        assert result["races"] == previous[period]["races"] and result["race_days"] == previous[period]["race_days"]
        assert result["methods"][BASE]["totals"] == saved["metrics"]
        for key in ("drawdown", "own_top_payoffs_removed"):
            assert result["methods"][BASE][key] == saved[key]
    print(C.write(REPORT, C.seal({"registration": E.as_ref(REGISTRATION), **results}, "report_sha"), immutable=True))


if __name__ == "__main__":
    main()
