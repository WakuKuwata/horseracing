"""Reconcile Round 231 purchase changes on the frozen 10:00 confirmation panel."""

import numpy as np
import pandas as pd

from scripts import jrdb_10am_dual_search as search
from scripts.jrdb_10am_dual_metrics import PanelMetrics, STAKE_YEN
from scripts.jrdb_long_10am_closing_churn import BANDS


ROUND = 231
C, winner = search.C, search.winner
OUT = search.OUT / "round231-attribution.json"


def cash(rows):
    cost = len(rows) * STAKE_YEN
    gross = int(rows.actual_return_yen.sum())
    return {"bets": len(rows), "hits": int(rows.won.sum()), "return_yen": gross,
            "profit_yen": gross - cost, "roi": gross / cost if cost else None}


def changes(rows, baseline, candidate):
    added, removed = cash(rows.loc[candidate & ~baseline]), cash(rows.loc[baseline & ~candidate])
    return {"added": added, "removed": removed, "bets_delta": added["bets"] - removed["bets"],
            "return_delta_yen": added["return_yen"] - removed["return_yen"],
            "profit_delta_yen": added["profit_yen"] - removed["profit_yen"]}


def top_per_race(rows, scores, counts):
    ranked = rows.assign(score=scores, limit=counts).sort_values(["race_id", "score", "horse_number"],
                                                               ascending=[True, False, True], kind="stable")
    keep = ranked.groupby("race_id", sort=False).cumcount() < ranked.limit
    return keep.reindex(rows.index).to_numpy()


def match_yearly_spend(rows):
    # Counts are retrospective diagnostics based on both arms' predictions.
    ordered = rows.sort_values(["year", "baseline_relative_score", "race_id", "horse_number"],
                               ascending=[True, False, True, True], kind="stable")
    count = ordered.groupby("year", sort=False).round231_live.transform("sum")
    return (ordered.groupby("year", sort=False).cumcount() < count).reindex(rows.index).to_numpy()


def grouped_changes(rows, keys, baseline="baseline_live", other="round231_live"):
    key_list = keys[0] if len(keys) == 1 else keys
    result = []
    for key, group in rows.groupby(key_list, sort=True, observed=True):
        labels = (key,) if len(keys) == 1 else key
        a = group[baseline].to_numpy()
        b = group[other].to_numpy()
        result.append({**dict(zip(keys, labels, strict=True)), **changes(group, a, b)})
    return result


def main():
    root = search.OUT
    refs = {name: winner.ref(root / f"{name}.json") for name in ("report", "registration", "inputs")}
    report = C.sealed(C.read(winner.verified(refs["report"])), "report_sha")
    reg = C.sealed(C.read(winner.verified(refs["registration"])), "registration_sha")
    source = C.sealed(C.read(winner.verified(refs["inputs"])), "inputs_sha")
    C.require(report["registration_sha"] == reg["registration_sha"] == source["registration_sha"], "ROUND231_REGISTRATION_DIFFERS")
    receipt = next(row for row in report["confirmation_receipts"] if row["round"] == ROUND)
    comparison = next(row for row in report["comparisons"] if row["rounds"] == [ROUND])
    C.require(receipt["family"] == "accuracy" and receipt["phase"] == "confirmation", "ROUND231_ARM_DIFFERS")
    refs.update(panel=source["panel"], round231_forecast=receipt["forecast"], implementation=winner.ref(__file__))
    data = pd.read_parquet(winner.verified(source["panel"]), filters=[("year", ">=", 2024)])
    p = np.load(winner.verified(receipt["forecast"]), allow_pickle=False)
    panel = PanelMetrics(data, reg["rule"])
    price = data.payout.to_numpy()
    measure = panel.evaluate(p, price)
    C.require(measure == comparison["score"] and measure["overall"]["races"] == 6249, "ROUND231_SCORE_REPLAY_DIFFERS")
    rank = data.odds.groupby(data.race_id, sort=False).rank(method="min").astype(int)
    active_score = data.current.to_numpy() * price
    new_score = p * price
    baseline = panel.base_selected
    candidate = new_score > panel.threshold
    fixed = panel._same_count(new_score)
    active_n = np.add.reduceat(baseline, panel.starts)[panel.races]
    new_n = np.add.reduceat(candidate, panel.starts)[panel.races]
    data = data.assign(morning_rank=rank, popularity=pd.cut(rank, [0, 1, 3, 6, 9, 12, np.inf], labels=BANDS),
                       threshold=panel.threshold, baseline_score=active_score, round231_score=new_score,
                       baseline_relative_score=active_score / panel.threshold, round231_probability=p,
                       baseline_live=baseline, round231_live=candidate, round231_fixed=fixed,
                       baseline_count=active_n, round231_count=new_n,
                       baseline_race_type=np.where(active_n > 0, "previously_bought", "previously_skipped"))
    old_rank_new_budget = top_per_race(data, active_score / panel.threshold, new_n)
    same_budget = match_yearly_spend(data)
    C.require(np.array_equal(top_per_race(data, active_score / panel.threshold, active_n), baseline)
              and np.array_equal(top_per_race(data, new_score / panel.threshold, new_n), candidate), "ROUND231_COUNT_REPLAY_DIFFERS")
    data = data.assign(baseline_rank_new_budget=old_rank_new_budget, baseline_same_yearly_spend=same_budget)
    days = grouped_changes(data, ["race_date"])
    top_days = sorted(days, key=lambda d: (-d["profit_delta_yen"], d["race_date"]))[:10]
    by_extra_scope = []
    for n in (1, 3, 5, 10):
        omitted = {d["race_date"] for d in top_days[:n]}
        remaining = data.loc[~data.race_date.isin(omitted)]
        by_extra_scope.append({"days_omitted": n, "dates": sorted(omitted),
                               "baseline": cash(remaining.loc[remaining.baseline_live]), "round231": cash(remaining.loc[remaining.round231_live]),
                               "changes": changes(remaining, remaining.baseline_live.to_numpy(), remaining.round231_live.to_numpy())})
    mask_names = ("baseline_live", "round231_live", "round231_fixed", "baseline_rank_new_budget", "baseline_same_yearly_spend")
    arms = {key: {"all": cash(data.loc[data[key]]), "by_year": {str(y): cash(group.loc[group[key]])
             for y, group in data.groupby("year")}} for key in mask_names}
    margins = {name: np.quantile((active_score - panel.threshold)[mask], [0, .25, .50, .75, 1]).tolist()
               for name, mask in (("added", candidate & ~baseline), ("removed", baseline & ~candidate))}
    columns = ["race_date", "race_id", "horse_id", "horse_number", "year", "morning_rank", "popularity", "odds", "threshold",
               "current", "round231_probability", "payout", "baseline_score", "round231_score", "baseline_count", "round231_count",
               "won", "actual_return_yen", *mask_names]
    ledger = data.loc[(baseline != candidate) | (baseline != fixed), columns].sort_values(["race_date", "race_id", "horse_number"])
    initial = changes(data, baseline, candidate)
    fixed_changes = changes(data, baseline, fixed)
    C.require(initial["profit_delta_yen"] == 7580 and fixed_changes["profit_delta_yen"] == 0
              and initial["bets_delta"] == 47, "ROUND231_CASH_RECONCILIATION_DIFFERS")
    counts_changed = (new_n - active_n)[panel.starts]
    record = {"status": "VERIFIED", "scope": "JRDB SED 10:00 designated win odds and HJC settled cash, 2024–2026 through 2026-11-01",
              "races": measure["overall"]["races"], "receipt_refs": refs, "round": ROUND, "cash_by_arm": arms,
              "live_changes": initial, "same_count_changes": fixed_changes,
              "by_year": grouped_changes(data, ["year"]), "by_popularity": grouped_changes(data, ["popularity"]),
              "by_year_and_popularity": grouped_changes(data, ["year", "popularity"]),
              "same_count_by_year": grouped_changes(data, ["year"], other="round231_fixed"),
              "by_previous_race_participation": grouped_changes(data, ["baseline_race_type"]),
              "races_with_more_bets": int(np.count_nonzero(counts_changed > 0)),
              "races_with_fewer_bets": int(np.count_nonzero(counts_changed < 0)),
              "races_with_no_count_change": int(np.count_nonzero(counts_changed == 0)),
              "old_score_minus_threshold_quantiles_0_25_50_75_100": margins, "by_day": days,
              "without_largest_incremental_profit_days": by_extra_scope,
              "changed_tickets": ledger.to_dict("records")}
    print(C.write(OUT, C.seal(record, "attribution_sha"), immutable=True), flush=True)


if __name__ == "__main__":
    main()
