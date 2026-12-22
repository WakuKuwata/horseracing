"""Replay a walk-forward threshold-near veto using the frozen Round 231 folds."""

from pathlib import Path

import numpy as np
import pandas as pd

from scripts import jrdb_10am_dual_search as search
from scripts.jrdb_10am_dual_metrics import PanelMetrics, STAKE_YEN
from scripts.jrdb_10am_round231_attribution import cash


C, winner = search.C, search.winner
OUT = search.OUT / "round231-veto"
WIDTHS = (0.0, .0025, .005, .01, .015, .02, .03, .05)
ARMS = ("current", "near_threshold_veto", "add_only", "full_231")


def freeze(directory):
    root = search.OUT
    source_path = root / "inputs.json"
    registration_path = root / "registration.json"
    report_path = root / "report.json"
    old = C.sealed(C.read(registration_path), "registration_sha")
    source = C.sealed(C.read(source_path), "inputs_sha")
    report = C.sealed(C.read(report_path), "report_sha")
    dev_path = root / "rounds" / "231" / "development" / "result.json"
    dev = C.sealed(C.read(dev_path), "result_sha")
    held = next(row for row in report["confirmation_receipts"] if row["round"] == 231)
    assert source["registration_sha"] == old["registration_sha"] == dev["registration_sha"] == held["registration_sha"]
    assert dev["id"] == held["id"] and dev["family"] == held["family"] == "accuracy"
    registration = C.seal({"round": 231, "width_grid": WIDTHS, "rule": old["rule"], "arms": ARMS,
                   "width_definition": "0 < current_payout_score / production_threshold - 1 <= width; veto when Round231 score <= threshold",
                   "selection": "Maximize pooled realized incremental cash P&L on prior-year folds only, breaking ties by narrower width. Zero is eligible.",
                   "matched_budget": "Per calendar year, use the smallest number of eligible tickets across the four arms. Rank strictly within each eligible pool. Use current relative score for current/veto, max(current,231) for add-only, 231 for full; ties by race ID/horse number.",
                   "sensitivity": "Rank each arm's daily incremental P&L versus current, drop its five highest positive dates from both. Keep that same set of dates for the arm's combined sensitivity, then rematch the two remaining pools per year.",
                   "source_refs": {"main_registration": winner.ref(registration_path), "main_report": winner.ref(report_path),
                                   "input_receipt": winner.ref(source_path), "model_development_receipt": winner.ref(dev_path),
                                   "input_panel": source["panel"], "confirmation_forecast": held["forecast"],
                                   "implementation": winner.ref(__file__)},
                   "development_folds": dev["folds"], "confirmation_folds": held["folds"],
                   "research_notes": ["JRDB SED 10:00 designated field, HJC settled actual win cash, flat JPY 100 per ticket",
                     "Round 231 and the veto hypothesis were investigated on this historical panel, so the test is retrospective despite the prior-year width restriction.",
                     "Matched budgets and omission of top contribution dates are retrospective sensitivity checks." ]}, "registration_sha")
    C.write(directory / "registration.json", registration, immutable=True)
    return registration, dev, held, report


def forecasts(reg, dev, held):
    panel = winner.verified(reg["source_refs"]["input_panel"])
    search.start_worker(panel, reg["rule"])
    frame = search._panel.rows.loc[lambda rows: rows.year.ge(2021)].reset_index(drop=True)
    fitted = []
    for phase, receipt in (("development", dev), ("confirmation", held)):
        for year, ref in zip(search.YEARS[phase], receipt["folds"], strict=True):
            path = winner.verified(ref)
            fit = C.sealed(C.read(path), "fit_sha")
            assert fit["trial_id"] == receipt["id"] and fit["year"] == year and fit["train_last"] < f"{year}-01-01"
            values, replay_ref = search.year_fit(receipt, phase, path.parent.parent, receipt["registration_sha"], year)
            assert replay_ref == ref
            fitted.append(values)
    np.testing.assert_array_equal(np.concatenate(fitted[3:]), np.load(winner.verified(held["forecast"]), allow_pickle=False))
    return frame, np.concatenate(fitted)


def summarize(rows, selected):
    return {"overall": cash(rows.loc[selected]), "by_year": {str(year): cash(group.loc[selected[group.index]])
            for year, group in rows.groupby("year", sort=True)}}


def compare(current, candidate):
    return {"current": current, "candidate": candidate, "bets_delta": candidate["bets"] - current["bets"],
            "profit_delta_yen": candidate["profit_yen"] - current["profit_yen"],
            "roi_delta": candidate["roi"] - current["roi"] if current["roi"] is not None and candidate["roi"] is not None else None}


def match_budgets(rows, masks, ranking):
    caps = pd.DataFrame(masks, index=rows.index).groupby(rows.year, sort=True).sum().min(axis="columns").astype(int)
    matched = {}
    for name, eligible in masks.items():
        ranked = rows.loc[eligible, ["year", "race_id", "horse_number"]].assign(score=ranking[name][eligible.to_numpy()])
        ranked = ranked.sort_values(["year", "score", "race_id", "horse_number"], ascending=[True, False, True, True], kind="stable")
        bought = ranked.index[ranked.groupby("year", sort=False).cumcount().lt(ranked.year.map(caps))]
        chosen = pd.Series(rows.index.isin(bought), index=rows.index)
        observed = chosen.groupby(rows.year, sort=True).sum().astype(int)
        pd.testing.assert_series_equal(observed, caps, check_names=False)
        matched[name] = chosen
    return matched, {str(y): int(value) for y, value in caps.items()}


def sensitivities(rows, masks, ranking):
    daily = {}
    day_delta = {}
    for name, arm in masks.items():
        dif = arm.astype(int) - masks["current"].astype(int)
        day_delta[name] = (dif * (rows.actual_return_yen - STAKE_YEN)).groupby(rows.race_date, sort=True).sum()
    for name in ARMS[1:]:
        # Date order breaks exact ties before sorting the positive contributions.
        ordered = day_delta[name].loc[day_delta[name].gt(0)].sort_values(ascending=False, kind="stable").head(5)
        retained = ~rows.race_date.isin(ordered.index)
        sub = rows.loc[retained]
        two = {label: masks[label].loc[retained] for label in ("current", name)}
        reranked, caps = match_budgets(sub, two, {label: ranking[label][retained.to_numpy()] for label in two})
        daily[name] = {"omitted_days": {date: int(delta) for date, delta in ordered.items()},
                       "natural_counts": compare(cash(sub.loc[two["current"]]), cash(sub.loc[two[name]])),
                       "matched_counts": compare(cash(sub.loc[reranked["current"]]), cash(sub.loc[reranked[name]])),
                       "matched_counts_by_year": caps}
    return daily, day_delta


def select_width(rows, old_score, full_score, cut):
    relative_excess = old_score / cut - 1
    lost = (old_score > cut) & (full_score <= cut)
    increment = STAKE_YEN - rows.actual_return_yen.to_numpy()
    decisions, chosen = [], np.zeros(len(rows), dtype=bool)
    for year in search.YEARS["confirmation"]:
        prior = rows.year.lt(year).to_numpy()
        curves = []
        for width in WIDTHS:
            considered = prior & lost & (relative_excess <= width)
            curves.append({"width": width, "vetoed": int(considered.sum()),
                           "forgone_return_yen": int(rows.actual_return_yen.to_numpy()[considered].sum()),
                           "profit_delta_yen": int(increment[considered].sum())})
        best = max(curves, key=lambda item: (item["profit_delta_yen"], -item["width"]))
        chosen |= rows.year.eq(year).to_numpy() & lost & (relative_excess <= best["width"])
        loss_days = rows.loc[prior, "race_date"]
        assert loss_days.max() < f"{year}-01-01"
        decisions.append({"year": year, "prior_first": loss_days.min(), "prior_last": loss_days.max(),
                          "prior_races": int(rows.loc[prior, "race_id"].nunique()), "selected": best, "grid": curves})
    return chosen, decisions


def day_interval(series):
    values = series.to_numpy() if isinstance(series, pd.Series) else series
    rng = np.random.default_rng(231)
    samples = rng.choice(values, size=(10000, len(values)), replace=True).sum(axis=1)
    return np.quantile(samples, [.025, .975]).tolist()


def run(directory):
    reg, dev, held, old = freeze(directory)
    rows, p = forecasts(reg, dev, held)
    cutoff = PanelMetrics(rows, reg["rule"]).threshold
    payout = rows.payout.to_numpy()
    current_score = rows.current.to_numpy() * payout
    score = p * payout
    veto, width_info = select_width(rows, current_score, score, cutoff)
    subset = rows.year.ge(2024).to_numpy()
    rows = rows.loc[subset].reset_index(drop=True)
    current, full = current_score[subset] > cutoff[subset], score[subset] > cutoff[subset]
    current_relative, full_relative = current_score[subset] / cutoff[subset], score[subset] / cutoff[subset]
    masks = pd.DataFrame(dict(zip(ARMS, (current, current & ~veto[subset], current | full, full), strict=True)))
    ranking = dict(zip(ARMS, (current_relative, current_relative, np.maximum(current_relative, full_relative), full_relative), strict=True))
    assert rows.race_id.nunique() == 6249 and len(rows) == 85515
    natural = {name: summarize(rows, masks[name].to_numpy()) for name in ARMS}
    full_prior = next(row for row in old["comparisons"] if row["rounds"] == [231])["score"]["overall"]["live"]
    assert all(full_prior[k] == natural["full_231"]["overall"][k] for k in ("bets", "roi", "profit_yen"))
    assert natural["current"]["overall"]["profit_yen"] == 9730 and natural["current"]["overall"]["bets"] == 2465
    matched, budgets = match_budgets(rows, masks, ranking)
    offset, day_deltas = sensitivities(rows, masks, ranking)
    result = {"registration_sha": reg["registration_sha"], "races": 6249, "width_by_year": width_info,
              "natural": natural, "matched_total": {name: summarize(rows, matched[name].to_numpy()) for name in ARMS},
              "matched_total_by_year": budgets, "omit_top5": offset,
              "natural_profit_delta_day_bootstrap95_yen": {name: day_interval(day_deltas[name]) for name in ARMS[1:]},
              "veto_bets_by_year": {str(y): {"removed": int((masks.current & ~masks.near_threshold_veto)[frame.index].sum()),
                   "forgone_return_yen": int(frame.actual_return_yen[(masks.current & ~masks.near_threshold_veto)[frame.index]].sum())}
                   for y, frame in rows.groupby("year")}}
    return C.write(directory / "report.json", C.seal(result, "report_sha"), immutable=True)


if __name__ == "__main__":
    with C.lock(Path(OUT) / "run.lock"):
        print(run(OUT), flush=True)
