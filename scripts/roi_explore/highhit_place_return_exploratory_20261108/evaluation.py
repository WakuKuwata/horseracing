"""Fixed18 policy accounting; shared year-day draws; exploratory verdict only."""
from __future__ import annotations

import numpy as np
import pandas as pd

B, SEED, ALPHA = 40000, 20261107, 0.05 / 108
FALSE_FLAGS = {"can_adopt": False, "eligible_for_formal_verdict": False, "goal_achieved": False,
               "study_legacy_db_internal_consistency_only": True}
SORT = ["race_date", "race_id", "horse_number", "horse_id"]


def common_draws(forecasts, b=B, seed=SEED):
    rng = np.random.default_rng(seed)
    result = {}
    for year in sorted(forecasts.year.unique()):
        days = sorted(forecasts.loc[forecasts.year.eq(year), "race_date"].unique())
        if not days:
            raise ValueError("Empty forecast year-day pool")
        result[int(year)] = (days, rng.multinomial(len(days), np.full(len(days), 1 / len(days)), size=b))
    return result


def ratio_interval(numerator, denominator, alpha=ALPHA):
    valid = (denominator > 0) & np.isfinite(numerator) & np.isfinite(denominator)
    count = int((~valid).sum())
    ratios = numerator[valid] / denominator[valid]
    return {"ci": np.quantile(ratios, [alpha / 2, 1 - alpha / 2]).tolist() if not count else None,
            "undefined_replicates": count, "effective_replicates": int(valid.sum()),
            "ci_policy": "null_if_any_undefined_rep", "alpha": alpha}


def sensitivity(bets):
    ordered = bets.sort_values(["return_yen"] + SORT,
        ascending=[False, True, True, True, True], kind="stable")
    total, stake = int(ordered.return_yen.sum()), 100 * len(ordered)
    needed = max(total - stake, 0)
    minimum = int(np.searchsorted(ordered.return_yen.to_numpy().cumsum(), needed, side="left") + 1) if needed else 0
    return {"top5_paid_zero_return_yen": total - int(ordered.return_yen.head(5).sum()),
            "top5_paid_zero_profit_yen": total - int(ordered.return_yen.head(5).sum()) - stake,
            "top5_paid_zero_roi": (total - int(ordered.return_yen.head(5).sum())) / stake if stake else None,
            "required_return_reduction_yen_for_roi_le_one": needed,
            "required_return_reduction_fraction": needed / total if total else None,
            "minimum_highest_return_items_zeroed_for_roi_le_one": minimum,
            "stake_and_selected_keys_fixed": True}


def coverage(forecasts, selections, settled):
    nr, nd = forecasts.race_id.nunique(), forecasts.race_date.nunique()
    return {"forecast_rows": len(forecasts), "forecast_races": int(nr), "forecast_days": int(nd),
            "settled_forecast_rows": int(forecasts.settled.sum()),
            "unknown_forecast_rows": int((~forecasts.settled).sum()),
            "settlement_universe_races": int(forecasts.loc[forecasts.settled, "race_id"].nunique()),
            "full_forecast_selected_points": len(selections),
            "full_forecast_selected_races": int(selections.race_id.nunique()),
            "full_forecast_selected_days": int(selections.race_date.nunique()),
            "full_forecast_selected_race_coverage": selections.race_id.nunique() / nr if nr else None,
            "full_forecast_selected_day_coverage": selections.race_date.nunique() / nd if nd else None,
            "settled_selected_points": len(settled), "unknown_selected_points": len(selections) - len(settled)}


def gate(row):
    lower = row["intervals"]["roi"]["ci"]
    return {"points_ge_300": row["n"] >= 300, "purchase_days_ge_50": row["days"] >= 50,
            "hit_rate_ge_half": row["hit_rate"] is not None and row["hit_rate"] >= .5,
            "settlement_universe_race_coverage_ge_tenth": row["race_coverage"] is not None and row["race_coverage"] >= .1,
            "full_forecast_selection_race_coverage_ge_tenth": row["coverage"]["full_forecast_selected_race_coverage"] is not None and row["coverage"]["full_forecast_selected_race_coverage"] >= .1,
            "roi_gt_one": row["roi"] is not None and row["roi"] > 1,
            "corrected_roi_lower_gt_one": lower is not None and lower[0] > 1}


def evaluate(forecasts, selections, old, source_provenance):
    """Teacher arrays enter only this post-seal accounting stage, never selector."""
    draws = common_draws(forecasts)
    days_out, rows, months, bands, win, mismatch = [], [], [], [], [], []
    joined = selections.merge(forecasts[SORT + ["settled", "hit", "return_yen", "win_hit", "win_return_yen", "p_win",
        "research_teacher_mismatch", "research_paid_count_mismatch", "source_class", "coverage_class"]],
        on=SORT, how="left", validate="many_to_one")
    if joined.settled.isna().any() or joined.loc[~joined.settled, ["hit", "return_yen"]].notna().any().any():
        raise ValueError("Selection settlement/unknown accounting differs")
    known = joined.loc[joined.settled].copy()
    known["y_win"] = known.win_hit
    for name, model, p, gross in old.selectors():
        chosen = selections.loc[selections.policy.eq(name)]
        bets = known.loc[known.policy.eq(name)]
        vectors = {}
        for year, (days, weights) in draws.items():
            part = bets.loc[bets.race_date.str.startswith(str(year))].copy()
            part = part.assign(count=1, mu_sum=part.mu, p_sum=part.p,
                               gross_error_sum=part.mu - part.return_yen / 100)
            columns = ["count", "hit", "return_yen", "mu_sum", "p_sum", "gross_error_sum"]
            matrix = part.groupby("race_date")[columns].sum().reindex(days, fill_value=0).to_numpy(float)
            vectors[year] = weights @ matrix
            days_out.extend({"policy": name, "model": model, "year": year, "race_date": day,
                "source_class": "netkeiba" if values[0] else None,
                "coverage_class": "partial" if values[0] else None,
                **dict(zip(columns, values.tolist(), strict=True)), **FALSE_FLAGS}
                for day, values in zip(days, matrix, strict=True))
        for period, years in [("main_2025_2026", (2025, 2026)), ("late_2026", (2026,)), ("diagnostic_2025", (2025,))]:
            f = forecasts.loc[forecasts.year.isin(years)]
            u = f.loc[f.settled]
            s = chosen.loc[chosen.race_date.str[:4].astype(int).isin(years)]
            b = bets.loc[bets.race_date.str[:4].astype(int).isin(years)]
            row = {"policy": name, "model": model, "period": period,
                   "probability_threshold": p, "gross_threshold": gross,
                   **old.base.account(b, u), "coverage": coverage(f, s, b),
                   "mean_mu": float(b.mu.mean()) if len(b) else None,
                   "mean_research_score": float(b.p.mean()) if len(b) else None,
                   "sensitivity": sensitivity(b), "source_class": "netkeiba" if len(b) else None,
                   "coverage_class": "partial" if len(b) else None, **FALSE_FLAGS}
            row["predicted_minus_realized_gross"] = row["mean_mu"] - row["roi"] if len(b) else None
            if period != "diagnostic_2025":
                sums = sum(vectors[year] for year in years)
                count, hit, paid, _, _, gap = sums.T
                row["intervals"] = {"roi": ratio_interval(paid, count * 100),
                    "hit_rate": ratio_interval(hit, count), "predicted_minus_realized_gross": ratio_interval(gap, count)}
                row["exploratory_checks"] = gate(row)
            rows.append(row)
            for differs in (False, True):
                layer = b.loc[b.research_paid_count_mismatch.eq(differs)]
                mismatch.append({"policy": name, "period": period, "paid_count_differs_from_research_k": differs,
                    "horse_teacher_mismatch_count": int(layer.research_teacher_mismatch.sum()),
                    "source_class": "netkeiba" if len(layer) else None,
                    "coverage_class": "partial" if len(layer) else None,
                    **old.base.account(layer, u), "point_diagnostic_only": True, **FALSE_FLAGS})
            for arm in old.MODELS:
                # Old diagnostic function is year-agnostic and does not fit.
                diag = u.rename(columns={"return_yen": "place_return_yen"})
                bands.append({"policy": name, "period": period, "arm": arm,
                              "source_class": "netkeiba" if len(u) else None,
                              "coverage_class": "partial" if len(u) else None,
                              **old.mean_diagnostics(diag, arm), **FALSE_FLAGS})
            w = b.copy()
            w["hit"], w["return_yen"], w["p"] = w.win_hit, w.win_return_yen, w.p_win
            win.append({"policy": name, "period": period, "diagnostic_only": True,
                        "source_class": "netkeiba" if len(w) else None,
                        "coverage_class": "partial" if len(w) else None,
                        **old.base.account(w, u), **FALSE_FLAGS})
        for month in sorted(forecasts.race_date.str[:7].unique()):
            u = forecasts.loc[forecasts.settled & forecasts.race_date.str.startswith(month)]
            b = bets.loc[bets.race_date.str.startswith(month)]
            months.append({"policy": name, "month": month,
                "source_class": "netkeiba" if len(b) else None,
                "coverage_class": "partial" if len(b) else None, **old.base.account(b, u), **FALSE_FLAGS})
    decisions = []
    for name, _, _, _ in old.selectors():
        tested = [r for r in rows if r["policy"] == name and r["period"] != "diagnostic_2025"]
        decisions.append({"policy": name,
            "exploratory_candidate": len(tested) == 2 and all(all(r["exploratory_checks"].values()) for r in tested),
            **FALSE_FLAGS})
    return {"policies": rows, "decisions": decisions, "monthly_point_diagnostics": months,
            "gross_mean_point_diagnostics": bands, "win_proxy_point_diagnostics": win,
            "research_teacher_mismatch_point_diagnostics": mismatch,
            "evaluation_settlement_source_provenance": source_provenance,
            "source_coverage_interpretation": "partial is the stored classification, not an observed missing positive; formal completeness remains unauthenticated",
            "bootstrap": {"replicates": B, "seed": SEED, "family": 108, "alpha": ALPHA,
                "year_day_pools": {str(y): days for y, (days, _) in draws.items()},
                "expected_replicates_per_extreme_tail": B * ALPHA / 2,
                "main_and_late_share_2026_draws": True,
                "conditional_on_fixed_fit": True,
                "not_corrected_for_teacher_error_or_prior_search_or_fit_uncertainty": True},
            "limitations": ["closing win-price proxy; asof k unproven", "previously observed exploratory data",
                "legacy availability nonuniform; settlement error outside CI", "2024Q4-only fold1 train",
                "native original six booster files were not saved", "extreme-tail Monte Carlo precision limited"],
            "previous_screens": 6, "previous_policy_evaluations": 90,
            "additional_policy_reapplications": 18, **FALSE_FLAGS}, pd.DataFrame(days_out), joined
