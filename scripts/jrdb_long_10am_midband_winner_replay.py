"""Replay archived winner stages inside the morning 4–9 band with fixed band mass."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd

from scripts import jrdb_long_10am_full_single_purchase_replay as replay
from scripts import jrdb_long_10am_incumbent_residual as paired
from scripts import jrdb_long_10am_settlement as settlement


C, E, O = settlement.C, settlement.E, settlement.O
OUT = paired.OUT.with_name("sk-10am-midband-winner-replay-20261127")
REG, REPORT = OUT / "registration.json", OUT / "report.json"
CURRENT = paired.CURRENT
STAGES = ("winner_head", "market_adjusted", "without_market_correction")
ARMS = {stage: f"mid_{stage}" for stage in STAGES}
METHODS = (CURRENT, *ARMS.values())
PRIMARY = ARMS["winner_head"]
META, YEARS = paired.META, paired.YEARS
RULES = paired.RULES


def registration():
    if not REG.exists():
        refs = {"code": __file__, "settlement": settlement.REPORT, "paired": paired.REPORT,
                "settlement_registration": settlement.REG, "historical_combine": settlement.benchmark.__file__,
                "replay_metrics": replay.__file__}
        C.write(REG, C.seal({
            "state": "COMPARISON_FIXED", "created_at": datetime.now(UTC).isoformat(),
            "references": {k: E.as_ref(p) for k, p in refs.items()},
            "evaluation_years": list(YEARS),
            "band": "Inclusive 4–9 minimum-tie rank of the same observed 10am odds as incumbent.",
            "inference": "Copy incumbent outside band; within band use normalized component probabilities "
                         "multiplied by the incumbent raw band total. Retain incumbent for a band if a replacement is invalid.",
            "primary_replacement": STAGES[0],
            "diagnostics": {"market_adjusted": "S+K winner stage after market adjustment, before old112 and calibration",
                            "without_market_correction": "Remove market adjustment while preserving old112 blend and era-specific calibration."},
            "purchases": "Reuse payout forecasts and thresholds for live replay. Also compare uniform display-odds threshold 1.20.",
            "bootstrap": {"unit": "meeting date", "samples": 5000, "seed": 179, "interval": 0.95},
            "new_training_runs": 0, "retrospective": True,
        }, "registration_sha"), immutable=True)
    reg = C.sealed(C.read(REG), "registration_sha")
    for ref in reg["references"].values():
        E.verified(ref)
    return reg


def legacy_member(ref, frame, year, role, seed, expected_registration):
    info = C.sealed(C.read(E.verified(ref)), "fit_sha")
    assert (info["year"], info["role"], info["seed"]) == (year, role, seed)
    assert info["native_replay_equal"] and info["registration_sha"] == expected_registration
    cutoff = info.get("train_last", info.get("training_last"))
    assert cutoff[:4] == str(year - 1) and cutoff < frame.race_date.min()
    E.verified(info["model"])
    E.verified(info.get("schema") or info["feature_schema"])
    predictions = pd.read_parquet(E.verified(info["predictions"]))
    assert frame[E.FIELDS].equals(predictions[E.FIELDS])
    return predictions.score.to_numpy(float), cutoff


def middle_member(ref, frame, year):
    info = C.read(E.verified(ref))
    cutoff = info["training_through"]
    assert info["forecast_year"] == year and cutoff[:4] == str(year - 1) and cutoff < frame.race_date.min()
    E.verified(info["model"])
    predictions = pd.read_parquet(E.verified(info["prediction"]))
    assert frame[E.FIELDS].equals(predictions[E.FIELDS])
    return predictions.raw_score.to_numpy(float), cutoff


def recent_member(ref, frame, year, seed):
    info = C.read(E.verified(ref))
    assert info["seed"] == seed and info["native_replay_equal"]
    E.verified(info["model"])
    predictions = pd.read_parquet(E.verified(info["prediction"]))
    if year == 2024:
        cutoff = f"{year - 1}-12-31"
        assert info["reg_sha"] == E.sha(E.REGISTRATION)
        assert E.registration()["long_training_years"][-1] == year - 1
        predictions = predictions.loc[predictions.race_date.str[:4].eq(str(year))].reset_index(drop=True)
        output = predictions.value
    else:
        cutoff = info["train_end"]
        assert info["test_year"] == year
        output = predictions.parent
    assert cutoff[:4] == str(year - 1) and cutoff < frame.race_date.min()
    assert frame[E.FIELDS].equals(predictions[E.FIELDS])
    return output.to_numpy(float), cutoff


def stage_panel(source, source_report, source_reg):
    early = C.sealed(C.read(E.verified(source_reg["early_archive"])), "models_sha")
    early_reg = C.sealed(C.read(E.verified(early["registration"])), "registration_sha")
    older = C.sealed(C.read(E.verified(source_reg["older_benchmark"])), "report_sha")
    older_reg = C.sealed(C.read(E.verified(older["registration"])), "registration_sha")
    middle = C.read(E.verified(source_reg["middle_archive"]))
    recent = C.sealed(C.read(E.verified(source_reg["annual_archive"])), "report_sha")
    tables = {key: pd.read_parquet(E.verified(ref)) for key, ref in (
        ("older", older["predictions"]), ("middle", middle["oof"]), ("recent", recent["stage_predictions"]),
    )}
    outputs, proof = [], {}
    for year, group in source.groupby("year"):
        frame = group.reset_index(drop=True)
        paths = source_report["annual_provenance"][str(year)]["refs"]
        sizes = O.sizes_from_ids(frame.race_id)
        if year <= 2020:
            registration_sha = (source_reg if year <= 2014 else early_reg if year <= 2017 else older_reg)["registration_sha"]
            members = [legacy_member(ref, frame, year, "winner", seed, registration_sha)
                       for seed, ref in enumerate(paths["winner"], 1)]
            head = np.mean([O.probabilities(scores, sizes) for scores, _ in members], axis=0)
            if year <= 2017:
                parents = [[legacy_member(ref, frame, year, role, seed, registration_sha)[0]
                            for seed, ref in enumerate(paths[role], 1)] for role in ("market", "old112")]
                stage = settlement.benchmark.combine(frame, [p[0] for p in members], *parents)
            else:
                stage = tables["older"].loc[tables["older"].year.eq(year)].reset_index(drop=True)
            assert stage[E.FIELDS + ["q"]].equals(frame[E.FIELDS + ["q"]])
            np.testing.assert_array_equal(head, stage.winner_head)
            expected = stage.historical204.to_numpy(float)
            adjusted = stage.market_adjusted.to_numpy(float)
        elif year <= 2023:
            members = [middle_member(ref, frame, year) for ref in paths["winner"]]
            head = np.mean([O.probabilities(scores, sizes) for scores, _ in members], axis=0)
            stage = tables["middle"].loc[tables["middle"].year.eq(year)].reset_index(drop=True)
            assert stage[E.FIELDS + ["q"]].equals(frame[E.FIELDS + ["q"]])
            adjusted = stage.p204.to_numpy(float)
            expected = (1 - E.CONDITIONAL_WEIGHT) * stage.p112.to_numpy(float) + E.CONDITIONAL_WEIGHT * adjusted
        else:
            members = [recent_member(ref, frame, year, seed) for seed, ref in enumerate(paths["winner"], 1)]
            head = np.mean([p for p, _ in members], axis=0)
            stage = tables["recent"].loc[tables["recent"].year.eq(year)].reset_index(drop=True)
            assert stage[E.FIELDS].equals(frame[E.FIELDS])
            np.testing.assert_array_equal(stage.odds_only, frame.q)
            np.testing.assert_array_equal(head, stage.winner_head)
            adjusted = stage.market_adjusted.to_numpy(float)
            expected = stage.annual204.to_numpy(float)

        np.testing.assert_array_equal(expected, frame.p_win_10am)
        uncorrected = (stage.without_market_correction.to_numpy(float) if year >= 2024
                       else expected + E.CONDITIONAL_WEIGHT * (head - adjusted))
        outputs.append(frame[META].assign(winner_head=head, market_adjusted=adjusted, without_market_correction=uncorrected))
        proof[str(year)] = {
            "source": "native archived models and sealed stages", "races": len(sizes), "winner_members": len(members),
            "winner_training_cutoffs": [end for _, end in members], "win_refs": paths["winner"],
            "held_first": frame.race_date.min(), "incumbent_reproduced_exact": True,
            "calibrated": year >= 2024,
        }
    return pd.concat(outputs, ignore_index=True), proof


def replace_band(rows, mask, stage):
    band = rows.loc[mask]
    by_race = band.groupby("race_id", sort=False)
    proposed = band[stage].div(by_race[stage].transform("sum")).mul(by_race[CURRENT].transform("sum"))
    bad = band.loc[~proposed.between(0, 1), "race_id"].unique()
    result = rows[CURRENT].copy()
    result.loc[mask] = proposed.where(~band.race_id.isin(bad), band[CURRENT])
    return result, bad


def daily_comparison(rows, method, reference, bootstrap):
    w = rows.loc[rows.won].copy()
    differences = np.log(w[reference] / w[method]).groupby(w.race_date).agg(["sum", "size"])
    tickets = rows[f"buy_live_{method}"].astype(int) - rows[f"buy_live_{reference}"].astype(int)
    daily = rows.actual_return_yen.sub(100).mul(tickets).groupby(rows.race_date).sum().reindex(differences.index)
    total = int(daily.sum())
    rng = np.random.default_rng(bootstrap["seed"])
    count = len(daily)
    losses, profits = [], []
    margins = differences["sum"].to_numpy()
    days = differences["size"].to_numpy()
    returns = daily.to_numpy()
    for _ in range(bootstrap["samples"] // 250):
        ix = rng.integers(count, size=(250, count))
        losses.append(margins[ix].sum(axis=1) / days[ix].sum(axis=1))
        profits.append(returns[ix].sum(axis=1))
    quantiles = ((1 - bootstrap["interval"]) / 2, (1 + bootstrap["interval"]) / 2)
    return {
        "nll_delta": float(margins.sum() / days.sum()), "nll_day_bootstrap": np.quantile(np.concatenate(losses), quantiles).tolist(),
        "profit_difference_yen": total, "profit_day_bootstrap_yen": np.quantile(np.concatenate(profits), quantiles).tolist(),
        **{f"excluding_best_{n}_days_yen": total - int(daily.loc[daily.gt(0)].nlargest(n).sum()) for n in (5, 10)},
    }


def main():
    reg = registration()
    if REPORT.exists():
        C.sealed(C.read(REPORT), "report_sha")
        return
    refs = reg["references"]
    long = C.sealed(C.read(E.verified(refs["settlement"])), "report_sha")
    source_reg = C.sealed(C.read(E.verified(refs["settlement_registration"])), "registration_sha")
    reference = C.sealed(C.read(E.verified(refs["paired"])), "report_sha")
    source = pd.read_parquet(E.verified(long["paired_predictions"]), filters=[("year", ">=", YEARS[0])])
    rows = pd.read_parquet(E.verified(reference["predictions"]))
    assert rows.race_id.nunique() == 30885
    pd.testing.assert_frame_equal(rows[META], source[META], check_exact=True, check_dtype=False)
    np.testing.assert_array_equal(rows[CURRENT], source.p_win_10am)
    np.testing.assert_array_equal(rows.won, source.won)
    np.testing.assert_array_equal(rows.actual_return_yen, source.actual_return_yen)
    extracted, proof = stage_panel(source, long, source_reg)
    pd.testing.assert_frame_equal(rows[META], extracted[META], check_exact=True, check_dtype=False)
    rows = rows.join(extracted[list(STAGES)])
    in_band = rows.band.eq("4–9")
    assert in_band.equals(rows.odds.groupby(rows.race_id, sort=False).rank(method="min").between(4, 9))
    base_totals = rows.groupby(["race_id", "band"], observed=True)[CURRENT].sum()
    fallback = {}
    for stage, method in ARMS.items():
        rows[method], fallback[method] = replace_band(rows, in_band, stage)
        totals = rows.groupby(["race_id", "band"], observed=True)[method].sum()
        np.testing.assert_allclose(totals, base_totals, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(rows.loc[~in_band, CURRENT], rows.loc[~in_band, method])
        for rule, price, threshold in (("live", rows.payout_forecast, rows.threshold), ("display", rows.odds, 1.20)):
            chosen = rows[method].mul(price).gt(threshold)
            np.testing.assert_array_equal(chosen.loc[~in_band], rows.loc[~in_band, f"buy_{rule}_{CURRENT}"])
            rows[f"buy_{rule}_{method}"] = chosen
    scopes = {**{str(y): f for y, f in rows.groupby("year")}, "2013_to_2023": rows.loc[rows.year.lt(2024)],
              "recent": rows.loc[rows.year.ge(2024)], "pool": rows}
    results = {}
    for name, frame in scopes.items():
        w = frame.loc[frame.won]
        methods = {}
        for method in METHODS:
            stats = {rule: replay.reproduce_stats(frame, method, frame[f"buy_{rule}_{method}"]) for rule in RULES}
            stats["display"]["stake_yen"] = 100 * stats["display"]["points"]
            if method == CURRENT and name in reference["results"]:
                assert all(stats[k] == reference["results"][name]["methods"][CURRENT][k] for k in RULES)
            diff = np.log(w[CURRENT] / w[method])
            np.testing.assert_allclose(stats["live"]["nll"] - methods.get(CURRENT, stats)["live"]["nll"], diff.mean(), rtol=0, atol=1e-12)
            np.testing.assert_array_equal(diff.loc[w.band.ne("4–9")], 0)
            methods[method] = {**stats, "fixed_population_nll_delta": diff.mean(),
                               "invalid_fallback_races": int(frame.loc[frame.race_id.isin(fallback.get(method, [])), "race_id"].nunique())}
        result = {"races": len(w), "winning_band_races": int(w.band.eq("4–9").sum()), "methods": methods}
        if name in ("pool", "recent", "2013_to_2023"):
            result["vs_current"] = {method: daily_comparison(frame, method, CURRENT, reg["bootstrap"]) for method in METHODS[1:]}
            result["market_stage_vs_winner_head"] = daily_comparison(frame, ARMS["market_adjusted"], PRIMARY, reg["bootstrap"])
        results[name] = result
    output = OUT / "paired-predictions-and-tickets.parquet"
    old = [name for name in rows.columns if any(m in name for m in paired.METHODS[1:])]
    rows.drop(columns=old).to_parquet(output, index=False)
    C.write(REPORT, C.seal({
        "state": "COMPLETED", "registration": E.as_ref(REG), "predictions": E.as_ref(output),
        "annual_provenance": proof, "purchase_rule": reference["purchase_rule"], "results": results,
    }, "report_sha"), immutable=True)
    print(REPORT, flush=True)


if __name__ == "__main__":
    main()
