"""Test JRDB-only probability corrections and conditional win payouts at 10:00."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scripts.jrdb_morning184 import common as c

from . import stable_calibration_search as prior_cal
from . import stable_probability_audit as audit

archive, core, roi = audit.archive, audit.core, audit.roi
ROOT = audit.ROOT
KEYS = core.KEYS
WIN, TOP2, TOP3 = core.serving.PROBABILITIES
SPECS = ("global", "field_size", "confidence", "field_and_confidence")
PAYOUT_SPECS = ("global_ratio", "odds_band_ratio")
GUARDS = prior_cal.GUARDS
FIT, PICK = "2023", "2024"
YEARS = ("2023", "2024", "2025", "2026")
FACTORIAL = {
    "current": (False, False),
    "probability_only": (True, False),
    "payout_only": (False, True),
    "both": (True, True),
}


def _design(frame, name):
    race = frame.groupby("race_id", sort=False)[WIN]
    field = np.digitize(race.transform("size").to_numpy(), [8, 12, 16])
    confidence = np.digitize(race.transform("max").to_numpy(), [0.20, 0.32, 0.45])
    return {
        "global": np.zeros(len(field), dtype=int),
        "field_size": field,
        "confidence": confidence,
        "field_and_confidence": 4 * field + confidence,
    }[name]


def _fit_scale(frame, group, anchor=1.0, penalty=0.0):
    rows = frame.loc[group]
    sizes = core.refine.odds.sizes_from_ids(rows.race_id.to_numpy())
    p = np.log(rows[WIN].to_numpy(float))
    labels = rows.win.to_numpy(bool)
    core.REQUIRE(sum(labels) == len(sizes), "FACTORIAL_WHOLE_RACE_REQUIRED")

    def loss(scale):
        forecast = core.refine.rank.race.probabilities(p * scale, sizes)
        return float(
            -np.log(forecast[labels]).sum() + penalty * (scale - anchor) ** 2 / 2
        )

    result = minimize_scalar(
        loss, bounds=(0.65, 1.35), method="bounded", options={"xatol": 1e-7}
    )
    core.REQUIRE(result.success, "FACTORIAL_PROBABILITY_FIT_FAILED")
    return float(result.x)


def _fit_probability(train, mode):
    global_scale = _fit_scale(train, np.ones(len(train), dtype=bool))
    design = _design(train, mode)
    groups = {}
    if mode != "global":
        for group in np.unique(design):
            mask = design == group
            if train.loc[mask, "race_id"].nunique() >= 75:
                groups[str(group)] = _fit_scale(
                    train, mask, anchor=global_scale, penalty=150
                )
    return {"mode": mode, "global_scale": global_scale, "groups": groups}


def _correct(frame, temperatures, settings):
    p = np.log(frame[WIN].to_numpy(float))
    sizes = core.refine.odds.sizes_from_ids(frame.race_id.to_numpy())
    design = _design(frame, settings["mode"])
    scale = np.array(
        [settings["groups"].get(str(g), settings["global_scale"]) for g in design]
    )
    first, second, third = temperatures
    # Later stages keep their original conditional weights after the first winner is removed.
    return core._marginals(
        [p * scale, p * first / second, p * first / third], sizes, (1.0, 1.0, 1.0)
    )


def _temporal_parameters(release_path, release, report):
    history = core._sealed(core.PRIOR / "report.json", "report_sha")
    chosen = history["selected"]["winner_nll"]
    refit = audit._json(
        audit.LONG / "model-refit/2023/result.json",
        report["outputs"]["model-refit/2023/result.json"],
    )
    params = {
        "2023": refit["temperatures"],
        "2024": history["historical_replays"]["2024"]["candidates"][release["recipe"]][
            "temperatures"
        ],
        "2025": chosen["temperatures"],
        "2026": c.read(release_path.with_name("model-inputs.json"))["temperatures"],
    }
    core.REQUIRE(
        refit["id"] == chosen["id"] == release["recipe"], "FACTORIAL_RECIPE_DIFFERS"
    )
    return params


def _price_book(forecasts, archive_report):
    manifest = core._sealed(audit.LONG / "registration.json", "registration_sha")
    first, last = (dt.date.fromisoformat(manifest[k]) for k in ("start", "end"))
    files, source = archive.long_dataset._inventory(ROOT, first, last)
    sediment, proof = archive.odds_ablation._sed_prices(ROOT, first, last)
    core.REQUIRE(
        source == proof == archive_report["source_inventory"],
        "FACTORIAL_PRICE_INVENTORY_DIFFERS",
    )
    fields, prices, _ = archive._price_inputs(
        forecasts, sediment, archive._payouts(files)
    )
    records = []
    for (day, rid), quote in sorted(prices.items()):
        frame, win, _, _, _ = fields[day, rid]
        market = roi._ranks({n: p[0] for n, p in quote.items()}, descending=False)
        for datum in frame.itertuples(index=False):
            n = datum.horse_number
            records.append(
                (
                    day,
                    rid,
                    datum.horse_id,
                    n,
                    quote[n][0],
                    market[n],
                    win.get(n, 0),
                    False,
                )
            )
    out = pd.DataFrame(records, columns=[*KEYS, "quoted", "rank", "paid_yen", "refund"])
    core.REQUIRE(
        not out.duplicated(KEYS).any()
        and out.race_id.nunique() == archive_report["slots"]["ten_am"]["races"],
        "FACTORIAL_ARCHIVE_FIELD_DIFFERS",
    )
    return out


def _official_book(official):
    baseline = core._sealed(audit.LIVE / "report.json", "report_sha")
    name = "slots/ten_am-evidence.json"
    evidence = audit._json(audit.LIVE / name, baseline["outputs"][name])
    frame = official["ten_am"]
    keys = {
        (d, r, n): horse
        for d, r, horse, n in frame[KEYS].itertuples(index=False, name=None)
    }
    records = []
    for race in evidence:
        day, rid = race["day"], race["race_id"]
        for ticket in race["tickets"]:
            if ticket["market"] != "win":
                continue
            n = ticket["number"]
            core.REQUIRE(
                not ticket["refunded"], "FACTORIAL_OFFICIAL_REFUND_REQUIRES_FULL_FIELD"
            )
            records.append(
                (
                    day,
                    rid,
                    keys[day, rid, n],
                    n,
                    ticket["price_low"],
                    ticket["market_rank"],
                    ticket["payout"],
                    False,
                )
            )
    out = pd.DataFrame(records, columns=[*KEYS, "quoted", "rank", "paid_yen", "refund"])
    core.REQUIRE(len(out) == len(frame), "FACTORIAL_OFFICIAL_FIELD_DIFFERS")
    return out


def _mask(frame, p, multiplier):
    threshold = np.where(frame["rank"].ge(10), 1.40, 1.20)
    return np.round(p * multiplier, 12) > threshold


def _join(priced, frame, corrected):
    forecast = frame[KEYS + [WIN]].assign(corrected=corrected[:, 0])
    joined = priced.merge(forecast, on=KEYS, how="left", validate="one_to_one")
    core.REQUIRE(joined[WIN].notna().all(), "FACTORIAL_FORECAST_MISSING")
    return joined


def _fixed_calibration(frame, mask, forecast):
    base = frame.loc[mask, ["race_date", "race_id"]].copy()
    base["win_y"] = frame.loc[mask, "paid_yen"].gt(0)
    base["win_p"] = forecast[mask]
    return audit._calibration(base, "win")


def _comparison(frames, temperatures, priced, params=None):
    annual = {}
    for year, frame in sorted(frames.items()):
        base = frame[[WIN, TOP2, TOP3]].to_numpy(float)
        corrected = (
            base if params is None else _correct(frame, temperatures[year], params)
        )
        data = _join(
            priced.loc[priced.race_date.str.startswith(year)], frame, corrected
        )
        fixed = _mask(data, data[WIN].to_numpy(), data.quoted.to_numpy())
        all_layout = core.refine.prev._fast_layout(frame)
        annual[year] = {
            "full_field_races": int(frame.race_id.nunique()),
            "fixed_candidates": _fixed_calibration(
                data, fixed, data.corrected.to_numpy()
            ),
            "full_field": core.refine.prev._scores(corrected, all_layout),
        }
    return annual


def _payout_groups(values):
    return np.digitize(values, [5, 10, 20, 40])


def _fit_payout(frame, spec):
    paid = frame.loc[frame.paid_yen.gt(0) & ~frame.refund].copy()
    core.REQUIRE(len(paid) > 0, "FACTORIAL_PAYOUT_FIT_NO_WINNERS")
    observed = paid.paid_yen.to_numpy(float) / 100 / paid.quoted.to_numpy(float)
    ratio = float(observed.mean())
    bands = {}
    if spec == "odds_band_ratio":
        groups = _payout_groups(paid.quoted)
        for group in np.unique(groups):
            observed_group = observed[groups == group]
            bands[str(group)] = float(
                (observed_group.sum() + 50 * ratio) / (len(observed_group) + 50)
            )
    return {
        "method": spec,
        "global_ratio": ratio,
        "bands": bands,
        "hits_fitted": len(paid),
    }


def _paid_forecast(prices, fit):
    groups = _payout_groups(prices)
    ratio = np.asarray(
        [fit["bands"].get(str(group), fit["global_ratio"]) for group in groups]
    )
    return np.maximum(1.0, prices * ratio)


def _paid_error(frame, estimate):
    winners = (frame.paid_yen.gt(0) & ~frame.refund).to_numpy()
    if not winners.any():
        return None
    actual, pred, original = (
        frame.paid_yen.to_numpy(float)[winners] / 100,
        estimate[winners],
        frame.quoted.to_numpy()[winners],
    )
    return {
        "wins": int(winners.sum()),
        "average_actual": float(actual.mean()),
        "average_estimate": float(pred.mean()),
        "rmse_ratio": float(np.sqrt(np.square((pred - actual) / original).mean())),
        "absolute_error_yen": float(100 * np.abs(pred - actual).mean()),
    }


def _fixed_candidate_paid_errors(frame, estimate):
    quote = frame.quoted.to_numpy()
    chosen = _mask(frame, frame[WIN].to_numpy(), quote)
    fixed = frame.loc[chosen]
    return {
        "fixed_candidates": int(chosen.sum()),
        "quoted": _paid_error(fixed, quote[chosen]),
        "estimated": _paid_error(fixed, estimate[chosen]),
    }


def _roi(frame, mask):
    p = frame.loc[mask]
    n = len(p)
    total = int(p.paid_yen.sum())
    return {
        "races_evaluated": int(frame.race_id.nunique()),
        "races_with_candidate": int(p.race_id.nunique()),
        "tickets": n,
        "hit_tickets": int((p.paid_yen.gt(0) & ~p.refund).sum()),
        "paid_yen": total,
        "net_yen": total - n * 100,
        "roi": total / (n * 100) if n else None,
        "roi_without_top_ticket": (total - int(p.paid_yen.max())) / ((n - 1) * 100)
        if n > 1
        else None,
    }


def _paired_profit(frame, candidate, baseline):
    values = frame[KEYS[:2]].copy()
    net = frame.paid_yen.to_numpy() - 100
    values["delta"] = net * (candidate.astype(int) - baseline.astype(int))
    race = values.groupby(KEYS[:2]).delta.sum()
    day = race.groupby(level=0).agg(["sum", "count"])
    ci = None
    if len(day) >= 10:
        draw = np.random.default_rng(20261130).integers(len(day), size=(4000, len(day)))
        ratios = day["sum"].to_numpy()[draw].sum(axis=1) / day["count"].to_numpy()[
            draw
        ].sum(axis=1)
        ci = np.quantile(ratios, [0.025, 0.975]).tolist()
    return {"net_yen_difference_per_race": float(race.mean()), "day_bootstrap95": ci}


def _evaluate_purchases(frame, estimate):
    quote = frame.quoted.to_numpy()
    baseline = _mask(frame, frame[WIN].to_numpy(), quote)
    out = {}
    for name, (prob_change, paid_change) in FACTORIAL.items():
        p = frame.corrected.to_numpy() if prob_change else frame[WIN].to_numpy()
        d = estimate if paid_change else quote
        mask = _mask(frame, p, d)
        out[name] = {
            **_roi(frame, mask),
            **_paired_profit(frame, mask, baseline),
            "same_tickets_as_current": bool(np.array_equal(mask, baseline)),
        }
    return out


def run(output):
    store = ArtifactStore(output.resolve())
    source = core._sealed(audit.LONG / "report.json", "report_sha")
    path = core.serving.refined_release_path(ROOT)
    release = core._sealed(path, "release_sha")
    active = core.serving.active_release(ROOT, now=dt.datetime.now(dt.UTC))
    core.REQUIRE(
        active and release["release_sha"] == active["release_sha"],
        "FACTORIAL_ACTIVE_RELEASE_CHANGED",
    )
    for name, expected in release["files"].items():
        core.REQUIRE(
            c.file_sha(path.with_name(name)) == expected, "FACTORIAL_MODEL_CHANGED"
        )
    refs = {
        str(p): c.file_sha(p)
        for p in (
            path,
            audit.LONG / "report.json",
            Path(__file__),
            Path(audit.__file__),
            Path(archive.__file__),
        )
    }
    raw = audit._probabilities(path, release, source, refs)
    frames = {str(y): v for y, v in raw.items()}
    temps = _temporal_parameters(path, release, source)
    for year, frame in frames.items():
        identity = _correct(
            frame, temps[year], {"mode": "global", "global_scale": 1.0, "groups": {}}
        )
        core.REQUIRE(
            np.allclose(identity, frame[[WIN, TOP2, TOP3]], atol=2e-12, rtol=0),
            "FACTORIAL_BASELINE_PL_RECONSTRUCTION_CHANGED",
        )
    protocol = c.seal(
        {
            "scope": "10am win, current model rank score; fixed current candidates first, then whole-field reselection",
            "fit_year": FIT,
            "method_choice_year": PICK,
            "archive_check_years": ["2025", "2026"],
            "probability_methods": SPECS,
            "payout_methods": PAYOUT_SPECS,
            "probability_fit_inputs": "full JRDB fields, current PL winning probabilities and field size only",
            "probability_choice": "2024 smallest absolute fixed candidate gap among non-inferior corrections. If none qualify, replay the nearest gap as exploratory.",
            "non_inferiority_margins": GUARDS,
            "payout_choice": "2024 smallest squared actual/quoted ratio error on wins",
            "payout_fit_scope": "conditional actual payout / quoted price on all winners; archives and JRA fitted separately",
            "official_scope": "verified 10am JRA records, pre-existing dates only; latest date held from JRA payout fit",
            "bet_size_yen": 100,
            "interventions": FACTORIAL,
            "prospective": False,
            "inputs": refs,
        },
        "registration_sha",
    )
    store.write_json("registration.json", protocol)
    prices = _price_book(raw, source)
    print(
        f"probability evaluation: {sum(f.race_id.nunique() for f in frames.values())} races, price matched {prices.race_id.nunique()}",
        flush=True,
    )
    base = _comparison(frames, temps, prices)
    probabilities = {name: _fit_probability(frames[FIT], name) for name in SPECS}
    board = {
        name: _comparison(frames, temps, prices, param)
        for name, param in probabilities.items()
    }
    reference = base[PICK]
    ranking = sorted(
        SPECS,
        key=lambda n: abs(board[n][PICK]["fixed_candidates"]["actual_minus_predicted"]),
    )
    eligible = [
        n
        for n in ranking
        if abs(board[n][PICK]["fixed_candidates"]["actual_minus_predicted"])
        < abs(reference["fixed_candidates"]["actual_minus_predicted"])
        and all(
            board[n][PICK]["full_field"][key] <= reference["full_field"][key] + margin
            for key, margin in GUARDS.items()
        )
    ]
    focus = eligible[0] if eligible else ranking[0]
    split = {
        year: prices.loc[prices.race_date.str.startswith(year)].reset_index(drop=True)
        for year in YEARS
    }
    payout_fits = {name: _fit_payout(split[FIT], name) for name in PAYOUT_SPECS}
    price_choice = min(
        PAYOUT_SPECS,
        key=lambda n: _paid_error(
            split[PICK], _paid_forecast(split[PICK].quoted.to_numpy(), payout_fits[n])
        )["rmse_ratio"],
    )
    frozen = {
        "probability": focus,
        "calibration_2024_gate_passed": bool(eligible),
        "probability_parameters": probabilities[focus],
        "payout": price_choice,
        "payout_parameters_archive": payout_fits[price_choice],
    }
    store.write_json("frozen.json", frozen)
    print(
        "fixed probability method",
        focus,
        "2024 screening passed",
        bool(eligible),
        "payout method",
        price_choice,
        flush=True,
    )
    measured = {}
    for year, frame in frames.items():
        corrected = _correct(frame, temps[year], probabilities[focus])
        priced = _join(split[year], frame, corrected)
        inferred = _paid_forecast(priced.quoted.to_numpy(), payout_fits[price_choice])
        measured[year] = {
            "quote_payout_error": _paid_error(priced, priced.quoted.to_numpy()),
            "inferred_payout_error": _paid_error(priced, inferred),
            "fixed_current_candidate_payout_errors": _fixed_candidate_paid_errors(
                priced, inferred
            ),
            "factorial": _evaluate_purchases(priced, inferred),
        }
    live = audit._official_rows(path, release, refs)
    official_price = _official_book(live)
    jf = live["ten_am"].copy().rename(columns={"win_p": WIN})
    corrected = _correct(jf, temps["2026"], probabilities[focus])
    jra = _join(official_price, jf, corrected)
    held_day = jra.race_date.max()
    jra_fit = _fit_payout(jra.loc[jra.race_date.lt(held_day)], price_choice)
    jra_test = jra.loc[jra.race_date.eq(held_day)].reset_index(drop=True)
    inference = _paid_forecast(jra_test.quoted.to_numpy(), jra_fit)
    jra_mask = _mask(jra, jra[WIN].to_numpy(), jra.quoted.to_numpy())
    official = {
        "all_observed_races": int(jra.race_id.nunique()),
        "payout_fit": jra_fit,
        "held_day": held_day,
        "fixed_candidates": {
            "base": _fixed_calibration(jra, jra_mask, jra[WIN].to_numpy()),
            "corrected": _fixed_calibration(jra, jra_mask, jra.corrected.to_numpy()),
        },
        "held_payout_quote_error": _paid_error(jra_test, jra_test.quoted.to_numpy()),
        "held_payout_estimate_error": _paid_error(jra_test, inference),
        "held_fixed_current_candidate_payout_errors": _fixed_candidate_paid_errors(
            jra_test, inference
        ),
        "held_factorial": _evaluate_purchases(jra_test, inference),
    }
    report = c.seal(
        {
            "registration_sha": protocol["registration_sha"],
            "fixed_candidate_baseline": base,
            "four_probability_corrections": board,
            "frozen": frozen,
            "archived_payout_variants": payout_fits,
            "archive": measured,
            "jra_official": official,
            "training_base_models_started": 0,
            "inputs": refs,
        },
        "report_sha",
    )
    print(store.write_json("report.json", report), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    run(cli.parse_args().output)
