"""Compare frozen hurdle winner veto on fields where the gate actually changed a prediction."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import UTC, date, datetime, time
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import morning_dataset
from . import stable_forecast as forecast
from . import stable_obstacle_v4_pair_confirmations as pair

prior, hierarchy, risk = pair.previous, pair.hierarchy, pair.risk
source, common, keys = pair.source, pair.common, pair.KEYS
ROOT = pair.ref.ROOT
STUDY = ROOT / "stable-obstacle-v4-pair-confirmations-20261202-v1"
VETO = "dual_veto"
SUPPORT = pair.SUPPORT
METRICS = (*hierarchy.METRICS, "runner_win_brier")
CHANGED = 1e-12
VETO_MASS_EXPOSURE = 0.0005
DEBUT_SHARE = 0.25


def _bootstrap(days, numerator, denominator):
    if len(np.unique(days)) < 2:
        return None
    _, ids = np.unique(days, return_inverse=True)
    sums = np.bincount(ids, weights=numerator)
    counts = np.bincount(ids, weights=denominator)
    draws = np.random.default_rng(20261202).integers(len(sums), size=(8000, len(sums)))
    valid = counts[draws].sum(axis=1) > 0
    sample = sums[draws[valid]].sum(axis=1) / counts[draws[valid]].sum(axis=1)
    return np.quantile(sample, (0.025, 0.975)).tolist() if len(sample) else None


def _observed(panel, forecast_values):
    events = pair.ref.probe.accuracy._events(panel.rows, forecast_values, panel.labels)
    win_brier = (forecast_values[:, 0] - panel.rows.win.to_numpy(float)) ** 2
    return {
        **{m: events[m] for m in hierarchy.METRICS},
        "runner_win_brier": (
            np.add.reduceat(win_brier, panel.starts),
            panel.sizes,
        ),
    }


def _score(frame, mask):
    cohort = frame.loc[mask]
    if not len(cohort):
        return {"races": 0, "days": 0, "comparisons": {}}
    days = cohort.race_date.to_numpy()
    records = {}
    for left, right in ((VETO, "v4"), (SUPPORT, "v4"), (VETO, SUPPORT)):
        result = {}
        for metric in METRICS:
            numerator = cohort[f"{left}_{metric}"].to_numpy(float)
            reference = cohort[f"{right}_{metric}"].to_numpy(float)
            count = cohort[f"{metric}_denominator"].to_numpy(float)
            if count.sum() <= 0:
                continue
            paired = numerator - reference
            result[metric] = {
                "candidate": float(numerator.sum() / count.sum()),
                "reference": float(reference.sum() / count.sum()),
                "delta": float(paired.sum() / count.sum()),
                "paired_day95": _bootstrap(days, paired, count),
            }
        records[f"{left}_vs_{right}"] = result
    return {
        "races": len(cohort),
        "days": len(np.unique(days)),
        "runners": int(cohort.field_size.sum()),
        "median_shifted_win_mass": float(cohort.veto_shift_win_mass.median()),
        "comparisons": records,
    }


def _frame(period, state, evidence, recipe):
    panel, guard, _ = period
    support = prior._predictions(period, state)[SUPPORT]
    veto, counts = pair._apply(panel, guard, support, evidence, recipe)
    independent = np.abs(veto[:, 0] - support[:, 0])
    changed = np.maximum.reduceat(independent, panel.starts) > CHANGED
    assert int(changed.sum()) == counts["changed_fields"]
    np.testing.assert_array_equal(veto[:, 1:], support[:, 1:])
    # The total probability mass shifted is half the L1 difference.
    mass = np.add.reduceat(independent, panel.starts) / 2.0
    history = panel.rows.jump_starts.fillna(0).to_numpy(float)
    empty = np.add.reduceat(history == 0, panel.starts) / panel.sizes
    frame = (
        panel.rows.iloc[panel.starts][keys[:2]]
        .reset_index(drop=True)
        .assign(
            field_size=panel.sizes,
            veto_changed=changed,
            veto_shift_win_mass=mass,
            debut_share=empty,
            available_for_veto=guard[panel.starts],
            month=panel.rows.race_date.iloc[panel.starts].str[5:7].to_numpy(),
        )
    )
    all_events = {
        tag: _observed(panel, probability)
        for tag, probability in (("v4", panel.p), (SUPPORT, support), (VETO, veto))
    }
    for name in METRICS:
        denom = all_events["v4"][name][1]
        frame[f"{name}_denominator"] = denom
        for tag, events in all_events.items():
            numerator, same = events[name]
            np.testing.assert_array_equal(denom, same)
            frame[f"{tag}_{name}"] = numerator
    return frame, counts, (support, veto)


def _scopes(frame):
    changed = frame.veto_changed.to_numpy(bool)
    exposure = frame.veto_shift_win_mass.to_numpy(float)
    debut = frame.debut_share.to_numpy(float)
    late = frame.month.isin(("10", "11", "12")).to_numpy(bool)
    return {
        "all_fields": np.ones(len(changed), bool),
        "changed": changed,
        "unchanged": ~changed,
        "changed_shift_under_0_0005": changed & (exposure < VETO_MASS_EXPOSURE),
        "changed_shift_at_least_0_0005": changed & (exposure >= VETO_MASS_EXPOSURE),
        "changed_debut_share_under_25pct": changed & (debut < DEBUT_SHARE),
        "changed_debut_share_at_least_25pct": changed & (debut >= DEBUT_SHARE),
        "changed_oct_through_dec": changed & late,
        "changed_jan_through_sep": changed & ~late,
    }


def _compare_signed(scoped, signed, counts):
    whole = scoped["all_fields"]["comparisons"]
    for left, right in ((VETO, "v4"), (SUPPORT, "v4"), (VETO, SUPPORT)):
        signed_stats = signed[left][right]
        expected = {
            **signed_stats["delta"],
            "runner_win_brier": signed_stats["runner_win_brier_delta"],
        }
        for metric, actual in whole[f"{left}_vs_{right}"].items():
            assert abs(actual["delta"] - expected[metric]) <= 1e-12
    assert counts == signed[VETO]["counts"]


def _inventory(known):
    """List signed daily members available before 09:00 JST on subsequent days."""
    latest_known = max(date.fromisoformat(day) for day in known)
    result = defaultdict(dict)
    authority = forecast.candidate_sources
    # Pre-filter metadata to avoid opening archived packs from unrelated dates.
    # The collector then validates the seals, timestamps and bytes of every retained member.
    targets = set()
    for collector in authority._collector_roots(forecast.ROOT, historical=True):
        for path in collector.rglob("member-*.json"):
            if path.parent.name != "receipts":
                continue
            info = common.read(path)
            if (
                info.get("requested_variant") == "daily"
                and info.get("kind") in forecast.KINDS
                and str(info.get("filename_date") or "") > latest_known.isoformat()
            ):
                targets.add(info["member_receipt_id"])
    examined = set()
    for member in authority.morning_members(
        forecast.ROOT, forecast.KINDS, lambda i: i not in targets, historical=True
    ):
        if member.variant != "morning" or member.day <= latest_known:
            continue
        examined.add(member.day.isoformat())
        cutoff = datetime.combine(member.day, time(9), tzinfo=morning_dataset.JST)
        if morning_dataset.available(member) <= min(cutoff, datetime.now(UTC)):
            leaf = result[member.day.isoformat()]
            current = leaf.get(member.kind)
            ref = morning_dataset.reference(member)
            if current is None or ref["available_at"] > current["available_at"]:
                leaf[member.kind] = ref
    complete = sorted(
        stamp for stamp, fields in result.items() if forecast.KINDS <= fields.keys()
    )
    return {
        "as_of_utc": datetime.now(UTC).isoformat(),
        "latest_existing_scored_capture": latest_known.isoformat(),
        "required_members": sorted(forecast.KINDS),
        "complete_newer_0900_original_days": complete,
        "newer_verified_daily_dates": sorted(examined),
        "newer_members_available_by_0900": dict(sorted(result.items())),
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path)): common.file_sha(Path(path))
        for path in (__file__, pair.__file__, prior.__file__, hierarchy.__file__)
    }
    report = source._read(STUDY / "report.json", "report_sha", pins)
    selection = source._read(STUDY / "selection.json", "selection_sha", pins)
    old = source._read(STUDY / "older-diagnostic.json", "report_sha", pins)
    assert report["selection_sha"] == selection["selection_sha"] == old["selection_sha"]
    assert report["older_diagnostic_sha"] == pins[str(STUDY / "older-diagnostic.json")]
    assert report["same_day_odds_used"] is False and old["same_day_odds_used"] is False
    recipe = tuple(selection["fixed"][VETO])
    assert recipe == pair.RULES[VETO]
    anchor, _, periods, receipts, frozen = prior._active(pins)
    assert anchor["release_sha"] == report["v4_release_sha"] == old["v4_release_sha"]
    first = source._read(pair.STUDY / "report.json", "report_sha", pins)
    frozen_support = source._read(pair.STUDY / "selection.json", "selection_sha", pins)
    assert first["report_sha"] == report["reference_report_sha"]
    assert first["selection_sha"] == frozen_support["selection_sha"]
    state = (
        {SUPPORT: np.array(frozen_support["coefficients"][SUPPORT])},
        frozen_support["support"],
        frozen,
    )
    _, _, published, base, dataset, evidence, coef, history, rows = (
        hierarchy.reminders._signed_prior(pins)
    )
    inventory = _inventory(periods["morning"][0].days)
    registration = common.seal(
        {
            "selection_sha": selection["selection_sha"],
            "parent_report_sha": report["report_sha"],
            "v4_release_sha": anchor["release_sha"],
            "veto_recipe": recipe,
            "change_threshold": CHANGED,
            "large_shift_threshold": VETO_MASS_EXPOSURE,
            "debut_share_threshold": DEBUT_SHARE,
            "later_months": [10, 11, 12],
            "same_day_odds_used": False,
            "older_fit_years": list(hierarchy.vintages.TRAIN),
            "source_sha": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    book = pair.EvidenceBook(history, pd.Index(rows.horse_id.unique()))
    tables, results = {}, {}
    for name in (*map(str, risk.CHECK), "recent_pooled", "morning"):
        period = periods[name]
        panel = period[0]
        ev = (
            pair._saved_evidence(panel, history, dataset, receipts)
            if name == "morning"
            else book.project(panel.rows)
        )
        frame, counts, predictions = _frame(period, state, ev, recipe)
        tables[name] = frame
        results[name] = {k: _score(frame, take) for k, take in _scopes(frame).items()}
        _compare_signed(results[name], report["results"][name], counts)
        if name == "morning":
            official = source._parquet(
                STUDY / "morning-predictions.parquet",
                report["morning_predictions_sha"],
                pins,
            )
            pd.testing.assert_frame_equal(
                panel.rows[keys], official[keys], check_exact=True
            )
            for tag, forecast_values in (
                ("v4", panel.p),
                (SUPPORT, predictions[0]),
                (VETO, predictions[1]),
            ):
                np.testing.assert_allclose(
                    forecast_values,
                    official[[f"{tag}_{h}" for h in pair.HEADS]],
                    rtol=0,
                    atol=1e-12,
                )
    learning = hierarchy.reminders.older._older_training(
        rows, history, coef[3], base, evidence, pins
    )
    earlier_state = prior._fit(
        learning, (SUPPORT,), hierarchy._fit(learning, (prior.FROZEN,))
    )
    panels, clock = hierarchy.vintages._base_vintages(
        rows, history, coef, base, evidence, published, pins
    )
    assert clock == old["cutoff_ledger"]
    ledger = risk._ledger(history, pd.Index(rows.horse_id.unique()))
    prior_periods = {
        str(y): (panel, guard, risk._form(ledger, panel.rows))
        for y, (panel, guard) in panels.items()
    }
    for name, years in (
        ("older_pooled", hierarchy.vintages.EARLY),
        ("middle_pooled", hierarchy.vintages.MIDDLE),
    ):
        prior_periods[name] = hierarchy._combine([prior_periods[str(y)] for y in years])
    for name, period in prior_periods.items():
        frame, counts, _ = _frame(
            period, earlier_state, book.project(period[0].rows), recipe
        )
        tables[name] = frame
        results[name] = {k: _score(frame, take) for k, take in _scopes(frame).items()}
        _compare_signed(results[name], old["results"][name], counts)
    concatenated = pd.concat(
        [frame.assign(period=name) for name, frame in tables.items()], ignore_index=True
    )
    metric_artifact = store.write_parquet("field-losses.parquet", concatenated)
    out = store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "v4_release_sha": anchor["release_sha"],
                "selected_rule_preserved": VETO,
                "selection_sha": selection["selection_sha"],
                "same_day_odds_used": False,
                "prior_whole_pool_metrics_reproduced_to": 1e-12,
                "matching_saved_probabilities_reproduced_to": 1e-12,
                "field_losses_sha": common.file_sha(metric_artifact),
                "new_capture_inventory": inventory,
                "results": results,
                "source_sha": pins,
                "limitations": [
                    "Conditional study on fields changed by the frozen model. No strata were used for fit or selection.",
                    "Older eras are chronological recipe refits. Whole race dates were resampled.",
                ],
            },
            "report_sha",
        ),
    )
    print(out, flush=True)
    for name, scored in results.items():
        changed = scored["changed"]
        metrics = changed["comparisons"].get(f"{VETO}_vs_{SUPPORT}", {})
        print(name, changed["races"], {k: v["delta"] for k, v in metrics.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    run(cli.parse_args().output)
