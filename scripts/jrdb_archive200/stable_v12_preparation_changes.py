"""Test JRDB workout changes relative to a horse or training yard's past cards."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v12_expanded_morning as morning
from . import stable_v12_v4_depth_calibration as baseline
from . import stable_v12_v4_joint_scores as scores
from . import stable_v9_dirt_kyi_followup as kyi

p, common, audit = baseline.probe, baseline.common, baseline.audit
KEYS, HEADS = p.KEYS, p.HEADS
SURFACES = ("turf", "dirt")
YEARS = ("2024", "2025", "2026")
ARTIFACT = p.ROOT / "stable-morning-matched-diagnostics-20261202-v2"
FIT_END = "2024-06-30"
EARLIEST = "2021-01-01"
LAG = morning.publisher.ability.LAG
COLUMNS = (
    "kyusha_index",
    "chokyo_index",
    "cyb_workout_index",
    "cyb_finish_index",
    "cha_workout_days_ago",
)
CARD = ("track_code", "trainer_id", "distance")
FAMILIES = ("current_field", "horse_change", "yard_change", "confirmation")
SCOPES = ("all", "prior_preparation")
SHARES = (0.15, 0.35, 0.60)
PENALTY = 0.18
DISTANCE_CUTS = [1401, 1801, 2201]
SCALES = np.array([12.0, 12.0, 12.0, 12.0, 3.0])


def _card(frame):
    result = frame[[*KEYS, *CARD, *COLUMNS]].copy()
    result["stamp"] = pd.to_datetime(result.race_date).dt.normalize()
    result["route"] = np.digitize(
        result.distance.to_numpy(float), DISTANCE_CUTS
    ).astype(int)
    return result


def _reference(current, archive, keys, days):
    """As-of weighted means and support with no contribution from D−6 onward."""
    epoch = pd.Timestamp(EARLIEST)
    prior = archive.dropna(subset=list(keys)).copy()
    reference_stamp = pd.DatetimeIndex(prior.stamp) + pd.Timedelta(days=LAG)
    elapsed = (reference_stamp - epoch).days.to_numpy()
    decay = np.exp2(elapsed / days)
    measurements = prior[list(COLUMNS)].to_numpy(float, na_value=np.nan)
    available = np.isfinite(measurements)
    names = [f"weighted_{i}" for i in range(len(COLUMNS))]
    counts = [f"count_{i}" for i in range(len(COLUMNS))]
    compact = prior[list(keys)].assign(reference_stamp=reference_stamp)
    compact = compact.assign(
        **dict(
            zip(
                names,
                (np.where(available, measurements, 0.0) * decay[:, None]).T,
                strict=True,
            )
        ),
        **dict(zip(counts, (available * decay[:, None]).T, strict=True)),
    )
    columns = [*names, *counts]
    compact = (
        compact.groupby([*keys, "reference_stamp"], sort=False, as_index=False)[columns]
        .sum()
        .sort_values("reference_stamp", kind="stable")
    )
    compact[columns] = compact.groupby(list(keys), sort=False)[columns].cumsum()
    query = current[[*keys, "stamp"]].copy()
    query["query_index"] = np.arange(len(current))
    query = query.dropna(subset=list(keys)).sort_values("stamp", kind="stable")
    for key in keys:
        query[key] = query[key].astype(object)
        compact[key] = compact[key].astype(object)
    merged = pd.merge_asof(
        query,
        compact,
        by=list(keys),
        left_on="stamp",
        right_on="reference_stamp",
        direction="backward",
    )
    matched = merged.reference_stamp.notna()
    common.require(
        (merged.loc[matched, "reference_stamp"] <= merged.loc[matched, "stamp"]).all(),
        "PREPARATION_D7",
    )
    totals = merged[names].to_numpy(float)
    supplies = merged[counts].to_numpy(float)
    average = np.divide(
        totals, supplies, out=np.full_like(totals, np.nan), where=supplies > 0
    )
    freshness = np.exp2(-(merged.stamp - epoch).dt.days.to_numpy() / days)
    strength = np.nan_to_num(supplies * freshness[:, None], nan=0.0)
    idx = merged.query_index.to_numpy(int)
    value = np.full((len(current), len(COLUMNS)), np.nan)
    support = np.zeros_like(value)
    value[idx], support[idx] = average, strength
    return value, support


def _traits(card, history):
    personal, personal_n = _reference(card, history, ("horse_id",), 300.0)
    yard, yard_n = _reference(card, history, ("trainer_id", "track_code"), 200.0)
    route, route_n = _reference(
        card, history, ("trainer_id", "track_code", "route"), 200.0
    )
    current = card[list(COLUMNS)].to_numpy(float, na_value=np.nan)
    yard_valid = np.isfinite(yard)
    route_valid = np.isfinite(route)
    fraction = route_n / (route_n + 8.0)
    yard_level = np.where(
        yard_valid & route_valid,
        yard + fraction * (route - yard),
        np.where(yard_valid, yard, route),
    )
    yard_strength = np.maximum(yard_n, route_n)
    change = np.clip((current - personal) / SCALES, -3.0, 3.0)
    yard_change = np.clip((current - yard_level) / SCALES, -3.0, 3.0)
    change = np.nan_to_num(change) * personal_n / (personal_n + 2.0)
    yard_change = np.nan_to_num(yard_change) * yard_strength / (yard_strength + 10.0)
    return current / SCALES, change, yard_change, personal_n


def _design(panel, traits):
    current, personal, yard, count = traits

    def scale(values):
        matrix = np.asarray(values, dtype=float)
        available = np.isfinite(matrix)
        filled = np.where(available, matrix, 0.0)
        total = np.add.reduceat(filled, panel.starts)
        count = np.add.reduceat(available, panel.starts)
        mean = total / np.maximum(count, 1)
        return np.where(available, matrix - mean[panel.races], 0.0)

    local = scale(current)
    own, group = scale(personal), scale(yard)

    # Consensus measures agreement between changes in the KYI training index
    # and the two CYB indices on the same historical reference.
    def agreement(delta):
        training = delta[:, 1]
        workout = delta[:, 2:4].mean(axis=1)
        return (
            np.sign(training)
            * np.minimum(np.abs(training), np.abs(workout))
            * (training * workout > 0)
        )

    both = scale(
        np.column_stack(
            [
                agreement(personal),
                agreement(yard),
                personal[:, 1] - yard[:, 1],
                personal[:, 2] - yard[:, 2],
            ]
        )
    )
    support = (count[:, 1] >= 1.0) & (count[:, 2] >= 1.0)
    masks = {
        "all": np.ones(len(panel.sizes), bool),
        "prior_preparation": np.add.reduceat(support, panel.starts) / panel.sizes
        >= 0.55,
    }
    design = {
        "current_field": local,
        "horse_change": np.column_stack([local, own]),
        "yard_change": np.column_stack([local, group]),
        "confirmation": np.column_stack([local, own, group, both]),
    }
    return design, masks, int(support.sum())


def _verified(path, expected, pins):
    pins[str(path)] = common.file_sha(path)
    common.require(pins[str(path)] == expected, "PREPARATION_PIN")
    return path


def _inputs(pins):
    active, _, panels = baseline._baselines(pins)
    archive = p.forecast.dirt.t.HISTORY
    cards = pd.read_parquet(
        _verified(archive, pins[str(archive)], pins),
        columns=[*KEYS, *CARD, *COLUMNS[2:]],
        filters=[("race_date", ">=", EARLIEST)],
    )
    manifest = morning.publisher.rank._manifest(kyi.LONG, "jrdb-long-dataset-v1")
    pins[str(kyi.LONG)] = common.file_sha(kyi.LONG)
    common.require(
        set(COLUMNS[:2]) <= set(manifest["comparison_only"]), "PREPARATION_KYI_COLUMNS"
    )
    years = [str(y) for y in range(int(EARLIEST[:4]), 2027)]
    editions = []
    for stamp in years:
        entry = manifest["years"][stamp]["files"]["comparison"]
        path = _verified(kyi.LONG.parent / entry["path"], entry["sha256"], pins)
        edition = pd.read_parquet(path, columns=[*KEYS, *COLUMNS[:2]])
        common.require(
            edition.race_date.str.startswith(stamp).all(), "PREPARATION_KYI_YEAR"
        )
        editions.append(edition)
    hist = cards.merge(
        pd.concat(editions, ignore_index=True).assign(kyi_matched=True),
        on=KEYS,
        how="left",
        validate="one_to_one",
    )
    common.require(hist.kyi_matched.notna().all(), "PREPARATION_ARCHIVED_SOURCE_KEYS")
    history = _card(hist)
    # Workout archive closes on 11/01. Keep identical archive cut for each
    # morning file, supplementing neither revised editions nor later results.
    all_panels = {}
    for surface in SURFACES:
        periods = {}
        for period in YEARS:
            panel = panels[surface][period]
            archived = panel.rows[KEYS].merge(
                history, on=KEYS, how="left", validate="one_to_one"
            )
            common.require(
                archived.track_code.eq(p.SURFACES[surface]).all(), "PREPARATION_SURFACE"
            )
            periods[period] = (panel, *_design(panel, _traits(archived, history)), None)
        panel, authentic, extended, receipts = morning.load(surface, pins)
        common.require(
            history.stamp.max() + pd.Timedelta(days=LAG) <= pd.Timestamp(min(receipts)),
            "PREPARATION_SAVED_CUTOFF",
        )
        authentic = _card(authentic)
        traits = _traits(authentic, history)
        test = _design(panel, traits)
        shock = authentic.assign(
            win_odds=999.0, place_odds=999.0, kijun_odds=1.01, popularity=1
        )
        for left, right in zip(traits, _traits(shock, history), strict=True):
            np.testing.assert_array_equal(left, right)
        periods["morning"] = (panel, *test, extended)
        all_panels[surface] = periods
    return active, all_panels, str(history.stamp.max().date())


def _predict(item, fits, recipes):
    panel, design, masks, _, _ = item
    alternatives = {
        family: panel._balanced(design[family] @ fit) for family, fit in fits.items()
    }
    for key, rule in recipes.items():
        gate = masks[rule["scope"]]
        fitted = alternatives[rule["family"]]
        values = np.where(
            gate[panel.races, None],
            panel.p + rule["share"] * (fitted - panel.p),
            panel.p,
        )
        panel.check(values)
        np.testing.assert_array_equal(
            values[~gate[panel.races]], panel.p[~gate[panel.races]]
        )
        yield key, gate, values


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module)): common.file_sha(Path(module))
        for module in (__file__, baseline.__file__, scores.__file__, morning.__file__)
    }
    active, panels, last_card = _inputs(pins)
    matched_report = audit._sealed(ARTIFACT / "report.json", "report_sha", pins)
    common.require(
        active["release_sha"] == matched_report["flat_release_sha"], "PREPARATION_V12"
    )
    matched = audit._table(
        ARTIFACT / "matched-fields.parquet", matched_report["match_pairs_sha"], pins
    )
    matched = matched.loc[matched.stage.eq("input_coverage")].assign(
        period=lambda t: t.historical_date.str[:4]
    )
    race_ids = {
        k: set(t.historical_race_id) for k, t in matched.groupby(["surface", "period"])
    }
    rules = {
        common.digest(rule): rule
        for rule in (
            dict(family=family, scope=scope, share=share)
            for family, scope, share in product(FAMILIES, SCOPES, SHARES)
        )
    }
    registration = common.seal(
        {
            "release_sha": active["release_sha"],
            "source_sha": pins,
            "rules": rules,
            "same_day_odds_used": False,
            "columns": [*CARD, *COLUMNS],
            "fit_end": FIT_END,
            "selection": "2024 second half, worst relative three-metric loss by family",
            "historical_card_cut": last_card,
            "lag_days": LAG,
            "recency_half_lives": {"horse": 300, "trainer": 200},
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    results = {}
    for surface in SURFACES:
        timeline = panels[surface]
        dev, design, _, _, _ = timeline["2024"]
        train = dev.days <= FIT_END
        fit = scores._subset(dev, train)
        coefficients = {
            name: scores._fit(
                fit, matrix[train[dev.races]], "runner_calibrated", PENALTY
            )
            for name, matrix in design.items()
        }
        board = {
            key: scores._score(dev, prob, gate & ~train)
            for key, gate, prob in _predict(timeline["2024"], coefficients, rules)
            if (gate & ~train).any()
        }
        keys = {
            min(
                (k for k in board if rules[k]["family"] == family),
                key=lambda k: (board[k]["worst_relative"], k),
            )
            for family in FAMILIES
        }
        locked = {k: rules[k] for k in sorted(keys)}
        selection = common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "rules": locked,
                "scores": board,
                "coefficients": {k: v.tolist() for k, v in coefficients.items()},
            },
            "selection_sha",
        )
        store.write_json(f"{surface}-selection.json", selection)
        stages, snapshots = {}, []
        for period in ("2025", "2026", "morning"):
            item = timeline[period]
            panel, _, _, _, extra = item
            full = np.ones(len(panel.sizes), bool)
            cohorts = {period: full}
            if period == "morning":
                cohorts |= {"morning_original": ~extra, "morning_additional": extra}
            else:
                ids = panel.rows.race_id.iloc[panel.starts]
                cohorts[f"{period}_matched"] = ids.isin(
                    race_ids[surface, period]
                ).to_numpy(bool)
                common.require(
                    int(cohorts[f"{period}_matched"].sum())
                    == len(race_ids[surface, period]),
                    "PREPARATION_MATCH_COVERAGE",
                )
            for key, gate, probs in _predict(item, coefficients, locked):
                for label, group in cohorts.items():
                    stages.setdefault(label, {})[key] = {
                        "whole": scores._score(panel, probs, group, detail=True),
                        "scope": scores._score(panel, probs, gate & group, detail=True),
                    }
                if period == "morning":
                    saved = panel.rows[KEYS].assign(
                        candidate=key, applied=gate[panel.races]
                    )
                    for prefix, array in (("base", panel.p), ("candidate", probs)):
                        for i, head in enumerate(HEADS):
                            saved[f"{prefix}_{head}"] = array[:, i]
                    snapshots.append(saved)
        path = store.write_parquet(
            f"{surface}-morning-vectors.parquet",
            pd.concat(snapshots, ignore_index=True),
        )
        passed = [
            key
            for key in locked
            if all(
                row[key]["scope"]["delta"]
                and max(row[key]["scope"]["delta"].values()) < 0
                for row in stages.values()
            )
        ]
        results[surface] = {
            "evaluated": len(rules),
            "frozen": locked,
            "selection_sha": selection["selection_sha"],
            "scores": stages,
            "passes_all_three": passed,
            "morning_horses": len(timeline["morning"][0].p),
            "morning_horses_with_personal_reference": timeline["morning"][3],
            "morning_vectors_sha": common.file_sha(path),
        }
        print(surface, len(rules), len(locked), passed, flush=True)
    path = store.write_json(
        "report.json",
        common.seal(
            {
                "release_sha": active["release_sha"],
                "registration_sha": registration["registration_sha"],
                "source_sha": pins,
                "results": results,
                "same_day_odds_used": False,
                "limits": [
                    "Original morning inputs are receipt-verified; historical training cards are archive reconstructions without original timing proof.",
                    "Morning comparisons do not use newer workout records after the pinned 2026-11-01 archive.",
                ],
            },
            "report_sha",
        ),
    )
    print(path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
