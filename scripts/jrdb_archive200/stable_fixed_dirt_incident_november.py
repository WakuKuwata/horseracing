"""Replay the fixed dirt incident coefficients on four excluded November race days."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_distance_release as distance
from . import stable_dirt_release as dirt
from . import stable_dirt_season_release as season
from . import stable_forecast as publisher
from . import stable_trip_incident_increment as increment
from . import stable_trip_incident_older_dirt as previous
from . import stable_turf_identity_release as identity
from . import stable_turf_release as turf
from . import stable_v12_v4_depth_calibration as base

p, c, audit = base.probe, base.common, base.audit
s, morning, historical = publisher.serving, publisher.morning, publisher.long_dataset
KEYS, HEADS, LABELS = p.KEYS, p.HEADS, p.forecast.LABELS
DATES = tuple(date(2026, 11, d) for d in (7, 8, 14, 15))
RULE = previous.RULE_ID
KINDS = {"BAC", "KYI", "UKC", "CHA", "CYB", "SED", "HJC"}


def _originals(pins):
    start, end = min(DATES), max(DATES)
    inventory, qualification = historical._inventory(publisher.ROOT, start, end)
    pins[str(publisher.ROOT / qualification["path"])] = qualification["sha256"]
    refs = {}
    for day in DATES:
        refs[day] = {
            kind: [historical._member(publisher.ROOT, ref, day) for ref in versions]
            for kind, versions in inventory.get(day, {}).items()
        }
        for versions in inventory.get(day, {}).values():
            for ref in versions:
                pins[ref["path"]] = ref["sha256"]
    extra = publisher.candidate_sources.archive_members(
        publisher.ROOT,
        KINDS,
        lambda _: False,
        include=lambda r: (
            r.get("day") in {day.isoformat() for day in DATES} and r["kind"] in KINDS
        ),
    )
    for _, batch in extra:
        for member in batch:
            variants = refs[member.day].setdefault(member.kind, [])
            hashes = {morning.reference(m)["member_sha256"] for m in variants}
            if morning.reference(member)["member_sha256"] not in hashes:
                variants.append(member)
    return refs


def _cards(day, sources):
    raw, related, discrepancy, _ = historical._entries(day, sources)
    c.require(raw and related, "NOVEMBER_DAILY_CARDS")
    cards = pd.DataFrame(raw).merge(
        pd.DataFrame(related), on=KEYS, validate="one_to_one"
    )
    workouts = morning.workout_fields(
        {kind: historical._single(sources, kind) for kind in ("CHA", "CYB")},
        set(cards[["race_id", "horse_number"]].itertuples(index=False, name=None)),
    )
    workout_rows = [
        workouts[race, number]
        for race, number in cards[["race_id", "horse_number"]].itertuples(
            index=False, name=None
        )
    ]
    cards = pd.concat([cards, pd.DataFrame(workout_rows)], axis=1)
    cards = cards.reindex(columns=list(morning.ROW_DTYPES)).astype(morning.ROW_DTYPES)
    sed = historical._single(sources, "SED")
    hjc = historical._single(sources, "HJC")
    c.require(
        sed is not None and hjc is not None and morning.has_formal_details(sed),
        "NOVEMBER_DAILY_TRUTH",
    )
    labels = historical._labels(
        cards, morning.result_rows(sed), historical._payouts(day, hjc), discrepancy
    )
    c.require(
        cards[KEYS].equals(labels[KEYS]),
        "NOVEMBER_DAILY_LABEL_KEYS",
    )
    use = (
        cards.track_code.eq(2)
        & cards.field_size.ge(3)
        & labels.training_eligible
        & labels.place_training_eligible
    )
    c.require(
        use.equals(use.groupby(cards.race_id).transform("all")),
        "NOVEMBER_PARTIAL_DAILY_FIELD",
    )
    usage = {
        "declared_dirt_races": cards.loc[cards.track_code.eq(2), "race_id"].nunique(),
        "excluded_by_reason": labels.loc[cards.track_code.eq(2) & ~use]
        .drop_duplicates("race_id")
        .reason.value_counts()
        .to_dict(),
    }
    return (
        cards.loc[use].reset_index(drop=True),
        labels.loc[use, [*KEYS, *LABELS]].reset_index(drop=True),
        usage,
    )


def _pretrained(pins, now):
    root, weights = publisher.ROOT, base.v12
    manifest = audit._sealed(s.refined_release_path(root), "release_sha", pins)
    parents = {
        name: getattr(s, f"{name}_activation")(root, now=now)
        for name in (
            "turf",
            "surface",
            "distance",
            "season",
            "turf_identity",
            "dirt_draw",
            "dirt_pace",
        )
    }
    c.require(all(parents.values()), "NOVEMBER_PARENT_ROUTE")
    for name in parents:
        parent_path = getattr(s, f"{name}_release_path")(root)
        ref = audit._sealed(parent_path, "release_sha", pins)
        c.require(
            ref["release_sha"] == parents[name]["release_sha"],
            "NOVEMBER_PARENT_RELEASE",
        )
    spec_file = s.refined_release_path(root).with_name("model-inputs.json")
    model_file = spec_file.with_name("model.txt")
    for path in (spec_file, model_file):
        pins[str(path)] = c.file_sha(path)
        c.require(
            pins[str(path)] == manifest["files"][path.name], "NOVEMBER_PARENT_MODEL_SHA"
        )
    spec = c.read(spec_file)
    model = lgb.Booster(model_file=str(model_file))
    parent_release = base._manifest(base.v11, pins)
    fitted, _, ledger, history = base.v11.verify_release(root, parent_release)
    pins[str(ledger)] = c.file_sha(ledger)
    c.require(
        pins[str(ledger)] == parent_release["files"][ledger.name], "NOVEMBER_LEDGER_SHA"
    )
    history_path = s.artifact_root(root) / "release/manifest.json"
    c.require(
        audit._sealed(history_path, "release_sha", pins) == history,
        "NOVEMBER_HISTORY_RELEASE",
    )
    weight = base._manifest(weights, pins)
    weights.verify_release(root, weight)
    return (
        manifest,
        parents,
        spec,
        model,
        fitted,
        pd.read_parquet(ledger),
        history,
        history_path,
        weight,
    )


def _flat_anchor(day, card, loaded):
    manifest, active, spec, model, fitted, ledger, history, history_path, _ = loaded
    source_ready = datetime.fromisoformat(history["archive_ready_at"])
    reference_cutoff = datetime.combine(day, datetime.min.time(), tzinfo=s.JST).replace(
        hour=9
    )
    # An archive ready later can only be used for retrospective replay. This
    # common caller still cuts all measured results at the original D-7 date.
    rows, extension_receipts, _, form = publisher._history_with_form(
        history, history_path, card, day, max(reference_cutoff, source_ready)
    )
    limit = (day - timedelta(days=publisher.ability.LAG)).isoformat()
    c.require(
        form.race_date.le(limit).all() and not extension_receipts,
        "NOVEMBER_RESULT_FEATURE_CUTOFF",
    )
    sizes = publisher.odds.sizes_from_ids(rows.race_id.to_numpy())
    c.require(
        np.array_equal(rows.field_size.to_numpy(), np.repeat(sizes, sizes)),
        "NOVEMBER_FULL_ROSTER",
    )
    root = publisher.ROOT
    anchor = publisher._predict(rows, spec, model, sizes)
    v2 = turf.mix(root, active["turf"], manifest, spec, rows, sizes, anchor)
    projected = []
    v3, _ = dirt.mix(
        root,
        active["surface"],
        active["turf"],
        manifest,
        spec,
        rows,
        form,
        sizes,
        v2,
        day,
        root / "artifacts/jrdb-morning184/runs",
        on_projection=projected.append,
    )
    v4 = distance.mix(
        root, active["distance"], active["surface"], rows, sizes, anchor, v3
    )
    v6 = season.mix(
        root,
        active["season"],
        active["distance"],
        rows,
        sizes,
        anchor,
        v4,
        projected[0],
    )
    v7 = identity.mix(
        root, active["turf_identity"], active["season"], spec, rows, sizes, anchor, v6
    )
    fallbacks = {}
    v8 = base.v11.research.draw.mix(
        root,
        active["dirt_draw"],
        active["turf_identity"],
        rows,
        sizes,
        v7,
        on_fallback=fallbacks.update,
    )
    v9 = base.v11.research.pace.mix(
        root,
        active["dirt_pace"],
        active["dirt_draw"],
        rows,
        sizes,
        v8,
        on_fallback=fallbacks.update,
    )
    for name in ("win_odds", "place_odds", "place_low", "place_high"):
        c.require(name not in rows, "NOVEMBER_ACTUAL_MARKET_INPUT")
    np.testing.assert_array_equal(
        publisher._predict(
            rows.assign(win_odds=1.01, place_odds=999.0), spec, model, sizes
        ),
        anchor,
    )
    return rows, v9, fitted, ledger, fallbacks


def _v12(panel, rows, rated, fitted, fallbacks):
    history = rated.loc[
        rated.race_date.le(
            (
                date.fromisoformat(str(panel.days.min()))
                - timedelta(days=publisher.ability.LAG)
            ).isoformat()
        )
    ]
    raised = base.v11.research._project(rows, history)
    matrix = base.v11.research._design(panel, rows, raised)[0][
        base.v11.RECIPE["family"]
    ]
    v11_candidate = panel._balanced(matrix @ fitted)
    v11 = panel.p + base.v11.RECIPE["share"] * (v11_candidate - panel.p)
    values, failed = base.v12.apply(
        rows, panel.sizes, panel.p, v11, parent_fallback=fallbacks
    )
    c.require(failed.keys() <= set(fallbacks), "NOVEMBER_V12_NEW_FALLBACK")
    panel.check(values)
    return values


def _fixed(pins):
    folder = p.ROOT / "stable-trip-incident-increment-20261202-v1"
    summary = audit._sealed(folder / "report.json", "report_sha", pins)
    choice = audit._sealed(folder / "dirt-selection.json", "selection_sha", pins)
    c.require(
        choice["selection_sha"] == summary["results"]["dirt"]["selection_sha"],
        "NOVEMBER_INCIDENT_EXACT_RULE",
    )
    rule = choice["fixed"][RULE]
    c.require(c.digest(rule) == RULE, "NOVEMBER_INCIDENT_EXACT_KEY")
    flat, _, panels = base._baselines(pins)
    archive, _, _, _ = increment.parent._archived(pins)
    ledger = increment.parent._ledger(archive)
    old = panels["dirt"]["2024"]
    train = increment.scores._subset(old, old.days < increment.parent.SPLIT)
    fit, _ = increment._matrix(
        train, increment.parent._project(train.rows, ledger, 2), None
    )
    family, penalty, mode = (rule[key] for key in ("family", "penalty", "mode"))
    matrix = {
        (family, penalty, mode): increment._fit(train, fit, (family,))[
            family, penalty, mode
        ]
    }
    check = panels["dirt"]["2025"]
    data, gates = increment._matrix(
        check, increment.parent._project(check.rows, ledger, 2), None
    )
    _, validated, _ = next(increment._predict(check, data, gates, {RULE: rule}, matrix))
    outcomes = summary["results"]["dirt"]["periods"]["2025"][RULE]
    score = increment.scores._score(
        check, validated, np.ones(len(check.sizes), bool), detail=True
    )
    for k in p.METRICS:
        np.testing.assert_allclose(
            score["delta"][k], outcomes["delta"][k], rtol=0, atol=1e-12
        )
    np.testing.assert_allclose(
        score["runner_win_brier_delta"],
        outcomes["runner_win_brier_delta"],
        rtol=0,
        atol=1e-12,
    )
    already_used = set().union(*(set(q.rows.race_id) for q in panels["dirt"].values()))
    expanded = increment.parent.comparison.prior.morning.load("dirt", pins)[0]
    already_used.update(expanded.rows.race_id)
    return flat, rule, matrix, ledger, already_used, train, summary


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): c.file_sha(Path(__file__))}
    active, rule, params, history, previous_races, train, original = _fixed(pins)
    sources = _originals(pins)
    loaded = _pretrained(pins, datetime.now(UTC))
    c.require(
        loaded[-1]["release_sha"] == active["release_sha"], "NOVEMBER_V12_RELEASE"
    )
    source_receipts = {
        day.isoformat(): {
            kind: [morning.reference(member) for member in variants]
            for kind, variants in group.items()
        }
        for day, group in sources.items()
    }
    registration = c.seal(
        {
            "fixed_rule": rule,
            "rule_sha": RULE,
            "v12_release_sha": active["release_sha"],
            "old_development_report_sha": original["report_sha"],
            "coefficient_values_recreated_from_h1_2024": next(
                iter(params.values())
            ).tolist(),
            "train_races": len(train.sizes),
            "training_dates": [train.days.min(), train.days.max()],
            "same_day_odds_used": False,
            "source_sha": pins,
            "original_member_receipts": source_receipts,
            "dates": [day.isoformat() for day in DATES],
            "eligibility": "Exclude any race present in the prior candidate training, dev, recent score or expanded morning sets. Require a settled unchanged JRDB card and HJC-confirmed paid-place outcomes.",
            "limits": "Chronological retrospective reconstruction. The archived card files were acquired after the evaluated races, so original morning arrival is unproved. Only dates with formal SED and HJC are scored.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    forecasts, records = [], {}
    for day in DATES:
        sed = historical._single(sources[day], "SED")
        if sed is None or not morning.has_formal_details(sed):
            records[day.isoformat()] = {"status": "FORMAL_SED_UNAVAILABLE", "scored": 0}
            continue
        card, labels, usage = _cards(day, sources[day])
        overlap = set(card.race_id).intersection(previous_races)
        c.require(
            not overlap and train.days.max() < day.isoformat(),
            "NOVEMBER_INVALID_NEW_HOLDOUT",
        )
        aligned, value, slope, book, failures = _flat_anchor(day, card, loaded)
        pd.testing.assert_frame_equal(aligned[KEYS], labels[KEYS], check_dtype=False)
        v9 = base._panel(labels, value)
        current = base._panel(labels, _v12(v9, aligned, book, slope, failures))
        x, gates = increment._matrix(
            current, increment.parent._project(labels, history, 2), None
        )
        _, predictions, applied = next(
            increment._predict(current, x, gates, {RULE: rule}, params)
        )
        row = labels.assign(affected=applied[current.races])
        for name, values in (("v12", current.p), ("candidate", predictions)):
            for j, key in enumerate(HEADS):
                row[f"{name}_{key}"] = values[:, j]
        forecasts.append(row)
        records[day.isoformat()] = usage | {
            "status": "SCORED",
            "sha_by_kind": {
                kind: [
                    morning.reference(member)["member_sha256"] for member in variants
                ]
                for kind, variants in sources[day].items()
            },
            "stable_route_fallbacks": failures,
        }
        print(day.isoformat(), len(v9.sizes), int(applied.sum()), flush=True)
    data = pd.concat(forecasts, ignore_index=True)
    panel = base._panel(data, data[[f"v12_{name}" for name in HEADS]].to_numpy(float))
    probabilities = data[[f"candidate_{name}" for name in HEADS]].to_numpy(float)
    affected = data.affected.iloc[panel.starts].to_numpy(bool)
    masks = {
        "all": np.ones(len(panel.sizes), bool),
        "changed_only": affected,
        "november_07_08": panel.days <= "2026-11-08",
        "november_14_15": panel.days >= "2026-11-14",
        **{day.isoformat(): panel.days == day.isoformat() for day in DATES},
    }
    results = {
        tag: increment.scores._score(panel, probabilities, mask, detail=True)
        | {"races_with_incident_adjustment": int((mask & affected).sum())}
        for tag, mask in masks.items()
        if mask.any()
    }
    export = store.write_parquet("probabilities.parquet", data)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "results": results,
                "records": records,
                "registration_sha": registration["registration_sha"],
                "rule_sha": RULE,
                "v12_release_sha": active["release_sha"],
                "future_eligible_test_races": len(panel.sizes),
                "probabilities_sha": c.file_sha(export),
                "previous_candidate_race_overlap": 0,
                "same_day_odds_used": False,
                "contemporaneous_morning_originals_verified": False,
                "production_changed": False,
                "source_sha": pins,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    print(run(parser.parse_args().output))
