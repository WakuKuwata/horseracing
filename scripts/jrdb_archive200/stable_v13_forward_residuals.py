"""Test odds-free forecast feedback and release-layer diagnostics on v13 vintages."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v12_v4_joint_scores as scores

p, c = scores.p, scores.c
KEYS, HEADS, METRICS = p.KEYS, p.HEADS, p.METRICS
LABELS = p.forecast.LABELS
ROOT = p.ROOT
RECEIPT = serving.artifact_root(c.ROOT) / (
    "deployment/recent-teacher-20261202-v1/receipt.json"
)
TURF = ROOT / "stable-turf-matchup-recent-forward-20261202-v2"
DIRT = ROOT / "stable-v13-dirt-vintage-vectors-20261202-v1"
LAG = 7
SPLIT = "2022-07-01"
FAMILIES = (
    "past_surprise",
    "recent_versus_career",
    "repeated_surprise",
    "venue_specific_surprise",
    "other_surface_surprise",
    "surface_switch_consistency",
    "release_shift_by_strength",
    "release_shift_by_race",
    "release_shift_and_past_surprise",
    "all_evidence",
)
PENALTIES = (0.025, 0.12)
SHARES = (0.20, 0.50, 0.80)
FIXED_WEIGHTS = (0.0, 0.50, 1.50, 2.00)
ADAPTIVE_WEIGHTS = (0.35, 0.70, 1.30, 1.65)
GATES = ("aligned_rank_depths", "near_place_boundary", "large_field_revision")
SURFACES = ("turf", "dirt")


def _sealed(path, pins):
    pins[str(path)] = c.file_sha(path)
    return c.sealed(
        c.read(path),
        "receipt_sha"
        if path == RECEIPT
        else ("release_sha" if path.name == "manifest.json" else "report_sha"),
    )


def _table(path, checksum, pins):
    c.require(c.file_sha(path) == checksum, "V13_RESIDUAL_VECTOR_HASH")
    pins[str(path)] = checksum
    return pd.read_parquet(path)


def _inputs(pins):
    receipt = _sealed(RECEIPT, pins)
    version = receipt["scheduled"]["flat"]
    active = serving.release_for(
        c.ROOT, date.fromisoformat(receipt["effective_date"]), now=datetime.now(UTC)
    )
    c.require(
        active == version
        and active["model_version"] == serving.FLAT_RECENT_TEACHER_MODEL
        and receipt["including_same_day_odds_as_probability_input"] is False,
        "V13_RESIDUAL_ACTIVE_BASE",
    )
    directory = serving.flat_recent_teacher_release_path(c.ROOT).parent
    manifest = _sealed(directory / "manifest.json", pins)
    name = "morning-predictions.parquet"
    c.require(
        manifest["release_sha"] == active["release_sha"]
        and manifest["target_market_prices_used"] is False
        and manifest["history_lag_days"] == LAG,
        "V13_RESIDUAL_RELEASE_SOURCE",
    )
    morning = _table(directory / name, manifest["files"][name], pins).rename(
        columns={f"v12_{head}": f"baseline_{head}" for head in HEADS}
    )
    turf_report = _sealed(TURF / "report.json", pins)
    dirt_report = _sealed(DIRT / "report.json", pins)
    c.require(
        turf_report["flat_release_sha"] == active["dirt_opponent_weight_release_sha"]
        and turf_report["rule_sha"] == manifest["rules"]["turf"]
        and turf_report["same_day_odds_used"] is False
        and dirt_report["release_sha"] == active["release_sha"],
        "V13_RESIDUAL_VINTAGE_SOURCE",
    )
    output = {}
    for surface, root, report, files in (
        ("turf", TURF, turf_report, "annual_training"),
        ("dirt", DIRT, dirt_report, "annual_training"),
    ):
        chronology = report[files]
        c.require(
            set(chronology) == set(map(str, range(2022, 2027))),
            "V13_RESIDUAL_VINTAGE_YEARS",
        )
        archived = _table(
            root / "predictions.parquet",
            report["output_file_sha"]["predictions.parquet"],
            pins,
        )
        saved = morning.loc[morning.surface.eq(surface)].copy()
        c.require(
            not set(archived.race_id) & set(saved.race_id), "V13_RESIDUAL_EVAL_OVERLAP"
        )
        output[surface] = archived, saved
    return active, output


def _parts(frame):
    columns = [
        *KEYS,
        *LABELS,
        *(f"{prefix}_{h}" for prefix in ("baseline", "candidate") for h in HEADS),
    ]
    rows = frame[columns].sort_values([*KEYS[:2], "horse_number"], kind="stable")
    panel = p.Panel(rows.assign(**{h: rows[f"candidate_{h}"] for h in HEADS}))
    previous = panel.rows[[f"baseline_{h}" for h in HEADS]].to_numpy(float)
    panel.check(previous)
    return panel, previous


def _ordinal(dates):
    return np.asarray(dates, dtype="datetime64[D]").astype(np.int64)


def _center(panel, x):
    return (
        x
        - (np.add.reduceat(x, panel.starts, axis=0) / panel.sizes[:, None])[panel.races]
    )


def _past(panel, earlier, *, limit):
    # Match only the last eight starts strictly before the race's D-7 boundary.
    historical = earlier.loc[earlier.race_date.le(limit)]
    query = panel.rows
    identities = pd.concat([historical.horse_id, query.horse_id], ignore_index=True)
    codes, _ = pd.factorize(identities, sort=True)
    old_code, new_code = np.split(codes, [len(historical)])
    old_day, new_day = _ordinal(historical.race_date), _ordinal(query.race_date)
    # Days use fewer than six decimal digits. The horse key occupies the upper digits.
    stride = 1_000_000
    c.require(
        (codes >= 0).all() and (old_day >= 0).all() and (new_day < stride).all(),
        "V13_HISTORY_KEYS",
    )
    keys = old_code * stride + old_day
    order = np.argsort(keys, kind="stable")
    old = keys[order]
    if not len(old):
        zero = np.zeros_like(panel.p)
        return {k: zero for k in ("avg", "trend", "repeat", "venue", "first", "last")}
    cutoff = new_code * stride + new_day - LAG
    right = np.searchsorted(old, cutoff, side="left")
    offset = right[:, None] - np.arange(1, 9)
    indices = order[np.maximum(offset, 0)]
    elapsed = new_day[:, None] - old_day[indices]
    keep = (offset >= 0) & (old_code[indices] == new_code[:, None]) & (elapsed <= 540)
    c.require(np.all(elapsed[keep] > LAG), "V13_RESIDUAL_FUTURE_LABEL")
    occurred = historical[["win", "top2", "top3"]].to_numpy(float)
    expected = historical[[f"candidate_{h}" for h in HEADS]].to_numpy(float)
    error = (occurred - expected)[indices]
    # Race identifiers encode the venue in their fifth and sixth positions.
    same_venue = (
        query.race_id.str[4:6].to_numpy()[:, None]
        == historical.race_id.str[4:6].to_numpy()[indices]
    )
    weights = np.where(keep, np.exp(-elapsed.clip(0, 540) / 180), 0.0)

    def average(w):
        return (w[:, :, None] * error).sum(axis=1) / (2 + w.sum(axis=1, keepdims=True))

    recent = average(weights * (np.arange(8) < 2))
    back = average(weights * (np.arange(8) >= 2))
    first, second = error[:, 0], error[:, 1]
    repeated = (np.sign(first) == np.sign(second)) & keep[:, :2].all(axis=1)[:, None]
    return {
        "avg": average(weights),
        "trend": recent - back,
        "repeat": np.where(
            repeated, np.sign(first) * np.minimum(abs(first), abs(second)), 0.0
        ),
        "venue": average(weights * same_venue) - average(weights * ~same_venue),
        "first": np.where(keep[:, :1], first, 0.0),
        "last": recent,
    }


def _design(panel, previous, same, other):
    field_size = panel.sizes[panel.races]
    strength = field_size[:, None] * panel.p
    displacement = field_size[:, None] * (panel.p - previous)
    total_shift = np.add.reduceat(
        np.abs(displacement).sum(axis=1) / field_size, panel.starts
    )
    concordance = (displacement[:, :1] * displacement[:, 1:] >= 0).mean(axis=1)
    average_alignment = np.add.reduceat(
        concordance * np.abs(displacement[:, 0]), panel.starts
    ) / np.maximum(np.add.reduceat(np.abs(displacement[:, 0]), panel.starts), 1e-12)
    ranked = np.lexsort((panel.rows.horse_number, -panel.p[:, 0], panel.races))
    rank = np.empty(len(ranked), dtype=int)
    rank[ranked] = np.arange(len(ranked)) - panel.starts[panel.races]
    boundary = np.maximum(0.0, 1.0 - np.abs(rank - 2) / 3)
    boundary_shift = np.add.reduceat(boundary * abs(displacement[:, 0]), panel.starts)
    shift_weight = np.add.reduceat(abs(displacement[:, 0]), panel.starts)
    shift_on_boundary = boundary_shift / np.maximum(1e-12, shift_weight)
    strength_shift = np.column_stack(
        (
            displacement,
            displacement * np.tanh(strength - 1),
            displacement * boundary[:, None],
        )
    )
    race_shift = np.column_stack(
        (
            displacement * average_alignment[panel.races, None],
            displacement * np.tanh(total_shift[panel.races, None] * 8),
            displacement * (1 - shift_on_boundary[panel.races, None]),
        )
    )
    historical_agreement = np.column_stack((same["avg"], displacement * same["last"]))
    combined = np.column_stack(
        (same["avg"], same["trend"], other["avg"], strength_shift, race_shift)
    )
    families = dict(
        zip(
            FAMILIES,
            (
                same["avg"],
                same["trend"],
                same["repeat"],
                same["venue"],
                other["avg"],
                np.column_stack(
                    (same["last"], other["last"], same["avg"] * other["avg"])
                ),
                strength_shift,
                race_shift,
                historical_agreement,
                combined,
            ),
            strict=True,
        )
    )
    gates = dict(
        zip(
            GATES,
            (
                average_alignment >= 0.80,
                shift_on_boundary >= 0.55,
                total_shift >= 0.05,
            ),
            strict=True,
        )
    )
    return {k: _center(panel, v) for k, v in families.items()}, gates


def _rules():
    rules = [
        dict(family=family, penalty=penalty, share=share)
        for family, penalty, share in product(FAMILIES, PENALTIES, SHARES)
    ]
    rules += [
        dict(family="release_weight", weight=w, gate="all") for w in FIXED_WEIGHTS
    ]
    rules += [
        dict(family=f"release_weight_{gate}", weight=w, gate=gate)
        for gate, w in product(GATES, ADAPTIVE_WEIGHTS)
    ]
    return {c.digest(rule)[:16]: rule for rule in rules}


def _slice(panel, previous, mask):
    rows = mask[panel.races]
    return scores._subset(panel, mask), previous[rows]


def _features(panel, previous, histories, limit):
    return _design(panel, previous, *(_past(panel, h, limit=limit) for h in histories))


def _fit(panel, features, rules):
    parameters = {(r["family"], r["penalty"]) for r in rules.values() if "penalty" in r}
    return {
        (family, penalty): scores._fit(
            panel, features[family], "runner_calibrated", penalty
        )
        for family, penalty in sorted(parameters)
    }


def _forecast(panel, previous, design, gates, rules, fit):
    cached = {}
    for key, rule in rules.items():
        family = rule["family"]
        if "penalty" in rule:
            concept = (family, rule["penalty"])
            if concept not in cached:
                cached[concept] = (
                    panel._balanced(design[family] @ fit[concept]) - panel.p
                )
            values = panel.p + rule["share"] * cached[concept]
        else:
            gate = rule["gate"]
            applies = True if gate == "all" else gates[gate][panel.races, None]
            values = panel.p + applies * (rule["weight"] - 1) * (panel.p - previous)
            # Extrapolation is accepted only for complete mathematically coherent fields.
            bad = np.logical_or.reduceat(
                (values.min(axis=1) < 0)
                | (values.max(axis=1) > 1)
                | (np.diff(values, axis=1).min(axis=1) < 0),
                panel.starts,
            )
            values[bad[panel.races]] = panel.p[bad[panel.races]]
        panel.check(values)
        yield key, values


def _vector_scores(panel, values):
    revised = p.accuracy._events(panel.rows, values, panel.labels)
    return revised


def _summary(events, keys):
    base, revised, dates = zip(*(events[key] for key in keys), strict=True)
    pooled = [
        {
            m: tuple(np.concatenate([x[m][i] for x in entries]) for i in range(2))
            for m in p.accuracy.METRICS
        }
        for entries in (base, revised)
    ]
    days = np.concatenate(dates)
    prior, later = map(p.accuracy._summarize, pooled)
    delta = {m: later[m] - prior[m] for m in METRICS}
    bounds = p.accuracy._day_bounds(pooled[1], pooled[0], days)
    return {
        "races": len(days),
        "days": len(np.unique(days)),
        "reference": prior,
        "candidate": later,
        "delta": delta,
        "all_three_improved": all(v < 0 for v in delta.values()),
        "paired_day95": {m: bounds[m] for m in METRICS},
        "leave_one_day_all_three": sum(
            all(
                (pooled[1][m][0] - pooled[0][m][0])[days != day].sum() < 0
                for m in METRICS
            )
            for day in np.unique(days)
        ),
    }


def _record(panel, previous, design, gates, rules, fit):
    need = np.ones(len(panel.sizes), dtype=bool)
    out, events = {}, {}
    for key, values in _forecast(panel, previous, design, gates, rules, fit):
        scored = scores._score(panel, values, need)
        scored["changed"] = int(
            np.logical_or.reduceat(
                np.any(np.abs(values - panel.p) > 1e-12, axis=1), panel.starts
            ).sum()
        )
        out[key] = scored
        events[key] = (panel.base, _vector_scores(panel, values), panel.days)
    return out, events


def _run_surface(surface, all_frames, store, rules):
    archived, saved = all_frames[surface]
    other = "dirt" if surface == "turf" else "turf"
    histories = (archived, all_frames[other][0])
    panel, previous = _parts(archived)
    q, past = _parts(saved)
    train, train_previous = _slice(panel, previous, panel.days < SPLIT)
    dev, dev_previous = _slice(
        panel, previous, (panel.days >= SPLIT) & (panel.days < "2023")
    )
    design, _ = _features(train, train_previous, histories, "2022-12-31")
    fit = _fit(train, design, rules)
    design, gates = _features(dev, dev_previous, histories, "2022-12-31")
    development, _ = _record(dev, dev_previous, design, gates, rules, fit)
    locked = {
        min(
            (key for key, r in rules.items() if r["family"] == family),
            key=lambda key: (development[key]["worst_relative"], key),
        )
        for family in sorted({r["family"] for r in rules.values()})
    }
    selection = c.seal(
        {
            "selection_period": "2022 H2",
            "fit_period": "2022 H1",
            "rules_frozen": sorted(locked),
            "development": development,
        },
        "selection_sha",
    )
    store.write_json(f"{surface}-selection.json", selection)
    print(surface, "2022 selection", len(locked), flush=True)
    results, collected, fit_periods, forecasts = {}, {}, {}, []
    for year in ("2023", "2024", "2025", "2026", "morning"):
        until = "2025-12-31" if year == "morning" else f"{int(year) - 1}-12-31"
        source, source_previous = _slice(panel, previous, panel.days <= until)
        c.require(
            len(source.days) and source.days.max() <= until, "V13_RESIDUAL_FIT_DATE"
        )
        if year == "morning":
            target, old = q, past
            # Use only result history ending in the prior calendar year in the saved-morning replay.
            history_limit = until
        else:
            target, old = _slice(
                panel, previous, np.char.startswith(panel.days.astype(str), year)
            )
            history_limit = f"{year}-12-31"
        c.require(source.days.max() < target.days.min(), "V13_RESIDUAL_EVAL_DATE")
        x, _ = _features(source, source_previous, histories, until)
        fit = _fit(source, x, rules)
        x, gates = _features(target, old, histories, history_limit)
        if year == "morning":
            corrupted = saved.assign(
                win_odds=1.01,
                place_odds=987.0,
                odds10_win=99.0,
                japan_racing_win_odds=321.0,
                market_rank=1,
            )
            shadow, shadow_old = _parts(corrupted)
            shadow_x, shadow_gates = _features(
                shadow, shadow_old, histories, history_limit
            )
            for (_, actual), (_, changed) in zip(
                _forecast(target, old, x, gates, rules, fit),
                _forecast(shadow, shadow_old, shadow_x, shadow_gates, rules, fit),
                strict=True,
            ):
                np.testing.assert_array_equal(actual, changed)
        results[year], collected[year] = _record(target, old, x, gates, rules, fit)
        keep = {key: rules[key] for key in sorted(locked)}
        frame = target.rows[[*KEYS, *LABELS, *HEADS]].assign(cohort=year).copy()
        for key, values in _forecast(target, old, x, gates, keep, fit):
            for index, head in enumerate(HEADS):
                frame[f"{key}_{head}"] = values[:, index]
        forecasts.append(frame)
        fit_periods[year] = dict(
            fit_first=str(source.days.min()),
            fit_last=str(source.days.max()),
            fit_races=len(source.days),
            evaluation_first=str(target.days.min()),
            evaluation_last=str(target.days.max()),
            history_limit=history_limit,
        )
        print(surface, year, len(target.days), flush=True)

    table = {}
    for key in rules:
        event = {year: c[key] for year, c in collected.items()}
        main = _summary(event, ("2023", "2024"))
        morning = _summary(event, ("morning",))
        table[key] = dict(
            teacher=main,
            morning=morning,
            per_year={
                year: results[year][key] for year in ("2023", "2024", "2025", "2026")
            },
            morning_changed=results["morning"][key]["changed"],
            frozen_before_eval=key in locked,
        )
    passed = [
        key
        for key, r in table.items()
        if r["teacher"]["all_three_improved"] and r["morning"]["all_three_improved"]
    ]
    name = f"{surface}-frozen-predictions.parquet"
    vector_sha = c.file_sha(
        store.write_parquet(name, pd.concat(forecasts, ignore_index=True))
    )
    return dict(
        results=table,
        fit_periods=fit_periods,
        selection_sha=selection["selection_sha"],
        settings_frozen_before_eval=len(locked),
        passing=passed,
        frozen_passing=[key for key in passed if key in locked],
        verified_saved_morning_odds_invariant=True,
        forecast_sha={name: vector_sha},
    )


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path)): c.file_sha(Path(path))
        for path in (__file__, scores.__file__, p.__file__)
    }
    active, frames = _inputs(pins)
    rules = _rules()
    registration = c.seal(
        {
            "release_sha": active["release_sha"],
            "model": active["model_version"],
            "inputs": pins,
            "rules": rules,
            "same_day_odds_used": False,
            "historical_footing": "v13 recipes with prior-year coefficients on archived JRDB vintages",
            "morning_footing": "exact v13 release vectors verified against saved eligible morning fields",
            "scheme": "2022 H1 fit/H2 select one per family; 2023/24 teacher test; 2025/26 diagnostics; "
            "each assessment refits on prior calendar years only; freeze saved history through 2025",
            "criteria": "lower winner NLL, top2 Brier and official paid-place Brier in pooled teacher and "
            "saved morning; only preselected rules are confirmatory",
            "causality": "past forecast errors only on D-8 or earlier; archived JRDB prior-time vintage "
            "reconstruction; no inferred contemporaneous receipt timestamps",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    results = {
        surface: _run_surface(surface, frames, store, rules) for surface in SURFACES
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "release_sha": active["release_sha"],
                "same_day_odds_used": False,
                "production_changed": False,
                "setting_count_per_surface": len(rules),
                "results": results,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    print(run(parser.parse_args().output), flush=True)
