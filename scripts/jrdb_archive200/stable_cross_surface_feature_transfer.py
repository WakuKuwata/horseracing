"""Compare transferable JRDB information on both the base and routed flat releases."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_model as obstacle
from . import stable_probability_audit as v2
from . import stable_v7_feature_residual as residual

probe, common = residual.probe, residual.common
serving = obstacle.serving
KEYS, METRICS = probe.KEYS, probe.METRICS
FAMILIES = {
    **{k: v for k, v in residual.GROUPS.items() if k not in ("all", "speed_and_form")},
    "jrdb_indices": ("idm", "relative_idm_gap", "relative_idm_spread"),
    "jrdb_reference": ("ref_win", "ref_place"),
    "past_odds": ("past_final_win_mean3", "past_final_place_mean3", "past_win_move_mean3", "past_place_move_mean3"),
}
PAIRS = {
    "speed_x_form": ("speed", "form", "form_time_gap_km_mean3", "previous_days_ago"),
    "speed_x_match": ("speed", "match", "form_time_gap_km_mean3", "form_last_same_surface"),
    "speed_x_workout": ("speed", "workout", "form_time_gap_km_mean3", "workout_relative_index"),
    "pace_x_match": ("pace", "match", "early_late_balance", "form_last_distance_gap"),
    "pedigree_x_form": ("pedigree", "form", "sire_surface_distance_top3_advantage", "last5_runs"),
    "people_x_match": ("people", "match", "jockey_venue_surface_top3_advantage", "course_surface_count"),
}
META = ("distance", "track_code", "venue_code", "sire_line", "damsire_line", "trainer_id", "jockey_id",
        "field_size", "joken_code", "grade_code", "sex_code")
NUMERIC = tuple(dict.fromkeys(x for values in FAMILIES.values() for x in values))
FITS = ("flat", "turf", "dirt")


def matrices(proof):
    history = probe.forecast.dirt.t.HISTORY
    registration = probe.forecast.c.REPLAY
    common.require(all(common.file_sha(path) == proof["sources"][str(path)] for path in (history, registration)),
                   "CROSS_SURFACE_SOURCE_DRIFT")
    original = probe.roi._sealed(registration, "morning_sha")
    morning = registration.with_name("morning-features.parquet")
    common.require(original["odd_prices_at_target_used"] is False
                   and common.file_sha(morning) == original["files"][morning.name]["sha256"],
                   "CROSS_SURFACE_MORNING_DRIFT")
    fields = list(dict.fromkeys([*KEYS, *NUMERIC, *META]))
    frames = {k: pd.read_parquet(f, columns=fields) for k, f in (("archive", history), ("morning", morning))}
    return frames, {str(path): common.file_sha(path) for path in (history, registration, morning)}


def cohorts(panels):
    return {split: probe.Panel(pd.concat([panels[(surf, split)].rows for surf in probe.SURFACES], ignore_index=True))
            for split in probe.SPLITS}


def base_v2(v7_panels, pins):
    path = serving.refined_release_path(probe.common.ROOT)
    release = probe.roi._sealed(path, "release_sha")
    for name, sha in release["files"].items():
        local = path.with_name(name)
        common.require(common.file_sha(local) == sha, "CROSS_SURFACE_V2_ARTIFACT_DRIFT")
        pins[str(local)] = sha
    report_path = v2.LONG / "report.json"
    report = probe.roi._sealed(report_path, "report_sha")
    pins[str(report_path)] = common.file_sha(report_path)
    old = {str(y): frame for y, frame in v2._probabilities(path, release, report, pins).items()}
    values, _, _ = v2.roi._saved_morning(path, pins)
    old["morning"] = pd.DataFrame(
        [(*race, *horse, *p) for race, field in values.items() for horse, p in field.items()],
        columns=[*KEYS, *probe.HEADS],
    )
    panels = {}
    for split, reference in v7_panels.items():
        frame = reference.rows.drop(columns=probe.HEADS).merge(old[split][[*KEYS, *probe.HEADS]], on=KEYS,
                                                               how="left", validate="one_to_one")
        common.require(frame[probe.HEADS].notna().all().all() and
                       np.array_equal(frame[KEYS].to_numpy(object), reference.rows[KEYS].to_numpy(object)),
                       "CROSS_SURFACE_V2_UNMATCHED_ROSTER")
        panels[split] = probe.Panel(frame)
    return panels, release


def centered(panel, values):
    observed = np.isfinite(values)
    clean = np.where(observed, values, 0.)
    count = np.maximum(np.add.reduceat(observed, panel.starts, axis=0), 1)
    mean = np.add.reduceat(clean, panel.starts, axis=0) / count
    delta = np.where(observed, clean - mean[panel.races], 0.)
    sigma = np.sqrt(np.add.reduceat(delta ** 2, panel.starts, axis=0) / count)
    return (delta / np.maximum(sigma[panel.races], 1e-8)).clip(-3, 3)


def inputs(panel, source):
    matched = panel.rows[KEYS].merge(source.assign(_found=True), how="left", on=KEYS, validate="one_to_one")
    common.require(matched._found.notna().all() and matched.distance.gt(0).all(), "CROSS_SURFACE_FEATURE_MATCH")
    raw = matched[list(NUMERIC)].to_numpy(float, na_value=np.nan)
    norm = centered(panel, raw)
    axis = {key: i for i, key in enumerate(NUMERIC)}
    columns = {name: norm[:, [axis[c] for c in group]] for name, group in FAMILIES.items()}
    for name, (a, b, first, second) in PAIRS.items():
        terms = norm[:, axis[first]:axis[first]+1] * norm[:, axis[second]:axis[second]+1]
        columns[name] = np.column_stack([columns[a], columns[b], centered(panel, terms)])
    size = matched.distance.to_numpy(int)[panel.starts]
    track = panel.rows.track_code.to_numpy(int)[panel.starts]
    flags = {"flat": np.ones(len(size), dtype=bool)}
    for surface, code in probe.SURFACES.items():
        flags[surface] = track == code
        flags[f"{surface}/short"] = flags[surface] & (size <= 1400)
        flags[f"{surface}/middle"] = flags[surface] & (size > 1400) & (size <= 2000)
        flags[f"{surface}/long"] = flags[surface] & (size > 2000)
    coverage = {}
    measured = FAMILIES | {"racecard_codes": META, "pedigree_ids": ("sire_line", "damsire_line"),
                           "people_ids": ("jockey_id", "trainer_id")}
    for scope, field in flags.items():
        view = matched.loc[field[panel.races]]
        coverage[scope] = {"races": int(field.sum()), "runners": len(view), "has_values": {
            name: {k: int(view[k].notna().sum()) for k in keys} for name, keys in measured.items()},
        }
    return columns, flags, coverage


def result(events, take):
    return {m: float(vals[take].sum() / count[take].sum()) if count[take].sum() else None
            for m in METRICS for vals, count in [events[m]]}


def score(panel, p, flags, detailed=False):
    panel.check(p)
    events = probe.accuracy._events(panel.rows, p, panel.labels)
    output = {}
    for scope, take in flags.items():
        if not take.any():
            continue
        base, values = result(panel.base, take), result(events, take)
        changes = {m: values[m] - base[m] if base[m] is not None else None for m in METRICS}
        record = {"races": int(take.sum()), "baseline": base, "candidate": values, "delta": changes}
        if detailed and take.sum() >= 5 and all(x is not None for x in changes.values()):
            record["day95"] = {m: val for m, val in probe.accuracy._day_bounds(
                {m: (v[take], w[take]) for m, (v, w) in events.items()},
                {m: (v[take], w[take]) for m, (v, w) in panel.base.items()}, panel.days[take],
            ).items() if m in METRICS}
        output[scope] = record
    return output


def eval_rules(panel, features, flags, coefficients, rules, detailed=False):
    computed = {}
    for key, rule in rules.items():
        spec = rule["fit_scope"], rule["family"], rule["penalty"]
        if spec not in computed:
            computed[spec] = panel._balanced(features[spec[1]] @ coefficients[spec])
        p = panel.p + rule["share"] * (computed[spec] - panel.p)
        yield key, score(panel, p, flags, detailed)


def routed_support(pins):
    root = probe.common.ROOT
    today = date(2026, 12, 2)
    next_race = date(2026, 12, 5)
    now = datetime.now(UTC)
    versions = {day.isoformat(): {"flat": serving.release_for(root, day, now=now),
                                   "obstacle": serving.obstacle_release_for(root, day, now=now)}
                for day in (today, next_race)}
    manifest = {}
    for name, method, spec_name in (
        ("flat_base", serving.refined_release_path, "model-inputs.json"),
        ("flat_turf_v7", serving.turf_identity_release_path, "inputs.json"),
        ("obstacle", serving.obstacle_release_path, "model-inputs.json"),
    ):
        path = method(root)
        model = probe.roi._sealed(path, "release_sha")
        spec = path.with_name(spec_name)
        common.require(common.file_sha(spec) == model["files"][spec.name], "CROSS_SURFACE_INPUT_SPEC_CHANGED")
        pins[str(spec)] = common.file_sha(spec)
        pins[str(path)] = common.file_sha(path)
        s = common.read(spec)
        manifest[name] = {"release_sha": model["release_sha"], "numeric": s["numeric"],
                          "categorical": s.get("categorical", []), "reference_offset": s.get("reference_offset")}
    return versions, manifest


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    proof = probe.roi._sealed(probe.INPUT / "report.json", "report_sha")
    frames, pins = matrices(proof)
    versions, specs = routed_support(pins)
    v7_panels = cohorts(dict(probe._prepared()))
    v2_panels, v2_release = base_v2(v7_panels, pins)
    common.require(versions["2026-12-02"]["flat"]["release_sha"] == v2_release["release_sha"] and
                   versions["2026-12-05"]["flat"]["release_sha"] == specs["flat_turf_v7"]["release_sha"],
                   "CROSS_SURFACE_RELEASE_BINDING")
    cases = [dict(family=f, fit_scope=s, penalty=r, share=w) for f, s, r, w in
             product((*FAMILIES, *PAIRS), FITS, (.06, .24), (.25, .50))]
    rules = {common.digest(case): case for case in cases}
    registration = common.seal({
        "route_bindings": versions, "input_specs": specs, "v7_archive_sha": proof["report_sha"],
        "pins": pins, "code_sha": common.file_sha(Path(__file__)), "cases": rules, "families": FAMILIES, "pairs": PAIRS,
        "fit": "2023 annual-vintage v2/v7; same runner and labels. Fit either shared turf/dirt slopes or slopes from one surface and test cross-surface.",
        "selection": "2024 selects one setting per information family and application (flat/turf/dirt) using the worst of relative changes in three losses.",
        "checks": ["2025 reconstruction", "2026 reconstruction", "original morning inputs"],
        "current_jra_odds_inputs": [], "same_day_real_market_odds_used": False,
        "jrdb_reference_and_historical_odds_include_separate_explicit_groups": True,
    }, "registration_sha")
    store.write_json("registration.json", registration)
    outputs, choices, coverage = {}, {}, {}
    for name, panels in (("shared_base_v2", v2_panels), ("routed_v7", v7_panels)):
        print(name, "fit and 2024 selection", flush=True)
        designs = {split: inputs(panel, frames["morning" if split == "morning" else "archive"])
                   for split, panel in panels.items()}
        train = panels["2023"]
        train_design, train_flags, _ = designs["2023"]
        fits = {}
        for scope in FITS:
            select = train_flags[scope][train.races]
            fitted_panel = probe.Panel(train.rows.loc[select])
            fits.update({(scope, family, penalty): residual._fit(fitted_panel, x[select], penalty)
                         for family, x in train_design.items() for penalty in (.06, .24)})
        dev_x, dev_flags, _ = designs["2024"]
        scope_flags = {key: dev_flags[key] for key in FITS}
        board = dict(eval_rules(panels["2024"], dev_x, scope_flags, fits, rules))

        def order(key, scope):
            piece = board[key][scope]
            relative = [piece["delta"][m] / piece["baseline"][m] for m in METRICS]
            return max(relative), sum(relative), key

        selected = {scope: {family: min((k for k, r in rules.items() if r["family"] == family),
                                        key=lambda k: order(k, scope)) for family in (*FAMILIES, *PAIRS)}
                    for scope in FITS}
        choices[name] = common.seal({"registration_sha": registration["registration_sha"], "selected": selected}, "selection_sha")
        store.write_json(f"{name}/selection.json", choices[name])
        store.write_json(f"{name}/development.json", board)
        chosen = {k for targets in selected.values() for k in targets.values()}
        locked = {key: rules[key] for key in sorted(chosen)}
        outputs[name] = {"selected": selected, "frozen_settings": len(locked), "periods": {}}
        for split in ("2025", "2026", "morning"):
            print(name, split, flush=True)
            x, flags, visible = designs[split]
            coverage[split] = visible
            details = split in ("2026", "morning")
            outputs[name]["periods"][split] = dict(eval_rules(panels[split], x, flags, fits, locked, details))
    coverage_path = store.write_json("coverage.json", coverage)
    return store.write_json("report.json", common.seal({
        "registration_sha": registration["registration_sha"], "selection_sha": {k: v["selection_sha"] for k, v in choices.items()},
        "coverage_sha": common.file_sha(coverage_path), "settings_per_model": len(rules),
        "field_note": "Each head uses matched race rosters and official paid-place depth where known. Distance ranges are comparative buckets, not activation rules for distance components.",
        "models": outputs,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
