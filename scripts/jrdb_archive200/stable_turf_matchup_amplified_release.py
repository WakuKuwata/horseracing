"""Amplify the frozen v13 JRDB turf matchup correction at publication."""

from __future__ import annotations

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_recent_teacher_flat_release as recent

ROOT, common, serving = recent.ROOT, recent.common, recent.serving
KEYS, HEADS = recent.KEYS, recent.HEADS
MODEL = "jrdb-stable-pl-600-turf-matchup160-dirt-incident35-v14"
PARENT_SHA = "2135afdd1472b1801f629985346773f5b93de5f5bc002638debe40ee455a6b44"
GRANDPARENT_SHA = recent.PARENT_SHA
RULE = "0cc2cd118d3570f6"
RECIPE = {"family": "release_weight", "gate": "all", "weight": 2.0}
REPORT_SHA = "cbd8ceebae9b2974a7c6df4a250e312837d60120ed6e75c14bc624473feddbfa"
AUDIT_SHA = "76a3d9b89428ce9f108aea9b0417a2830dd262989e04c22986e1bd86ba0dd04b"
STUDY = recent.matchup.p.ROOT / "stable-v13-forward-residuals-20261202-v2"
FILES = ("evaluation.json", "morning-predictions.parquet")
ACTIVE_LINK = "flat_recent_teacher_release_sha"
SURFACES = {"turf": (56, 831), "dirt": (60, 849)}


def release_path(root):
    return serving.artifact_root(Path(root)) / "releases" / MODEL / "manifest.json"


def _sealed(path, key):
    return common.sealed(common.read(path), key)


def _code_pins():
    this = Path(__file__).resolve()
    return {str(this.relative_to(ROOT)): common.file_sha(this)}


def verify_release(root, release, *, directory=None):
    """Verify stage contents and the immutable v13/v12 parent identities."""
    folder = release_path(root).parent if directory is None else Path(directory)
    common.require(
        _sealed(folder / "manifest.json", "release_sha") == release
        and release["model"] == MODEL
        and release["source"] == "jrdb"
        and release["target_market_prices_used"] is False
        and release["enabled_tracks"] == [1, 2]
        and release["rules"] == {"turf": RULE}
        and release["recipe"] == RECIPE
        and release["code_sha"] == _code_pins()
        and set(release["files"]) == set(FILES),
        "TURF_AMPLIFIED_RELEASE_CONTRACT",
    )
    files = {filename: folder / filename for filename in FILES}
    common.require(
        all(
            common.file_sha(path) == release["files"][name]
            for name, path in files.items()
        ),
        "TURF_AMPLIFIED_RELEASE_BYTES",
    )
    parent = _sealed(recent.release_path(root), "release_sha")
    grandparent = _sealed(recent.previous.release_path(root), "release_sha")
    evidence = _sealed(files["evaluation.json"], "evaluation_sha")
    common.require(
        parent["model"] == recent.MODEL
        and grandparent["model"] == recent.previous.MODEL
        and parent["release_sha"] == release["parent_release_sha"] == PARENT_SHA
        and parent["parent_release_sha"]
        == grandparent["release_sha"]
        == release["grandparent_release_sha"]
        == GRANDPARENT_SHA
        and parent["base_release_sha"]
        == grandparent["base_release_sha"]
        == release["base_release_sha"]
        and parent["history_release_sha"] == release["history_release_sha"]
        and parent["model_year"] == grandparent["model_year"] == release["model_year"]
        and release["evaluation_sha"] == evidence["evaluation_sha"]
        and evidence["research_report_sha"] == REPORT_SHA
        and evidence["independent_audit_sha"] == AUDIT_SHA
        and evidence["same_day_odds_invariant"] is True
        and evidence["whole_field_fallback_verified"] is True
        and evidence["saved_morning"]["dirt"]["exact_v13"] is True,
        "TURF_AMPLIFIED_APPROVAL_BINDING",
    )
    for surface, (races, rows) in SURFACES.items():
        proof = evidence["saved_morning"][surface]
        common.require(
            proof["races"] == races
            and proof["rows"] == rows
            and proof["max_candidate_error"] <= 1e-12,
            "TURF_AMPLIFIED_SAVED_MORNING",
        )
    return files, evidence


def apply(rows, sizes, incumbent, previous, *, parent_fallback=None):
    """Scale the v12 to v13 turf correction and keep invalid fields at v13."""
    sizes = np.asarray(sizes)
    common.require(
        sizes.ndim == 1
        and sizes.dtype.kind in "iu"
        and (sizes >= 3).all()
        and int(sizes.sum()) == len(rows)
        and incumbent.shape == previous.shape == (len(rows), 3),
        "TURF_AMPLIFIED_FIELD_GEOMETRY",
    )
    bounds = np.r_[0, sizes.cumsum()]
    starts = bounds[:-1]
    race_ids = rows.race_id.to_numpy(dtype=str)
    tracks = pd.to_numeric(rows.track_code, errors="coerce").to_numpy(
        float, na_value=np.nan
    )
    common.require(
        np.array_equal(np.repeat(race_ids[starts], sizes), race_ids)
        and len(set(race_ids[starts])) == len(sizes)
        and not rows[KEYS].duplicated().any()
        and (not len(rows) or recent.previous.draw._valid(incumbent, starts)),
        "TURF_AMPLIFIED_FIELD_CONTRACT",
    )
    values, held, changed = incumbent.copy(), {}, 0
    blocked = set(parent_fallback or ())
    for first, stop in pairwise(bounds):
        field = slice(first, stop)
        rid = race_ids[first]
        track = tracks[first]
        if track not in (1, 2) or not (tracks[field] == track).all():
            held[rid] = "TURF_AMPLIFIED_TRACK_INVALID"
            continue
        if track == 2:
            continue
        if rid in blocked:
            held[rid] = "TURF_AMPLIFIED_PARENT_FALLBACK"
            continue
        candidate = incumbent[field] + (incumbent[field] - previous[field])
        if (
            (candidate < 0).any()
            or (candidate > 1).any()
            or (np.diff(candidate, axis=1) < 0).any()
            or not recent.previous.draw._valid(previous[field], [0])
            or not recent.previous.draw._valid(candidate, [0])
        ):
            held[rid] = "TURF_AMPLIFIED_INVALID_PROBABILITIES"
            continue
        values[field] = candidate
        changed += int(np.max(np.abs(candidate - incumbent[field])) > 1e-12)
    return values, held, changed


def mix(
    root,
    active,
    parent,
    grandparent,
    rows,
    sizes,
    incumbent,
    previous,
    *,
    parent_fallback=None,
    on_fallback=None,
    on_proof=None,
    directory=None,
):
    folder = release_path(root).parent if directory is None else Path(directory)
    release = _sealed(folder / "manifest.json", "release_sha")
    common.require(
        active["model_version"] == MODEL
        and active["release_sha"] == release["release_sha"]
        and parent["model_version"] == recent.MODEL
        and grandparent["model_version"] == recent.previous.MODEL
        and active[ACTIVE_LINK] == parent["release_sha"] == PARENT_SHA
        and parent["dirt_opponent_weight_release_sha"]
        == grandparent["release_sha"]
        == GRANDPARENT_SHA
        and active["base_release_sha"]
        == parent["base_release_sha"]
        == grandparent["base_release_sha"]
        == release["base_release_sha"],
        "TURF_AMPLIFIED_ACTIVE_BINDING",
    )
    verify_release(root, release, directory=folder)
    values, held, changed = apply(
        rows, sizes, incumbent, previous, parent_fallback=parent_fallback
    )
    if on_fallback is not None:
        on_fallback(held)
    if on_proof is not None:
        on_proof(
            {
                "candidate": RULE,
                "weight": RECIPE["weight"],
                "parent_release_sha": PARENT_SHA,
                "grandparent_release_sha": GRANDPARENT_SHA,
                "changed_fields": {"turf": changed, "dirt": 0},
                "held_at_v13": sorted(held),
            }
        )
    return values


def _research():
    report_path = STUDY / "report.json"
    registration_path = STUDY / "registration.json"
    selection_path = STUDY / "turf-selection.json"
    audit_path = STUDY / "independent-audit.json"
    source_paths = (report_path, registration_path, selection_path, audit_path)
    report, registration, selection, audit = (
        _sealed(path, field)
        for path, field in zip(
            source_paths,
            ("report_sha", "registration_sha", "selection_sha", "audit_sha"),
            strict=True,
        )
    )
    turf = report["results"]["turf"]
    candidate = turf["results"][RULE]
    common.require(
        report["report_sha"] == audit["flat_report_sha"] == REPORT_SHA
        and audit["audit_sha"] == AUDIT_SHA
        and report["release_sha"] == registration["release_sha"] == PARENT_SHA
        and report["registration_sha"] == registration["registration_sha"]
        and registration["rules"][RULE] == RECIPE
        and common.digest(RECIPE)[:16] == RULE
        and turf["selection_sha"] == selection["selection_sha"]
        and RULE in selection["rules_frozen"]
        and RULE in turf["frozen_passing"]
        and candidate["frozen_before_eval"] is True
        and report["same_day_odds_used"] is False
        and registration["same_day_odds_used"] is False
        and turf["verified_saved_morning_odds_invariant"] is True
        and audit["flat"]["turf"]["morning_matches_exact_deployed_incumbent"] == 56
        and audit["flat"]["turf"]["max_delta_error"] <= 1e-12
        and candidate["teacher"]["races"] == 3140
        and candidate["morning"]["races"] == 56
        and all(
            candidate[period]["all_three_improved"]
            and all(candidate[period]["delta"][metric] < 0 for metric in recent.PRIMARY)
            for period in ("teacher", "morning")
        ),
        "TURF_AMPLIFIED_RESEARCH_EVIDENCE",
    )
    path = STUDY / "turf-frozen-predictions.parquet"
    hash_ = common.file_sha(path)
    common.require(
        hash_ == turf["forecast_sha"][path.name], "TURF_AMPLIFIED_RESEARCH_VECTOR_BYTES"
    )
    selected = pd.read_parquet(
        path,
        columns=["cohort", *KEYS, *HEADS, *(f"{RULE}_{head}" for head in HEADS)],
        filters=[("cohort", "==", "morning")],
    )
    return (
        selected,
        candidate,
        {str(path): common.file_sha(path) for path in (*source_paths, path)},
    )


def _saved_replay(parent, selected):
    source = recent.release_path(ROOT).with_name("morning-predictions.parquet")
    file_sha = common.file_sha(source)
    common.require(
        file_sha == parent["files"][source.name], "TURF_AMPLIFIED_PARENT_VECTOR_BYTES"
    )
    bundle = pd.read_parquet(source).sort_values(
        [*KEYS[:2], "horse_number"], kind="stable"
    )
    bundle = bundle.rename(
        columns={f"candidate_{head}": f"v13_{head}" for head in HEADS}
    )
    bundle = bundle.reset_index(drop=True)
    rows = bundle[KEYS].assign(track_code=bundle.surface.map({"turf": 1, "dirt": 2}))
    sizes = bundle.groupby(KEYS[:2], sort=False, observed=True).size().to_numpy()
    incumbent = bundle[[f"v13_{head}" for head in HEADS]].to_numpy(float)
    previous = bundle[[f"v12_{head}" for head in HEADS]].to_numpy(float)
    values, held, changed = apply(rows, sizes, incumbent, previous)
    common.require(not held and changed == 45, "TURF_AMPLIFIED_REPLAY_COVERAGE")
    changed_prices = rows.assign(
        win_odds=1.01,
        place_odds=9999,
        place_low=98.7,
        place_high=788,
        odds10_win=42,
        market_rank=1,
        japan_racing_win_odds=3.14,
    )
    mutated, mutation_held, mutation_changed = apply(
        changed_prices, sizes, incumbent, previous
    )
    np.testing.assert_array_equal(values, mutated)
    common.require(
        held == mutation_held and changed == mutation_changed,
        "TURF_AMPLIFIED_QUOTE_INVARIANCE",
    )
    turf = bundle.surface.eq("turf").to_numpy()
    dirt = ~turf
    signed = bundle.loc[turf, KEYS].merge(
        selected, on=KEYS, how="outer", validate="one_to_one", indicator=True
    )
    common.require(
        signed["_merge"].eq("both").all() and len(signed) == int(turf.sum()),
        "TURF_AMPLIFIED_VECTOR_KEYS",
    )
    signed = bundle.loc[turf, KEYS].merge(
        selected, on=KEYS, how="left", validate="one_to_one"
    )
    np.testing.assert_array_equal(incumbent[turf], signed[HEADS].to_numpy(float))
    expected = signed[[f"{RULE}_{head}" for head in HEADS]].to_numpy(float)
    np.testing.assert_allclose(values[turf], expected, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(values[dirt], incumbent[dirt])

    starts = np.r_[0, sizes.cumsum()[:-1]]
    changed_fields = np.logical_or.reduceat(
        np.max(np.abs(values - incumbent), axis=1) > 1e-12, starts
    )
    first = np.flatnonzero(changed_fields)[0]
    rid = rows.race_id.iloc[starts[first]]
    blocked = rows.race_id.eq(rid).to_numpy()
    withheld, skipped, revised = apply(
        rows, sizes, incumbent, previous, parent_fallback={rid}
    )
    np.testing.assert_array_equal(withheld[blocked], incumbent[blocked])
    np.testing.assert_array_equal(withheld[~blocked], values[~blocked])
    common.require(
        skipped == {rid: "TURF_AMPLIFIED_PARENT_FALLBACK"} and revised == changed - 1,
        "TURF_AMPLIFIED_FIELD_FALLBACK",
    )
    unsafe_parent = previous.copy()
    unsafe_parent[blocked] = np.nan
    invalid, skipped, _ = apply(rows, sizes, incumbent, unsafe_parent)
    np.testing.assert_array_equal(invalid, withheld)
    common.require(
        skipped == {rid: "TURF_AMPLIFIED_INVALID_PROBABILITIES"},
        "TURF_AMPLIFIED_NUMERIC_FALLBACK",
    )
    # With a four-runner field and coherent inputs, force extrapolation outside [0, 1].
    synthetic = pd.DataFrame(
        {
            "race_date": ["2026-12-05"] * 4,
            "race_id": ["202606050101"] * 4,
            "horse_id": ["1", "2", "3", "4"],
            "horse_number": [1, 2, 3, 4],
            "track_code": [1, 1, 1, 1],
        }
    )
    before = np.tile([0.25, 0.50, 0.75], (4, 1))
    now = before.copy()
    now[0] = [0.04, 0.40, 0.65]
    now[1] = [0.46, 0.60, 0.85]
    retained, numeric_hold, _ = apply(synthetic, [4], now, before)
    np.testing.assert_array_equal(retained, now)
    common.require(
        numeric_hold == {"202606050101": "TURF_AMPLIFIED_INVALID_PROBABILITIES"},
        "TURF_AMPLIFIED_BOUNDS_FALLBACK",
    )
    for index, head in enumerate(HEADS):
        bundle[f"candidate_{head}"] = values[:, index]
    return (
        bundle,
        {
            "turf": {
                "races": int(bundle.loc[turf, "race_id"].nunique()),
                "rows": int(turf.sum()),
                "changed_races": changed,
                "max_candidate_error": float(np.max(np.abs(values[turf] - expected))),
            },
            "dirt": {
                "races": int(bundle.loc[dirt, "race_id"].nunique()),
                "rows": int(dirt.sum()),
                "changed_races": 0,
                "max_candidate_error": 0.0,
                "exact_v13": True,
            },
        },
        {str(source): file_sha},
    )


def prepare(output):
    parent_path = recent.release_path(ROOT)
    parent = _sealed(parent_path, "release_sha")
    common.require(parent["release_sha"] == PARENT_SHA, "TURF_AMPLIFIED_STAGE_PARENT")
    recent.verify_release(ROOT, parent)
    selected, research, pins = _research()
    bundle, counts, source = _saved_replay(parent, selected)
    pins.update(source)
    pins[str(parent_path)] = common.file_sha(parent_path)
    store = ArtifactStore(Path(output).resolve())
    store.write_parquet("morning-predictions.parquet", bundle)
    evidence = common.seal(
        {
            "research_report_sha": REPORT_SHA,
            "independent_audit_sha": AUDIT_SHA,
            "same_day_odds_invariant": True,
            "whole_field_fallback_verified": True,
            "saved_morning": counts,
            "turf_teacher": research["teacher"],
            "turf_morning": research["morning"],
            "input_sha": pins,
        },
        "evaluation_sha",
    )
    store.write_json("evaluation.json", evidence)
    release = common.seal(
        {
            "model": MODEL,
            "model_year": parent["model_year"],
            "source": "jrdb",
            "target_market_prices_used": False,
            "enabled_tracks": [1, 2],
            "rules": {"turf": RULE},
            "recipe": RECIPE,
            "parent_release_sha": PARENT_SHA,
            "grandparent_release_sha": GRANDPARENT_SHA,
            "base_release_sha": parent["base_release_sha"],
            "history_release_sha": parent["history_release_sha"],
            "evaluation_sha": evidence["evaluation_sha"],
            "code_sha": _code_pins(),
            "files": {name: common.file_sha(store.path(name)) for name in FILES},
        },
        "release_sha",
    )
    path = store.write_json("manifest.json", release)
    verify_release(ROOT, release, directory=store.root)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(prepare(parser.parse_args().output), flush=True)
