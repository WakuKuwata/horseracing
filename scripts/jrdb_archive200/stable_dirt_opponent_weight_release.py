"""Apply the verified 95% JRDB dirt opponent adjustment to the v11 release."""

from __future__ import annotations

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_draw_release as draw
from . import stable_dirt_opponent_release as parent_release

ROOT, common, serving = parent_release.ROOT, parent_release.common, parent_release.serving
KEYS, HEADS, METRICS = parent_release.KEYS, parent_release.HEADS, parent_release.METRICS
MODEL = "jrdb-stable-pl-600-turf-clock75-dirt-opponent95-v12"
RULE = "c042d3f817d2f4ae62cdbe9acef95a404d37f5a37b1408fc435a3a8d35bcec84"
RECIPE = {"scope": "all_dirt", "stage": "every_rank", "weight": .95}
PARENT_SHA = "278897f38f31deb3e1fc847c6aecdf10cf39461c2360e8320ea5a4faa5d5ec3a"
PARENT_WEIGHT = .65
RESEARCH_SHA = "2db2e4ac70407f2caa2cf207699bc5fa377dbce32b060146d2e9bd58f33744de"
ROBUSTNESS_SHA = "094b1fa0f63c188647111a821c19da23c7c8103e6f11fa5d53890b3ab015eb6a"
FILES = ("evaluation.json", "morning-predictions.parquet")
STUDY = parent_release.p.ROOT / "stable-v11-v4-continuation-20261202-v1"


def release_path(root):
    return serving.artifact_root(Path(root)) / "releases" / MODEL / "manifest.json"


def _code_pins():
    paths = (Path(path).resolve() for path in (__file__, draw.__file__, parent_release.__file__))
    return {str(path.relative_to(ROOT)): common.file_sha(path) for path in paths}


def _sealed(path, kind):
    return common.sealed(common.read(path), kind)


def _verified(path, sha):
    common.require(common.file_sha(path) == sha, "DIRT_OPPONENT_WEIGHT_RELEASE_BYTES")
    return path


def verify_release(root, release, *, directory=None):
    folder = release_path(root).parent if directory is None else Path(directory)
    common.require(_sealed(folder / "manifest.json", "release_sha") == release
                   and release["model"] == MODEL and release["track_code"] == 2 and release["source"] == "jrdb"
                   and release["recipe"] == RULE and common.digest(["every_rank", .95, "all_dirt"]) == RULE
                   and release["weight"] == RECIPE["weight"] and release["parent_weight"] == PARENT_WEIGHT
                   and release["target_market_prices_used"] is False and release["code_sha"] == _code_pins()
                   and set(release["files"]) == set(FILES), "DIRT_OPPONENT_WEIGHT_RELEASE_CONTRACT")
    files = {name: _verified(folder / name, sha) for name, sha in release["files"].items()}
    parent = _sealed(parent_release.release_path(root), "release_sha")
    evidence = _sealed(files["evaluation.json"], "evaluation_sha")
    common.require(
        parent["release_sha"] == release["parent_release_sha"] == evidence["parent_release_sha"] == PARENT_SHA
        and parent["model"] == parent_release.MODEL and parent["recipe"] == parent_release.RULE
        and parent["base_release_sha"] == release["base_release_sha"]
        and parent["parent_release_sha"] == release["anchor_release_sha"]
        and parent["model_year"] == release["model_year"]
        and evidence["evaluation_sha"] == release["evaluation_sha"] and evidence["candidate"] == RULE
        and evidence["research_sha"] == RESEARCH_SHA and evidence["robustness_sha"] == ROBUSTNESS_SHA
        and evidence["approved"] is True and evidence["saved_morning_reproduced"] is True
        and evidence["saved_morning_races"] == 49 and evidence["saved_morning_runners"] == 697
        and evidence["dirt_fallback_exact_v11"] is True and evidence["turf_exact_v11"] is True
        and evidence["same_day_odds_invariant"] is True,
        "DIRT_OPPONENT_WEIGHT_PARENT_OR_APPROVAL",
    )


def apply(rows, sizes, v10, v11, *, parent_fallback=None):
    """Raise the same dirt correction to 95%, keeping v11 on failed fields."""
    sizes = np.asarray(sizes)
    common.require(sizes.ndim == 1 and sizes.dtype.kind in "iu" and (sizes >= 3).all(),
                   "DIRT_OPPONENT_WEIGHT_FIELD_SIZES")
    bounds = np.r_[0, sizes.cumsum()]
    keys = rows.race_id.to_numpy(dtype=str)
    common.require(bounds[-1] == len(rows) and v10.shape == v11.shape == (len(rows), 3)
                   and np.array_equal(keys, np.repeat(keys[bounds[:-1]], sizes))
                   and len(set(keys[bounds[:-1]])) == len(sizes) and not rows[KEYS].duplicated().any()
                   and (not len(rows) or draw._valid(v11, bounds[:-1])),
                   "DIRT_OPPONENT_WEIGHT_RELEASE_ROSTER")
    result, fallback = v11.copy(), {}
    track = pd.to_numeric(rows.track_code, errors="coerce").to_numpy(float, na_value=np.nan)
    held = set(parent_fallback or ())
    multiplier = RECIPE["weight"] / PARENT_WEIGHT
    for start, end in pairwise(bounds):
        field = slice(start, end)
        rid = keys[start]
        if (track[field] == 1).all():
            continue
        if rid in held:
            fallback[rid] = "DIRT_OPPONENT_WEIGHT_PARENT_FALLBACK"
        elif not (track[field] == 2).all() or not draw._valid(v10[field], [0]):
            fallback[rid] = "DIRT_OPPONENT_WEIGHT_ANCHOR_UNAVAILABLE"
        else:
            candidate = v10[field] + multiplier * (v11[field] - v10[field])
            if draw._valid(candidate, [0]):
                result[field] = candidate
            else:
                fallback[rid] = "DIRT_OPPONENT_WEIGHT_PROBABILITY_INVALID"
    return result, fallback


def mix(root, active, parent, rows, sizes, v10, v11, *, parent_fallback=None,
        on_fallback=None, on_proof=None, directory=None):
    folder = release_path(root).parent if directory is None else Path(directory)
    release = _sealed(folder / "manifest.json", "release_sha")
    common.require(active["model_version"] == MODEL and active["release_sha"] == release["release_sha"]
                   and parent["model_version"] == parent_release.MODEL
                   and active["dirt_opponent_release_sha"] == parent["release_sha"] == release["parent_release_sha"]
                   and active["base_release_sha"] == parent["base_release_sha"] == release["base_release_sha"]
                   and parent["turf_clock_release_sha"] == release["anchor_release_sha"],
                   "DIRT_OPPONENT_WEIGHT_ACTIVE_BINDING")
    verify_release(root, release, directory=folder)
    values, fallback = apply(rows, sizes, v10, v11, parent_fallback=parent_fallback)
    if on_fallback is not None:
        on_fallback(fallback)
    if on_proof is not None:
        on_proof({"candidate": RULE, "parent_weight": PARENT_WEIGHT, "weight": RECIPE["weight"],
                  "anchor_release_sha": release["anchor_release_sha"], "held_at_v11": sorted(fallback)})
    return values


def _research():
    report = _sealed(STUDY / "rank-weight-report.json", "report_sha")
    registration = _sealed(STUDY / "rank-weight-registration.json", "registration_sha")
    selection = _sealed(STUDY / "rank-weight-selection.json", "selection_sha")
    older = _sealed(STUDY / "rank-weight-older.json", "report_sha")
    robust = _sealed(STUDY / "rank-weight-robustness.json", "report_sha")
    audited = _sealed(STUDY / "score-audit.json", "audit_sha")
    result = robust["results"][RULE]
    common.require(
        report["report_sha"] == RESEARCH_SHA and robust["report_sha"] == ROBUSTNESS_SHA
        and report["flat_release_sha"] == registration["release_sha"] == PARENT_SHA
        and selection["registration_sha"] == registration["registration_sha"]
        and report["frozen"][RULE] == registration["rules"][RULE] == selection["shortlist"][RULE]
        == older["rules"][RULE] == result["rule"] == RECIPE
        and RULE in report["passes"] and RULE in older["passes_both"]
        and report["same_day_odds_used"] is False and older["same_day_odds_used"] is False
        and registration["same_day_odds_used"] is False and older["old_v11_65_reproduced"] is True
        and audited["dirt_simple_95_morning_matches"] is True
        and result["morning"]["leave_one_day_all_three"] == result["morning"]["days"] == 6
        and all(result[cohort]["metrics"][m]["paired_day95"][1] < 0
                for cohort in ("2021_2022", "2025_2026") for m in METRICS),
        "DIRT_OPPONENT_WEIGHT_RESEARCH_BINDING",
    )
    for path, sha in robust["source_sha"].items():
        _verified(Path(path), sha)
    return report, selection, older, result


def _read_saved(release_module, manifest):
    path = release_module.release_path(ROOT).with_name("morning-predictions.parquet")
    return pd.read_parquet(_verified(path, manifest["files"][path.name]))


def _replay(parent, ancestor, report):
    from . import stable_turf_clock_release as turf_release

    p = parent_release.p
    dirt = _read_saved(parent_release, parent)
    turf = _read_saved(turf_release, ancestor)
    panels = {surface: panel for (surface, split), panel in p._prepared() if split == "morning"}
    for surface, table in (("dirt", dirt), ("turf", turf)):
        np.testing.assert_array_equal(panels[surface].rows[KEYS].to_numpy(object), table[KEYS].to_numpy(object))
    former = dirt[[f"baseline_{h}" for h in HEADS]].to_numpy(float)
    current = dirt[[f"candidate_{h}" for h in HEADS]].to_numpy(float)
    unchanged = turf[[f"candidate_{h}" for h in HEADS]].to_numpy(float)
    rows = pd.concat([dirt[KEYS].assign(track_code=2), turf[KEYS].assign(track_code=1)], ignore_index=True)
    anchor = np.concatenate([former, unchanged])
    chosen = np.concatenate([current, unchanged])
    sizes = np.concatenate([panels["dirt"].sizes, panels["turf"].sizes])
    values, failure = apply(rows, sizes, anchor, chosen)
    count = len(dirt)
    common.require(not failure and count == 697 and dirt.race_id.nunique() == 49 and turf.race_id.nunique() == 47,
                   "DIRT_OPPONENT_WEIGHT_SAVED_FIELDS")
    np.testing.assert_array_equal(values[count:], unchanged)
    changed = rows.assign(win_odds=1.01, place_odds=1.04, place_low=1.61, place_high=40., popularity=2)
    np.testing.assert_array_equal(apply(changed, sizes, anchor, chosen)[0], values)
    first = dirt.race_id.iloc[0]
    mask = rows.race_id.eq(first).to_numpy(bool)
    absent = anchor.copy()
    absent[mask] = np.nan
    for previous, options in ((anchor, {"parent_fallback": {first: "missing"}}), (absent, {})):
        after, fallback = apply(rows, sizes, previous, chosen, **options)
        np.testing.assert_array_equal(after[mask], chosen[mask])
        np.testing.assert_array_equal(after[~mask], values[~mask])
        common.require(set(fallback) == {first}, "DIRT_OPPONENT_WEIGHT_FALLBACK_SCOPE")
    panel = panels["dirt"]
    old, new = (p.accuracy._events(panel.rows, probs, panel.labels) for probs in (current, values[:count]))
    deltas = {m: float((new[m][0]-old[m][0]).sum() / new[m][1].sum()) for m in METRICS}
    known = report["scores"]["morning"][RULE]["delta"]
    common.require(all(delta < 0 and abs(delta-known[m]) < 1e-12 for m, delta in deltas.items()),
                   "DIRT_OPPONENT_WEIGHT_SAVED_SCORES")
    return dirt.assign(**{f"v12_{h}": values[:count, i] for i, h in enumerate(HEADS)}), deltas


def prepare(output):
    from . import stable_turf_clock_release as turf_release

    report, selection, older, comparison = _research()
    parent = _sealed(parent_release.release_path(ROOT), "release_sha")
    ancestor = _sealed(turf_release.release_path(ROOT), "release_sha")
    parent_release.verify_release(ROOT, parent)
    turf_release.verify_release(ROOT, ancestor)
    common.require(parent["release_sha"] == PARENT_SHA and parent["parent_release_sha"] == ancestor["release_sha"]
                   and parent_release.RECIPE["share"] == PARENT_WEIGHT, "DIRT_OPPONENT_WEIGHT_PARENT_CHAIN")
    evidence_file = parent_release.release_path(ROOT).with_name("evaluation.json")
    parent_evidence = _sealed(_verified(evidence_file, parent["files"][evidence_file.name]), "evaluation_sha")
    common.require(parent_evidence["turf_exact_v10"] is True and parent_evidence["checked_turf_races"] == 47
                   and len(parent_evidence["saved_morning_cutoffs"]) == 6, "DIRT_OPPONENT_WEIGHT_PARENT_REPLAY")
    table, changes = _replay(parent, ancestor, report)
    store = ArtifactStore(Path(output).resolve())
    store.write_parquet("morning-predictions.parquet", table)
    evaluation = common.seal({
        "approved": True, "candidate": RULE, "parent_release_sha": PARENT_SHA,
        "research_sha": RESEARCH_SHA, "robustness_sha": ROBUSTNESS_SHA,
        "selection_sha": selection["selection_sha"], "older_report_sha": older["report_sha"],
        "saved_morning_reproduced": True, "saved_morning_races": table.race_id.nunique(),
        "saved_morning_runners": len(table), "saved_morning_loss_deltas": changes,
        "saved_morning_cutoffs": parent_evidence["saved_morning_cutoffs"],
        "source_v11_evaluation_sha": parent_evidence["evaluation_sha"], "checked_turf_races": 47,
        "dirt_fallback_exact_v11": True, "turf_exact_v11": True, "same_day_odds_invariant": True,
        "weight_comparison": comparison,
    }, "evaluation_sha")
    store.write_json("evaluation.json", evaluation)
    manifest = common.seal({
        "model": MODEL, "model_year": parent["model_year"], "track_code": 2, "source": "jrdb",
        "recipe": RULE, "parent_weight": PARENT_WEIGHT, "weight": RECIPE["weight"],
        "parent_release_sha": PARENT_SHA, "base_release_sha": parent["base_release_sha"],
        "anchor_release_sha": ancestor["release_sha"], "target_market_prices_used": False,
        "evaluation_sha": evaluation["evaluation_sha"], "code_sha": _code_pins(),
        "files": {name: common.file_sha(store.root / name) for name in FILES},
    }, "release_sha")
    path = store.write_json("manifest.json", manifest)
    verify_release(ROOT, manifest, directory=store.root)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(prepare(parser.parse_args().output), flush=True)
