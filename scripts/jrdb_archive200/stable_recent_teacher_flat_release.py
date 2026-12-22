"""Serve the admitted JRDB turf matchup and dirt incident adjustments over v12."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_opponent_weight_release as previous
from . import stable_forecast as publisher
from . import stable_trip_incident_increment as increment
from . import stable_turf_matchup_graph as matchup
from . import stable_v12_expanded_morning as saved

ROOT, common, serving = previous.ROOT, previous.common, previous.serving
KEYS, HEADS = previous.KEYS, previous.HEADS
MODEL = "jrdb-stable-pl-600-turf-matchup80-dirt-incident35-v13"
PARENT_SHA = "bb24d8b2ec76b38b53f3837d04d71b82ae469bf6e3ea69c18233be7077a23187"
RESEARCH_SHA = "4ef36936f54d3e7614375d1b80c17ed0aaf7908c1af7d3170fd2d94f8aa225dc"
TURF_RULE = "6966e969854b002f7ff25cc11d523d3465c6ca420fad1052757540e917b790ed"
DIRT_RULE = "4f96dfbc51b512906ce908910d1fb8c30ab79daa9ac4bcc366a7f67dcd0f3b96"
DIRT_COEFFICIENT_SHA = (
    "0d386279496c901475bf5bf64a420f9ebf4cb2f50311baa7748ccf7f6a72c532"
)
RECIPES = {
    "turf": {"family": "all_mean", "penalty": 0.025, "share": 0.8},
    "dirt": {
        "family": "isolated_or_repeated",
        "penalty": 0.06,
        "share": 0.35,
        "mode": "control_difference",
        "gate": "affected",
    },
}
RULES = {"turf": TURF_RULE, "dirt": DIRT_RULE}
TRACKS = {1: "turf", 2: "dirt"}
HISTORY_START = date(2025, 1, 1)
LAG = matchup.LAG
PRIMARY = ("winner_nll", "top2_brier", "place_brier")
FILES = {"coefficients.json", "evaluation.json", "morning-predictions.parquet"}
ARCHIVE_FILE = "incident-history.parquet"
TEACHER = matchup.p.ROOT / "stable-v12-v4-recent-teacher-adoption-20261202-v1"
TURF = matchup.p.ROOT / "stable-turf-matchup-graph-20261202-v1"
DIRT = matchup.p.ROOT / "stable-trip-incident-increment-20261202-v1"
DIRT_COEFFICIENTS = matchup.p.ROOT / "stable-trip-incident-unseen-2023-20261202-v2"


def release_path(root):
    return serving.artifact_root(Path(root)) / "releases" / MODEL / "manifest.json"


def _sealed(path, name):
    return common.sealed(common.read(path), name)


def _code_pins():
    paths = (
        __file__,
        matchup.__file__,
        matchup.p.__file__,
        increment.__file__,
        increment.parent.__file__,
        previous.__file__,
    )
    return {
        str(Path(path).resolve().relative_to(ROOT)): common.file_sha(Path(path))
        for path in paths
    }


def _coefficients(surfaces, document):
    common.require(set(document) == set(surfaces), "RECENT_FLAT_COEFFICIENT_SURFACES")
    result = {}
    for surface, cells in document.items():
        matrix = np.asarray(cells, dtype=float)
        common.require(
            matrix.shape == ((3, 4) if surface == "turf" else (8, 4))
            and np.isfinite(matrix).all(),
            "RECENT_FLAT_COEFFICIENT_SHAPE",
        )
        result[surface] = matrix
    return result


def verify_release(root, release, *, directory=None):
    """Verify immutable model files against the selected teacher-run and v12 parent."""
    folder = release_path(root).parent if directory is None else Path(directory)
    tracks = release["enabled_tracks"]
    common.require(tracks in ([1], [2], [1, 2]), "RECENT_FLAT_RELEASE_TRACKS")
    surfaces = tuple(TRACKS[track] for track in tracks)
    expected_files = FILES | ({ARCHIVE_FILE} if 2 in tracks else set())
    common.require(
        _sealed(folder / "manifest.json", "release_sha") == release
        and release["model"] == MODEL
        and release["source"] == "jrdb"
        and release["target_market_prices_used"] is False
        and release["history_lag_days"] == LAG
        and release["code_sha"] == _code_pins()
        and release["rules"] == {surface: RULES[surface] for surface in surfaces}
        and set(release["files"]) == expected_files,
        "RECENT_FLAT_RELEASE_CONTRACT",
    )
    files = {filename: folder / filename for filename in expected_files}
    for filename, path in files.items():
        common.require(
            common.file_sha(path) == release["files"][filename],
            "RECENT_FLAT_RELEASE_BYTES",
        )
    parent = _sealed(previous.release_path(root), "release_sha")
    archive = _sealed(
        serving.artifact_root(Path(root)) / "release/manifest.json", "release_sha"
    )
    evidence = _sealed(files["evaluation.json"], "evaluation_sha")
    common.require(
        parent["model"] == previous.MODEL
        and parent["release_sha"] == release["parent_release_sha"] == PARENT_SHA
        and parent["model_year"] == release["model_year"]
        and parent["base_release_sha"] == release["base_release_sha"]
        and archive["release_sha"] == release["history_release_sha"]
        and archive["archive_end"] == publisher.HISTORY_END.isoformat()
        and release["archive_first_day"] == HISTORY_START.isoformat()
        and release["archive_last_day"] == archive["archive_end"]
        and evidence["evaluation_sha"] == release["evaluation_sha"]
        and evidence["parent_release_sha"] == PARENT_SHA
        and evidence["teacher_summary_sha"] == RESEARCH_SHA
        and evidence["approved"] is True
        and evidence["same_day_odds_invariant"] is True
        and evidence["whole_field_fallback_verified"] is True
        and set(evidence["saved_morning"]) == set(surfaces),
        "RECENT_FLAT_APPROVAL_BINDING",
    )
    for surface in surfaces:
        proof = evidence["saved_morning"][surface]
        common.require(
            proof["races"] == (56 if surface == "turf" else 60)
            and proof["rows"] == (831 if surface == "turf" else 849)
            and proof["candidate_maximum_absolute_difference"] <= 1e-12
            and proof["parent_exact"] is True,
            "RECENT_FLAT_MORNING_PARITY",
        )
    return (
        _coefficients(surfaces, common.read(files["coefficients.json"])),
        files,
        archive,
    )


class _Field(matchup.p.Panel):
    """Rank geometry without historical outcomes on the target runners."""

    def __init__(self, rows, probability, day):
        self.rows, self.p = rows, probability
        size = len(rows)
        self.sizes = np.asarray([size], dtype=int)
        self.starts = np.asarray([0], dtype=int)
        self.races = np.zeros(size, dtype=int)
        self.days = (day.isoformat(),)
        self.rows_by_size = {size: np.arange(size)[None, :]}
        self.mass = np.diff(
            np.column_stack((np.zeros(size), probability, np.ones(size))), axis=1
        )


def _turf_history(form, day):
    earliest = (day - timedelta(days=matchup.WINDOW)).isoformat()
    end = (day - timedelta(days=LAG)).isoformat()
    common.require(
        set(matchup.FORM_COLUMNS) <= set(form)
        and form.race_date.le(end).fillna(False).all(),
        "RECENT_FLAT_TURF_HISTORY_CUTOFF",
    )
    past = form.loc[
        form.track_code.eq(1) & form.race_date.ge(earliest), list(matchup.FORM_COLUMNS)
    ]
    return matchup._history(past) if len(past) else None


def _dirt_history(archive, members, day, cutoff):
    end = day - timedelta(days=LAG)
    common.require(
        (end - timedelta(days=450)) >= HISTORY_START
        and all(
            publisher.HISTORY_END < member.day <= end
            and publisher.morning.available(member) <= cutoff
            and member.kind == "SED"
            and publisher.morning.has_formal_details(member)
            for member in members
        ),
        "RECENT_FLAT_DIRT_HISTORY_CUTOFF",
    )
    extra = increment.parent._table(
        [entry for member in members for entry in increment.parent._parse_sed(member)]
    )
    return increment.parent._ledger(pd.concat([archive, extra], ignore_index=True))


def _updated(field, surface, coefficients, history):
    recipe = RECIPES[surface]
    key = recipe["family"], recipe["penalty"]
    if surface == "turf":
        if history is None:
            return field.p
        (
            design,
            _,
        ) = matchup._window_features(field, field.rows, history)
        ((_, candidate),) = matchup._forecast(
            field, design, {TURF_RULE: recipe}, {key: coefficients}
        )
    else:
        values = increment.parent._project(field.rows, history, 2)
        matrix, gates = increment._matrix(field, values, None)
        if not gates["affected"][0]:
            return field.p
        ((_, candidate, _),) = increment._predict(
            field,
            matrix,
            gates,
            {DIRT_RULE: recipe},
            {(*key, recipe["mode"]): coefficients},
        )
    field.check(candidate)
    return candidate


def apply(
    rows,
    sizes,
    incumbent,
    day,
    cutoff,
    *,
    form,
    archive,
    members,
    coefficients,
    parent_fallback=None,
):
    """Apply the frozen candidates to complete fields, holding v12 on unusable inputs."""
    sizes = np.asarray(sizes)
    common.require(
        sizes.ndim == 1
        and sizes.dtype.kind in "iu"
        and (sizes >= 3).all()
        and int(sizes.sum()) == len(rows)
        and incumbent.shape == (len(rows), 3),
        "RECENT_FLAT_FIELD_GEOMETRY",
    )
    bounds = np.r_[0, sizes.cumsum()]
    keys = rows.race_id.to_numpy(dtype=str)
    common.require(
        np.array_equal(np.repeat(keys[bounds[:-1]], sizes), keys)
        and len(set(keys[bounds[:-1]])) == len(sizes)
        and not rows[KEYS].duplicated().any()
        and rows.race_date.eq(day.isoformat()).all()
        and cutoff.utcoffset() is not None
        and cutoff.astimezone(serving.JST).date() == day
        and (not len(rows) or previous.draw._valid(incumbent, bounds[:-1])),
        "RECENT_FLAT_FIELD_CONTRACT",
    )
    result, held = incumbent.copy(), {}
    changed = {surface: 0 for surface in coefficients}
    tracks = pd.to_numeric(rows.track_code, errors="coerce").to_numpy(float)
    histories = {}
    unavailable = set()
    for code, surface in TRACKS.items():
        if surface not in coefficients or not np.any(tracks == code):
            continue
        try:
            histories[surface] = (
                _turf_history(form, day)
                if surface == "turf"
                else _dirt_history(archive, members, day, cutoff)
            )
        except (ValueError, TypeError, KeyError, ArithmeticError):
            unavailable.add(surface)
    blocked = set(parent_fallback or ())
    for first, stop in pairwise(bounds):
        idx = slice(first, stop)
        rid = keys[first]
        code = tracks[first]
        surface = TRACKS.get(code)
        if surface is None or not (tracks[idx] == code).all():
            held[rid] = "RECENT_FLAT_TRACK_INVALID"
        elif surface in coefficients:
            if rid in blocked or surface in unavailable:
                held[rid] = (
                    "RECENT_FLAT_PARENT_FALLBACK"
                    if rid in blocked
                    else "RECENT_FLAT_HISTORY_UNAVAILABLE"
                )
                continue
            try:
                runners = rows.iloc[idx][[*KEYS, "track_code", "distance"]]
                distance = runners.distance.to_numpy(float, na_value=np.nan)
                numbers = runners.horse_number.to_numpy(float, na_value=np.nan)
                common.require(
                    np.isfinite(distance).all()
                    and (distance > 0).all()
                    and np.unique(distance).size == 1
                    and np.isfinite(numbers).all()
                    and (np.diff(numbers) > 0).all(),
                    "RECENT_FLAT_CARD_FIELDS",
                )
                field = _Field(runners, incumbent[idx], day)
                with np.errstate(invalid="raise", divide="raise", over="raise"):
                    candidate = _updated(
                        field, surface, coefficients[surface], histories[surface]
                    )
                common.require(
                    previous.draw._valid(candidate, [0]),
                    "RECENT_FLAT_INVALID_PROBABILITY",
                )
            except (
                ValueError,
                TypeError,
                KeyError,
                ArithmeticError,
                np.linalg.LinAlgError,
            ):
                held[rid] = "RECENT_FLAT_FIELD_UNAVAILABLE"
                continue
            result[idx] = candidate
            changed[surface] += int(np.max(np.abs(candidate - incumbent[idx])) > 1e-12)
    return result, held, changed


def mix(
    root,
    active,
    parent,
    rows,
    sizes,
    incumbent,
    day,
    cutoff,
    *,
    form,
    history_receipts=None,
    parent_fallback=None,
    on_fallback=None,
    on_proof=None,
    directory=None,
):
    """Compute the scheduled overlay without reading same-day win or place quotes."""
    folder = release_path(root).parent if directory is None else Path(directory)
    release = _sealed(folder / "manifest.json", "release_sha")
    common.require(
        active["model_version"] == MODEL
        and active["release_sha"] == release["release_sha"]
        and parent["model_version"] == previous.MODEL
        and active["dirt_opponent_weight_release_sha"]
        == parent["release_sha"]
        == PARENT_SHA
        and active["base_release_sha"]
        == parent["base_release_sha"]
        == release["base_release_sha"],
        "RECENT_FLAT_ACTIVE_BINDING",
    )
    coefficients, files, history = verify_release(root, release, directory=folder)
    common.require(
        datetime.fromisoformat(history["archive_ready_at"]) <= cutoff,
        "RECENT_FLAT_ARCHIVE_NOT_READY",
    )
    members = (
        publisher._recent(day - timedelta(days=LAG), cutoff)
        if "dirt" in coefficients
        else ()
    )
    refs = [publisher.morning.reference(member) for member in members]
    common.require(
        "dirt" not in coefficients
        or history_receipts is None
        or refs == history_receipts,
        "RECENT_FLAT_BASE_HISTORY_RECEIPTS",
    )
    archive = pd.read_parquet(files[ARCHIVE_FILE]) if "dirt" in coefficients else None
    with threadpool_limits(limits=1):
        values, held, changed = apply(
            rows,
            sizes,
            incumbent,
            day,
            cutoff,
            form=form,
            archive=archive,
            members=members,
            coefficients=coefficients,
            parent_fallback=parent_fallback,
        )
    if on_fallback is not None:
        on_fallback(held)
    if on_proof is not None:
        on_proof(
            {
                "candidates": release["rules"],
                "changed_fields": changed,
                "history_lag_days": LAG,
                "dirt_formal_sed": refs,
                "dirt_history_sha": release["files"].get(ARCHIVE_FILE),
                "held_at_v12": sorted(held),
            }
        )
    return values


def _research(tracks):
    summary = _sealed(TEACHER / "summary.json", "summary_sha")
    common.require(
        summary["summary_sha"] == RESEARCH_SHA
        and summary["same_day_jra_win_and_place_odds_used_in_probability_models"]
        is False,
        "RECENT_FLAT_TEACHER_REPORT",
    )
    coefficients, signed = {}, {}
    for track in tracks:
        surface = TRACKS[track]
        approved = summary["analysis"][surface]
        common.require(
            approved["rule_sha"] == RULES[surface] == common.digest(RECIPES[surface])
            and summary["eligible_candidates"][surface]["three_losses_improved"] is True
            and all(
                approved["scores"]["primary"]["delta"][name] < 0 for name in PRIMARY
            ),
            "RECENT_FLAT_RECIPE_NOT_APPROVED",
        )
        folder = TURF if track == 1 else DIRT
        report = _sealed(folder / "report.json", "report_sha")
        selection_name = "selection.json" if track == 1 else "dirt-selection.json"
        selection = _sealed(folder / selection_name, "selection_sha")
        result = report if track == 1 else report["results"][surface]
        common.require(
            report["flat_release_sha"] == PARENT_SHA
            and report["same_day_odds_used"] is False
            and result["selection_sha"] == selection["selection_sha"]
            and selection["frozen" if track == 1 else "fixed"][RULES[surface]]
            == RECIPES[surface],
            "RECENT_FLAT_FROZEN_RECIPE_CHANGED",
        )
        if track == 1:
            coefficients[surface] = selection["coefficients"]["all_mean:0.025"]
            name, column = "morning-vectors.parquet", "candidate"
        else:
            fixed = _sealed(DIRT_COEFFICIENTS / "registration.json", "registration_sha")
            coeff = fixed["reconstructed_2024_h1_coefficients"]
            common.require(
                fixed["candidate"] == DIRT_RULE
                and fixed["dirt_v12_release_sha"] == PARENT_SHA
                and fixed["immutable_recipe"] == RECIPES[surface]
                and fixed["saved_previous_selection_sha"] == selection["selection_sha"]
                and fixed["same_day_odds_used"] is False
                and fixed["reconstructed_2024_h1_coefficients_sha"]
                == common.digest(coeff)
                == DIRT_COEFFICIENT_SHA,
                "RECENT_FLAT_FIXED_DIRT_FIT",
            )
            coefficients[surface] = coeff
            name, column = "dirt-morning-vectors.parquet", "rule"
        file = folder / name
        common.require(
            common.file_sha(file) == result["morning_vectors_sha"],
            "RECENT_FLAT_MORNING_SOURCE_SHA",
        )
        table = pd.read_parquet(file)
        signed[surface] = table.loc[table[column].eq(RULES[surface])].reset_index(
            drop=True
        )
    return summary, coefficients, signed


def _incident_archive(history):
    inventory, proof = publisher.long_dataset._inventory(
        ROOT, HISTORY_START, publisher.HISTORY_END
    )
    common.require(
        inventory and proof == history["archive"], "RECENT_FLAT_ARCHIVE_PROVENANCE"
    )
    rows, refs = [], {}
    for day, sources in sorted(inventory.items()):
        (source,) = sources["SED"]
        member = publisher.long_dataset._member(ROOT, source, day)
        if publisher.morning.has_formal_details(member):
            refs[day.isoformat()] = publisher.morning.reference(member)
            rows.extend(increment.parent._parse_sed(member))
    common.require(bool(rows), "RECENT_FLAT_EMPTY_INCIDENT_HISTORY")
    table = increment.parent._table(rows)
    increment.parent._ledger(table)
    return table, refs


def _saved_replay(coefficients, signed, archive, form):
    import time

    evidence, exports, pins = {}, [], {}
    for surface, matrix in coefficients.items():
        old, cards, _, receipts = saved.load(surface, pins)
        expected = signed[surface]
        pd.testing.assert_frame_equal(cards[KEYS], expected[KEYS], check_dtype=False)
        source_prefix = "v12" if surface == "turf" else "base"
        source = expected[[f"{source_prefix}_{head}" for head in HEADS]].to_numpy(float)
        np.testing.assert_array_equal(old.p, source)
        candidates, seconds, changes, retained = [], {}, 0, []
        for stamp, runners in cards.groupby("race_date", sort=False):
            day = date.fromisoformat(stamp)
            receipt = receipts[stamp]
            cutoff = datetime.fromisoformat(receipt["cutoff"])
            end = day - timedelta(days=LAG)
            members = publisher._recent(end, cutoff)
            common.require(
                [publisher.morning.reference(member) for member in members]
                == receipt["formal_sed"],
                "RECENT_FLAT_SAVED_FORMAL_RECEIPTS",
            )
            rows = runners.reset_index(drop=True)
            ix = runners.index.to_numpy()
            baseline = old.p[ix]
            sizes = rows.groupby("race_id", sort=False).size().to_numpy(int)
            extra = (
                [
                    publisher._result_fields(member)[0][list(matchup.FORM_COLUMNS)]
                    for member in members
                ]
                if surface == "turf"
                else []
            )
            short_form = (
                form.loc[form.race_date.le(end.isoformat())]
                if surface == "turf"
                else form
            )
            if extra:
                short_form = pd.concat([short_form, *extra], ignore_index=True)
            options = {
                "form": short_form,
                "archive": archive,
                "members": members,
                "coefficients": {surface: matrix},
            }
            begin = time.perf_counter()
            result, fallback, changed = apply(
                rows, sizes, baseline, day, cutoff, **options
            )
            seconds[stamp] = time.perf_counter() - begin
            common.require(not fallback, "RECENT_FLAT_SAVED_UNEXPECTED_FALLBACK")
            changes += changed[surface]
            mutated = rows.assign(
                win_odds=99.0,
                place_odds=1.01,
                place_low=1.09,
                place_high=15.5,
                popularity=1,
            )
            np.testing.assert_array_equal(
                apply(mutated, sizes, baseline, day, cutoff, **options)[0], result
            )
            if not retained:
                first = rows.race_id.iloc[0]
                held, fallback, _ = apply(
                    rows,
                    sizes,
                    baseline,
                    day,
                    cutoff,
                    parent_fallback={first: "test"},
                    **options,
                )
                scope = rows.race_id.eq(first).to_numpy(bool)
                common.require(
                    fallback == {first: "RECENT_FLAT_PARENT_FALLBACK"},
                    "RECENT_FLAT_SAVED_FALLBACK_SCOPE",
                )
                np.testing.assert_array_equal(held[scope], baseline[scope])
                np.testing.assert_array_equal(held[~scope], result[~scope])
                retained.append(first)
            candidates.append(result)
            print(
                surface,
                stamp,
                len(sizes),
                changed[surface],
                round(seconds[stamp], 4),
                flush=True,
            )
        forecast = np.vstack(candidates)
        signed_forecast = expected[[f"candidate_{head}" for head in HEADS]].to_numpy(
            float
        )
        np.testing.assert_allclose(forecast, signed_forecast, atol=1e-12, rtol=0)
        actual = matchup.scores._score(old, forecast, np.ones(len(old.sizes), bool))
        evidence[surface] = {
            "races": len(old.sizes),
            "rows": len(cards),
            "changed_races": changes,
            "candidate_maximum_absolute_difference": float(
                np.max(np.abs(forecast - signed_forecast))
            ),
            "parent_exact": True,
            "loss_deltas": actual["delta"],
            "tested_fallback": retained[0],
            "cutoffs": {date: line["cutoff"] for date, line in receipts.items()},
        }
        bundle = (
            old.rows[[*KEYS, *matchup.p.forecast.LABELS]].copy().assign(surface=surface)
        )
        for prefix, values in (("v12", source), ("candidate", forecast)):
            for i, outcome in enumerate(HEADS):
                bundle[f"{prefix}_{outcome}"] = values[:, i]
        exports.append(bundle)
    return evidence, pd.concat(exports, ignore_index=True), pins


@threadpool_limits.wrap(limits=1)
def prepare(output, *, enabled_tracks=(1, 2)):
    """Stage a signed release and require replay parity without changing activation."""
    tracks = sorted(set(enabled_tracks))
    common.require(tracks in ([1], [2], [1, 2]), "RECENT_FLAT_PREPARE_TRACKS")
    summary, notation, expected = _research(tracks)
    surfaces = tuple(TRACKS[track] for track in tracks)
    coefficients = _coefficients(surfaces, notation)
    parent = _sealed(previous.release_path(ROOT), "release_sha")
    previous.verify_release(ROOT, parent)
    common.require(parent["release_sha"] == PARENT_SHA, "RECENT_FLAT_PREPARE_PARENT")
    history_path = serving.artifact_root(ROOT) / "release/manifest.json"
    history = _sealed(history_path, "release_sha")
    common.require(
        history["archive_end"] == publisher.HISTORY_END.isoformat(),
        "RECENT_FLAT_PREPARE_HISTORY",
    )
    form_path = history_path.with_name("form.parquet")
    common.require(
        common.file_sha(form_path) == history["files"][form_path.name],
        "RECENT_FLAT_FORM_BYTES",
    )
    form = (
        pd.read_parquet(
            form_path,
            columns=list(matchup.FORM_COLUMNS),
            filters=[("track_code", "==", 1)],
        )
        if 1 in tracks
        else None
    )
    archive, sources = _incident_archive(history) if 2 in tracks else (None, {})
    proof, forecasts, pins = _saved_replay(coefficients, expected, archive, form)
    pins.update(
        {
            str(history_path): common.file_sha(history_path),
            str(form_path): history["files"][form_path.name],
        }
    )
    store = ArtifactStore(Path(output).resolve())
    store.write_json("coefficients.json", notation)
    store.write_parquet("morning-predictions.parquet", forecasts)
    if archive is not None:
        store.write_parquet(ARCHIVE_FILE, archive)
    evidence = common.seal(
        {
            "approved": True,
            "teacher_summary_sha": summary["summary_sha"],
            "parent_release_sha": PARENT_SHA,
            "same_day_odds_invariant": True,
            "whole_field_fallback_verified": True,
            "saved_morning": proof,
            "historical_incident_sources": sources,
            "input_sha": pins,
        },
        "evaluation_sha",
    )
    store.write_json("evaluation.json", evidence)
    filenames = FILES | ({ARCHIVE_FILE} if archive is not None else set())
    manifest = common.seal(
        {
            "model": MODEL,
            "model_year": parent["model_year"],
            "source": "jrdb",
            "enabled_tracks": tracks,
            "base_release_sha": parent["base_release_sha"],
            "parent_release_sha": PARENT_SHA,
            "history_release_sha": history["release_sha"],
            "archive_first_day": HISTORY_START.isoformat(),
            "archive_last_day": history["archive_end"],
            "rules": {surface: RULES[surface] for surface in surfaces},
            "evaluation_sha": evidence["evaluation_sha"],
            "target_market_prices_used": False,
            "history_lag_days": LAG,
            "code_sha": _code_pins(),
            "files": {name: common.file_sha(store.root / name) for name in filenames},
        },
        "release_sha",
    )
    path = store.write_json("manifest.json", manifest)
    verify_release(ROOT, manifest, directory=store.root)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--turf-only", action="store_true")
    options = parser.parse_args()
    print(
        prepare(options.output, enabled_tracks=(1,) if options.turf_only else (1, 2)),
        flush=True,
    )
