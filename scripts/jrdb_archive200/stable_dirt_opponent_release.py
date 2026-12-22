"""Serve the frozen JRDB opponent and clock adjustment on the flat v10 route."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v10_dirt_opponent_ratings as research
from .stable_v7_residual_morning_parity import _morning_raw

ROOT, common, serving, publisher = research.ROOT, research.common, research.serving, research.publisher
p, KEYS, HEADS, METRICS = research.probe, research.KEYS, research.HEADS, research.METRICS
MODEL = "jrdb-stable-pl-600-turf-clock75-dirt-opponent65-v11"
RULE = "fbed315faa117a538f27c65bd9294e4da46028c26cd02dba5782dad89cb3f562"
RECIPE = {"family": "combined", "penalty": .025, "scope": "all_dirt", "share": .65}
PARENT_SHA = "d3ef988095fbb3a2d9d32c78ffe51c8da0eb2d9857c2ff4c9b739ed8153f509d"
RESEARCH_SHA = "dc0177f030843cf0b7774618167ba60a77f8796d721d5c6b766f984bbc5a8396"
OLDER_SHA = "5bceb04160c44a7a7ffd6c7f6cbb4ea0b5e7ea0a8be6348f02ed179987f764f5"
STUDY = "stable-v10-dirt-opponent-ratings-20261202-v1"
FILES = ("coefficients.json", "rating-ledger.parquet", "rating-state.parquet", "morning-predictions.parquet",
         "evaluation.json")
CARD = (*KEYS, "track_code", "distance", "age", "carried_weight", "frame")


def release_path(root):
    return serving.artifact_root(Path(root)) / "releases" / MODEL / "manifest.json"


def _code_pins():
    modules = (research, research.old.transfer, research.old.pace, research.old.draw, p, publisher.candidate_sources,
               publisher.morning)
    paths = (Path(name).resolve() for name in (__file__, *(m.__file__ for m in modules)))
    return {str(path.relative_to(ROOT)): common.file_sha(path) for path in paths}


def _sealed(path, key):
    return common.sealed(common.read(path), key)


def _verified(path, expected):
    common.require(common.file_sha(path) == expected, "DIRT_OPPONENT_RELEASE_BYTES")
    return path


def _coefficients(value):
    matrix = np.asarray(value, dtype=float)
    common.require(matrix.shape == (18, 4) and np.isfinite(matrix).all(), "DIRT_OPPONENT_RELEASE_COEFFICIENTS")
    return matrix


def _lineage(root):
    path = serving.artifact_root(root) / "release" / "manifest.json"
    return path, _sealed(path, "release_sha")


def verify_release(root, release, *, directory=None):
    directory = release_path(root).parent if directory is None else Path(directory)
    common.require(_sealed(directory / "manifest.json", "release_sha") == release
                   and release["model"] == MODEL and release["track_code"] == 2 and release["source"] == "jrdb"
                   and release["recipe"] == RULE and release["target_market_prices_used"] is False
                   and release["history_lag_days"] == research.LAG and release["code_sha"] == _code_pins()
                   and set(release["files"]) == set(FILES), "DIRT_OPPONENT_RELEASE_CONTRACT")
    paths = {name: _verified(directory / name, expected) for name, expected in release["files"].items()}
    parent = _sealed(serving.turf_clock_release_path(root), "release_sha")
    _, history = _lineage(root)
    evidence = _sealed(paths["evaluation.json"], "evaluation_sha")
    model = common.read(paths["coefficients.json"])
    state = pd.read_parquet(paths["rating-state.parquet"])
    common.require(parent["release_sha"] == release["parent_release_sha"] == evidence["parent_release_sha"] == PARENT_SHA
                   and parent["model"] == serving.TURF_CLOCK_MODEL and parent["base_release_sha"] == release["base_release_sha"]
                   and parent["model_year"] == release["model_year"]
                   and parent["history_release_sha"] == release["history_release_sha"] == history["release_sha"]
                   and release["archive_form_sha"] == history["files"]["form.parquet"]
                   and release["archive_through"] == history["archive_end"]
                   and evidence["evaluation_sha"] == release["evaluation_sha"]
                   and evidence["approved"] is True and evidence["research_sha"] == RESEARCH_SHA
                   and evidence["older_diagnostic_sha"] == OLDER_SHA and evidence["saved_morning_reproduced"] is True
                   and evidence["saved_morning_races"] == 49 and evidence["saved_morning_runners"] == 697
                   and evidence["dirt_fallback_exact_v10"] is True and evidence["turf_exact_v10"] is True
                   and evidence["same_day_odds_invariant"] is True and model["recipe"] == RECIPE
                   and common.digest(RECIPE) == RULE and pd.Index(state.horse_id).is_unique
                   and len(state) == release["rating_horses"] and state.horse_id.notna().all()
                   and pq.ParquetFile(paths["rating-ledger.parquet"]).metadata.num_rows == release["rating_rows"],
                   "DIRT_OPPONENT_RELEASE_PARENT_OR_APPROVAL")
    return _coefficients(model["matrix"]), state, paths["rating-ledger.parquet"], history


def _geometry(sizes, incumbent):
    starts = np.r_[0, sizes.cumsum()[:-1]]
    ranks = np.diff(np.column_stack((np.zeros(len(incumbent)), incumbent, np.ones(len(incumbent)))), axis=1)
    return SimpleNamespace(p=incumbent, sizes=sizes, starts=starts, races=np.repeat(np.arange(len(sizes)), sizes),
                           rows_by_size={size: starts[sizes == size, None] + np.arange(size) for size in np.unique(sizes)},
                           mass=ranks)


def _ledger_for_cutoff(ledger_path, state, rows, form, day, cutoff, history):
    end = day - timedelta(days=research.LAG)
    through = history["archive_end"]
    common.require(cutoff.utcoffset() is not None and cutoff.astimezone(serving.JST).date() == day
                   and datetime.fromisoformat(history["archive_ready_at"]) <= cutoff and through <= end.isoformat()
                   and rows.race_date.eq(day.isoformat()).all() and form is not None and not form.empty
                   and form.race_date.le(end.isoformat()).all(), "DIRT_OPPONENT_HISTORY_UNAVAILABLE")
    members = publisher._recent(end, cutoff)
    columns = [*KEYS, *research.RAW]
    recent = [publisher._result_fields(member)[0][columns] for member in members]
    observed = form.loc[form.race_date.gt(through), columns]
    horses = pd.Index(rows.horse_id.unique())
    archive = pd.read_parquet(ledger_path, filters=[("horse_id", "in", horses.tolist())])
    if not recent:
        common.require(observed.empty, "DIRT_OPPONENT_SED_RECEIPTS")
        return archive, []
    extra = pd.concat(recent, ignore_index=True)
    common.require(extra.race_date.gt(through).all() and extra.race_date.le(end.isoformat()).all(),
                   "DIRT_OPPONENT_SED_DATES")
    aligned = extra[KEYS].merge(observed, on=KEYS, how="left", validate="one_to_one")
    common.require(len(aligned) == len(observed)
                   and np.array_equal(aligned[list(research.RAW)].to_numpy(float, na_value=np.nan),
                                      extra[list(research.RAW)].to_numpy(float, na_value=np.nan), equal_nan=True),
                   "DIRT_OPPONENT_SED_RECEIPTS")
    archive_names = pd.Index(state.horse_id)
    names = archive_names.append(pd.Index(extra.horse_id.unique()).difference(archive_names, sort=False))
    ratings = np.zeros((len(research.PROFILE), len(names)))
    ratings[:, :len(state)] = state[list(research.PROFILE)].to_numpy(float).T
    updated = np.zeros(len(names), dtype=np.int64)
    updated[:len(state)] = state.updated_day.to_numpy(np.int64)
    recent_ledger = research._ledger(extra, horses, names, ratings, updated)
    return pd.concat([archive, recent_ledger], ignore_index=True), [publisher.morning.reference(m) for m in members]


def apply(rows, sizes, incumbent, fitted, day, cutoff, *, form, state, ledger, history):
    """Apply on valid dirt fields and preserve exact v10 on turf and fallback fields."""
    sizes = np.asarray(sizes)
    bounds = np.r_[0, sizes.cumsum()]
    race_keys = rows.race_id.to_numpy(dtype=str)
    common.require(sizes.ndim == 1 and sizes.dtype.kind in "iu" and (sizes >= 3).all()
                   and bounds[-1] == len(rows) and incumbent.shape == (len(rows), 3)
                   and np.array_equal(race_keys, np.repeat(race_keys[bounds[:-1]], sizes))
                   and len(set(race_keys[bounds[:-1]])) == len(sizes) and not rows[KEYS].duplicated().any()
                   and (not len(rows) or research.draw._valid(incumbent, bounds[:-1])),
                   "DIRT_OPPONENT_RELEASE_ROSTER")
    result, fallback, included = incumbent.copy(), {}, []
    cards = rows.reindex(columns=CARD)
    track = pd.to_numeric(cards.track_code, errors="coerce").to_numpy(float, na_value=np.nan)
    numeric = cards[["distance", "age", "carried_weight", "frame"]].apply(pd.to_numeric, errors="coerce")
    d, a, w, f = numeric.to_numpy(float, na_value=np.nan).T
    good = np.isfinite(d) & (d > 0) & (d % 1 == 0) & np.isfinite(a) & (a > 0) & (a % 1 == 0)
    good &= np.isfinite(w) & (w > 0) & np.isfinite(f) & (f >= 1) & (f <= 8) & (f % 1 == 0)
    for left, right in pairwise(bounds):
        current = slice(left, right)
        if (track[current] == 1).all():
            continue
        if not (set(CARD) <= set(rows) and (track[current] == 2).all() and good[current].all()
                and np.all(d[current] == d[left]) and cards.horse_id.iloc[current].notna().all()
                and race_keys[left][4:6] in {"01", "02", "03", "04", "05", "06", "07", "08", "09", "10"}):
            fallback[race_keys[left]] = "DIRT_OPPONENT_CARD_UNAVAILABLE"
            continue
        included.append((left, right))
    if not included:
        return result, fallback, []
    try:
        indices = np.concatenate([np.arange(left, right) for left, right in included])
        subset = cards.iloc[indices].reset_index(drop=True)
        subset[["distance", "age", "carried_weight", "frame"]] = numeric.iloc[indices].to_numpy(float)
        previous, members = _ledger_for_cutoff(ledger, state, subset, form, day, cutoff, history)
        baseline = incumbent[indices]
        sizes = np.array([right - left for left, right in included])
        panel = _geometry(sizes, baseline)
        design = research._design(panel, subset, research._project(subset, previous))[0][RECIPE["family"]]
        changes = design @ fitted
    except (OSError, ValueError, TypeError, KeyError, FloatingPointError):
        fallback.update({race_keys[left]: "DIRT_OPPONENT_HISTORY_UNAVAILABLE" for left, _ in included})
        return result, fallback, []
    for offset, (left, right) in zip(panel.starts, included, strict=True):
        base = incumbent[left:right]
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                alternative = p.Panel._balanced(_geometry(np.array([right-left]), base), changes[offset:offset+right-left])
                adjust = base + RECIPE["share"] * (alternative-base)
        except (ValueError, FloatingPointError):
            adjust = None
        if adjust is None or not research.draw._valid(adjust, [0]):
            fallback[race_keys[left]] = "DIRT_OPPONENT_ADJUSTMENT_INVALID"
        else:
            result[left:right] = adjust
    return result, fallback, members


def mix(root, active, parent, rows, sizes, incumbent, day, cutoff, *, form=None,
        on_fallback=None, on_proof=None, directory=None):
    folder = release_path(root).parent if directory is None else Path(directory)
    release = _sealed(folder / "manifest.json", "release_sha")
    common.require(active["model_version"] == MODEL and active["release_sha"] == release["release_sha"]
                   and parent["model_version"] == serving.TURF_CLOCK_MODEL
                   and active["turf_clock_release_sha"] == parent["release_sha"] == release["parent_release_sha"]
                   and active["base_release_sha"] == parent["base_release_sha"] == release["base_release_sha"],
                   "DIRT_OPPONENT_ACTIVE_BINDING")
    fitted, state, ledger, history = verify_release(root, release, directory=directory)
    values, failures, members = apply(rows, sizes, incumbent, fitted, day, cutoff, form=form, state=state,
                                      ledger=ledger, history=history)
    if on_fallback is not None:
        on_fallback(failures)
    if on_proof is not None:
        on_proof({"candidate": RULE, "archive_form_sha": release["archive_form_sha"],
                  "rating_ledger_sha": release["files"]["rating-ledger.parquet"],
                  "history_lag_days": research.LAG, "supplemental_sed": members, "held_at_v10": sorted(failures)})
    return values


def _study():
    path = p.ROOT / STUDY
    report, registration, selection, audit, older = (
        _sealed(path / name, key) for name, key in (
            ("report.json", "report_sha"), ("registration.json", "registration_sha"),
            ("selection.json", "selection_sha"), ("independent-audit.json", "audit_sha"),
            ("older-2021-2022-diagnostic.json", "audit_sha"),
        )
    )
    common.require(
        report["report_sha"] == audit["report_sha"] == older["current_report_sha"] == RESEARCH_SHA
        and older["audit_sha"] == OLDER_SHA
        and report["active_release_sha"] == registration["active"]["release_sha"] == PARENT_SHA
        and report["selection_sha"] == selection["selection_sha"] == older["selection_sha"]
        and report["registration_sha"] == selection["registration_sha"] == registration["registration_sha"]
        and selection["by_group"]["scope"]["all_dirt"] == RULE == common.digest(RECIPE)
        and report["frozen_rules"][RULE] == selection["rules"][RULE] == registration["rules"][RULE] == older["rules"][RULE] == RECIPE
        and RULE in report["all_three_2025_2026_morning"]
        and report["same_day_odds_used"] is False and older["same_day_odds_used"] is False
        and not registration["same_day_odds_columns"] and registration["fit"] == 2023 and registration["select"] == 2024
        and registration["formal_result_lag_days"] == research.LAG
        and audit["active_v10_dirt_exact"] is True and audit["paid_place_independently_recomputed"] is True
        and report["matching_original_morning_card"] is True and report["dated_card_invariance"] is True
        and all(report["historical_2025_2026_pooled"][RULE][m]["paired_day95"][1] < 0 for m in METRICS)
        and all(older["results"][y][RULE]["paired_day95"][m][1] < 0 for y in ("2021", "2022") for m in METRICS)
        and len(report["frozen_checks"]["morning"][RULE]["leave_one_eligible_day_out"]) == 6
        and all(report["frozen_checks"]["morning"][RULE]["leave_one_eligible_day_out"].values()),
        "DIRT_OPPONENT_RELEASE_RESEARCH_BINDING",
    )
    for name, sha in (registration["input_sha"] | audit["source_sha"]).items():
        _verified(Path(name), sha)
    coefficient_file = _verified(path / "coefficients.json", selection["coefficients_sha"])
    forecasts = _verified(path / "morning-vectors.parquet", report["morning_vectors_sha"])
    fitted = _coefficients(common.read(coefficient_file)["combined/0.025"])
    return report, registration, fitted, pd.read_parquet(forecasts).loc[lambda z: z.candidate.eq(RULE)].reset_index(drop=True)


def _actual_parent(parent, day, members, cutoff, keys):
    approved = tuple(
        publisher.ApprovedRaw(k, f"{k}{day:%y%m%d}.txt", members[k].raw,
                              publisher.morning.reference(members[k])["member_sha256"])
        for k in sorted(publisher.morning.KINDS)
    )
    programs = publisher._prepare(publisher.NativeEntryBundle(day, approved), day)
    posts = {rid: datetime.combine(day, program.post_time, serving.JST) for rid, (program, _) in programs.items()}
    raw, declared = publisher._forecast_rows(day, members, cutoff, posts, cutoff, (1, 2))
    subset = keys.merge(raw, on=KEYS, validate="one_to_one", how="left")
    common.require(subset.track_code.isin((1, 2)).all(), "DIRT_OPPONENT_RELEASE_RAW_ROSTER")
    trace, supplied = [], []
    original_history = publisher._history_with_form

    def history(*args):
        enriched, refs, sha, full_form = original_history(*args)
        supplied.append((refs, full_form))
        return enriched, refs, sha, full_form

    def collect(day, rows, out, model, release_sha, pending, *args, **kwargs):
        if model == serving.TURF_CLOCK_MODEL:
            common.require(release_sha == parent["release_sha"], "DIRT_OPPONENT_RELEASE_CAPTURED_PARENT")
            trace.append((rows, out))
        return len(pending)

    shadow = SimpleNamespace(pending=lambda *args: (None, set()))
    with (patch.object(serving, "release_for", return_value=parent),
          patch.object(publisher, "_history_with_form", history), patch.object(publisher, "_write_forecasts", collect),
          patch.object(publisher, "import_module", return_value=shadow)):
        publisher._publish_flat(day, subset, posts, declared, members, cutoff, datetime.now(UTC), lambda: cutoff,
                                stage_refined=False, runs=ROOT / "artifacts/jrdb-morning184/runs")
    ((rows, probabilities),), ((refs, form),) = trace, supplied
    np.testing.assert_array_equal(rows[KEYS].to_numpy(object), keys[KEYS].to_numpy(object))
    return rows, probabilities, refs, form


def _replay(report, registration, expected, fitted, parent, state, ledger, history):
    path = p.forecast.c.MORNING
    manifest = publisher.rank._manifest(path, "jrdb-morning-dataset-v1")
    common.require(common.file_sha(path) == registration["input_sha"][str(path)], "DIRT_OPPONENT_RELEASE_RAW_MANIFEST")
    panels = {surface: panel for (surface, split), panel in p._prepared() if split == "morning"}
    raw = _morning_raw(manifest, sorted(set(expected.race_date)))
    observations, receipts, maximum, parent_drift = [], {}, 0., 0.
    turf_races, fallback_tested = 0, False
    for stamp, members in sorted(raw.items()):
        start = monotonic()
        day, cutoff = date.fromisoformat(stamp), datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        dirt = expected.loc[expected.race_date.eq(stamp)].reset_index(drop=True)
        turf = panels["turf"].rows
        turf = turf.loc[turf.race_date.eq(stamp), KEYS]
        keys = pd.concat([dirt[KEYS], turf], ignore_index=True).sort_values(
            ["race_date", "race_id", "horse_number"], kind="stable").reset_index(drop=True)
        rows, incumbent, refs, form = _actual_parent(parent, day, members, cutoff, keys)
        use = rows.track_code.eq(2).to_numpy(bool)
        np.testing.assert_array_equal(rows.loc[use, KEYS].to_numpy(object), dirt[KEYS].to_numpy(object))
        expected_parent = dirt[[f"v10_{h}" for h in HEADS]].to_numpy(float)
        np.testing.assert_allclose(incumbent[use], expected_parent, atol=1e-12, rtol=0)
        parent_drift = max(parent_drift, float(np.max(np.abs(incumbent[use] - expected_parent))))
        sizes = publisher.odds.sizes_from_ids(rows.race_id.to_numpy())
        kwargs = {"form": form, "state": state, "ledger": ledger, "history": history}
        args = sizes, incumbent, fitted, day, cutoff
        values, fallback, sources = apply(rows, *args, **kwargs)
        common.require(not fallback and sources == refs == registration["morning_sources"][stamp]["formal_sed"]
                       and cutoff.isoformat() == registration["morning_sources"][stamp]["cutoff"],
                       "DIRT_OPPONENT_RELEASE_RAW_CUTOFF")
        np.testing.assert_array_equal(values[~use], incumbent[~use])
        known = dirt[[f"candidate_{h}" for h in HEADS]].to_numpy(float)
        np.testing.assert_allclose(values[use], known, rtol=0, atol=1e-12)
        maximum = max(maximum, float(np.max(np.abs(values[use] - known))))
        changed = rows.assign(win_odds=1.01, place_odds=1.07, place_low=1.11, place_high=500.,
                              kijun_odds=999., popularity=1, ref_win=999., ref_place=500.)
        altered, rejected, _ = apply(changed, *args, **kwargs)
        np.testing.assert_array_equal(altered, values)
        common.require(not rejected, "DIRT_OPPONENT_SOURCE_MARKET_DEPENDENCY")
        if not fallback_tested and rows.loc[use, "race_id"].nunique() > 1:
            missing = rows.loc[use, "race_id"].iloc[0]
            affected = rows.race_id.eq(missing).to_numpy(bool)
            revised, rejected, _ = apply(rows.assign(frame=rows.frame.mask(affected)), *args, **kwargs)
            np.testing.assert_array_equal(revised[affected], incumbent[affected])
            np.testing.assert_array_equal(revised[~affected], values[~affected])
            held, absent, _ = apply(rows, *args, **{**kwargs, "form": None})
            np.testing.assert_array_equal(held, incumbent)
            common.require(set(rejected) == {missing} and set(absent) == set(rows.loc[use, "race_id"]),
                           "DIRT_OPPONENT_RELEASE_FALLBACK_SCOPE")
            fallback_tested = True
        turf_races += rows.loc[~use, "race_id"].nunique()
        observations.append(rows.loc[use, KEYS].assign(**{
            f"{tag}_{h}": v[use, i] for tag, v in (("baseline", incumbent), ("candidate", values))
            for i, h in enumerate(HEADS)
        }))
        receipts[stamp] = {"cutoff": cutoff.isoformat(), "formal_sed": sources,
                           "races": int(rows.loc[use, "race_id"].nunique()), "runners": int(use.sum())}
        print("Replayed", stamp, receipts[stamp]["races"], receipts[stamp]["runners"],
              f"in {monotonic()-start:.2f}s", flush=True)
    actual = pd.concat(observations, ignore_index=True)
    panel = panels["dirt"]
    np.testing.assert_array_equal(actual[KEYS].to_numpy(object), panel.rows[KEYS].to_numpy(object))
    common.require(fallback_tested and len(actual) == 697 and actual.race_id.nunique() == 49 and turf_races == 47,
                   "DIRT_OPPONENT_RELEASE_ALL_SAVED_FIELDS")
    old_events, new_events = (p.accuracy._events(panel.rows, actual[[f"{tag}_{h}" for h in HEADS]].to_numpy(), panel.labels)
                              for tag in ("baseline", "candidate"))
    metrics = {m: float((new_events[m][0]-old_events[m][0]).sum()/new_events[m][1].sum()) for m in METRICS}
    target = report["frozen_checks"]["morning"][RULE]["results"]["all_dirt"]
    common.require(all(v < 0 and abs(v-target[m]["delta"]) <= 1e-12 for m, v in metrics.items()),
                   "DIRT_OPPONENT_RELEASE_SAVED_SCORES")
    return actual, receipts, maximum, parent_drift, metrics, turf_races


@threadpool_limits.wrap(limits=1)
def prepare(output):
    report, registration, fitted, expected = _study()
    history_path, history = _lineage(ROOT)
    source = _verified(history_path.with_name("form.parquet"), history["files"]["form.parquet"])
    common.require(registration["input_sha"][str(source)] == history["files"]["form.parquet"],
                   "DIRT_OPPONENT_RELEASE_FORM_BINDING")
    parent = _sealed(serving.turf_clock_activation_path(ROOT), "active_sha")
    parent_manifest = _sealed(serving.turf_clock_release_path(ROOT), "release_sha")
    common.require(parent == registration["active"] and parent["release_sha"] == parent_manifest["release_sha"] == PARENT_SHA,
                   "DIRT_OPPONENT_RELEASE_PARENT_BINDING")
    research.anchor.verify_release(ROOT, parent_manifest)
    raw = pd.read_parquet(source, columns=[*KEYS, *research.RAW])
    names = pd.Index(raw.horse_id.unique())
    state = np.zeros((len(research.PROFILE), len(names)))
    timestamp = np.zeros(len(names), dtype=np.int64)
    materialized = research._ledger(raw, names, names, state, timestamp)
    observed_through = raw.race_date.max()
    common.require(observed_through <= history["archive_end"] and len(materialized) == len(raw)
                   and np.isfinite(state).all(), "DIRT_OPPONENT_ARCHIVE_STATE")
    state_rows = pd.DataFrame(state.T, columns=list(research.PROFILE)).assign(horse_id=names, updated_day=timestamp)
    store = ArtifactStore(Path(output).resolve())
    ledger_path = store.write_parquet("rating-ledger.parquet", materialized)
    store.write_parquet("rating-state.parquet", state_rows)
    count = len(materialized)
    del materialized, raw
    actual, receipts, maximum, parent_drift, metrics, turf_races = _replay(
        report, registration, expected, fitted, parent, state_rows, ledger_path, history,
    )
    store.write_parquet("morning-predictions.parquet", actual)
    store.write_json("coefficients.json", {"recipe": RECIPE, "matrix": fitted.tolist()})
    evaluation = common.seal({
        "approved": True, "parent_release_sha": PARENT_SHA, "research_sha": RESEARCH_SHA,
        "older_diagnostic_sha": OLDER_SHA, "candidate": RULE, "saved_morning_reproduced": True,
        "saved_morning_races": len(set(actual.race_id)), "saved_morning_runners": len(actual),
        "checked_turf_races": turf_races, "saved_morning_loss_deltas": metrics,
        "saved_morning_cutoffs": receipts, "maximum_probability_delta": maximum,
        "maximum_v10_delta": parent_drift, "same_day_odds_invariant": True,
        "dirt_fallback_exact_v10": True, "turf_exact_v10": True,
        "selection_sha": report["selection_sha"], "source_input_sha": registration["input_sha"],
    }, "evaluation_sha")
    store.write_json("evaluation.json", evaluation)
    path = store.write_json("manifest.json", common.seal({
        "model": MODEL, "model_year": parent_manifest["model_year"], "track_code": 2,
        "source": "jrdb", "recipe": RULE, "parent_release_sha": PARENT_SHA,
        "base_release_sha": parent["base_release_sha"], "history_release_sha": history["release_sha"],
        "archive_form_sha": history["files"]["form.parquet"], "archive_through": history["archive_end"],
        "archive_observed_through": observed_through,
        "rating_rows": count, "rating_horses": len(state_rows), "history_lag_days": research.LAG,
        "evaluation_sha": evaluation["evaluation_sha"], "target_market_prices_used": False,
        "code_sha": _code_pins(), "files": {name: common.file_sha(store.root / name) for name in FILES},
    }, "release_sha"))
    verify_release(ROOT, _sealed(path, "release_sha"), directory=store.root)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(prepare(parser.parse_args().output), flush=True)
