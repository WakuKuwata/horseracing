"""Verify and serve the frozen full-turf JRDB clock and race conditions adjustment."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import refine_stable_features as features
from . import stable_dirt_pace_release as pace
from . import stable_v9_turf_clock_conditions as research

p, common, ROOT, serving, publisher = research.p, research.common, research.ROOT, research.serving, research.publisher
MODEL = "jrdb-stable-pl-600-turf-clock75-dirt-season125-draw40-pace45-v10"
RULE = "fe470934c92f06a48979d1515fbb69ce6ae92cad4b7b13bf8931e635f48b4b3a"
RECIPE = {"family": "combined", "penalty": .015, "share": .75, "scope": "all"}
PARENT_SHA = "18815fe3e589ca7b5415e8c238941ec2e37d041c3d4002ee5d08638711726111"
STUDY = "stable-v9-turf-clock-conditions-20261202-v1"
RESEARCH_SHA = "b50bda2844ecc217ba678f457cfa487848768f9308f446f52fb2b73b5761727e"
DRAWS = ("frame", "carried_weight", "age", "distance")
CARD = (*DRAWS, "joken_code", "grade_code", "venue_code", "track_code", "previous_days_ago",
        "cyb_workout_index", "cyb_finish_index", "cha_workout_days_ago")
PROJECTED = ("workout_relative_index", "workout_relative_finish", "workout_fresh_index",
             "last5_finish_sd", "last5_clock_sd")
PEDIGREE_UNUSED = ("sire_surface_distance_top3_advantage", "damsire_surface_distance_top3_advantage")
METADATA = (*p.KEYS, "class_strength", "old_weight")
FILES = ("coefficients.json", "historical-turf-cards.parquet", "morning-predictions.parquet", "evaluation.json")


def release_path(root):
    return serving.artifact_root(Path(root)) / "releases" / MODEL / "manifest.json"


def _code_pins():
    modules = (research, research.incumbent, research.incumbent.previous, research.incumbent.previous.form,
               features, features.ability, p)
    paths = (Path(name).resolve() for name in (__file__, *(m.__file__ for m in modules)))
    return {str(path.relative_to(ROOT)): common.file_sha(path) for path in paths}


def _coefficients(matrix):
    values = np.asarray(matrix, dtype=float)
    common.require(values.shape == (48, 4) and np.isfinite(values).all(), "TURF_CLOCK_RELEASE_COEFFICIENTS")
    return values


def _verified(path, digest):
    common.require(common.file_sha(path) == digest, "TURF_CLOCK_RELEASE_BYTES")
    return path


def _sealed(path, key):
    return common.sealed(common.read(path), key)


def _history_manifest(root):
    path = serving.artifact_root(root) / "release" / "manifest.json"
    return path, _sealed(path, "release_sha")


def verify_release(root, release, *, directory=None):
    directory = release_path(root).parent if directory is None else Path(directory)
    common.require(_sealed(directory / "manifest.json", "release_sha") == release
                   and release["model"] == MODEL and release["track_code"] == 1
                   and release["source"] == "jrdb" and release["recipe"] == RULE
                   and release["target_market_prices_used"] is False and release["history_lag_days"] == research.LAG
                   and release["code_sha"] == _code_pins() and set(release["files"]) == set(FILES),
                   "TURF_CLOCK_RELEASE_CONTRACT")
    paths = {key: _verified(directory / key, digest) for key, digest in release["files"].items()}
    parent = _sealed(pace.release_path(root), "release_sha")
    base = _sealed(serving.refined_release_path(root), "release_sha")
    _, history = _history_manifest(root)
    metadata = pd.read_parquet(paths["historical-turf-cards.parquet"])
    evaluation = _sealed(paths["evaluation.json"], "evaluation_sha")
    fitted = common.read(paths["coefficients.json"])
    common.require(
        release["parent_release_sha"] == parent["release_sha"] == evaluation["parent_release_sha"] == PARENT_SHA
        and parent["model"] == pace.MODEL and release["base_release_sha"] == base["release_sha"]
        and base["history_release_sha"] == release["history_release_sha"] == history["release_sha"]
        and release["archive_form_sha"] == history["files"]["form.parquet"]
        and release["model_year"] == base["model_year"]
        and release["evaluation_sha"] == evaluation["evaluation_sha"] and evaluation["approved"] is True
        and evaluation["saved_morning_reproduced"] is True and evaluation["research_sha"] == RESEARCH_SHA
        and evaluation["exact_v9_fallback"] is True and evaluation["dirt_no_op"] is True
        and evaluation["same_day_odds_invariant"] is True
        and fitted["recipe"] == RECIPE and common.digest(RECIPE) == RULE
        and list(metadata.columns) == list(METADATA) and not metadata.duplicated(p.KEYS).any()
        and len(metadata) == release["historical_card_rows"] and metadata.race_date.max() == release["historical_cards_through"],
        "TURF_CLOCK_RELEASE_PARENT_BINDING",
    )
    return _coefficients(fitted["matrix"]), metadata, history


def _geometry(sizes, incumbent=None):
    starts = np.r_[0, sizes.cumsum()[:-1]]
    values = SimpleNamespace(starts=starts, sizes=sizes, races=np.repeat(np.arange(len(sizes)), sizes))
    if incumbent is not None:
        values.p = incumbent
        values.mass = np.diff(np.column_stack([np.zeros(len(incumbent)), incumbent, np.ones(len(incumbent))]), axis=1)
        values.rows_by_size = {size: starts[sizes == size, None] + np.arange(size) for size in np.unique(sizes)}
    return values


def _card_history(rows, form):
    complete = form.loc[form.race_id.isin(form.loc[form.horse_id.isin(rows.horse_id), "race_id"])]
    complete = complete.assign(win=complete.finish_order.eq(1), abnormal_code=complete.abnormal_code.fillna(0).astype(int))
    relevant = [*p.KEYS, *CARD]
    rows = rows[relevant].copy()
    workout = rows.cyb_workout_index.astype(float)
    finish = rows.cyb_finish_index.astype(float)
    days = rows.cha_workout_days_ago.astype(float)
    fields = rows.groupby("race_id", sort=False)
    card = rows.assign(distance_band=features._band(rows.distance),
                       workout_relative_index=workout-fields.cyb_workout_index.transform("median"),
                       workout_relative_finish=finish-fields.cyb_finish_index.transform("median"),
                       workout_fresh_index=workout*np.exp(-days/10))
    card = features._horse_history(card, complete)
    # These two arguments serve the other research families only. The selected combined
    # family has no columns drawn from the separate route-clock block.
    return card.assign(**dict.fromkeys(PEDIGREE_UNUSED, np.nan))


def _balanced(prior, shifts):
    sizes = np.array([len(prior)])
    panel = _geometry(sizes, prior)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        aligned = p.Panel._balanced(panel, shifts)
    return prior + RECIPE["share"] * (aligned - prior)


def apply(rows, sizes, incumbent, fitted, day, cutoff, *, form, metadata, history):
    """Apply on complete turf fields. Return the exact v9 probabilities on fallback."""
    sizes = np.asarray(sizes)
    bounds = np.r_[0, sizes.cumsum()]
    keys = rows.race_id.to_numpy(dtype=str)
    common.require(sizes.ndim == 1 and sizes.dtype.kind in "iu" and (sizes >= 3).all()
                   and bounds[-1] == len(rows) and incumbent.shape == (len(rows), 3)
                   and np.array_equal(keys, np.repeat(keys[bounds[:-1]], sizes))
                   and len(set(keys[bounds[:-1]])) == len(sizes) and not rows[p.KEYS].duplicated().any()
                   and (not len(rows) or pace.draw._valid(incumbent, bounds[:-1])), "TURF_CLOCK_RELEASE_ROSTER")
    result, fallback, included = incumbent.copy(), {}, []
    arrays = rows.reindex(columns=CARD)
    valid_schema = set(CARD) <= set(rows)
    for left, right in pairwise(bounds):
        current = arrays.iloc[left:right]
        race = keys[left]
        if not current.track_code.eq(1).fillna(False).any():
            continue
        required = current[list(DRAWS)].apply(pd.to_numeric, errors="coerce").to_numpy(float, na_value=np.nan)
        if not (valid_schema and current.track_code.eq(1).fillna(False).all()
                and current.venue_code.astype("string").str.zfill(2).eq(race[4:6]).fillna(False).all()
                and current.joken_code.notna().all() and np.isfinite(required).all()
                and (required > 0).all() and (required[:, 0] <= 8).all()
                and (required[:, [0, 2, 3]] % 1 == 0).all()
                and len(set(required[:, 3])) == 1):
            fallback[race] = "TURF_CLOCK_CARD_UNAVAILABLE"
            continue
        included.append((left, right))
    if not included:
        return result, fallback, None
    try:
        end = (day - timedelta(days=research.LAG)).isoformat()
        common.require(cutoff.utcoffset() is not None and cutoff.astimezone(serving.JST).date() == day
                       and datetime.fromisoformat(history["archive_ready_at"]) <= cutoff
                       and rows.race_date.eq(day.isoformat()).all()
                       and form is not None and not form.empty and form.race_date.le(end).all(),
                       "TURF_CLOCK_HISTORY_UNAVAILABLE")
        indices = np.concatenate([np.arange(left, right) for left, right in included])
        fields = rows.iloc[indices].reset_index(drop=True)
        clean = form[[*p.KEYS, *research.RAW, "top3"]]
        clocks = research._clock_facts(clean[[*p.KEYS, *research.RAW]], metadata)
        fields = _card_history(fields, clean)
        targets = _geometry(np.array([right-left for left, right in included]))
        design, _, _ = research._design(targets, fields, clocks)
        shifts = design[RECIPE["family"]] @ fitted
    except (ValueError, TypeError, KeyError, FloatingPointError):
        fallback.update({keys[left]: "TURF_CLOCK_HISTORY_UNAVAILABLE" for left, _ in included})
        return result, fallback, None

    for offset, (left, right) in zip(targets.starts, included, strict=True):
        try:
            p_new = _balanced(incumbent[left:right], shifts[offset:offset+right-left])
        except (ValueError, FloatingPointError):
            p_new = None
        if p_new is None or not pace.draw._valid(p_new, [0]):
            fallback[keys[left]] = "TURF_CLOCK_ADJUSTMENT_INVALID"
        else:
            result[left:right] = p_new
    return result, fallback, (fields, design[RECIPE["family"]])


def mix(root, active, parent, rows, sizes, incumbent, day, cutoff, *, form=None,
        on_fallback=None, on_proof=None, directory=None):
    release = _sealed((release_path(root).parent if directory is None else Path(directory)) / "manifest.json", "release_sha")
    common.require(active["model_version"] == MODEL and active["release_sha"] == release["release_sha"]
                   and parent["model_version"] == pace.MODEL and parent["release_sha"] == release["parent_release_sha"]
                   and active["dirt_pace_release_sha"] == parent["release_sha"]
                   and active["base_release_sha"] == parent["base_release_sha"] == release["base_release_sha"],
                   "TURF_CLOCK_RELEASE_ACTIVE_BINDING")
    matrix, metadata, history = verify_release(root, release, directory=directory)
    values, failure, _ = apply(rows, sizes, incumbent, matrix, day, cutoff, form=form, metadata=metadata, history=history)
    if on_fallback is not None:
        on_fallback(failure)
    if on_proof is not None:
        on_proof({"candidate": RULE, "archive_form_sha": release["archive_form_sha"],
                  "historical_card_sha": release["files"]["historical-turf-cards.parquet"],
                  "history_lag_days": research.LAG, "held_at_v9": sorted(failure)})
    return values


def _study():
    path = p.ROOT / STUDY
    report = _sealed(path / "report.json", "report_sha")
    registration = _sealed(path / "registration.json", "registration_sha")
    selection = _sealed(path / "selection.json", "selection_sha")
    audit = _sealed(path / "audit.json", "audit_sha")
    common.require(
        report["report_sha"] == audit["report_sha"] == RESEARCH_SHA
        and report["production_release_sha"] == registration["production_release_sha"] == PARENT_SHA
        and report["selection_sha"] == selection["selection_sha"]
        and report["registration_sha"] == selection["registration_sha"] == registration["registration_sha"]
        and RULE == report["full_field_best"] == selection["scope"]["all"] == common.digest(RECIPE)
        and report["results"][RULE]["rule"] == registration["rules"][RULE] == RECIPE
        and report["used_same_day_win_place_odds"] is False and registration["used_same_day_win_place_odds"] is False
        and registration["fit"] == "2023" and registration["selection"] == "2024 only"
        and RULE in report["all_three_every_confirmation"]
        and all(report["results"][RULE]["pooled"]["paired_day95"][m][1] < 0 for m in p.METRICS)
        and audit["exact_v9_baseline"] is True and audit["saved_predictions_independently_recomputed"]
        and report["results"][RULE]["morning"]["leave_one_day_all_three"] == 6,
        "TURF_CLOCK_RELEASE_RESEARCH_BINDING",
    )
    for source, digest in registration["code_and_input_sha"].items():
        _verified(Path(source), digest)
    coefficient_input = _verified(path / "coefficients.json", selection["coefficients_file_sha"])
    coefficients = _coefficients(common.read(coefficient_input)["combined/0.015"])
    forecasts = _verified(path / "morning-vectors.parquet", report["morning_prediction_file_sha"])
    return report, registration, coefficients, pd.read_parquet(forecasts).loc[lambda rows: rows.candidate.eq(RULE)]


def _turf_v9(parent, rows, sizes, base, spec, model):
    from . import stable_dirt_distance_release as distance_release
    from . import stable_dirt_draw_release as draw_release
    from . import stable_dirt_season_release as season_release
    from . import stable_turf_identity_release as identity_release
    from . import stable_turf_release as turf_release

    now = datetime.now(UTC)
    turf, surface, distance, season, identity, draw = (
        fn(ROOT, now=now) for fn in (serving.turf_activation, serving.surface_activation, serving.distance_activation,
                                    serving.season_activation, serving.turf_identity_activation, serving.dirt_draw_activation)
    )
    raw = publisher._predict(rows, spec, model, sizes)
    first = turf_release.mix(ROOT, turf, base, spec, rows, sizes, raw)
    # The dirt specialist is a byte-exact no-op on an all-turf panel.
    middle = distance_release.mix(ROOT, distance, surface, rows, sizes, raw, first)
    seasonal = season_release.mix(ROOT, season, distance, rows, sizes, raw, middle, None)
    identified = identity_release.mix(ROOT, identity, season, spec, rows, sizes, raw, seasonal)
    drawn = draw_release.mix(ROOT, draw, identity, rows, sizes, identified)
    return pace.mix(ROOT, parent, draw, rows, sizes, drawn)


def _actual_cards(day, cutoff, members):
    entries = {kind: members[kind] for kind in sorted(publisher.morning.KINDS)}
    pack = tuple(publisher.ApprovedRaw(k, f"{k}{day:%y%m%d}.txt", member.raw,
                                      publisher.morning.reference(member)["member_sha256"]) for k, member in entries.items())
    programs = publisher._prepare(publisher.NativeEntryBundle(day, pack), day)
    posts = {rid: datetime.combine(day, program.post_time, serving.JST) for rid, (program, _) in programs.items()}
    return publisher._forecast_rows(day, members, cutoff, posts, cutoff, (1, 2))[0]


def _replay(report, registration, expected, fitted, metadata, parent, base_path, base, history_path, history):
    from .stable_v7_residual_morning_parity import _morning_raw

    manifest_path = p.forecast.c.MORNING
    manifest = publisher.rank._manifest(manifest_path, "jrdb-morning-dataset-v1")
    old = p.roi._sealed(p.forecast.c.REPLAY, "morning_sha")
    common.require(common.file_sha(manifest_path) == old["morning_manifest"], "TURF_CLOCK_RELEASE_MORNING_MANIFEST")
    selected = next(panel for (surface, split), panel in p._prepared() if (surface, split) == ("turf", "morning"))
    saved_path = p.forecast.c.REPLAY.with_name("morning-features.parquet")
    _verified(saved_path, old["files"][saved_path.name]["sha256"])
    reference = pd.read_parquet(saved_path, columns=[*p.KEYS, *research.CARD])
    dates = sorted(set(selected.days))
    raw = _morning_raw(manifest, dates)
    spec = common.read(_verified(base_path.with_name("model-inputs.json"), base["files"]["model-inputs.json"]))
    model = lgb.Booster(model_file=str(_verified(base_path.with_name("model.txt"), base["files"]["model.txt"])))
    dirt_path = p.ROOT / "stable-v9-dirt-pace-production-parity-20261202-v1"
    dirt_proof = _sealed(dirt_path / "report.json", "report_sha")
    common.require(dirt_proof["release_sha"] == PARENT_SHA, "TURF_CLOCK_RELEASE_DIRT_PARENT")
    dirt = pd.read_parquet(_verified(dirt_path / "morning-vectors.parquet", dirt_proof["morning_vectors_parquet_sha"]))
    parts, receipts, v9_diff, v10_diff, dirt_races = [], {}, 0., 0., 0
    fallback_tested = False
    for stamp in dates:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        raw_cards = _actual_cards(day, cutoff, raw[stamp])
        wanted = expected.loc[expected.race_date.eq(stamp)].reset_index(drop=True)
        rows = wanted[p.KEYS].merge(raw_cards, on=p.KEYS, validate="one_to_one", how="left")
        common.require(rows.track_code.eq(1).all(), "TURF_CLOCK_RELEASE_RAW_TURF_ROUTE")
        rows, acquired, _, form = publisher._history_with_form(history, history_path, rows, day, cutoff)
        sizes = publisher.odds.sizes_from_ids(rows.race_id.to_numpy())
        common.require(np.array_equal(rows.field_size.to_numpy(), np.repeat(sizes, sizes))
                       and acquired == old["recent_formal_sources"][stamp] == registration["saved_cutoffs"][stamp]["formal_sed"],
                       "TURF_CLOCK_RELEASE_RAW_ROSTER_OR_CUTOFF")
        incumbent = _turf_v9(parent, rows, sizes, base, spec, model)
        baseline = wanted[[f"base_{head}" for head in p.HEADS]].to_numpy()
        np.testing.assert_allclose(incumbent, baseline, atol=1e-12, rtol=0)
        v9_diff = max(v9_diff, float(np.abs(incumbent-baseline).max()))
        args = rows, sizes, incumbent, fitted, day, cutoff
        kwargs = {"form": form, "metadata": metadata, "history": history}
        values, failure, projected = apply(*args, **kwargs)
        common.require(not failure and projected is not None, "TURF_CLOCK_RELEASE_RAW_FALLBACK")
        rebuilt, actual_design = projected
        saved = rows[p.KEYS].merge(reference, on=p.KEYS, validate="one_to_one", how="left")
        facts = research._clock_facts(form[[*p.KEYS, *research.RAW]], metadata)
        signed_design = research._design(_geometry(sizes), saved, facts)[0][RECIPE["family"]]
        np.testing.assert_allclose(actual_design, signed_design, atol=1e-12, rtol=0)
        for name in PROJECTED:
            np.testing.assert_allclose(rebuilt[name].to_numpy(float, na_value=np.nan),
                                       saved[name].to_numpy(float, na_value=np.nan), atol=1e-12, rtol=0, equal_nan=True)
        frozen = wanted[[f"candidate_{head}" for head in p.HEADS]].to_numpy()
        np.testing.assert_allclose(values, frozen, atol=1e-12, rtol=0)
        v10_diff = max(v10_diff, float(np.abs(values-frozen).max()))
        price_changed = rows.assign(win_odds=9_999., place_odds=1.01, place_low=1., place_high=1_000.,
                                    ref_win=100., ref_place=200., popularity=1, kijun_odds=99.)
        shocked, failures, _ = apply(price_changed, *args[1:], **kwargs)
        np.testing.assert_array_equal(shocked, values)
        common.require(not failures, "TURF_CLOCK_RELEASE_MARKET_DEPENDENCY")
        non_turf = dirt.loc[dirt.race_date.eq(stamp)].reset_index(drop=True)
        dirt_rows = non_turf[p.KEYS].merge(raw_cards, on=p.KEYS, validate="one_to_one", how="left")
        common.require(dirt_rows.track_code.eq(2).all(), "TURF_CLOCK_RELEASE_RAW_DIRT_ROUTE")
        dirt_p = non_turf[[f"v9_{head}" for head in p.HEADS]].to_numpy()
        dirt_sizes = publisher.odds.sizes_from_ids(dirt_rows.race_id.to_numpy())
        no_op, status, _ = apply(dirt_rows, dirt_sizes, dirt_p, fitted, day, cutoff, **kwargs)
        np.testing.assert_array_equal(no_op, dirt_p)
        common.require(not status, "TURF_CLOCK_RELEASE_DIRT_SCOPE")
        dirt_races += len(dirt_sizes)
        if not fallback_tested and len(sizes) > 1:
            affected = rows.race_id.eq(rows.race_id.iloc[0]).to_numpy()
            bad = rows.assign(venue_code=rows.venue_code.mask(affected))
            relaxed, missing, _ = apply(bad, *args[1:], **kwargs)
            np.testing.assert_array_equal(relaxed[affected], incumbent[affected])
            np.testing.assert_array_equal(relaxed[~affected], values[~affected])
            held, unavailable, _ = apply(*args, **{**kwargs, "form": None})
            np.testing.assert_array_equal(held, incumbent)
            common.require(set(missing) == {rows.race_id.iloc[0]} and set(unavailable) == set(rows.race_id),
                           "TURF_CLOCK_RELEASE_FALLBACK_SCOPE")
            fallback_tested = True
        receipts[stamp] = {"cutoff": cutoff.isoformat(), "formal_sed": acquired,
                           "races": len(sizes), "runners": len(rows)}
        parts.append(rows[p.KEYS].assign(**{
            f"{tag}_{head}": values[:, index] for tag, values in (("baseline", incumbent), ("candidate", values))
            for index, head in enumerate(p.HEADS)}))
        print("Replayed", stamp, len(sizes), len(rows), flush=True)
    actual = pd.concat(parts, ignore_index=True)
    np.testing.assert_array_equal(actual[p.KEYS].to_numpy(object), selected.rows[p.KEYS].to_numpy(object))
    common.require(fallback_tested and actual.race_id.nunique() == 47 and len(actual) == 692 and dirt_races == 49,
                   "TURF_CLOCK_RELEASE_ALL_MORNING_FIELDS")
    controls = [actual[[f"{tag}_{head}" for head in p.HEADS]].to_numpy() for tag in ("baseline", "candidate")]
    reference_events, events = (p.accuracy._events(selected.rows, value, selected.labels) for value in controls)
    metrics = {m: float((events[m][0]-reference_events[m][0]).sum()/events[m][1].sum()) for m in p.METRICS}
    common.require(all(value < 0 and abs(value-report["results"][RULE]["morning"]["delta"][m]) < 1e-12
                       for m, value in metrics.items()), "TURF_CLOCK_RELEASE_SAVED_SCORE_BINDING")
    return actual, receipts, v9_diff, v10_diff, metrics


@threadpool_limits.wrap(limits=1)
def prepare(output):
    store = ArtifactStore(Path(output).resolve())
    report, registration, fitted, forecasts = _study()
    history_path, history = _history_manifest(ROOT)
    form_path = _verified(history_path.with_name("form.parquet"), history["files"]["form.parquet"])
    common.require(registration["code_and_input_sha"][str(form_path)] == history["files"]["form.parquet"],
                   "TURF_CLOCK_RELEASE_ARCHIVE_BINDING")
    base_path = serving.refined_release_path(ROOT)
    base = _sealed(base_path, "release_sha")
    parent = serving.dirt_pace_activation(ROOT, now=datetime.now(UTC))
    common.require(parent["release_sha"] == PARENT_SHA and parent["base_release_sha"] == base["release_sha"],
                   "TURF_CLOCK_RELEASE_PARENT_BINDING")
    source = p.forecast.dirt.t.HISTORY
    _verified(source, registration["code_and_input_sha"][str(source)])
    historical = pd.read_parquet(source, columns=[*p.KEYS, "track_code", "joken_code", "grade_code", "carried_weight"],
                                 filters=[("track_code", "==", 1)])
    metadata = historical[p.KEYS].assign(class_strength=research._grade(historical), old_weight=historical.carried_weight)
    common.require(not metadata.duplicated(p.KEYS).any(), "TURF_CLOCK_RELEASE_HISTORY_METADATA_KEYS")
    saved, receipts, parent_diff, drift, deltas = _replay(report, registration, forecasts, fitted, metadata, parent,
                                                         base_path, base, history_path, history)
    store.write_parquet("historical-turf-cards.parquet", metadata)
    store.write_parquet("morning-predictions.parquet", saved)
    store.write_json("coefficients.json", {"recipe": RECIPE, "matrix": fitted.tolist()})
    evaluation = common.seal({
        "approved": True, "parent_release_sha": PARENT_SHA, "research_sha": RESEARCH_SHA, "candidate": RULE,
        "saved_morning_reproduced": True, "saved_morning_races": int(saved.race_id.nunique()), "saved_morning_runners": len(saved),
        "maximum_probability_delta": drift, "maximum_v9_delta": parent_diff, "same_day_odds_invariant": True,
        "exact_v9_fallback": True, "dirt_no_op": True, "saved_morning_cutoffs": receipts,
        "saved_morning_loss_deltas": deltas, "holdouts": report["results"][RULE],
        "historical_card_source_sha": registration["code_and_input_sha"][str(source)],
        "historical_card_source_as_of_proven": False, "selection_sha": report["selection_sha"],
    }, "evaluation_sha")
    store.write_json("evaluation.json", evaluation)
    path = store.write_json("manifest.json", common.seal({
        "model": MODEL, "model_year": base["model_year"], "track_code": 1, "source": "jrdb", "recipe": RULE,
        "parent_release_sha": PARENT_SHA, "base_release_sha": base["release_sha"],
        "history_release_sha": history["release_sha"], "archive_form_sha": history["files"]["form.parquet"],
        "historical_card_rows": len(metadata), "historical_cards_through": metadata.race_date.max(),
        "history_lag_days": research.LAG, "evaluation_sha": evaluation["evaluation_sha"],
        "target_market_prices_used": False, "code_sha": _code_pins(),
        "files": {name: common.file_sha(store.root / name) for name in FILES},
    }, "release_sha"))
    verify_release(ROOT, _sealed(path, "release_sha"), directory=store.root)
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    print(prepare(cli.parse_args().output), flush=True)
