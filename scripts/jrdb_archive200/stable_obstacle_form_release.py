"""Verify and serve the fixed JRDB opponent and obstacle form adjustment."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_clock_followup as research
from . import stable_obstacle_clock_release as v3

v1, v2, common, serving, ROOT = v3.v1, v3.v2, v3.common, v3.serving, v3.ROOT
clock, src = v3.clock, v3.clock.src
MODEL = "jrdb-stable-pl-obstacle-idm-kyi-clock-form-v4"
RULE = "40483bf4a3f0b44a82897189516811cd22764559852e7b402b637db7291460ed"
RECIPE = {"family": "combined", "penalty": .01, "share": .75, "weight": "upper_ranks"}
PARENT_SHA = "9b10aa9ae3f0e272f2edc7b837b289ce2daeba36a903e7ec49b59f7e2be9cc95"
RESEARCH_SHA = "24f75faee3ff46ea8d088cd928f7a3c092052b27f90a13a6725d95bbdb7808dd"
STUDY = "stable-obstacle-v3-followup-20261202-v3"
FILES = ("coefficients.json", "evaluation.json", "morning-predictions.parquet")
INPUTS = (*v3.KYI, "idm", "distance", "venue_code", "jump_starts")


def release_path(root):
    return serving.artifact_root(Path(root)) / "releases" / MODEL / "manifest.json"


def _code_pins():
    modules = (research, research.previous, research.ref, research.ref.adjustment, v3)
    paths = (Path(f).resolve() for f in (__file__, *(m.__file__ for m in modules)))
    return {str(p.relative_to(ROOT)): common.file_sha(p) for p in paths}


def _coefficients(matrix):
    values = np.asarray(matrix, dtype=float)
    common.require(values.shape == (60, 4) and np.isfinite(values).all(), "OBSTACLE_FORM_COEFFICIENTS")
    return values


def verify_release(root, release, *, directory=None):
    path = release_path(root) if directory is None else Path(directory) / "manifest.json"
    common.require(v1._read(path, "release_sha") == release and release["model"] == MODEL
                   and release["source"] == "jrdb" and release["track_code"] == 3
                   and release["recipe"] == RULE and release["target_market_prices_used"] is False
                   and release["history_lag_days"] == src.LAG_DAYS and release["features"] == list(research.FAMILIES[:-1])
                   and set(release["files"]) == set(FILES) and release["code_sha"] == _code_pins(),
                   "OBSTACLE_FORM_RELEASE_CONTRACT")
    paths = {name: v1._manifest_file(path.parent, release, name) for name in FILES}
    fitted = common.read(paths["coefficients.json"])
    evaluation = v1._read(paths["evaluation.json"], "evaluation_sha")
    parent = v1._read(v3.release_path(root), "release_sha")
    common.require(parent["release_sha"] == release["parent_release_sha"] == evaluation["parent_release_sha"] == PARENT_SHA
                   and release["base_release_sha"] == parent["base_release_sha"]
                   and release["idm_release_sha"] == parent["parent_release_sha"]
                   and release["model_year"] == parent["model_year"]
                   and release["training_cutoff"] == parent["training_cutoff"]
                   and evaluation["evaluation_sha"] == release["evaluation_sha"]
                   and evaluation["research_sha"] == RESEARCH_SHA and evaluation["approved"] is True
                   and evaluation["saved_morning_reproduced"] is True and fitted["recipe"] == RECIPE
                   and common.digest(RECIPE) == RULE, "OBSTACLE_FORM_PARENT_CONTRACT")
    return parent, _coefficients(fitted["matrix"]), v3.verify_release(root, parent)


def _production_form(root, rows, day, cutoff, archive_clocks, parent, proof):
    end = day - timedelta(days=src.LAG_DAYS)
    floor = end.isoformat()
    base = v1._read(serving.obstacle_release_path(root), "release_sha")
    source = serving.obstacle_release_path(root).parent
    history_path = v1._manifest_file(source, base, "history.parquet")
    common.require(base["release_sha"] == parent["base_release_sha"]
                   and base["files"]["history.parquet"] == proof["previous_runs_sha"],
                   "OBSTACLE_FORM_PARENT_HISTORY")
    members = src._recent_members(Path(root).resolve(), end, cutoff)
    references = [src.morning.reference(member) for member in members]
    common.require(references == proof["recent_formal_sed"], "OBSTACLE_FORM_SED_RECEIPTS_CHANGED")
    archived = pd.read_parquet(history_path, columns=research.HISTORY_COLUMNS,
                               filters=[("race_date", "<=", floor)])
    history, added = [archived], []
    for member in members:
        ledger = src._history_frame(src.sed_history(member))
        history.append(ledger[research.HISTORY_COLUMNS])
        finishers = ledger.loc[ledger.track_code.eq(3) & ledger.result_status.eq("finished")]
        added.extend(clock.decode_finishers(member, clock.keys(finishers)))
    results = pd.concat(history, ignore_index=True) if members else archived
    common.require(not results.empty and results.race_date.le(floor).all()
                   and not results.duplicated(["race_date", "race_id", "horse_number"]).any(),
                   "OBSTACLE_FORM_HISTORY_INVALID")
    clocks = archive_clocks.loc[archive_clocks.race_date.le(floor)]
    if added:
        clocks = pd.concat([clocks, clock.enrich(added)], ignore_index=True).sort_values(
            ["race_date", "race_id"], kind="stable")
    ratings = research._opponent_strength(results, pd.Index(rows.horse_id.unique()))
    starts = ratings.loc[ratings.track_code.eq(3)].groupby("horse_id", sort=False).size()
    return ratings, clocks, rows.horse_id.map(starts).fillna(0).to_numpy(float)


def _apply(rows, baseline, fitted, *, form=None, jump_starts=None, parent_fallback=None):
    """Keep the parent probabilities on every field that cannot use the new projection."""
    sizes = v1.ranking.race.sizes_from_ids(rows.race_id.to_numpy())
    common.require(baseline.shape == (len(rows), 3) and (sizes >= 3).all()
                   and not rows[v1.KEYS].duplicated().any(), "OBSTACLE_FORM_ROSTER")
    parent_fallback = parent_fallback or {}
    p, fallback = baseline.copy(), {}
    card = rows.reindex(columns=[*v1.KEYS, *INPUTS]).copy()
    if jump_starts is not None:
        card["jump_starts"] = jump_starts
    for name in INPUTS:
        card[name] = pd.to_numeric(card[name], errors="coerce").astype(float)
    boundaries = np.r_[0, sizes.cumsum()]
    for left, right in pairwise(boundaries):
        block = slice(left, right)
        race = str(rows.race_id.iloc[left])
        base, fields = baseline[block], card.iloc[block]
        common.require(v2._valid_forecast(base), "OBSTACLE_FORM_PARENT_PROBABILITY")
        if race in parent_fallback:
            fallback[race] = "OBSTACLE_FORM_PARENT_FALLBACK"
            continue
        if form is None:
            fallback[race] = "OBSTACLE_FORM_HISTORY_UNAVAILABLE"
            continue
        if not (np.isfinite(fields[list(INPUTS)].to_numpy()).all() and fields.distance.gt(0).all()
                and fields.venue_code.gt(0).all() and fields.jump_starts.ge(0).all()):
            fallback[race] = "OBSTACLE_FORM_CARD_UNAVAILABLE"
            continue
        features = research._form(form[0], fields.rename(columns={"venue_code": "venue"}), form[1])
        panel = SimpleNamespace(rows=fields, p=base, starts=np.array([0]), sizes=np.array([right - left]),
                                races=np.zeros(right - left, dtype=int))
        design = research._design(panel, features)[RECIPE["family"]]
        adjusted = v2._balanced(base, design @ fitted) if np.isfinite(design).all() else None
        if adjusted is not None:
            adjusted = base + RECIPE["share"] * (adjusted - base)
        if adjusted is not None and v2._valid_forecast(adjusted):
            p[block] = adjusted
        else:
            fallback[race] = "OBSTACLE_FORM_ADJUSTMENT_INVALID"
    return p, fallback


def _predict(root, parent, parent_inputs, fitted, rows, day, cutoff, *, on_v1=None, on_v2=None, on_v3=None):
    idm, clock_matrix, archive = parent_inputs
    baseline, proof = v3._predict(root, idm, rows, day, cutoff, clock_matrix, archive,
                                  parent["files"]["clock-history.parquet"], on_v1=on_v1, on_v2=on_v2)
    if on_v3 is not None:
        on_v3(baseline.copy(), proof.copy())
    form, starts = None, None
    if len(proof["fallback_races"]) != rows.race_id.nunique():
        try:
            ratings, clocks, starts = _production_form(root, rows, day, cutoff, archive, parent, proof)
            form = ratings, clocks
        except (ValueError, OSError, TypeError):
            # The v3 prediction is usable when only the v4 projection is unavailable.
            pass
    values, fallback = _apply(rows, baseline, fitted, form=form, jump_starts=starts, parent_fallback=proof["fallback_races"])
    return values, {
        **proof, "parent_release_sha": parent["release_sha"], "form_recipe": RULE,
        "parent_fallback_races": proof["fallback_races"], "fallback_races": fallback,
        "adjusted_races": int(rows.race_id.nunique()) - len(fallback),
    }


def predict(root, release, rows, day, cutoff, *, directory=None, on_v1=None, on_v2=None, on_v3=None):
    parent, fitted, parent_inputs = verify_release(root, release, directory=directory)
    return _predict(root, parent, parent_inputs, fitted, rows, day, cutoff, on_v1=on_v1, on_v2=on_v2, on_v3=on_v3)


def _study(pins):
    path = research.ref.ROOT / STUDY
    read = research.ref._read_input
    report = read(path / "report.json", "report_sha", pins)
    selection = read(path / "selection.json", "selection_sha", pins)
    registration = read(path / "registration.json", "registration_sha", pins)
    common.require(report["report_sha"] == RESEARCH_SHA and report["release_sha"] == PARENT_SHA
                   and report["best_2023"] == selection["best"] == RULE and report["candidates"][RULE] == RECIPE
                   and report["selection_sha"] == selection["selection_sha"]
                   and selection["registration_sha"] == registration["registration_sha"]
                   and registration["release_sha"] == PARENT_SHA
                   and registration["fit_years"] == list(research.ref.FIT_YEARS)
                   and registration["selection_year"] == research.ref.SELECTION_YEAR
                   and report["same_day_win_or_place_odds_used"] is False
                   and registration["same_day_win_or_place_odds_used"] is False
                   and set(report["all_three_improve"][RULE]) == set(report["reports"])
                   and all(report["all_three_improve"][RULE].values()), "OBSTACLE_FORM_RESEARCH_BINDING")
    for file, sha in registration["source_pins"].items():
        research.previous.replay._hashed(Path(file), sha, pins)
    expected = research.previous.replay._hashed(path / "morning-predictions.parquet", report["prediction_files"]["morning"], pins)
    return report, pd.read_parquet(expected)


def _refit(dataset, base, evidence, archive, pins):
    """Rebuild the already selected fit with the research vintage training route."""
    old, ref = research.previous, research.ref
    cards, _ = old.shared.verified_cards(dataset, pins)
    rows, _ = v1._dataset_rows(ref.DATA, dataset)
    rows = old.shared.attach(old.shared.attach(rows, cards), old._comparison_cards(dataset, pins))
    heads = clock.project(rows, archive)
    years = rows.race_date.str[:4].astype(int).to_numpy()
    _, experience, _ = old.replay._recipe(pins)
    folds = {}
    for year in (*range(2009, 2015), *ref.FIT_YEARS):
        frame, p, _ = ref._historical(rows, base, evidence, year)
        take = years == year
        pd.testing.assert_frame_equal(frame[v1.KEYS], rows.loc[take, v1.KEYS].reset_index(drop=True), check_exact=True)
        folds[year] = old.Fold(frame, p, heads[take], np.zeros((len(p), 8)))

    def combine(selected):
        return old._assemble([folds[year] for year in selected])

    parent_fit = old._fit_earlier_base(combine(clock.OLD_FIT), experience)
    older_v2 = [old._rebased(folds[year], old._fit_earlier_base(combine(range(2009, year)), experience))
                for year in research.OLD_TRAIN]
    earlier_clock = research._fit_clock(old._assemble(older_v2))
    development = research._clock_baseline(combine(ref.FIT_YEARS), parent_fit, earlier_clock)
    path = v1._manifest_file(ref.DATA, dataset, "history.parquet")
    history = pd.read_parquet(path, columns=research.HISTORY_COLUMNS)
    ratings = research._opponent_strength(history, pd.Index(development.rows.horse_id.unique()))
    design = research._form(ratings, development.rows, archive)
    key = RECIPE["family"], RECIPE["weight"], RECIPE["penalty"]
    return _coefficients(research._fit(development, design, (key,))[key])


def _replay(dataset, parent, parent_inputs, fitted, report, expected, pins):
    adoption = research.adoption
    publisher = adoption.publisher
    paper = dataset["original_morning_manifest"]
    path = research.previous.replay._hashed(Path(paper["path"]), paper["sha256"], pins)
    manifest = publisher.rank._manifest(path, "jrdb-morning-dataset-v1")
    days = sorted(expected.race_date.unique())
    raw_members = adoption._morning_raw(manifest, days)
    receipts, parts, missing_checked = {}, [], False
    for stamp in days:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        raw = publisher.morning.build_features(day, raw_members[stamp], cutoff)
        rows = raw.loc[raw.track_code.eq(3) & raw.entry_status.eq("started")].sort_values(
            ["race_date", "race_id", "horse_number"], kind="stable").reset_index(drop=True)
        previous = []
        args = ROOT, parent, parent_inputs, fitted
        start = monotonic()
        p, proof = _predict(*args, rows, day, cutoff, on_v3=lambda value, _, target=previous: target.append(value))
        print(f"Replayed {stamp} with v4 in {monotonic() - start:.2f}s", flush=True)
        common.require(not proof["fallback_races"] and len(previous) == 1, "OBSTACLE_FORM_SAVED_FALLBACK")
        receipt = {"cutoff": cutoff.isoformat(), "recent_formal_sed": proof["recent_formal_sed"],
                   "races": int(rows.race_id.nunique()), "runners": len(rows)}
        common.require(receipt == report["morning_input_receipts"][stamp], "OBSTACLE_FORM_SAVED_RECEIPTS")
        receipts[stamp] = receipt
        # A counterfactual JRA odds snapshot cannot change any of the probabilities.
        shocked = rows.assign(win_odds=99.9, place_odds=9.9, place_low=1.2, place_high=101.)
        shock, _ = _predict(*args, shocked, day, cutoff)
        np.testing.assert_array_equal(shock, p)
        if not missing_checked and rows.race_id.nunique() > 1:
            affected = rows.race_id.eq(rows.race_id.iloc[0]).to_numpy()
            malformed = rows.assign(venue_code=rows.venue_code.mask(affected))
            actual = []
            checked, failed = _predict(*args, malformed, day, cutoff,
                                       on_v3=lambda value, _, target=actual: target.append(value))
            np.testing.assert_array_equal(checked[affected], actual[0][affected])
            np.testing.assert_array_equal(checked[~affected], p[~affected])
            common.require(set(failed["fallback_races"]) == set(rows.race_id[affected]), "OBSTACLE_FORM_FALLBACK_SCOPE")
            clean_parent = v3.predict(ROOT, parent, rows, day, cutoff)[1]
            ratings, clocks, starts = _production_form(ROOT, rows, day, cutoff, parent_inputs[2], parent, clean_parent)
            starts = np.where(affected, np.nan, starts)
            checked, failed = _apply(rows, previous[0], fitted, form=(ratings, clocks), jump_starts=starts)
            np.testing.assert_array_equal(checked[affected], previous[0][affected])
            np.testing.assert_array_equal(checked[~affected], p[~affected])
            common.require(set(failed) == set(rows.race_id[affected]), "OBSTACLE_FORM_REQUIRED_INPUT_FALLBACK_SCOPE")
            history_absent, failures = _apply(rows, previous[0], fitted)
            np.testing.assert_array_equal(history_absent, previous[0])
            common.require(set(failures) == set(rows.race_id), "OBSTACLE_FORM_HISTORY_FALLBACK_SCOPE")
            missing_checked = True
        parts.append(rows[v1.KEYS].assign(**{f"{tag}_{key}": values[:, i]
                                             for tag, values in (("baseline", previous[0]), ("candidate", p))
                                             for i, key in enumerate(serving.PROBABILITIES)}))
    rows = pd.concat(parts, ignore_index=True)
    pd.testing.assert_frame_equal(rows[v1.KEYS], expected[v1.KEYS], check_exact=True)
    heads = serving.PROBABILITIES
    base, candidate = (rows[[f"{tag}_{head}" for head in heads]].to_numpy() for tag in ("baseline", "candidate"))
    np.testing.assert_array_equal(base, expected[[f"v3_{head}" for head in heads]].to_numpy())
    research_values = expected[[f"{RULE[:12]}_{head}" for head in heads]].to_numpy()
    np.testing.assert_allclose(candidate, research_values, atol=1e-12, rtol=0.)
    common.require(missing_checked and len(rows) == 65 and rows.race_id.nunique() == 6, "OBSTACLE_FORM_SAVED_ROSTER")
    return rows, receipts, float(np.max(np.abs(candidate - research_values)))


@threadpool_limits.wrap(limits=1)
def prepare(output):
    store = ArtifactStore(Path(output).resolve())
    pins = {}
    report, expected = _study(pins)
    base, _, evidence, dataset = research.ref._paths(pins)
    parent = research.ref._read_input(v3.release_path(ROOT), "release_sha", pins)
    parent_inputs = v3.verify_release(ROOT, parent)
    common.require(parent["release_sha"] == PARENT_SHA and parent["base_release_sha"] == base["release_sha"]
                   and v1._manifest_file(research.ref.DATA, dataset, "history.parquet").name == "history.parquet"
                   and base["files"]["history.parquet"] == dataset["files"]["history.parquet"]["sha256"],
                   "OBSTACLE_FORM_TRAINING_PARENT")
    fitted = _refit(dataset, base, evidence, parent_inputs[2], pins)
    print("Rebuilt the selected opponent and obstacle form matrix", flush=True)
    forecasts, cutoffs, drift = _replay(dataset, parent, parent_inputs, fitted, report, expected, pins)
    store.write_json("coefficients.json", {"recipe": RECIPE, "matrix": fitted.tolist()})
    store.write_parquet("morning-predictions.parquet", forecasts)
    evaluation = common.seal({
        "approved": True, "parent_release_sha": PARENT_SHA, "research_sha": RESEARCH_SHA,
        "saved_morning_reproduced": True, "maximum_probability_delta": drift,
        "saved_morning_races": int(forecasts.race_id.nunique()), "saved_morning_runners": len(forecasts),
        "saved_morning_cutoffs": cutoffs, "market_perturbation_invariant": True,
        "invalid_field_exact_v3": True, "history_unavailable_exact_v3": True,
        "missing_v4_input_exact_v3": True,
        "selection_sha": report["selection_sha"], "source_pins": pins,
        "holdouts": {name: row[RULE] for name, row in report["reports"].items()},
    }, "evaluation_sha")
    store.write_json("evaluation.json", evaluation)
    path = store.write_json("manifest.json", common.seal({
        "model": MODEL, "track_code": 3, "model_year": parent["model_year"], "source": "jrdb",
        "recipe": RULE, "features": list(research.FAMILIES[:-1]), "target_market_prices_used": False,
        "parent_release_sha": PARENT_SHA, "base_release_sha": base["release_sha"],
        "idm_release_sha": parent["parent_release_sha"], "training_cutoff": parent["training_cutoff"],
        "evaluation_sha": evaluation["evaluation_sha"], "history_lag_days": src.LAG_DAYS,
        "code_sha": _code_pins(), "files": {name: common.file_sha(store.root / name) for name in FILES},
    }, "release_sha"))
    verify_release(ROOT, v1._read(path, "release_sha"), directory=store.root)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(prepare(parser.parse_args().output), flush=True)
