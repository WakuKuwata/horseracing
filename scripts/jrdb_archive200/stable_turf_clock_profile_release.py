"""Serve the frozen JRDB turf clock and finishing-rank adjustment."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_forecast as publisher
from . import stable_obstacle_idm_release as rank_mass
from . import stable_turf_connection_release as v15
from . import stable_v15_clock_cutoff_profiles as research

ROOT, common, serving = v15.ROOT, v15.common, v15.serving
KEYS, HEADS = v15.KEYS, v15.HEADS
MODEL = "jrdb-stable-pl-600-turf-clockprofile80-dirt-incident35-v16"
ACTIVE_LINK = "turf_connection_release_sha"
PARENT_SHA = "88690f9face9341752062ade1bb7a0c4f8f004da3d7bf709538dfcaf34cd7d1f"
FORM_SHA = "06033d237029e4826d494dd3eb574f56daea8d1c4f691d2815ab321f96511595"
RULE = "b18ff06939df70c0"
RECIPE = {
    "family": "clock_quality_conditional_on_rank",
    "half_life": 300,
    "penalty": 0.025,
    "share": 0.80,
}
REPORT_SHA = "632529c14a023e7f610aa9c9f50f9819a96cbeeff69b49c04761b1ddf3409a29"
REVIEW_SHA = "6a31959fa99efeb8e60e0a5e43a0042223455130fac1fa5507c05b95986d3fb2"
STUDY = research.ROOT / "stable-v15-clock-cutoff-profiles-20261202-v1"
REVIEW = research.ROOT / "stable-v15-v7-improvement-review-20261202-v1/summary.json"
PREDICTIONS_FILE = "morning-predictions.parquet"
FILES = ("coefficients.json", "evaluation.json", PREDICTIONS_FILE)
TRAIN_END = "2025-12-31"
HISTORY_COLUMNS = [*KEYS, *research.FIELDS]
INPUT_CARD = [*KEYS, *research.CARD]


def release_path(root):
    return serving.artifact_root(Path(root)) / "releases" / MODEL / "manifest.json"


def _sealed(path, field):
    return common.sealed(common.read(path), field)


def _code_pins():
    paths = (
        __file__,
        v15.__file__,
        research.__file__,
        rank_mass.__file__,
        research.scoring.__file__,
        research.p.__file__,
        research.base.precedent.prior.__file__,
    )
    return {
        str(Path(path).resolve().relative_to(ROOT)): common.file_sha(Path(path))
        for path in paths
    }


def _coefficients(data):
    result = np.asarray(data["matrix"], dtype=float)
    common.require(
        data["rule"] == RULE
        and data["recipe"] == RECIPE
        and data["training_through"] == TRAIN_END
        and result.shape == (2, 4)
        and np.isfinite(result).all(),
        "TURF_CLOCK_PROFILE_COEFFICIENTS",
    )
    return result


def _archive(root, history_sha):
    manifest = serving.artifact_root(root) / "release/manifest.json"
    history = _sealed(manifest, "release_sha")
    path = manifest.with_name("form.parquet")
    common.require(
        history["release_sha"] == history_sha
        and history["files"][path.name] == FORM_SHA
        and common.file_sha(path) == FORM_SHA,
        "TURF_CLOCK_PROFILE_ARCHIVE_BINDING",
    )
    return history, path


def verify_release(root, release, *, directory=None):
    folder = release_path(root).parent if directory is None else Path(directory)
    common.require(
        _sealed(folder / "manifest.json", "release_sha") == release
        and release["model"] == MODEL
        and release["source"] == "jrdb"
        and release["target_market_prices_used"] is False
        and release["enabled_tracks"] == [1, 2]
        and release["rules"] == {"turf": RULE}
        and release["parent_release_sha"] == PARENT_SHA
        and release["archive_form_sha"] == FORM_SHA
        and release["history_lag_days"] == research.LAG
        and release["code_sha"] == _code_pins()
        and set(release["files"]) == set(FILES),
        "TURF_CLOCK_PROFILE_RELEASE",
    )
    files = {name: folder / name for name in FILES}
    common.require(
        all(
            common.file_sha(path) == release["files"][name]
            for name, path in files.items()
        ),
        "TURF_CLOCK_PROFILE_RELEASE_BYTES",
    )
    parent = _sealed(v15.release_path(root), "release_sha")
    evidence = _sealed(files["evaluation.json"], "evaluation_sha")
    common.require(
        parent["model"] == v15.MODEL
        and parent["release_sha"] == PARENT_SHA
        and parent["base_release_sha"] == release["base_release_sha"]
        and parent["history_release_sha"] == release["history_release_sha"]
        and parent["model_year"] == release["model_year"]
        and release["evaluation_sha"] == evidence["evaluation_sha"]
        and evidence["research_report_sha"] == REPORT_SHA
        and evidence["research_review_sha"] == REVIEW_SHA
        and evidence["same_day_odds_invariant"] is True
        and evidence["whole_field_fallback_verified"] is True
        and evidence["saved_morning"]["dirt"]["exact_v15"] is True
        and evidence["saved_morning"]["turf"]["max_candidate_error"] <= 1e-12
        and evidence["seasonal_2026"]["delta"]["winner_nll"] > 0,
        "TURF_CLOCK_PROFILE_EVIDENCE",
    )
    _archive(root, release["history_release_sha"])
    return files, _coefficients(common.read(files["coefficients.json"])), evidence


def _receipt_days(receipts, start, end, cutoff):
    days = set()
    for record in receipts:
        day = record["data_date"]
        acquired = datetime.fromisoformat(record["acquired_at"])
        available = datetime.fromisoformat(record["available_at"])
        common.require(
            record["kind"] == "SED"
            and start < day <= end
            and acquired <= available <= cutoff
            and day not in days
            and all(
                common.SHA.fullmatch(record[k])
                for k in ("source_id", "member_sha256", "archive_sha256")
            ),
            "TURF_CLOCK_PROFILE_FORMAL_RECEIPT",
        )
        days.add(day)
    return days


def _history(root, day, cutoff, history_sha, form, receipts):
    archive, path = _archive(root, history_sha)
    common.require(
        cutoff.tzinfo is not None
        and cutoff.astimezone(serving.JST).date() == day
        and datetime.fromisoformat(archive["archive_ready_at"]) <= cutoff,
        "TURF_CLOCK_PROFILE_ARCHIVE_ASOF",
    )
    end = day - timedelta(days=research.LAG)
    first = (day - timedelta(days=research.LOOKBACK)).isoformat()
    if form is None or receipts is None:
        originals = publisher._recent(end, cutoff)
        receipts = [publisher.morning.reference(member) for member in originals]
        frozen = pd.read_parquet(
            path,
            columns=HISTORY_COLUMNS,
            filters=[
                ("race_date", ">=", first),
                ("race_date", "<=", end.isoformat()),
            ],
        )
        additional = [
            publisher._result_fields(member)[0][HISTORY_COLUMNS] for member in originals
        ]
        form = pd.concat([frozen, *additional], ignore_index=True)
    earlier = _receipt_days(receipts, archive["archive_end"], end.isoformat(), cutoff)
    common.require(
        form.race_date.le(end.isoformat()).all()
        and set(form.loc[form.race_date.gt(archive["archive_end"]), "race_date"])
        <= earlier,
        "TURF_CLOCK_PROFILE_HISTORY_LAG",
    )
    return research._facts(
        form.loc[form.race_date.ge(first), HISTORY_COLUMNS]
    ), receipts


def apply(rows, sizes, incumbent, ledger, coefficients, *, parent_fallback=None):
    """Apply to complete turf fields and preserve byte-exact v15 elsewhere."""
    sizes = np.asarray(sizes)
    common.require(
        sizes.ndim == 1
        and sizes.dtype.kind in "iu"
        and (sizes >= 3).all()
        and sizes.sum() == len(rows)
        and incumbent.shape == (len(rows), 3),
        "TURF_CLOCK_PROFILE_GEOMETRY",
    )
    bounds = np.r_[0, sizes.cumsum()]
    ids = rows.race_id.to_numpy()
    tracks = pd.to_numeric(rows.track_code, errors="coerce").to_numpy(
        float, na_value=np.nan
    )
    common.require(
        np.array_equal(np.repeat(ids[bounds[:-1]], sizes), ids)
        and not rows[KEYS].duplicated().any()
        and len(set(ids[bounds[:-1]])) == len(sizes),
        "TURF_CLOCK_PROFILE_FIELD_CONTRACT",
    )
    values, held, changed = incumbent.copy(), {}, 0
    eligible, blocked = [], set(parent_fallback or ())
    for start, stop in pairwise(bounds):
        race = str(ids[start])
        track = tracks[start]
        if track not in (1, 2) or not (tracks[start:stop] == track).all():
            held[race] = "TURF_CLOCK_PROFILE_FIELD_TRACK"
        elif track == 1:
            if race in blocked:
                held[race] = "TURF_CLOCK_PROFILE_PARENT_FALLBACK"
            elif ledger is None:
                held[race] = "TURF_CLOCK_PROFILE_HISTORY_UNAVAILABLE"
            elif not (
                pd.to_numeric(rows.distance.iloc[start:stop], errors="coerce") > 0
            ).all():
                held[race] = "TURF_CLOCK_PROFILE_CARD_UNAVAILABLE"
            else:
                eligible.append((start, stop))
    if not eligible or ledger.empty:
        return values, held, changed
    indices = np.concatenate([np.arange(start, stop) for start, stop in eligible])
    turf_sizes = np.array([stop - start for start, stop in eligible])
    panel = SimpleNamespace(
        starts=np.r_[0, turf_sizes.cumsum()[:-1]],
        sizes=turf_sizes,
        races=np.repeat(np.arange(len(eligible)), turf_sizes),
    )
    features = research._features(panel, rows.iloc[indices][INPUT_CARD], ledger)
    effects = features[RECIPE["half_life"]][RECIPE["family"]] @ coefficients
    for (start, stop), offset in zip(eligible, panel.starts, strict=True):
        before = incumbent[start:stop]
        common.require(
            rank_mass._valid_forecast(before), "TURF_CLOCK_PROFILE_PARENT_PROBABILITIES"
        )
        shift = effects[offset : offset + stop - start]
        if not np.any(shift):
            continue
        alternative = rank_mass._balanced(before, shift)
        if alternative is not None:
            candidate = before + RECIPE["share"] * (alternative - before)
            if rank_mass._valid_forecast(candidate):
                values[start:stop] = candidate
                changed += int(np.max(np.abs(candidate - before)) > 1e-12)
                continue
        held[str(ids[start])] = "TURF_CLOCK_PROFILE_ADJUSTMENT_INVALID"
    return values, held, changed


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
    form=None,
    history_receipts=None,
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
        and parent["model_version"] == v15.MODEL
        and active[ACTIVE_LINK]
        == parent["release_sha"]
        == release["parent_release_sha"]
        and active["base_release_sha"]
        == parent["base_release_sha"]
        == release["base_release_sha"]
        and rows.race_date.eq(day.isoformat()).all(),
        "TURF_CLOCK_PROFILE_ACTIVE_BINDING",
    )
    _, coefficients, _ = verify_release(root, release, directory=folder)
    ledger, receipts = None, []
    if rows.track_code.eq(1).any():
        try:
            ledger, receipts = _history(
                root,
                day,
                cutoff,
                release["history_release_sha"],
                form,
                history_receipts,
            )
        except (ValueError, OSError, KeyError, TypeError):
            # Failure in this additional source retains the already computed v15 field.
            pass
    values, held, changed = apply(
        rows, sizes, incumbent, ledger, coefficients, parent_fallback=parent_fallback
    )
    if on_fallback is not None:
        on_fallback(held)
    if on_proof is not None:
        on_proof(
            {
                "candidate": RULE,
                "parent_release_sha": PARENT_SHA,
                "form_release_sha": release["history_release_sha"],
                "archive_form_sha": FORM_SHA,
                "formal_sed": receipts,
                "changed_fields": {"turf": changed, "dirt": 0},
                "held_at_v15": sorted(held),
            }
        )
    return values


def _research(pins):
    evidence = {}
    for name, path, field in (
        ("report", STUDY / "report.json", "report_sha"),
        ("registration", STUDY / "registration.json", "registration_sha"),
        ("selection", STUDY / "turf-selection.json", "selection_sha"),
        ("review", REVIEW, "summary_sha"),
    ):
        evidence[name] = _sealed(path, field)
        pins[str(path)] = common.file_sha(path)
    report, registration, selection, review = evidence.values()
    outcome = report["results"]["turf"]
    scores = outcome["results"][RULE]
    common.require(
        report["report_sha"] == REPORT_SHA
        and report["release_sha"] == registration["release_sha"] == PARENT_SHA
        and report["registration_sha"] == registration["registration_sha"]
        and review["summary_sha"] == REVIEW_SHA
        and review["turf_selected_candidate"]["id"] == RULE
        and report["same_day_odds_mutation_bitwise_invariant"] is True
        and registration["same_day_odds_input"] is False
        and selection["selection_sha"] == outcome["selection_sha"]
        and selection["select"] == "2022 H2"
        and RULE in selection["frozen"]
        and outcome["frozen_pass"] == [RULE]
        and registration["rules"][RULE] == RECIPE
        and common.digest(RECIPE)[:16] == RULE
        and scores["teacher"]["races"] == 3140
        and scores["morning"]["races"] == 56
        and all(scores[y]["all_three_improved"] for y in ("teacher", "morning", "2025"))
        and scores["2026"]["delta"]["winner_nll"] > 0,
        "TURF_CLOCK_PROFILE_FROZEN_EVIDENCE",
    )
    predictions = STUDY / "turf-frozen-predictions.parquet"
    pins[str(predictions)] = common.file_sha(predictions)
    common.require(
        pins[str(predictions)] == outcome["prediction_sha"],
        "TURF_CLOCK_PROFILE_RESEARCH_VECTORS",
    )
    return (
        pd.read_parquet(predictions, filters=[("cohort", "==", "morning")]),
        scores,
        outcome["saved_source"],
    )


def _train(parent, pins):
    root = research.base.DIRECTORY
    report_path = root / "report.json"
    report = _sealed(report_path, "report_sha")
    pins[str(report_path)] = common.file_sha(report_path)
    tape = root / "turf-archive.parquet"
    pins[str(tape)] = common.file_sha(tape)
    common.require(
        report["flat_release_sha"] == parent["release_sha"]
        and pins[str(tape)] == report["output_file_sha"][tape.name],
        "TURF_CLOCK_PROFILE_TRAINING_TAPE",
    )
    train = research.p.Panel(
        pd.read_parquet(tape, filters=[("race_date", "<=", TRAIN_END)])
    )
    cards, _, _, original = research.source._sources(pins)
    _, form_path = _archive(ROOT, parent["history_release_sha"])
    form = pd.read_parquet(
        form_path,
        columns=HISTORY_COLUMNS,
        filters=[
            ("race_date", ">=", "2020-07-01"),
            ("race_date", "<=", TRAIN_END),
        ],
    )
    design = research._features(
        train, research._attach(train, cards, "turf"), research._facts(form)
    )
    coefficients = research.scoring._fit(
        train,
        design[RECIPE["half_life"]][RECIPE["family"]],
        "runner_calibrated",
        RECIPE["penalty"],
    )
    return coefficients, original


def _replay(parent, coefficients, manifest, expected, saved_receipts):
    path = v15.release_path(ROOT).with_name(PREDICTIONS_FILE)
    common.require(
        common.file_sha(path) == parent["files"][path.name],
        "TURF_CLOCK_PROFILE_V15_VECTORS",
    )
    prior_names = [f"v15_{head}" for head in HEADS]
    result_names = [f"candidate_{head}" for head in HEADS]
    rows = research.base.precedent._order(pd.read_parquet(path)).rename(
        columns=dict(zip(result_names, prior_names, strict=True))
    )
    stamps = sorted(rows.race_date.unique())
    originals = research.source.form_study._morning_raw(manifest, stamps)
    parts, changed = [], 0
    for stamp, block in rows.groupby("race_date", sort=True):
        day = datetime.fromisoformat(stamp).date()
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        raw = publisher.morning.build_features(day, originals[stamp], cutoff)
        card = block[KEYS].merge(
            raw[INPUT_CARD], on=KEYS, validate="one_to_one", how="left"
        )
        common.require(
            card.track_code.eq(
                block.surface.map({"turf": 1, "dirt": 2}).to_numpy()
            ).all(),
            "TURF_CLOCK_PROFILE_MORNING_CARD",
        )
        ledger, refs = _history(
            ROOT, day, cutoff, parent["history_release_sha"], None, None
        )
        common.require(
            {"cutoff": cutoff.isoformat(), "formal_sed": refs} == saved_receipts[stamp],
            "TURF_CLOCK_PROFILE_SAVED_RECEIPT",
        )
        sizes = card.groupby(KEYS[:2], sort=False, observed=True).size().to_numpy()
        incumbent = block[prior_names].to_numpy(float)
        candidate, held, count = apply(card, sizes, incumbent, ledger, coefficients)
        common.require(not held, "TURF_CLOCK_PROFILE_MORNING_FALLBACK")
        mutant = card.assign(
            win_odds=912.0,
            place_odds=25.1,
            place_low=3.2,
            place_high=100.2,
            odds10_win=9.4,
            market_rank=2,
        )
        mutated, _, _ = apply(mutant, sizes, incumbent, ledger, coefficients)
        np.testing.assert_array_equal(mutated, candidate)
        rid = card.loc[card.track_code.eq(1), "race_id"].iloc[0]
        fallback, reasons, _ = apply(
            card, sizes, incumbent, ledger, coefficients, parent_fallback={rid: "test"}
        )
        target = card.race_id.eq(rid).to_numpy()
        np.testing.assert_array_equal(fallback[target], incumbent[target])
        np.testing.assert_array_equal(fallback[~target], candidate[~target])
        common.require(
            reasons == {rid: "TURF_CLOCK_PROFILE_PARENT_FALLBACK"},
            "TURF_CLOCK_PROFILE_REPLAY_FALLBACK",
        )
        missing, _, _ = apply(card, sizes, incumbent, None, coefficients)
        np.testing.assert_array_equal(missing, incumbent)
        parts.append(block.assign(**dict(zip(result_names, candidate.T, strict=True))))
        changed += count
        print(stamp, len(sizes), flush=True)
    replay = pd.concat(parts, ignore_index=True)
    turf = replay.loc[replay.surface.eq("turf")]
    dirt = replay.loc[replay.surface.eq("dirt")]
    want = turf[KEYS].merge(
        expected, on=KEYS, how="outer", validate="one_to_one", indicator=True
    )
    common.require(
        want["_merge"].eq("both").all() and len(turf) == len(want),
        "TURF_CLOCK_PROFILE_RESEARCH_KEY_PARITY",
    )
    want = turf[KEYS].merge(expected, on=KEYS, how="left", validate="one_to_one")
    np.testing.assert_array_equal(
        turf[prior_names].to_numpy(float), want[HEADS].to_numpy(float)
    )
    candidate = turf[result_names].to_numpy(float)
    target = want[[f"{RULE}_{head}" for head in HEADS]].to_numpy(float)
    np.testing.assert_allclose(candidate, target, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(
        dirt[result_names].to_numpy(float), dirt[prior_names].to_numpy(float)
    )
    coverage = {
        "turf": dict(
            races=int(turf.race_id.nunique()),
            rows=len(turf),
            changed_races=changed,
            max_candidate_error=float(np.max(np.abs(candidate - target))),
        ),
        "dirt": dict(
            races=int(dirt.race_id.nunique()),
            rows=len(dirt),
            changed_races=0,
            max_candidate_error=0.0,
            exact_v15=True,
        ),
    }
    common.require(
        [(coverage[s]["races"], coverage[s]["rows"]) for s in ("turf", "dirt")]
        == [(56, 831), (60, 849)]
        and changed > 0,
        "TURF_CLOCK_PROFILE_REPLAY_ROSTER",
    )
    return replay, coverage


@threadpool_limits.wrap(limits=1)
def prepare(output):
    store = ArtifactStore(Path(output).resolve())
    parent_path = v15.release_path(ROOT)
    parent = _sealed(parent_path, "release_sha")
    common.require(
        parent["release_sha"] == PARENT_SHA, "TURF_CLOCK_PROFILE_STAGE_PARENT"
    )
    v15.verify_release(ROOT, parent)
    pins = {str(parent_path): common.file_sha(parent_path)}
    expected, scores, receipts = _research(pins)
    coefficients, manifest = _train(parent, pins)
    replay, saved = _replay(parent, coefficients, manifest, expected, receipts)
    store.write_parquet(PREDICTIONS_FILE, replay)
    store.write_json(
        "coefficients.json",
        {
            "rule": RULE,
            "recipe": RECIPE,
            "training_through": TRAIN_END,
            "matrix": coefficients.tolist(),
        },
    )
    evidence = common.seal(
        {
            "research_report_sha": REPORT_SHA,
            "research_review_sha": REVIEW_SHA,
            "same_day_odds_invariant": True,
            "whole_field_fallback_verified": True,
            "turf_teacher": scores["teacher"],
            "turf_morning": scores["morning"],
            "seasonal_2026": scores["2026"],
            "saved_morning": saved,
            "formal_receipts": receipts,
            "input_sha": pins,
        },
        "evaluation_sha",
    )
    store.write_json("evaluation.json", evidence)
    release = common.seal(
        {
            "model": MODEL,
            "source": "jrdb",
            "target_market_prices_used": False,
            "model_year": parent["model_year"],
            "enabled_tracks": [1, 2],
            "rules": {"turf": RULE},
            "parent_release_sha": PARENT_SHA,
            "base_release_sha": parent["base_release_sha"],
            "history_release_sha": parent["history_release_sha"],
            "archive_form_sha": FORM_SHA,
            "history_lag_days": research.LAG,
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
