"""Isolate saved-morning versus retrospective obstacle inputs on the identical fields."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_hurdle_locked_candidate_replay as old
from . import stable_hurdle_three_year_form_campaign as campaign
from . import stable_hurdle_three_year_form_features as form
from . import stable_hurdle_three_year_projection as projection

c, study, deploy = campaign.c, campaign.study, old.deploy
prior, src, finalist = campaign.prior, form.src, study.finalist
KEYS, LABELS, HEADS = old.KEYS, old.LABELS, old.HEADS
ROOT = study.baseline.ref.ROOT
OUT = ROOT / "stable-hurdle-same-race-morning-gap-20261204-v1"
BASE, NEW = "adopted", "fixed"
FIELDS = (BASE, NEW)
CASES = ("saved", "archive", "saved_plus_reconciled_history")
RECOVERY_DAYS = (date(2026, 11, 7), date(2026, 11, 8))


def _read(path, key, pins):
    return study.baseline.risk.reference._read(path, key, pins)


def _parquet(folder, name, sha, pins):
    return study.baseline.risk.reference._parquet(folder / name, sha, pins)


def _fitted(root, files, pins):
    paths = {}
    for key, digest in files.items():
        path = root / key
        c.require(c.file_sha(path) == digest, "HURDLE_MORNING_GAP_MODEL_HASH")
        pins[str(path)] = digest
        paths[path.suffix] = path
    spec = c.read(paths[".json"])
    estimator = lgb.Booster(model_file=str(paths[".txt"]))
    c.require(
        not any("odds" in name for name in spec["numeric"]),
        "HURDLE_MORNING_GAP_SAME_DAY_ODDS_PREDICTOR",
    )
    return estimator, spec


def _sources(pins):
    study_root, candidate_root = prior.OUT, campaign.OUT
    base_report = _read(study_root / "report-100.json", "report_sha", pins)
    signed = _read(candidate_root / "report.json", "report_sha", pins)
    lock = _read(candidate_root / "confirmation-lock.json", "lock_sha", pins)
    feature_receipt = _read(
        candidate_root / "projection-receipt.json", "projection_sha", pins
    )
    r = _read(study_root / "official-obstacle-projections.json", "report_sha", pins)
    c.require(
        lock["lock_sha"] == signed["candidate_lock_sha"]
        and lock["frozen_working_chain"] == signed["working_chain"],
        "HURDLE_MORNING_GAP_CANDIDATE_NOT_LOCKED",
    )
    stored = _parquet(
        candidate_root,
        "official-features.parquet",
        feature_receipt["files"]["official-features.parquet"],
        pins,
    )
    actual_ids = {
        rid for rid, mode in r["projection_modes"].items() if mode == "saved_morning"
    }
    saved = stored.loc[stored.race_id.isin(actual_ids)].reset_index(drop=True)
    c.require(
        saved.race_id.nunique() == 6 and len(saved) == 65,
        "HURDLE_MORNING_GAP_POPULATION",
    )
    baseline = _fitted(
        study_root, base_report["baseline_actual_refits"]["2026-07-01"]["files"], pins
    )
    parent = campaign.BASE
    alternatives = []
    for step in lock["frozen_working_chain"]:
        index = step["round"] - 1
        entry = signed["rounds"][index]
        report = _read(candidate_root / entry["path"], "report_sha", pins)
        c.require(
            report["report_sha"] == entry["report_sha"]
            and step["prior"] == parent
            and report["next_reference"] == step["next"],
            "HURDLE_MORNING_GAP_CANDIDATE_CHAIN",
        )
        alternative = _fitted(
            candidate_root, report["fit"]["2026-07-01"]["files"], pins
        )
        alternatives.append((int(step["next"].split("-")[-1]) / 100, alternative))
        parent = step["next"]
    c.require(
        parent == signed["final_reference"] and alternatives,
        "HURDLE_MORNING_GAP_FINAL_CANDIDATE",
    )
    before_control = _parquet(
        study_root,
        "original-predictions.parquet",
        base_report["baseline_predictions_sha"],
        pins,
    )
    record = _read(
        candidate_root
        / signed["rounds"][lock["frozen_working_chain"][-1]["round"] - 1]["path"],
        "report_sha",
        pins,
    )
    before_trial = _parquet(
        candidate_root / signed["final_reference"].rsplit("-", 1)[0],
        "predictions.parquet",
        record["predictions_sha"],
        pins,
    )
    return (
        saved,
        (baseline, alternatives),
        (before_control, before_trial, parent),
        actual_ids,
        signed,
    )


def _model(rows, models):
    baseline, alternatives = models
    price = prior._predict(baseline[0], rows, baseline[1])
    candidate = price.copy()
    for weight, (tree, specification) in alternatives:
        variant = prior._predict(tree, rows, specification)
        candidate += weight * (variant - candidate)
    return {BASE: price, NEW: candidate}


def _form_ready(history, cards, target):
    records = history.copy()
    records["quality"] = (
        (1 - (records.finish_order - 1) / (records.field_size - 1)).clip(0, 1).fillna(0)
    )
    return form.FormProjection(
        records, cards[[*KEYS, *form.IDS]], set(target.horse_id)
    ).project(target)


def _reconciled_history(pins):
    data = prior.OFFICIAL
    inventory = _read(data / "report.json", "report_sha", pins)
    runners = _parquet(
        data, "runners.parquet", inventory["files"]["runners.parquet"], pins
    )
    parts, checks = [], []
    table, evidence = src.long_dataset._inventory(src.ROOT, *RECOVERY_DAYS)
    for day in RECOVERY_DAYS:
        (entry,) = table[day]["SED"]
        member = src.long_dataset._member(src.ROOT, entry, day)
        data = src._history_frame(src.sed_history(member))
        target = runners.loc[
            runners.race_date.eq(day.isoformat())
            & runners.result_status.isin(src.STARTED)
        ]
        columns = [*KEYS, "result_status", "finish_order"]
        study.baseline._align(data.sort_values(KEYS), target.sort_values(KEYS), columns)
        c.require(
            not src.morning.has_formal_details(member),
            "HURDLE_MORNING_GAP_ALREADY_FORMAL_HISTORY",
        )
        parts.append(data)
        checks.append(
            {
                "date": day.isoformat(),
                "raw": src.morning.reference(member),
                "races": int(data.race_id.nunique()),
                "runners": len(data),
                "obstacle_races": int(
                    data.loc[data.track_code.eq(3), "race_id"].nunique()
                ),
                "status_finish_matches_entire_official_roster": True,
                "formal_section_details_missing": True,
            }
        )
    return pd.concat(parts, ignore_index=True), checks, evidence


def _late_history(need, late, old_history, old_clock, clock):
    fold, marks, proof = [], [], []
    for day, by_kind in sorted(late.items()):
        if day > need:
            continue
        options = [
            m for m in by_kind.get("SED", ()) if src.morning.has_formal_details(m)
        ]
        if not options:
            continue
        member = min(options, key=lambda m: (m.acquired_at or "", m.source_id))
        h = src._history_frame(src.sed_history(member))
        fold.append(h)
        winners = h.loc[h.track_code.eq(3) & h.result_status.eq("finished")]
        marks.extend(clock.decode_finishers(member, clock.keys(winners)))
        proof.append(src.morning.reference(member))
    history = pd.concat([old_history, *fold], ignore_index=True)
    ranked_clock = (
        pd.concat([old_clock, clock.enrich(marks)], ignore_index=True)
        if marks
        else old_clock
    )
    return history, ranked_clock, proof


def _base_features(card, mark, history, clocks, frozen_clock=None):
    entries = card.copy()
    entries["carried_weight"] = pd.to_numeric(entries.carried_weight, errors="raise")
    predicted = src.project(entries, history)
    predicted = study.base.RouteHistory(history).project(predicted)
    predicted = finalist._kyi(predicted, mark)
    if frozen_clock is None:
        module = finalist.clock_release
        value = module.clock.project(predicted, clocks)[
            :, module.RECIPE["clock_version"]
        ]
        predicted = predicted.assign(**dict(zip(finalist.CLOCK, value.T, strict=True)))
    else:
        predicted = predicted.merge(
            frozen_clock[[*KEYS, *finalist.CLOCK]], on=KEYS, validate="one_to_one"
        )
    return pd.concat([predicted, finalist._collateral(predicted, history)], axis=1)


def _archive_cards(day, archived, joined, card):
    participants = {
        str(rid): rows for rid, rows in joined.groupby("race_id", sort=False)
    }
    entries, compare, admitted, rejected = projection._read_card(
        day, archived, participants
    )
    proven = set(admitted)
    spare = card.loc[~card.race_id.isin(proven)]
    if not spare.empty:
        entries += spare[src.ENTRY].to_dict("records")
        compare += spare[[*KEYS, "idm", *finalist.indices.KYI]].to_dict("records")

    def ordered(frame):
        return (
            pd.DataFrame(frame)
            .sort_values([*KEYS[:2], "horse_number"], kind="stable")
            .reset_index(drop=True)
        )

    reconstructed, marks = ordered(entries), ordered(compare)
    for n in ("idm", *finalist.indices.KYI):
        marks[n] = pd.to_numeric(marks[n], errors="coerce")
    study.baseline._align(reconstructed, card)
    return reconstructed, marks, admitted, rejected


def _shift(
    pins,
    model,
    root,
    parent,
    loaded,
    coefficients,
    source_release,
    raw,
    stamp,
    cutoff,
    cases,
):
    features, first, source_proof = deploy.v2._base_prediction(
        root, source_release, raw, stamp, cutoff
    )
    args = root, parent, loaded, coefficients
    actual, proof = deploy._predict(*args, raw, stamp, cutoff)
    predictions = {"installed_v1": first, "installed_v7": actual}
    fallback = {"installed_v7": proof["fallback_races"]}
    invariant = False
    for key, rows in cases.items():
        for model_name, p in _model(rows, model).items():
            tag = f"{key}_{model_name}"

            def use_base(folder, release, entries, on_date, at):
                c.require(
                    folder == root
                    and release == source_release
                    and on_date == stamp
                    and at == cutoff,
                    "HURDLE_MORNING_GAP_CORRECTION_SCOPE",
                )
                study.baseline._align(raw, entries)
                return features.copy(), p.copy(), source_proof.copy()

            with patch.object(deploy.v2, "_base_prediction", use_base):
                corrected, bound = deploy._predict(*args, raw, stamp, cutoff)
                if not invariant:
                    changed, _ = deploy._predict(
                        *args, raw.assign(**deploy.PRICE_MUTATION), stamp, cutoff
                    )
                    np.testing.assert_array_equal(corrected, changed)
                    invariant = True
            c.require(
                bound["recent_formal_sed"] == proof["recent_formal_sed"],
                "HURDLE_MORNING_GAP_CORRECTION_SOURCE_DRIFT",
            )
            fallback[tag] = bound["fallback_races"]
            predictions[tag] = p
            predictions[f"{tag}_v7"] = corrected
    return predictions, fallback, proof["recent_formal_sed"]


def _feature_diff(saved, target, columns):
    tests = {}
    for name in columns:
        a, b = (rows[name].to_numpy(float, na_value=np.nan) for rows in (saved, target))
        x, y = np.isfinite(a), np.isfinite(b)
        diff = np.where(x & y, np.abs(a - b), 0)
        changed = (diff > 1e-10) | (x != y)
        if changed.any():
            tests[name] = {
                "changed": int(changed.sum()),
                "missing_saved": int((~x).sum()),
                "missing_other": int((~y).sum()),
                "mean_absolute_delta_complete": float(diff[x & y].mean())
                if (x & y).any()
                else None,
            }
    return tests


def _metrics(tape):
    comparisons = []
    for source in CASES:
        for stage in ("", "_v7"):
            comparisons.append((f"{source}_{NEW}{stage}", f"{source}_{BASE}{stage}"))
    for other in CASES[1:]:
        for who in FIELDS:
            for stage in ("", "_v7"):
                comparisons.append((f"{other}_{who}{stage}", f"saved_{who}{stage}"))
    for source in CASES:
        for who in FIELDS:
            comparisons.append((f"{source}_{who}_v7", f"{source}_{who}"))
    return {
        f"{a}__vs__{b}": old._score(tape, old._array(tape, a), old._array(tape, b))
        for a, b in comparisons
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(f).resolve()): c.file_sha(f)
        for f in (
            __file__,
            old.__file__,
            campaign.__file__,
            form.__file__,
            projection.__file__,
        )
    }
    saved, models, (control, challenger, name), saved_ids, report = _sources(pins)
    release = _read(deploy.release_path(deploy.ROOT), "release_sha", pins)
    parent, loaded, coeff = deploy.verify_release(deploy.ROOT, release)
    base_release = _read(
        deploy.serving.obstacle_release_path(deploy.ROOT), "release_sha", pins
    )
    p = deploy.v1._manifest_file(
        deploy.release_path(deploy.ROOT).parent, release, "morning-predictions.parquet"
    )
    install = _parquet(p.parent, p.name, c.file_sha(p), pins)
    dataset = study.baseline.ref.DATA
    data = _read(dataset / "manifest.json", "manifest_sha", pins)
    manifest_file = Path(data["original_morning_manifest"]["path"])
    c.require(
        c.file_sha(manifest_file) == data["original_morning_manifest"]["sha256"],
        "HURDLE_MORNING_GAP_AUTHENTIC_SOURCE",
    )
    pins[str(manifest_file)] = c.file_sha(manifest_file)
    researcher = deploy.v6.v5.risk.study.adoption
    raw_data = researcher.publisher.rank._manifest(
        manifest_file, "jrdb-morning-dataset-v1"
    )
    raw = researcher._morning_raw(raw_data, sorted(saved.race_date.unique()))
    historic, identity = form._read_inputs(pins)
    clock = finalist.clock_release.clock
    clock_file = study.baseline.serving.obstacle_clock_release_path(src.ROOT)
    c_doc = _read(clock_file, "release_sha", pins)
    _, _, old_clock = finalist.clock_release.verify_release(src.ROOT, c_doc)
    originals = _parquet(
        dataset, "history.parquet", data["files"]["history.parquet"]["sha256"], pins
    )
    restored, history_report, source_inventory = _reconciled_history(pins)
    late = projection._late_members()
    day_pieces, manifest, feature_stats = [], {}, {}
    dates = sorted(saved.race_date.unique())
    columns = list(
        dict.fromkeys(
            n
            for _, spec in [models[0], *(m for _, m in models[1])]
            for n in spec["numeric"]
        )
    )
    for stamp in dates:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(raw_data["days"][stamp]["cutoff"])
        target = saved.loc[saved.race_date.eq(stamp)].reset_index(drop=True)
        card = researcher.publisher.morning.build_features(day, raw[stamp], cutoff)
        card = (
            card.loc[card.race_id.isin(saved_ids) & card.entry_status.eq("started")]
            .sort_values([*KEYS[:2], "horse_number"])
            .reset_index(drop=True)
        )
        study.baseline._align(target, card)
        pre, pre_marks, archived, reused = _archive_cards(day, late[day], target, card)
        archives, archive_clock, archive_members = _late_history(
            day - timedelta(days=src.LAG_DAYS), late, originals, old_clock, clock
        )
        archive_core = _base_features(pre, pre_marks, archives, archive_clock)
        archive_rows = _form_ready(historic, pre, archive_core)
        previous, receipts = src.production_history(
            src.ROOT,
            day,
            cutoff,
            originals,
            archive_ready_at=datetime.fromisoformat(data["archive_ready_at"]),
        )
        known = restored.loc[
            restored.race_date.le((day - timedelta(days=src.LAG_DAYS)).isoformat())
        ]
        c.require(
            all(
                datetime.fromisoformat(s["raw"]["acquired_at"]) <= cutoff
                for s in history_report
            ),
            "HURDLE_MORNING_GAP_HISTORICAL_RECEIPT_LATE",
        )
        c.require(
            not set(previous.race_date).intersection(set(known.race_date)),
            "HURDLE_MORNING_GAP_ALREADY_ADMITTED",
        )
        merged = pd.concat([previous, known], ignore_index=True)
        marks = card[[*KEYS, "idm", *finalist.indices.KYI]]
        control_projection = _base_features(card, marks, previous, old_clock, target)
        initial = _form_ready(historic, card, control_projection)
        repaired_core = _base_features(card, marks, merged, old_clock, target)
        repaired = _form_ready(pd.concat([historic, known]), card, repaired_core)
        for n, observed in _model(target, models).items():
            np.testing.assert_allclose(
                _model(initial, models)[n], observed, atol=1e-12, rtol=0
            )
        cases = dict(zip(CASES, (target, archive_rows, repaired), strict=True))
        vectors, failed, original_sed = _shift(
            pins,
            models,
            deploy.ROOT,
            parent,
            loaded,
            coeff,
            base_release,
            card,
            day,
            cutoff,
            cases,
        )
        expected = install.loc[install.race_date.eq(stamp)]
        study.baseline._align(expected, target)
        np.testing.assert_array_equal(
            vectors["installed_v7"], old._array(expected, "candidate")
        )
        for n, tape, key in ((BASE, control, campaign.BASE), (NEW, challenger, name)):
            verified = tape.loc[tape.race_id.isin(set(target.race_id))].reset_index(
                drop=True
            )
            study.baseline._align(verified, target)
            np.testing.assert_array_equal(
                vectors[f"saved_{n}"], old._array(verified, key)
            )
        manifest[stamp] = {
            "cutoff": cutoff.isoformat(),
            "saved_races": target.race_id.nunique(),
            "later_kyi_by_race": archived,
            "used_saved_kyi_for_races": reused,
            "recent_sed_as_of": receipts,
            "recent_sed_v7": original_sed,
            "retrospective_sed": archive_members,
            "restored_rows": len(known),
            "target_horses_with_restored_races": int(
                target.horse_id.isin(known.horse_id).sum()
            ),
            "same_native_correction_context": True,
            "fallbacks": failed,
        }
        feature_stats[stamp] = {
            part: _feature_diff(target, cases[part], columns) for part in CASES[1:]
        }
        day_pieces.append(old._pack(target, vectors))
        print(stamp, target.race_id.nunique(), len(archived), len(reused), flush=True)
    predictions = pd.concat(day_pieces, ignore_index=True)
    outcome = store.write_parquet("same-race-predictions.parquet", predictions)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "frozen_candidate_report_sha": report["report_sha"],
                "frozen_candidate": name,
                "deployed_v7_sha": release["release_sha"],
                "deployed_v7_exact_reproduction": True,
                "same_races": int(predictions.race_id.nunique()),
                "runners": len(predictions),
                "source": pins,
                "verified": manifest,
                "history_omission": history_report,
                "omission_source_inventory": source_inventory,
                "features_changed": feature_stats,
                "diagnostic": "Retrospective history has intrinsic D−7 plus later original KYI where present. Missing later KYI reuses authentic saved original. For correction replay the authentic saved raw card, receipts and identical installed formulas/coefficients are held fixed; only base probabilities are replaced.",
                "confirmed_price_mutation_invariance": True,
                "analysis": _metrics(predictions),
                "prediction_sha": c.file_sha(outcome),
                "deployment_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
