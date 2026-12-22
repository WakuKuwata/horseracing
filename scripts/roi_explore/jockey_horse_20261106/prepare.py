"""Append one fixed rider-horse familiarity bundle to immutable V84 inputs."""
# ruff: noqa: E402 -- features constrains native threads before numerical imports.
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


F = module("jockey_horse_feature_builder", HERE / "features.py")
D = module("jockey_horse_dependencies", HERE.parent / "first3f_scarcity_recheck_20261103/dependencies.py")
import numpy as np
import pandas as pd

V = ROOT / "artifacts/track-variant-20261104"
OUT = ROOT / "artifacts/jockey-horse-20261106"
PLAN = ROOT / "docs/plan/jockey-horse-20261106.md"
HISTORY = ROOT / "artifacts/speed-state-20261104"
UNIT = ROOT / "artifacts/jockey-horse-feature-unit-20261106"
KEYS, EXTRA = F.KEYS, F.EXTRA
COHORTS = {"long": ("prepared-input.parquet", 918187, 64701),
    "judged389": ("replay-judged389.parquet", 5254, 389),
    "nearpost21": ("replay-nearpost21.parquet", 265, 21)}
CONFIG = {"features": F.CONFIG, "parent": "fixed track-variant20261104 V84 original inputs",
    "observations": 747430, "history": "all saved STARTED appearances; rider and horse IDs only, no historical outcome/clock/odds used",
    "target_context": "long exact entry/key/day reconstruction; replay saved raw jockey_id takes priority",
    "cohorts": {c: {"file": n, "rows": r, "races": k} for c, (n, r, k) in COHORTS.items()},
    "new_feature_dtype": "float64", "original_columns": "all values/dtypes/order/float bits unchanged; append4plusLAST only",
    "float64_independent_tolerance": 1e-10, "float32_agreement": "diagnostic only; count,maxabs,ULP; no hard ULP bound",
    "source_and_input_freeze": "before reading numerical arrays; verify unchanged after saving",
    "new_booster_fits": 0, "new_regression_fits": 0, "new_db_queries": 0, "new_external_requests": 0,
    "can_adopt": False, "eligible_for_verdict": False, "untouched_holdout": False}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False, default=str)
        stream.write("\n")


def save(path, frame):
    with Path(path).open("xb") as stream:
        frame.to_parquet(stream, index=False)


def verify_mapping(values, base=ROOT):
    for name, expected in values.items():
        path = (base / name).resolve()
        if not path.is_relative_to(ROOT) or sha(path) != expected:
            raise ValueError(f"Parent/source/input SHA changed: {path}")


def parent_evidence():
    complete, protocol = read(V / "completion-validation.json"), read(V / "protocol.json")
    if (complete["status"] != "PASS" or complete["independent_preflight"] != "PASS"
            or complete["independent_full"] != "PASS" or complete["saved_body_selfcheck"] != "PASS"
            or complete["protocol_sha256"] != sha(V / "protocol.json")
            or complete["can_adopt"] or complete["eligible_for_verdict"]):
        raise ValueError("Original V84 complete/independent provenance differs")
    if read(V / "protocol-sha256.json")["sha256"] != sha(V / "protocol.json"):
        raise ValueError("Original V84 protocol sidecar differs")
    verify_mapping(protocol["input_and_source_sha256"])
    verify_mapping(read(V / "completion-output-sha256.json"))
    verify_mapping(read(V / "frozen-source-sha256.json"), V)
    summary = read(V / "input-summary.json")
    if summary["status"] != "PASS" or summary["observations"] != CONFIG["observations"]:
        raise ValueError("Original V observation pool differs")
    verify_mapping(summary["prepared_sha256"], V)
    for cohort, (_, rows, race_count) in COHORTS.items():
        if summary["cohorts"][cohort]["rows"] != rows or summary["cohorts"][cohort]["races"] != race_count:
            raise ValueError("Original V cohort receipt differs")
    paths = [V / n for n in ("completion-validation.json", "protocol.json", "protocol-sha256.json",
        "completion-output-sha256.json", "frozen-source-sha256.json", "input-summary.json")]
    paths += [ROOT / n for n in protocol["input_and_source_sha256"]]
    paths += [ROOT / n for n in read(V / "completion-output-sha256.json")]
    paths += [V / n for n in read(V / "frozen-source-sha256.json")]
    paths += [V / n for n in summary["prepared_sha256"]]
    return sorted(set(paths))


def source_paths():
    return sorted(set([Path(__file__), Path(F.__file__), Path(D.__file__), PLAN,
        ROOT / "scripts/tests/test_jockey_horse_features_20261106.py",
        ROOT / "scripts/tests/test_jockey_horse_prepare_20261106.py",
        *D.local_closure({"jockey_horse_features": Path(F.__file__), "jockey_horse_prepare": Path(__file__)})]))


def input_paths():
    unit = read(UNIT / "evidence-sha256.json")
    verify_mapping(unit)
    return sorted(set([*parent_evidence(), UNIT / "evidence-sha256.json", *[ROOT / n for n in unit],
        HISTORY / "input-summary.json", HISTORY / "history-races.parquet", HISTORY / "history-race_horses.parquet",
        V / "observations-corrected.parquet", *[V / n for n, _, _ in COHORTS.values()]]))


def assert_original_unchanged(original, result):
    pd.testing.assert_frame_equal(original.reset_index(drop=True), result[original.columns].reset_index(drop=True), check_exact=True)
    for column in original:
        a, b = original[column].to_numpy(), result[column].to_numpy()
        if a.dtype.kind in "fc" and a.tobytes() != b.tobytes():
            raise ValueError(f"Original numeric bits changed: {column}")


def build_context(original, history, cohort):
    """Keep target assignment provenance separate from unchanged model inputs."""
    F.identities(original)
    context = original[KEYS+["race_date"]].reset_index(drop=True).copy()
    context["race_date"] = F.calendar(context.race_date).to_numpy()
    lookup = history[KEYS+["race_date", "jockey_id"]].rename(columns={"race_date": "history_race_date", "jockey_id": "history_jockey_id"})
    aligned = context.merge(lookup, on=KEYS, how="left", sort=False, validate="one_to_one", indicator=True)
    matched = aligned._merge.eq("both").to_numpy()
    if matched.any() and not np.array_equal(context.loc[matched, "race_date"].to_numpy(dtype="datetime64[ns]"),
                                           pd.to_datetime(aligned.loc[matched, "history_race_date"]).to_numpy(dtype="datetime64[ns]")):
        raise ValueError("Target rider exact entry calendar date mismatch")
    if cohort == "long":
        if "jockey_id" in original or not matched.all():
            raise ValueError("Long target requires complete exact history-entry reconstruction without raw rider column")
        context["jockey_id"] = aligned.history_jockey_id.to_numpy()
        context["rider_source"] = "reconstructed_exact_history_entry"
        provenance = "posthoc target entry assignment; capture before prediction not certified"
    elif cohort in ("judged389", "nearpost21"):
        if "jockey_id" not in original:
            raise ValueError("Replay requires its original saved raw rider IDs")
        context["jockey_id"] = original.jockey_id.to_numpy()
        context["rider_source"] = "saved_raw_target"
        provenance = "original replay raw rider retained; nearpost original capture retained"
    else:
        raise ValueError("Unknown target rider provenance cohort")
    current_values = context.jockey_id.to_numpy(dtype=object)
    history_values = aligned.history_jockey_id.to_numpy(dtype=object)
    known = F.known_riders(current_values)
    history_known = F.known_riders(history_values)
    # Compare exact raw representations; do not reconcile aliases or fill a missing saved target.
    overlap_disagree = int(np.sum(matched & (known != history_known)))
    both_known = matched & known & history_known
    overlap_disagree += int(np.sum(current_values[both_known] != history_values[both_known]))
    audit = {"target_rows": len(context), "exact_history_key_matches": int(matched.sum()),
        "target_rows_outside_history": int((~matched).sum()), "known_target_rider_rows": int(known.sum()),
        "unknown_target_rider_rows": int((~known).sum()), "overlap_raw_rider_disagreements": overlap_disagree,
        "target_rider_source": context.rider_source.iloc[0] if len(context) else ("reconstructed_exact_history_entry" if cohort == "long" else "saved_raw_target"),
        "provenance": provenance, "alias_reconciliation_performed": False}
    return context[F.CONTEXT_COLUMNS], audit


def compare_switch(original, strict):
    old = original.jockey_change.to_numpy(dtype=float)
    new = strict.strict_jockey_change.to_numpy(dtype=float)
    finite = np.isfinite(old) & np.isfinite(new)
    return {"old_feature": "jockey_change", "new_diagnostic": "strict_jockey_change",
        "both_finite_rows": int(finite.sum()), "finite_difference_rows": int(np.sum(old[finite] != new[finite])),
        "nan_mask_difference_rows": int(np.sum(np.isnan(old) != np.isnan(new))),
        "old_finite_new_missing_rows": int(np.sum(np.isfinite(old) & np.isnan(new))),
        "old_missing_new_finite_rows": int(np.sum(np.isnan(old) & np.isfinite(new))),
        "old_model_column_unchanged": True}


def append_features(original, history, context):
    if set(EXTRA+[F.LAST]) & set(original):
        raise ValueError("New familiarity columns cannot overwrite existing columns")
    pd.testing.assert_frame_equal(original[KEYS].reset_index(drop=True), context[KEYS].reset_index(drop=True), check_exact=True)
    if not np.array_equal(F.calendar(original.race_date).to_numpy(dtype="datetime64[ns]"),
                          F.calendar(context.race_date).to_numpy(dtype="datetime64[ns]")):
        raise ValueError("Target context day differs from original input")
    new, strict = F.calculate(history, context)
    result = original.reset_index(drop=True).copy()
    for col in EXTRA+[F.LAST]:
        result[col] = new[col].to_numpy()
    assert_original_unchanged(original, result)
    if any(result[c].dtype != np.dtype("float64") for c in EXTRA):
        raise ValueError("New familiarity features must be float64")
    strict["old_jockey_change"] = original.jockey_change.to_numpy(dtype=float)
    return result, new.attrs["feature_audit"], strict


def prepare(out=OUT):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    paths = sorted(set(source_paths()+input_paths()))
    bindings = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    write(out / "prepare-protocol.json", {"config": CONFIG, "input_and_source_sha256": bindings})
    history_summary = read(HISTORY / "input-summary.json")
    names = ["history-races.parquet", "history-race_horses.parquet"]
    verify_mapping({n: history_summary["prepared_sha256"][n] for n in names}, HISTORY)
    races = pd.read_parquet(HISTORY / names[0], columns=["race_id", "race_date"])
    entries = pd.read_parquet(HISTORY / names[1], columns=[*KEYS, "entry_status", "jockey_id"])
    history = F.build_history(races, entries)
    history_audit = history.attrs["history_audit"]
    save(out / "rider-history.parquet", history)
    pd.testing.assert_frame_equal(history, pd.read_parquet(out / "rider-history.parquet"), check_exact=True)
    observation_rows = len(pd.read_parquet(V / "observations-corrected.parquet", columns=KEYS))
    if observation_rows != CONFIG["observations"]:
        raise ValueError("Original V observation count changed")
    shutil.copyfile(V / "observations-corrected.parquet", out / "observations-corrected.parquet")
    if sha(V / "observations-corrected.parquet") != sha(out / "observations-corrected.parquet"):
        raise ValueError("Baseline V observation bytes changed")
    cohorts = {}
    for cohort, (name, rows, race_count) in COHORTS.items():
        base = pd.read_parquet(V / name)
        if len(base) != rows or base.race_id.nunique() != race_count:
            raise ValueError("Original cohort population changed")
        context, context_audit = build_context(base, history, cohort)
        result, feature_audit, strict = append_features(base, history, context)
        for filename, frame in ((f"target-context-{cohort}.parquet", context), (f"strict-switch-{cohort}.parquet", strict), (name, result)):
            save(out / filename, frame)
            pd.testing.assert_frame_equal(frame, pd.read_parquet(out / filename), check_exact=True)
        assert_original_unchanged(base, pd.read_parquet(out / name))
        cohorts[cohort] = {"rows": len(base), "races": int(base.race_id.nunique()),
            "old_all_columns_float_bits_dtypes_unchanged": True, "old_variant7_count_missingness_unchanged": True,
            "nonmissing": {c: int(result[c].notna().sum()) for c in EXTRA}, "feature_audit": feature_audit,
            "target_context_audit": context_audit, "old_switch_difference": compare_switch(base, strict)}
        print(f"jockey_horse prepared cohort={cohort} rows={len(result)} races={result.race_id.nunique()}", flush=True)
    verify_mapping(bindings)
    outputs = {p.name: sha(p) for p in sorted(out.glob("*.parquet"))}
    summary = {"status": "PASS", "config": CONFIG, "observations": observation_rows,
        "original_corrected_observations_bit_unchanged": True, "history_races": len(races), "history_entries": len(entries),
        "started_history_rows": len(history), "history_audit": history_audit, "cohorts": cohorts,
        "prepared_sha256": outputs, "elapsed_seconds": time.monotonic()-started}
    write(out / "input-summary.json", summary)
    write(out / "prepare-receipt.json", {"status": "PASS", "new_fits": 0, "cohorts": cohorts,
        "observations": observation_rows, "hashes": {**outputs, "input-summary.json": sha(out / "input-summary.json"), "prepare-protocol.json": sha(out / "prepare-protocol.json")}})
    write(out / "prepare-output-sha256.json", {**outputs, **{n: sha(out / n) for n in ("input-summary.json", "prepare-protocol.json", "prepare-receipt.json")}})
    print(json.dumps({"status": "PASS", "elapsed_seconds": time.monotonic()-started, "started_history_rows": len(history)}), flush=True)


run = prepare

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    prepare(parser.parse_args().out)
