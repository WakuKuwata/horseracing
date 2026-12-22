"""Replace only the original061 speed5 inputs in joint3, keeping the fixed mix."""
# ruff: noqa: E402 -- training import establishes thread limits and project paths.
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


F = module("track_variant_mix_training", HERE / "run.py")
REFERENCE = module("track_variant_mix_reference", HERE.parent / "member_preweight_calibration_20261104/mixture.py")
M = REFERENCE.M
import numpy as np
import pandas as pd

ROOT, OUT = F.ROOT, F.OUT
KEYS, HEADS = ["race_id", "horse_id"], ("win", "top2", "top3")
CONFIG = {"regimes": ["preweight", "full"], "members": list(M.MEMBERS), "weights": [1/6]*6,
          "change": "track-variant replacement of only original061 speed5 in joint3, all original full-OOF calibration refitted; both regimes",
          "unchanged_inputs": "original target encoding, first3f, all other joint125 columns and masks",
          "coefficients": "original annual beta/gamma transferred, own centered logp, no refits",
          "display": "same132 year/regime lambda, 131eps0; base member eps1e-6",
          "anchor": "three original130 cached components, native bodies not replayed",
          "new_booster_fits_by_mixture": 0, "new_calibrator_fits_by_mixture": 0,
          "can_adopt": False, "eligible_for_verdict": False}
sha, read, write = REFERENCE.sha, REFERENCE.read, REFERENCE.write


def source_paths():
    return sorted(set([Path(__file__), Path(REFERENCE.__file__), *REFERENCE.source_paths(),
                       ROOT / "scripts/tests/test_track_variant_mixture_mix_20261105.py"]))


def input_paths():
    previous = ROOT / "artifacts/member-preweight-calibration-20261104"
    return REFERENCE.input_paths() + [previous / n for n in (
        "completion-validation.json", "mixture-complete.json", "correction-inputs.parquet")]


def load_baseline(regime):
    return REFERENCE.load_baseline(regime)


def apply_components(frame, candidate_joints, corrections, coefficients, lambdas, regime):
    if regime not in CONFIG["regimes"] or len(candidate_joints) != 3:
        raise ValueError("Explicit full/preweight and exactly three joint members required")
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate baseline identity")
    metadata = ["race_date", "horse_number", "eligible", "complete_results", "y_win", "y_top2", "y_top3"]
    if not set(metadata).issubset(frame):
        raise ValueError("Baseline population metadata missing")
    expected = set(map(tuple, frame[KEYS].to_numpy()))
    if corrections.duplicated(KEYS).any() or not expected.issubset(set(map(tuple, corrections[KEYS].to_numpy()))):
        raise ValueError("Correction inputs must cover unique complete baseline fields")
    for candidate in candidate_joints:
        if not set(KEYS+metadata+["p_win"]).issubset(candidate):
            raise ValueError("Candidate population metadata missing")
        if candidate.duplicated(KEYS).any() or set(map(tuple, candidate[KEYS].to_numpy())) != expected:
            raise ValueError("Candidate must cover the exact full baseline fields")
    result = frame.copy().reset_index(drop=True)
    new_heads, new_components = np.empty((len(result), 3)), np.empty((len(result), 6))
    lookup, corr = [v.set_index(KEYS) for v in candidate_joints], corrections.set_index(KEYS)
    baseline_error = 0.
    for rid, positions in result.groupby("race_id", sort=False).indices.items():
        group = result.iloc[positions]
        ids, year = group.horse_id.tolist(), int(str(group.race_date.iloc[0])[:4])
        keys = [(rid, h) for h in ids]
        components = group[[f"control_member_{j}_win" for j in range(6)]].to_numpy(float).T.copy()
        original = M.native_display(ids, components.mean(axis=0), lambdas[year])
        saved = group[[f"control_p_{h}" for h in HEADS]].to_numpy(float)
        baseline_error = max(baseline_error, float(np.max(abs(original-saved))))
        if baseline_error > 1e-12:
            raise ValueError("Original corrected component mean/display does not reproduce baseline")
        inputs = corr.loc[keys].reset_index()
        for j, seed in enumerate(F.SEEDS):
            candidate = lookup[j].loc[keys]
            for c in metadata:
                if not np.array_equal(candidate[c].to_numpy(), group[c].to_numpy()):
                    raise ValueError(f"Candidate population/label mismatch: {c}")
            components[j] = M.correct_win(candidate.p_win.to_numpy(float), inputs, coefficients[f"joint-{seed}"][str(year)], True)
        new_heads[positions] = M.native_display(ids, components.mean(axis=0), lambdas[year])
        new_components[positions] = components.T
    for j, head in enumerate(HEADS):
        result[f"candidate_p_{head}"] = new_heads[:, j]
    for j in range(6):
        result[f"candidate_member_{j}_win"] = new_components[:, j]
    pd.testing.assert_frame_equal(result[frame.columns], frame.reset_index(drop=True), check_exact=True)
    for j in range(3, 6):
        np.testing.assert_array_equal(result[f"control_member_{j}_win"], result[f"candidate_member_{j}_win"])
    return result, baseline_error


def run(out):
    import protocol as P
    out = Path(out).resolve()
    P.verify(out)
    complete = read(out / "fit-complete.json")
    if complete["status"] != "PASS" or len(complete["receipts"]) != 21:
        raise ValueError("All21 training jobs must finish before mixing")
    for name, digest in complete["receipts"].items():
        receipt_path = out / name
        if sha(receipt_path) != digest:
            raise ValueError("Training receipt changed")
        for leaf, expected in read(receipt_path)["hashes"].items():
            if sha(receipt_path.parent / leaf) != expected:
                raise ValueError("Training output changed")
    started = time.monotonic()
    correction_path = ROOT / "artifacts/member-preweight-calibration-20261104/correction-inputs.parquet"
    old_manifest = read(correction_path.parent / "mixture-complete.json")
    if sha(correction_path) != old_manifest["hashes"][correction_path.name]:
        raise ValueError("Fixed correction input changed")
    corrections = pd.read_parquet(correction_path)
    with (out / correction_path.name).open("xb") as stream:
        corrections.to_parquet(stream, index=False)
    frozen = read(M.WALK / "run-freeze.json")
    M.verify_coefficients(frozen)
    topk = read(M.TOPK / "summary.json")
    outputs, parity = {}, {}
    for regime in CONFIG["regimes"]:
        baseline = load_baseline(regime)
        candidates = [pd.concat([pd.read_parquet(F.folder(y, s, out=out) / f"predictions-{regime}.parquet") for y in F.YEARS], ignore_index=True) for s in F.SEEDS]
        result, error = apply_components(baseline, candidates, corrections, frozen["coefficients"], M.stage_fits(topk, regime), regime)
        if len(result) != 316426 or result.race_id.nunique() != 23030:
            raise ValueError("Original outer population changed")
        path = out / f"mixture-{regime}.parquet"
        with path.open("xb") as stream:
            result.to_parquet(stream, index=False)
        outputs[path.name] = sha(path)
        parity[regime] = {"rows": len(result), "races": int(result.race_id.nunique()), "baseline_parity": True,
            "anchor_components_unchanged": True, "component_display_maximum_difference": error,
            "changed_joint_members": 3, "full_is_aa": False}
        print(f"track_variant_mixture regime={regime} rows={len(result)}", flush=True)
    outputs["correction-inputs.parquet"] = sha(out / "correction-inputs.parquet")
    P.verify(out)
    write(out / "mixture-complete.json", {"status": "PASS", "config": CONFIG, "hashes": outputs,
        "protocol_sha256": sha(out / "protocol.json"), "elapsed_seconds": time.monotonic()-started, "parity": parity})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
