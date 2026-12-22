"""Keep frozen six-member components, change only three preweight calibrators."""
# ruff: noqa: E402 -- oof sets threads and package paths before numerical imports.
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import pickle
import time

HERE = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


F = module("member_calibration_oof", HERE / "oof.py")
M = module("member_calibration_parent_mix", HERE.parent / "first3f_mixture_increment_20261103/mixture.py")
import numpy as np
import pandas as pd

ROOT, OUT, PRIOR = F.ROOT, F.OUT, F.PREWEIGHT
KEYS, HEADS = F.KEYS, ("win", "top2", "top3")
CONFIG = {"regimes": ["preweight", "full"], "members": list(M.MEMBERS), "weights": [1/6]*6,
          "change": "only joint3 preweight isotonic, original control boosters; full old calibrators",
          "coefficients": "original annual beta/gamma transferred, own centered logp, no refits",
          "display": "same132 year/regime lambda, 131eps0; base member eps1e-6",
          "baseline": "old increment control probabilities and six corrected components, original candidate ignored",
          "new_booster_fits": 0, "new_calibrator_fits_by_mixture": 0,
          "can_adopt": False, "eligible_for_verdict": False}
sha, read, write = F.sha, F.read, F.write


def source_paths():
    return sorted(set([Path(__file__), Path(M.__file__), *M.source_paths(),
                       ROOT / "scripts/tests/test_member_preweight_mixture_20261104.py"]))


def input_paths():
    result = [M.SNAPSHOT, M.SNAPSHOT.with_suffix(".json"), M.WALK / "run-freeze.json", M.TOPK / "summary.json",
              PRIOR / "protocol.json", PRIOR / "protocol-sha256.json", PRIOR / "mixture-complete.json"]
    result += [PRIOR / f"mixture-{r}.parquet" for r in CONFIG["regimes"]]
    result += [p / "run-freeze.json" for p in M.COEFFICIENT_ROOTS.values()]
    result += [p / f"seed-{s}" / name for p in M.COEFFICIENT_ROOTS.values() for s in F.SEEDS
               for name in ("coefficients.json", "coefficients-receipt.json")]
    return result


def load_baseline(regime):
    receipt = read(PRIOR / "mixture-complete.json")
    path = PRIOR / f"mixture-{regime}.parquet"
    if receipt["status"] != "PASS" or receipt["hashes"][path.name] != sha(path):
        raise ValueError("Frozen six-member baseline changed")
    old = pd.read_parquet(path)
    return old[[c for c in old if not c.startswith("candidate_")]].copy()


def apply_components(frame, candidate_joints, corrections, coefficients, lambdas, regime):
    """Original baseline comes from a previously independently audited frozen artifact."""
    if regime not in CONFIG["regimes"] or len(candidate_joints) != 3:
        raise ValueError("Explicit full/preweight route and exactly three joint members required")
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate baseline identity")
    expected = set(map(tuple, frame[KEYS].to_numpy()))
    for candidate in candidate_joints:
        if candidate.duplicated(KEYS).any() or set(map(tuple, candidate[KEYS].to_numpy())) != expected:
            raise ValueError("Candidate must cover the exact full baseline fields")
    result = frame.copy().reset_index(drop=True)
    new_heads = np.empty((len(result), 3))
    new_components = np.empty((len(result), 6))
    lookup = [v.set_index(KEYS) for v in candidate_joints]
    corr = corrections.set_index(KEYS)
    baseline_error = 0.
    for rid, positions in result.groupby("race_id", sort=False).indices.items():
        group = result.iloc[positions]
        ids, year = group.horse_id.tolist(), int(str(group.race_date.iloc[0])[:4])
        components = group[[f"control_member_{j}_win" for j in range(6)]].to_numpy(float).T.copy()
        original = M.native_display(ids, components.mean(axis=0), lambdas[year])
        saved = group[[f"control_p_{h}" for h in HEADS]].to_numpy(float)
        baseline_error = max(baseline_error, float(np.max(abs(original-saved))))
        if baseline_error > 1e-12:
            raise ValueError("Original corrected component mean/display does not reproduce baseline")
        if regime == "preweight":
            keys = [(rid, h) for h in ids]
            inputs = corr.loc[keys].reset_index()
            for j, seed in enumerate(F.SEEDS):
                p = lookup[j].loc[keys, "p_win"].to_numpy(float)
                components[j] = M.correct_win(p, inputs, coefficients[f"joint-{seed}"][str(year)], True)
            heads = M.native_display(ids, components.mean(axis=0), lambdas[year])
        else:
            heads = saved  # explicit full routing keeps the original arrays exactly.
        new_heads[positions] = heads
        new_components[positions] = components.T
    for j, head in enumerate(HEADS):
        result[f"candidate_p_{head}"] = new_heads[:, j]
    for j in range(6):
        result[f"candidate_member_{j}_win"] = new_components[:, j]
    pd.testing.assert_frame_equal(result[frame.columns], frame.reset_index(drop=True), check_exact=True)
    if regime == "full":
        np.testing.assert_array_equal(new_heads, result[[f"control_p_{h}" for h in HEADS]])
        np.testing.assert_array_equal(new_components, result[[f"control_member_{j}_win" for j in range(6)]])
    return result, baseline_error


def run(out):
    import protocol as P
    out = Path(out).resolve()
    P.verify(out)
    complete = read(out / "oof-complete.json")
    if complete["status"] != "PASS":
        raise ValueError("All calibration jobs must finish before mixture")
    for name, digest in complete["receipts"].items():
        if sha(out / name) != digest:
            raise ValueError("Calibration completion receipt changed")
    started = time.monotonic()
    frozen = read(M.WALK / "run-freeze.json")
    M.verify_coefficients(frozen)
    with M.SNAPSHOT.open("rb") as stream:
        matrix, _ = pickle.load(stream)
    frame = matrix.frame
    years = pd.to_datetime(frame.race_date).dt.year
    target = frame.loc[years.isin(F.YEARS), M.mc.KEYS+["days_since_last", "sex"]]
    corrections = M.mc.build_correction_inputs(target, frame[M.mc.KEYS])
    del matrix, target, frame
    with (out / "correction-inputs.parquet").open("xb") as stream:
        corrections.to_parquet(stream, index=False)
    topk = read(M.TOPK / "summary.json")
    outputs, parity = {}, {}
    for regime in CONFIG["regimes"]:
        baseline = load_baseline(regime)
        candidates = []
        for seed in F.SEEDS:
            pieces = []
            for year in F.YEARS:
                folder = F.job_folder(out, year, seed)
                receipt = read(folder / "receipt.json")
                for name, digest in receipt["hashes"].items():
                    if sha(folder / name) != digest:
                        raise ValueError("Calibration artifact changed before mixing")
                pieces.append(pd.read_parquet(folder / "candidate-preweight.parquet"))
            candidates.append(pd.concat(pieces, ignore_index=True))
        result, error = apply_components(baseline, candidates, corrections, frozen["coefficients"], M.stage_fits(topk, regime), regime)
        if len(result) != 316426 or result.race_id.nunique() != 23030:
            raise ValueError("Original complete outer population changed")
        path = out / f"mixture-{regime}.parquet"
        with path.open("xb") as stream:
            result.to_parquet(stream, index=False)
        outputs[path.name] = sha(path)
        parity[regime] = {"rows": len(result), "races": int(result.race_id.nunique()),
                          "component_display_maximum_difference": error, "full_AA_bit_equal": regime == "full"}
        print(f"member_calibration_mixture regime={regime} rows={len(result)}", flush=True)
    outputs["correction-inputs.parquet"] = sha(out / "correction-inputs.parquet")
    P.verify(out)
    write(out / "mixture-complete.json", {"status": "PASS", "config": CONFIG, "hashes": outputs,
        "protocol_sha256": sha(out / "protocol.json"), "elapsed_seconds": time.monotonic()-started, "parity": parity})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
