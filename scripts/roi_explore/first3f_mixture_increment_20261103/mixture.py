"""Frozen six-member substitution and 131 display; no learning or coefficient fitting."""
# ruff: noqa: E402 -- numerical thread limits precede imports in infer.
from __future__ import annotations

import argparse
import gc
import importlib.util
import pickle
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("first3f_increment_infer", HERE / "infer.py")
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)

import numpy as np
import pandas as pd
from horseracing_eval.stage_discount import StageDiscount
from horseracing_serving import mixture_correction as mc
from horseracing_training.predictor import assemble_predictions

ROOT, PRIOR, WALK = F.ROOT, F.PRIOR, F.WALK
SNAPSHOT = ROOT / "artifacts/111-ability-observation/snapshot.pkl"
TOPK = ROOT / "artifacts/132-accuracy-first-batch/topk"
EVIDENCE = ROOT / "specs/130-mixture-preweight-walkforward/evidence/walkforward-races.json"
MEMBERS = tuple(f"{branch}-{seed}" for branch in ("joint", "anchor") for seed in F.SEEDS)
COEFFICIENT_ROOTS = {"joint": ROOT / "artifacts/125-joint-residual-stack",
                     "anchor": ROOT / "artifacts/118-anchor-gap-recheck"}
REGIMES = ("preweight", "full")
MIXTURE_CONFIG = {
    "version": 1, "members": list(MEMBERS), "member_weights": [1/6]*6,
    "regimes": list(REGIMES), "first3f_input": "natural", "new_fits": 0,
    "coefficient_source": "130 annual frozen coefficients, unchanged for both arms",
    "joint_temperature": "each member/arm own centered log calibrated probability",
    "display": "131 assemble eps0 with baseline 132 same year/regime lambda; retain original mixture win",
    "baseline_acceptance_atol": 1e-12, "control_cache_acceptance": "all three heads bit exact",
    "2020_stage_lambda": "registered fallback 1,1; 2021 onward strict prior years",
}
sha, read_json, write = F.sha, F.read_json, F.write


def source_paths():
    return sorted(set(F.source_paths() + F.D.local_closure({"mixture_increment": Path(__file__)}) + [
        Path(__file__), ROOT / "scripts/tests/test_first3f_mixture_increment_mix_20261103.py"]))


def input_paths():
    return sorted(set(F.input_paths() + [SNAPSHOT, SNAPSHOT.with_suffix(".json"), WALK / "run-freeze.json",
        EVIDENCE, TOPK / "summary.json", *[TOPK / f"{reg}-predictions.pkl" for reg in REGIMES],
        *[p / "run-freeze.json" for p in COEFFICIENT_ROOTS.values()],
        *[p / f"seed-{s}" / name for p in COEFFICIENT_ROOTS.values() for s in F.SEEDS
          for name in ("coefficients.json", "coefficients-receipt.json")],
        *[WALK / part / f"anchor-{s}-{y}.{ext}" for y in F.YEARS for s in F.SEEDS
          for part, ext in (("cache", "pkl"), ("receipts", "json"))]]))


def paths():
    return sorted(set(source_paths() + input_paths()))


def verify(out):
    document = F.verify(out)
    if document["config"]["mixture"] != MIXTURE_CONFIG:
        raise ValueError("Frozen mixture rules differ")
    F.check_hashes(document["input_and_source_sha256"], paths())
    return document


def correct_win(base, inputs, beta, joint):
    p = np.asarray(base, dtype=float)
    terms = mc.INPUT_TERMS if joint else ["gap_log"]
    h = inputs[terms].to_numpy(dtype=float, na_value=np.nan)
    if (not np.isfinite(p).all() or (p <= 0).any() or not np.isclose(p.sum(), 1., atol=1e-8, rtol=0)
            or np.isinf(h).any()):
        raise ValueError("Invalid calibrated probability/correction inputs")
    h = np.nan_to_num(h, nan=0.)
    if joint:
        lp = np.log(p)
        h = np.column_stack((h, lp-lp.mean()))
    beta = np.asarray(beta, dtype=float)
    if beta.shape != (h.shape[1],) or not np.isfinite(beta).all() or (joint and 1+beta[-1] <= 0):
        raise ValueError("Invalid frozen annual coefficients")
    z = h @ beta
    raw = p * np.exp(z-z.max())
    q = raw/raw.sum()
    # Match the original correct_member_predictions -> assemble eps0 win normalization.
    q = np.clip(q, 0., 1.)
    q = q/float(q.sum())
    if not np.isfinite(q).all() or (q <= 0).any():
        raise ValueError("Invalid corrected probability")
    return q


def native_display(ids, win, lambdas):
    p = np.asarray(win, dtype=float)
    if (len(ids) != len(set(ids)) or p.shape != (len(ids),) or not np.isfinite(p).all()
            or (p <= 0).any() or not np.isclose(p.sum(), 1., atol=1e-8, rtol=0)):
        raise ValueError("Invalid six-member win probabilities")
    sd = StageDiscount(lambdas["lambda2"], lambdas["lambda3"], lambdas["n_stage2"],
                       lambdas["n_stage3"], lambdas["fallback"])
    values = assemble_predictions(list(ids), p, eps=0., stage_discount=sd)
    heads = np.array([[p[i], values[h].top2, values[h].top3] for i, h in enumerate(ids)])
    if not np.allclose(heads.sum(axis=0), np.minimum([1, 2, 3], len(ids)), rtol=0, atol=1e-8):
        raise ValueError("Display head sums differ")
    return heads


def stage_fits(summary, regime):
    fits = summary["regimes"][regime]["annual_stage_fits"]
    if {v["year"] for v in fits} != set(F.YEARS) or len(fits) != 7:
        raise ValueError("Annual stage fits differ")
    result = {}
    for row in fits:
        year = row["year"]
        if not all(np.isfinite(row[k]) and row[k] > 0 for k in ("lambda2", "lambda3")):
            raise ValueError("Invalid frozen stage lambda")
        if year == 2020:
            if not row["fallback"] or row["lambda2"] != 1. or row["lambda3"] != 1.:
                raise ValueError("2020 registered fallback differs")
        elif row["fallback"] or not row["fit_through"] or row["fit_through"] >= f"{year}-01-01":
            raise ValueError("Stage lambda is not strictly past")
        result[year] = row
    return result


def validate_coefficient_table(table, member, expected):
    branch, seed = member.split("-")
    if table["training_seed"] != int(seed) or set(table["gammas"]) != {str(y) for y in F.YEARS}:
        raise ValueError("Coefficient training identity differs")
    if branch == "joint" and table["coefficient_order"] != mc.JOINT_TERMS:
        raise ValueError("Joint coefficient term order differs")
    actual = {year: value if branch == "joint" else [value] for year, value in table["gammas"].items()}
    if actual != expected:
        raise ValueError("130 coefficients differ from their frozen source")
    rows = table["fit_diagnostics"]
    if len(rows) != 7 or {r["eval_year"] for r in rows} != set(F.YEARS):
        raise ValueError("Coefficient year diagnostics differ")
    for row in rows:
        if not row["fit_last_day"] or not row["fit_last_day"] < f"{row['eval_year']}-01-01":
            raise ValueError("Coefficient fitting is not strictly past")


def verify_coefficients(frozen):
    for branch, root in COEFFICIENT_ROOTS.items():
        key = "research125_freeze_sha256" if branch == "joint" else "research118_freeze_sha256"
        if sha(root / "run-freeze.json") != frozen[key]:
            raise ValueError("130 coefficient parent freeze differs")
        for seed in F.SEEDS:
            path = root / f"seed-{seed}" / "coefficients.json"
            receipt = read_json(path.with_name("coefficients-receipt.json"))
            if (receipt["sha256"] != sha(path) or receipt["seed"] != seed
                    or receipt["freeze_sha256"] != sha(root / "run-freeze.json")):
                raise ValueError("Coefficient leaf receipt differs")
            validate_coefficient_table(read_json(path), f"{branch}-{seed}", frozen["coefficients"][f"{branch}-{seed}"])


def validate_cache_fields(reference, predictions):
    if set(reference.race_id) != set(predictions):
        raise ValueError("130 member race coverage differs")
    for race, group in reference.groupby("race_id", sort=False, observed=True):
        if set(group.horse_id) != set(predictions[race]):
            raise ValueError("130 member complete started field differs")


def load_cache(member, year):
    path = WALK / "cache" / f"{member}-{year}.pkl"
    receipt = read_json(WALK / "receipts" / f"{member}-{year}.json")
    frozen = read_json(WALK / "run-freeze.json")
    if (receipt["cache_sha256"] != sha(path) or receipt["source_hash"] != frozen["source_hash"]
            or receipt["member"] != member or receipt["year"] != year or receipt["smoke"]):
        raise ValueError("130 receipt mismatch")
    with path.open("rb") as stream:
        data = pickle.load(stream)
    if data["member"] != member or data["year"] != year or data["smoke"]:
        raise ValueError("130 cache identity mismatch")
    return data["predictions"]


def load_members(out, year, regime):
    source_name = "natural" if regime == "full" else "preweight"
    result = {}
    for seed in F.SEEDS:
        for arm in F.ARMS:
            if regime == "full":
                F.verify_saved_job(year, seed, arm)
                path = F.fit_folder(year, seed, arm) / "predictions-natural.parquet"
            else:
                path = Path(out) / "member-predictions" / f"year_{year}" / f"seed_{seed}" / f"{arm}-preweight.parquet"
                receipt = read_json(path.with_suffix(".receipt.json"))
                complete = read_json(Path(out) / "inference-complete.json")
                rel = str(path.with_suffix(".receipt.json").relative_to(out))
                if (complete["receipts"][rel] != sha(path.with_suffix(".receipt.json"))
                        or receipt["protocol_sha256"] != sha(Path(out) / "protocol.json")
                        or receipt["hashes"][path.name] != sha(path)):
                    raise ValueError("New inference receipt/hash differs")
            frame = pd.read_parquet(path)
            if frame.duplicated(F.KEYS).any():
                raise ValueError("Duplicate member identity")
            result[(seed, arm)] = frame
    reference = result[(42, "control")]
    for frame in result.values():
        pd.testing.assert_frame_equal(reference.drop(columns=F.PROBABILITY_COLUMNS),
                                      frame.drop(columns=F.PROBABILITY_COLUMNS))
    return result, source_name


def mix_race(ids, inputs, members, coefficients, year, lambdas):
    corrected = np.stack([correct_win(p, inputs, coefficients[name][str(year)], name.startswith("joint"))
                          for name, p in zip(MEMBERS, members, strict=True)])
    win = corrected.mean(axis=0, dtype=np.float64)
    return native_display(ids, win, lambdas), corrected


def run(out):
    out = Path(out)
    verify(out)
    for regime in REGIMES:
        if (out / f"mixture-{regime}.parquet").exists():
            raise FileExistsError("Mixture output exists; preserve before retry")
    started = time.monotonic()
    frozen = read_json(WALK / "run-freeze.json")
    verify_coefficients(frozen)
    with SNAPSHOT.open("rb") as stream:
        matrix, races = pickle.load(stream)
    frame = matrix.frame
    years = pd.to_datetime(frame.race_date).dt.year
    target = frame.loc[years.isin(F.YEARS), mc.KEYS + ["days_since_last", "sex"]]
    corrections = mc.build_correction_inputs(target, frame[mc.KEYS])
    del target, matrix, races, frame
    gc.collect()
    by_race = {k: g.set_index("horse_id", drop=False) for k, g in corrections.groupby("race_id", sort=False)}
    del corrections
    evidence = {r["race_id"]: r for r in read_json(EVIDENCE)["rows"]}
    topk = read_json(TOPK / "summary.json")
    audit, outputs = {}, {}
    for regime in REGIMES:
        lambdas = stage_fits(topk, regime)
        with (TOPK / f"{regime}-predictions.pkl").open("rb") as stream:
            saved132 = {r["race_id"]: r for r in pickle.load(stream)}
        output, control_cache_checks = [], []
        max_nll = max_heads = 0.
        n_eligible = 0
        for year in F.YEARS:
            frames, _ = load_members(out, year, regime)
            reference = frames[(42, "control")]
            cached = {name: load_cache(name, year)[regime] for name in MEMBERS}
            for predictions in cached.values():
                validate_cache_fields(reference, predictions)
            for seed in F.SEEDS:
                control_cache_checks.append(F.compare_cached(frames[(seed, "control")], cached[f"joint-{seed}"]))
            keyed = {k: v.set_index(F.KEYS, drop=False) for k, v in frames.items()}
            for rid, group in reference.groupby("race_id", sort=False, observed=True):
                ids = group.horse_id.tolist()
                corr = by_race[rid].loc[ids].reset_index(drop=True)
                if not corr.race_date.astype(str).eq(group.race_date.astype(str).to_numpy()).all():
                    raise ValueError("Correction source date differs")
                base_members = [np.array([cached[name][rid][h][0] for h in ids]) for name in MEMBERS]
                candidate_members = [keyed[(s, "candidate")].loc[[(rid, h) for h in ids], "p_win"].to_numpy()
                                     for s in F.SEEDS] + base_members[3:]
                baseline, base_corrected = mix_race(ids, corr, base_members, frozen["coefficients"], year, lambdas[year])
                candidate, candidate_corrected = mix_race(ids, corr, candidate_members, frozen["coefficients"], year, lambdas[year])
                row132 = saved132[rid]
                if set(row132["ids"]) != set(ids):
                    raise ValueError("132 complete field differs")
                old = np.asarray(row132["arms"]["annual_stage_discount"])[[row132["ids"].index(h) for h in ids]]
                max_heads = max(max_heads, float(np.max(abs(baseline-old))))
                if max_heads > 1e-12:
                    raise ValueError("132 same-lambda display parity differs")
                if group.eligible.any():
                    if not group.eligible.all() or group.y_win.sum() != 1 or rid not in evidence:
                        raise ValueError("NLL population/evidence differs")
                    nll = -float(np.log(baseline[group.y_win.to_numpy(bool), 0][0]))
                    max_nll = max(max_nll, abs(nll-evidence[rid][f"{regime}_candidate_nll"]))
                    n_eligible += 1
                    if max_nll > 1e-12:
                        raise ValueError("130 corrected-six baseline NLL parity differs")
                result = group.drop(columns=F.PROBABILITY_COLUMNS).copy()
                for arm, heads, components in (("control", baseline, base_corrected),
                                                ("candidate", candidate, candidate_corrected)):
                    for j, head in enumerate(("win", "top2", "top3")):
                        result[f"{arm}_p_{head}"] = heads[:, j]
                    for j in range(6):
                        result[f"{arm}_member_{j}_win"] = components[j]
                output.append(result)
            print(f"mixture_completed regime={regime} year={year}", flush=True)
        combined = pd.concat(output, ignore_index=True)
        if set(combined.race_id) != set(saved132) or len(combined) != len(combined.drop_duplicates(F.KEYS)):
            raise ValueError("Final mixture field coverage differs")
        path = out / f"mixture-{regime}.parquet"
        combined.to_parquet(path, index=False)
        pd.testing.assert_frame_equal(combined, pd.read_parquet(path), check_exact=True)
        outputs[path.name] = sha(path)
        audit[regime] = {"rows": len(combined), "races": int(combined.race_id.nunique()),
            "n_eligible_races": n_eligible, "control_cache_bit_parity": control_cache_checks,
            "130_nll_max_abs_difference": max_nll, "132_same_lambda_heads_max_abs_difference": max_heads,
            "lambda_by_year": lambdas, "metadata_and_teachers_unchanged": True}
    verify(out)
    write(out / "mixture-complete.json", {"status": "PASS", "new_fits": 0, "config": MIXTURE_CONFIG,
          "protocol_sha256": sha(out / "protocol.json"), "runtime": F.runtime(), "hashes": outputs,
          "parity": audit, "elapsed_seconds": time.monotonic()-started})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["mix"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.out)


if __name__ == "__main__":
    main()
