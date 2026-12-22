"""Fixed market-stack refitting contrasts, using saved annual probabilities."""
# ruff: noqa: E402 -- constrain numerical threads before importing libraries.
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "artifacts/track-variant-stack-refit-20261105"
PRIOR = ROOT / "artifacts/track-variant-mixture-20261105"
SOURCE151 = ROOT / "artifacts/151-roi-prediction-ablation/comparison"
PLAN = ROOT / "docs/plan/track-variant-stack-refit-20261105.md"
KEYS, HEADS = ["race_id", "horse_id"], ("win", "top2", "top3")
CONTRASTS = {"refit_minus_transfer": "transfer", "refit_minus_control": "control"}
REGIMES = ("preweight", "full")
ARMS = ("control", "transfer", "variant")
CONFIG = {"contrasts": CONTRASTS, "primary_contrast": "refit_minus_transfer",
    "practical_reference": "refit_minus_control", "primary_regime": "preweight",
    "primary_policy": "ev1_flat100cap10", "thresholds": [1., 1.2],
    "bootstrap": {"b": 4000, "seed": 20261105, "alpha": .0125},
    "primary_accuracy": "final combined market probabilities, not ability-only probabilities",
    "display": "same original132 year/regime past lambda;131eps0;diagnostic derived topk",
    "quote": "131races1761rows4days; existing O_J q/MEV and official payout, annual reconstructed abilities",
    "new_booster_fits": 0, "new_calibrator_fits": 0, "new_coefficient_fits_by_scoring": 0,
    "extension_fits": 0, "can_adopt": False, "eligible_for_verdict": False}


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


S = module("stack_refit_original_metrics", HERE.parent / "track_variant_mixture_20261105/score.py")
import horseracing_training.predictor as predictor
import horseracing_eval.stage_discount as stage_discount
from horseracing_eval.stage_discount import StageDiscount
from horseracing_training.predictor import assemble_predictions

TOPK = ROOT / "artifacts/132-accuracy-first-batch/topk/summary.json"
sha, read, write = S.sha, S.read, S.write


def source_paths():
    deps = module("stack_refit_score_dependencies", HERE.parent / "first3f_scarcity_recheck_20261103/dependencies.py")
    return sorted(set([Path(__file__), PLAN, *S.source_paths(), Path(deps.__file__),
        ROOT / "scripts/tests/test_track_variant_stack_refit_score_20261105.py",
        *deps.local_closure({"score": Path(__file__), "predictor": Path(predictor.__file__),
                            "stage_discount": Path(stage_discount.__file__)})]))


def input_paths():
    return [SOURCE151 / "summary.json", SOURCE151 / "predictions.parquet", TOPK,
        *[PRIOR / f"ledger-{kind}-{regime}-{tag}.parquet" for kind in ("downstream151", "quote151")
          for regime in REGIMES for tag in ("ev1", "ev1_2")],
        PRIOR / "quote151-input.parquet", PRIOR / "quote151-parity.json", PRIOR / "completion-validation.json"]


def add_heads(frame, regime):
    if regime not in REGIMES or frame.duplicated(KEYS).any():
        raise ValueError("Explicit regime and unique full fields required")
    result = frame.reset_index(drop=True).copy()
    rows = read(TOPK)["regimes"][regime]["annual_stage_fits"]
    lambdas = {r["year"]: r for r in rows}
    if len(rows) != 7 or set(lambdas) != set(range(2020, 2027)):
        raise ValueError("Same complete original132 annual stage fits required")
    values = {a: np.empty((len(result), 3)) for a in ARMS}
    for rid, positions in result.groupby("race_id", sort=False).indices.items():
        group = result.iloc[positions]
        year = int(str(group.race_date.iloc[0])[:4])
        if group.race_date.nunique() != 1 or group.horse_id.duplicated().any():
            raise ValueError("Ambiguous full field identity")
        for arm in ARMS:
            p = group[f"p_stack_{arm}_{regime}"].to_numpy(float)
            row = lambdas[year]
            if (year != 2020 and (row["fallback"] or not row["fit_through"] or row["fit_through"] >= f"{year}-01-01")
                    or not np.isfinite(p).all() or (p <= 0).any() or not np.isclose(p.sum(), 1., rtol=0, atol=1e-10)):
                raise ValueError("Invalid final field or future stage coefficients")
            sd = StageDiscount(row["lambda2"], row["lambda3"], row["n_stage2"], row["n_stage3"], row["fallback"])
            heads = assemble_predictions(group.horse_id.tolist(), p, eps=0., stage_discount=sd)
            values[arm][positions] = np.array([[p[i], heads[h].top2, heads[h].top3] for i, h in enumerate(group.horse_id)])
    for arm in ARMS:
        for j, head in enumerate(HEADS):
            result[f"stack_{arm}_{head}"] = values[arm][:, j]
    return result


def pair_frame(frame, contrast):
    if contrast not in CONTRASTS:
        raise ValueError("Unregistered contrast")
    reference = CONTRASTS[contrast]
    result = frame.copy()
    for role, arm in (("control", reference), ("candidate", "variant")):
        for head in HEADS:
            result[f"{role}_p_{head}"] = result[f"stack_{arm}_{head}"]
    result["contrast"] = contrast
    result["reference_arm"] = reference
    S.validate_mixture(result)
    return result


def apply_coefficients(frame, ability, coefficients, regime):
    work = frame.copy()
    work["control_p_win"] = np.asarray(ability, float)
    work["candidate_p_win"] = np.asarray(ability, float)
    return S.transferred_stack(work, coefficients, regime)["candidate"]


def quote_frame(regime, control_coefficients, variant_coefficients, old_coefficients):
    raw = pd.read_parquet(PRIOR / f"ledger-quote151-{regime}-ev1.parquet")
    columns = KEYS + ["race_date", "horse_number", "eligible", "complete_results", "y_win", "y_top2", "y_top3",
                      "odds", "payout_yen", "post_time", "source", "hours", "q", "p_mev"]
    frame = raw[columns].copy()
    frame["race_date"] = pd.to_datetime(frame.race_date).dt.strftime("%Y-%m-%d")
    frame["year"] = pd.to_datetime(frame.race_date).dt.year
    frame["p_ability_control"] = raw.control_p_win.to_numpy(float)
    frame["p_ability_variant"] = raw.candidate_p_win.to_numpy(float)
    frame[f"p_stack_control_{regime}"] = apply_coefficients(frame, frame.p_ability_control, control_coefficients, regime)
    frame[f"p_stack_transfer_{regime}"] = apply_coefficients(frame, frame.p_ability_variant, old_coefficients, regime)
    frame[f"p_stack_variant_{regime}"] = apply_coefficients(frame, frame.p_ability_variant, variant_coefficients, regime)
    if len(frame) != 1761 or frame.race_id.nunique() != 131 or frame.race_date.nunique() != 4:
        raise ValueError("Fixed judgement quote population changed")
    return frame


def assert_ledger_parity(actual, prior, reference, *, probability_atol):
    if actual.duplicated(KEYS).any() or prior.duplicated(KEYS).any():
        raise ValueError("Ambiguous parity ledger")
    prior = prior.set_index(KEYS)
    keys = pd.MultiIndex.from_frame(actual[KEYS])
    if len(actual) != len(prior) or set(keys) != set(prior.index):
        raise ValueError("Parity must compare complete same fields")
    old = prior.loc[keys]
    for col in ("horse_number", "odds", "payout_yen"):
        np.testing.assert_array_equal(actual[col].to_numpy(), old[col].to_numpy())
    np.testing.assert_array_equal(pd.to_datetime(actual.race_date).to_numpy(dtype="datetime64[ns]"),
                                  pd.to_datetime(old.race_date).to_numpy(dtype="datetime64[ns]"))
    for col in ("stake_yen", "return_yen"):
        np.testing.assert_array_equal(actual[f"control_{col}"].to_numpy(), old[f"{reference}_{col}"].to_numpy())
    error = float(np.max(abs(actual.control_roi_p.to_numpy(float)-old[f"{reference}_roi_p"].to_numpy(float))))
    if error > probability_atol:
        raise ValueError("Saved reference probability parity failed")
    return error


def evaluate(accuracy, roi):
    output = {}
    for contrast in CONTRASTS:
        a = accuracy["preweight"][contrast]["primary"]
        d, ci = a["differences"], a["nll_bootstrap"]
        r = roi["closing"]["preweight"][contrast]["ev1_flat100cap10"]["candidate_minus_control"]
        q = roi["quote"]["preweight"][contrast]["ev1_flat100cap10"]["candidate_minus_control"]
        quality = d["top2_logloss"] <= .0005 and d["top3_logloss"] <= .0005 and d["win_ece"] <= .001
        output[contrast] = {
            "accuracy_quality_guards_pass": quality,
            "accuracy_increment_supported": d["winner_nll"] < 0 and ci["ci_high"] < 0 and quality,
            "historical_roi_point_improvement": r["roi"] is not None and r["roi"] > 0 and r["profit_yen"] > 0,
            "historical_roi_increment_supported": r["roi_ci9875"] is not None and r["roi_ci9875"][0] > 0
                and r["profit_per_common_race_ci9875"][0] > 0,
            "quote_roi_point_improvement": q["roi"] is not None and q["roi"] > 0 and q["profit_yen"] > 0,
            "quote_roi_increment_supported": q["roi_ci9875"] is not None and q["roi_ci9875"][0] > 0
                and q["profit_per_common_race_ci9875"][0] > 0,
        }
    return {"contrasts": output,
        "joint_accuracy_roi_supported_before_independent_audit": all(
            v["accuracy_increment_supported"] and v["historical_roi_increment_supported"] for v in output.values()),
        "finite_preregistered_main_coefficient_fits": 25, "extension_fits": 0,
        "can_adopt": False, "eligible_for_verdict": False, "untouched_holdout": False}


def run(out=OUT):
    import protocol as P
    out = Path(out).resolve()
    frozen = P.verify(out)
    if frozen["config"]["scoring"] != CONFIG:
        raise ValueError("Frozen scoring recipe differs")
    complete = read(out / "fit-complete.json")
    if (complete["status"] != "PASS" or complete["protocol_sha256"] != sha(out / "protocol.json")
            or complete["new_coefficient_fits"] != 25 or len(complete["receipts"]) != 25):
        raise ValueError("Coefficient fitting must complete before scoring")
    for name, digest in complete["receipts"].items():
        if sha(out / name) != digest:
            raise ValueError(f"Coefficient fit receipt changed: {name}")
        receipt = read(out / name)
        if receipt["protocol_sha256"] != complete["protocol_sha256"] or receipt["new_coefficient_fits"] != 1:
            raise ValueError("Coefficient fit receipt belongs to another run")
        for keypath, keydigest in receipt["train_test_key_hashes"].items():
            if sha(out / keypath) != keydigest:
                raise ValueError("Coefficient training/evaluation identities changed")
    for name, digest in complete["hashes"].items():
        if sha(out / name) != digest:
            raise ValueError(f"Coefficient fit output changed: {name}")
    closing = pd.read_parquet(out / "predictions.parquet")
    old = read(SOURCE151 / "summary.json")
    control, variant = read(out / "coefficients-control.json"), read(out / "coefficients-variant.json")
    result = {"config": CONFIG, "accuracy": {}, "quote_accuracy": {}, "roi": {"closing": {}, "quote": {}},
              "reference_parity": {}, "protocol_sha256": sha(out / "protocol.json")}
    outputs = []
    for regime in REGIMES:
        quote = quote_frame(regime, control, variant, old["coefficients"])
        close_heads, quote_heads = add_heads(closing, regime), add_heads(quote, regime)
        if len(close_heads) != 205786 or close_heads.race_id.nunique() != 14893 or close_heads.race_date.nunique() != 482:
            raise ValueError("Fixed closing evaluation population changed")
        for tag, data in (("closing", close_heads), ("quote", quote_heads)):
            path = out / f"fullhead-{tag}-{regime}.parquet"
            S.save_frame(path, data)
            outputs.append(path)
        result["accuracy"][regime], result["quote_accuracy"][regime] = {}, {}
        result["reference_parity"][regime] = {}
        for kind in result["roi"]:
            result["roi"][kind][regime] = {}
        for contrast, reference in CONTRASTS.items():
            pair = pair_frame(close_heads, contrast)
            result["accuracy"][regime][contrast] = {"primary": S.accuracy_pair(pair),
                "by_year": {str(y): S.accuracy_pair(g) for y, g in pair.groupby("year", sort=True)}}
            quoted = pair_frame(quote_heads, contrast)
            result["quote_accuracy"][regime][contrast] = S.accuracy_pair(quoted)
            for kind, data in (("closing", pair), ("quote", quoted)):
                result["roi"][kind][regime][contrast] = {}
                for threshold, tag in ((1., "ev1"), (1.2, "ev1_2")):
                    frame = data.copy()
                    if kind == "closing":
                        frame["payout_yen"] = np.rint(frame.odds.to_numpy(float)*frame.won.to_numpy(float)*100)
                    probabilities = {a: frame[f"{a}_p_win"].to_numpy(float) for a in ("control", "candidate")}
                    record, ledger = S.roi_pair(frame, probabilities, threshold, "flat100cap10")
                    result["roi"][kind][regime][contrast][f"{tag}_flat100cap10"] = record
                    previous = pd.read_parquet(PRIOR / f"ledger-{'downstream151' if kind == 'closing' else 'quote151'}-{regime}-{tag}.parquet")
                    error = assert_ledger_parity(ledger, previous, "candidate" if reference == "transfer" else "control",
                                                probability_atol=1e-12 if reference == "transfer" else 1e-10)
                    result["reference_parity"][regime][f"{kind}/{contrast}/{tag}"] = {"maximum_probability_difference": error,
                                                                                              "tickets_and_returns_exact": True}
                    path = out / f"ledger-{kind}-{regime}-{contrast}-{tag}.parquet"
                    outputs.extend(S.persist_ledger(path, ledger))
        print(f"scored {regime}: final market probabilities, both contrasts, both prices and thresholds", flush=True)
    result["decision"] = evaluate(result["accuracy"], result["roi"])
    P.verify(out)
    for name, digest in complete["hashes"].items():
        if sha(out / name) != digest:
            raise ValueError("Fit outputs changed during scoring")
    result["input_output_sha256"] = {str(p.relative_to(ROOT)): sha(p) for p in
        [out / "protocol.json", out / "fit-complete.json", *outputs]}
    write(out / "score-report.json", result)
    write(out / "score-output-sha256.json", {p.name: sha(p) for p in [*outputs, out / "score-report.json"]})
    print(json.dumps(result["decision"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
