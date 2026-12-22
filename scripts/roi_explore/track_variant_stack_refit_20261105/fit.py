"""Twenty-five chronological coefficient optimizations; no booster/calibrator fit."""
# ruff: noqa: E402 -- prepare sets native thread limits before numerical imports.
from __future__ import annotations

import argparse
import hashlib
import importlib.util
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("vstack_fit_prepare", HERE / "prepare.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
A = P.module("vstack_original151_analysis", HERE.parent / "roi_prediction_ablation_151/analysis.py")
import numpy as np
import pandas as pd
import threadpoolctl

ROOT, OUT, OLD = P.ROOT, P.OUT, P.OLD
KEYS, REGIMES = P.KEYS, P.REGIMES
YEARS = tuple(range(2022, 2027))
CONFIG = {"annual_years": list(YEARS), "training_from": 2020,
    "fit_count": 25, "smoke_fit_count": 5, "new_booster_fits": 0, "new_calibrator_fits": 0,
    "method": "L-BFGS-B", "bounds": [0., 5.],
    "options": {"ftol": 1e-13, "gtol": 1e-8, "maxiter": 1000},
    "projected_gradient_max": 2e-6, "coefficient_AA_atol": 1e-8, "prediction_AA_atol": 1e-10,
    "tickets_AA": "strict EV1/EV1.2 exact key sets at both regimes; all original151 policy accounts",
    "initial": "roi_only[1,0]; each F/V full model starts at same newly fitted reduced theta plus0",
    "variant_coefficient_keys": "canonical original151 p_pred_<regime>; actual fit column p_variant_<regime>",
    "can_adopt": False, "eligible_for_verdict": False, "untouched_holdout": False}
sha, read, write, save = P.sha, P.read, P.write, P.save


def source_paths():
    return sorted(set([Path(__file__), Path(A.__file__), *P.source_paths(),
        *P.D.local_closure({"vstack_analysis": Path(A.__file__)})]))


def input_paths(out=OUT):
    return [Path(out) / n for n in ("prepared-input.parquet", "prepare-protocol.json", "prepare-receipt.json", "prepare-output-sha256.json")] + [OLD / "comparison/summary.json", OLD / "comparison/predictions.parquet"]


def array_sha(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def optimize(frame, columns, initial):
    """The original151 objective/solver call, with the complete optimizer receipt."""
    starts, ridx = A.group_structure(frame)
    values = frame[columns].to_numpy(float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Invalid stack fit probabilities")
    x = np.log(values)
    wins = np.flatnonzero(frame.won.to_numpy(bool))
    with threadpoolctl.threadpool_limits(limits=1):
        result = A.minimize(A.objective, np.asarray(initial), args=(x, starts, ridx, wins),
            jac=True, method=CONFIG["method"], bounds=[tuple(CONFIG["bounds"])]*len(columns), options=CONFIG["options"])
    projected = result.x-np.clip(result.x-result.jac, *CONFIG["bounds"])
    if not result.success or np.max(np.abs(projected)) > CONFIG["projected_gradient_max"]:
        raise ValueError(f"Coefficient fit did not converge: {result.message}; projected={projected}")
    info = {"coefficients": dict(zip(columns, result.x.tolist(), strict=True)),
        "train_nll": float(result.fun), "converged": bool(result.success), "iterations": int(result.nit),
        "projected_gradient_max": float(np.max(np.abs(projected)))}
    receipt = {"method": CONFIG["method"], "bounds": CONFIG["bounds"], "options": CONFIG["options"],
        "initial": list(initial), "theta": result.x.tolist(), "success": bool(result.success),
        "status": int(result.status), "message": str(result.message), "function_evaluations": int(result.nfev),
        "gradient_evaluations": int(result.njev), "gradient": result.jac.tolist(),
        "projected_gradient": projected.tolist(), "info": info,
        "log_matrix_sha256": array_sha(x), "winner_positions_sha256": array_sha(wins)}
    return result.x, info, receipt


def split_year(frame, year):
    if year not in YEARS:
        raise ValueError("Unregistered fit/evaluation year")
    train = frame.loc[frame.year.ge(2020) & frame.year.lt(year)].copy()
    test = frame.loc[frame.year.eq(year)].copy()
    if (train.empty or test.empty or sorted(train.year.unique()) != list(range(2020, year))
            or train.race_date.max() >= test.race_date.min()
            or train.race_date.max() >= f"{year}-01-01"):
        raise ValueError("Chronological annual train/test cutoff or warmup differs")
    if set(train.race_id) & set(test.race_id):
        raise ValueError("Annual train/test race overlap")
    return train, test


def fit_one_year(train, test, *, optimizer=optimize):
    """One shared reduced optimization followed by the four fixed full models."""
    if train.empty or test.empty or train.race_date.max() >= test.race_date.min():
        raise ValueError("Training is not strictly before evaluation")
    records, receipts, probabilities = {}, {}, {}
    theta_reduced = None
    for name, variant, regime in (("roi_only", False, None),
            ("control-preweight", False, "preweight"), ("control-full", False, "full"),
            ("variant-preweight", True, "preweight"), ("variant-full", True, "full")):
        columns = ["q", "p_mev"] + ([f"p_pred_{regime}"] if regime else [])
        actual = ["q", "p_mev"] + ([f"p_variant_{regime}" if variant else f"p_pred_{regime}"] if regime else [])
        fit_frame, predict_frame = train.copy(), test.copy()
        if variant:
            fit_frame[f"p_pred_{regime}"] = train[f"p_variant_{regime}"].to_numpy()
            predict_frame[f"p_pred_{regime}"] = test[f"p_variant_{regime}"].to_numpy()
        initial = [1., 0.] if regime is None else [*theta_reduced, 0.]
        started = time.monotonic()
        theta, info, receipt = optimizer(fit_frame, columns, initial)
        if regime is None:
            theta_reduced = theta
        elif info["train_nll"] > records["roi_only"]["train_nll"]+1e-9:
            raise ValueError("Nested full fit is worse than its shared reduced model")
        records[name] = {**info, "fit_from": train.race_date.min(), "fit_through": train.race_date.max(),
            "fit_races": int(train.race_id.nunique()), "fit_rows": len(train),
            "score_from": test.race_date.min(), "score_through": test.race_date.max()}
        probabilities[name] = A.predict_stack(predict_frame, columns, theta)
        receipts[name] = {**receipt, "name": name, "actual_columns": actual,
            "canonical_columns": columns, "fit_metadata": records[name],
            "elapsed_seconds": time.monotonic()-started}
    return records, receipts, probabilities


def _selected_keys(frame, p, threshold):
    chosen = A.select_tickets(frame, p, threshold)
    return set(map(tuple, frame.loc[chosen, KEYS].to_numpy()))


def assert_control_parity(test, records, probabilities, year, old_coefficients, old_predictions):
    checks = {}
    old = old_predictions.set_index(KEYS).loc[pd.MultiIndex.from_frame(test[KEYS])].reset_index()
    for name, arm in (("roi_only", "roi_only"), ("control-preweight", "plus_prediction"), ("control-full", "plus_prediction_full")):
        expected = old_coefficients[str(year)][arm]
        keys = list(records[name]["coefficients"])
        a = np.asarray([records[name]["coefficients"][k] for k in keys])
        b = np.asarray([expected["coefficients"][k] for k in keys])
        coeff_error = float(np.max(abs(a-b)))
        if coeff_error > CONFIG["coefficient_AA_atol"]:
            raise ValueError(f"Original151 coefficient AA failed: {year}/{name}")
        for k in ("fit_from", "fit_through", "fit_races", "fit_rows", "score_from", "score_through"):
            if records[name][k] != expected[k]:
                raise ValueError(f"Original151 fit metadata AA failed: {year}/{name}/{k}")
        if abs(records[name]["train_nll"]-expected["train_nll"]) > CONFIG["prediction_AA_atol"]:
            raise ValueError("Original151 training NLL AA failed")
        prediction_error = float(np.max(abs(probabilities[name]-old[arm].to_numpy(float))))
        if prediction_error > CONFIG["prediction_AA_atol"]:
            raise ValueError(f"Original151 prediction AA failed: {year}/{name}")
        tickets = {}
        for threshold in (1., 1.2):
            actual = _selected_keys(test, probabilities[name], threshold)
            previous = _selected_keys(test, old[arm].to_numpy(float), threshold)
            if actual != previous:
                raise ValueError(f"Original151 exact ticket AA failed: {year}/{name}/{threshold}")
            tag = "ev1" if threshold == 1. else "ev1_2"
            saved = pd.read_parquet(OLD / "comparison" / f"{arm}_{tag}_bets.parquet")
            saved = saved.loc[saved.year.eq(year)]
            if actual != set(map(tuple, saved[KEYS].to_numpy())):
                raise ValueError(f"Original151 saved-ticket AA failed: {year}/{name}/{threshold}")
            tickets[str(threshold)] = len(actual)
        observed_nll = -np.log(probabilities[name][test.won.to_numpy(bool)]).mean()
        previous_nll = -np.log(old.loc[test.won.to_numpy(bool), arm].to_numpy(float)).mean()
        if abs(observed_nll-previous_nll) > CONFIG["prediction_AA_atol"]:
            raise ValueError("Original151 evaluation NLL AA failed")
        checks[name] = {"coefficient_max_abs": coeff_error, "prediction_max_abs": prediction_error,
                        "evaluation_nll_abs_difference": float(abs(observed_nll-previous_nll)),
                        "exact_tickets": tickets, "saved_ticket_keys_exact": True, "fit_metadata_exact": True}
    return checks


def run(out):
    import protocol as frozen
    out = Path(out).resolve()
    document = frozen.verify(out)
    if (out / "fits").exists() or (out / "fit-complete.json").exists():
        raise FileExistsError("Coefficient fitting already attempted; preserve before diagnosed retry")
    P.verify_mapping(read(out / "prepare-output-sha256.json"), out)
    data = pd.read_parquet(out / "prepared-input.parquet")
    A.validate(data)
    data = data.sort_values(["race_date", "race_id", "horse_number", "horse_id"], kind="stable").reset_index(drop=True)
    target = data.loc[data.year.isin(YEARS)].copy().reset_index(drop=True)
    for column in ("p_stack_reduced_all", *[f"p_stack_{arm}_{r}" for arm in ("control", "variant", "transfer") for r in REGIMES]):
        target[column] = np.nan
    original = read(OLD / "comparison/summary.json")
    old_predictions = pd.read_parquet(OLD / "comparison/predictions.parquet")
    control_coefficients, variant_coefficients, receipts, parity = {}, {}, {}, {}
    started = time.monotonic()
    for year in YEARS:
        train, test = split_year(data, year)
        records, details, probabilities = fit_one_year(train, test)
        parity[str(year)] = assert_control_parity(test, records, probabilities, year, original["coefficients"], old_predictions)
        folder = out / "fits" / f"year_{year}"
        folder.mkdir(parents=True)
        shared = {}
        for label, frame in (("train", train), ("test", test)):
            key_path, id_path = folder / f"{label}-keys.parquet", folder / f"{label}-races.json"
            save(key_path, frame[KEYS+["race_date", "horse_number"]])
            write(id_path, frame.race_id.drop_duplicates().tolist())
            shared.update({str(p.relative_to(out)): sha(p) for p in (key_path, id_path)})
        control_coefficients[str(year)] = {"roi_only": records["roi_only"],
            "plus_prediction": records["control-preweight"], "plus_prediction_full": records["control-full"]}
        variant_coefficients[str(year)] = {"roi_only": records["roi_only"],
            "plus_prediction": records["variant-preweight"], "plus_prediction_full": records["variant-full"]}
        for name, detail in details.items():
            destination = folder / name
            destination.mkdir()
            receipt = {"status": "PASS", **detail, "year": year, "config": CONFIG,
                "protocol_sha256": sha(out / "protocol.json"), "prepared_input_sha256": sha(out / "prepared-input.parquet"),
                "train_test_key_hashes": shared, "new_coefficient_fits": 1, "new_booster_fits": 0, "new_calibrator_fits": 0}
            write(destination / "receipt.json", receipt)
            receipts[str((destination / "receipt.json").relative_to(out))] = sha(destination / "receipt.json")
        positions = target.index[target.year.eq(year)]
        target.loc[positions, "p_stack_reduced_all"] = probabilities["roi_only"]
        for regime in REGIMES:
            for arm in ("control", "variant"):
                target.loc[positions, f"p_stack_{arm}_{regime}"] = probabilities[f"{arm}-{regime}"]
            columns = ["q", "p_mev", f"p_pred_{regime}"]
            old = original["coefficients"][str(year)]["plus_prediction" if regime == "preweight" else "plus_prediction_full"]
            transfer_frame = test.copy()
            transfer_frame[f"p_pred_{regime}"] = test[f"p_variant_{regime}"].to_numpy()
            target.loc[positions, f"p_stack_transfer_{regime}"] = A.predict_stack(transfer_frame, columns, [old["coefficients"][c] for c in columns])
        print(f"v_stack_refit year={year} coefficient_fits=5", flush=True)
    if len(receipts) != 25 or target.filter(regex="^p_stack_").isna().any().any():
        raise ValueError("All25 fits and all evaluation probabilities must complete")
    save(out / "predictions.parquet", target)
    write(out / "coefficients-control.json", control_coefficients)
    write(out / "coefficients-variant.json", variant_coefficients)
    write(out / "control-aa.json", {"status": "PASS", "years": parity, "config": CONFIG})
    frozen.verify(out)
    if document != read(out / "protocol.json"):
        raise ValueError("Fitting protocol changed")
    outputs = {n: sha(out / n) for n in ("predictions.parquet", "coefficients-control.json", "coefficients-variant.json", "control-aa.json")}
    write(out / "fit-complete.json", {"status": "PASS", "new_coefficient_fits": 25,
        "new_booster_fits": 0, "new_calibrator_fits": 0, "protocol_sha256": sha(out / "protocol.json"),
        "hashes": outputs, "receipts": receipts, "elapsed_seconds": time.monotonic()-started})


def smoke(out):
    out = Path(out).resolve()
    if (out / "smoke-report.json").exists():
        raise FileExistsError("Smoke already executed")
    out.mkdir(parents=True, exist_ok=True)
    paths = source_paths()
    bindings = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    rows = []
    for race in range(12):
        for horse in range(3):
            p = np.array([.2, .3, .5]) if race % 2 else np.array([.4, .35, .25])
            rows.append(dict(race_id=f"20200101{race:04}", horse_id=f"h{horse}", horse_number=horse+1,
                race_date=f"2020-01-{race+1:02}", year=2020, field_size=3, odds=3., won=horse == race % 3,
                q=1/3, p_mev=p[horse], p_pred_preweight=p[horse], p_pred_full=p[::-1][horse],
                p_variant_preweight=(.7*p+.3/3)[horse], p_variant_full=(.7*p[::-1]+.3/3)[horse]))
    train = pd.DataFrame(rows)
    test = train.iloc[:9].copy()
    test["race_date"], test["year"] = "2022-01-01", 2022
    records, receipts, probabilities = fit_one_year(train, test)
    for p in probabilities.values():
        if not np.allclose(pd.Series(p).groupby(test.race_id).sum(), 1., atol=1e-12, rtol=0):
            raise ValueError("Synthetic smoke probability normalization failed")
    P.verify_mapping(bindings)
    folder = out / "smoke"
    folder.mkdir()
    write(folder / "coefficients.json", records)
    write(folder / "receipts.json", receipts)
    save(folder / "predictions.parquet", pd.DataFrame(probabilities))
    write(out / "smoke-report.json", {"status": "PASS", "new_coefficient_fits": 5,
        "new_booster_fits": 0, "new_calibrator_fits": 0, "synthetic_only": True,
        "source_sha256": bindings,
        "hashes": {str(p.relative_to(out)): sha(p) for p in folder.iterdir() if p.is_file()}})
    print("Synthetic smoke PASS:5 coefficient fits,0 booster/calibrator", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "run"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    (smoke if args.command == "smoke" else run)(args.out)
