"""Independent saved-output audit; never imports the experiment's training/scoring code."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = ROOT / "artifacts/roi-aux-labels-20261115"
ARMS = ("control", "auxiliary", "incumbent3", "incumbent15")
COHORTS = ("historical", "judged389", "nearpost21")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    a = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + a), a / (1 + a))


def auxiliary_math(score, counts, labels, weights):
    """Separate BCE expression and exact derivatives for the fixed shared score."""
    score = np.asarray(score, dtype=float)
    counts = np.asarray(counts, dtype=float)
    labels = np.asarray(labels, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if np.any(counts < 4) or labels.shape != (len(score), 3):
        raise ValueError("Invalid synthetic cumulative-label dimensions")
    base = -np.log(counts - 1)
    q = np.arange(1, 4)[None, :] / counts[:, None]
    offsets = np.log(q / (1 - q)) - base[:, None]
    logits = score[:, None] + offsets
    p = sigmoid(logits)
    w = weights / weights.sum()
    loss = np.sum((np.logaddexp(0, logits) - labels * logits) * w)
    grad = np.sum((p - labels) * w, axis=1)
    hess = np.sum(p * (1 - p) * w, axis=1)
    return float(loss), grad, hess, p


def selftest():
    scores = np.array([-3., -.4, .8, 4.])
    counts = np.array([4, 6, 13, 18])
    labels = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 1, 1]])
    errors = []
    for weights in ((1., 0., 0.), (1., .5, .25)):
        _, gradient, hessian, p = auxiliary_math(scores, counts, labels, weights)
        np.testing.assert_array_less(-np.ones_like(p), p)
        if not (np.all(p > 0) and np.all(p < 1) and np.all(np.diff(p, axis=1) >= 0)):
            raise AssertionError("Cumulative probabilities are invalid")
        for i in range(len(scores)):
            step = np.zeros_like(scores)
            step[i] = 1e-4
            high, high_g, _, _ = auxiliary_math(scores + step, counts, labels, weights)
            low, low_g, _, _ = auxiliary_math(scores - step, counts, labels, weights)
            numerical_g = (high - low) / (2e-4)
            numerical_h = (high_g[i] - low_g[i]) / (2e-4)
            np.testing.assert_allclose(numerical_g, gradient[i], atol=2e-9, rtol=0)
            np.testing.assert_allclose(numerical_h, hessian[i], atol=2e-9, rtol=0)
            errors.append(max(abs(numerical_g - gradient[i]), abs(numerical_h - hessian[i])))
    _, g, h, _ = auxiliary_math(scores, counts, labels, (1, 0, 0))
    np.testing.assert_allclose(g, sigmoid(scores) - labels[:, 0], atol=1e-15)
    np.testing.assert_allclose(h, sigmoid(scores) * (1 - sigmoid(scores)), atol=1e-15)
    _, _, _, extreme = auxiliary_math(np.array([-100., 100.]), np.array([4, 18]),
                                      np.array([[0, 0, 0], [1, 1, 1]]), (1, .5, .25))
    if not np.isfinite(extreme).all() or np.any(np.diff(extreme, axis=1) < 0):
        raise AssertionError("Extreme-logit check failed")
    return {"status": "PASS", "finite_difference_cases": len(errors),
            "max_derivative_difference": float(max(errors))}


def compare(value, expected, name):
    if expected is None or value is None:
        if expected is not value:
            raise AssertionError(f"{name}: null mismatch ({value}, {expected})")
    else:
        np.testing.assert_allclose(value, expected, atol=1e-8, rtol=1e-10, err_msg=name)


def binary_loss(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def ledger_and_metrics(frame, arm, official):
    probability = frame[f"{arm}_win"].to_numpy(float)
    outcome = frame.won.to_numpy(float)
    if not (np.isfinite(probability).all() and np.all((probability > 0) & (probability < 1))):
        raise ValueError(f"Invalid {arm} win probabilities")
    sums = frame.groupby("race_id")[f"{arm}_win"].transform("sum").to_numpy(float)
    pnorm = probability / sums
    selected = probability * frame.odds.to_numpy(float) > 1.2
    returns = frame.payout_yen.to_numpy(float) if official else outcome * frame.odds.to_numpy(float) * 100
    work = frame[["race_id", "race_date"]].copy()
    work["n_bets"] = selected.astype(int)
    work["n_hits"] = (selected & (returns > 0)).astype(int)
    work["stake_yen"] = 100 * selected.astype(int)
    work["return_yen"] = np.where(selected, returns, 0)
    daily = work.groupby("race_date").agg(n_races=("race_id", "nunique"),
        n_bets=("n_bets", "sum"), n_hits=("n_hits", "sum"),
        stake_yen=("stake_yen", "sum"), return_yen=("return_yen", "sum")).reset_index()
    daily["profit_yen"] = daily.return_yen - daily.stake_yen
    daily["arm"] = arm
    counts = np.bincount(np.minimum((probability * 10).astype(int), 9), minlength=10)
    residual = np.bincount(np.minimum((probability * 10).astype(int), 9),
                           weights=outcome - probability, minlength=10)
    ece = np.abs(residual[counts > 0]).sum() / len(frame)
    totals = daily[["n_bets", "n_hits", "stake_yen", "return_yen", "profit_yen"]].sum()
    metrics = {key: float(value) for key, value in totals.items()}
    metrics.update(roi=float(totals.return_yen / totals.stake_yen) if totals.stake_yen else None,
        winner_nll=float(-np.log(pnorm[outcome.astype(bool)]).mean()),
        win_brier=float(np.mean((probability - outcome) ** 2)),
        win_binary_logloss=binary_loss(outcome, probability), win_ece=float(ece),
        sum_p_mean=float(frame.groupby("race_id")[f"{arm}_win"].sum().mean()))
    for k in (2, 3):
        col = f"{arm}_top{k}"
        metrics[f"top{k}_binary_logloss"] = None
        if col in frame:
            pk = frame[col].to_numpy(float)
            if not (np.isfinite(pk).all() and np.all((pk >= probability) & (pk <= 1))):
                raise ValueError(f"Invalid cumulative head {col}")
            if k == 3 and np.any(pk < frame[f"{arm}_top2"].to_numpy(float)):
                raise ValueError("Top3 below top2")
            metrics[f"top{k}_binary_logloss"] = binary_loss(frame[f"y_top{k}"].to_numpy(float), pk)
    return daily, metrics


def contrast(daily, arms, n_races):
    left = daily.loc[daily.arm.eq("auxiliary")].sort_values("race_date")
    right = daily.loc[daily.arm.eq("control")].sort_values("race_date")
    result = {"roi_difference": None,
        "profit_difference_yen": arms["auxiliary"]["profit_yen"] - arms["control"]["profit_yen"],
        "profit_per_race_difference": (arms["auxiliary"]["profit_yen"] - arms["control"]["profit_yen"]) / n_races,
        "nll_difference": arms["auxiliary"]["winner_nll"] - arms["control"]["winner_nll"],
        "roi_difference_interval": None, "profit_per_race_difference_interval": None}
    if arms["auxiliary"]["roi"] is not None and arms["control"]["roi"] is not None:
        result["roi_difference"] = arms["auxiliary"]["roi"] - arms["control"]["roi"]
    if len(left) > 1:
        multiplicities = np.random.default_rng(20261115).multinomial(
            len(left), np.full(len(left), 1 / len(left)), size=4000)
        roi_reps = []
        for table in (left, right):
            den = multiplicities @ table.stake_yen.to_numpy(float)
            num = multiplicities @ table.return_yen.to_numpy(float)
            roi_reps.append(np.divide(num, den, out=np.full(4000, np.nan), where=den > 0))
        delta = roi_reps[0] - roi_reps[1]
        finite = np.isfinite(delta)
        if finite.any():
            result["roi_difference_interval"] = np.quantile(delta[finite], [.0125, .9875]).tolist()
        races = multiplicities @ left.n_races.to_numpy(float)
        profit = multiplicities @ (left.profit_yen.to_numpy(float) - right.profit_yen.to_numpy(float))
        result["profit_per_race_difference_interval"] = np.quantile(profit / races, [.0125, .9875]).tolist()
    return result


def audit_cohort(frame, stored_daily, reported, official):
    frame = frame.copy()
    frame["race_date"] = pd.to_datetime(frame.race_date).dt.strftime("%Y-%m-%d")
    if frame.duplicated(["race_id", "horse_id"]).any() or frame.duplicated(["race_id", "horse_number"]).any():
        raise ValueError("Duplicate full-field key")
    group = frame.groupby("race_id")
    if not group.size().eq(group.field_size.first()).all() or (group.size() < 4).any():
        raise ValueError("Incomplete/small field")
    if not group.won.sum().eq(1).all() or group.race_date.nunique().max() != 1:
        raise ValueError("Winner/date inconsistency")
    labels = frame[["won", "y_top2", "y_top3"]].to_numpy(float)
    if not np.isin(labels, [0, 1]).all() or np.any(np.diff(labels, axis=1) < 0):
        raise ValueError("Invalid nested binary labels")
    if not np.isfinite(frame.odds).all() or (frame.odds < 1).any():
        raise ValueError("Invalid quote prices")
    ledgers, arms = [], {}
    for arm in ARMS:
        daily, metrics = ledger_and_metrics(frame, arm, official)
        ledgers.append(daily)
        arms[arm] = metrics
        for key, value in metrics.items():
            if key not in reported["arms"][arm]:
                raise ValueError(f"Report missing {arm}.{key}")
            compare(value, reported["arms"][arm][key], f"{arm}.{key}")
    expected = pd.concat(ledgers, ignore_index=True).sort_values(["arm", "race_date"]).reset_index(drop=True)
    actual = stored_daily.copy()
    actual["race_date"] = pd.to_datetime(actual.race_date).dt.strftime("%Y-%m-%d")
    actual = actual.sort_values(["arm", "race_date"]).reset_index(drop=True)
    if not expected[["arm", "race_date"]].equals(actual[["arm", "race_date"]]):
        raise ValueError("Saved daily key coverage differs")
    for col in ("n_races", "n_bets", "stake_yen", "return_yen", "profit_yen"):
        compare(expected[col].to_numpy(), actual[col].to_numpy(), f"daily.{col}")
    comparison = contrast(expected, arms, frame.race_id.nunique())
    for key, value in comparison.items():
        compare(value, reported["contrasts"]["auxiliary_minus_control"][key], f"contrast.{key}")
    for key, value in (("n_races", frame.race_id.nunique()), ("n_horses", len(frame)),
                       ("n_days", frame.race_date.nunique())):
        compare(value, reported[key], key)
    for year, part in frame.groupby("year"):
        report_year = reported["by_year"][str(year)]
        for arm in ARMS:
            _, metrics = ledger_and_metrics(part, arm, official)
            for key, value in metrics.items():
                if key in report_year["arms"][arm]:
                    compare(value, report_year["arms"][arm][key], f"year{year}.{arm}.{key}")
    return {"status": "PASS", "n_races": int(frame.race_id.nunique()),
            "n_horses": len(frame), "n_days": int(frame.race_date.nunique()),
            "arms": arms, "auxiliary_minus_control": comparison}


def verify_protocol(out):
    path = out / "protocol.json"
    doc = json.loads(path.read_text())
    checked = {}
    def visit(node):
        if not isinstance(node, dict):
            return
        for key, value in node.items():
            if isinstance(value, dict) and "sha256" in key:
                for name, digest in value.items():
                    if isinstance(digest, str) and len(digest) == 64:
                        source = Path(name) if Path(name).is_absolute() else ROOT / name
                        if not source.is_file() or sha(source) != digest:
                            raise ValueError(f"Frozen input/source changed: {name}")
                        checked[name] = digest
            elif isinstance(value, dict):
                visit(value)
    visit(doc)
    if not checked:
        raise ValueError("No frozen source/input SHA map found")
    return {"protocol_sha256": sha(path), "verified_files": len(checked)}


def audit(out):
    bound = verify_protocol(out)
    report = json.loads((out / "report.json").read_text())
    result = {"status": "PASS", "scope": "Independent fixed-loss finite differences, saved predictions, full fields, daily accounting, metrics and paired-day bootstrap; not independent retraining",
              "mathematics": selftest(), "binding": bound, "cohorts": {}, "inputs_sha256": {}}
    for cohort in COHORTS:
        pred = out / f"{cohort}-predictions.parquet"
        daily = out / f"{cohort}-daily.parquet"
        result["cohorts"][cohort] = audit_cohort(pd.read_parquet(pred), pd.read_parquet(daily),
            report["cohorts"][cohort], official=cohort != "historical")
        result["inputs_sha256"][pred.name] = sha(pred)
        result["inputs_sha256"][daily.name] = sha(daily)
    result["inputs_sha256"]["report.json"] = sha(out / "report.json")
    target = out / "independent-audit.json"
    with target.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": "PASS", "output": str(target), "cohorts": list(result["cohorts"])}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("selftest", "audit"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    arguments = parser.parse_args()
    if arguments.action == "selftest":
        print(json.dumps(selftest()))
    else:
        audit(arguments.out)
