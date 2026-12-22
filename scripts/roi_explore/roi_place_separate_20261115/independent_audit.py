"""Independent audit of separate binary place models and frozen single-win outputs.

No experiment runner, scoring module, or model trainer is imported here.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = ROOT / "artifacts/roi-place-separate-20261115"
ARMS = ("baseline", "candidate")
COHORTS = ("qualified_pdf", "legacy_partial", "nearpost21")
KEYS = ["race_id", "horse_id"]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def assert_same(value, expected, name):
    if value is None or expected is None:
        if value is not expected:
            raise AssertionError(f"{name}: null mismatch")
    elif isinstance(value, str) or isinstance(expected, str):
        if value != expected:
            raise AssertionError(f"{name}: string mismatch")
    else:
        np.testing.assert_allclose(value, expected, atol=1e-8, rtol=1e-10, err_msg=name)


def harville_heads(win):
    """Direct enumeration of the first three sequential selection positions."""
    p = np.asarray(win, float)
    if p.ndim != 1 or len(p) < 3 or not np.isfinite(p).all() or (p <= 0).any():
        raise ValueError("Invalid positive win field")
    p = p / p.sum()
    size = len(p)
    second = np.zeros(size)
    third = np.zeros(size)
    index = np.arange(size)
    first_second = p[:, None] * p[None, :] / (1 - p[:, None])
    distinct = index[:, None] != index[None, :]
    denominator = 1 - p[:, None] - p[None, :]
    for horse in range(size):
        first = index != horse
        second[horse] = p[horse] * np.sum(p[first] / (1 - p[first]))
        mask = distinct & first[:, None] & first[None, :]
        terms = np.divide(first_second, denominator, out=np.zeros_like(denominator), where=mask)
        third[horse] = p[horse] * terms.sum()
    return p + second, p + second + third


def validate_field(frame, roi=False):
    if frame.empty or frame.duplicated(KEYS).any() or frame.duplicated(["race_id", "horse_number"]).any():
        raise ValueError("Empty or duplicate full-field identities")
    groups = frame.groupby("race_id")
    if not groups.size().eq(groups.n.first()).all() or groups.n.nunique().ne(1).any():
        raise ValueError("Incomplete or inconsistent full field")
    if groups.race_date.nunique().ne(1).any() or groups.y_win.sum().ne(1).any():
        raise ValueError("Race date or winner identity differs")
    labels = frame[["y_win", "y_top2", "y_top3"]].to_numpy(float)
    if not np.isin(labels, [0, 1]).all() or (np.diff(labels, axis=1) < 0).any():
        raise ValueError("Invalid cumulative outcome labels")
    if roi and frame.n.lt(8).any():
        raise ValueError("Unproved sale-start place cardinality for small field")
    probabilities = frame[["p_win", *[f"{a}_top{k}" for a in ARMS for k in (2, 3)]]].to_numpy(float)
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("Invalid probability domain")


def quality_metrics(frame, arm):
    values = {}
    for k in (2, 3):
        y = frame[f"y_top{k}"].to_numpy(float)
        raw = frame[f"{arm}_top{k}"].to_numpy(float)
        p = np.clip(raw, 1e-15, 1 - 1e-15)
        bins = np.minimum((raw * 10).astype(int), 9)
        residual = np.bincount(bins, weights=y - raw, minlength=10)
        values[f"top{k}_binary_logloss"] = float(-np.mean(y * np.log(p) + (1-y) * np.log1p(-p)))
        values[f"top{k}_brier"] = float(np.mean((y - raw) ** 2))
        values[f"top{k}_ece"] = float(np.abs(residual).sum() / len(frame))
        values[f"top{k}_sum_mean"] = float(frame.groupby("race_id")[f"{arm}_top{k}"].sum().mean())
    return values


def quality_audit(frame, reported):
    validate_field(frame)
    baseline_error = 0.
    for _, rows in frame.groupby("race_id", sort=False):
        two, three = harville_heads(rows.p_win.to_numpy(float))
        baseline_error = max(baseline_error, float(np.max(np.abs(two - rows.baseline_top2))),
                             float(np.max(np.abs(three - rows.baseline_top3))))
    if baseline_error > 1e-9:
        raise AssertionError(f"Frozen winner Harville reference differs: {baseline_error}")
    metrics = {}
    for arm in ARMS:
        metrics[arm] = quality_metrics(frame, arm)
        for key, value in metrics[arm].items():
            if key not in reported[arm]:
                raise ValueError(f"Missing reported quality field: {arm}.{key}")
            assert_same(value, reported[arm][key], f"quality.{arm}.{key}")
        metrics[arm]["top2_above_top3_count"] = int(frame[f"{arm}_top2"].gt(frame[f"{arm}_top3"]).sum())
        metrics[arm]["win_above_top2_count"] = int(frame.p_win.gt(frame[f"{arm}_top2"]).sum())
    return {"status": "PASS", "n_races": int(frame.race_id.nunique()), "n_horses": len(frame),
            "harville_max_abs_difference": baseline_error, "arms": metrics}


def ledger(frame, arm, cohort):
    # Every accepted ROI field has n>=8, so its sale-start field had at least eight starters.
    p = frame[f"{arm}_top3"].to_numpy(float)
    if cohort == "nearpost21":
        price = frame.saved_place_low.to_numpy(float)
        high = frame.saved_place_high.to_numpy(float)
        if not np.isfinite(price).all() or (price < 1).any() or (high < price).any():
            raise ValueError("Invalid genuine saved place range")
        selected = p * price > 1.0
    else:
        selected = p >= .5
    paid = frame.place_return_yen.to_numpy(float)
    if not np.isfinite(paid).all() or (paid < 0).any() or not np.equal(paid, np.floor(paid)).all():
        raise ValueError("Invalid known integer place returns")
    if not np.array_equal(paid > 0, frame.y_top3.to_numpy(bool)):
        raise ValueError("Known n>=8 place returns disagree with top3 event labels")
    work = frame[["race_id", "race_date"]].copy()
    work["n_bets"] = selected.astype(int)
    work["n_hits"] = (selected & (paid > 0)).astype(int)
    work["stake_yen"] = selected * 100
    work["return_yen"] = np.where(selected, paid, 0)
    daily = work.groupby("race_date").agg(n_races=("race_id", "nunique"), n_bets=("n_bets", "sum"),
        n_hits=("n_hits", "sum"), stake_yen=("stake_yen", "sum"), return_yen=("return_yen", "sum")).reset_index()
    daily["profit_yen"] = daily.return_yen - daily.stake_yen
    daily["arm"] = arm
    totals = daily[["n_bets", "n_hits", "stake_yen", "return_yen", "profit_yen"]].sum()
    metrics = {k: float(v) for k, v in totals.items()}
    metrics["roi"] = float(totals.return_yen / totals.stake_yen) if totals.stake_yen else None
    return daily, metrics


def contrasts(daily, metrics, n_races):
    left = daily[daily.arm.eq("candidate")].sort_values("race_date")
    right = daily[daily.arm.eq("baseline")].sort_values("race_date")
    result = {"roi_difference": None,
              "profit_difference_yen": metrics["candidate"]["profit_yen"] - metrics["baseline"]["profit_yen"],
              "profit_per_race_difference": (metrics["candidate"]["profit_yen"] - metrics["baseline"]["profit_yen"]) / n_races,
              "roi_difference_interval": None, "profit_per_race_difference_interval": None}
    if metrics["candidate"]["roi"] is not None and metrics["baseline"]["roi"] is not None:
        result["roi_difference"] = metrics["candidate"]["roi"] - metrics["baseline"]["roi"]
    if len(left) > 1:
        counts = np.random.default_rng(20261115).multinomial(len(left), np.full(len(left), 1/len(left)), size=4000)
        reps = []
        for table in (left, right):
            denominator = counts @ table.stake_yen.to_numpy(float)
            reps.append(np.divide(counts @ table.return_yen.to_numpy(float), denominator,
                                  out=np.full(4000, np.nan), where=denominator > 0))
        roi_difference = reps[0] - reps[1]
        finite = roi_difference[np.isfinite(roi_difference)]
        result["roi_difference_interval"] = np.quantile(finite, [.0125, .9875]).tolist() if len(finite) else None
        profit = (counts @ (left.profit_yen.to_numpy(float) - right.profit_yen.to_numpy(float))) / (counts @ left.n_races.to_numpy(float))
        result["profit_per_race_difference_interval"] = np.quantile(profit, [.0125, .9875]).tolist()
    return result


def cohort_audit(frame, stored_daily, reported, cohort):
    validate_field(frame, roi=True)
    if cohort == "qualified_pdf":
        source = ROOT / "artifacts/highhit-pdf-qualified-labels-20261108/coordinator-private/retry01/qualified-started.parquet"
        facts = pd.read_parquet(source, columns=["race_id", "horse_number", "horse_id", "official_place_hit",
            "place_return_yen_per100", "settlement_fact_qualified", "official_amount_image_QA"])
        joined = frame.merge(facts, on=["race_id", "horse_number", "horse_id"], how="left", validate="one_to_one")
        if joined.official_place_hit.isna().any() or not joined.settlement_fact_qualified.eq(True).all() or not joined.official_amount_image_QA.eq(True).all():
            raise ValueError("PDF settlement identity or qualification differs")
        assert_same(joined.place_return_yen.to_numpy(), joined.place_return_yen_per100.to_numpy(), "qualified PDF source payout")
        assert_same(joined.y_top3.to_numpy(), joined.official_place_hit.to_numpy(), "qualified PDF source place label")
    days, arms = [], {}
    for arm in ARMS:
        table, arms[arm] = ledger(frame, arm, cohort)
        days.append(table)
        for key, value in arms[arm].items():
            assert_same(value, reported["arms"][arm][key], f"{cohort}.{arm}.{key}")
    expected = pd.concat(days, ignore_index=True).sort_values(["arm", "race_date"]).reset_index(drop=True)
    actual = stored_daily.sort_values(["arm", "race_date"]).reset_index(drop=True)
    if not expected[["arm", "race_date"]].equals(actual[["arm", "race_date"]]):
        raise AssertionError("All-day daily key universe differs")
    for key in ("n_races", "n_bets", "n_hits", "stake_yen", "return_yen", "profit_yen"):
        assert_same(expected[key].to_numpy(), actual[key].to_numpy(), f"{cohort}.daily.{key}")
    change = contrasts(expected, arms, frame.race_id.nunique())
    for key, value in change.items():
        assert_same(value, reported["contrasts"]["candidate_minus_baseline"][key], f"{cohort}.{key}")
    for key, value in (("n_races", frame.race_id.nunique()), ("n_horses", len(frame)), ("n_days", frame.race_date.nunique())):
        assert_same(value, reported[key], f"{cohort}.{key}")
    for year, part in frame.groupby("year"):
        for arm in ARMS:
            _, yearly = ledger(part, arm, cohort)
            for key, value in yearly.items():
                assert_same(value, reported["by_year"][str(year)]["arms"][arm][key], f"{cohort}.{year}.{arm}.{key}")
    return {"status": "PASS", "n_races": int(frame.race_id.nunique()), "n_horses": len(frame),
            "n_days": int(frame.race_date.nunique()), "arms": arms, "candidate_minus_baseline": change}


def verify_protocol(out):
    document = json.loads((out / "protocol.json").read_text())
    digest = sha(out / "protocol.json")
    sidecar = out / "protocol-sha256.json"
    if sidecar.exists():
        assert_same(digest, json.loads(sidecar.read_text())["sha256"], "protocol SHA")
    mapping = document.get("inputs_and_source_sha256", {})
    if not mapping:
        raise ValueError("Missing frozen source/input bindings")
    for name, expected in mapping.items():
        path = Path(name) if Path(name).is_absolute() else ROOT / name
        if sha(path) != expected:
            raise AssertionError(f"Frozen file changed: {name}")
    return {"status": "PASS", "protocol_sha256": digest, "verified_files": len(mapping)}


def verify_winner(out, reported):
    """Reconstruct frozen win prediction directly from unchanged native model bytes."""
    import lightgbm as lgb

    incumbent = ROOT / "artifacts/market_ev/mev-ens15-jrdb-v5"
    record = json.loads((out / "winner-before-sha256.json").read_text())
    before_path = out / "winner-before.parquet"
    assert_same(sha(before_path), record["predictions_sha256"], "winner before prediction SHA")
    for name, expected in record["artifacts"].items():
        path = Path(name) if Path(name).is_absolute() else ROOT / name
        assert_same(sha(path), expected, f"winner artifact {name}")
    spec = json.loads((incumbent / "ensemble.spec.json").read_text())
    manifest = json.loads((incumbent / "ensemble_2026.json").read_text())
    frame = pd.read_parquet(out / "prepared-nearpost21.parquet")
    before = pd.read_parquet(before_path)
    ordered = before[KEYS].merge(frame, on=KEYS, how="left", validate="one_to_one")
    if ordered["horse_number"].isna().any():
        raise ValueError("Frozen winner input full field missing")
    x = ordered[spec["features"]].astype(float).copy()
    for column in spec["cats"]:
        mapping = spec["cat_maps"][column]
        x[column] = [np.nan if pd.isna(value) else float(mapping.get(str(value), np.nan))
                     for value in ordered[column].astype(object)]
    x = x.to_numpy(dtype=np.float32)
    members = []
    for member in manifest["members"]:
        path = incumbent / member["path"]
        assert_same(sha(path), member["sha256"], "frozen winner manifest member")
        booster = lgb.Booster(model_file=str(path))
        members.append(booster.predict(x, num_threads=1))
    after = np.mean(np.vstack(members), axis=0)
    if not np.array_equal(after, before.p_win.to_numpy(float)):
        raise AssertionError("Independent frozen single-win reconstruction changed bits")
    output = pd.read_parquet(out / "nearpost21-predictions.parquet")
    joined = output[KEYS + ["p_win"]].merge(before, on=KEYS, how="left", validate="one_to_one", suffixes=("", "_before"))
    if not np.array_equal(joined.p_win.to_numpy(float), joined.p_win_before.to_numpy(float)):
        raise AssertionError("ROI output uses altered single-win probabilities")
    expected = {"artifact_files": len(record["artifacts"]), "artifact_sha_unchanged": True,
                "fixed_input_predictions_bit_identical": True, "max_abs_difference": 0., "single_win_new_fits": 0}
    for key, value in expected.items():
        assert_same(value, reported[key], f"winner invariance {key}")
    return {"status": "PASS", "independent_predictions_bit_identical": True, "n_horses": len(before), **expected}


def selftest():
    uniform2, uniform3 = harville_heads(np.ones(8))
    np.testing.assert_allclose(uniform2, .25, atol=1e-15)
    np.testing.assert_allclose(uniform3, .375, atol=1e-15)
    win = np.array([.5, .25, .15, .1])
    direct = np.zeros((2, len(win)))
    for order in itertools.permutations(range(len(win)), 3):
        likelihood = win[order[0]] * win[order[1]] / (1-win[order[0]]) * win[order[2]] / (1-win[order[0]]-win[order[1]])
        for i in order[:2]:
            direct[0, i] += likelihood
        for i in order:
            direct[1, i] += likelihood
    heads = harville_heads(win)
    np.testing.assert_allclose(heads, direct, atol=1e-15)
    rows = []
    for day in ("2026-01-01", "2026-01-02"):
        for i in range(8):
            rows.append({"race_id": day, "race_date": day, "year": 2026, "horse_id": str(i), "horse_number": i+1,
                         "n": 8, "p_win": 1/8, "y_win": int(i==0), "y_top2": int(i<2), "y_top3": int(i<3),
                         "baseline_top2": .25, "baseline_top3": .5 if i in (0, 3) else .1,
                         "candidate_top2": .25, "candidate_top3": .6 if i==0 else .1,
                         "saved_place_low": 3. if i==3 else 2., "saved_place_high": 4.,
                         "place_return_yen": 150 if i==0 else (100 if i in (1, 2) else 0)})
    frame = pd.DataFrame(rows)
    left, candidate = ledger(frame, "candidate", "nearpost21")
    right, baseline = ledger(frame, "baseline", "nearpost21")
    if baseline["n_bets"] != 2 or baseline["return_yen"] != 0 or candidate["n_bets"] != 2 or candidate["return_yen"] != 300:
        raise AssertionError("Strict price threshold or integer accounting differs")
    change = contrasts(pd.concat([left, right]), {"candidate": candidate, "baseline": baseline}, 2)
    np.testing.assert_allclose(change["roi_difference_interval"], [1.5, 1.5])
    np.testing.assert_allclose(change["profit_per_race_difference_interval"], [150., 150.])
    return {"status": "PASS", "checks": ["uniform Harville", "enumerated permutations", "strict quote EV boundary",
            "integer payout accounting", "paired all-day bootstrap"], "permutations": 24}


def audit(out):
    binding = verify_protocol(out)
    report = json.loads((out / "report.json").read_text())
    quality_path = out / "quality-predictions.parquet"
    result = {"status": "PASS", "scope": "Independent probability algebra, saved forecasts, complete fields, quality and ROI ledgers; no independent retraining",
              "binding": binding, "selftest": selftest(), "quality": quality_audit(pd.read_parquet(quality_path), report["quality"]),
              "cohorts": {}, "input_sha256": {quality_path.name: sha(quality_path), "report.json": sha(out / "report.json")}}
    for cohort in COHORTS:
        prediction, daily = out / f"{cohort}-predictions.parquet", out / f"{cohort}-daily.parquet"
        result["cohorts"][cohort] = cohort_audit(pd.read_parquet(prediction), pd.read_parquet(daily), report["cohorts"][cohort], cohort)
        result["input_sha256"][prediction.name] = sha(prediction)
        result["input_sha256"][daily.name] = sha(daily)
    result["winner_invariance"] = verify_winner(out, report["winner_invariance"])
    with (out / "independent-audit.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": "PASS", "cohorts": list(result["cohorts"]), "binding": binding}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("selftest", "audit"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    arguments = parser.parse_args()
    if arguments.action == "selftest":
        print(json.dumps(selftest()))
    else:
        audit(arguments.out)
