"""Prediction-only diagnostics of the fixed historical F/U mixture, with no fits or DB access."""
# ruff: noqa: E402 -- keep numerical runtimes single-threaded before import.
from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = "1"

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "eval/src"))
from horseracing_eval.metrics import ece_equal_mass
import horseracing_eval.metrics as metric_source

SOURCE = ROOT / "artifacts/heterogeneous-mixture-20261105"
OUTPUT = ROOT / "artifacts/forecast-quality-20261107"
ARMS = ("control", "candidate")
HEADS = ("win", "top2", "top3")
PRIMARY = ("top1_win", "top1_top3", "top3_winner_capture")
CONFIG = {
    "primary_period": ["2021-01-01", "2026-08-23"],
    "regime": "preweight", "candidate": "fixed_136_U_all_seeds_registered_allocation",
    "ranking": "descending saved win probability; horse_number null last; horse_id ascending",
    "ranking_population": "existing eligible single-winner whole races",
    "quality_population": "existing complete_results whole races, separately counted",
    "top1_top2": "descriptive only",
    "primary_metrics": list(PRIMARY),
    "bootstrap": {"replicates": 4000, "seed": 20261107, "unit": "race_day", "alpha": .05/3},
    "quote_subset": "exact whole fields from original quote151 input; descriptive only",
    "new_fits": 0, "db_access": False, "can_adopt": False,
    "eligible_for_verdict": False, "untouched_holdout": False,
    "limitations": [
        "Repeatedly inspected historical development data, not a new holdout.",
        "Annual candidate native bodies/preprocessors/calibrators were not preserved.",
        "Quote inputs are observed pre-race prices combined with reconstructed annual features.",
        "Derived top2/top3 labels may contain non-winner ties; original scoring flags are retained.",
        "Top1 outcome rates compare each arm's own selections, not the same selected horses.",
        "No market-only ranking baseline is introduced; this is an F-versus-U diagnostic, not adoption.",
        "Saved output coverage is not evidence of operational prediction availability.",
    ],
}


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, data) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False, default=str)
        handle.write("\n")


def validate(frame: pd.DataFrame) -> None:
    if frame.empty or frame.duplicated(["race_id", "horse_id"]).any():
        raise ValueError("Empty or duplicate prediction identities")
    if not frame.race_id.astype(str).str.fullmatch(r"\d{12}").all():
        raise ValueError("Invalid race identity")
    if frame.groupby("race_id").race_date.nunique().ne(1).any():
        raise ValueError("Race date varies within field")
    if not frame.race_date.between("2020-01-01", "2026-08-23").all():
        raise ValueError("Prediction date outside frozen source range")
    for flag in ("eligible", "complete_results"):
        if not pd.api.types.is_bool_dtype(frame[flag]) or frame.groupby("race_id")[flag].nunique().ne(1).any():
            raise ValueError("Invalid or partial-race scoring flags")
    eligible = frame.loc[frame.eligible]
    if eligible.groupby("race_id").y_win.sum().ne(1).any():
        raise ValueError("Eligible race does not have one winner")
    complete = frame.loc[frame.complete_results]
    if not np.isin(complete[[f"y_{h}" for h in HEADS]], [0, 1]).all():
        raise ValueError("Complete labels must be binary")
    for arm in ARMS:
        probabilities = frame[[f"{arm}_p_{head}" for head in HEADS]].to_numpy(float)
        if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1 + 1e-10).any():
            raise ValueError("Invalid probability domain")
        if (probabilities[:, 0] <= 0).any() or (np.diff(probabilities, axis=1) < -1e-10).any():
            raise ValueError("Invalid probability ordering")
        sums = pd.DataFrame(probabilities).groupby(frame.race_id.to_numpy()).sum().to_numpy()
        if not np.allclose(sums, [1, 2, 3], atol=1e-8, rtol=0):
            raise ValueError("Incomplete field or probability sums differ")


def quality(frame: pd.DataFrame, arm: str) -> dict:
    complete = frame.loc[frame.complete_results]
    winner = frame.loc[frame.eligible & frame.y_win.eq(1)]
    result = {
        "n_valid_races": int(frame.race_id.nunique()), "n_started_rows": len(frame),
        "n_complete_races": int(complete.race_id.nunique()), "n_complete_rows": len(complete),
        "n_eligible_races": len(winner), "n_eligible_days": int(winner.race_date.nunique()),
        "winner_nll": float(-np.log(winner[f"{arm}_p_win"]).mean()), "heads": {},
    }
    for head in HEADS:
        probabilities = complete[f"{arm}_p_{head}"].to_numpy(float)
        labels = complete[f"y_{head}"].to_numpy(float)
        clipped = np.clip(probabilities, 1e-15, 1-1e-15)
        result["heads"][head] = {
            "logloss": float(-(labels*np.log(clipped)+(1-labels)*np.log1p(-clipped)).mean()),
            "brier": float(np.square(probabilities-labels).mean()),
            "ece": ece_equal_mass(probabilities, labels, bins=10)["ece"],
        }
    return result


def selection_outcomes(frame: pd.DataFrame, arm: str) -> pd.DataFrame:
    ranked = frame.loc[frame.eligible].sort_values(
        ["race_id", f"{arm}_p_win", "horse_number", "horse_id"],
        ascending=[True, False, True, True], na_position="last", kind="stable",
    ).copy()
    ranked["rank"] = ranked.groupby("race_id").cumcount()+1
    top = ranked.loc[ranked["rank"].eq(1)].set_index("race_id")
    result = top[["race_date", "horse_id", "y_win", "y_top2", "y_top3"]].rename(columns={
        "horse_id": f"{arm}_top1_horse_id", "y_win": f"{arm}_top1_win",
        "y_top2": f"{arm}_top1_top2", "y_top3": f"{arm}_top1_top3",
    })
    result[f"{arm}_top3_winner_capture"] = ranked.loc[ranked["rank"].le(3)].groupby("race_id").y_win.sum()
    return result.reset_index()


def rates(ledger: pd.DataFrame) -> dict:
    return {
        "n_races": len(ledger), "n_days": int(ledger.race_date.nunique()),
        "arms": {arm: {metric: float(ledger[f"{arm}_{metric}"].mean())
                       for metric in (*PRIMARY, "top1_top2")} for arm in ARMS},
        "top1_selection_changed_races": int(ledger.control_top1_horse_id.ne(ledger.candidate_top1_horse_id).sum()),
    }


def bootstrap(ledger: pd.DataFrame) -> dict:
    differences = ledger[[f"candidate_{metric}" for metric in PRIMARY]].to_numpy(float)
    differences -= ledger[[f"control_{metric}" for metric in PRIMARY]].to_numpy(float)
    day_ids, inverse = np.unique(ledger.race_date.to_numpy(), return_inverse=True)
    sums = np.zeros((len(day_ids), len(PRIMARY)))
    np.add.at(sums, inverse, differences)
    counts = np.bincount(inverse)
    if len(day_ids) < 2:
        raise ValueError("Primary bootstrap requires at least two race days")
    rng = np.random.default_rng(CONFIG["bootstrap"]["seed"])
    draws = rng.multinomial(len(day_ids), np.full(len(day_ids), 1/len(day_ids)), size=4000)
    estimates = (draws@sums)/(draws@counts)[:, None]
    alpha = CONFIG["bootstrap"]["alpha"]
    return {metric: {"difference": float(differences[:, index].mean()),
                     "ci_low": float(np.quantile(estimates[:, index], alpha/2)),
                     "ci_high": float(np.quantile(estimates[:, index], 1-alpha/2)),
                     "confidence": 1-alpha, "n_days": len(day_ids)}
            for index, metric in enumerate(PRIMARY)}


def exact_quote_subset(frame: pd.DataFrame, quote: pd.DataFrame) -> pd.DataFrame:
    keys = ["race_id", "horse_id"]
    if quote.duplicated(keys).any():
        raise ValueError("Duplicate quote field")
    subset = frame.loc[frame.race_id.isin(quote.race_id)]
    left = subset[keys+["horse_number", "race_date"]].sort_values(keys).reset_index(drop=True)
    right = quote[keys+["horse_number", "race_date"]].sort_values(keys).reset_index(drop=True)
    right["race_date"] = pd.to_datetime(right.race_date)
    pd.testing.assert_frame_equal(left, right, check_dtype=False)
    return subset


def run() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT/"protocol.json").exists():
        raise FileExistsError("Preserve the previous attempt; do not overwrite protocol")
    input_paths = [SOURCE/name for name in ("mixture-preweight.parquet", "quote151-input.parquet",
        "prepare-receipt.json", "score-report.json", "score-output-sha256.json", "completion-validation.json")]
    sources = [Path(__file__), Path(__file__).with_name("test_run.py"), Path(metric_source.__file__)]
    bindings = {str(path.relative_to(ROOT)): sha(path) for path in input_paths+sources}
    manifest = json.loads((SOURCE/"score-output-sha256.json").read_text())
    for name in ("mixture-preweight.parquet", "quote151-input.parquet"):
        if sha(SOURCE/name) != manifest[name]:
            raise ValueError("Reviewed source prediction/quote hash differs")
    if sha(SOURCE/"mixture-preweight.parquet") != "7de86050c70c907d807155054ea85ec8fa3fae764e80c6db7f8970f5c6784222":
        raise ValueError("Fixed candidate identity differs")
    write_json(OUTPUT/"protocol.json", {"config": CONFIG, "input_and_source_sha256": bindings,
        "independent_design_review": "Parent reviewed before source creation and outcome scoring"})
    frame = pd.read_parquet(SOURCE/"mixture-preweight.parquet")
    frame["race_date"] = pd.to_datetime(frame.race_date)
    validate(frame)
    primary = frame.loc[frame.race_date.between(*CONFIG["primary_period"])].copy()
    reference = json.loads((SOURCE/"score-report.json").read_text())["accuracy"]["preweight"]["primary"]["arms"]
    computed_quality = {arm: quality(primary, arm) for arm in ARMS}
    for arm in ARMS:
        for key in ("n_valid_races", "n_started_rows", "n_complete_races", "n_complete_rows", "n_eligible_races", "n_eligible_days", "winner_nll"):
            if not np.isclose(computed_quality[arm][key], reference[arm][key], atol=1e-12, rtol=0):
                raise ValueError(f"Original metric parity failed: {arm}/{key}")
        for head in HEADS:
            for metric in ("logloss", "brier", "ece"):
                if not np.isclose(computed_quality[arm]["heads"][head][metric], reference[arm]["heads"][head][metric], atol=1e-12, rtol=0):
                    raise ValueError(f"Original metric parity failed: {arm}/{head}/{metric}")
    control = selection_outcomes(primary, "control")
    candidate = selection_outcomes(primary, "candidate")
    ledger = control.merge(candidate.drop(columns="race_date"), on="race_id", validate="one_to_one")
    if len(ledger) != computed_quality["control"]["n_eligible_races"]:
        raise ValueError("Selection ledger lost a race")
    quote_subset = exact_quote_subset(primary, pd.read_parquet(SOURCE/"quote151-input.parquet"))
    quote_ledger = ledger.loc[ledger.race_id.isin(quote_subset.race_id)]
    result = {"config": CONFIG, "source_parity": "PASS", "quality": computed_quality,
        "ranking": rates(ledger), "ranking_difference_intervals": bootstrap(ledger),
        "yearly": {str(year): {"ranking": rates(group),
            "quality": {arm: quality(primary.loc[primary.race_date.dt.year.eq(year)], arm) for arm in ARMS}}
            for year, group in ledger.groupby(ledger.race_date.dt.year)},
        "quote_subset": {"ranking": rates(quote_ledger),
            "quality": {arm: quality(quote_subset, arm) for arm in ARMS},
            "descriptive_only": True},
        "deployment": {"ready": False, "reason": "Candidate annual native artifacts not preserved; historical diagnostics are not prospective validation"},
    }
    with (OUTPUT/"race-outcomes.parquet").open("xb") as handle:
        ledger.to_parquet(handle, index=False)
    write_json(OUTPUT/"summary.json", result)
    if any(sha(ROOT/name) != digest for name, digest in bindings.items()):
        raise ValueError("Input/source mutated during scoring")
    write_json(OUTPUT/"completion.json", {"status": "PASS", "source_parity": "PASS", "new_fits": 0,
        "protocol_sha256": sha(OUTPUT/"protocol.json"), "summary_sha256": sha(OUTPUT/"summary.json"),
        "race_outcomes_sha256": sha(OUTPUT/"race-outcomes.parquet"), "can_adopt": False})
    print(json.dumps({"ranking": result["ranking"], "intervals": result["ranking_difference_intervals"],
        "quote_subset": result["quote_subset"]["ranking"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()
