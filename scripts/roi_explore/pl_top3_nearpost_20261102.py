"""Replay fixed PL screen models on a saved morning frame and genuine decision quotes."""
from __future__ import annotations

import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training import market_ev

ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "scripts/roi_explore/pl_judged_replay_20261102.py"
_spec = importlib.util.spec_from_file_location("pl_nearpost_model_helper", HELPER)
helper = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(helper)
OUT = ROOT / "artifacts/pl-top3-nearpost-20261102"
FEATURES = ROOT / "artifacts/near_post/2026-10-31/features-c73472cafb06.parquet"
CAPTURE = ROOT / "artifacts/near_post/2026-10-31/capture-20261031-085701.json"
QUOTES = ROOT / "artifacts/odds-change-check-v1-20261102/decision-quotes.json"
SETTLEMENT = ROOT / "artifacts/normalization-check-20261102/snapshot.json"
ARMS = ("pl_top3", "winner_softmax", "binary_baseline", "current_ens15")
CONFIG = {"candidate": "same fixed 24-fit PL screen; no retraining",
          "seeds": [1, 2, 3], "arms": ARMS, "threshold_strict_gt": 1.2, "stake_yen": 100,
          "incumbent_parity": "all 21 whole-race p_ens vectors bit-identical",
          "frame_source": "saved morning full input, same quote odds/popularity, market_structure",
          "additional_cohort_after_candidate_fit": True, "outcomes_previously_seen": True,
          "can_adopt": False, "untouched_holdout": False, "eligible_for_verdict": False}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def restore_race(morning, quote):
    rows = morning.loc[morning.race_id.astype(str).eq(str(quote["race_id"]))].sort_values("horse_number").reset_index(drop=True)
    if rows.empty or rows.duplicated(["horse_id", "horse_number"]).any():
        raise ValueError("Missing/duplicate morning field")
    field = {(str(h["horse_id"]), int(h["horse_number"])) for h in quote["field"]}
    expected = {(str(h["horse_id"]), int(h["horse_number"])) for h in quote["pred"]}
    actual = set(zip(rows.horse_id.astype(str), rows.horse_number.astype(int), strict=True))
    if len(field) != len(quote["field"]) or len(field) != len(rows) or field != actual or expected != field:
        raise ValueError("Quote/morning/prediction full-field mismatch")
    by_number = {int(h["horse_number"]): h for h in quote["field"]}
    rows["odds"] = [float(by_number[int(n)]["win_odds"]) for n in rows.horse_number]
    rows["popularity"] = [float(by_number[int(n)]["popularity"]) if by_number[int(n)].get("popularity") is not None else np.nan for n in rows.horse_number]
    rows["race_id"] = rows.race_id.astype(str)
    return market_ev.market_structure(rows)


def assert_bit_parity(generated, expected):
    if not np.array_equal(np.asarray(generated, dtype=float), np.asarray(expected, dtype=float)):
        raise ValueError("Incumbent is not bit-identical; candidate scoring refused")


def folders():
    return {arm: [helper.PL / f"seed_{seed:02}" if arm == "pl_top3" else
                  helper.CONTROLS / f"seed_{seed:02}" / "year_2026" /
                  ("softmax" if arm == "winner_softmax" else "baseline")
                  for seed in (1, 2, 3)] for arm in ARMS[:3]}


def freeze():
    OUT.mkdir(parents=True, exist_ok=False)
    current = market_ev.EnsembleMarketEvModel.load(helper.ENS, "mev-ens15-v1")
    manifest = current.booster_manifest_for_year(2026)
    paths = [Path(__file__), HELPER, helper.BASE_PATH, Path(market_ev.__file__),
             ROOT / "live/src/horseracing_live/near_post.py",
             ROOT / "scripts/tests/test_pl_top3_nearpost_20261102.py",
             ROOT / "docs/plan/pl-top3-nearpost-20261102.md", FEATURES, CAPTURE, QUOTES, SETTLEMENT,
             helper.ENS / "ensemble.spec.json", manifest]
    paths.extend(helper.ENS / m["path"] for m in json.loads(manifest.read_text())["members"])
    for group in folders().values():
        for folder in group:
            receipt = json.loads((folder / "receipt.json").read_text())
            for name in ("model.txt", "feature_spec.json"):
                assert sha(folder / name) == receipt["hashes"][name]
                paths.append(folder / name)
            paths.append(folder / "receipt.json")
    write(OUT / "protocol.json", {"config": CONFIG, "input_and_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in paths}})
    write(OUT / "protocol-sha256.json", {"sha256": sha(OUT / "protocol.json")})
    print("Frozen saved-frame additional-cohort replay; no candidate scoring")


def score():
    assert sha(OUT / "protocol.json") == json.loads((OUT / "protocol-sha256.json").read_text())["sha256"]
    protocol = json.loads((OUT / "protocol.json").read_text())
    assert json.dumps(protocol["config"], sort_keys=True) == json.dumps(CONFIG, sort_keys=True)
    for path, digest in protocol["input_and_source_sha256"].items():
        assert sha(ROOT / path) == digest, path
    morning = pd.read_parquet(FEATURES)
    canonical = morning.sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    frame_hash = hashlib.sha256(canonical.to_csv(index=False).encode("utf-8")).hexdigest()
    assert frame_hash == json.loads(CAPTURE.read_text())["features_sha256"]
    current = market_ev.EnsembleMarketEvModel.load(helper.ENS, "mev-ens15-v1")
    boosters, _ = current.load_members(current.booster_manifest_for_year(2026))
    restored, audits = [], []
    quotes = json.loads(QUOTES.read_text())
    for quote in quotes:
        frame = restore_race(morning, quote)
        expected = {int(p["horse_number"]): float(p["p_ens"]) for p in quote["pred"]}
        x = current.design_matrix(frame)
        p = np.mean(np.vstack([b.predict(x, num_threads=1) for b in boosters]), axis=0)
        stored = np.asarray([expected[int(n)] for n in frame.horse_number])
        assert_bit_parity(p, stored)
        frame["current_ens15"] = p
        frame["race_date"] = quote["race_date"]
        frame["post_time"] = quote["post_time"]
        restored.append(frame)
        audits.append({"race_id": quote["race_id"], "n_horses": len(frame), "bit_equal": True,
                       "max_abs_difference": float(np.max(np.abs(p - stored)))})
    write(OUT / "parity.json", {"frame_sha256": frame_hash, "n_races": len(audits), "races": audits})
    frame = pd.concat(restored, ignore_index=True)
    for arm, group in folders().items():
        frame[arm] = np.mean(np.vstack([helper.model_predict(frame, folder, "binary" if arm == "binary_baseline" else "softmax") for folder in group]), axis=0)
    snapshot = json.loads(SETTLEMENT.read_text())
    payouts = {(r["race_id"], int(r["horse_number"])): int(r["payout_yen"]) for r in snapshot["payouts"]}
    assert {q["race_id"] for q in quotes} <= {rid for rid, _ in payouts}
    frame["payout_yen"] = [payouts.get((str(rid), int(hn)), 0) for rid, hn in zip(frame.race_id, frame.horse_number, strict=True)]
    results = {}
    for arm in ARMS:
        frame[arm + "_selected"] = frame[arm] * frame.odds > 1.2
        chosen = frame.loc[frame[arm + "_selected"]]
        n, ret = len(chosen), int(chosen.payout_yen.sum())
        results[arm] = {"n_bets": n, "n_hits": int(chosen.payout_yen.gt(0).sum()), "stake_yen": n * 100,
                        "return_yen": ret, "profit_yen": ret - n * 100, "roi": ret / (n * 100) if n else None,
                        "roi_ci": None, "interval_reason": "one observed race day"}
    comparisons = {arm: {"profit_difference_yen": results["pl_top3"]["profit_yen"] - results[arm]["profit_yen"],
                        "roi_difference": results["pl_top3"]["roi"] - results[arm]["roi"] if results["pl_top3"]["roi"] is not None and results[arm]["roi"] is not None else None,
                        "roi_difference_ci": None} for arm in ARMS[1:]}
    with (OUT / "predictions.parquet").open("xb") as f:
        frame.to_parquet(f, index=False)
    write(OUT / "report.json", {"config": CONFIG, "n_races": len(quotes), "n_horses": len(frame), "n_days": 1,
                                "arms": results, "pl_minus": comparisons})
    write(OUT / "output-sha256.json", {p.name: sha(p) for p in OUT.iterdir() if p.is_file() and not p.name.endswith(".log") and p.name != "output-sha256.json"})
    print(json.dumps({"arms": results, "pl_minus": comparisons}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "score"])
    args = parser.parse_args()
    {"freeze": freeze, "score": score}[args.action]()
