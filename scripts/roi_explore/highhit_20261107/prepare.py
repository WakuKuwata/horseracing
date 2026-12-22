"""Freeze and prepare original-six-member probability / payout audit, without fitting."""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/highhit-win-place-20261107"
INV = ROOT / "artifacts/highhit-inventory-20261107"
PRED = ROOT / "artifacts/track-variant-mixture-20261105/mixture-preweight.parquet"
PLAN = ROOT / "docs/plan/highhit-win-place-20261107.md"
KEY = ["race_id", "horse_id"]


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False, default=str)
        f.write("\n")


def save(path, frame):
    with Path(path).open("xb") as f:
        frame.to_parquet(f, index=False)


def money(value, multiplier=1):
    """Keep the exported decimal exact; invalid/non-integral dividends fail closed."""
    try:
        d = Decimal(str(value)) * multiplier
    except InvalidOperation:
        return None
    if not d.is_finite() or d < 100 or d != d.to_integral_value():
        return None
    return int(d)


def payout_map(rows, expected, column, multiplier=1):
    if len(rows) != len(expected) or rows.horse_number.isna().any():
        return None
    numbers = rows.horse_number.astype(int)
    if numbers.duplicated().any() or set(numbers) != set(expected):
        return None
    values = [money(x, multiplier) for x in rows[column]]
    if any(x is None for x in values):
        return None
    return dict(zip(numbers, values, strict=True))


def input_paths():
    return [Path(__file__), PLAN, PRED, INV / "db-results.parquet",
            INV / "official-win.parquet", INV / "official-place.parquet",
            INV / "inventory.json", INV / "export-manifest.json",
            INV / "inventory-source-at-run.py", ROOT / "scripts/roi_explore/highhit_inventory_20261107.py"]


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "prepare-protocol.json", {
        "inputs_and_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in input_paths()},
        "scope": ["2021-01-01", "2026-08-23"], "arms": ["original_control_preweight"],
        "fitting": 0, "database_writes": 0,
    })


def check_frozen():
    protocol = json.loads((OUT / "prepare-protocol.json").read_text())
    for name, digest in protocol["inputs_and_source_sha256"].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Preparation binding changed: {name}")


def prepare():
    check_frozen()
    original = pd.read_parquet(PRED)
    p = original.loc[original.race_date.between("2021-01-01", "2026-08-23"),
                     [*KEY, "race_date", "horse_number", "complete_results",
                      "y_win", "y_top2", "y_top3", "control_p_win", "control_p_top2", "control_p_top3"]].copy()
    p = p.rename(columns={f"control_p_{h}": f"p_{h}" for h in ("win", "top2", "top3")})
    if p.duplicated(KEY).any():
        raise ValueError("Duplicate original prediction key")
    probs = p[["p_win", "p_top2", "p_top3"]].to_numpy(float)
    if (not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any()
            or (np.diff(probs, axis=1) < -1e-10).any()):
        raise ValueError("Invalid original probability domain")
    sums = p.groupby("race_id")[["p_win", "p_top2", "p_top3"]].sum().to_numpy()
    if not np.allclose(sums, [1, 2, 3], rtol=0, atol=1e-8):
        raise ValueError("Original whole-field probability sums differ")
    inv = json.loads((INV / "inventory.json").read_text())
    if inv["status"] != "PASS":
        raise ValueError("Original probability inventory is not PASS")
    db = pd.read_parquet(INV / "db-results.parquet")
    w = pd.read_parquet(INV / "official-win.parquet")
    t = pd.read_parquet(INV / "official-place.parquet")
    dg = {k: g for k, g in db.groupby("race_id", sort=False)}
    wg = {k: g for k, g in w.groupby("race_id", sort=False)}
    tg = {k: g for k, g in t.groupby("race_id", sort=False)}
    ew, et = w.iloc[:0], t.iloc[:0]
    cohorts, audit = [], []
    for rid, group in p.groupby("race_id", sort=True):
        row = {"race_id": rid, "race_date": str(group.race_date.iloc[0]),
               "n_prediction": len(group), "reason": "eligible"}
        records = dg.get(rid, db.iloc[:0])
        started = records.loc[records.entry_status.eq("started")]
        reason = None
        if not group.complete_results.all():
            reason = "saved_results_incomplete"
        elif len(group) < 5:
            reason = "fewer_than_five_started"
        elif started.duplicated(KEY).any():
            reason = "duplicate_database_started_key"
        elif set(group.horse_id) != set(started.horse_id) or len(group) != len(started):
            reason = "started_field_mismatch"
        elif not set(started.result_status).issubset({"finished", "stopped"}):
            reason = "database_result_incomplete"
        elif started.loc[started.result_status.eq("finished"), "finish_order"].isna().any():
            reason = "finished_rank_missing"
        elif started.loc[started.result_status.eq("finished"), "finish_order"].le(0).any():
            reason = "nonpositive_finished_rank"
        elif started.loc[started.result_status.eq("finished"), "finish_order"].duplicated().any():
            reason = "dead_heat_any_rank"
        if reason:
            row["reason"] = reason
            audit.append(row)
            continue
        joined = group.merge(started, on=KEY, how="inner", validate="one_to_one", suffixes=("", "_db"))
        if (not joined.horse_number.eq(joined.horse_number_db).all()
                or not joined.race_date.astype(str).eq(joined.race_date_db.astype(str)).all()):
            row["reason"] = "horse_number_or_date_mismatch"
            audit.append(row)
            continue
        n = len(joined)
        for head, rank in (("win", 1), ("top2", 2), ("top3", 3)):
            y = (joined.result_status.eq("finished") & joined.finish_order.le(rank)).astype(int)
            if not joined[f"y_{head}"].eq(y).all() or int(y.sum()) != rank:
                reason = "saved_teacher_or_topk_count_mismatch"
                break
        if reason:
            row["reason"] = reason
            audit.append(row)
            continue
        joined["n"] = n
        joined["p_place"] = joined.p_top2 if n <= 7 else joined.p_top3
        joined["y_place"] = joined.y_top2 if n <= 7 else joined.y_top3
        wins = set(joined.loc[joined.y_win.eq(1), "horse_number"].astype(int))
        places = set(joined.loc[joined.y_place.eq(1), "horse_number"].astype(int))
        wm = payout_map(wg.get(rid, ew), wins, "payout_yen")
        pm = payout_map(tg.get(rid, et), places, "odds", 100)
        amounts = [money(v, 100) for v in joined.closing_win_odds]
        closing_valid = all(v is not None for v in amounts)
        joined["win_return_yen"] = (np.array(amounts, dtype=float) * joined.y_win.to_numpy()
                                    if closing_valid else np.nan)
        joined["official_win_return_yen"] = (joined.horse_number.map(wm).fillna(0).astype(float)
                                              if wm is not None else np.nan)
        joined["place_return_yen"] = (joined.horse_number.map(pm).fillna(0).astype(float)
                                       if pm is not None else np.nan)
        joined["closing_eligible"] = closing_valid
        joined["place_official_eligible"] = pm is not None
        joined["official_pair_eligible"] = pm is not None and wm is not None
        row.update({"n": n, "closing_eligible": closing_valid,
                    "place_official_eligible": pm is not None, "official_win_eligible": wm is not None,
                    "official_pair_eligible": pm is not None and wm is not None,
                    "place_rows": len(tg.get(rid, et)), "official_win_rows": len(wg.get(rid, ew))})
        audit.append(row)
        columns = [*KEY, "race_date", "horse_number", "n", "p_win", "p_top2", "p_top3", "p_place",
                   "y_win", "y_top2", "y_top3", "y_place", "win_return_yen", "official_win_return_yen",
                   "place_return_yen", "closing_eligible", "place_official_eligible", "official_pair_eligible"]
        cohorts.append(joined[columns])
    full = pd.concat(cohorts, ignore_index=True).sort_values(["race_date", "race_id", "horse_number"])
    frames = {"calibration_all": full,
              "win_proxy": full.loc[full.closing_eligible].copy(),
              "place_official": full.loc[full.place_official_eligible & full.closing_eligible].copy(),
              "both_official": full.loc[full.official_pair_eligible].copy()}
    frames["both_official"]["win_return_yen"] = frames["both_official"].official_win_return_yen
    summary = {"status": "PASS", "input_prediction_races": int(p.race_id.nunique()),
               "input_prediction_rows": len(p), "exclusions": dict(Counter(r["reason"] for r in audit)),
               "cohorts": {}, "new_fits": 0, "database_writes": 0,
               "settlement": {"win_proxy": "stored_completed_race_win_odds_proxy",
                              "place_official": "official_place_dividend; same_horse_win_closing_proxy",
                              "both_official": "official_win_and_place_dividend"}}
    for label, frame in frames.items():
        if frame.empty:
            raise ValueError(f"Empty frozen cohort: {label}")
        save(OUT / f"{label}.parquet", frame)
        summary["cohorts"][label] = {"rows": len(frame), "races": int(frame.race_id.nunique()),
                                    "days": int(frame.race_date.nunique()),
                                    "from": str(frame.race_date.min()), "to": str(frame.race_date.max()),
                                    "year_races": frame.groupby(frame.race_date.str[:4]).race_id.nunique().to_dict(),
                                    "sha256": sha(OUT / f"{label}.parquet")}
    save(OUT / "race-eligibility.parquet", pd.DataFrame(audit))
    summary["output_sha256"] = {f.name: sha(f) for f in OUT.glob("*.parquet")}
    write(OUT / "prepare-summary.json", summary)
    check_frozen()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "prepare"])
    args = parser.parse_args()
    freeze() if args.action == "freeze" else prepare()
