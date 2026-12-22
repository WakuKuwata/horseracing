"""Read-only, frozen comparison of the registered normalization on saved pre-race quotes.

The latest-only MEV table is supplementary evidence, NEVER decision_quotes evidence for adoption.
Run capture once, then score the immutable snapshot without any database connection.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import psycopg
from horseracing_api.market_ev_prospective import classify_race, races_from_queries
from horseracing_eval import decision_quote_scoring as dqs
from psycopg.rows import dict_row

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "specs/175-decision-quote-scoring/candidates.json"
SINCE = dt.date(2026, 10, 5)
UNTIL = dt.date(2026, 11, 1)
REGISTERED = dt.date(2026, 10, 29)
CONFIG = {
    "candidate": "ens15-norm148-v1", "from": str(SINCE), "to": str(UNTIL),
    "threshold_strict_gt": 1.2, "stake_per_horse_yen": 100,
    "normalization": "p / sum(all started p), then multiply by the SAME saved odds",
    "cohorts": ["all_eligible", "computed_since_registration", "quote_age_le_30min",
                "decision_within_5min_to_post", "2026-11-01"],
    "freshness": "0 <= computed_at - odds_observed_at <= 1800 seconds",
    "near_post": "0 < post_time - computed_at <= 300 seconds",
    "settlement": "official_win_payouts per 100 yen, including dead heats",
    "bootstrap": dqs.BOOTSTRAP,
    "paired_days": "union of days with bets in either arm, synchronized draws",
    "historical_outcomes_previously_seen": True,
    "can_adopt": False, "eligible_for_verdict": False,
    "limitations": ["latest-only storage selects surviving snapshots; not all races",
                    "ordinary computation time is not the T-3 capture time",
                    "descriptive cohorts; not independent confirmatory tests"],
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, default=str, allow_nan=False)
        handle.write("\n")


def source_hashes():
    import horseracing_api.market_ev_prospective as b8
    import horseracing_eval.bootstrap as bootstrap

    paths = [Path(__file__), REGISTRY, Path(dqs.__file__), Path(b8.__file__),
             Path(bootstrap.__file__),
             ROOT / "api/src/horseracing_api/market_ev.py",
             ROOT / "scripts/tests/test_normalization_check_20261102.py"]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def capture(out):
    out.mkdir(parents=True, exist_ok=False)
    candidate = next(x for x in json.loads(REGISTRY.read_text())
                     if x["name"] == CONFIG["candidate"])
    if candidate["artifact_sha256"] != sha(dqs.__file__):
        raise ValueError("Registered candidate source changed")
    write_new(out / "protocol.json", {"config": CONFIG, "source_sha256": source_hashes(),
                                     "candidate": candidate})
    url = os.environ.get("DATABASE_URL", "postgresql://aiuma:aiuma@localhost:15432/horseracing")
    url = url.replace("postgresql+psycopg://", "postgresql://")
    with psycopg.connect(url, row_factory=dict_row) as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        conn.execute("SET LOCAL statement_timeout = '120s'")
        settings = conn.execute("SELECT current_setting('transaction_read_only') read_only, "
                                "current_setting('transaction_isolation') isolation, "
                                "transaction_timestamp() captured_at").fetchone()
        assert settings["read_only"] == "on" and settings["isolation"] == "repeatable read"
        races = conn.execute("SELECT race_id,race_date,post_time,track_type FROM races "
                             "WHERE race_date BETWEEN %s AND %s ORDER BY race_date,race_id",
                             (SINCE, UNTIL)).fetchall()
        ids = [r["race_id"] for r in races]
        queries = {
            "predictions": "SELECT * FROM market_ev_predictions WHERE race_id=ANY(%s) "
                           "AND model_version='mev-ens15-v1' ORDER BY race_id,horse_number",
            "entries": "SELECT race_id,horse_id,horse_number,entry_status FROM race_horses "
                       "WHERE race_id=ANY(%s) ORDER BY race_id,horse_id",
            "results": "SELECT race_id,horse_id,finish_order,result_status FROM race_results "
                       "WHERE race_id=ANY(%s) ORDER BY race_id,horse_id",
            "payouts": "SELECT * FROM official_win_payouts WHERE race_id=ANY(%s) "
                       "ORDER BY race_id,horse_number",
        }
        tables = {k: conn.execute(sql, (ids,)).fetchall() for k, sql in queries.items()}
        snapshot = {"settings": settings, "races": races, **tables}
        conn.rollback()
    write_new(out / "snapshot.json", snapshot)
    write_new(out / "manifest.json", {"protocol_sha256": sha(out / "protocol.json"),
                                     "snapshot_sha256": sha(out / "snapshot.json")})
    print("snapshot saved; no scoring performed", flush=True)


def assemble(snapshot):
    races = {}
    for item in snapshot["races"]:
        r = dict(item)
        r["race_date"] = dt.date.fromisoformat(r["race_date"])
        r["post_time"] = dt.datetime.fromisoformat(r["post_time"]) if r["post_time"] else None
        races[r["race_id"]] = SimpleNamespace(**r)
    pairs = []
    for item in snapshot["predictions"]:
        row = dict(item)
        for key in ("computed_at", "odds_observed_at"):
            row[key] = dt.datetime.fromisoformat(row[key])
        pairs.append((SimpleNamespace(**row), races[row["race_id"]]))
    return races_from_queries(
        pairs, [SimpleNamespace(**r) for r in snapshot["entries"]],
        [(r["race_id"], r["horse_id"], r["finish_order"], r["result_status"])
         for r in snapshot["results"]],
        [(r["race_id"], r["horse_number"], r["payout_yen"]) for r in snapshot["payouts"]],
    )


def compare(ledger):
    by_race = defaultdict(list)
    for horse in ledger:
        by_race[horse["race_id"]].append(horse)
    output = {"n_races": len(by_race), "n_days": len({h["race_date"] for h in ledger})}
    arm_days = {}
    for arm in ("raw", "normalized"):
        selected = [h for h in ledger if h[arm + "_selected"]]
        days = defaultdict(lambda: [0, 0])
        for h in selected:
            days[h["race_date"]][0] += h["payout_yen"]
            days[h["race_date"]][1] += 100
        arm_days[arm] = days
        stake, returned = len(selected) * 100, sum(h["payout_yen"] for h in selected)
        cumulative = peak = drawdown = consecutive = max_consecutive = 0
        for horses in sorted(by_race.values(), key=lambda hs: (hs[0]["post_time"], hs[0]["race_id"])):
            bets = [h for h in horses if h[arm + "_selected"]]
            if not bets:
                continue
            profit = sum(h["payout_yen"] - 100 for h in bets)
            cumulative += profit
            peak = max(peak, cumulative)
            drawdown = max(drawdown, peak - cumulative)
            consecutive = consecutive + 1 if profit < 0 else 0
            max_consecutive = max(max_consecutive, consecutive)
        top5 = sorted((h["payout_yen"] for h in selected), reverse=True)[:5]
        output[arm] = {
            "n_bets": len(selected), "n_hits": sum(h["payout_yen"] > 0 for h in selected),
            "stake_yen": stake, "return_yen": returned, "profit_yen": returned - stake,
            "roi": returned / stake if stake else None, "roi_ci": dqs.ratio_ci(days)["ci"],
            "max_drawdown_yen": drawdown, "max_consecutive_loss_bet_races": max_consecutive,
            "profit_with_top5_returns_zero_yen": returned - sum(top5) - stake,
            "sum_predicted_wins": sum(h[arm + "_p"] for h in selected),
        }
    output["paired"] = dqs._paired_diff(arm_days["raw"], arm_days["normalized"])
    output["profit_difference_yen"] = output["normalized"]["profit_yen"] - output["raw"]["profit_yen"]
    output["attribution"] = {}
    for name, raw_flag, norm_flag in (("added", False, True), ("removed", True, False),
                                      ("common", True, True)):
        hs = [h for h in ledger if h["raw_selected"] == raw_flag
              and h["normalized_selected"] == norm_flag]
        delta = sum((int(norm_flag) - int(raw_flag)) * (h["payout_yen"] - 100) for h in hs)
        output["attribution"][name] = {"n_horses": len(hs), "profit_difference_yen": delta}
    assert sum(x["profit_difference_yen"] for x in output["attribution"].values()) == output["profit_difference_yen"]
    output["by_day"] = {day: {arm: list(values.get(day, [0, 0])) for arm, values in arm_days.items()}
                         for day in sorted({h["race_date"] for h in ledger})}
    return output


def analyze(snapshot):
    races = assemble(snapshot)
    funnel, ledger, classifications = Counter(), [], []
    for race in races:
        reason = classify_race(race, since=SINCE)
        if reason == "eligible":
            if len({r.horse_number for r in race.rows}) != len(race.rows):
                reason = "duplicate_horse_number"
            elif any(not math.isclose(float(r.expected_return), float(r.win_prob) * float(r.odds_used),
                                      rel_tol=1e-12, abs_tol=1e-12) for r in race.rows):
                reason = "ev_inconsistent"
        funnel[reason] += 1
        classifications.append({"race_id": race.race_id, "class": reason})
        if reason != "eligible":
            continue
        rows = sorted(race.rows, key=lambda r: r.horse_number)
        p, odds = [float(r.win_prob) for r in rows], [float(r.odds_used) for r in rows]
        norm_ev = dqs.normalize_148(p, odds)
        mass = float(np.sum(p))
        for row, ne in zip(rows, norm_ev, strict=True):
            ledger.append({
                "race_id": race.race_id, "race_date": str(race.race_date),
                "horse_id": row.horse_id, "horse_number": row.horse_number,
                "post_time": race.post_time.isoformat(), "computed_at": row.computed_at.isoformat(),
                "observed_at": row.odds_observed_at.isoformat(), "probability_sum": mass,
                "quote_age_seconds": (row.computed_at - row.odds_observed_at).total_seconds(),
                "seconds_to_post": (race.post_time - row.computed_at).total_seconds(),
                "registered_window": row.computed_at.astimezone(ZoneInfo("Asia/Tokyo")).date() >= REGISTERED,
                "raw_p": float(row.win_prob), "normalized_p": float(row.win_prob) / mass,
                "odds_used": float(row.odds_used), "raw_ev": float(row.expected_return),
                "normalized_ev": ne, "raw_selected": float(row.expected_return) > 1.2,
                "normalized_selected": ne > 1.2,
                "payout_yen": int(race.payouts.get(row.horse_number, 0)),
            })
    cohorts = {
        "all_eligible": ledger,
        "computed_since_registration": [h for h in ledger if h["registered_window"]],
        "quote_age_le_30min": [h for h in ledger if 0 <= h["quote_age_seconds"] <= 1800],
        "decision_within_5min_to_post": [h for h in ledger if 0 < h["seconds_to_post"] <= 300],
        "2026-11-01": [h for h in ledger if h["race_date"] == "2026-11-01"],
    }
    return {"config": CONFIG, "coverage": {"n_races_in_date_window": len(snapshot["races"]),
            "n_races_with_saved_predictions": len(races), "funnel": dict(funnel)},
            "cohorts": {k: compare(v) for k, v in cohorts.items()},
            "race_classification": classifications}, ledger


def score(out):
    manifest = json.loads((out / "manifest.json").read_text())
    for name in ("protocol", "snapshot"):
        if sha(out / (name + ".json")) != manifest[name + "_sha256"]:
            raise ValueError(f"{name} changed")
    protocol = json.loads((out / "protocol.json").read_text())
    if protocol["config"] != CONFIG or protocol["source_sha256"] != source_hashes():
        raise ValueError("Source or frozen rules changed")
    report, ledger = analyze(json.loads((out / "snapshot.json").read_text()))
    write_new(out / "ledger.json", ledger)
    write_new(out / "report.json", report)
    write_new(out / "output-sha256.json", {n: sha(out / n) for n in ("ledger.json", "report.json")})
    print(json.dumps({"coverage": report["coverage"], "cohorts": report["cohorts"]}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["capture", "score"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    (capture if args.action == "capture" else score)(args.out)
