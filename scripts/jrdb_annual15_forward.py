"""Passively compare the annual and active 204 winner heads using the same T90 input."""

from __future__ import annotations

import argparse
import datetime as dt
from functools import lru_cache
import hashlib
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_eval import jrdb_production204 as live204
from horseracing_training.source_exclusive180.production import KEYS, native_frame_sha
from scripts import jrdb_market_floor_forward as floor
from scripts.jrdb_clr_shadow199 import score
from scripts.jrdb_expected_payout_forward import EarlyPayoutRuntime, STAKE_YEN, THRESHOLD
from scripts.jrdb_expected_payout_score import _win_payout
from scripts.jrdb_kyi_conformation217 import FORWARD_GATE, compare_new
from scripts.jrdb_morning184 import common as C
from scripts.jrdb_production201.features import build_features
from scripts.jrdb_production204.model import predict

RESEARCH = C.ROOT / "artifacts/sk-10am-annual15-20261124"
BASE = C.ROOT / "artifacts/sk-10am-annual15-forward"
REG = BASE / "registration.json"
PRODUCTION_AMENDMENT = BASE / "production-cutover-amendment.json"
ARMS = ("current", "annual15")


def pinned(item, seal=None):
    return score.read(Path(item["path"]), seal, expected=item["sha256"])


def register():
    report_path = RESEARCH / "report.json"
    study, study_ref = C.read(report_path), floor.ref(report_path)
    experiment = pinned(study["registration"])
    comparison = study["comparisons"]["annual15_vs_current204"]
    C.require(
        study["status"] == "COMPLETED" and study["shadow_eligible"] is True
        and comparison["delta_nll"] < -1e-12 and comparison["raw_quality_pass"]
        and study["current204_AA"] and study["annual3_AA"]
        and experiment["train_years"] == [2010, 2025]
        and experiment["rounds"] == 300 and len(study["models"]) == 15,
        "ANNUAL15_HISTORICAL_GATE_FAILED",
    )
    control = floor.registration()
    cfg = C.sealed(C.read(floor.CONFIG), "activation_sha")
    C.require(all(cfg[k] == v for k, v in control["baseline_policies"].items()),
              "ANNUAL15_ACTIVE_CONTROL_CHANGED")
    now = dt.datetime.now(dt.UTC)
    today = now.astimezone(floor.JST).date().isoformat()
    days = sorted(
        day for day in cfg["official_calendar"]["venues_by_day"]
        if today < day <= control["last_day"] and day >= control["first_day"]
    )
    C.require(bool(days), "ANNUAL15_FORWARD_CALENDAR_EMPTY")
    record = {
        "status": "REGISTERED",
        "frozen_at": now.isoformat(),
        "first_day": days[0],
        "last_day": days[-1],
        "implementation": floor.ref(Path(__file__).resolve()),
        "baseline_forward": floor.ref(floor.REG),
        "baseline_policies": control["baseline_policies"],
        "historical_report": study_ref,
        "feature_spec": experiment["feature_spec"],
        "models": study["models"],
        "rounds": 300,
        "offset_minutes": 90,
        "comparison_gate": FORWARD_GATE,
        "automatic_production_adoption": False,
        "price_rule": {"threshold": THRESHOLD, "stake_yen": STAKE_YEN},
    }
    models(record)
    C.write(REG, C.seal(record, "registration_sha"), immutable=True)


def registered_for(day):
    if not REG.is_file():
        return False
    reg = score.read(REG, "registration_sha")
    return reg["first_day"] <= day.isoformat() <= reg["last_day"]


def registration():
    reg = score.read(REG, "registration_sha")
    implementation = floor.ref(Path(__file__).resolve())
    if implementation != reg["implementation"]:
        expected = C.seal({
            "kind": "VERIFY_COMMITTED_ANNUAL_WINNER_AFTER_ADOPTION",
            "registration": floor.ref(REG),
            "implementation": implementation,
        }, "amendment_sha")
        C.require(
            PRODUCTION_AMENDMENT.is_file() and score.read(PRODUCTION_AMENDMENT, "amendment_sha") == expected,
            "ANNUAL15_REGISTRATION_CHANGED",
        )
    C.require(
        floor.ref(floor.REG) == reg["baseline_forward"]
        and reg["price_rule"] == {"threshold": THRESHOLD, "stake_yen": STAKE_YEN},
        "ANNUAL15_REGISTRATION_CHANGED",
    )
    return reg


@lru_cache(maxsize=1)
def load_models(schema_path, schema_sha, model_refs, rounds):
    spec = pinned({"path": schema_path, "sha256": schema_sha})
    names = spec["numeric"] + spec["categorical"]
    C.require(len(names) == 234 and len(set(names)) == len(names), "ANNUAL15_SCHEMA_CHANGED")
    loaded = []
    for path, sha in model_refs:
        raw = Path(path).read_bytes()
        C.require(hashlib.sha256(raw).hexdigest() == sha, "ANNUAL15_MODEL_CHANGED")
        b = lgb.Booster(model_str=raw.decode())
        C.require(b.feature_name() == names and b.current_iteration() == rounds,
                  "ANNUAL15_NATIVE_PROFILE_CHANGED")
        loaded.append(SimpleNamespace(booster=b, manifest={**spec, "rounds": rounds}))
    return tuple(loaded)


def models(reg):
    spec = reg["feature_spec"]
    return load_models(spec["path"], spec["sha256"],
                       tuple((m["path"], m["sha256"]) for m in reg["models"]), reg["rounds"])


def probabilities(reg, rows, parent112, market, lead):
    parent = predict(models(reg), market, rows.assign(lead_minutes=lead))
    raw = (1 - live204.CONDITIONAL_WEIGHT) * parent112 + live204.CONDITIONAL_WEIGHT * parent
    calibrated, _ = live204.calibrate_win(raw.tolist(), live204.CALIBRATION_EXPONENT)
    return calibrated


def record(reg, runtime, prediction, result, clock):
    path = Path(result["receipt_path"])
    receipt = score.read(path, "receipt_sha", expected=result["receipt_file_sha"])
    day, race = receipt["race_date"], receipt["race_id"]
    dest = BASE / "pairs" / day / f"{race}.json"
    if dest.exists():
        return
    baseline_path = floor.BASE / "pairs" / day / f"{race}.json"
    baseline = score.read(baseline_path, "pair_sha")
    C.require(
        reg["first_day"] <= day <= reg["last_day"]
        and baseline["registration_sha"] == floor.registration()["registration_sha"]
        and baseline["race_id"] == race and baseline["race_date"] == day
        and baseline["baseline"] == floor.ref(path)
        and baseline["baseline_commit"] == floor.ref(Path(result["commit_marker_path"]))
        and all(runtime["config"][k] == v for k, v in reg["baseline_policies"].items()),
        "ANNUAL15_CONTROL_PAIR_MISMATCH",
    )
    quote = pinned(baseline["quote"], "quote_sha")
    post, quoted = score.aware(quote["scheduled_post_at"]), score.aware(quote["official_at"])
    saved_current = score.aware(baseline["recorded_at"])
    C.require(
        quote["nominal_offset_minutes"] == reg["offset_minutes"]
        and score.aware(reg["frozen_at"]) <= quoted <= saved_current <= clock()
        and (post - clock()).total_seconds() > live204.THRESHOLD_SECONDS,
        "ANNUAL15_PREDICTION_TIME_INVALID",
    )
    clr_rows, parent112, _ = prediction.clr_snapshot
    sk = runtime["additions"]["sk"]
    rows, _ = build_features(clr_rows, kyi_rows=sk["kyi_rows"], sed_rows=sk["sed_rows"],
                             source_base=sk["source_base"], day=sk["day"])
    audit = receipt["prediction_audit"]
    mix = audit["sk_blend"]
    C.require(
        native_frame_sha(rows) == baseline["native_features_sha"] == audit["native_features_sha"]
        and hashlib.sha256(parent112.astype("<f8").tobytes()).hexdigest() == mix["parent112_probability_sha"],
        "ANNUAL15_SHARED_FEATURES_CHANGED",
    )
    prior = pd.DataFrame(baseline["paired"])
    current = pd.DataFrame(receipt["predictions"])
    C.require(
        rows[KEYS].equals(prior[KEYS]) and prior[KEYS].equals(current[KEYS])
        and np.array_equal(rows.odds, prior.odds) and np.array_equal(prior.odds, current.odds)
        and baseline.get("published_annual_winner_promotion_sha") == mix.get("annual_winner_promotion_sha"),
        "ANNUAL15_SHARED_FIELD_CHANGED",
    )
    lead = mix["market_adjustment_by_race"][race]["model_lead_minutes"]
    future = probabilities(reg, rows, parent112, runtime["production"].heads[live204.MARKET_HEAD], lead)
    published = future if mix.get("annual_winner_promotion_sha") is not None else prior.current
    np.testing.assert_allclose(current.p_raw, published, rtol=0, atol=1e-12)
    C.require(
        all(np.isfinite(x) and 0 < x <= 1 for x in future)
        and abs(sum(future) - float(prior.current.sum())) <= 1e-12,
        "ANNUAL15_PROBABILITY_INVALID",
    )
    paired = prior[KEYS + ["odds", "current"]].assign(annual15=future)
    for arm in ARMS:
        paired[f"{arm}_selected"] = paired[arm].mul(paired.odds).gt(THRESHOLD)
    now = clock()
    C.require((post - now).total_seconds() > live204.THRESHOLD_SECONDS, "ANNUAL15_CAPTURE_LATE")
    C.write(dest, C.seal({
        "registration_sha": reg["registration_sha"], "race_id": race, "race_date": day,
        "recorded_at": now.isoformat(), "scheduled_post_at": post.isoformat(),
        "official_quote_at": quoted.isoformat(), "quote": baseline["quote"],
        "baseline_pair": floor.ref(baseline_path), "model_lead_minutes": lead,
        "native_features_sha": audit["native_features_sha"], "paired": paired.to_dict("records"),
    }, "pair_sha"), immutable=True)


class Annual15Capture:
    def refresh(self, profile, policy_path, policy_sha, runtime, day, race_id, output):
        result = super().refresh(profile, policy_path, policy_sha, runtime, day, race_id, output)
        if result["status"] == "NATIVE_REFRESH_COMMITTED":
            try:
                record(registration(), runtime, self.committed_prediction, result, self.clock)
            except Exception as error:
                try:
                    C.write(Path(output) / "annual15-shadow-error.json", {
                        "race_id": race_id, "reason": C.safe_reason(error),
                        "observed_at": self.clock().isoformat(),
                    })
                except (OSError, ValueError):
                    pass
        return result


class Annual15Runtime(Annual15Capture, floor.ShadowRuntime):
    pass


class Annual15PayoutRuntime(Annual15Capture, EarlyPayoutRuntime):
    pass


def frame_with_result(pair, result):
    picks = pd.DataFrame(pair["paired"])
    outcome = pd.DataFrame(result["labels"])
    outcome = outcome[outcome.result_status.isin(["finished", "stopped", "disqualified"])]
    rows = picks.merge(outcome, on=["horse_id", "horse_number"], validate="one_to_one")
    C.require(len(rows) == len(picks) == len(outcome), "ANNUAL15_STARTERS_CHANGED")
    rows["won"] = rows.finish_order.eq(1) & rows.result_status.eq("finished")
    C.require(rows.won.sum() == 1, "ANNUAL15_WINNER_AMBIGUOUS")
    for arm in ARMS:
        correct = rows[arm].mul(rows.odds).gt(THRESHOLD)
        C.require(correct.equals(rows[f"{arm}_selected"]), "ANNUAL15_TICKET_CHANGED")
    ticket_rows = rows.rename(columns={"current_selected": "display_selected",
                                       "annual15_selected": "payout_selected"})
    payouts, refunds = _win_payout(result, {"paired": ticket_rows.to_dict("records")})
    gross = rows.horse_number.map(payouts).fillna(0)
    gross = gross.where(~rows.horse_number.isin(refunds), STAKE_YEN)
    return rows.assign(race_date=pair["race_date"], win_return=gross)


def aggregate(rows, gate):
    quality = compare_new(rows.assign(body=rows.annual15), gate)
    tickets = {}
    for arm in ARMS:
        bought = rows.loc[rows[f"{arm}_selected"]]
        costs, winnings = len(bought) * STAKE_YEN, int(bought.win_return.sum())
        tickets[arm] = {
            "purchases": len(bought),
            "skipped_races": int(rows.race_id.nunique() - bought.race_id.nunique()),
            "profit_yen": winnings - costs,
            "roi": winnings / costs if costs else None,
        }
    return {"win_quality": quality, "virtual_display_odds_tickets": tickets}


def evaluate(reg, now):
    waiting, rejected, results = [], {}, []
    pairs = sorted((BASE / "pairs").glob("*/*.json"))
    for path in pairs:
        pair = score.read(path, "pair_sha")
        day, race = pair["race_date"], pair["race_id"]
        at = score.aware(pair["recorded_at"])
        C.require(
            pair["registration_sha"] == reg["registration_sha"]
            and reg["first_day"] <= day <= reg["last_day"]
            and path.parent.name == day and path.name == f"{race}.json"
            and score.aware(reg["frozen_at"]) <= at <= now
            and at < score.aware(pair["scheduled_post_at"]),
            "ANNUAL15_PAIR_SCOPE_CHANGED",
        )
        source = pinned(pair["baseline_pair"], "pair_sha")
        C.require(source["quote"] == pair["quote"] and source["race_id"] == race
                  and source["race_date"] == day
                  and source["native_features_sha"] == pair["native_features_sha"]
                  and score.aware(source["scheduled_post_at"]) == score.aware(pair["scheduled_post_at"])
                  and score.aware(source["recorded_at"]) <= at,
                  "ANNUAL15_BASELINE_PAIR_CHANGED")
        pinned(source["baseline"], "receipt_sha")
        pinned(source["baseline_commit"], "commit_sha")
        pinned(pair["quote"], "quote_sha")
        control = pd.DataFrame(source["paired"])[KEYS + ["odds", "current"]]
        C.require(control.equals(pd.DataFrame(pair["paired"])[control.columns]),
                  "ANNUAL15_PAIRED_CONTROL_CHANGED")
        markers = list((floor.SERVICE / day / "automatic184").glob(
            f"results-{race}-*/settlement-receipt.committed.json"))
        for marker in sorted(markers):
            try:
                result = score._settlement(
                    day, race, marker.parent, marker.with_name("settlement-source.json"), marker, now, {},
                )
                C.require(at < min(result["observed_at"], result["post"]), "ANNUAL15_RESULT_PRECEDES_PREDICTION")
                frame = frame_with_result(pair, result)
            except (ValueError, OSError, TypeError, KeyError) as error:
                rejected[race] = C.safe_reason(error)
            else:
                rejected.pop(race, None)
                results.append(frame)
                break
        else:
            if not markers:
                waiting.append(race)
    output = {
        "paired_races": len(pairs),
        "official_scored_races": len(results),
        "awaiting_settlement": waiting,
        "excluded_or_unverified": rejected,
    }
    if results:
        all_rows = pd.concat(results, ignore_index=True)
        gate = reg["comparison_gate"]
        output["comparison"] = aggregate(all_rows, gate)
        output["by_day"] = {day: aggregate(rows, gate) for day, rows in all_rows.groupby("race_date")}
    return output


def tick():
    if not REG.is_file():
        return
    reg = registration()
    now = dt.datetime.now(dt.UTC)
    capture_errors = [
        score.read(path)
        for path in sorted(floor.SERVICE.glob("*/automatic184/*/annual15-shadow-error.json"))
    ]
    C.write(BASE / "latest.json", {
        "updated_at": now.isoformat(), "registration_sha": reg["registration_sha"],
        "first_day": reg["first_day"], "last_day": reg["last_day"],
        "capture_errors": capture_errors, **evaluate(reg, now),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {"register": register, "tick": tick}
    parser.add_argument("action", choices=tuple(actions))
    actions[parser.parse_args().action]()
