"""Capture paired virtual win tickets using frozen expected payout and displayed odds."""

import argparse
import datetime as dt
from functools import lru_cache
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_eval import jrdb_production204 as live204
from horseracing_eval.source_exclusive180 import MODEL_VERSIONS
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.source_exclusive180.production import KEYS, native_frame_sha
from scripts.jrdb_clr_shadow199 import score
from scripts.jrdb_market_floor_forward import ShadowRuntime
from scripts.jrdb_morning184 import common as C
from scripts.jrdb_production201.features import build_features
from scripts.source_exclusive180.service import RuntimeBackend

ARTIFACTS = C.ROOT / "artifacts"
BASE = ARTIFACTS / "sk-expected-payout-forward"
REG = BASE / "registration.json"
RESEARCH = ARTIFACTS / "sk-10am-expected-settlement/roi"
SERVICE = ARTIFACTS / "source-exclusive180/service"
CONFIG = C.ROOT / "config/source-exclusive-model180.json"
OFFSETS = (90, 15, 5)
THRESHOLD = 1.2
STAKE_YEN = 100
JST = dt.timezone(dt.timedelta(hours=9))
EXPECTED_HEAD = {90: live204.HEAD, 15: "winSK", 5: "winSK"}
BASELINE_KEYS = ("jrdb112_adoption", "jrdb_sk_adoption", "jrdb_sk_market_adoption", "jrdb_sk_market_calibration")


def ref(path):
    return {"path": str(path), "sha256": score.sha(path)}


def pinned(item):
    return score.read(Path(item["path"]), expected=item["sha256"])


def register():
    now = dt.datetime.now(dt.UTC)
    model_cfg = C.sealed(C.read(CONFIG), "activation_sha")
    research = ref(RESEARCH / "registration.json")
    selected = ref(RESEARCH / "selection.json")
    fitted = ref(RESEARCH / "fit-complete.json")
    report = ref(RESEARCH / "report.json")
    completion = ref(RESEARCH / "models/final/full_mean/completed.json")
    training, decision, fit, study, model = (pinned(x) for x in (research, selected, fitted, report, completion))
    schema = pinned(model["feature_spec"])
    C.require(
        study["registration"] == research and study["fit"] == fitted
        and fit["selection"] == selected
        and fit["registration_sha"] == model["registration_sha"] == decision["registration_sha"] == research["sha256"]
        and decision["primary_full_model"] == "full_mean" and not decision["evaluated_2024_onward_for_selection"]
        and model["mode"] == "full_mean" and model["stage"] == "final"
        and model["training_winner_rows"] == 31356 and model["training_max_date"] < "2024-01-01"
        and len(schema["numeric"] + schema["categorical"]) == 235
        and schema["numeric"] == training["numeric"] and schema["categorical"] == training["categorical"]
        and schema["numeric"][-1] == "lead_minutes"
        and score.sha(model["model"]["path"]) == model["model"]["sha256"],
        "PAYOUT_FORWARD_MODEL_EVIDENCE_DIFFERS",
    )
    today = now.astimezone(JST)
    meetings = sorted(model_cfg["official_calendar"]["venues_by_day"])
    day = today.date().isoformat()
    first = next((x for x in meetings if x >= day and (x != day or today.hour < 12)), None)
    C.require(first is not None and first <= model_cfg["serving_through"], "PAYOUT_FORWARD_CALENDAR_UNAVAILABLE")
    existing = sorted({
        root.name for race_day in SERVICE.glob("*/automatic184") for root in race_day.glob("prediction-*")
        if (root / "official-win-place-odds.json").is_file() or (root / "compute-receipt.json").is_file()
    })
    C.write(REG, C.seal({
        "status": "REGISTERED_BEFORE_LIVE_PAYOUT_DECISIONS",
        "frozen_at": now.isoformat(), "first_day": first, "last_day": model_cfg["serving_through"],
        "offsets_minutes": OFFSETS, "excluded_previous_events": existing,
        "threshold": THRESHOLD, "stake_yen": STAKE_YEN,
        "mode": "full_mean", "model": model["model"], "feature_spec": model["feature_spec"],
        "rounds": model["rounds"], "implementation": ref(Path(__file__).resolve()),
        "research_sources": [research, selected, fitted, report, completion],
        "baseline_policies": {key: model_cfg[key] for key in BASELINE_KEYS},
        "minimum_training_lead_minutes": 90,
        "protocol": {
            "decision": "virtual buy if the same committed p_win times decision odds strictly exceeds 1.20",
            "display": "official win quote used by committed production prediction",
            "forecast": "frozen full_mean conditional winning payout, using realized quote lead without truncation, floored at 1",
            "population": "each event contains both decisions for all starters; each horizon scored separately",
            "settlement": "official JRA win payouts and refunds only; one flat 100 yen per selected entrant",
            "lead_support": "training uses 10am quotes at least 90 min before post; shorter leads are transfer tests",
        },
    }, "registration_sha"), immutable=True)


def registered_for(day):
    if not REG.is_file():
        return False
    reg = score.read(REG, "registration_sha")
    return reg["first_day"] <= day.isoformat() <= reg["last_day"]


def registration():
    reg = score.read(REG, "registration_sha")
    C.require(
        reg["implementation"] == ref(Path(__file__).resolve())
        and reg["offsets_minutes"] == list(OFFSETS)
        and reg["threshold"] == THRESHOLD and reg["stake_yen"] == STAKE_YEN,
        "PAYOUT_FORWARD_REGISTRATION_CHANGED",
    )
    for item in [reg["model"], reg["feature_spec"], *reg["research_sources"]]:
        C.require(score.sha(item["path"]) == item["sha256"], "PAYOUT_FORWARD_PIN_CHANGED")
    return reg


@lru_cache(maxsize=2)
def load_model(model_path, model_sha, schema_path, schema_sha, rounds):
    C.require(score.sha(model_path) == model_sha, "PAYOUT_FORWARD_MODEL_CHANGED")
    schema = score.read(Path(schema_path), expected=schema_sha)
    model = lgb.Booster(model_file=model_path)
    C.require(
        model.feature_name() == schema["numeric"] + schema["categorical"]
        and model.current_iteration() == rounds,
        "PAYOUT_FORWARD_FEATURE_MANIFEST_DIFFERS",
    )
    return model, schema


def payout_prediction(reg, rows, lead):
    model, schema = load_model(reg["model"]["path"], reg["model"]["sha256"],
                               reg["feature_spec"]["path"], reg["feature_spec"]["sha256"], reg["rounds"])
    matrix = design_matrix(rows.assign(lead_minutes=lead), schema)
    prediction = np.asarray(model.predict(matrix, num_threads=1), dtype=float)
    C.require(prediction.shape == (len(rows),) and np.isfinite(prediction).all(), "PAYOUT_FORWARD_INVALID_PRICE")
    return np.maximum(prediction, 1)


def record(reg, runtime, prediction, result, offset, clock):
    path = Path(result["receipt_path"])
    receipt = score.read(path, "receipt_sha", expected=result["receipt_file_sha"])
    day, race = receipt["race_date"], receipt["race_id"]
    dest = BASE / "pairs" / day / f"{race}-{offset}.json"
    if dest.is_file():
        return
    C.require(
        reg["first_day"] <= day <= reg["last_day"] and path.parent.name not in reg["excluded_previous_events"]
        and offset in OFFSETS,
        "PAYOUT_FORWARD_OUTSIDE_ENROLLMENT",
    )
    marker_path = Path(result["commit_marker_path"])
    mark = score.read(marker_path, "commit_sha")
    score._contract(receipt)
    score._contract(mark)
    head = EXPECTED_HEAD[offset]
    audit = receipt["prediction_audit"]
    C.require(
        mark["status"] == "COMMITTED" and mark["run_id"] == receipt["run_id"]
        and mark["race_id"] == race and mark["receipt_path"] == str(path)
        and mark["receipt_sha"] == receipt["receipt_sha"] and mark["receipt_file_sha"] == result["receipt_file_sha"]
        and mark["model_version"] == receipt["model_version"] == MODEL_VERSIONS[head]
        and audit["head"] == head,
        "PAYOUT_FORWARD_COMMITTED_MODEL_UNAVAILABLE",
    )
    config_path = path.parent / "model-config.snapshot.json"
    config = score.read(config_path, "activation_sha", expected=receipt["model_config_file_sha"])
    C.require(
        config["activation_sha"] == receipt["activation_sha"] == runtime["config"]["activation_sha"]
        and {key: config[key] for key in BASELINE_KEYS} == reg["baseline_policies"],
        "PAYOUT_FORWARD_BASELINE_CHANGED",
    )
    if offset == 90:
        live204.validate_receipt(receipt, config)

    qref = receipt["official_win_place_snapshot"]
    qpath = path.parent / "official-win-place-odds.json"
    quote = score.read(qpath, "quote_sha", expected=qref["file_sha"])
    score._contract(quote)
    post = score.aware(quote["scheduled_post_at"])
    official, observed = score.aware(quote["official_at"]), score.aware(quote["observed_at"])
    available = score.aware(qref["available_at"])
    computed, committed = score.aware(receipt["computed_at"]), score.aware(mark["committed_at"])
    C.require(
        qref["status"] == "CAPTURED" and qref["path"] == str(qpath) and qref["quote_sha"] == quote["quote_sha"]
        and quote["source"] == "jra_official" and quote["kind"] == "win_place_odds"
        and quote["race_id"] == race and quote["race_date"] == day and quote["nominal_offset_minutes"] == offset
        and quote["win_odds_receipt_sha"] in receipt["official_receipt_shas"]
        and post == score.aware(receipt["projection_audit"]["post_times"][race])
        and score.aware(reg["frozen_at"]) <= official <= observed <= available <= computed <= committed <= clock() < post,
        "PAYOUT_FORWARD_QUOTE_OR_TIME_DIFFERS",
    )
    lead = live204.lead_minutes(post, official)
    C.require(prediction is not None and prediction.clr_snapshot is not None, "PAYOUT_FORWARD_FEATURE_SNAPSHOT_MISSING")
    clr_rows, _, _ = prediction.clr_snapshot
    sk = runtime["additions"]["sk"]
    rows, _ = build_features(clr_rows, kyi_rows=sk["kyi_rows"], sed_rows=sk["sed_rows"],
                             source_base=sk["source_base"], day=sk["day"])
    C.require(native_frame_sha(rows) == audit["native_features_sha"], "PAYOUT_FORWARD_NATIVE_FEATURES_DIFFER")
    probs = pd.DataFrame(receipt["predictions"])
    field = pd.DataFrame(receipt["field"])
    prices = {
        (q["horse_id"], q["horse_number"]): float(q["values"]["win_odds"])
        for q in quote["rows"] if q["values"]["entry_status"] == "started"
    }
    keys = list(rows[KEYS].itertuples(index=False, name=None))
    C.require(
        len(prices) == len(rows) == len(probs) == len(field) == mark["written"] >= 2
        and len(set(keys)) == len(keys)
        and keys == list(probs[KEYS].itertuples(index=False, name=None))
        and keys == list(field[KEYS].itertuples(index=False, name=None))
        and np.array_equal(probs.odds, field.odds_used) and np.array_equal(probs.odds, rows.odds)
        and all(prices.get((r.horse_id, r.horse_number)) == r.odds for r in probs.itertuples())
        and probs.odds.ge(1).all() and np.isfinite(probs.odds).all()
        and probs.p_raw.gt(0).all() and probs.p_raw.le(1).all(),
        "PAYOUT_FORWARD_FIELD_OR_ODDS_DIFFER",
    )
    inv = 1 / probs.odds.to_numpy(float)
    np.testing.assert_allclose(rows.q, inv / inv.sum(), rtol=0, atol=1e-12)
    payout = payout_prediction(reg, rows, lead)
    pairs = probs[KEYS + ["odds"]].assign(
        p_win=probs.p_raw, predicted_payout_ratio=payout,
        display_selected=probs.p_raw.mul(probs.odds).gt(THRESHOLD),
        payout_selected=probs.p_raw.mul(payout).gt(THRESHOLD),
    )
    now = clock()
    C.require(committed <= now < post, "PAYOUT_FORWARD_EVENT_AFTER_POST")
    C.write(dest, C.seal({
        "registration_sha": reg["registration_sha"], "race_id": race, "race_date": day,
        "offset_minutes": offset, "recorded_at": now.isoformat(), "scheduled_post_at": post.isoformat(),
        "official_quote_at": official.isoformat(), "observed_at": observed.isoformat(),
        "actual_quote_lead_minutes": lead, "lead_below_training_range": lead < reg["minimum_training_lead_minutes"],
        "baseline": ref(path), "baseline_commit": ref(marker_path), "quote": ref(qpath),
        "win_model_version": receipt["model_version"], "native_features_sha": audit["native_features_sha"],
        "paired": pairs.to_dict("records"),
    }, "pair_sha"), immutable=True)


class PayoutCapture:
    def __init__(self, *, payout_offset, **options):
        super().__init__(**{**options, "capture_clr": True})
        self.payout_offset = payout_offset

    def refresh(self, profile, policy_path, policy_sha, runtime, day, race_id, output):
        result = super().refresh(profile, policy_path, policy_sha, runtime, day, race_id, output)
        if result["status"] == "NATIVE_REFRESH_COMMITTED":
            try:
                record(registration(), runtime, self.committed_prediction, result, self.payout_offset, self.clock)
            except Exception as exc:
                try:
                    C.write(Path(output) / "payout-shadow-error.json", {
                        "race_id": race_id, "offset_minutes": self.payout_offset,
                        "reason": C.safe_reason(exc), "observed_at": self.clock().isoformat(),
                    })
                except (OSError, ValueError):
                    pass
        return result


class PayoutRuntime(PayoutCapture, RuntimeBackend):
    pass


class EarlyPayoutRuntime(PayoutCapture, ShadowRuntime):
    pass


def tick():
    if not REG.is_file():
        return
    from scripts.jrdb_expected_payout_score import evaluate

    reg = registration()
    now = dt.datetime.now(dt.UTC)
    outcome = evaluate(BASE, SERVICE, reg, now)
    C.write(BASE / "latest.json", {
        **outcome, "updated_at": now.isoformat(), "registration_sha": reg["registration_sha"],
        "first_day": reg["first_day"], "offsets_minutes": reg["offsets_minutes"],
        "capture_errors": [
            score.read(path) for path in sorted(SERVICE.glob("*/automatic184/*/payout-shadow-error.json"))
        ],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {"register": register, "tick": tick}
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
