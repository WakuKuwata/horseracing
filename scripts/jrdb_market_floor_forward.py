"""Forward comparison of the current, upper-only, and learned 204 market corrections."""

import argparse
import datetime as dt
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from horseracing_eval import jrdb_production204 as live204
from horseracing_training.source_exclusive180.production import KEYS, native_frame_sha
from scripts.jrdb_clr_shadow199 import score
from scripts.jrdb_kyi_conformation217 import FORWARD_GATE, compare_new
from scripts.jrdb_morning184 import common as C
from scripts.jrdb_production201.features import build_features
from scripts.jrdb_production204.model import _raw_scores
from scripts.jrdb_race_probe190 import objective
from scripts.source_exclusive180.service import RuntimeBackend

BASE = C.ROOT / "artifacts/sk-10am-asymmetric-forward"
REG = BASE / "registration.json"
SERVICE = C.ROOT / "artifacts/source-exclusive180/service"
CONFIG = C.ROOT / "config/source-exclusive-model180.json"
EXPERIMENT = C.ROOT / "artifacts/sk-10am-asymmetric-lower-bound"
LEARNED = C.ROOT / "artifacts/sk-10am-winner-nll-correction"
PRIOR = BASE / "revisions/two-arm-before-enrollment"
SCORER_AMENDMENT = BASE / "revisions/settlement-write-counts/amendment.json"
ANNUAL_AMENDMENT = BASE / "revisions/annual-winner-production/amendment.json"
MODEL_POLICIES = ("jrdb_sk_market_adoption", "jrdb112_adoption", "jrdb_sk_market_calibration")
UPPER = 0.35
JST = dt.timezone(dt.timedelta(hours=9))
ARMS = ("current", "lower_bound", "winner_nll")
COMPARISONS = (("lower_bound", "current"), ("winner_nll", "current"), ("winner_nll", "lower_bound"))
COEFFICIENT_NAMES = ("positive_move_weight", "negative_move_weight")


def ref(path):
    return {"path": str(path), "sha256": score.sha(path)}


def learned_weights(frozen):
    weights = frozen["coefficients"]
    C.require(
        set(weights) == set(COEFFICIENT_NAMES)
        and all(type(value) in (int, float) and 0 <= value <= 1 for value in weights.values()),
        "FLOOR_FORWARD_LEARNED_COEFFICIENTS_INVALID",
    )
    return weights


def registered_for(day):
    if not REG.is_file() or not live204.EFFECTIVE_FROM <= day <= live204.EFFECTIVE_THROUGH:
        return False
    reg = score.read(REG, "registration_sha")
    return reg["first_day"] <= day.isoformat() <= reg["last_day"]


def register():
    now = dt.datetime.now(dt.UTC)
    activation = C.sealed(C.read(CONFIG), "activation_sha")
    report = C.read(EXPERIMENT / "report.json")
    frozen = C.read(EXPERIMENT / "frozen.json")
    temporal = C.read(EXPERIMENT / "temporal-calibration-audit.json")
    C.require(
        report["frozen"] == ref(EXPERIMENT / "frozen.json")
        and temporal["inputs"]["frozen_original"] == report["frozen"]
        and temporal["same_selection"] is True and temporal["selected"] == "unbounded"
        and frozen["market_lower"] is None and frozen["market_upper"] == UPPER,
        "FLOOR_FORWARD_CANDIDATE_DIFFERS",
    )
    live204.validate_promotion(activation)
    first = now.astimezone(JST).date() + dt.timedelta(days=1)
    C.require(live204.EFFECTIVE_FROM <= first <= live204.EFFECTIVE_THROUGH, "FLOOR_FORWARD_DATE_INVALID")
    learned_frozen = ref(LEARNED / "frozen.json")
    learned = score.read(Path(learned_frozen["path"]), expected=learned_frozen["sha256"])
    learned_reg_ref = ref(LEARNED / "registration.json")
    learned_reg = score.read(Path(learned_reg_ref["path"]), expected=learned_reg_ref["sha256"])
    learned_report_ref = ref(LEARNED / "report.json")
    learned_report = score.read(Path(learned_report_ref["path"]), expected=learned_report_ref["sha256"])
    C.require(
        learned["registration"] == learned_reg_ref
        and learned_report["frozen"] == learned_frozen
        and learned_report["reference_lower_report"] == ref(EXPERIMENT / "report.json")
        and learned["status"] == "FROZEN_BEFORE_2024_2026_EVALUATION"
        and learned["training_races"] == 6747 and learned["training_end"] < "2024-01-01"
        and learned_reg["code"] == ref(LEARNED / "experiment.py")
        and learned_reg["market_move_upper_before_weighting"] == UPPER
        and learned_reg["market_move_lower_before_weighting"] is None
        and learned_reg["conditional_weight"] == live204.CONDITIONAL_WEIGHT
        and learned_reg["prior_calibration_fixed_at"] == live204.CALIBRATION_EXPONENT,
        "FLOOR_FORWARD_LEARNED_EVIDENCE_DIFFERS",
    )
    coefficients = learned_weights(learned)
    exclusions = [
        p.parent.name
        for p in SERVICE.glob("*/automatic184/prediction-*/compute-receipt.json")
    ]
    replacing = REG.is_file()
    predecessor = {}
    if replacing:
        old = score.read(REG, "registration_sha")
        archived = PRIOR / "registration.json"
        C.require(
            "learned_coefficients" not in old
            and old == score.read(archived, "registration_sha")
            and old["implementation"]["sha256"] == score.sha(PRIOR / "implementation.py")
            and old["first_day"] == first.isoformat()
            and old["baseline_policies"] == {name: activation[name] for name in MODEL_POLICIES}
            and not any((BASE / "pairs").glob("*/*.json"))
            and not (BASE / "decision.json").exists(),
            "FLOOR_FORWARD_PREVIOUS_ENROLLMENT_CANNOT_BE_REPLACED",
        )
        predecessor = {"supersedes_before_enrollment": ref(archived)}
    C.write(
        REG,
        C.seal({
            "status": "REGISTERED",
            **predecessor,
            "frozen_at": now.isoformat(),
            "first_day": first.isoformat(),
            "last_day": live204.EFFECTIVE_THROUGH.isoformat(),
            "excluded_previous_events": sorted(set(exclusions)),
            "algorithm": {"upper": UPPER, "lower": None, "market_weight": live204.CORRECTION_WEIGHT},
            "arms": ARMS,
            "learned_coefficients": coefficients,
            "learned_training_sources": [learned_frozen, learned_reg_ref, learned_report_ref, learned_reg["code"]],
            "implementation": ref(Path(__file__).resolve()),
            "scoring_sources": [ref(Path(compare_new.__code__.co_filename).resolve()), ref(Path(score.__file__).resolve())],
            "historical_selection": ref(EXPERIMENT / "frozen.json"),
            "temporal_audit": ref(EXPERIMENT / "temporal-calibration-audit.json"),
            "baseline_policies": {name: activation[name] for name in MODEL_POLICIES},
            "comparison_gate": FORWARD_GATE,
            "decision_rule": {
                "lower_bound": ["lower_bound_vs_current"],
                "winner_nll": ["winner_nll_vs_current", "winner_nll_vs_lower_bound"],
            },
            "decision_window": (
                "Earliest whole-day prefix reaching minimum paired and scored race/day counts. "
                "Choose the cutoff using coverage only. Verified changes to the starter field or "
                "absence of a sole winner are excluded. All other results must resolve before the decision."
            ),
            "enrollment": "first committed native204 T90 per race; all three probabilities saved together with one JRA quote and JRDB input",
        }, "registration_sha"),
        immutable=not replacing,
    )


def registration():
    reg = score.read(REG, "registration_sha")
    implementation = ref(Path(__file__).resolve())
    scoring_sources = [ref(Path(pin["path"])) for pin in reg["scoring_sources"]]
    if implementation != reg["implementation"] or scoring_sources != reg["scoring_sources"]:
        for path, kind in (
            (SCORER_AMENDMENT, "SETTLEMENT_WRITE_COUNT_COMPATIBILITY"),
            (ANNUAL_AMENDMENT, "KEEP_ORIGINAL_WINNER_CONTROL_AFTER_ANNUAL_ADOPTION"),
        ):
            if path.is_file() and score.read(path, "amendment_sha") == C.seal({
                "kind": kind, "registration": ref(REG), "implementation": implementation,
                "scoring_sources": scoring_sources,
            }, "amendment_sha"):
                break
        else:
            C.require(False, "FLOOR_FORWARD_SCORER_CHANGED")
    for key in ("historical_selection", "temporal_audit"):
        C.require(reg[key] == ref(Path(reg[key]["path"])), "FLOOR_FORWARD_SELECTION_CHANGED")
    for pin in reg["learned_training_sources"]:
        C.require(pin == ref(Path(pin["path"])), "FLOOR_FORWARD_LEARNED_SOURCE_CHANGED")
    fitted = score.read(LEARNED / "frozen.json", expected=reg["learned_training_sources"][0]["sha256"])
    C.require(
        tuple(reg["arms"]) == ARMS and reg["learned_coefficients"] == learned_weights(fitted)
        and reg["algorithm"] == {"upper": UPPER, "lower": None, "market_weight": live204.CORRECTION_WEIGHT},
        "FLOOR_FORWARD_ALGORITHM_DIFFERS",
    )
    return reg


def probabilities(rows, heads, parent112, lead, coefficients):
    sizes = objective.sizes_from_ids(rows.race_id.to_numpy())
    q = rows.q.to_numpy(float)
    C.require(len(sizes) == 1 and (q > 0).all() and np.isfinite(q).all()
              and abs(q.sum() - 1) <= 1e-12, "FLOOR_FORWARD_INVALID_RACE")
    win_heads, market_heads = heads[live204.HEAD], heads[live204.MARKET_HEAD]
    C.require(len(win_heads) == 15 and len(market_heads) == 3, "FLOOR_FORWARD_MODEL_COUNT")
    winner = np.mean([objective.probabilities(s, sizes) for s in _raw_scores(win_heads, rows)], axis=0)
    log_q = np.log(q)
    market = np.mean(_raw_scores(market_heads, rows.assign(lead_minutes=lead)), axis=0)
    movement = np.log(objective.probabilities(log_q + market, sizes)) - log_q

    probabilities_raw, probabilities_calibrated, parents = {}, {}, {}
    for arm, correction in {
        "current": live204.CORRECTION_WEIGHT * np.clip(movement, -live204.MARKET_LOG_CHANGE_CAP, UPPER),
        "lower_bound": live204.CORRECTION_WEIGHT * np.minimum(movement, UPPER),
        "winner_nll": (coefficients["positive_move_weight"] * np.clip(movement, 0, UPPER)
                       + coefficients["negative_move_weight"] * np.minimum(movement, 0)),
    }.items():
        parent = objective.probabilities(np.log(winner) + correction, sizes)
        raw = (1 - live204.CONDITIONAL_WEIGHT) * parent112 + live204.CONDITIONAL_WEIGHT * parent
        calibrated, _ = live204.calibrate_win(raw.tolist(), live204.CALIBRATION_EXPONENT)
        parents[arm], probabilities_raw[arm], probabilities_calibrated[arm] = parent, raw, calibrated
    control_mass = sum(probabilities_calibrated["current"])
    for values in probabilities_calibrated.values():
        C.require(all(np.isfinite(p) and 0 < p <= 1 for p in values), "FLOOR_FORWARD_PROBABILITY_INVALID")
        C.require(abs(sum(values) - control_mass) <= 1e-12, "FLOOR_FORWARD_PROBABILITY_MASS_CHANGED")
    return parents, probabilities_raw, probabilities_calibrated


def check_quote_times(reg, quoted, observed, available, computed, committed, now, post):
    C.require(
        score.aware(reg["frozen_at"]) <= quoted <= observed <= available <= computed <= committed <= now
        and (post - now).total_seconds() > live204.THRESHOLD_SECONDS,
        "FLOOR_FORWARD_QUOTE_OR_TIME_INVALID",
    )


def record(reg, runtime, prediction, result, clock):
    path = Path(result["receipt_path"])
    receipt = score.read(path, "receipt_sha", expected=result["receipt_file_sha"])
    race, day = receipt["race_id"], receipt["race_date"]
    dest = BASE / "pairs" / day / f"{race}.json"
    if dest.exists():
        return
    C.require(
        reg["first_day"] <= day <= reg["last_day"] and path.parent.name not in reg["excluded_previous_events"],
        "FLOOR_FORWARD_NOT_PROSPECTIVE",
    )
    marker_path = Path(result["commit_marker_path"])
    mark = score.read(marker_path, "commit_sha")
    score._contract(receipt)
    score._contract(mark)
    C.require(
        mark["status"] == "COMMITTED"
        and receipt["model_version"] == mark["model_version"] == live204.MODEL_VERSION
        and mark["run_id"] == receipt["run_id"]
        and mark["race_id"] == race
        and mark["receipt_path"] == str(path)
        and mark["receipt_sha"] == receipt["receipt_sha"]
        and mark["receipt_file_sha"] == result["receipt_file_sha"],
        "FLOOR_FORWARD_BASELINE_NOT_COMMITTED",
    )
    config = score.read(
        path.parent / "model-config.snapshot.json", "activation_sha",
        expected=receipt["model_config_file_sha"],
    )
    C.require(
        config["activation_sha"] == receipt["activation_sha"] == runtime["config"]["activation_sha"]
        and {name: config[name] for name in MODEL_POLICIES} == reg["baseline_policies"],
        "FLOOR_FORWARD_BASELINE_CHANGED",
    )
    live204.validate_receipt(receipt, config)
    quote_ref = receipt["official_win_place_snapshot"]
    quote_path = path.parent / "official-win-place-odds.json"
    quote = score.read(quote_path, "quote_sha", expected=quote_ref["file_sha"])
    score._contract(quote)
    post = score.aware(quote["scheduled_post_at"])
    quoted = score.aware(quote["official_at"])
    observed = score.aware(quote["observed_at"])
    market = receipt["prediction_audit"]["sk_blend"]
    adjustment = market["market_adjustment_by_race"][race]
    C.require(
        quote_ref["status"] == "CAPTURED" and quote_ref["path"] == str(quote_path)
        and quote_ref["quote_sha"] == quote["quote_sha"]
        and quote["source"] == "jra_official" and quote["kind"] == "win_place_odds"
        and quote["nominal_offset_minutes"] == 90
        and quote["race_id"] == race and quote["race_date"] == day
        and quote["win_odds_receipt_sha"] == adjustment["quote_receipt_sha"]
        and quote["win_odds_receipt_sha"] in receipt["official_receipt_shas"]
        and quoted == score.aware(adjustment["official_quote_at"])
        and post == score.aware(receipt["projection_audit"]["post_times"][race]),
        "FLOOR_FORWARD_OFFICIAL_QUOTE_DIFFERS",
    )
    time_chain = (quoted, observed, score.aware(quote_ref["available_at"]),
                  score.aware(receipt["computed_at"]), score.aware(mark["committed_at"]))
    check_quote_times(reg, *time_chain, clock(), post)

    clr_rows, parent112, _ = prediction.clr_snapshot
    sk = runtime["additions"]["sk"]
    rows, _ = build_features(clr_rows, kyi_rows=sk["kyi_rows"], sed_rows=sk["sed_rows"],
                            source_base=sk["source_base"], day=sk["day"])
    C.require(
        native_frame_sha(rows) == receipt["prediction_audit"]["native_features_sha"]
        and hashlib.sha256(parent112.astype("<f8").tobytes()).hexdigest() == market["parent112_probability_sha"],
        "FLOOR_FORWARD_REPLAY_INPUTS_DIFFER",
    )
    preds = pd.DataFrame(receipt["predictions"])
    field = pd.DataFrame(receipt["field"])
    prices = {
        (row["horse_id"], row["horse_number"]): float(row["values"]["win_odds"])
        for row in quote["rows"] if row["values"]["entry_status"] == "started"
    }
    keys = list(rows[KEYS].itertuples(index=False, name=None))
    C.require(
        len(prices) == len(rows) == len(preds) == len(field) == mark["written"]
        and keys == list(preds[KEYS].itertuples(index=False, name=None))
        and keys == list(field[KEYS].itertuples(index=False, name=None))
        and np.array_equal(preds.odds, field.odds_used)
        and np.array_equal(preds.odds, rows.odds)
        and all(prices.get((row.horse_id, row.horse_number)) == row.odds for row in preds.itertuples()),
        "FLOOR_FORWARD_FIELD_OR_ODDS_DIFFER",
    )
    inverse = 1 / rows.odds.to_numpy(float)
    np.testing.assert_allclose(rows.q, inverse / inverse.sum(), rtol=0, atol=1e-12)
    parents, raw, final = probabilities(rows, runtime["production"].heads, parent112,
                                        adjustment["model_lead_minutes"], reg["learned_coefficients"])
    published_annual = live204.annual_winner_applies(config, dt.date.fromisoformat(day))
    if not published_annual:
        np.testing.assert_allclose(parents["current"], market["parentSK_probabilities"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(raw["current"], market["win_calibration_by_race"][race]["pre_calibration_probabilities"],
                                   rtol=0, atol=1e-12)
        np.testing.assert_allclose(final["current"], preds.p_raw, rtol=0, atol=1e-12)
        final["current"] = preds.p_raw
    pairs = preds[KEYS + ["odds"]].assign(**final)
    now = clock()
    check_quote_times(reg, *time_chain, now, post)
    C.write(dest, C.seal({
        "registration_sha": reg["registration_sha"], "race_id": race, "race_date": day,
        "recorded_at": now.isoformat(), "scheduled_post_at": post.isoformat(),
        "official_quote_at": quoted.isoformat(), "observed_at": observed.isoformat(),
        "baseline": ref(path), "baseline_commit": ref(marker_path), "quote": ref(quote_path),
        "native_features_sha": receipt["prediction_audit"]["native_features_sha"],
        **({"published_annual_winner_promotion_sha": market["annual_winner_promotion_sha"]} if published_annual else {}),
        "paired": pairs.to_dict("records"),
    }, "pair_sha"), immutable=True)


class ShadowRuntime(RuntimeBackend):
    def __init__(self, **options):
        # The production method exposes the actual feature frame and old112 probabilities
        # through its existing CLR snapshot, without changing the published win rates.
        super().__init__(**{**options, "capture_clr": True})

    def refresh(self, profile, policy_path, policy_sha, runtime, day, race_id, output):
        result = super().refresh(profile, policy_path, policy_sha, runtime, day, race_id, output)
        if result["status"] == "NATIVE_REFRESH_COMMITTED":
            try:
                record(registration(), runtime, self.committed_prediction, result, self.clock)
            except Exception as exc:
                try:
                    C.write(Path(output) / "market-floor-shadow-error.json", {
                        "race_id": race_id, "reason": C.safe_reason(exc), "observed_at": self.clock().isoformat(),
                    })
                except (OSError, ValueError):
                    pass
        return result


def compare_three(rows, gate):
    return {
        f"{candidate}_vs_{control}": compare_new(rows.assign(current=rows[control], body=rows[candidate]), gate)
        for candidate, control in COMPARISONS
    }


def evaluate(reg, now):
    frames, waiting, refused, excluded = [], [], {}, {}
    known_days = {}
    for path in sorted((BASE / "pairs").glob("*/*.json")):
        pair = score.read(path, "pair_sha")
        day, race = pair["race_date"], pair["race_id"]
        known_days[race] = day
        C.require(
            pair["registration_sha"] == reg["registration_sha"]
            and reg["first_day"] <= day <= reg["last_day"]
            and score.aware(pair["recorded_at"]) < score.aware(pair["scheduled_post_at"]),
            "FLOOR_FORWARD_PAIR_NOT_PROSPECTIVE",
        )
        for key in ("baseline", "baseline_commit", "quote"):
            C.require(pair[key] == ref(Path(pair[key]["path"])), "FLOOR_FORWARD_PAIR_SOURCE_CHANGED")
        paired = pd.DataFrame(pair["paired"])
        C.require(set(ARMS) <= set(paired) and paired[list(ARMS)].notna().all().all(),
                  "FLOOR_FORWARD_ARM_MISSING")
        matched = False
        for mark in sorted((SERVICE / day / "automatic184").glob(f"results-{race}-*/settlement-receipt.committed.json")):
            try:
                result = score._settlement(day, race, mark.parent, mark.with_name("settlement-source.json"), mark, now, {})
                C.require(score.aware(pair["recorded_at"]) < min(result["observed_at"], result["post"]),
                          "FLOOR_FORWARD_RESULT_NOT_AFTER_PAIR")
                labels = pd.DataFrame(result["labels"])
                labels = labels[labels.result_status.isin(["finished", "stopped", "disqualified"])]
                rows = paired.merge(labels, on=KEYS[1:], validate="one_to_one")
            except (ValueError, OSError, TypeError, KeyError) as exc:
                refused[race] = C.safe_reason(exc)
                continue
            refused.pop(race, None)
            matched = True
            if len(rows) != len(labels) or len(rows) != len(pair["paired"]):
                excluded[race] = "FLOOR_FORWARD_STARTERS_CHANGED"
                break
            rows["won"] = rows.finish_order.eq(1) & rows.result_status.eq("finished")
            if rows.won.sum() != 1:
                excluded[race] = "FLOOR_FORWARD_WINNER_AMBIGUOUS"
                break
            frames.append(rows.assign(race_date=day, field_size=len(rows)))
            break
        if not matched:
            waiting.append(race)
    result = {
        "paired_races": len(known_days), "official_scored_races": len(frames),
        "awaiting_results": len(waiting), "refused_results": refused, "excluded_results": excluded,
        "decision": "WAITING_FOR_EVIDENCE",
    }
    if not frames:
        return result
    data = pd.concat(frames, ignore_index=True)
    counts = pd.Series(list(known_days.values())).value_counts().sort_index()
    gate = reg["comparison_gate"]
    result["comparison"] = compare_three(data, gate)
    result["by_day"] = {day: compare_three(rows, gate) for day, rows in data.groupby("race_date")}
    closed = now.astimezone(JST).date().isoformat()
    for day, count in counts.cumsum().items():
        if count < gate["minimum_races"] or len(counts.loc[:day]) < gate["minimum_days"]:
            continue
        if day >= closed or any(known_days[race] <= day for race in waiting):
            break
        prefix = data[data.race_date.le(day)]
        if prefix.empty:
            continue
        decision = compare_three(prefix, gate)
        against_current = [decision[f"{arm}_vs_current"] for arm in ARMS[1:]]
        if not all(case["sufficient_population"] for case in against_current):
            continue
        result["decision_end_day"] = day
        result["decision_comparison"] = decision
        result["decision_support"] = {
            arm: all(decision[test]["improvement_supported"] for test in tests)
            for arm, tests in reg["decision_rule"].items()
        }
        result["decision"] = ("IMPROVEMENT_REPRODUCED" if any(result["decision_support"].values())
                              else "IMPROVEMENT_NOT_ESTABLISHED")
        break
    return result


def tick():
    if not REG.is_file():
        return
    reg = registration()
    now = dt.datetime.now(dt.UTC)
    status = evaluate(reg, now)
    decision_path = BASE / "decision.json"
    decision_keys = ("decision", "decision_end_day", "decision_comparison", "decision_support")
    if decision_path.exists():
        decision = score.read(decision_path, "decision_sha")
        C.require(decision["registration_sha"] == reg["registration_sha"], "FLOOR_FORWARD_DECISION_CHANGED")
        status.update({key: decision[key] for key in decision_keys})
    elif "decision_comparison" in status:
        C.write(decision_path, C.seal({
            "registration_sha": reg["registration_sha"], "decided_at": now.isoformat(),
            **{key: status[key] for key in decision_keys},
        }, "decision_sha"), immutable=True)
    status["capture_errors"] = [
        score.read(path) for path in sorted(SERVICE.glob("*/automatic184/*/market-floor-shadow-error.json"))
    ]
    C.write(BASE / "latest.json", {
        "updated_at": now.isoformat(), "registration_sha": reg["registration_sha"],
        "first_day": reg["first_day"], "last_day": reg["last_day"], "arms": reg["arms"], **status,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {"register": register, "tick": tick}
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
