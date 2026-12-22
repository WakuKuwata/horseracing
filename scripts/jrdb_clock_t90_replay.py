"""Offline replay of the frozen T90 competitors on settled JRA snapshots."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import datetime as dt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from horseracing_eval import jrdb_production204 as release
from horseracing_training.source_exclusive180.production import KEYS, native_frame_sha
from scripts import jrdb_annual15_forward as annual
from scripts import jrdb_clock_residual_forward as clock
from scripts import jrdb_expected_payout_forward as payout
from scripts import jrdb_expected_payout_score as scorer
from scripts.jrdb_morning184 import common as C
from scripts.jrdb_production201.features import build_features
from scripts.jrdb_production204.model import predict
from scripts.source_exclusive180 import manual, service

DAYS = ("2026-11-22", "2026-11-23")
PREVIOUS = clock.BASE / "pre-meeting-replay-verified/report.json"
OUT = clock.BASE / "pre-meeting-replay-final"


def amount(rows, selected):
    picked = rows.loc[selected]
    gross = int(picked.official_return.sum())
    cost = len(picked) * payout.STAKE_YEN
    return {
        "bets": len(picked), "hits": int(picked.won.sum()),
        "bought_races": int(picked.race_id.nunique()),
        "skipped_races": int(rows.race_id.nunique() - picked.race_id.nunique()),
        "stake_yen": cost, "return_yen": gross, "profit_yen": gross - cost,
        "roi": gross / cost if cost else None,
    }


def ticket_report(rows):
    threshold = payout.THRESHOLD
    display_mask = (rows.current * rows.odds).gt(threshold)
    budget = display_mask.groupby(rows.race_id).sum()
    rules = {"same_threshold": {}, "same_race_ticket_count": {}}
    for arm in clock.ARMS:
        value = rows[arm] * rows.odds
        rules["same_threshold"][arm] = amount(rows, value.gt(threshold))
        candidates = rows.assign(value=value).sort_values(
            ["race_id", "value", "horse_number"], ascending=[True, False, True],
        )
        kept = candidates.groupby("race_id", sort=False).cumcount().lt(candidates.race_id.map(budget))
        rules["same_race_ticket_count"][arm] = amount(candidates, kept)
    C.require(
        rules["same_threshold"]["current"] == rules["same_race_ticket_count"]["current"]
        and len({item["stake_yen"] for item in rules["same_race_ticket_count"].values()}) == 1,
        "CLOCK_REPLAY_BUDGET_CHANGED",
    )
    return rules


def infer(runtime, production, prediction, model_options, annual_control, pair):
    native, old112, _ = prediction.clr_snapshot
    sk = runtime["additions"]["sk"]
    rows, _ = build_features(native, kyi_rows=sk["kyi_rows"], sed_rows=sk["sed_rows"],
                             source_base=sk["source_base"], day=sk["day"])
    saved = pd.DataFrame(production["predictions"])
    field = pd.DataFrame(pair["paired"])
    C.require(
        native_frame_sha(rows) == prediction.audit["native_features_sha"]
        == production["prediction_audit"]["native_features_sha"]
        and rows[KEYS].equals(saved[KEYS]) and rows[KEYS].equals(field[KEYS])
        and np.array_equal(rows.odds, saved.odds) and np.array_equal(rows.odds, field.odds)
        and np.array_equal(field.p_win, saved.p_raw),
        "CLOCK_REPLAY_ORIGINAL_FIELD_DIFFERS",
    )
    np.testing.assert_allclose(prediction.frame.p_raw, saved.p_raw, rtol=0, atol=1e-12)
    lead = production["prediction_audit"]["sk_blend"]["market_adjustment_by_race"][pair["race_id"]]["model_lead_minutes"]
    market = runtime["production"].heads[release.MARKET_HEAD]
    parent = predict(annual.models(annual_control), market, rows.copy().assign(lead_minutes=lead))
    profile, weights, params = model_options
    inputs = clock.clock_rows(rows, runtime["entry"])
    revised = clock.model.corrected_parent(
        inputs, parent, clock.model.clock_values(inputs, profile, weights).mean(0), params,
    )
    output = rows[KEYS + ["odds"]].assign(current=saved.p_raw, race_date=pair["race_date"])
    for arm, parent in (("annual15", parent), ("annual15_clock", revised)):
        raw = (1 - release.CONDITIONAL_WEIGHT) * old112 + release.CONDITIONAL_WEIGHT * parent
        p, _ = release.calibrate_win(raw.tolist(), release.CALIBRATION_EXPONENT)
        output[arm] = p
    return output.assign(track_type=inputs.track_type, race_class=inputs.race_class_canon)


def archived_projection(production, runtime, policy, day):
    audit = production["projection_audit"]
    projection = service.build_native_live_projection(
        runtime["history"], entry_receipt=runtime["entry"],
        expected_entry_receipt_sha=runtime["entry_sha"],
        official_receipts=production["official_receipts"],
        expected_official_receipt_shas=production["official_receipt_shas"],
        expected_history_sha=runtime["config"]["history_raw_rows_sha"],
        day=day, cutoff=scorer.S.aware(audit["cutoff"]), policy=policy, race_ids=[production["race_id"]],
        expected_history_fast_sha=runtime["history"].audit["fast_frame_sha"],
    )
    C.require(all(projection.audit[k] == audit[k] for k in
                  ("current_rows_sha", "field_evidence_sha", "projection_sha")),
              "CLOCK_REPLAY_ARCHIVED_INPUT_DIFFERS")
    return projection


def official_payoffs(pair, production, refs, now):
    day, rid = pair["race_date"], pair["race_id"]
    markers = sorted((payout.SERVICE / day / "automatic184").glob(
        f"results-{rid}-*/settlement-receipt.committed.json"))
    C.require(bool(markers), "CLOCK_REPLAY_OFFICIAL_PAYOUT_MISSING")
    verified = []
    for marker in markers:
        result = scorer.S._settlement(
            day, rid, marker.parent, marker.with_name("settlement-source.json"), marker, now, refs,
        )
        C.require(
            result["post"] == scorer.S.aware(pair["scheduled_post_at"])
            and result["source"]["entry_receipt_sha"] == production["entry_receipt_sha"]
            and scorer.S.aware(pair["recorded_at"]) < min(result["post"], result["observed_at"]),
            "CLOCK_REPLAY_SETTLEMENT_DIFFERS",
        )
        paid, refunds = scorer._win_payout(result, pair)
        verified.append((result["label_sha"], paid, refunds, result))
    C.require(all(item[:3] == verified[0][:3] for item in verified), "CLOCK_REPLAY_SETTLEMENT_CONFLICT")
    _, paid, refunds, result = verified[0]
    return paid, refunds, result


def replay_snapshot(task):
    entries, policy, policy_sha = task
    entries.sort(key=lambda v: scorer.S.aware(v[2]["projection_audit"]["cutoff"]))
    _, earliest, original, _, _ = entries[0]
    snapshot_path = Path(original["model_config_snapshot_path"])
    refs, rejected, chunks = {}, {}, []
    snapshot = scorer.S.read(snapshot_path, "activation_sha",
                             expected=original["model_config_file_sha"], refs=refs)
    live_pins = {p: C.file_sha(p) for p in snapshot["code_hashes"]}
    amended = [p for p, sha in snapshot["code_hashes"].items() if sha != live_pins[p]]
    annual_control = annual.registration()
    model_options = clock.load_clock(clock.registration(), annual_control)
    with TemporaryDirectory(prefix="clock-t90-replay-") as work:
        tmp = Path(work).resolve()
        working = C.write(tmp / "snapshot.json", C.seal({**snapshot, "code_hashes": live_pins}, "activation_sha"))
        day = dt.date.fromisoformat(earliest["race_date"])
        first_cutoff = scorer.S.aware(original["projection_audit"]["cutoff"])
        runtime = service.load_runtime(working, day=day, policy=policy, clock=lambda: first_cutoff)
        for path, pair, production, paid, result in entries:
            try:
                C.require(production["policy_sha"] == policy_sha and
                          production["model_config_file_sha"] == original["model_config_file_sha"],
                          "CLOCK_REPLAY_SNAPSHOT_OR_POLICY_DIFFERS")
                projection = archived_projection(production, runtime, policy, day)
                computed = scorer.S.aware(production["computed_at"])
                prediction = service.predict_native(
                    runtime["production"], projection, clock=lambda: computed,
                    additions=runtime["additions"], capture_clr=True,
                )
                values = infer(runtime, production, prediction, model_options, annual_control, pair)
                chunk = clock.frame_with_result({
                    "paired": values.to_dict("records"), "race_date": pair["race_date"],
                    "track_type": values.track_type.iloc[0], "race_class": values.race_class.iloc[0],
                }, result)
                C.require(set(chunk.loc[chunk.won, "horse_number"]) == set(paid), "CLOCK_REPLAY_WINNER_PAYOUT_DIFFERS")
                chunks.append(chunk.drop(columns=["finish_order"]).assign(
                    official_return=chunk.horse_number.map(paid).fillna(0).astype(int),
                    quote_lead_minutes=pair["actual_quote_lead_minutes"],
                ))
            except (OSError, ValueError, KeyError, TypeError, AssertionError) as error:
                rejected[path.stem] = str(error)
    print(f"{day}: {len(chunks)}/{len(entries)} verified for snapshot {original['model_config_file_sha'][:8]}",
          flush=True)
    return chunks, rejected, {original["model_config_file_sha"]: amended}, refs


def replay():
    reg = clock.registration()
    payout_reg = payout.registration()
    policy_path = C.ROOT / "config/source-operations.json"
    policy, policy_sha = manual.strict_policy(policy_path)
    now = dt.datetime.now(dt.UTC)
    refs, rejected, chunks = {}, {}, []
    files = [p for day in DAYS for p in sorted((payout.BASE / "pairs" / day).glob("*-90.json"))]
    previous = C.sealed(C.read(PREVIOUS), "report_sha")
    protocol_before = C.sealed(clock.model.load_json(previous["protocol"]), "protocol_sha")
    pins = [clock.model.ref(path) for path in files]
    C.require(protocol_before["source_pairs"] == pins and protocol_before["clock"] == clock.model.ref(clock.REG),
              "CLOCK_ACCEPTED_REPLAY_SOURCE_CHANGED")
    existing = pd.DataFrame(clock.model.load_json(previous["paired_predictions"])["rows"])
    accepted = set(existing.race_id)
    C.require(len(accepted) == previous["verified_races"] and existing.track_type.eq("芝").all(),
              "CLOCK_REUSE_NON_TURF_REPLAY")
    refs.update(previous["input_refs"])
    for path, digest in refs.items():
        C.require(C.file_sha(path) == digest, "CLOCK_REUSE_EVIDENCE_DIFFERS")
    chunks.extend(field for _, field in existing.groupby("race_id", sort=False))
    protocol = C.write(OUT / "protocol.json", C.seal({
        "sealed_at": now.isoformat(), "days": list(DAYS), "offset": 90,
        "analysis": "replay_only", "arms": list(clock.ARMS),
        "code": clock.model.ref(Path(__file__).resolve()),
        "clock": clock.model.ref(clock.REG), "payout": clock.model.ref(payout.REG),
        "track_normalization": clock.model.ref(clock.TRACK_AMENDMENT),
        "source_pairs": pins, "reused_result": clock.model.ref(PREVIOUS),
        "require_archived_projection_and_current_match": True,
        "ticket_rules": ["same_threshold", "same_race_ticket_count"],
        "threshold": payout.THRESHOLD, "stake_yen": payout.STAKE_YEN,
    }, "protocol_sha"), immutable=True)
    # Group snapshots so each day/activation's native history is decoded once.
    snapshots = {}
    for path in files:
        try:
            pair, production = scorer._validate_pair(path, payout.SERVICE, payout_reg, now, refs)
            if pair["race_id"] in accepted:
                continue
            paid, refunds, result = official_payoffs(pair, production, refs, now)
            field = pd.DataFrame(pair["paired"])
            official = pd.DataFrame(result["labels"])
            started = official.loc[official.result_status.isin(["finished", "stopped", "disqualified"])]
            C.require(set(zip(field.horse_id, field.horse_number)) == set(zip(started.horse_id, started.horse_number)),
                      "CLOCK_OFFICIAL_STARTERS_CHANGED")
            C.require(len(paid) == 1 and not refunds, "CLOCK_REPLAY_WINNER_OR_REFUND_UNSUPPORTED")
            snapshots.setdefault(production["model_config_file_sha"], []).append(
                (path, pair, production, paid, result),
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            rejected[path.stem] = str(error)
    pins_updated = dict(previous["temporary_code_pin_changes"])
    tasks = [(entries, policy, policy_sha) for entries in snapshots.values()]
    with ProcessPoolExecutor(max_workers=2) as workers:
        for fields, refusals, amendments, references in workers.map(replay_snapshot, tasks):
            chunks.extend(fields)
            rejected.update(refusals)
            pins_updated.update(amendments)
            refs.update(references)
    C.require(bool(chunks), "CLOCK_REPLAY_NO_VERIFIED_RACES")
    matched = pd.concat(chunks, ignore_index=True)
    cohorts = {"pooled": matched, **dict(tuple(matched.groupby("race_date")))}
    summary = {
        key: {
            "races": int(rows.race_id.nunique()), "horses": len(rows),
            "quote_lead_minutes": [int(rows.quote_lead_minutes.min()), int(rows.quote_lead_minutes.max())],
            "quality": clock.aggregate(rows, reg["comparison_gate"]), "tickets": ticket_report(rows),
        }
        for key, rows in cohorts.items()
    }
    evidence = C.write(OUT / "paired-predictions.json", {
        "protocol": clock.model.ref(protocol), "rows": matched.to_dict("records"),
    }, immutable=True)
    C.write(OUT / "report.json", C.seal({
        "status": "COMPLETED", "protocol": clock.model.ref(protocol),
        "input_pairs": len(files), "verified_races": len(chunks), "rejected": rejected,
        "reused_verified_turf_races": len(accepted),
        "retrospective_replay_only": True, "temporary_code_pin_changes": pins_updated,
        "result": summary, "input_refs": refs, "paired_predictions": clock.model.ref(evidence),
    }, "report_sha"), immutable=True)


if __name__ == "__main__":
    replay()
