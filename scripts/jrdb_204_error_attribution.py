"""Replay the annual-204 prediction stages on frozen JRDB and official JRA inputs."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime as dt
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from horseracing_eval import jrdb_production204 as live204
from horseracing_eval.metrics import ece_equal_mass
from horseracing_training.source_exclusive180.production import KEYS, native_frame_sha
from scripts import jrdb_annual15_forward as annual
from scripts import jrdb_clock_t90_replay as clock
from scripts import jrdb_expected_payout_forward as payout
from scripts import jrdb_expected_payout_score as scorer
from scripts.jrdb_kyi_conformation217 import FORWARD_GATE, compare_new
from scripts import jrdb_pedigree_profile_retrain as research
from scripts.jrdb_production201.features import build_features
from scripts.jrdb_production204.model import _raw_scores, predict
from scripts.source_exclusive180 import manual, service

C, E, O, BASE, EARLY = research.C, research.E, research.O, research.BASE, research.EARLY
OUT = C.ROOT / "artifacts/sk-10am-annual204-error-attribution-20261126"
HISTORICAL = research.OUT / "report-3seed.json"
OFFICIAL = clock.OUT.parent / "pre-meeting-replay-flat/report.json"
STAGES = ("odds_only", "winner_head", "market_adjusted", "blended", "annual204")
ABLATED = "without_market_correction"
STAGE_PAIRS = tuple(zip(STAGES[1:], STAGES[:-1], strict=True))


def stages(rows, head, bump, old_contribution, market_share, *, calibration=True):
    sizes = O.sizes_from_ids(rows.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    for values in (head, market_share):
        np.testing.assert_allclose(np.add.reduceat(values, starts), 1, rtol=0, atol=1e-12)
    adjusted = O.probabilities(np.log(head) + bump, sizes)
    mixed = old_contribution + live204.CONDITIONAL_WEIGHT * adjusted
    uncorrected_mix = old_contribution + live204.CONDITIONAL_WEIGHT * head
    final = BASE["calibrate"](rows, mixed)[0] if calibration else mixed
    ablated = BASE["calibrate"](rows, uncorrected_mix)[0] if calibration else uncorrected_mix
    return rows.assign(odds_only=market_share, winner_head=head, market_adjusted=adjusted,
                       blended=mixed, annual204=final, **{ABLATED: ablated})


def read_ten_am():
    reg = EARLY["registration"]()
    selected = C.sealed(C.read(HISTORICAL), "report_sha")
    source = pd.read_parquet(E.verified(selected["predictions"]))
    held = EARLY["read_rows"](reg, 2024, 2026)
    assert source[E.FIELDS].equals(held[E.FIELDS]) and source.race_id.nunique() == 6249
    historical = research.registration()
    output = []
    for year, (take, _, _, bump, old, *_rest) in BASE["incumbent_inputs"](reg["pins"], held).items():
        frame = held.loc[take].reset_index(drop=True)
        num_seeds = selected["deployed_reference_sizes"][str(year)]
        members, _ = research.base_members(historical, reg, year, frame, num_seeds, (300,))
        output.append(stages(frame[E.FIELDS + ["year", "race_class_canon", "track_type"]],
                             np.mean(members[300], axis=0), bump, old, frame.q.to_numpy(float)))
    result = pd.concat(output, ignore_index=True)
    assert result[E.FIELDS].equals(source[E.FIELDS])
    np.testing.assert_array_equal(result.annual204, source.annual204)
    result["lead_minutes"] = source.lead_minutes
    result["gross"] = source.gross
    return result


def read_earlier():
    reg = EARLY["registration"]()
    past = research.D.registration()
    parts = pd.read_parquet(E.verified(past["oof_components"]))
    result = []
    for year in research.INNER:
        frame = EARLY["read_rows"](reg, year, year)
        fold = parts.loc[parts.year.eq(year)].reset_index(drop=True)
        assert fold[E.FIELDS + ["q"]].equals(frame[E.FIELDS + ["q"]])
        sizes = O.sizes_from_ids(frame.race_id.to_numpy())
        parents = []
        for pin in reg["validation_fits"][str(year)]["winner"]:
            fit = C.read(E.verified(pin))
            assert fit["forecast_year"] == year and fit["training_through"] < frame.race_date.min()
            rows = pd.read_parquet(E.verified(fit["prediction"]))
            assert rows[E.FIELDS].equals(frame[E.FIELDS])
            parents.append(O.probabilities(rows.raw_score.to_numpy(float), sizes))
        result.append(stages(frame[E.FIELDS + ["year", "race_class_canon", "track_type"]],
                             np.mean(parents, axis=0), fold.market_bump.to_numpy(float),
                             fold.c112.to_numpy(float), frame.q.to_numpy(float), calibration=False))
    return pd.concat(result, ignore_index=True)


def quote_batch(task):
    batch, policy, policy_sha = task
    earliest = min(batch, key=lambda record: record[0]["projection_audit"]["cutoff"])[0]
    historical = scorer.S.read(earliest["model_config_snapshot_path"], "activation_sha",
                               expected=earliest["model_config_file_sha"])
    pins = {path: C.file_sha(path) for path in historical["code_hashes"]}
    amended = {p: {"recorded": h, "replay": pins[p]} for p, h in historical["code_hashes"].items() if pins[p] != h}
    day = dt.date.fromisoformat(earliest["race_date"])
    cutoff = scorer.S.aware(earliest["projection_audit"]["cutoff"])
    winner = annual.models(annual.registration())
    output = []
    with TemporaryDirectory(prefix="204-stage-replay-") as location:
        temp = Path(location).resolve() / "activation.json"
        C.write(temp, C.seal({**historical, "code_hashes": pins}, "activation_sha"), immutable=True)
        runtime = service.load_runtime(temp, day=day, policy=policy, clock=lambda: cutoff)
        market = runtime["production"].heads[live204.MARKET_HEAD]
        sk = runtime["additions"]["sk"]
        for receipt, archived in batch:
            assert receipt["policy_sha"] == policy_sha
            projection = clock.archived_projection(receipt, runtime, policy, day)
            computed = scorer.S.aware(receipt["computed_at"])
            prediction = service.predict_native(runtime["production"], projection, additions=runtime["additions"],
                                                clock=lambda: computed, capture_clr=True)
            native, old112, _ = prediction.clr_snapshot
            features, _ = build_features(native, kyi_rows=sk["kyi_rows"], sed_rows=sk["sed_rows"],
                                         source_base=sk["source_base"], day=sk["day"])
            rid = receipt["race_id"]
            recorded_audit = receipt["prediction_audit"]
            blend = recorded_audit["sk_blend"]
            assert receipt["model_config_file_sha"] == earliest["model_config_file_sha"]
            assert native_frame_sha(features) == recorded_audit["native_features_sha"] == prediction.audit["native_features_sha"]
            assert features[KEYS].equals(archived[KEYS])
            np.testing.assert_array_equal(archived.odds, features.odds)
            np.testing.assert_allclose(archived.current, prediction.frame.p_raw, rtol=0, atol=1e-12)
            assert hashlib.sha256(old112.astype("<f8").tobytes()).hexdigest() == blend["parent112_probability_sha"]
            metadata = blend["market_adjustment_by_race"][rid]
            features["lead_minutes"] = metadata["model_lead_minutes"]
            assert metadata["quote_lead_minutes"] == archived.quote_lead_minutes.iloc[0]
            sizes = O.sizes_from_ids(features.race_id.to_numpy())
            q = features.q.to_numpy(float)
            head = np.mean([O.probabilities(v, sizes) for v in _raw_scores(winner, features)], axis=0)
            logq = np.log(q)
            implied = O.probabilities(logq + np.mean(_raw_scores(market, features), axis=0), sizes)
            bump = live204.CORRECTION_WEIGHT * (np.log(implied) - logq).clip(
                -live204.MARKET_LOG_CHANGE_CAP, live204.MARKET_LOG_CHANGE_CAP,
            )
            enriched = archived.drop(columns=["annual15_clock", "current", "annual15"]).rename(
                columns={"quote_lead_minutes": "lead_minutes", "official_return": "gross", "race_class": "race_class_canon"},
            )
            result = stages(enriched.assign(field_size=len(enriched), year=day.year), head, bump,
                            (1 - live204.CONDITIONAL_WEIGHT) * old112, q)
            np.testing.assert_array_equal(result.market_adjusted, predict(winner, market, features))
            np.testing.assert_allclose(result.annual204, archived.annual15, rtol=0, atol=1e-12)
            output.append(result)
        race_ids = [receipt["race_id"] for receipt, _ in batch]
        checkpoint = OUT / "official-checkpoints" / f"{earliest['model_config_file_sha'][:12]}-{race_ids[0]}.parquet"
        checkpoint.parent.mkdir(exist_ok=True, mode=0o700)
        staged = Path(location) / "proved.parquet"
        pd.concat(output, ignore_index=True).to_parquet(staged, index=False)
        staged.replace(checkpoint)
    print(f"{day} {earliest['model_config_file_sha'][:12]}: {len(output)} verified official replays", flush=True)
    return output, {earliest["model_config_file_sha"]: amended}


def read_official():
    archived = C.sealed(C.read(OFFICIAL), "report_sha")
    table = pd.DataFrame(C.read(E.verified(archived["paired_predictions"]))["rows"])
    assert table.race_id.nunique() == archived["replayed_flat_races"] == 39
    now = dt.datetime.now(dt.UTC)
    policy_file = C.ROOT / "config/source-operations.json"
    policy, policy_sha = manual.strict_policy(policy_file)
    refs, batches = {}, {}
    reg = payout.registration()
    for (day, rid), rows in table.groupby(["race_date", "race_id"], sort=True):
        path = payout.BASE / "pairs" / day / f"{rid}-90.json"
        pair, receipt = scorer._validate_pair(path, payout.SERVICE, reg, now, refs)
        paid, refunds, result = clock.official_payoffs(pair, receipt, refs, now)
        assert not refunds and len(paid) == 1 and rows.groupby("race_id").won.sum().eq(1).all()
        actual = pd.DataFrame(result["labels"]).loc[
            lambda r: r.result_status.isin(["finished", "stopped", "disqualified"])
        ].assign(race_id=rid)
        rows = rows.merge(actual[KEYS + ["finish_order"]], on=KEYS, how="left", sort=False, validate="one_to_one")
        assert set(map(tuple, rows[KEYS].to_numpy())) == set(map(tuple, actual[KEYS].to_numpy()))
        assert dict(zip(rows.loc[rows.won, "horse_number"], rows.loc[rows.won, "official_return"], strict=True)) == paid
        batches.setdefault(receipt["model_config_file_sha"], []).append((receipt, rows))
    output, amended = [], {}
    jobs = [(batch[start:start + 11], policy, policy_sha)
            for batch in batches.values() for start in range(0, len(batch), 11)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for chunks, pins in pool.map(quote_batch, jobs):
            output.extend(chunks)
            amended.update(pins)
    result = pd.concat(output, ignore_index=True).sort_values(["race_date", "race_id", "horse_number"]).reset_index(drop=True)
    assert result.race_id.nunique() == 39 and len(result) == len(table)
    return result, {"replay_code_pin_changes": amended, "validated_input_files": refs, "policy": E.as_ref(policy_file)}


def race_losses(frame):
    columns = [*STAGES, ABLATED]
    totals = frame.groupby("race_id", sort=False)[columns].transform("sum")
    losses = -np.log((frame[columns] / totals).loc[frame.won, :])
    assert len(losses) == frame.race_id.nunique() and np.isfinite(losses).all().all()
    return losses


def metrics(frame, losses, arm):
    values = frame[arm].clip(1e-15, 1 - 1e-15).to_numpy(float)
    won = frame.won.to_numpy(float)
    return {"winner_nll": float(losses[arm].mean()),
            "logloss": float(-np.mean(won * np.log(values) + (1 - won) * np.log1p(-values))),
            "brier": float(np.mean((values - won)**2)),
            "ece": float(ece_equal_mass(values, won, bins=10)["ece"])}


def compare_pair(frame, candidate, reference, *, official):
    if official:
        return compare_new(frame.assign(body=frame[candidate], current=frame[reference]), FORWARD_GATE)
    return E.compare_pair(frame[E.FIELDS].assign(p_raw=frame[candidate]),
                          frame[E.FIELDS].assign(p_raw=frame[reference]))


def summarize(frame, *, roi, official=False):
    losses = race_losses(frame)
    differences = pd.DataFrame({f"{a}_minus_{b}": losses[a] - losses[b] for a, b in STAGE_PAIRS})

    def subset(d):
        if d.empty:
            return {"races": 0, "mean_stage_delta_nll": {}, "largest_worsening_step": {}}
        positive = d.where(d.gt(0), -np.inf)
        main = positive.idxmax(axis=1).where(positive.max(axis=1).gt(0), "no_worsening")
        return {"races": len(d), "mean_stage_delta_nll": d.mean().to_dict(),
                "largest_worsening_step": {k: int(n) for k, n in main.value_counts().items()}}

    compare = (*STAGE_PAIRS, ("annual204", "odds_only"), (ABLATED, "annual204"))
    comparisons = {f"{a}_vs_{b}": compare_pair(frame, a, b, official=official) for a, b in compare}
    return {"races": frame.race_id.nunique(), "horses": len(frame),
            "metrics": {k: metrics(frame, losses, k) for k in (*STAGES, ABLATED)},
            "comparisons": comparisons, "largely_missed": subset(differences[losses.annual204.ge(-np.log(.05))]),
            "all_stages": subset(differences),
            **({"payouts": research.ticket_report(frame, ("annual204", ABLATED))} if roi else {})}


def panels(frame, *, roi, period):
    summary = {str(k): summarize(v, roi=roi, official=period == "race_date")
               for k, v in [("pooled", frame), *frame.groupby(period)]}
    if period == "year" and "lead_minutes" in frame:
        early = frame[frame.lead_minutes.between(90, 150)]
        summary["10am_90_150"] = {str(k): summarize(v, roi=roi) for k, v in [("pooled", early), *early.groupby("year")]}
    groups = {}
    for axis in ("track_type", "race_class_canon"):
        for (index, value), group in frame.groupby([period, axis]):
            losses = race_losses(group)
            groups.setdefault(axis, {}).setdefault(str(value), {})[str(index)] = {
                "races": len(losses), "nll": losses.mean().to_dict(),
            }
    summary["conditions"] = groups
    return summary


def main():
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("cohort", choices=("ten-am", "official"))
    args = command.parse_args()
    OUT.mkdir(parents=True, exist_ok=True, mode=0o700)
    report = OUT / f"{args.cohort}.json"
    assert not report.exists()
    if args.cohort == "ten-am":
        frame = read_ten_am()
        detail = {"earlier_2022_23_uncalibrated": panels(read_earlier(), roi=False, period="year"),
                  "seed_counts": {"2024": 3, "2025": 3, "2026": 15},
                  "historical_reference": E.as_ref(HISTORICAL), "historical_registration": E.as_ref(EARLY["REG"])}
    else:
        frame, detail = read_official()
        detail.update({"official_reference": E.as_ref(OFFICIAL),
                       "lead_range": [int(frame.lead_minutes.min()), int(frame.lead_minutes.max())]})
    destination = OUT / f"{args.cohort}-stage-predictions.parquet"
    frame.to_parquet(destination, index=False)
    summary = panels(frame, roi=True, period="year" if args.cohort == "ten-am" else "race_date")
    log = C.seal({"cohort": args.cohort, "details": detail, "stages": list(STAGES),
                  "scope": [frame.race_date.min(), frame.race_date.max()], "stage_predictions": E.as_ref(destination),
                  "large_miss_threshold": .05, "paired_report": summary, "training_new_models": 0,
                  "production_changes": 0, "analysis_script": E.as_ref(__file__)}, "report_sha")
    print(C.write(report, log, immutable=True), flush=True)


if __name__ == "__main__":
    main()
