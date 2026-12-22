"""Replay the frozen speed-range fits with observable 2026 clock history."""

from datetime import date
from pathlib import Path
import runpy
from time import monotonic, sleep

import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts import jrdb_long_10am_speed_range as study


C, E, O = study.C, study.E, study.O
OUT = study.OUT / "2026-asof-history"
EXTENSION = OUT / "clock-extension.json"
REPORT = OUT / "report.json"
DAY_MAX = "2026-11-01"


def early_and_recent_raw(evidence, legacy):
    raw_sources = evidence["raw_files"]
    provenance = C.read(E.verified(evidence["provenance"]))
    expected = {v["data_date"]: v["sha256"] for v in provenance["canonical_raw_watermark"]
                if v["kind"] == "SED" and v["source"] == "jrdb" and v["bytes_verified"]}
    assert provenance["canonical_raw_watermark_sha"] == legacy["identity_sha"](provenance["canonical_raw_watermark"])
    recent = []
    for item in E.read(E.verified(evidence["selected_manifest"])):
        rec = item["receipt"]
        day = rec["data_date"]
        if not "2026-01-01" <= day <= DAY_MAX:
            continue
        assert item["receipt_sha"] == legacy["identity_sha"](rec)
        assert rec["selected"] and (rec["kind"], rec["source"], rec["edition"]) == ("SED", "jrdb", "formal")
        assert expected[day] == rec["sha256"]
        recent.append({"day": day, "path": item["path"], "sha256": rec["sha256"]})
    assert recent and len({v["day"] for v in recent}) == len(recent)
    records = []
    for item in [*raw_sources, *recent]:
        day = date.fromisoformat(item["day"])
        path = E.verified(item)
        assert path.resolve().is_relative_to(E.C.RAW / "SED")
        batch, rejects, _ = legacy["split_records"](path.read_bytes(), E.C.RECORD["SED"])
        assert not rejects
        stamp = day.strftime("%Y%m%d").encode()
        for line, _, row in batch:
            order = E.C.number(row, 141, 2)
            if not np.isfinite(order) or order <= 0 or day.year < 2025 and order != 1:
                continue
            rid, horse = E.C.race_and_horse(row, day)
            if rid is None or horse is None or row[18:26] != stamp:
                continue
            number, abnormal, distance = (E.C.number(row, start, width) for start, width in ((9, 2), (143, 1), (63, 4)))
            if not np.isfinite(number) or np.isfinite(abnormal) and int(abnormal) not in (0, 5, 6):
                continue
            if not np.isfinite(distance) or distance <= 0:
                continue
            try:
                finish = legacy["decode_field"](row, legacy["FIELDS"]["finish_time"], line)
            except legacy["JrdbDecodeError"]:
                continue
            if finish is None or finish.total_seconds() <= 0:
                continue
            records.append((rid, horse, day.isoformat(), int(number), int(order), finish.total_seconds(),
                            row[:2].decode("ascii"), E.C.text(row, 67, 1), int(distance), E.C.text(row, 68, 1),
                            E.C.text(row, 69, 1), E.C.text(row, 70, 2)))
    fields = E.C.KEYS + ["source_day", "source_number", "source_order", "finish_seconds",
                         "venue", "track", "distance_sed", "turn", "inout", "going"]
    raw = pd.DataFrame(records, columns=fields)
    assert not raw.duplicated(E.C.KEYS).any()
    return raw, recent


def extend_clock_labels():
    if EXTENSION.exists():
        record = C.sealed(C.read(EXTENSION), "inputs_sha")
        E.verified(record["code"])
        E.verified(record["labels"])
        return record
    start = monotonic()
    evidence = C.read(study.EVIDENCE)
    legacy = runpy.run_path(str(E.verified(evidence["code"])))
    raw, recent_sources = early_and_recent_raw(evidence, legacy)
    canonical = pd.read_parquet(E.verified(evidence["canonical_results"]), columns=E.FIELDS + ["distance"],
                                filters=[("race_date", ">=", "2007-01-01"), ("race_date", "<=", DAY_MAX)])
    join = canonical.merge(raw, on=E.C.KEYS, how="inner", validate="one_to_one")
    eligible = (join.race_date.eq(join.source_day) & join.horse_number.eq(join.source_number)
                & join.distance.eq(join.distance_sed) & join.finish_order.eq(join.source_order)
                & join.result_status.eq("finished") & join.distance.div(join.finish_seconds).between(8, 24))
    clocks = join.loc[eligible].copy()
    clocks["year"] = clocks.race_date.str[:4].astype(int)
    winners = clocks.loc[clocks.won.eq(1) & clocks.year.lt(2026)].copy()
    by_race = winners.groupby("race_id", sort=False)
    assert by_race[["race_date", "year", *legacy["LEVELS"][0]]].nunique(dropna=False).eq(1).all().all()
    winners["finish_seconds"] = by_race.finish_seconds.transform("median")
    winners = winners.drop_duplicates("race_id")
    assert winners.year.max() == 2025 and winners.race_id.is_unique
    fields = study.KEYS + ["year", "finish_seconds", "reference_seconds", "reference_scale",
                           "baseline_level", "reference_races", "reference_last_day", "clock_target"]
    validated = legacy["with_reference"](clocks.loc[clocks.year.eq(2025)], winners.loc[winners.year.lt(2025)])
    known = pd.read_parquet(E.verified(evidence["clock_labels"]), filters=[("year", "==", 2025)])
    pd.testing.assert_frame_equal(validated[fields].sort_values(study.KEYS).reset_index(drop=True),
                                  known[fields].sort_values(study.KEYS).reset_index(drop=True),
                                  check_exact=True, check_dtype=False)
    fresh = legacy["with_reference"](clocks.loc[clocks.year.eq(2026)], winners)
    assert fresh.reference_last_day.str[:4].astype(int).le(2025).all()
    assert len(fresh) > 10000
    path = OUT / "clock-labels-2026.parquet"
    fresh[fields].to_parquet(path, index=False)
    record = C.seal({
        "description": "Exact original SED reference contract. 2025 labels reproduced bit-for-bit, 2026 normalization uses earlier-year reference cells only.",
        "code": E.as_ref(Path(__file__).resolve()), "legacy_clock_evidence": E.as_ref(study.EVIDENCE),
        "inputs_2026": recent_sources, "labels": E.as_ref(path), "reproduced_2025": len(known),
        "prior_winner_races": len(winners), "clock_observations_2026": len(fresh),
        "clock_races_2026": int(fresh.race_id.nunique()), "latest_2026_race_date": fresh.race_date.max(),
    }, "inputs_sha")
    C.write(EXTENSION, record, immutable=True)
    print(f"2026 clocks: {len(fresh):,} labels; reproduced {len(known):,} 2025 labels; {monotonic() - start:.1f}s", flush=True)
    return record


def update(record, prior, reg):
    earlier = C.read(study.EVIDENCE)
    known = pd.read_parquet(E.verified(earlier["clock_labels"]), columns=study.KEYS + ["clock_target"])
    fresh = pd.read_parquet(E.verified(record["labels"]), columns=study.KEYS + ["clock_target"])
    clocks = pd.concat([known, fresh], ignore_index=True)
    tracks = pd.read_parquet(E.verified(earlier["canonical_results"]), columns=study.KEYS + ["track_type"],
                            filters=[("race_date", ">=", "2010-01-01"), ("race_date", "<=", DAY_MAX)])
    clocks = clocks.merge(tracks, on=study.KEYS, sort=False, validate="one_to_one")
    assert len(clocks) == len(known) + len(fresh)
    clocks["day"] = pd.to_datetime(clocks.race_date)
    clocks.track_type = clocks.track_type.astype(str)
    paired = pd.read_parquet(E.verified(prior["predictions"]))
    take = paired.year.eq(2026)
    frame = paired.loc[take].reset_index(drop=True)
    inputs = C.sealed(C.read(E.verified(prior["inputs"])), "inputs_sha")
    feat = pd.read_parquet(E.verified(inputs["files"]["features"]), filters=[("year", "==", 2026)])
    pd.testing.assert_frame_equal(frame[study.META], feat[study.META], check_exact=True, check_dtype=False)
    feat["day"] = pd.to_datetime(feat.race_date)
    feat["track_type"] = np.where(feat.is_dirt.eq(1), "ダ", "芝")
    for group, prefix in ((["horse_id"], "history"), (["horse_id", "track_type"], "surface")):
        values = study.history_features(feat, clocks, group, prefix)
        feat[values.columns] = values
    for original, feature in (("history_mean3", "peer_mean"), ("surface_mean3", "peer_surface_mean")):
        have = feat[original].notna()
        value = feat[original].fillna(0)
        numerator = value.groupby(feat.race_id, sort=False).transform("sum") - value
        count = have.groupby(feat.race_id, sort=False).transform("sum") - have.astype(int)
        feat[feature] = numerator.div(count.where(count.gt(0)))
    rescued = pd.read_parquet(E.verified(inputs["files"]["features"]), columns=["history_count", "surface_count"],
                              filters=[("year", "==", 2026)])
    accepted_new_history = int(feat.history_count.gt(rescued.history_count).sum())
    assert feat.history_count.ge(rescued.history_count).all() and accepted_new_history > 0
    fit = C.sealed(C.read(E.verified(prior["clock_fits"]["2026"])), "fit_sha")
    assert fit["forecast_year"] == 2026 and fit["last_train_date"] < frame.race_date.min()
    matrix = feat[reg["features"]].to_numpy(float)
    for name, model_ref in fit["models"].items():
        frame[f"predicted_{name}"] = lgb.Booster(model_file=str(E.verified(model_ref))).predict(matrix, num_threads=1)
    low = np.minimum(frame.predicted_q10, frame.predicted_q90)
    high = np.maximum(frame.predicted_q10, frame.predicted_q90)
    frame["predicted_downside"] = np.maximum(0, frame.predicted_mean - low)
    frame["predicted_upside"] = np.maximum(0, high - frame.predicted_mean)
    group = frame.race_id
    sizes = O.sizes_from_ids(group)
    incumbent = frame.current.to_numpy()
    for name, cols in reg["winner_models"].items():
        pr = prior["winner_models"]["2026"][name]
        x = study.centered(frame[cols].to_numpy(), sizes) / [pr["scales"][c] for c in cols]
        logits = np.log(incumbent) + x @ [pr["coefficients"][c] for c in cols]
        p = O.probabilities(logits, sizes) * frame.groupby("race_id", sort=False).current.transform("sum").to_numpy()
        rejected = group.loc[~pd.Series(p).between(0, 1)].unique()
        frame[name] = np.where(group.isin(rejected), incumbent, p)
        np.testing.assert_allclose(frame.groupby("race_id", sort=False)[name].sum(),
                                   frame.groupby("race_id", sort=False).current.sum(), rtol=0, atol=1e-12)
        frame[f"buy_live_{name}"] = frame[name].mul(frame.payout_forecast).gt(frame.threshold)
        frame[f"buy_display_{name}"] = frame[name].mul(frame.odds).gt(1.20)
    c = fresh.groupby("race_id", sort=False).clock_target
    fresh["clock_target"] = (fresh.clock_target - c.transform("mean")).where(c.transform("size").ge(2))
    frame = frame.drop(columns="clock_target").merge(fresh, on=study.KEYS, how="left", sort=False, validate="one_to_one")
    pd.testing.assert_frame_equal(frame[study.META], paired.loc[take, study.META].reset_index(drop=True), check_exact=True, check_dtype=False)
    return pd.concat([paired.loc[~take], frame], ignore_index=True), {
        "with_earlier_2026_clocks": accepted_new_history,
        "new_same_surface_history": int(feat.surface_count.gt(rescued.surface_count).sum()),
        "2026_total_starts": len(frame), "2026_clock_validation_available": int(frame.clock_target.notna().sum()),
    }


def summarize(frame):
    result = {}
    periods = {"pool": frame, "recent": frame.loc[frame.year.ge(2024)], **{str(y): f for y, f in frame.groupby("year")}}
    for scope, sample in periods.items():
        measured = sample.loc[sample.clock_target.notna()]
        target = measured.clock_target.to_numpy()
        low = measured.predicted_q10.to_numpy()
        high = measured.predicted_q90.to_numpy()
        mean = measured.predicted_mean.to_numpy()
        quality = {
            "n": len(measured), "mean_mae": float(np.abs(mean - target).mean()),
            "mean_rmse": float(np.sqrt(np.square(mean - target).mean())),
            "q10_pinball": float(np.maximum(0.1 * (target - low), -0.9 * (target - low)).mean()),
            "q90_pinball": float(np.maximum(0.9 * (target - high), -0.1 * (target - high)).mean()),
            "q10_q90_coverage": float(((target >= np.minimum(low, high)) & (target <= np.maximum(low, high))).mean()),
            "crosses": int((low > high).sum()),
        }
        methods = {}
        for name in ("current", *study.CANDIDATES):
            stats = {key: study.replay.reproduce_stats(sample, name, sample[f"buy_{key}_{name}"]) for key in ("live", "display")}
            daily = sample.actual_return_yen.sub(100).mul(
                sample[f"buy_live_{name}"].astype(int) - sample.buy_live_current.astype(int)).groupby(sample.race_date).sum()
            methods[name] = {**stats, "profit_delta": int(daily.sum()),
                             **{f"profit_delta_excluding_best_{n}_days": int(daily.sum() - daily.loc[daily.gt(0)].nlargest(n).sum()) for n in (5, 10)}}
        result[scope] = {"races": int(sample.race_id.nunique()), "clock_quality": quality, "methods": methods}
    return result


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    record = extend_clock_labels()
    if REPORT.exists():
        C.sealed(C.read(REPORT), "report_sha")
        return
    deadline = monotonic() + 300
    while not study.REPORT.exists() and monotonic() < deadline:
        sleep(3)
    reg = study.register()
    prior = C.sealed(C.read(study.REPORT), "report_sha")
    rows, coverage = update(record, prior, reg)
    results = summarize(rows)
    for year in range(2013, 2026):
        for name in ("current", *study.CANDIDATES):
            for rule in ("live", "display"):
                assert results[str(year)]["methods"][name][rule] == prior["results"][str(year)]["methods"][name][rule]
    ledger = OUT / "paired-predictions-and-tickets.parquet"
    rows.to_parquet(ledger, index=False)
    C.write(REPORT, C.seal({
        "state": "COMPLETED", "code": E.as_ref(Path(__file__).resolve()), "original_report": E.as_ref(study.REPORT),
        "2026_extension": E.as_ref(EXTENSION), "2026_asof_coverage": coverage, "new_fits": 0,
        "evaluation_protocol": "Existing folds through 2025 untouched. Each 2026 forecast is re-scored by the same frozen models with clocks >=7 days before the race.",
        "predictions": E.as_ref(ledger), "results": results,
    }, "report_sha"), immutable=True)
    print(REPORT, flush=True)


if __name__ == "__main__":
    main()
