"""Refit the dirt SRB pace model with earlier observed fourth-corner and straight bias."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime, timedelta
import json
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_dirt_srb_pace as pace


c, flat, parent, fitting = pace.c, pace.flat, pace.parent, pace.fitting
KEYS, HEADS, LABELS = pace.KEYS, pace.HEADS, pace.LABELS
OUT = pace.OUT.with_name("stable-goal-dirt-srb-lane-20261205-v1")
ARMS = ("current", "srb_pace", "srb_pace_lane")
RUN_KEYS = ["race_date", "race_id", "horse_id"]
SEGMENTS = ("fourth_corner", "straight")
FEATURES = tuple(f"srb_dirt_{age}_{part}_lane_bias" for age in ("latest", "recent") for part in SEGMENTS)
CASES = {
    "training": ("training_full", "train.parquet"),
    "archive": ("dirt_archive_full", "archive.parquet"),
    "saved": ("dirt_original_morning", "morning.parquet"),
}
VALUES = {ord("1"): 1.0, ord("2"): 0.0, ord("3"): -1.0}


def _selected(lane, bias):
    if ord("1") <= lane <= ord("5") and bias is not None:
        return VALUES.get(bias[lane - ord("1")], np.nan)
    return np.nan


def _decode(sed_member, srb_member):
    day = sed_member.day
    stamp = day.strftime("%Y%m%d").encode()
    c.require(day == srb_member.day, "GOAL_SRB_LANE_PAIR_DATE")
    vectors = {}
    for _, _, raw in pace._records(srb_member, pace.srb.LAYOUT):
        key = raw[:8]
        c.require(key not in vectors, "GOAL_SRB_LANE_DUPLICATE_RACE")
        vectors[key] = raw[332:337], raw[337:342]
    result = []
    for _, _, raw in pace._records(sed_member, pace.sed.LAYOUT):
        if raw[66:67] != b"2" or raw[142:143] not in (b" ", b"0", b"5", b"6"):
            continue  # Same observed performance population as the pace-only source.
        key = raw[:8]
        identifier = race_id_from_key(key.decode("ascii"), file_year=day.year)
        if identifier is None:
            continue
        c.require(raw[18:26] == stamp, "GOAL_SRB_LANE_SED_DATE")
        horse = horse_id_from_blood_no(raw[10:18].decode("ascii"), race_year=day.year)
        corner, straight = vectors.get(key, (None, None))
        result.append((day.isoformat(), identifier, horse, _selected(raw[369], corner), _selected(raw[215], straight)))
    return pd.DataFrame(result, columns=[*RUN_KEYS, *SEGMENTS])


def _archive(provenance, pins):
    _, proof = pace.archive._inventory(pace.pub.ROOT, pace.START, pace.pub.HISTORY_END)
    table = pace.pub.ROOT / proof["path"]
    release_path = pace.pub.serving.artifact_root(pace.pub.ROOT) / "release/manifest.json"
    release = flat.production._doc(release_path, "release_sha", pins)
    c.require(release["archive"] == proof, "GOAL_SRB_LANE_ARCHIVE")
    flat._checked_file(table, proof["sha256"], pins)
    flat._checked_file(table.with_name("qualification.final.json"), proof["qualification_sha256"], pins)
    ready = datetime.fromisoformat(provenance["archive_ready_at"])
    days = defaultdict(dict)
    for ref in json.loads(table.read_bytes()):
        day, kind = date.fromisoformat(ref["data_date"]), ref["kind"]
        if pace.START <= day <= pace.pub.HISTORY_END and kind in {"SED", "SRB"}:
            c.require(
                kind not in days[day] and ref["variant"] == "archive" and ref["source"] == "jrdb"
                and ref["bytes_verified"] and ref["fetched_at_basis"] == "http_fetch"
                and datetime.fromisoformat(ref["fetched_at"]) <= ready,
                "GOAL_SRB_LANE_ARCHIVE_MEMBER",
            )
            days[day][kind] = ref
    c.require(len(days) == provenance["paired_days"], "GOAL_SRB_LANE_ARCHIVE_COVERAGE")
    result = []
    for day, pair in sorted(days.items()):
        sed, srb = (pace.archive._member(pace.pub.ROOT, pair[kind], day) for kind in ("SED", "SRB"))
        if pace.morning.has_formal_details(sed):
            result.append(_decode(sed, srb))
    return pd.concat(result, ignore_index=True)


def _recent(receipts):
    expected = {
        ref["parent_receipt_sha"]: ref
        for record in receipts.values()
        for ref in record["formal_pairs"].values()
    }
    used = {}
    for sha, group in pace.sources.archive_members(pace.pub.ROOT, {"SED", "SRB"}, lambda sha: sha not in expected):
        members = {member.kind: member for member in group}
        receipt = expected[sha]
        c.require(
            all(pace.morning.reference(members[kind]) == receipt[kind] for kind in ("SED", "SRB"))
            and pace.morning.has_formal_details(members["SED"]),
            "GOAL_SRB_LANE_RECENT_RECEIPT",
        )
        used[sha] = pd.DataFrame(_decode(members["SED"], members["SRB"]))
    c.require(used.keys() == expected.keys(), "GOAL_SRB_LANE_RECENT_RECEIPTS_MISSING")
    return used


def _past(eligible, lane):
    frame = eligible[RUN_KEYS].merge(lane, on=RUN_KEYS, how="left", validate="one_to_one")
    pd.testing.assert_frame_equal(frame[RUN_KEYS], eligible[RUN_KEYS].reset_index(drop=True), check_dtype=False)
    c.require(not frame.duplicated(["race_date", "horse_id"]).any(), "GOAL_SRB_LANE_AMBIGUOUS_PRIOR")
    return frame


def _project(cards, history):
    targets = cards.reset_index(drop=True)
    book = history.sort_values(["horse_id", "race_date"], kind="stable").reset_index(drop=True)
    dates, values = pace._ordinals(book.race_date), book[list(SEGMENTS)].to_numpy(float)
    target_days = pace._ordinals(targets.race_date)
    projected = np.full((len(targets), len(FEATURES)), np.nan)
    indices = book.groupby("horse_id", sort=False).indices
    for horse, positions in targets.loc[targets.track_code.eq(2)].groupby("horse_id", sort=False).groups.items():
        previous = indices.get(horse)
        if previous is None:
            continue
        days = dates[previous]
        for i in positions:
            today = target_days[i]
            stop = np.searchsorted(days, today - pace.LAG, side="right")
            start = max(stop - pace.MAX_STARTS, np.searchsorted(days, today - pace.HISTORY_DAYS))
            if start == stop:
                continue
            rows = previous[start:stop]
            mark = values[rows]
            known = np.isfinite(mark)
            weights = np.exp2(-(today - dates[rows]) / pace.HALF_LIFE)[:, None]
            support = (known * weights).sum(axis=0)
            averaged = np.divide((np.nan_to_num(mark) * weights).sum(axis=0), support, out=np.full(2, np.nan), where=support > 0)
            projected[i] = np.r_[mark[-1], averaged]
    return targets[KEYS].assign(**dict(zip(FEATURES, projected.T, strict=True)))


def _read(path, filename, receipt, pins):
    return flat.production._table(path / filename, receipt["files"][filename], pins)


@threadpool_limits.wrap(limits=1)
def prepare(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(module.__file__).resolve()): c.file_sha(module.__file__) for module in (pace, pace.sed, pace.srb, pace.archive, pace.sources)}
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    read = flat.production._doc
    signed = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    baseline = read(pace.OUT / "inputs.json", "inputs_sha", pins)
    c.require(baseline["source_inputs_sha"] == signed["inputs_sha"], "GOAL_SRB_LANE_PACE_INPUTS")
    cohorts = pace.previous._roles(signed, pins)
    pace_path = pace.OUT / "inputs"
    prior = _past(_read(pace_path, "archive-past-runs.parquet", baseline, pins), _archive(baseline["archive"], pins))
    receipts = baseline["recent_real_morning_sources"]
    additional = _recent(receipts)
    exact = []
    for stamp, rows in cohorts["dirt_original_morning"].groupby("race_date", sort=True):
        limit = date.fromisoformat(stamp) - timedelta(days=pace.LAG)
        record = receipts[stamp]
        cutoff = datetime.fromisoformat(record["cutoff"])
        eligible, sources, _ = pace._recent(limit, cutoff)
        c.require(sources == record["formal_pairs"], "GOAL_SRB_LANE_SAME_PACE_RECEIPTS")
        history = pd.concat([prior, *(_past(frame, additional[ref["parent_receipt_sha"]]) for frame, ref in zip(eligible, sources.values(), strict=True))], ignore_index=True)
        result = _project(rows, history)
        fake = rows[RUN_KEYS].assign(**dict.fromkeys(SEGMENTS, 999.0))
        bounded = history.loc[history.race_date.le(str(limit))]
        pd.testing.assert_frame_equal(result, _project(rows, pd.concat([bounded, fake], ignore_index=True)), check_exact=True)
        exact.append(result)
    sources = {
        "train.parquet": _project(cohorts["training_full"], prior),
        "archive.parquet": _project(cohorts["dirt_archive_full"], prior),
        "morning.parquet": pd.concat(exact, ignore_index=True),
    }
    coverage = {name: {key: int(data[key].notna().sum()) for key in FEATURES} for name, data in sources.items()}
    return store.write_json("inputs.json", c.seal({
        "source_pins": pins,
        "pace_inputs_sha": baseline["inputs_sha"],
        "base_inputs_sha": signed["inputs_sha"],
        "sources": receipts,
        "same_day_and_future_history_mutation_bitwise": True,
        "coverage": coverage,
        "files": {name: c.file_sha(store.write_parquet(f"inputs/{name}", frame)) for name, frame in sources.items()},
    }, "inputs_sha"))


def _compare(rows):
    return {reference: fitting.measure(rows, reference=reference, arms=ARMS) for reference in ARMS[:2]}


@threadpool_limits.wrap(limits=1)
def fit(output):
    store = ArtifactStore(output.resolve())
    verify = flat.production._doc
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    own = verify(store.root / "inputs.json", "inputs_sha", pins)
    baseline = verify(pace.OUT / "inputs.json", "inputs_sha", pins)
    source = verify(fitting.OUT / "inputs.json", "inputs_sha", pins)
    pace_report = verify(pace.OUT / "raw-report.json", "report_sha", pins)
    pace_reg = verify(pace.OUT / "registration.json", "registration_sha", pins)
    c.require(
        own["pace_inputs_sha"] == baseline["inputs_sha"] == pace_reg["inputs_sha"]
        and own["base_inputs_sha"] == source["inputs_sha"]
        and pace_report["registration_sha"] == pace_reg["registration_sha"],
        "GOAL_SRB_LANE_MATCHED_PACE_REGISTRATION",
    )
    cohorts = pace.previous._roles(source, pins)
    joined = {
        role: flat._order(flat._join(flat._join(cohorts[cohort], _read(pace.OUT / "inputs", file, baseline, pins), pace.FEATURES), _read(store.root / "inputs", file, own, pins), FEATURES))
        for role, (cohort, file) in CASES.items()
    }
    comparisons = {name: _read(pace.OUT, file, pace_report, pins) for name, file in (("archive", "archive.parquet"), ("saved", "saved-morning.parquet"))}
    for role, count in (("archive", 4880), ("saved", 60)):
        expected = joined[role]
        c.require(expected.race_id.nunique() == count, "GOAL_SRB_LANE_MATCHED_COHORT")
        pd.testing.assert_frame_equal(expected[[*KEYS, *LABELS]], comparisons[role][[*KEYS, *LABELS]], check_dtype=False)
    c.require(joined["training"].loc[joined["training"].track_code.eq(1), list(FEATURES)].isna().all().all(), "GOAL_SRB_LANE_TURF_SCOPE")
    teacher = parent.margin.flat.refinement.RELEASE / "form.parquet"
    release = verify(teacher.with_name("manifest.json"), "release_sha", pins)
    flat._checked_file(teacher, release["files"][teacher.name], pins)
    config = parent.train.policy()
    contract = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    contract = {**contract, "numeric": [*contract["numeric"], *pace.FEATURES, *FEATURES]}
    rules = [parent.train.period(anchor, config) for anchor in parent.ANCHORS]
    c.require(rules == pace_reg["folds"], "GOAL_SRB_LANE_MATCHED_FOLDS")
    registration = c.seal({
        "hypothesis": "Observed track bias at the actual fourth-corner and straight paths of eligible prior dirt runs adds information beyond past SRB pace.",
        "definition": "Join same-date SED/SRB race key, select matching segment's lane 1–5, encode actual dirt category 1,2,3 as +1,0,-1 with unknown as missing. Latest and available weighted mean use the identical four pace-eligible prior runs within 365 days, 90-day half-life and D−7. No current card SRB.",
        "fixed_features": FEATURES,
        "arms": ARMS,
        "inputs_sha": own["inputs_sha"],
        "pace_report_sha": pace_report["report_sha"],
        "folds": rules,
        "scope": {"archive_races": 4880, "reused_saved_morning_races": 60, "independent_holdout_races": 0},
        "same_day_odds_in_predictors": False,
        "pins": pins,
    }, "registration_sha")
    store.write_json("registration.json", registration)
    print("frozen before fit", registration["registration_sha"], flush=True)
    combined, evidence = [], {}
    for rule in rules:
        anchor = date.fromisoformat(rule["anchor"])
        training = joined["training"]
        learn, tune = parent.train._split(training, "flat", rule, config, training.race_date.max())
        learn, tune = learn.reset_index(drop=True), tune.reset_index(drop=True)
        objective = parent.margin._objective(parent.margin._join_teacher(learn, pins), parent.margin.ARMS[parent.adopted.MARGIN])
        models = {
            parent.adopted.CONTROL: parent.train._fit_flat(learn, tune, contract, anchor),
            parent.adopted.MARGIN: parent.train._fit_flat(learn, tune, contract, anchor, objective=objective),
        }
        evidence[str(anchor)] = parent._weights_files(store, str(anchor), ARMS[-1], {key: ([estimator], spec) for key, (estimator, spec) in models.items()})
        projected = fitting._rows_for_fold(joined["archive"], rule)
        combined.append(parent.adopted._predict_blend(projected, models, 2))
        if rule == rules[-1]:
            rows = joined["saved"]
            morning = parent.adopted._predict_blend(rows, models, 2)
            pd.testing.assert_frame_equal(morning, parent.adopted._predict_blend(rows.assign(**parent.ODDS_PROBES), models, 2), check_exact=True)
        print(anchor, "trained SRB pace plus lane branches", flush=True)
    names = {key: f"{ARMS[-1]}_{key}" for key in HEADS}
    frames = {
        name: flat._join(comparisons[name], results.rename(columns=names), names.values())
        for name, results in (("archive", flat._order(pd.concat(combined, ignore_index=True))), ("saved", morning))
    }
    return store.write_json("raw-report.json", c.seal({
        "registration_sha": registration["registration_sha"],
        "pace_report_sha": pace_report["report_sha"],
        "actual_fits": 2 * len(rules),
        "same_day_odds_mutation_bitwise": True,
        "models": evidence,
        "comparison": {name: _compare(frame) for name, frame in frames.items()},
        "by_year": {year: _compare(frame) for year, frame in frames["archive"].groupby(frames["archive"].race_date.str[:4])},
        "files": {name: c.file_sha(store.write_parquet(name, frame)) for name, frame in (("archive.parquet", frames["archive"]), ("saved-morning.parquet", frames["saved"]))},
    }, "report_sha"))


def native(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    verify = flat.production._doc
    registration = verify(store.root / "registration.json", "registration_sha", pins)
    fit_report = verify(store.root / "raw-report.json", "report_sha", pins)
    c.require(fit_report["registration_sha"] == registration["registration_sha"], "GOAL_SRB_LANE_NATIVE_BINDING")
    dirt = _read(store.root, "saved-morning.parquet", fit_report, pins)
    source = verify(fitting.OUT / "inputs.json", "inputs_sha", pins)
    _, witnesses, _ = pace.replay.replay._witnesses(pins)
    turf = _read(fitting.OUT, "turf_original_morning.parquet", source, pins)
    turf = flat._join(turf[[*KEYS, *LABELS]], witnesses["raw"], HEADS)
    for arm in ARMS:
        turf = turf.assign(**{f"{arm}_{head}": turf[head].to_numpy() for head in HEADS})
    rows = flat._order(pd.concat([turf[dirt.columns].assign(track_code=1), dirt.assign(track_code=2)], ignore_index=True))
    predictions, evidence = pace.replay.run(rows, ARMS, ARMS[:2], pins)
    return store.write_json("report.json", c.seal({
        "raw_report_sha": fit_report["report_sha"],
        "native": evidence,
        "native_predictions_sha": c.file_sha(store.write_parquet("native-predictions.parquet", predictions)),
        "independent_final_races": 0,
        "serving_changed": False,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "fit", "native"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print({"prepare": prepare, "fit": fit, "native": native}[args.command](args.output), flush=True)
