"""Relearn the dirt mixture with pace and finishing detail from eligible past SED/SRB."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.decode import decode_field, split_records
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key
from horseracing_scrape.jrdb.layout import sed, srb
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_forecast as pub
from . import stable_goal_availability_train as fitting
from . import stable_goal_dirt_kyi_start as previous
from . import stable_goal_flat_candidate_replay as replay


c, flat, parent = fitting.c, fitting.flat, fitting.parent
KEYS, HEADS, LABELS = fitting.KEYS, fitting.HEADS, fitting.LABELS
morning, archive = pub.morning, pub.long_dataset
sources = pub.candidate_sources
OUT = fitting.OUT.with_name("stable-goal-dirt-srb-pace-20261205-v1")
ARMS = ("current", "srb_pace")
START = date(2015, 1, 1)
LAG = 7
HISTORY_DAYS = 365
MAX_STARTS = 4
HALF_LIFE = 90
RUN_VALUES = ("lead_early_minus_late", "runner_last600_minus_lead", "runner_winner_gap")
FEATURES = (
    *(f"srb_dirt_latest_{value}" for value in RUN_VALUES),
    *(f"srb_dirt_recent_{value}" for value in RUN_VALUES),
    "srb_dirt_known_starts",
)
HISTORY_FIELDS = ("race_date", "race_id", "horse_id", *RUN_VALUES)
SED_FIELDS = {field.name: field for field in sed.LAYOUT.fields}
LAP_FIELDS = tuple(
    field for field in srb.LAYOUT.fields if field.name.startswith("lap_")
)
DOC = "https://jrdb.com/program/Srb/srb_doc.txt"


def _records(member, layout):
    rows, invalid, _ = split_records(member.raw, layout.record_length - 2)
    c.require(rows and not invalid, "GOAL_DIRT_SRB_RECORD_FRAMING")
    return rows


def _laps(member):
    known = {}
    for line, _, raw in _records(member, srb.LAYOUT):
        key = raw[:8]
        c.require(key not in known, "GOAL_DIRT_SRB_DUPLICATE_RACE")
        cells = [decode_field(raw, field, line) for field in LAP_FIELDS]
        known[key] = tuple(float(value or 0) for value in cells)
    return known


def _pace(cells, distance):
    complete, remainder = divmod(distance, 200)
    used = complete + bool(remainder)
    if (
        complete < 4
        or used > len(cells)
        or not all(value > 0 for value in cells[:used])
        or any(cells[used:])
    ):
        return None
    full = cells[bool(remainder) : used]
    return (
        400.0 / sum(full[:2]) - 400.0 / sum(full[-2:]),
        sum(full[-3:]),
        sum(cells[:used]),
    )


def _decode_pair(sed_member, srb_member, notes):
    c.require(sed_member.day == srb_member.day, "GOAL_DIRT_SRB_PAIR_DATE")
    day = sed_member.day
    stamp = day.strftime("%Y%m%d").encode("ascii")
    races = defaultdict(list)
    for line, _, raw in _records(sed_member, sed.LAYOUT):
        if raw[SED_FIELDS["track_code"].slice] != b"2":
            continue
        if raw[SED_FIELDS["abnormal_code"].slice] not in (b" ", b"0", b"5", b"6"):
            continue
        c.require(raw[SED_FIELDS["race_date"].slice] == stamp, "GOAL_DIRT_SRB_SED_DATE")
        key = raw[:8]
        rid = race_id_from_key(key.decode("ascii"), file_year=day.year)
        if rid is None:
            continue
        values = tuple(
            decode_field(raw, SED_FIELDS[name], line)
            for name in (
                "distance",
                "horse_number",
                "finish_order",
                "finish_time",
                "last_3f",
            )
        )
        horse = horse_id_from_blood_no(
            raw[SED_FIELDS["blood_reg_no"].slice].decode("ascii"), race_year=day.year
        )
        races[key].append((rid, horse, *values))

    laps = _laps(srb_member)
    history = []
    for key, result in races.items():
        distances = {row[2] for row in result}
        if len(distances) != 1 or key not in laps or None in distances:
            notes["race_without_consistent_distance_and_srb"] += 1
            continue
        c.require(
            len({row[3] for row in result}) == len(result),
            "GOAL_DIRT_SRB_DUPLICATE_RUNNER",
        )
        distance = distances.pop()
        pace = _pace(laps[key], distance)
        winners = {row[5].total_seconds() for row in result if row[4] == 1 and row[5]}
        if pace is None or len(winners) != 1:
            notes["race_without_complete_laps_or_winner_clock"] += 1
            continue
        lead, late, total = pace
        winner = winners.pop()
        if abs(winner - total) > 0.3000001:
            notes["race_with_conflicting_leader_clock"] += 1
            continue
        notes[
            "distance_with_remainder" if distance % 200 else "distance_full_laps"
        ] += 1
        for rid, horse, _, _, rank, finish, closing in result:
            if (
                not finish
                or not closing
                or not rank
                or finish.total_seconds() + 0.1 < winner
            ):
                notes["runner_without_comparable_clock"] += 1
                continue
            history.append(
                (
                    day.isoformat(),
                    rid,
                    horse,
                    lead,
                    float(closing) - late,
                    finish.total_seconds() - winner,
                )
            )
    return pd.DataFrame(history, columns=HISTORY_FIELDS)


def _archive(pins):
    first, last = START, pub.HISTORY_END
    _, proof = archive._inventory(pub.ROOT, first, last)
    table = pub.ROOT / proof["path"]
    manifest = flat.production._doc(
        pub.serving.artifact_root(pub.ROOT) / "release/manifest.json",
        "release_sha",
        pins,
    )
    c.require(manifest["archive"] == proof, "GOAL_DIRT_SRB_QUALIFICATION_BINDING")
    flat._checked_file(table, proof["sha256"], pins)
    flat._checked_file(
        table.with_name("qualification.final.json"), proof["qualification_sha256"], pins
    )
    days = defaultdict(dict)
    for ref in json.loads(table.read_bytes()):
        kind, day = ref["kind"], date.fromisoformat(ref["data_date"])
        if kind in ("SED", "SRB") and first <= day <= last:
            c.require(
                kind not in days[day]
                and ref["bytes_verified"]
                and ref["variant"] == "archive"
                and ref["source"] == "jrdb"
                and ref["fetched_at_basis"] == "http_fetch",
                "GOAL_DIRT_SRB_QUALIFIED_MEMBER",
            )
            days[day][kind] = ref
    history, notes = [], Counter()
    latest = datetime.fromisoformat(manifest["archive_ready_at"])
    for day, pairs in sorted(days.items()):
        c.require(pairs.keys() == {"SED", "SRB"}, "GOAL_DIRT_SRB_ARCHIVE_PAIR_MISSING")
        sed_member, srb_member = (
            archive._member(pub.ROOT, pairs[kind], day) for kind in ("SED", "SRB")
        )
        c.require(
            all(
                datetime.fromisoformat(ref["fetched_at"]) <= latest
                for ref in pairs.values()
            ),
            "GOAL_DIRT_SRB_ARCHIVE_AFTER_READY",
        )
        if morning.has_formal_details(sed_member):
            history.append(_decode_pair(sed_member, srb_member, notes))
        else:
            notes["archive_days_rank_only"] += 1
    result = pd.concat(history, ignore_index=True)
    c.require(
        not result.duplicated(["horse_id", "race_date"]).any(),
        "GOAL_DIRT_SRB_HISTORY_ID",
    )
    return result, {
        "paired_days": len(days),
        "coverage": dict(notes),
        "archive_ready_at": latest.isoformat(),
    }


def _recent(last, cutoff):
    def eligible(record):
        return (
            record.get("day") is not None
            and record["kind"] == "SED"
            and record["variant"] == "daily"
            and pub.HISTORY_END.isoformat() < record["day"] <= last.isoformat()
            and datetime.fromisoformat(record["observed_at"]) <= cutoff
            and morning.sed_edition(
                date.fromisoformat(record["day"]),
                datetime.fromisoformat(record["acquired_at"]),
            )
            == "formal"
        )

    days = defaultdict(list)
    for sha, group in sources.archive_members(
        pub.ROOT, {"SED", "SRB"}, lambda _: False, include=eligible
    ):
        pair = {member.kind: member for member in group}
        sed_member, srb_member = pair.get("SED"), pair.get("SRB")
        if sed_member is None or srb_member is None:
            continue
        c.require(
            sed_member.day == srb_member.day
            and sed_member.raw_sha256 == srb_member.raw_sha256
            and morning.available(sed_member)
            == morning.available(srb_member)
            <= cutoff,
            "GOAL_DIRT_SRB_FORMAL_PAIR",
        )
        if morning.has_formal_details(sed_member):
            days[sed_member.day].append((sha, sed_member, srb_member))
    selected, reports, notes = [], {}, Counter()
    for day, choices in sorted(days.items()):
        chosen = morning.latest_before([result for _, result, _ in choices], cutoff)
        tied = [
            item
            for item in choices
            if morning.available(item[1]) == morning.available(chosen)
        ]
        c.require(
            all(item[2].raw == tied[0][2].raw for item in tied),
            "GOAL_DIRT_SRB_FORMAL_CONFLICT",
        )
        sha, sed_member, srb_member = next(
            item for item in tied if item[1].source_id == chosen.source_id
        )
        selected.append(_decode_pair(sed_member, srb_member, notes))
        reports[day.isoformat()] = {
            "parent_receipt_sha": sha,
            "SED": morning.reference(sed_member),
            "SRB": morning.reference(srb_member),
        }
    return selected, reports, dict(notes)


def _ordinals(series):
    return pd.to_datetime(series).to_numpy(dtype="datetime64[D]").astype("int64")


def _project(cards, history):
    book = history.sort_values(["horse_id", "race_date"], kind="stable").reset_index(
        drop=True
    )
    days, source = _ordinals(book.race_date), book[list(RUN_VALUES)].to_numpy(float)
    targets = cards.reset_index(drop=True)
    ends = _ordinals(targets.race_date)
    values = np.full((len(targets), len(FEATURES)), np.nan)
    offsets = book.groupby("horse_id", sort=False).indices
    for horse, positions in (
        targets.loc[targets.track_code.eq(2)]
        .groupby("horse_id", sort=False)
        .groups.items()
    ):
        rows = offsets.get(horse)
        if rows is None:
            values[positions, -1] = 0.0
            continue
        prior_days = days[rows]
        for i in positions:
            today = ends[i]
            stop = np.searchsorted(prior_days, today - LAG, side="right")
            first = max(
                stop - MAX_STARTS, np.searchsorted(prior_days, today - HISTORY_DAYS)
            )
            if first == stop:
                values[i, -1] = 0.0
                continue
            selected = rows[first:stop]
            weights = np.exp2(-(today - days[selected]) / HALF_LIFE)
            values[i] = (
                *source[selected[-1]],
                *np.average(source[selected], weights=weights, axis=0),
                len(selected),
            )
    return targets[KEYS].assign(**dict(zip(FEATURES, values.T, strict=True)))


def _assert_chronology(cards, history, observed):
    day = date.fromisoformat(cards.race_date.iloc[0])
    limit = (day - timedelta(days=LAG)).isoformat()
    future = (
        cards[["race_date", "race_id", "horse_id"]]
        .drop_duplicates()
        .assign(**dict.fromkeys(RUN_VALUES, 1000.0))
    )
    pd.testing.assert_frame_equal(
        observed,
        _project(cards, pd.concat([history.loc[history.race_date.le(limit)], future])),
        check_exact=True,
    )


@threadpool_limits.wrap(limits=1)
def prepare(output):
    store = ArtifactStore(output.resolve())
    read = flat.production._doc
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (
            __file__,
            sed.__file__,
            srb.__file__,
            sources.__file__,
            archive.__file__,
            pub.__file__,
        )
    }
    source = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    cohorts = previous._roles(source, pins)
    history, provenance = _archive(pins)
    exact, additions = [], {}
    backfill = previous.BACKFILL.Archive(pins, start=START)
    for stamp, frame in cohorts["dirt_original_morning"].groupby(
        "race_date", sort=True
    ):
        day = date.fromisoformat(stamp)
        end = day - timedelta(days=LAG)
        cutoff = datetime.fromisoformat(backfill.morning["days"][stamp]["cutoff"])
        c.require(
            datetime.fromisoformat(provenance["archive_ready_at"]) <= cutoff,
            "GOAL_DIRT_SRB_BASE_AT_CUTOFF",
        )
        recent, refs, counts = _recent(end, cutoff)
        known = pd.concat([history, *recent], ignore_index=True)
        projected = _project(frame, known)
        _assert_chronology(frame, known, projected)
        exact.append(projected)
        additions[stamp] = {
            "cutoff": cutoff.isoformat(),
            "latest_allowed_race_date": end.isoformat(),
            "formal_pairs": refs,
            "extra_source_coverage": counts,
            "forecast_fields": int(frame.race_id.nunique()),
            "forecast_runners_with_pace": int(projected[FEATURES[0]].notna().sum()),
        }
    result = {
        "train.parquet": _project(cohorts["training_full"], history),
        "archive.parquet": _project(cohorts["dirt_archive_full"], history),
        "morning.parquet": pd.concat(exact, ignore_index=True),
        "archive-past-runs.parquet": history,
    }
    return store.write_json(
        "inputs.json",
        c.seal(
            {
                "source_inputs_sha": source["inputs_sha"],
                "srbs_are_historical_revised_in_archive": True,
                "recent_real_morning_sources": additions,
                "archive": provenance,
                "files": {
                    name: c.file_sha(store.write_parquet(f"inputs/{name}", data))
                    for name, data in result.items()
                },
                "coverage": {
                    name: {
                        "rows": len(data),
                        "any_pace": int(data[FEATURES[0]].notna().sum()),
                    }
                    for name, data in result.items()
                    if FEATURES[0] in data
                },
                "source_pins": pins,
                "lag_days": LAG,
                "current_race_srb_and_beyond_lag_mutation_bitwise": True,
                "documentation": DOC,
            },
            "inputs_sha",
        ),
    )


def _predict(rows, current, candidate):
    result = rows[[*KEYS, *LABELS]]
    for name, models in zip(ARMS, (current, candidate), strict=True):
        p = parent.adopted._predict_blend(rows, models, 2)
        pd.testing.assert_frame_equal(rows[KEYS], p[KEYS], check_dtype=False)
        result = result.assign(**{f"{name}_{key}": p[key].to_numpy() for key in HEADS})
    return result


@threadpool_limits.wrap(limits=1)
def fit(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    read, table = flat.production._doc, flat.production._table
    source = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    extra = read(store.root / "inputs.json", "inputs_sha", pins)
    c.require(
        extra["source_inputs_sha"] == source["inputs_sha"]
        and extra["source_pins"][str(Path(__file__).resolve())] == c.file_sha(__file__),
        "GOAL_DIRT_SRB_INPUT_IDENTITY",
    )
    cohorts = previous._roles(source, pins)
    joined = {
        name: flat._order(
            flat._join(
                cohorts[role],
                table(store.root / "inputs" / file, extra["files"][file], pins),
                FEATURES,
            )
        )
        for name, role, file in (
            ("training", "training_full", "train.parquet"),
            ("archive", "dirt_archive_full", "archive.parquet"),
            ("saved", "dirt_original_morning", "morning.parquet"),
        )
    }
    c.require(
        joined["archive"].race_id.nunique() == 4880
        and joined["saved"].race_id.nunique() == 60
        and joined["training"]
        .loc[joined["training"].track_code.eq(1), list(FEATURES)]
        .isna()
        .all()
        .all(),
        "GOAL_DIRT_SRB_MATCHED_COHORTS",
    )
    current, config = parent.earlier._models(pins), parent.train.policy()
    contract = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    contract = {**contract, "numeric": [*contract["numeric"], *FEATURES]}
    native, pointer = flat.production._active(pins)
    teacher = parent.margin.flat.refinement.RELEASE / "form.parquet"
    release = read(teacher.with_name("manifest.json"), "release_sha", pins)
    flat._checked_file(teacher, release["files"][teacher.name], pins)
    rules = [parent.train.period(anchor, config) for anchor in parent.ANCHORS]
    registration = c.seal(
        {
            "hypothesis": "The prior dirt finishing performance is more informative when conditioned on the prior race's leader pace and each horse's closing deviation.",
            "fixed_features": FEATURES,
            "comparison_arms": ARMS,
            "definition": "Compare first two vs last two complete 200m speeds, exclude opening remainder, compare runner last 600m to leader's final three complete laps and finish time to winner. Use latest and half-life 90d means of last four eligible dirt runs within 365 days; provide support count. Same split, loss, blend and all incumbent training rows. Add these predictors only for dirt targets.",
            "maximum_winner_clock_difference_seconds": 0.3,
            "inputs_sha": extra["inputs_sha"],
            "dirt_archive_races": 4880,
            "genuine_saved_reused_races": 60,
            "archive_scope": "already used in candidate development, revised archive forecast construction",
            "independent_final_race_ids": [],
            "native_release_sha": native["release_sha"],
            "native_activation_receipt_sha": pointer["receipt_sha"],
            "same_day_jra_odds_in_predictors": False,
            "sources": pins,
            "folds": rules,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    results, models_by_anchor = [], {}
    for rule in rules:
        stamp = rule["anchor"]
        anchor = date.fromisoformat(stamp)
        all_train = joined["training"]
        learn, tune = parent.train._split(
            all_train, "flat", rule, config, all_train.race_date.max()
        )
        objective = parent.margin._objective(
            parent.margin._join_teacher(learn, pins),
            parent.margin.ARMS[parent.adopted.MARGIN],
        )
        models = {
            parent.adopted.CONTROL: parent.train._fit_flat(
                learn, tune, contract, anchor
            ),
            parent.adopted.MARGIN: parent.train._fit_flat(
                learn, tune, contract, anchor, objective=objective
            ),
        }
        models_by_anchor[stamp] = {
            "training_through": learn.race_date.max(),
            "calibrated_through": tune.race_date.max(),
            "models": parent._weights_files(
                store,
                stamp,
                ARMS[1],
                {key: ([model], spec) for key, (model, spec) in models.items()},
            ),
        }
        results.append(
            _predict(
                fitting._rows_for_fold(joined["archive"], rule), current[stamp], models
            )
        )
        if rule == rules[-1]:
            saved = _predict(joined["saved"], current[stamp], models)
            pd.testing.assert_frame_equal(
                saved,
                _predict(
                    joined["saved"].assign(**parent.ODDS_PROBES), current[stamp], models
                ),
                check_exact=True,
            )
        print(stamp, "actual dirt pace control and margin branches fitted", flush=True)
    historic = flat._order(pd.concat(results, ignore_index=True))
    pd.testing.assert_frame_equal(
        historic[KEYS], joined["archive"][KEYS], check_dtype=False
    )
    spans = {"archive": historic, "saved_morning": saved}
    return store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "actual_fits": 2 * len(rules),
                "same_day_odds_mutation_bitwise": True,
                "models": models_by_anchor,
                "scores": {
                    **{
                        key: fitting.measure(frame, arms=ARMS)
                        for key, frame in spans.items()
                    },
                    **{
                        year: fitting.measure(frame, arms=ARMS)
                        for year, frame in historic.groupby(historic.race_date.str[:4])
                    },
                },
                "files": {
                    name: c.file_sha(store.write_parquet(name, frame))
                    for name, frame in (
                        ("archive.parquet", historic),
                        ("saved-morning.parquet", saved),
                    )
                },
            },
            "report_sha",
        ),
    )


def native(output):
    store = ArtifactStore(output.resolve())
    verify, table = flat.production._doc, flat.production._table
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    registration = verify(store.root / "registration.json", "registration_sha", pins)
    learned = verify(store.root / "raw-report.json", "report_sha", pins)
    c.require(
        learned["registration_sha"] == registration["registration_sha"],
        "GOAL_DIRT_SRB_NATIVE_BINDING",
    )
    dirt = table(
        store.root / "saved-morning.parquet",
        learned["files"]["saved-morning.parquet"],
        pins,
    )
    source = verify(fitting.OUT / "inputs.json", "inputs_sha", pins)
    _, witnesses, _ = replay.replay._witnesses(pins)
    turf = table(
        fitting.OUT / "turf_original_morning.parquet",
        source["files"]["turf_original_morning.parquet"],
        pins,
    )
    turf = flat._join(turf[[*KEYS, *LABELS]], witnesses["raw"], HEADS)
    for arm in ARMS:
        turf = turf.assign(**{f"{arm}_{head}": turf[head].to_numpy() for head in HEADS})
    both = flat._order(
        pd.concat(
            [turf[dirt.columns].assign(track_code=1), dirt.assign(track_code=2)],
            ignore_index=True,
        )
    )
    predictions, evidence = replay.run(both, ARMS, ARMS[:1], pins)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": learned["report_sha"],
                "native": evidence,
                "native_predictions_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", predictions)
                ),
                "independent_final_races": 0,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "fit", "native"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(
        {"prepare": prepare, "fit": fit, "native": native}[args.command](args.output),
        flush=True,
    )
