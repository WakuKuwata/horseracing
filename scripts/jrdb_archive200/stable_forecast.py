"""Publish the selected JRDB model from captured raw inputs without a quote request."""

from __future__ import annotations

import argparse
from collections import defaultdict
import datetime as dt
from importlib import import_module
from pathlib import Path
from typing import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as serving
from horseracing_scrape.jrdb.decode import decode_field, split_records
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key
from horseracing_scrape.jrdb.layout.sed import LAYOUT
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.jrdb_feature_cycle179.availability import morning_cutoff

from scripts.jrdb_morning184 import common
from scripts.source_exclusive180.entries import _prepare, ApprovedRaw, NativeEntryBundle

from . import ability_ablation as ability, candidate_sources, long_dataset, morning_dataset as morning
from . import morning_model as rank, no_current_odds_loop as loop, odds_ablation as odds
from . import stable_history_sources as history_sources

ROOT = morning.ROOT
SEARCH = ROOT / "artifacts/jrdb-morning-dataset/no-current-odds-search300-20261130-v1"
RECIPE = "13a44adee4c16a1169867d5fc9382127b90c73ecbb7e837acf5290419897374e"
HISTORY_START = dt.date(2007, 1, 1)
HISTORY_END = dt.date(2026, 11, 8)
KINDS = morning.KINDS | {"CHA", "CYB"}
WORKOUT = ["cha_workout_days_ago", "cyb_workout_index", "cyb_finish_index"]
CLOCK = ("time_gap_km", "last3f_frac", "first3f_frac")
NUMERIC = loop.BASE + [
    f"form_{kind}_{window}" for kind in CLOCK for window in ("last", "mean3")
] + [
    column for column in ability.PERFORMANCE
    if column.startswith(("form_finish_", "form_early_pos_"))
] + list(loop.PEERS) + ability.PERFORMANCE[-4:] + WORKOUT
REF_FIELDS = ["kijun_odds", "kijun_place_odds"]
REFINED_RECIPE = "339f4cfcf9287d918acc64efaacce9e509526c52dc51633665abbbfc5eefea9e"
REFINEMENT = SEARCH.with_name("stable-refinement300-20261130-v1")
REFINEMENT_GROUPS = ("pace_context", "workout_context", "relative")


def _sealed(path, key):
    return common.sealed(common.read(path), key)


def _member_subset(collector, cutoff, *, kinds=KINDS, required=True):
    records = candidate_sources.morning_members(ROOT, kinds, lambda _: False, collector=collector)
    captures = defaultdict(list)
    for member in records:
        captures[member.kind].append(member)
    chosen = {
        kind: member
        for kind, versions in captures.items()
        if (member := morning.latest_before(versions, cutoff)) is not None
    }
    if required:
        morning.require(kinds <= chosen.keys(), "STABLE_MORNING_SOURCES_INCOMPLETE")
    return chosen


def prepare_release():
    """Copy the frozen qualified fit and prepare the historical input once."""
    report = _sealed(SEARCH / "report.json", "report_sha")
    observed = _sealed(SEARCH / "verified-morning-replay.json", "check_sha")
    replay = report["best_by_target"]["place_brier"]["replay"]
    morning.require(replay["id"] == RECIPE and observed["search_report"] == report["report_sha"]
                    and RECIPE in observed["results"], "STABLE_SELECTION_CHANGED")
    fit = Path(replay["fit"])
    worker = fit.parents[2]
    receipt = common.read(worker / f"completed/{RECIPE}/year=2026/seed=20261130.json")
    expected = {row["path"]: row["sha256"] for row in receipt["artifacts"]}
    store = ArtifactStore(serving.artifact_root(ROOT) / "release")
    for name in ("model.txt", "model-inputs.json"):
        path = fit / name
        morning.require(common.file_sha(path) == expected[str(path.relative_to(worker))],
                        "STABLE_MODEL_ARTIFACT_CHANGED")
        store.write_bytes(name, path.read_bytes())
    spec = common.read(store.root / "model-inputs.json")
    morning.require(spec["numeric"] == NUMERIC and spec["categorical"] == rank.CATEGORICAL,
                    "STABLE_MODEL_FEATURES_INVALID")
    # The qualification verifies the exact SED originals and when they became usable.
    inventory = ROOT / "artifacts/source-exclusive180/dataset-base"
    qualification = common.read(inventory / "qualification.final.json")
    raw_proof = inventory / qualification["raw_column_proof_file"]
    morning.require(common.file_sha(raw_proof) == qualification["raw_column_proof_file_sha"],
                    "STABLE_ARCHIVE_PROOF_CHANGED")
    proof = common.read(raw_proof)
    morning.require(proof["status"] == "SUPPORTING_RAW_COLUMNS_VERIFIED"
                    and proof["source_start_end_byte_equality_verified"] is True,
                    "STABLE_ARCHIVE_PROOF_REQUIRED")
    form, source, sources = ability.sed_results(ROOT)
    prices, price_source = odds._sed_prices(ROOT, HISTORY_START, HISTORY_END)
    morning.require(source == price_source, "STABLE_HISTORY_SOURCE_DIFFERS")
    # Pre-race day remains outside the archive query. All of these SED rows are historic.
    for name, table in (("form.parquet", form), ("prices.parquet", prices)):
        store.write_parquet(name, table)
    ready_at = max([proof["completed_at"], *(item["fetched_at"] for item in sources)],
                   key=dt.datetime.fromisoformat)
    metadata = common.seal({
        "model": serving.MODEL,
        "model_year": receipt["job"]["year"],
        "recipe": RECIPE,
        "search_report_sha": report["report_sha"],
        "verified_morning_sha": observed["check_sha"],
        "archive_ready_at": ready_at,
        "archive_end": HISTORY_END.isoformat(),
        "archive": source,
        "files": {name: common.file_sha(store.root / name)
                  for name in ("model.txt", "model-inputs.json", "form.parquet", "prices.parquet")},
    }, "release_sha")
    return store.write_json("manifest.json", metadata)


def prepare_previous():
    """Project prior runs from all formal races, including jumps, as in training."""
    base = serving.artifact_root(ROOT) / "release"
    release = _sealed(base / "manifest.json", "release_sha")
    inventory, proof = long_dataset._inventory(ROOT, HISTORY_START, HISTORY_END)
    morning.require(proof == release["archive"], "STABLE_HISTORY_SOURCE_DIFFERS")
    records = []
    for day, refs in sorted(inventory.items()):
        ref, = refs["SED"]
        member = long_dataset._member(ROOT, ref, day)
        if not morning.has_formal_details(member):
            continue
        records.extend((day.isoformat(), *key, *value) for key, value in _previous_rows(member).items())
    frame = pd.DataFrame(records, columns=rank.KEYS + ["status", "finish_order"])
    store = ArtifactStore(base)
    path = store.write_parquet("previous-runs.parquet", frame)
    return store.write_json("previous-runs.json", common.seal({
        "release_sha": release["release_sha"],
        "file": {"path": path.name, "sha256": common.file_sha(path)},
    }, "previous_sha"))


def prepare_refined():
    """Install the frozen finalist and bind it to the existing JRDB history."""
    from . import refine_stable_features as features

    base = serving.artifact_root(ROOT)
    history = _sealed(base / "release/manifest.json", "release_sha")
    report = _sealed(REFINEMENT / "report.json", "report_sha")
    observed = _sealed(REFINEMENT / "morning-replay/morning-replay.json", "morning_replay_sha")
    ranking = report["selected"]["winner_nll"]
    replay = report["historical_replays"]["2026"]["candidates"][REFINED_RECIPE]
    morning.require(
        ranking["id"] == replay["id"] == REFINED_RECIPE
        and ranking["config"] == replay["config"] == {
            "features": "pace_and_workout", "objective": "reference_residual", "profile": "deep",
        }
        and report["completed_development_fits"] == 300
        and observed["report_sha"] == report["report_sha"] and observed["races"] == 99,
        "STABLE_REFINEMENT_SELECTION_CHANGED",
    )
    fit = Path(replay["fit"])
    shard = fit.parents[2]
    receipt = common.read(shard / f"completed/{REFINED_RECIPE}/year=2026/seed={loop.SEED}.json")
    morning.require(
        fit == shard / receipt["output"] and receipt["result_sha"] == replay["runner_receipt_sha"]
        and receipt["job"]["recipe"] == REFINED_RECIPE and receipt["job"]["year"] == 2026,
        "STABLE_REFINEMENT_FIT_RECEIPT_CHANGED",
    )
    expected = {row["path"]: row["sha256"] for row in receipt["artifacts"]}
    release_path = serving.refined_release_path(ROOT)
    store = ArtifactStore(release_path.parent)
    hashes = {}
    for name in ("model.txt", "model-inputs.json"):
        path = fit / name
        sha = common.file_sha(path)
        morning.require(sha == expected[str(path.relative_to(shard))], "STABLE_MODEL_ARTIFACT_CHANGED")
        store.write_bytes(name, path.read_bytes())
        hashes[name] = sha
    spec = common.read(store.root / "model-inputs.json")
    morning.require(
        hashes["model.txt"] == observed["results"][REFINED_RECIPE]["model_sha"]
        and spec["numeric"] == NUMERIC + [col for group in REFINEMENT_GROUPS for col in features.BLOCKS[group]]
        and spec["categorical"] == rank.CATEGORICAL
        and spec["temperatures"] == replay["temperatures"]
        and spec["reference_offset"] == .65,
        "STABLE_REFINEMENT_MODEL_SPEC_CHANGED",
    )
    return store.write_json("manifest.json", common.seal({
        "model": serving.REFINED_MODEL, "model_year": receipt["job"]["year"], "recipe": REFINED_RECIPE,
        "history_release_sha": history["release_sha"],
        "search_report_sha": report["report_sha"], "verified_morning_sha": observed["morning_replay_sha"],
        "files": hashes,
    }, "release_sha"))


def _predict(rows, spec, model, sizes):
    """Use the same conditional probabilities as the selected research fit."""
    if "temperatures" not in spec:
        morning.require(spec["numeric"] == NUMERIC, "STABLE_MODEL_FEATURES_INVALID")
        raw = model.predict(design_matrix(rows, spec), raw_score=True, num_threads=1)
        return odds.marginals(raw / spec["temperature"], sizes)

    from . import refine_stable_features as features, refine_stable_search as refinement

    allowed = NUMERIC + [col for group in REFINEMENT_GROUPS for col in features.BLOCKS[group]]
    temperatures = spec["temperatures"]
    morning.require(
        spec["numeric"] == allowed and spec["reference_offset"] == .65
        and len(temperatures) == 3 and all(np.isfinite(t) and t > 0 for t in temperatures),
        "STABLE_REFINEMENT_MODEL_SPEC_CHANGED",
    )
    rows = features._field_context(rows)
    raw = model.predict(design_matrix(rows, spec), raw_score=True, num_threads=1)
    return refinement._marginals(raw + refinement._offset(rows), sizes, temperatures)


def _previous_rows(member, horses=None):
    fields = {f.name: f for f in LAYOUT.fields}
    records, rejects, _ = split_records(member.raw, LAYOUT.data_length)
    morning.require(not rejects, "STABLE_SED_FRAMING_INVALID")
    output = {}
    for line, _, raw in records:
        rid = race_id_from_key(raw[:8].decode("ascii"), file_year=member.day.year)
        if rid is None:
            continue
        horse = horse_id_from_blood_no(raw[10:18].decode("ascii"), race_year=member.day.year)
        if horses is not None and horse not in horses:
            continue
        code = decode_field(raw, fields["abnormal_code"], line)
        order = decode_field(raw, fields["finish_order"], line) or None
        status = morning.STATUS.get(code, "unknown")
        if code is None and order is not None:
            status = "finished"
        if status in {"stopped", "disqualified"}:
            output[rid, horse, int(raw[8:10])] = (status, None)
        if status == "finished" and order is not None and 1 <= order <= 18:
            output[rid, horse, int(raw[8:10])] = (status, order)
    return output


def _result_fields(member):
    """Mirror the two archival projections for later formal SED originals."""
    day = member.day
    fields = {f.name: f for f in LAYOUT.fields}
    names = [f for f in ability.RAW_FIELDS if f not in ("jockey_code", "trainer_code")]
    price_names = (*odds.RAW_PRICES, "post_time")
    records, rejects, _ = split_records(member.raw, LAYOUT.data_length)
    morning.require(not rejects, "STABLE_SED_FRAMING_INVALID")
    rows, prices = [], []
    for line, _, raw in records:
        race_id = race_id_from_key(raw[:8].decode("ascii"), file_year=day.year)
        if race_id is None:
            continue
        morning.require(raw[18:26] == day.strftime("%Y%m%d").encode(), "STABLE_SED_DAY_DIFFERS")
        key = (day.isoformat(), race_id,
               horse_id_from_blood_no(raw[10:18].decode("ascii"), race_year=day.year),
               int(raw[8:10]))
        entry = {name: decode_field(raw, fields[name], line) for name in names}
        raw_prices = [decode_field(raw, fields[name], line) for name in price_names]
        post = raw_prices[-1]
        prices.append((*key, *(float(v) if v is not None else np.nan for v in raw_prices[:-1]),
                       post.hour * 60 + post.minute if post else -1, entry["abnormal_code"]))
        order, status = entry["finish_order"], entry["abnormal_code"]
        if entry["track_code"] not in (1, 2) or (
            status not in (0, 3, 4, 5, 6) and not (status is None and (order or 0) > 0)
        ):
            continue
        order = order if status not in (3, 4) and (order or 0) > 0 else None
        entry["finish_order"] = order
        seconds = entry["finish_time"]
        entry["finish_time"] = seconds.total_seconds() if seconds else np.nan
        rows.append((*key, *(entry[n] for n in names),
                     order is not None and order <= 3))
    form = pd.DataFrame(rows, columns=rank.KEYS + names + ["top3"])
    for name in names:
        form[name] = pd.to_numeric(form[name])
    return form, pd.DataFrame(prices, columns=rank.KEYS + [
        *odds.RAW_PRICES, "post_minutes", "abnormal_code",
    ])


def _recent(end, cutoff, *, after=HISTORY_END, days=None, include_formal_receipts=True):
    def include(record):
        target = record.get("day")
        if record["kind"] != "SED" or not after.year <= record["year"] <= end.year:
            return False
        fetched = dt.datetime.fromisoformat(record["acquired_at"])
        if fetched > cutoff:
            return False
        if record["variant"] == "archive":
            return days is None or record["year"] in {day.year for day in days}
        return (
            target is not None and after.isoformat() < target <= end.isoformat()
            and (days is None or dt.date.fromisoformat(target) in days)
            and morning.sed_edition(dt.date.fromisoformat(target), fetched) == "formal"
        )

    versions = defaultdict(list)
    for _, members in candidate_sources.archive_members(ROOT, {"SED"}, lambda _: False, include=include):
        for member in members:
            if (after < member.day <= end and (days is None or member.day in days)
                    and morning.available(member) <= cutoff):
                if morning.has_formal_details(member):
                    versions[member.day].append(member)
    if include_formal_receipts:
        for member in history_sources.formal_source_receipts(
            ROOT, cutoff, after, end, days=days,
        ):
            # Keep the existing receipt when its bytes are already proven available.
            if all(old.raw != member.raw for old in versions[member.day]):
                versions[member.day].append(member)
    return [morning.latest_before(group, cutoff) for _, group in sorted(versions.items())]


def _history(release, release_path, rows, day, cutoff, *, recover=True):
    return _history_with_form(release, release_path, rows, day, cutoff, recover=recover)[:3]


def _history_with_form(release, release_path, rows, day, cutoff, *, recover=True):
    morning.require(dt.datetime.fromisoformat(release["archive_ready_at"]) <= cutoff,
                    "STABLE_ARCHIVE_NOT_YET_AVAILABLE")
    # Retain complete past fields for relative speeds and odds shares.
    horses = set(rows.horse_id)
    end = day - dt.timedelta(days=ability.LAG)
    targets = _recent(end, cutoff, include_formal_receipts=recover)
    def archived(name):
        frame = rank._read(release_path, {"path": name, "sha256": release["files"][name]}, None)
        return frame.loc[frame.race_date.le(end.isoformat())]

    archive_form, archive_prices = [archived(name) for name in ("form.parquet", "prices.parquet")]
    previous_path = release_path.with_name("previous-runs.json")
    previous_receipt = _sealed(previous_path, "previous_sha")
    morning.require(previous_receipt["release_sha"] == release["release_sha"],
                    "STABLE_PREVIOUS_HISTORY_SOURCE_DIFFERS")
    extra = rank._read(previous_path, previous_receipt["file"], None)
    archive_previous = extra.loc[extra.race_date.le(end.isoformat())]
    recovered, recovered_refs = {}, []
    historical_formal_dates = set()
    if recover:
        covered_form, covered_previous = set(archive_form.race_date), set(archive_previous.race_date)
        gaps = {
            dt.date.fromisoformat(stamp) for stamp in archive_prices.race_date.unique()
            if stamp not in covered_form or stamp not in covered_previous
        }
        formal_gaps = (
            _recent(end, cutoff, after=min(gaps)-dt.timedelta(days=1), days=gaps)
            if gaps else []
        )
        historical_formal_dates = {member.day for member in formal_gaps}
        recovered, recovered_refs = history_sources.archived_rank_only(
            ROOT, release, {gap for gap in gaps if gap.isoformat() not in covered_previous}
            - historical_formal_dates, cutoff,
        )
        targets = sorted([*formal_gaps, *targets], key=lambda member: member.day)
        recent_rank, rank_refs = history_sources.recent_rank_only(
            ROOT, cutoff, HISTORY_END, end, {member.day for member in targets},
        )
        recovered.update(recent_rank)
        recovered_refs.extend(rank_refs)
    target_fields = [(member.day.isoformat(), _result_fields(member)) for member in targets]
    full_form, prices = [
        pd.concat([archive, *(data[i] for stamp, data in target_fields
                              if stamp not in covered)], ignore_index=True)
        for i, archive in enumerate((archive_form, archive_prices))
        for covered in (set(archive.race_date),)
    ]
    form = full_form.loc[full_form.race_id.isin(full_form.loc[full_form.horse_id.isin(horses), "race_id"])]
    prices = prices.loc[prices.race_id.isin(prices.loc[prices.horse_id.isin(horses), "race_id"])]
    prior = defaultdict(dict)
    for date, rid, horse, number, status, order in archive_previous.loc[
        archive_previous.horse_id.isin(horses)
    ].itertuples(index=False, name=None):
        prior[dt.date.fromisoformat(date)][rid, horse, number] = (
            status, int(order) if pd.notna(order) else None,
        )
    for member in targets:
        prior[member.day].update(_previous_rows(member, horses))
    for date, results in recovered.items():
        prior[date].update({key: value for key, value in results.items() if key[1] in horses})
    rows = morning.add_history(rows, prior.items(), day)
    overall, surface = ability.form_history(form)
    rows = ability.attach_form(rows, overall.loc[overall.horse_id.isin(horses)],
                               surface.loc[surface.horse_id.isin(horses)])
    rows = odds._join_history(rows, odds._past_odds(prices))
    for name, col in zip(("ref_win", "ref_place"), REF_FIELDS, strict=True):
        rows[name] = odds._log_share(rows[col], rows.race_id)
    for name, col in loop.PEERS.items():
        rows[name] = rows[col] - rows.groupby("race_id", sort=False)[col].transform("median")
    references = []
    for member in targets:
        ref = morning.reference(member)
        if member.day in historical_formal_dates:
            ref["history_role"] = "recovered_formal_archive_gap"
        references.append(ref)
    return rows, [*references, *recovered_refs], previous_receipt["previous_sha"], full_form


def publish(day, collector, *, clock: Callable = lambda: dt.datetime.now(dt.UTC),
            stage_refined=False, runs=None):
    now = clock()
    morning.require(now.astimezone(serving.JST).date() == day, "STABLE_MODEL_YEAR_OR_DATE_INVALID")
    cutoff = min(now, morning_cutoff(day))
    members = _member_subset(collector, cutoff, required=False)
    morning.require(morning.KINDS <= members.keys(), "STABLE_MORNING_SOURCES_INCOMPLETE")
    entry_members = {kind: members[kind] for kind in sorted(morning.KINDS)}
    raw = tuple(ApprovedRaw(k, f"{k}{day:%y%m%d}.txt", member.raw,
                            morning.reference(member)["member_sha256"])
                for k, member in entry_members.items())
    programs = _prepare(NativeEntryBundle(day, raw), day)
    posts = {race_id: dt.datetime.combine(day, p.post_time, serving.JST)
             for race_id, (p, _) in programs.items()}
    upcoming_tracks = {p.track_code for race_id, (p, _) in programs.items() if posts[race_id] > now}
    obstacle = {}
    if serving.OBSTACLE_TRACK_CODE in upcoming_tracks:
        try:
            rows, declared = _forecast_rows(
                day, entry_members, cutoff, posts, now, (serving.OBSTACLE_TRACK_CODE,),
            )
            if not rows.empty:
                from scripts.stable_rollover2027.chain_extension import extended

                with extended(ROOT, day):
                    obstacle["obstacle_forecast"] = _publish_obstacle(
                        day, rows, posts, declared, entry_members, cutoff, now, clock,
                    )
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            obstacle["obstacle_forecast"] = {"status": "STABLE_OBSTACLE_UNAVAILABLE", "reason": common.safe_reason(error)}
    flat = {"status": "STABLE_NO_PENDING_RACES", "races_written": 0}
    if upcoming_tracks.intersection((1, 2)):
        try:
            common.require(KINDS <= members.keys(), "STABLE_MORNING_SOURCES_INCOMPLETE")
            from scripts.stable_race_net import bundle as race_net

            first = race_net.retry_cutoff(ROOT, day, cutoff, now)
            if first < cutoff:  # a stage failed on the first run's forecasts: the same rows again, as of then
                cutoff = first
                members = _member_subset(collector, cutoff, required=False)
                common.require(KINDS <= members.keys(), "STABLE_MORNING_SOURCES_INCOMPLETE")
            rows, declared = _forecast_rows(day, members, cutoff, posts, now, (1, 2))
            if not rows.empty:
                from scripts.stable_rollover2027.chain_extension import extended

                with extended(ROOT, day):
                    flat = _publish_flat(day, rows, posts, declared, members, cutoff, now, clock,
                                         stage_refined=stage_refined, runs=runs)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            if not obstacle:
                raise
            flat = {"status": "STABLE_FORECAST_UNAVAILABLE", "races_written": 0, "reason": common.safe_reason(error)}
    elif obstacle.get("obstacle_forecast", {}).get("races_written"):
        flat["status"] = "STABLE_FORECAST_READY"
    return {**flat, **obstacle}


def _forecast_rows(day, members, cutoff, posts, now, tracks):
    rows = morning.build_features(day, members, cutoff)
    declared = rows.groupby("race_id").size().to_dict()
    eligible = (rows.entry_status.eq("started") & rows.field_size.ge(3)
                & rows.race_id.map(posts).gt(now) & rows.track_code.isin(tracks))
    return rows.loc[eligible].reset_index(drop=True), declared


def _publish_obstacle(day, rows, posts, declared, members, cutoff, now, clock, *, selected=None):
    active = selected if selected is not None else serving.obstacle_release_for(ROOT, day, now=now)
    if active is None:
        return {"status": "STABLE_OBSTACLE_NOT_ACTIVE", "races_written": 0}
    version = active["model_version"]
    rollout = (
        (serving.OBSTACLE_MODEL, serving.obstacle_release_path),
        (serving.OBSTACLE_IDM_MODEL, serving.obstacle_idm_release_path),
        (serving.OBSTACLE_CLOCK_MODEL, serving.obstacle_clock_release_path),
        (serving.OBSTACLE_FORM_MODEL, serving.obstacle_form_release_path),
        (serving.OBSTACLE_SUPPORT_MODEL, serving.obstacle_support_release_path),
        (serving.OBSTACLE_SHIFT_MODEL, serving.obstacle_shift_release_path),
        (serving.OBSTACLE_COLLATERAL_MODEL, serving.obstacle_collateral_release_path),
    )
    if version == serving.OBSTACLE_INDEX_MODEL:
        # v9 and everything below it are written first, so a failure here leaves them in place.
        from scripts.stable_obstacle_index import bundle as day_index

        previous = serving.obstacle_index_parent_for(ROOT, day, now=now)
        morning.require(previous and previous["release_sha"] == active["parent_release_sha"],
                        "STABLE_OBSTACLE_INDEX_PARENT_CHANGED")
        day_index.publish_parent(lambda: _publish_obstacle(
            day, rows, posts, declared, members, cutoff, now, clock, selected=previous))
        version_paths = {version: lambda root: serving.obstacle_index_path(root, day, "manifest")}
    elif version == serving.OBSTACLE_FIELD_MODEL:
        previous = serving.obstacle_parent_for(ROOT, day, now=now)
        morning.require(previous and previous["release_sha"] == active["parent_release_sha"],
                        "STABLE_OBSTACLE_FIELD_PARENT_CHANGED")
        _publish_obstacle(day, rows, posts, declared, members, cutoff, now, clock, selected=previous)
        version_paths = {version: lambda root: serving.obstacle_field_path(root, day, "manifest")}
    elif version == serving.OBSTACLE_HALFYEAR_MODEL:
        previous = serving.obstacle_collateral_activation(ROOT, now=now)
        morning.require(
            previous is not None
            and active["obstacle_collateral_release_sha"] == previous["release_sha"]
            and active["base_release_sha"] == previous["base_release_sha"],
            "STABLE_OBSTACLE_HALFYEAR_PARENT_RELEASE_CHANGED",
        )
        _publish_obstacle(day, rows, posts, declared, members, cutoff, now, clock, selected=previous)
        version_paths = {version: serving.obstacle_halfyear_release_path}
    else:
        version_index = next(i for i, (item, _) in enumerate(rollout) if item == version)
        version_paths = dict(rollout[:version_index + 1])
    by_version = {
        item: {rid for rid in rows.race_id.unique() if not serving.forecast_path(ROOT, day, rid, model=item).exists()}
        for item in version_paths
    }
    pending = set().union(*by_version.values())
    if not pending:
        return {"status": "STABLE_OBSTACLE_NO_PENDING_RACES", "races_written": 0}
    rows = rows.loc[rows.race_id.isin(pending)]
    counts = rows.groupby("race_id").race_id.transform("size")
    incomplete = sorted(rows.loc[~rows.field_size.eq(counts).fillna(False), "race_id"].unique())
    pending.difference_update(incomplete)
    skips = {"incomplete_fields": incomplete} if incomplete else {}
    if not pending:
        return {"status": "STABLE_OBSTACLE_UNAVAILABLE", "races_written": 0,
                "reason": "STABLE_FIELD_INCOMPLETE", **skips}
    release_path = version_paths[version](ROOT)
    release = _sealed(release_path, "release_sha")
    morning.require(
        release["model"] == version and release["release_sha"] == active["release_sha"]
        and type(release["track_code"]) is int and release["track_code"] == serving.OBSTACLE_TRACK_CODE
        and type(release["model_year"]) is int and 2007 <= release["model_year"] <= day.year,
        "STABLE_OBSTACLE_RELEASE_BINDING_INVALID",
    )
    rows = rows.loc[rows.race_id.isin(pending)].reset_index(drop=True)
    sizes = odds.sizes_from_ids(rows.race_id.to_numpy())
    morning.require(np.array_equal(rows.field_size.to_numpy(), np.repeat(sizes, sizes)), "STABLE_FIELD_INCOMPLETE")

    def write(item, sha, values, proof):
        fields = pending & by_version[item]
        if not fields:
            return 0
        return _write_obstacle_forecast(day, rows, values, proof, item, sha, fields, posts, declared,
                                        cutoff, members, clock)

    if version == serving.OBSTACLE_INDEX_MODEL:
        values, proof = day_index.predict(ROOT, active, previous, rows, day, cutoff, kyi_member=members.get("KYI"))
    elif version == serving.OBSTACLE_FIELD_MODEL:
        from scripts.hurdle_rolling import runtime as field_runtime

        values, proof = field_runtime.predict(ROOT, release, rows, day, cutoff)
    elif version == serving.OBSTACLE_HALFYEAR_MODEL:
        from . import stable_obstacle_halfyear_release

        values, proof = stable_obstacle_halfyear_release.predict(ROOT, release, rows, day, cutoff)
    elif version in (serving.OBSTACLE_SUPPORT_MODEL, serving.OBSTACLE_SHIFT_MODEL, serving.OBSTACLE_COLLATERAL_MODEL):
        from . import stable_recent_teacher_obstacle

        original, idm_parent, clock_parent, form_parent = [], [], [], []
        callbacks = {
            "on_v1": lambda p, evidence: original.append((p, evidence)),
            "on_v2": lambda p, evidence: idm_parent.append((p, evidence)),
            "on_v3": lambda p, evidence: clock_parent.append((p, evidence)),
            "on_v4": lambda p, evidence: form_parent.append((p, evidence)),
        }
        if version in (serving.OBSTACLE_SHIFT_MODEL, serving.OBSTACLE_COLLATERAL_MODEL):
            shift_active, shift = active, release
            if version == serving.OBSTACLE_COLLATERAL_MODEL:
                shift_active = serving.obstacle_shift_activation(ROOT, now=now)
                shift = _sealed(serving.obstacle_shift_release_path(ROOT), "release_sha")
                morning.require(
                    shift_active is not None and shift["release_sha"] == shift_active["release_sha"]
                    == release["parent_release_sha"] == active["obstacle_shift_release_sha"]
                    and shift["base_release_sha"] == release["base_release_sha"] == active["base_release_sha"],
                    "STABLE_OBSTACLE_COLLATERAL_PARENT_RELEASE_CHANGED",
                )
            support_active = serving.obstacle_support_activation(ROOT, now=now)
            support = _sealed(serving.obstacle_support_release_path(ROOT), "release_sha")
            morning.require(
                support_active is not None and support["release_sha"] == support_active["release_sha"]
                == shift["parent_release_sha"] == shift_active["obstacle_support_release_sha"]
                and support["base_release_sha"] == shift["base_release_sha"] == shift_active["base_release_sha"],
                "STABLE_OBSTACLE_SHIFT_PARENT_RELEASE_CHANGED",
            )
            support_result = []
            callbacks["on_v5"] = lambda p, evidence: support_result.append((p, evidence))
            if version == serving.OBSTACLE_COLLATERAL_MODEL:
                from . import stable_obstacle_collateral_release

                shift_result = []
                values, proof = stable_obstacle_collateral_release.predict(
                    ROOT, release, rows, day, cutoff, **callbacks,
                    on_v6=lambda p, evidence: shift_result.append((p, evidence)),
                )
                morning.require(len(shift_result) == 1, "STABLE_OBSTACLE_COLLATERAL_PARENT_MISSING")
            else:
                from . import stable_obstacle_shift_release

                values, proof = stable_obstacle_shift_release.predict(
                    ROOT, shift, rows, day, cutoff, **callbacks,
                )
            morning.require(len(support_result) == 1, "STABLE_OBSTACLE_SHIFT_PARENT_MISSING")
        else:
            support_active, support = active, release
            values, proof = stable_recent_teacher_obstacle.predict(
                ROOT, support, rows, day, cutoff, **callbacks,
            )
        parent = serving.obstacle_form_activation(ROOT, now=now)
        morning.require(
            len(original) == len(idm_parent) == len(clock_parent) == len(form_parent) == 1
            and support["base_release_sha"] == support_active["base_release_sha"]
            and support["parent_release_sha"] == support_active["obstacle_form_release_sha"] == parent["release_sha"]
            and support["clock_release_sha"] == parent["obstacle_clock_release_sha"],
            "STABLE_OBSTACLE_SUPPORT_PARENT_RELEASE_CHANGED",
        )
        write(serving.OBSTACLE_MODEL, support["base_release_sha"], *original[0])
        write(serving.OBSTACLE_IDM_MODEL, support["idm_release_sha"], *idm_parent[0])
        write(serving.OBSTACLE_CLOCK_MODEL, support["clock_release_sha"], *clock_parent[0])
        write(serving.OBSTACLE_FORM_MODEL, support["parent_release_sha"], *form_parent[0])
        if version in (serving.OBSTACLE_SHIFT_MODEL, serving.OBSTACLE_COLLATERAL_MODEL):
            write(serving.OBSTACLE_SUPPORT_MODEL, support["release_sha"], *support_result[0])
        if version == serving.OBSTACLE_COLLATERAL_MODEL:
            write(serving.OBSTACLE_SHIFT_MODEL, shift["release_sha"], *shift_result[0])
    elif version == serving.OBSTACLE_FORM_MODEL:
        from . import stable_obstacle_form_release

        original, idm_parent, clock_parent = [], [], []
        values, proof = stable_obstacle_form_release.predict(
            ROOT, release, rows, day, cutoff,
            on_v1=lambda p, proof: original.append((p, proof)),
            on_v2=lambda p, proof: idm_parent.append((p, proof)),
            on_v3=lambda p, proof: clock_parent.append((p, proof)),
        )
        parent = serving.obstacle_clock_activation(ROOT, now=now)
        morning.require(
            len(original) == len(idm_parent) == len(clock_parent) == 1
            and release["base_release_sha"] == active["base_release_sha"]
            and release["parent_release_sha"] == active["obstacle_clock_release_sha"] == parent["release_sha"]
            and release["idm_release_sha"] == parent["obstacle_idm_release_sha"],
            "STABLE_OBSTACLE_FORM_PARENT_RELEASE_CHANGED",
        )
        write(serving.OBSTACLE_MODEL, release["base_release_sha"], *original[0])
        write(serving.OBSTACLE_IDM_MODEL, release["idm_release_sha"], *idm_parent[0])
        write(serving.OBSTACLE_CLOCK_MODEL, release["parent_release_sha"], *clock_parent[0])
    elif version == serving.OBSTACLE_CLOCK_MODEL:
        from . import stable_obstacle_clock_release

        original, idm_parent = [], []
        values, proof = stable_obstacle_clock_release.predict(
            ROOT, release, rows, day, cutoff,
            on_v1=lambda p, proof: original.append((p, proof)),
            on_v2=lambda p, proof: idm_parent.append((p, proof)),
        )
        morning.require(
            len(original) == len(idm_parent) == 1
            and release["base_release_sha"] == active["base_release_sha"]
            and release["parent_release_sha"] == active["obstacle_idm_release_sha"],
            "STABLE_OBSTACLE_CLOCK_PARENT_RELEASE_CHANGED",
        )
        write(serving.OBSTACLE_MODEL, release["base_release_sha"], *original[0])
        write(serving.OBSTACLE_IDM_MODEL, release["parent_release_sha"], *idm_parent[0])
    elif version == serving.OBSTACLE_IDM_MODEL:
        from . import stable_obstacle_idm_release

        original = []
        values, proof = stable_obstacle_idm_release.predict(
            ROOT, release, rows, day, cutoff, on_base=lambda p, proof: original.append((p, proof)),
        )
        morning.require(len(original) == 1 and release["base_release_sha"] == active["base_release_sha"],
                        "STABLE_OBSTACLE_IDM_PARENT_RELEASE_CHANGED")
        write(serving.OBSTACLE_MODEL, release["base_release_sha"], *original[0])
    else:
        from . import stable_obstacle_model

        values, proof = stable_obstacle_model.predict(ROOT, release, rows, day, cutoff)
    count = write(version, active["release_sha"], values, proof)
    return {"status": "STABLE_OBSTACLE_READY", "races_written": count, "model_version": version, **skips}


def _write_obstacle_forecast(day, rows, values, proof, version, release_sha, pending, posts, declared,
                              cutoff, members, clock):
    morning.require(
        isinstance(values, np.ndarray) and values.shape == (len(rows), len(serving.PROBABILITIES))
        and np.isfinite(values).all(),
        "STABLE_OBSTACLE_PROBABILITY_SHAPE_INVALID",
    )
    morning.require(
        isinstance(proof, dict) and isinstance(proof.get("recent_formal_sed"), list)
        and isinstance(proof.get("previous_runs_sha"), str) and common.SHA.fullmatch(proof["previous_runs_sha"]),
        "STABLE_OBSTACLE_INPUT_PROOF_INVALID",
    )
    input_fields = {
        "track_code": serving.OBSTACLE_TRACK_CODE,
        "predictor": {k: v for k, v in proof.items() if k not in {"recent_formal_sed", "previous_runs_sha"}},
    }
    return _write_forecasts(
        day, rows, values, version, release_sha, pending, posts, declared, cutoff,
        members, proof["recent_formal_sed"], proof["previous_runs_sha"], clock,
        dirt_cards=None, input_fields=input_fields,
    )


def _publish_flat(
    day, rows, posts, declared, members, cutoff, now, clock, *,
    stage_refined, runs, selected_override=None, annual=None,
):
    base = serving.artifact_root(ROOT)
    history_path = base / "release/manifest.json"
    history_release = _sealed(history_path, "release_sha")
    active = serving.active_release(ROOT, now=now)
    selected = selected_override or serving.release_for(ROOT, day, now=now)
    if selected and selected["model_version"] == serving.RACE_NET_MODEL:
        # v54 and everything below it are written first, so a failure here leaves them in place.
        from scripts.stable_race_net import bundle as race_net

        parent = serving.race_net_parent_for(ROOT, day, now=now)
        return race_net.publish_through(
            lambda: _publish_flat(
                day, rows, posts, declared, members, cutoff, now, clock,
                stage_refined=stage_refined, runs=runs, selected_override=parent,
            ),
            ROOT, selected, parent, day, rows, clock=clock,
        )
    if selected and selected["model_version"] == serving.OLD_MIX_MODEL:
        # v50 and everything below it are written first, so a failure here leaves them in place.
        from scripts.stable_old_mix import bundle as old_mix

        parent = serving.old_mix_parent_for(ROOT, day, now=now)
        return old_mix.publish_through(
            lambda: _publish_flat(
                day, rows, posts, declared, members, cutoff, now, clock,
                stage_refined=stage_refined, runs=runs, selected_override=parent,
            ),
            ROOT, selected, parent, day, clock=clock,
        )
    if selected and selected["model_version"] == serving.PEOPLE_MODEL:
        # v48 and everything below it are written first, so a failure here leaves them in place.
        from scripts.stable_people_stage import bundle as people_stage

        parent = serving.people_parent_for(ROOT, day, now=now)
        return people_stage.publish_through(
            lambda: _publish_flat(
                day, rows, posts, declared, members, cutoff, now, clock,
                stage_refined=stage_refined, runs=runs, selected_override=parent,
            ),
            ROOT, selected, parent, day, rows, clock=clock,
        )
    if selected and selected["model_version"] == serving.ABILITY_MODEL:
        # v44 and everything below it are written first, so a failure here leaves them in place.
        from scripts.stable_ability_stage import bundle as ability_stage

        parent = serving.ability_parent_for(ROOT, day, now=now)
        return ability_stage.publish_through(
            lambda: _publish_flat(
                day, rows, posts, declared, members, cutoff, now, clock,
                stage_refined=stage_refined, runs=runs, selected_override=parent,
            ),
            ROOT, selected, parent, day, rows, clock=clock,
        )
    if selected and selected["model_version"] == serving.RUN_YEARS_MODEL:
        # v42 and everything below it are written first, so a failure here leaves them in place.
        from scripts.stable_run_years import bundle as run_years

        parent = serving.run_years_parent_for(ROOT, day, now=now)
        return run_years.publish_through(
            lambda: _publish_flat(
                day, rows, posts, declared, members, cutoff, now, clock,
                stage_refined=stage_refined, runs=runs, selected_override=parent,
            ),
            ROOT, selected, parent, day, rows, clock=clock,
        )
    if selected and selected["model_version"] == serving.RUN_READING_MODEL:
        # v40 and everything below it are written first, so a failure here leaves them in place.
        from scripts.stable_run_reading import bundle as run_reading

        parent = serving.run_reading_parent_for(ROOT, day, now=now)
        return run_reading.publish_through(
            lambda: _publish_flat(
                day, rows, posts, declared, members, cutoff, now, clock,
                stage_refined=stage_refined, runs=runs, selected_override=parent,
            ),
            ROOT, selected, parent, day, rows, clock=clock,
        )
    if selected and selected["model_version"] == serving.RUN_POOL_MODEL:
        # v38 and everything below it are written first, so a failure here leaves them in place.
        from scripts.stable_run_pool import bundle as run_pool

        parent = serving.run_pool_parent_for(ROOT, day, now=now)
        return run_pool.publish_through(
            lambda: _publish_flat(
                day, rows, posts, declared, members, cutoff, now, clock,
                stage_refined=stage_refined, runs=runs, selected_override=parent,
            ),
            ROOT, selected, parent, day, rows, clock=clock,
        )
    if selected and selected["model_version"] == serving.CARRY_STAGE_MODEL:
        # v36 and everything below it are written first, so a failure of the carry leaves them in place.
        from scripts.stable_carry_stage import bundle as carry_stage

        parent = serving.carry_stage_parent_for(ROOT, day, now=now)
        return carry_stage.publish_through(
            lambda: _publish_flat(
                day, rows, posts, declared, members, cutoff, now, clock,
                stage_refined=stage_refined, runs=runs, selected_override=parent,
            ),
            ROOT, selected, parent, day, rows, clock=clock,
        )
    if selected and selected["model_version"] == serving.TEXT_STAGE_MODEL:
        # v35 and everything below it are written first, so a failure of the comments leaves them in place.
        from scripts.stable_text_stage import bundle as text_stage

        parent = serving.text_stage_parent_for(ROOT, day, now=now)
        return text_stage.publish_through(
            lambda: _publish_flat(
                day, rows, posts, declared, members, cutoff, now, clock,
                stage_refined=stage_refined, runs=runs, selected_override=parent,
            ),
            ROOT, selected, parent, day, clock=clock,
        )
    if selected and selected["model_version"] == serving.PLACE_STAGE_MODEL:
        # v34 and everything below it are written first, so a failure of the place stages leaves them in place.
        from scripts.stable_place_stage import bundle as place_stage

        parent = serving.place_stage_parent_for(ROOT, day, now=now)
        return place_stage.publish_through(
            lambda: _publish_flat(
                day, rows, posts, declared, members, cutoff, now, clock,
                stage_refined=stage_refined, runs=runs, selected_override=parent,
            ),
            ROOT, selected, parent, day, clock=clock,
        )
    if selected and selected["model_version"] == serving.OUTCOME_STAGE_MODEL:
        # v33 and everything below it are written first, so a failure of the stage leaves them in place.
        from scripts.stable_rollover2027 import stage_release

        parent = serving.outcome_stage_parent_for(ROOT, day, now=now)
        return stage_release.publish_through(
            lambda: _publish_flat(
                day, rows, posts, declared, members, cutoff, now, clock,
                stage_refined=stage_refined, runs=runs, selected_override=parent,
            ),
            ROOT, selected, parent, day, cutoff, clock=clock, kyi_member=members["KYI"],
        )
    if selected and selected["model_version"] == serving.FLAT_EXTENDED_MODEL:
        # The parent v16 is written first, so a failure of the extension leaves v16 in place.
        from scripts.stable_rollover221 import v24_extension

        stock = serving.turf_clock_profile_activation(ROOT, now=now)
        arguments = (day, rows, posts, declared, members, cutoff, now, clock)
        _publish_flat(*arguments, stage_refined=stage_refined, runs=runs, selected_override=stock)
        record, _ = v24_extension.load(
            ROOT, selected, stock, folder=serving.flat_extended_path(ROOT, day, "manifest").parent / "bundle",
        )
        return _publish_flat(*arguments, stage_refined=stage_refined, runs=runs,
                             selected_override=stock, annual=record)
    if selected and selected["model_version"] in (
        serving.FLAT_ANNUAL_MODEL, serving.FLAT_PEER_MODEL, serving.FLAT_CONNECTION_MODEL,
        serving.FLAT_CONNECTION_HISTORY_MODEL, serving.FLAT_UKC_AGE_MODEL,
        serving.FLAT_TURN_SPECIALIST_MODEL, serving.FLAT_EXPOSURE_SPECIALIST_MODEL,
        serving.TURF_ROLLING_MODEL, serving.DIRT_ROLLING_MODEL, serving.TURF_PODIUM_MODEL, serving.DIRT_PODIUM_MODEL, serving.DIRT_EXACT_MODEL,
    ):
        if selected["model_version"] in (serving.TURF_ROLLING_MODEL, serving.DIRT_ROLLING_MODEL, serving.TURF_PODIUM_MODEL, serving.DIRT_PODIUM_MODEL, serving.DIRT_EXACT_MODEL):
            return _publish_flat(
                day, rows, posts, declared, members, cutoff, now, clock,
                stage_refined=stage_refined, runs=runs,
                selected_override=serving.flat_parent_for(ROOT, day, now=now),
            )
        from . import stable_flat_annual_release

        stock = serving.turf_clock_profile_activation(ROOT, now=now)
        if selected["model_version"] == serving.FLAT_EXPOSURE_SPECIALIST_MODEL:
            from . import stable_flat_exposure_specialist_release

            parent = serving.flat_turn_specialist_activation(ROOT, now=now)
            bundle = stable_flat_exposure_specialist_release.load(ROOT, selected, parent, now=now)
        elif selected["model_version"] == serving.FLAT_TURN_SPECIALIST_MODEL:
            from . import stable_flat_turn_specialist_release

            parent = serving.flat_ukc_age_activation(ROOT, now=now)
            bundle = stable_flat_turn_specialist_release.load(ROOT, selected, parent, now=now)
        elif selected["model_version"] == serving.FLAT_UKC_AGE_MODEL:
            from . import stable_flat_ukc_age_release

            parent = serving.flat_connection_history_activation(ROOT, now=now)
            bundle = stable_flat_ukc_age_release.load(ROOT, selected, parent, now=now)
        elif selected["model_version"] == serving.FLAT_CONNECTION_HISTORY_MODEL:
            from . import stable_flat_connection_history_release

            parent = serving.flat_connection_activation(ROOT, now=now)
            previous_peer = serving.flat_peer_activation(ROOT, now=now)
            previous_annual = serving.flat_annual_activation(ROOT, now=now)
            bundle = stable_flat_connection_history_release.load(
                ROOT, selected, parent, previous_peer, previous_annual, stock,
            )
        elif selected["model_version"] == serving.FLAT_CONNECTION_MODEL:
            from . import stable_flat_connection_release

            parent = serving.flat_peer_activation(ROOT, now=now)
            previous_annual = serving.flat_annual_activation(ROOT, now=now)
            bundle = stable_flat_connection_release.load(ROOT, selected, parent, previous_annual, stock)
        elif selected["model_version"] == serving.FLAT_PEER_MODEL:
            from . import stable_flat_peer_release

            parent = serving.flat_annual_activation(ROOT, now=now)
            bundle = stable_flat_peer_release.load(ROOT, selected, parent, stock)
        else:
            parent = stock
            bundle = stable_flat_annual_release.load(ROOT, selected, parent)
        arguments = (day, rows, posts, declared, members, cutoff, now, clock)
        candidate = _publish_flat(
            *arguments, stage_refined=stage_refined, runs=runs,
            selected_override=stock, annual=bundle,
        )
        _publish_flat(
            *arguments, stage_refined=stage_refined, runs=runs, selected_override=parent,
        )
        return candidate
    turf_clock_profile = selected if selected and selected["model_version"] == serving.TURF_CLOCK_PROFILE_MODEL else None
    turf_connection = selected if selected and selected["model_version"] == serving.TURF_CONNECTION_MODEL else None
    turf_amplified = selected if selected and selected["model_version"] == serving.TURF_MATCHUP_AMPLIFIED_MODEL else None
    recent_teacher = selected if selected and selected["model_version"] == serving.FLAT_RECENT_TEACHER_MODEL else None
    dirt_weight = selected if selected and selected["model_version"] == serving.DIRT_OPPONENT_WEIGHT_MODEL else None
    dirt_opponent = selected if selected and selected["model_version"] == serving.DIRT_OPPONENT_MODEL else None
    turf_clock = selected if selected and selected["model_version"] == serving.TURF_CLOCK_MODEL else None
    pace = selected if selected and selected["model_version"] == serving.DIRT_PACE_MODEL else None
    draw = selected if selected and selected["model_version"] == serving.DIRT_DRAW_MODEL else None
    identity = selected if selected and selected["model_version"] == serving.TURF_IDENTITY_MODEL else None
    season = selected if selected and selected["model_version"] == serving.SEASON_MODEL else None
    distance = selected if selected and selected["model_version"] == serving.DISTANCE_MODEL else None
    surface = selected if selected and selected["model_version"] == serving.SURFACE_MODEL else None
    turf = selected if selected and selected["model_version"] == serving.TURF_MODEL else None
    if turf_clock_profile is not None:
        turf_connection = serving.turf_connection_activation(ROOT, now=now)
    if turf_connection is not None:
        turf_amplified = serving.turf_matchup_amplified_activation(ROOT, now=now)
    if turf_amplified is not None:
        recent_teacher = serving.flat_recent_teacher_activation(ROOT, now=now)
    if recent_teacher is not None:
        dirt_weight = serving.dirt_opponent_weight_activation(ROOT, now=now)
    if dirt_weight is not None:
        dirt_opponent = serving.dirt_opponent_activation(ROOT, now=now)
    if dirt_opponent is not None:
        turf_clock = serving.turf_clock_activation(ROOT, now=now)
    if turf_clock is not None:
        pace = serving.dirt_pace_activation(ROOT, now=now)
    if pace is not None:
        draw = serving.dirt_draw_activation(ROOT, now=now)
    if draw is not None:
        identity = serving.turf_identity_activation(ROOT, now=now)
    if identity is not None:
        season = serving.season_activation(ROOT, now=now)
    if season is not None:
        distance = serving.distance_activation(ROOT, now=now)
    if distance is not None:
        surface = serving.surface_activation(ROOT, now=now)
    if surface is not None:
        turf = serving.turf_activation(ROOT, now=now)
    model_version = serving.REFINED_MODEL if stage_refined or active else serving.MODEL
    release_path = serving.refined_release_path(ROOT) if model_version == serving.REFINED_MODEL else history_path
    release = _sealed(release_path, "release_sha")
    morning.require(
        release["model"] == model_version
        and (model_version == serving.MODEL or release["history_release_sha"] == history_release["release_sha"])
        and (active is None or active["release_sha"] == release["release_sha"]),
        "STABLE_RELEASE_BINDING_INVALID",
    )
    morning.require(day.year >= release["model_year"], "STABLE_MODEL_YEAR_OR_DATE_INVALID")
    targets = {model_version: release}
    if turf is not None:
        targets[serving.TURF_MODEL] = turf
    if surface is not None:
        targets[serving.SURFACE_MODEL] = surface
    if distance is not None:
        targets[serving.DISTANCE_MODEL] = distance
    if season is not None:
        targets[serving.SEASON_MODEL] = season
    if identity is not None:
        targets[serving.TURF_IDENTITY_MODEL] = identity
    if draw is not None:
        targets[serving.DIRT_DRAW_MODEL] = draw
    if pace is not None:
        targets[serving.DIRT_PACE_MODEL] = pace
    if turf_clock is not None:
        targets[serving.TURF_CLOCK_MODEL] = turf_clock
    if dirt_opponent is not None:
        targets[serving.DIRT_OPPONENT_MODEL] = dirt_opponent
    if dirt_weight is not None:
        targets[serving.DIRT_OPPONENT_WEIGHT_MODEL] = dirt_weight
    if recent_teacher is not None:
        targets[serving.FLAT_RECENT_TEACHER_MODEL] = recent_teacher
    if turf_amplified is not None:
        targets[serving.TURF_MATCHUP_AMPLIFIED_MODEL] = turf_amplified
    if turf_connection is not None:
        targets[serving.TURF_CONNECTION_MODEL] = turf_connection
    if turf_clock_profile is not None:
        targets[serving.TURF_CLOCK_PROFILE_MODEL] = turf_clock_profile
    pending = {
        version: {
            race_id for race_id in rows.race_id.unique()
            if not serving.forecast_path(
                ROOT, day, race_id, model=annual["model"] if annual else version
            ).exists()
        }
        if annual is None or version == serving.TURF_CLOCK_PROFILE_MODEL else set()
        for version in targets
    }
    # Publish the original parent and the independently versioned turf correction.
    rolling = serving.turf_rolling_for(ROOT, day, now=now) if annual is not None else None
    child_pending = set()
    dirt_pending = set()
    podium_pending = set()
    dirt_podium_pending = set()
    exact_pending = set()
    if rolling is not None and rolling["parent_model"] == annual["model"]:
        morning.require(rolling["parent_release_sha"] == annual["release_sha"],
                        "STABLE_TURF_ROLLING_PARENT_CHANGED")
        child_pending = {
            rid for rid in rows.race_id.unique()
            if not serving.forecast_path(ROOT, day, rid, model=serving.TURF_ROLLING_MODEL).exists()
        }
        retention = serving.dirt_rolling_for(ROOT, day, now=now)
        if retention is not None:
            morning.require(retention["parent_release_sha"] == rolling["release_sha"],
                            "STABLE_DIRT_ROLLING_PARENT_CHANGED")
            dirt_pending = {
                rid for rid in rows.race_id.unique()
                if not serving.forecast_path(ROOT, day, rid, model=serving.DIRT_ROLLING_MODEL).exists()
            }
            podium = serving.turf_podium_for(ROOT, day, now=now)
            if podium is not None:
                morning.require(podium["parent_release_sha"] == retention["release_sha"],
                                "STABLE_TURF_PODIUM_PARENT_CHANGED")
                podium_pending = {
                    rid for rid in rows.race_id.unique()
                    if not serving.forecast_path(ROOT, day, rid, model=serving.TURF_PODIUM_MODEL).exists()
                }
                dirt_podium = serving.dirt_podium_for(ROOT, day, now=now)
                if dirt_podium is not None:
                    morning.require(dirt_podium["parent_release_sha"] == podium["release_sha"],
                                    "STABLE_DIRT_PODIUM_PARENT_CHANGED")
                    dirt_podium_pending = {
                        rid for rid in rows.race_id.unique()
                        if not serving.forecast_path(ROOT, day, rid, model=serving.DIRT_PODIUM_MODEL).exists()
                    }
                    exact = serving.dirt_exact_for(ROOT, day, now=now)
                    if exact is not None:
                        morning.require(exact["parent_release_sha"] == dirt_podium["release_sha"],
                                        "STABLE_DIRT_EXACT_PARENT_CHANGED")
                        exact_pending = {
                            rid for rid in rows.race_id.unique()
                            if not serving.forecast_path(ROOT, day, rid, model=serving.DIRT_EXACT_MODEL).exists()
                        }
        pending[serving.TURF_CLOCK_PROFILE_MODEL].update(
            child_pending | dirt_pending | podium_pending | dirt_podium_pending | exact_pending
        )
    shadow_jobs, shadow_pending, shadow_status = [], set(), {}
    if distance is not None and annual is None:
        for name, projection_size in (("dirt_season_shadow", 3), ("dirt_residual_shadow", 6)):
            try:
                shadow = import_module(f".stable_{name}", package=__package__)
                plan, races = shadow.pending(distance, day, rows)
                if races:
                    shadow_jobs.append((name, shadow, plan, races, projection_size))
                    shadow_pending.update(races)
            except Exception as error:
                shadow_status[name] = {"status": f"{name.upper()}_UNAVAILABLE", "reason": common.safe_reason(error)}
    pending_races = set().union(*pending.values())
    if annual is not None:  # v33 is there but a stage above it is not: the rows are needed again
        from scripts.stable_race_net import bundle as race_net

        pending_races.update(set(rows.race_id.unique()) & race_net.waiting(ROOT, day, clock()).keys())
    pending_races.update(shadow_pending)
    if not pending_races:
        return {"status": "STABLE_NO_PENDING_RACES", "races_written": 0,
                **shadow_status}
    rows = rows.loc[rows.race_id.isin(pending_races)].reset_index(drop=True)
    for name in ("model-inputs.json", "model.txt"):
        morning.require(common.file_sha(release_path.parent / name) == release["files"][name],
                        "STABLE_MODEL_BYTES_CHANGED")
    spec = common.read(release_path.parent / "model-inputs.json")
    model = lgb.Booster(model_file=str(release_path.parent / "model.txt"))
    morning.require(
        spec["categorical"] == rank.CATEGORICAL and model.feature_name() == spec["numeric"] + rank.CATEGORICAL
        and ("temperatures" in spec) == (model_version == serving.REFINED_MODEL),
        "STABLE_MODEL_FEATURES_INVALID",
    )
    rows, history, previous_sha, form = _history_with_form(history_release, history_path, rows, day, cutoff)
    recent_formal = history
    if any(ref.get("history_role") for ref in history):
        recent_formal = [ref for ref in history if not ref.get("history_role")]
    sizes = odds.sizes_from_ids(rows.race_id.to_numpy())
    morning.require(np.array_equal(rows.field_size.to_numpy(), np.repeat(sizes, sizes)),
                    "STABLE_FIELD_INCOMPLETE")
    out = _predict(rows, spec, model, sizes)
    if annual is not None:
        extra = {}
        if annual["model"] in (serving.FLAT_TURN_SPECIALIST_MODEL, serving.FLAT_EXPOSURE_SPECIALIST_MODEL):
            if annual["model"] == serving.FLAT_EXPOSURE_SPECIALIST_MODEL:
                from . import stable_flat_exposure_specialist_release as foundation
            else:
                from . import stable_flat_turn_specialist_release as foundation

            extra.update(
                ukc_member=members["UKC"], bac_member=members["BAC"], form_archive_sha=history_release["release_sha"],
            )
        elif annual["model"] == serving.FLAT_UKC_AGE_MODEL:
            from . import stable_flat_ukc_age_release as foundation

            extra["ukc_member"] = members["UKC"]
        elif annual["model"] == serving.FLAT_CONNECTION_HISTORY_MODEL:
            from . import stable_flat_connection_history_release as foundation
        elif annual["model"] == serving.FLAT_CONNECTION_MODEL:
            from . import stable_flat_connection_release as foundation
        elif annual["model"] == serving.FLAT_PEER_MODEL:
            from . import stable_flat_peer_release as foundation
        elif annual["model"] == serving.FLAT_EXTENDED_MODEL:
            from functools import partial
            from types import SimpleNamespace

            from scripts.stable_rollover221 import v24_extension

            foundation = SimpleNamespace(predict=partial(
                v24_extension.predict,
                folder=serving.flat_extended_path(ROOT, day, "manifest").parent / "bundle",
            ))
            extra.update(  # also read by v33 below, which takes no folder
                ukc_member=members["UKC"], bac_member=members["BAC"], form_archive_sha=history_release["release_sha"],
            )
        else:
            from . import stable_flat_annual_release as foundation

        out, annual_proof = foundation.predict(
            ROOT, annual, day, cutoff, rows, form, out, history_receipts=history, **extra,
        )
    written = {}
    turf_out = surface_out = distance_out = season_out = identity_out = draw_out = pace_out = turf_clock_out = None
    dirt_opponent_out = dirt_weight_out = recent_teacher_out = turf_amplified_out = None
    turf_connection_out = turf_clock_profile_out = None
    draw_fallback, pace_fallback = {}, {}
    turf_clock_fallback, turf_clock_proof = {}, {}
    dirt_opponent_fallback, dirt_opponent_proof = {}, {}
    dirt_weight_fallback, dirt_weight_proof = {}, {}
    recent_teacher_fallback, recent_teacher_proof = {}, {}
    turf_amplified_fallback, turf_amplified_proof = {}, {}
    turf_connection_fallback, turf_connection_proof = {}, {}
    turf_clock_profile_fallback, turf_clock_profile_proof = {}, {}
    dirt_cards = None
    shadow_projection = []
    need_turf_clock_profile = bool(pending.get(serving.TURF_CLOCK_PROFILE_MODEL))
    need_turf_connection = bool(pending.get(serving.TURF_CONNECTION_MODEL)) or need_turf_clock_profile
    need_turf_amplified = bool(pending.get(serving.TURF_MATCHUP_AMPLIFIED_MODEL)) or need_turf_connection
    need_recent_teacher = bool(pending.get(serving.FLAT_RECENT_TEACHER_MODEL)) or need_turf_amplified
    need_dirt_weight = bool(pending.get(serving.DIRT_OPPONENT_WEIGHT_MODEL)) or need_recent_teacher
    need_dirt_opponent = bool(pending.get(serving.DIRT_OPPONENT_MODEL) or need_dirt_weight)
    need_turf_clock = bool(pending.get(serving.TURF_CLOCK_MODEL) or need_dirt_opponent)
    need_pace = bool(pending.get(serving.DIRT_PACE_MODEL) or need_turf_clock)
    need_draw = bool(pending.get(serving.DIRT_DRAW_MODEL) or need_pace)
    need_identity = bool(pending.get(serving.TURF_IDENTITY_MODEL) or need_draw)
    need_season = bool(pending.get(serving.SEASON_MODEL) or need_identity)
    need_distance = bool(pending.get(serving.DISTANCE_MODEL) or shadow_pending or need_season)
    need_surface = bool(pending.get(serving.SURFACE_MODEL)) or need_distance
    need_turf = bool(pending.get(serving.TURF_MODEL)) or need_surface
    for version, target in targets.items():
        if version == serving.TURF_MODEL and need_turf:
            from . import stable_turf_release

            turf_out = stable_turf_release.mix(ROOT, turf, release, spec, rows, sizes, out)
        if version == serving.SURFACE_MODEL and need_surface:
            from . import stable_dirt_release

            morning.require(runs is not None, "STABLE_DIRT_COLLECTION_ROOT_REQUIRED")
            surface_out, dirt_cards = stable_dirt_release.mix(
                ROOT, surface, turf, release, spec, rows, form, sizes, turf_out, day, runs,
                on_projection=shadow_projection.append if shadow_pending or need_season else None,
            )
        if version == serving.DISTANCE_MODEL and need_distance:
            from . import stable_dirt_distance_release

            distance_out = stable_dirt_distance_release.mix(
                ROOT, distance, surface, rows, sizes, out, surface_out,
            )
        if version == serving.SEASON_MODEL and need_season:
            from . import stable_dirt_season_release

            projection = shadow_projection[0] if shadow_projection else None
            season_out = stable_dirt_season_release.mix(
                ROOT, season, distance, rows, sizes, out, distance_out, projection,
            )
        if version == serving.TURF_IDENTITY_MODEL and need_identity:
            from . import stable_turf_identity_release

            identity_out = stable_turf_identity_release.mix(
                ROOT, identity, season, spec, rows, sizes, out, season_out,
            )
        if version == serving.DIRT_DRAW_MODEL and need_draw:
            from . import stable_dirt_draw_release

            draw_out = stable_dirt_draw_release.mix(
                ROOT, draw, identity, rows, sizes, identity_out, on_fallback=draw_fallback.update,
            )
        if version == serving.DIRT_PACE_MODEL and need_pace:
            from . import stable_dirt_pace_release

            pace_out = stable_dirt_pace_release.mix(
                ROOT, pace, draw, rows, sizes, draw_out, on_fallback=pace_fallback.update,
            )
        if version == serving.TURF_CLOCK_MODEL and need_turf_clock:
            from . import stable_turf_clock_release

            turf_clock_out = stable_turf_clock_release.mix(
                ROOT, turf_clock, pace, rows, sizes, pace_out, day, cutoff,
                form=form, on_fallback=turf_clock_fallback.update, on_proof=turf_clock_proof.update,
            )
        if version == serving.DIRT_OPPONENT_MODEL and need_dirt_opponent:
            from . import stable_dirt_opponent_release

            dirt_opponent_out = stable_dirt_opponent_release.mix(
                ROOT, dirt_opponent, turf_clock, rows, sizes, turf_clock_out, day, cutoff,
                form=form, on_fallback=dirt_opponent_fallback.update, on_proof=dirt_opponent_proof.update,
            )
        if version == serving.DIRT_OPPONENT_WEIGHT_MODEL and need_dirt_weight:
            from . import stable_dirt_opponent_weight_release

            dirt_weight_out = stable_dirt_opponent_weight_release.mix(
                ROOT, dirt_weight, dirt_opponent, rows, sizes, turf_clock_out, dirt_opponent_out,
                parent_fallback=dirt_opponent_fallback, on_fallback=dirt_weight_fallback.update,
                on_proof=dirt_weight_proof.update,
            )
        if version == serving.FLAT_RECENT_TEACHER_MODEL and need_recent_teacher:
            from . import stable_recent_teacher_flat_release

            recent_teacher_out = stable_recent_teacher_flat_release.mix(
                ROOT, recent_teacher, dirt_weight, rows, sizes, dirt_weight_out, day, cutoff,
                form=form, history_receipts=recent_formal,
                parent_fallback={**draw_fallback, **pace_fallback, **turf_clock_fallback,
                                            **dirt_opponent_fallback, **dirt_weight_fallback},
                on_fallback=recent_teacher_fallback.update, on_proof=recent_teacher_proof.update,
            )
        if version == serving.TURF_MATCHUP_AMPLIFIED_MODEL and need_turf_amplified:
            from . import stable_turf_matchup_amplified_release

            turf_amplified_out = stable_turf_matchup_amplified_release.mix(
                ROOT, turf_amplified, recent_teacher, dirt_weight, rows, sizes, recent_teacher_out, dirt_weight_out,
                parent_fallback={**draw_fallback, **pace_fallback, **turf_clock_fallback,
                                 **dirt_opponent_fallback, **dirt_weight_fallback, **recent_teacher_fallback},
                on_fallback=turf_amplified_fallback.update, on_proof=turf_amplified_proof.update,
            )
        if version == serving.TURF_CONNECTION_MODEL and need_turf_connection:
            from . import stable_turf_connection_release

            turf_connection_out = stable_turf_connection_release.mix(
                ROOT, turf_connection, turf_amplified, rows, sizes, turf_amplified_out,
                parent_fallback={**draw_fallback, **pace_fallback, **turf_clock_fallback,
                                 **dirt_opponent_fallback, **dirt_weight_fallback, **recent_teacher_fallback,
                                 **turf_amplified_fallback},
                on_fallback=turf_connection_fallback.update, on_proof=turf_connection_proof.update,
            )
        if version == serving.TURF_CLOCK_PROFILE_MODEL and need_turf_clock_profile:
            from . import stable_turf_clock_profile_release

            turf_clock_profile_out = stable_turf_clock_profile_release.mix(
                ROOT, turf_clock_profile, turf_connection, rows, sizes, turf_connection_out, day, cutoff,
                form=form, history_receipts=recent_formal,
                parent_fallback={**draw_fallback, **pace_fallback, **turf_clock_fallback,
                                 **dirt_opponent_fallback, **dirt_weight_fallback, **recent_teacher_fallback,
                                 **turf_amplified_fallback, **turf_connection_fallback},
                on_fallback=turf_clock_profile_fallback.update, on_proof=turf_clock_profile_proof.update,
            )
        if pending[version]:
            probabilities = {
                serving.TURF_MODEL: turf_out,
                serving.SURFACE_MODEL: surface_out,
                serving.DISTANCE_MODEL: distance_out,
                serving.SEASON_MODEL: season_out,
                serving.TURF_IDENTITY_MODEL: identity_out,
                serving.DIRT_DRAW_MODEL: draw_out,
                serving.DIRT_PACE_MODEL: pace_out,
                serving.TURF_CLOCK_MODEL: turf_clock_out,
                serving.DIRT_OPPONENT_MODEL: dirt_opponent_out,
                serving.DIRT_OPPONENT_WEIGHT_MODEL: dirt_weight_out,
                serving.FLAT_RECENT_TEACHER_MODEL: recent_teacher_out,
                serving.TURF_MATCHUP_AMPLIFIED_MODEL: turf_amplified_out,
                serving.TURF_CONNECTION_MODEL: turf_connection_out,
                serving.TURF_CLOCK_PROFILE_MODEL: turf_clock_profile_out,
            }.get(version, out)
            input_fields = None
            if version == serving.DIRT_DRAW_MODEL:
                input_fields = {"parent_release_sha": identity["release_sha"], "draw_fallback": draw_fallback}
            elif version == serving.DIRT_PACE_MODEL:
                input_fields = {"parent_release_sha": draw["release_sha"], "draw_fallback": draw_fallback,
                                "pace_fallback": pace_fallback}
            elif version == serving.TURF_CLOCK_MODEL:
                input_fields = {"parent_release_sha": pace["release_sha"], "draw_fallback": draw_fallback,
                                "pace_fallback": pace_fallback, "turf_clock_fallback": turf_clock_fallback,
                                "turf_clock": turf_clock_proof}
            elif version == serving.DIRT_OPPONENT_MODEL:
                input_fields = {"parent_release_sha": turf_clock["release_sha"], "draw_fallback": draw_fallback,
                                "pace_fallback": pace_fallback, "turf_clock_fallback": turf_clock_fallback,
                                "turf_clock": turf_clock_proof, "dirt_opponent_fallback": dirt_opponent_fallback,
                                "dirt_opponent": dirt_opponent_proof}
            elif version == serving.DIRT_OPPONENT_WEIGHT_MODEL:
                input_fields = {"parent_release_sha": dirt_opponent["release_sha"], "draw_fallback": draw_fallback,
                                "pace_fallback": pace_fallback, "turf_clock_fallback": turf_clock_fallback,
                                "turf_clock": turf_clock_proof, "dirt_opponent_fallback": dirt_opponent_fallback,
                                "dirt_opponent": dirt_opponent_proof, "dirt_opponent_weight_fallback": dirt_weight_fallback,
                                "dirt_opponent_weight": dirt_weight_proof}
            elif version in (serving.FLAT_RECENT_TEACHER_MODEL, serving.TURF_MATCHUP_AMPLIFIED_MODEL,
                             serving.TURF_CONNECTION_MODEL, serving.TURF_CLOCK_PROFILE_MODEL):
                input_fields = {"parent_release_sha": dirt_weight["release_sha"],
                                "draw_fallback": draw_fallback, "pace_fallback": pace_fallback,
                                "turf_clock_fallback": turf_clock_fallback, "turf_clock": turf_clock_proof,
                                "dirt_opponent_fallback": dirt_opponent_fallback, "dirt_opponent": dirt_opponent_proof,
                                "dirt_opponent_weight_fallback": dirt_weight_fallback,
                                "dirt_opponent_weight": dirt_weight_proof, "recent_teacher_fallback": recent_teacher_fallback,
                                "recent_teacher": recent_teacher_proof}
                if version in (serving.TURF_MATCHUP_AMPLIFIED_MODEL, serving.TURF_CONNECTION_MODEL,
                               serving.TURF_CLOCK_PROFILE_MODEL):
                    input_fields.update({
                        "parent_release_sha": recent_teacher["release_sha"],
                        "grandparent_release_sha": dirt_weight["release_sha"],
                        "turf_amplified_fallback": turf_amplified_fallback,
                        "turf_amplified": turf_amplified_proof,
                    })
                if version in (serving.TURF_CONNECTION_MODEL, serving.TURF_CLOCK_PROFILE_MODEL):
                    input_fields.update({
                        "parent_release_sha": turf_amplified["release_sha"],
                        "ancestor_release_sha": recent_teacher["release_sha"],
                        "turf_connection_fallback": turf_connection_fallback,
                        "turf_connection": turf_connection_proof,
                    })
                if version == serving.TURF_CLOCK_PROFILE_MODEL:
                    input_fields.update({
                        "parent_release_sha": turf_connection["release_sha"],
                        "turf_clock_profile_fallback": turf_clock_profile_fallback,
                        "turf_clock_profile": turf_clock_profile_proof,
                    })
            output_version = version
            output_release_sha = target["release_sha"]
            if annual is not None:
                output_version = annual["model"]
                output_release_sha = annual["release_sha"]
                input_fields = {
                    **input_fields,
                    "annual_foundation": annual_proof,
                    "parent_release_sha": annual["parent_release_sha"],
                }
                if output_version in (
                    serving.FLAT_PEER_MODEL, serving.FLAT_CONNECTION_MODEL,
                    serving.FLAT_CONNECTION_HISTORY_MODEL, serving.FLAT_UKC_AGE_MODEL,
                    serving.FLAT_TURN_SPECIALIST_MODEL, serving.FLAT_EXPOSURE_SPECIALIST_MODEL,
                ):
                    input_fields["correction_graph_release_sha"] = target["release_sha"]
            to_write = pending[version]
            if child_pending or dirt_pending or podium_pending or dirt_podium_pending or exact_pending:
                to_write = {rid for rid in to_write
                            if not serving.forecast_path(ROOT, day, rid, model=output_version).exists()}
            written[output_version] = 0 if not to_write else _write_forecasts(
                day, rows, probabilities, output_version, output_release_sha, to_write,
                posts, declared, cutoff, members, history, previous_sha, clock,
                dirt_cards=dirt_cards if version in (serving.SURFACE_MODEL, serving.DISTANCE_MODEL,
                    serving.SEASON_MODEL, serving.TURF_IDENTITY_MODEL, serving.DIRT_DRAW_MODEL,
                    serving.DIRT_PACE_MODEL, serving.TURF_CLOCK_MODEL, serving.DIRT_OPPONENT_MODEL,
                    serving.DIRT_OPPONENT_WEIGHT_MODEL, serving.FLAT_RECENT_TEACHER_MODEL,
                    serving.TURF_MATCHUP_AMPLIFIED_MODEL, serving.TURF_CONNECTION_MODEL,
                    serving.TURF_CLOCK_PROFILE_MODEL) else None,
                input_fields=input_fields,
            )
            if child_pending or dirt_pending or podium_pending or dirt_podium_pending or exact_pending:
                from scripts.turf_rolling import runtime
                revised, proof = runtime.correct(
                    ROOT, rolling, annual, rows, sizes, day, cutoff, form, recent_formal,
                    pace_out, probabilities,
                )
                written[serving.TURF_ROLLING_MODEL] = 0 if not child_pending else _write_forecasts(
                    day, rows, revised, serving.TURF_ROLLING_MODEL, rolling["release_sha"],
                    child_pending, posts, declared, cutoff, members, history, previous_sha, clock,
                    dirt_cards=dirt_cards, input_fields={
                        "parent_release_sha": output_release_sha, "parent_inputs": input_fields,
                        "turf_rolling": proof,
                    },
                )
                if dirt_pending or podium_pending or dirt_podium_pending or exact_pending:
                    from scripts.dirt_rolling import runtime as dirt_runtime

                    final, dirt_proof = dirt_runtime.correct(
                        ROOT, retention, rolling, rows, sizes, day, cutoff, form, recent_formal,
                        out, identity_out, revised,
                        (identity, draw, pace, turf_clock, dirt_opponent, dirt_weight, recent_teacher),
                    )
                    written[serving.DIRT_ROLLING_MODEL] = 0 if not dirt_pending else _write_forecasts(
                        day, rows, final, serving.DIRT_ROLLING_MODEL, retention["release_sha"],
                        dirt_pending, posts, declared, cutoff, members, history, previous_sha, clock,
                        dirt_cards=dirt_cards, input_fields={
                            "parent_release_sha": rolling["release_sha"], "parent_inputs": input_fields,
                            "turf_rolling": proof, "dirt_rolling": dirt_proof,
                        },
                    )
                    if podium_pending or dirt_podium_pending or exact_pending:
                        from scripts.turf_podium import runtime as podium_runtime

                        adjusted, podium_proof = podium_runtime.correct(
                            ROOT, podium, retention, rows, day, cutoff, form, recent_formal, final, proof,
                        )
                        written[serving.TURF_PODIUM_MODEL] = 0 if not podium_pending else _write_forecasts(
                            day, rows, adjusted, serving.TURF_PODIUM_MODEL, podium["release_sha"],
                            podium_pending, posts, declared, cutoff, members, history, previous_sha, clock,
                            dirt_cards=dirt_cards, input_fields={
                                "parent_release_sha": retention["release_sha"], "parent_inputs": input_fields,
                                "turf_rolling": proof, "dirt_rolling": dirt_proof, "turf_podium": podium_proof,
                            },
                        )
                        if dirt_podium_pending or exact_pending:
                            from scripts.dirt_podium import runtime as dirt_podium_runtime

                            result, dirt_podium_proof = dirt_podium_runtime.correct(
                                ROOT, dirt_podium, podium, rows, day, cutoff, form, recent_formal, adjusted, dirt_proof,
                            )
                            written[serving.DIRT_PODIUM_MODEL] = 0 if not dirt_podium_pending else _write_forecasts(
                                day, rows, result, serving.DIRT_PODIUM_MODEL, dirt_podium["release_sha"],
                                dirt_podium_pending, posts, declared, cutoff, members, history, previous_sha, clock,
                                dirt_cards=dirt_cards, input_fields={
                                    "parent_release_sha": podium["release_sha"], "parent_inputs": input_fields,
                                    "turf_rolling": proof, "dirt_rolling": dirt_proof,
                                    "turf_podium": podium_proof, "dirt_podium": dirt_podium_proof,
                                },
                            )
                            if exact_pending:
                                from scripts.dirt_exact import runtime as exact_runtime

                                corrected, exact_proof = exact_runtime.correct(
                                    ROOT, exact, dirt_podium, rows, day, cutoff, form, history, extra,
                                    adjusted, result, dirt_podium_proof,
                                )
                                written[serving.DIRT_EXACT_MODEL] = _write_forecasts(
                                    day, rows, corrected, serving.DIRT_EXACT_MODEL, exact["release_sha"],
                                    exact_pending, posts, declared, cutoff, members, history, previous_sha, clock,
                                    dirt_cards=dirt_cards, input_fields={
                                        "parent_release_sha": dirt_podium["release_sha"], "parent_inputs": input_fields,
                                        "turf_rolling": proof, "dirt_rolling": dirt_proof,
                                        "turf_podium": podium_proof, "dirt_podium": dirt_podium_proof,
                                        "dirt_exact": exact_proof,
                                    },
                                )
    for name, shadow, plan, races, width in shadow_jobs:
        try:
            proof = _input_metadata(distance["release_sha"], cutoff, members, history, previous_sha, dirt_cards)
            shadow_status[name] = shadow.capture(
                plan, day, races, shadow_projection[0][:width], out, distance_out, rows, proof, clock=clock,
            )
        except Exception as error:
            shadow_status[name] = {"status": f"{name.upper()}_UNAVAILABLE", "reason": common.safe_reason(error)}
    primary = annual["model"] if annual else (
        selected["model_version"] if selected is not None else model_version
    )
    if child_pending:
        primary = serving.TURF_ROLLING_MODEL
    if dirt_pending:
        primary = serving.DIRT_ROLLING_MODEL
    if podium_pending:
        primary = serving.TURF_PODIUM_MODEL
    if dirt_podium_pending:
        primary = serving.DIRT_PODIUM_MODEL
    if exact_pending:
        primary = serving.DIRT_EXACT_MODEL
    return {"status": "STABLE_FORECAST_READY", "races_written": written.get(primary, 0),
            **shadow_status}


def _input_metadata(release_sha, cutoff, members, history, previous_sha, dirt_cards, *, input_fields=None):
    rank_recovery = [item for item in history if item.get("history_role")]
    return common.seal({
        "as_of": cutoff.isoformat(), "release_sha": release_sha,
        "morning": {kind: morning.reference(member) for kind, member in members.items()},
        "recent_formal_sed": [item for item in history if not item.get("history_role")],
        "previous_runs_sha": previous_sha,
        **({"recovered_prior_results": rank_recovery} if rank_recovery else {}),
        "target_market_prices_used": False,
        **({"recent_card_collections": dirt_cards} if dirt_cards is not None else {}),
        **(input_fields or {}),
    }, "input_sha")


def _write_forecasts(day, rows, out, model_version, release_sha, pending,
                     posts, declared, cutoff, members, history, previous_sha, clock, *, dirt_cards, input_fields=None):
    directory = serving.forecast_path(ROOT, day, min(pending), model=model_version).parent
    store = ArtifactStore(directory)
    predicted = rows[rank.KEYS].assign(**dict(zip(serving.PROBABILITIES, out.T, strict=True)))
    input_metadata = _input_metadata(release_sha, cutoff, members, history, previous_sha, dirt_cards,
                                     input_fields=input_fields)
    store.write_json(f"inputs/{input_metadata['input_sha']}.json", input_metadata)
    written = 0
    for race_id, field in predicted.loc[predicted.race_id.isin(pending)].groupby("race_id", sort=False):
        computed = clock()
        if computed >= posts[race_id]:
            continue
        size = len(field)
        place_depth = 3 if size >= 8 else None
        value = common.seal({
            "schema_version": serving.SCHEMA, "model_version": model_version,
            "release_sha": release_sha, "input_sha": input_metadata["input_sha"],
            "race_id": race_id, "race_date": day.isoformat(), "input_as_of": cutoff.isoformat(),
            "computed_at": computed.isoformat(), "post_at": posts[race_id].isoformat(),
            "place_depth": place_depth, "declared_count": declared[race_id],
            "horses": field[["horse_id", "horse_number", *serving.PROBABILITIES]].to_dict("records"),
            **({"track_code": serving.OBSTACLE_TRACK_CODE} if model_version in serving.OBSTACLE_MODELS else {}),
        }, "forecast_sha")
        serving.validate_forecast(value, day, race_id, now=computed)
        store.write_json(f"{race_id}.json", value)
        written += 1
    return written


def from_pipeline(settings, day, *, clock, stage_refined=False):
    directory = Path(settings["artifact_root"]) / day.isoformat() / "morning"
    state = _sealed(directory / "pipeline-state.json", "state_sha")
    source = Path(state["collection_path"])
    morning.require(source.parent.parent == directory and common.file_sha(source) == state["collection_file_sha"],
                    "STABLE_COLLECTION_NOT_PROVEN")
    with common.lock(serving.artifact_root(ROOT) / day.isoformat() / "publish.lock"):
        return publish(day, source.parent, clock=clock, stage_refined=stage_refined,
                       runs=Path(settings["artifact_root"]))


def activate_refined():
    base = serving.artifact_root(ROOT)
    with common.lock(base / "activation.lock"):
        release_path = serving.refined_release_path(ROOT)
        release = _sealed(release_path, "release_sha")
        now = dt.datetime.now(dt.UTC)
        active = serving.active_release(ROOT, now=now)
        if active is not None:
            morning.require(active["release_sha"] == release["release_sha"], "STABLE_ACTIVE_RELEASE_DIFFERS")
            return base / "active.json"
        return common.write(base / "active.json", common.seal({
            "model_version": serving.REFINED_MODEL, "release_sha": release["release_sha"],
            "activated_at": now.isoformat(),
        }, "active_sha"), immutable=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-release", action="store_true")
    parser.add_argument("--prepare-previous", action="store_true")
    parser.add_argument("--prepare-refined", action="store_true")
    parser.add_argument("--stage-refined", action="store_true")
    parser.add_argument("--activate-refined", action="store_true")
    parser.add_argument("--day", type=dt.date.fromisoformat)
    parser.add_argument("--settings", type=Path, default=ROOT / "config/jrdb-morning184.json")
    args = parser.parse_args()
    if args.prepare_release:
        print(prepare_release())
        print(prepare_previous())
    elif args.prepare_previous:
        print(prepare_previous())
    if args.prepare_refined:
        print(prepare_refined())
    if args.day:
        print(from_pipeline(_sealed(args.settings, "settings_sha"), args.day,
                            clock=lambda: dt.datetime.now(dt.UTC), stage_refined=args.stage_refined))
    if args.activate_refined:
        print(activate_refined())
    if not (args.prepare_release or args.prepare_previous or args.prepare_refined or args.day or args.activate_refined):
        parser.error("specify --day or --prepare-release")


if __name__ == "__main__":
    main()
