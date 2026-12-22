"""Accumulate verified 2026 morning winner inputs for the following season."""

import argparse
from contextlib import closing
import datetime as dt
from pathlib import Path
import re

import numpy as np
import pandas as pd

from horseracing_scrape.jra.fetch import _decode
from horseracing_scrape.jra.parse.results import parse_results_day
from scripts import jrdb_10am_winner_lifecycle as lifecycle
from scripts import jrdb_annual_calendar as annual_calendar
from scripts import jrdb_expected_payout_score as settlement
from scripts import jrdb_long_10am_settlement as historical_baseline
from scripts.jrdb_archive200 import candidates
from scripts.source_exclusive180 import history


C, live, winner = lifecycle.C, lifecycle.live, lifecycle.winner
OUT = lifecycle.ROOT / "annual" / "2027"
BASE_THROUGH = "2026-11-01"
CAPTURE_START = "2026-11-28"
KEYS = winner.KEYS
META = lifecycle.META
STARTED = {"finished", "stopped", "disqualified"}
FLAT = {"芝", "ダ", "ダート"}
VENUE_RESULT_HORSE_LINK = re.compile(r'(?<=href="/JRADB/accessU\.html\?CNAME=)pw01dud10(?=[0-9]{10}/[0-9A-Z]{2}")')


def official_surface(track_type, race_name):
    if any(word in (race_name or "") for word in ("障害", "ジャンプ")):
        return "障害"
    return track_type


def official_rows(config, days, directory):
    native_ref = {"path": config["history_raw_path"], "sha256": config["history_raw_file_sha"]}
    native = pd.read_parquet(winner.verified(native_ref), filters=[("race_date", ">", dt.datetime.fromisoformat(BASE_THROUGH))],
                             columns=[*KEYS, "race_date", "finish_order", "result_status", "track_type"])
    native["race_date"] = native.race_date.dt.strftime("%Y-%m-%d")
    coverage = {r["race_id"]: r for r in config["history_watermark"]["race_coverage"] if r["state"] == "published"}
    rows = {}
    for rid, field in native.loc[native.race_id.isin(coverage)].groupby("race_id"):
        proof = coverage[rid]
        if len(field) != proof["observed_entries"] or not field.race_date.eq(proof["day"]).all():
            continue
        rows[rid] = (field.loc[field.result_status.isin(STARTED)].copy(),
                     {"day": proof["day"], "native_history": native_ref, "official_result_sha": proof["result_raw_sha"]})

    roots = [C.ROOT / "artifacts/jra_archive", C.ROOT / "artifacts/source-exclusive180/history/capture-20261115-retry01",
             *sorted(directory.glob("official-results-*"))]
    archived, _ = history.inventory_saved_results(roots, days)
    for ref in archived:
        # JRA's historical venue page uses the 10 form of the same horse detail
        # link. Keep and pin the original bytes, then parse the same 10-digit ID.
        html = _decode(ref.path.read_bytes(), None)
        page = parse_results_day(VENUE_RESULT_HORSE_LINK.sub("pw01dud00", html), expected_date=ref.day)
        for block in page.races:
            proof = {"day": str(ref.day), "official_raw": winner.ref(ref.path), "official_origin_sha": ref.source_anchor_sha}
            if block.state == "cancelled":
                rows[block.race_id] = (pd.DataFrame(), {**proof, "cancelled": True})
                continue
            if block.state != "published":
                continue
            rid = block.race_id
            header = block.payload.race
            post = header.post_time.astimezone(live.JST).time().isoformat() if header.post_time else None
            field = pd.DataFrame([{"race_id": rid, "horse_id": horse.horse_id, "horse_number": horse.horse_number,
                                  "finish_order": horse.finish_order, "result_status": horse.result_status,
                                  "race_date": str(ref.day), "track_type": official_surface(header.track_type, header.race_name), "post_time": post}
                                 for horse in block.payload.rows])
            field = field.loc[field.result_status.isin(STARTED)]
            if field.horse_id.isna().any():
                # The history export already verified each JRA/JRDB registration
                # ID. A venue page without IDs can supplement its post time.
                if rid in rows:
                    known, prior_proof = rows[rid]
                    keys = ["horse_number", "result_status", "finish_order"]
                    a = known[keys].sort_values("horse_number").reset_index(drop=True)
                    b = field[keys].sort_values("horse_number").reset_index(drop=True)
                    if (len(a) == len(b) and a.horse_number.eq(b.horse_number).all() and a.result_status.eq(b.result_status).all()
                            and a.finish_order.fillna(-1).eq(b.finish_order.fillna(-1)).all()):
                        rows[rid] = (known.assign(post_time=post), {**prior_proof, **proof})
                else:
                    rows[rid] = (field, {**proof, "unverified_entrant_ids": True})
                continue
            normalized = field.assign(horse_id=field.horse_id.astype(str))
            if rid not in rows or len(normalized) == len(rows[rid][0]):
                rows[rid] = (normalized, proof)

    conflicting = set()
    for day in days:
        root = live.OUTPUT / str(day) / "automatic184"
        for marker in sorted(root.glob("results-*/settlement-receipt.committed.json")):
            commit = C.sealed(C.read(marker), "commit_sha")
            rid = commit["race_id"]
            if rid in conflicting:
                continue
            result = settlement.S._settlement(str(day), rid, marker.parent, marker.with_name("settlement-source.json"), marker,
                                               live.now_utc(), {})
            field = pd.DataFrame(result["labels"])
            source = C.read(marker.with_name("settlement-source.json"))
            header = next(body["race_header"] for body in source["official_receipts"] if body["kind"] == "results")
            field = field.loc[field.result_status.isin(STARTED)].assign(
                race_id=rid, race_date=str(day), track_type=official_surface(header["track_type"], header.get("race_name")),
                post_time=dt.datetime.fromisoformat(header["post_time"]).astimezone(live.JST).time().isoformat())
            proof = {"day": str(day), "official_commit": winner.ref(marker)}
            if rid in rows:
                known, _ = rows[rid]
                if len(known) == len(field):
                    a = known.set_index(KEYS).finish_order.sort_index()
                    b = field.set_index(KEYS).finish_order.sort_index()
                    if a.index.equals(b.index) and a.fillna(-1).eq(b.fillna(-1)).all():
                        rows[rid] = (field, proof)
                        continue
                rows.pop(rid)
                conflicting.add(rid)
                continue
            rows[rid] = (field, proof)
    return rows


def sed_rows(db, first, last):
    return pd.read_sql_query("""SELECT r.day AS race_date, r.race_id, r.horse_id, r.horse_number,
                          r.member_sha, r.odds10_win, r.odds10_place, r.post_time
                      FROM rows_SED r JOIN versions v ON v.kind='SED' AND v.day=r.day AND v.member_sha=r.member_sha
                      WHERE r.day BETWEEN ? AND ? AND v.rejected=0
                      ORDER BY r.day, r.race_id, r.member_sha, r.horse_number""", db, params=(first, last))


def historical_prices(raw, official):
    inputs, lineage, conflicts = [], {}, []
    for rid, versions in raw.groupby("race_id", sort=True):
        if rid not in official or official[rid][0].empty or official[rid][1].get("unverified_entrant_ids"):
            continue
        labels, proof = official[rid]
        matches = []
        for member, values in versions.groupby("member_sha", sort=True):
            if values.duplicated(KEYS).any():
                continue
            with_results = labels.drop(columns="post_time", errors="ignore").merge(
                values, on=[*KEYS, "race_date"], how="left", validate="one_to_one")
            valid = with_results.odds10_win.ge(1) & np.isfinite(with_results.odds10_win)
            if valid.all() and len(with_results) >= 2 and with_results.post_time.nunique() == 1:
                post = dt.time.fromisoformat(with_results.post_time.iloc[0])
                if dt.time(11, 30) <= post <= dt.time(18, 30) and with_results.finish_order.eq(1).sum() == 1:
                    matches.append((member, with_results))
        if not matches:
            continue
        member, field = matches[0]
        if any(not np.array_equal(field.odds10_win, other.odds10_win) for _, other in matches[1:]):
            conflicts.append(rid)
            continue
        if "track_type" not in field or not field.track_type.isin(FLAT).all():
            continue
        field = field.assign(odds=field.odds10_win, won=field.finish_order.eq(1), year=2026)
        inputs.append(field[[*META, "won", "post_time", "odds10_place"]])
        lineage[rid] = {**proof, "sed_member_sha": member, "price_source": "JRDB_SED_10AM"}
    return pd.concat(inputs, ignore_index=True) if inputs else pd.DataFrame(columns=[*META, "won", "post_time", "odds10_place"]), lineage, conflicts


def captured_decisions(days, official, manifest):
    from scripts.jrdb_10am_training_capture import read_input

    saved, refs, exclusions = [], {}, {}
    columns = [c for c in manifest["columns"] if c not in winner.DERIVED]
    for day in days:
        races = live.OUTPUT / str(day) / "automatic1000" / "races"
        for folder in sorted(races.glob("*")):
            capture_path = folder / "annual-training-input.json"
            if capture_path.is_file():
                path, key = capture_path, "training_receipt_sha"
            else:
                path, key = folder / "decision.json", "decision_sha"
                if not path.is_file():
                    continue
            record = C.sealed(C.read(path), key)
            rid = record["race_id"]
            if rid not in official or official[rid][0].empty or official[rid][1].get("unverified_entrant_ids") or "annual_training_input" not in record:
                continue
            frame = read_input(record, manifest)
            labels, proof = official[rid]
            field = frame.merge(labels[KEYS + ["finish_order"]], on=KEYS, validate="one_to_one", how="left", indicator=True)
            if len(field) != len(labels) or not field._merge.eq("both").all() or field.finish_order.eq(1).sum() != 1:
                matched = field.loc[field._merge.eq("both")]
                if len(matched) == len(labels) < len(field) and matched.finish_order.eq(1).sum() == 1:
                    exclusions[rid] = {**proof, "decision": winner.ref(path), "reason": "OFFICIAL_STARTERS_CHANGED_AFTER_CAPTURE"}
                continue
            saved.append(field.assign(won=field.finish_order.eq(1))[[*META, *columns, "won", "current"]])
            refs[rid] = {**proof, "decision": winner.ref(path),
                         "price_source": record["annual_training_input"]["price_source"]}
    return saved, refs, exclusions


def documented_capture_gaps(days):
    terminal = {"ODDS_LINK_UNAVAILABLE", "ODDS_WINDOW_ELAPSED", "EXACT_QUOTE_UNAVAILABLE", "MORNING_QUOTE_UNAVAILABLE", "OFFICIAL_COLLECTION_REFUSED",
                "PREDICTION_UNAVAILABLE", "NOT_CAPTURED"}
    gaps = {}
    for day in days:
        path = live.OUTPUT / str(day) / "automatic1000" / "status.json"
        if not path.is_file():
            continue
        job = C.sealed(C.read(path), "status_sha")
        C.require(job["day"] == str(day) and job["status"] in {"PUBLISHED", "NO_DECISIONS"}, "ANNUAL_CAPTURE_LOG_SCOPE_CHANGED")
        gaps.update({rid: {"reason": row["status"], "capture_status": winner.ref(path)}
                     for rid, row in job["race_results"].items() if row["status"] in terminal})
    return gaps


def check_replayed_field(replayed, official):
    check = replayed.merge(official[[*KEYS, "race_date", "odds", "won"]], on=[*KEYS, "race_date", "odds"],
                           how="outer", validate="one_to_one", suffixes=("", "_official"), indicator=True)
    selected = check.race_id.isin(replayed.race_id)
    mismatch = selected & (~check._merge.eq("both") | ~check.won.eq(check.won_official))
    failed = sorted(check.loc[mismatch, "race_id"].unique().tolist())
    return replayed.loc[~replayed.race_id.isin(failed)], failed


def recent_replays(directory, historical, capture_refs, manifest):
    rows, evidence, exclusions = [], {}, {}
    for path in sorted(directory.glob("historical-replay-*/replay.json")):
        proof = C.sealed(C.read(path), "replay_sha")
        day = proof["race_date"]
        matched = historical.loc[historical.race_date.eq(day)]
        if matched.empty:
            continue
        C.require(proof["status"] == "RESEARCH_REPLAY_COMPLETE" and proof["near_post_input_reads"] == 0
                  and proof["jra_official_10am_quote_claimed"] is False and proof["baseline_training_through"] < "2026-01-01"
                  and proof["base_exponent"] == manifest["baseline"]["base_calibration_exponent"], "ANNUAL_HISTORICAL_REPLAY_NOT_QUALIFIED")
        winner.verified(proof["implementation"])
        all_rows = pd.read_parquet(winner.verified(proof["training_rows"]))
        matrix = winner.matrix(all_rows.assign(p_raw=all_rows.current), all_rows, manifest["columns"])
        C.require(all_rows.race_date.eq(day).all() and len(all_rows) == proof["rows"]
                  and all_rows.race_id.nunique() == proof["races"] and winner.native_frame_sha(matrix) == proof["winner_matrix_sha"],
                  "ANNUAL_HISTORICAL_REPLAY_MATRIX_CHANGED")
        checked, rejected = check_replayed_field(all_rows.loc[~all_rows.race_id.isin(capture_refs)], matched)
        rows.append(checked)
        replay_ref = winner.ref(path)
        evidence[day] = {"replay": replay_ref, "rejected_official_field_or_winner": rejected}
        final_fields = set(matched[KEYS].itertuples(index=False, name=None))
        for withdrawn in proof.get("excluded_prerace_starters_missing_from_results", []):
            rid = withdrawn["race_id"]
            C.require(tuple(withdrawn[key] for key in KEYS) not in final_fields and rid not in set(all_rows.race_id),
                      "ANNUAL_REPLAY_WITHDRAWAL_FIELD_DIFFERS")
            if rid not in capture_refs:
                for source in proof["official_settlements"][rid].values():
                    winner.verified(source)
                exclusions[rid] = {"reason": "OFFICIAL_STARTERS_CHANGED_AFTER_CAPTURE", "replay": replay_ref}
    return rows, evidence, exclusions


def baseline_cutoffs(previous, added, replay_proof, captures):
    report = C.sealed(C.read(historical_baseline.REPORT), "report_sha")
    C.require(report["status"] == "COMPLETED" and report["selection_cohort"] == "strict before forecast year",
              "ANNUAL_BASELINE_TEMPORAL_PROOF_MISSING")
    stored = pd.read_parquet(winner.verified(report["paired_predictions"]), columns=[*META, "p_win_10am"],
                             filters=[("year", ">=", 2021)])
    pd.testing.assert_frame_equal(previous[[*META, "current"]].reset_index(drop=True),
                                  stored.rename(columns={"p_win_10am": "current"})[[*META, "current"]],
                                  check_dtype=False, check_exact=True)
    cutoffs = {}
    for year in range(2021, 2027):
        refs = report["annual_provenance"][str(year)]["refs"]
        term = f"{year - 1}-12-31"
        for item in refs["old112"]:
            C.require(C.read(winner.verified(item["schema"]))["training_cutoff"] <= term, "ANNUAL_BASELINE_CUTOFF_INVALID")
        # The frozen settlement audit verifies each held-out recipe and its
        # component cutoff, including the warm-up model registered by year.
        cutoffs[str(year)] = term
    if set(added.race_id) - captures.keys():
        C.require(replay_proof["baseline_training_through"] <= cutoffs["2026"], "ANNUAL_EARLY_BASELINE_CUTOFF_INVALID")
    return cutoffs, winner.ref(historical_baseline.REPORT)


def validate_update(directory, registration_path, manifest, current_model, training):
    """Compare a late-2026 update on held dates before fitting the full 2027 file."""
    from scripts.jrdb_10am_precision_search import report_quality

    train = training.loc[training.race_date.le(BASE_THROUGH)]
    held = training.loc[training.race_date.gt(BASE_THROUGH)].copy()
    C.require(not held.empty and train.race_date.max() < held.race_date.min(), "ANNUAL_VALIDATION_CHRONOLOGY_INVALID")
    updated = lifecycle.fit(train, manifest["columns"], year=2027)
    baseline = held[KEYS + ["odds"]].assign(p_raw=held.current)
    x = winner.matrix(baseline, held, manifest["columns"]).to_numpy(float)
    held["current"], _ = winner.adjust(baseline, current_model.booster.predict(x, raw_score=True, num_threads=1), manifest["strength"])
    held["candidate"], _ = winner.adjust(baseline, updated.predict(x, raw_score=True, num_threads=1), manifest["strength"])
    out = winner.ref(registration_path)
    result = report_quality(held, "candidate", {"interval": 0.95, "seed": 204, "samples": 20000})
    return C.write(directory / "late-2026-validation.json", C.seal({"input_registration": out,
                   "train_through": train.race_date.max(), "held_first": held.race_date.min(), "held_last": held.race_date.max(),
                   "held_days": int(held.race_date.nunique()), "scope": "Chronological proxy for the 2027 annual update",
                   "control_model": manifest["model"], "result": result}, "validation_sha"))


def annual_coverage(previous, official, added, schedule, field_exclusions, capture_gaps):
    frozen = {day: sorted(part.race_id.unique()) for day, part in previous.groupby("race_date")}
    calendar = schedule["venues_by_day"]
    C.require(set(frozen) == {day for day in calendar if day <= BASE_THROUGH}, "ANNUAL_FROZEN_CALENDAR_PREFIX_CHANGED")
    C.require(all({rid[4:6] for rid in races} == set(calendar[day]) for day, races in frozen.items()),
              "ANNUAL_FROZEN_VENUE_PREFIX_CHANGED")
    used = {day: set(part.race_id) for day, part in added.groupby("race_date")}
    by_day, historical_gaps, recorded_gaps = {}, {}, {}
    for day, venues in calendar.items():
        if day <= BASE_THROUGH:
            continue
        expected = {(venue, number) for venue in venues for number in range(1, 13)}
        known = {(rid[4:6], int(rid[-2:])): (rid, field, proof)
                 for rid, (field, proof) in official.items() if proof["day"] == day}
        C.require(set(known) <= expected, "ANNUAL_OFFICIAL_ROSTER_OUT_OF_SCOPE")
        missing, uncertain, eligible = sorted(expected - known.keys()), [], []
        accepted = used.get(day, set())
        for rid, field, proof in known.values():
            if rid in accepted:
                eligible.append(rid)
            elif rid in field_exclusions or proof.get("cancelled") or field.finish_order.eq(1).sum() != 1:
                continue
            elif field.track_type.isin({"障", "障害"}).all():
                continue
            elif field.track_type.isin(FLAT).all() and "post_time" in field and field.post_time.nunique() == 1:
                post = dt.time.fromisoformat(field.post_time.iat[0])
                if dt.time(11, 30) <= post <= dt.time(18, 30):
                    eligible.append(rid)
            else:
                uncertain.append(rid)
        missing_inputs = set(eligible) - accepted
        reviewed = missing_inputs & capture_gaps.keys()
        if reviewed:
            recorded_gaps[day] = {rid: capture_gaps[rid] for rid in sorted(reviewed)}
        by_day[day] = {"official_races_missing": [f"{v}/{n:02d}" for v, n in missing], "post_time_unknown_races": sorted(uncertain),
                       "eligible_input_missing": sorted(missing_inputs - reviewed)}
        if day < CAPTURE_START and any(by_day[day].values()):
            historical_gaps[day] = by_day[day]
    eligible_by_day = {**frozen, **{day: sorted(races) for day, races in used.items()}}
    excluded = {day: "Official race roster reconciled with no eligible 10:00 races."
                for day, gaps in by_day.items() if not any(gaps.values()) and day not in used}
    excluded.update({day: "Pre-capture historical archive lacks verified whole-field 10:00 inputs."
                     for day in historical_gaps if day not in used})
    excluded.update({day: "The recorded 10:00 run provided no usable quote and feature records."
                     for day in recorded_gaps if day not in used and not any(by_day[day].values())})
    complete = not any(any(gaps.values()) for day, gaps in by_day.items() if day >= CAPTURE_START)
    return {"release_gate": "COMPLETE" if complete else "INPUT_GAPS", "days": by_day,
            "pre_capture_archive_gaps": historical_gaps, "recorded_10am_capture_gaps": recorded_gaps, "capture_started": CAPTURE_START}, {
                "eligible_races_by_day": eligible_by_day, "excluded_days": excluded,
                "pre_capture_archive_gaps": historical_gaps, "recorded_10am_capture_gaps": recorded_gaps}


def run(directory=OUT, *, through):
    _, config, _ = C.load_settings(live.SETTINGS)
    active = live.load_release()
    current = winner.load(winner.verified(active["winner_adjustment"]["manifest"]), year=2026)
    manifest = current.manifest
    source = C.sealed(C.read(winner.verified(manifest["historical_registration"])), "registration_sha")
    training_calendar = C.sealed(C.read(directory / "training-calendar-2026.json"), "receipt_sha")
    annual_calendar.validate_official_calendar_receipt(training_calendar, raw_verify=annual_calendar.verify_original)
    known_dates = sorted(dt.date.fromisoformat(day) for day in training_calendar["venues_by_day"] if BASE_THROUGH < day <= str(through))
    assert known_dates
    known = official_rows(config, known_dates, directory)
    with closing(candidates.connect(C.ROOT / "artifacts/jrdb-candidates")) as db:
        db.execute("BEGIN")
        raw = sed_rows(db, str(known_dates[0]), str(through))
        raw_sources = pd.read_sql_query("""SELECT day, member_sha, source_id, variant, raw_sha, acquired_at, available_at
            FROM sources WHERE kind='SED' AND day BETWEEN ? AND ? ORDER BY day, member_sha, source_id""",
            db, params=(str(known_dates[0]), str(through)))
    matched, src, conflicts = historical_prices(raw, known)
    captured, capture_refs, field_exclusions = captured_decisions(known_dates, known, manifest)
    historical = matched.loc[matched.race_date.le("2026-11-08") & ~matched.race_id.isin(capture_refs)]
    if not historical.empty:
        from scripts.jrdb_annual_2026_early_replay import replay

        prices = historical[[*KEYS, "race_date", "odds", "post_time"]].rename(columns={"race_date": "day", "odds": "odds10_win"})
        past, early_proof = replay(prices, manifest["columns"])
        checked, rejected = check_replayed_field(past, historical)
        captured.append(checked)
        early_proof["rejected_official_field_or_winner"] = rejected
    else:
        early_proof = None
    replay_rows, recent_proof, replay_exclusions = recent_replays(
        directory, matched.loc[matched.race_date.gt("2026-11-08")], capture_refs, manifest)
    captured.extend(replay_rows)
    field_exclusions.update(replay_exclusions)
    columns = [c for c in manifest["columns"] if c not in winner.DERIVED]
    added = pd.concat(captured, ignore_index=True) if captured else pd.DataFrame(columns=[*META, *columns, "won", "current"])
    assert not added.duplicated(KEYS).any() and added.race_date.gt(BASE_THROUGH).all()
    if not added.empty:
        assert added.groupby("race_id").won.sum().eq(1).all()
        assert added.current.between(0, 1, inclusive="right").all()
    frozen = lifecycle.data_for_year(source, manifest["columns"], 2021, 2026)
    previous = frozen.loc[frozen.year.eq(2026)]
    training = pd.concat([frozen, added[frozen.columns]], ignore_index=True).sort_values(["year", "race_id", "horse_id"]).reset_index(drop=True)
    assert not training.duplicated(KEYS).any()
    receipts = {**{rid: src[rid] for rid in sorted(set(added.race_id) - capture_refs.keys())}, **capture_refs}
    coverage_review, coverage = annual_coverage(previous, known, added, training_calendar, field_exclusions,
                                               documented_capture_gaps(known_dates))
    final_day = training_calendar["last_meeting"]
    complete = coverage_review["release_gate"] == "COMPLETE" and str(through) >= final_day and added.race_date.eq(final_day).any()
    if complete:
        cutoffs, pin = baseline_cutoffs(frozen, added, early_proof, capture_refs)
        coverage.update(baseline_training_through_by_year=cutoffs, baseline_cutoff_evidence=pin)
    states = {}
    for day in known_dates:
        stamp = str(day)
        raw_day = raw.loc[raw.race_date.eq(stamp)]
        states[stamp] = {"sed_races": raw_day.race_id.nunique(), "sed_races_with_morning_win": raw_day.loc[raw_day.odds10_win.ge(1), "race_id"].nunique(),
                         "official_result_races": sum(not field.empty and proof["day"] == stamp for field, proof in known.values()),
                         "paired_sed_eligible_races": matched.loc[matched.race_date.eq(stamp), "race_id"].nunique(),
                         "appended_training_races": added.loc[added.race_date.eq(stamp), "race_id"].nunique()}
    version = directory / "input-revisions" / C.digest({"states": states, "receipts": receipts, "source": source["registration_sha"],
                                                       "coverage": coverage_review, "field_exclusions": field_exclusions,
                                                       "raw_members": raw_sources.astype(object).where(raw_sources.notna(), None).to_dict("records"),
                                                       "ledger": src, "early": early_proof, "recent": recent_proof,
                                                       "official": {rid: proof for rid, (_, proof) in known.items()}, "implementation": winner.ref(__file__)})
    objects = {"training": training, "sed-source-rows": raw, "sed-raw-sources": raw_sources, "matched-outcomes-and-odds": matched}
    for name, frame in objects.items():
        lifecycle.save_new_file(version / f"{name}.parquet", lambda stream: frame.to_parquet(stream, index=False))
    staged = winner.ref(version / "training.parquet")
    official_fields = [field for field, _ in known.values() if not field.empty]
    official_results = pd.concat(official_fields, ignore_index=True) if official_fields else pd.DataFrame(columns=[*KEYS, "race_date", "finish_order"])
    lifecycle.save_new_file(version / "official-results.parquet", lambda stream: official_results.to_parquet(stream, index=False))
    registration = C.seal({"sources": dict.fromkeys(("features", "labels", "incumbent"), staged),
                           "prior_registration": manifest["historical_registration"], "training_calendar": winner.ref(directory / "training-calendar-2026.json"),
                           "availability": states, "preparation_code": winner.ref(__file__), "training_lineage": receipts,
                           "matched_source_lineage": src, "historical_replay": early_proof, "recent_historical_replays": recent_proof,
                           "price_conflict_races": conflicts,
                           "coverage_review": coverage_review, "annual_coverage": {"2026": coverage} if complete else {},
                           "official_field_exclusions": field_exclusions,
                           "official_results": winner.ref(version / "official-results.parquet"),
                           "official_result_lineage": {rid: proof for rid, (_, proof) in known.items()},
                           "partial_sources": {name: winner.ref(version / f"{name}.parquet") for name in objects if name != "training"},
                           "year_2026_races": int(training.loc[training.year.eq(2026), "race_id"].nunique()),
                           "added_races": int(added.race_id.nunique()), "added_rows": len(added)}, "registration_sha")
    path = C.write(version / "input-registration.json", registration, immutable=True)
    C.write(directory / "latest-inputs.json", C.seal({"registration": winner.ref(path), "states": states,
             "added_races": registration["added_races"], "year_2026_races": registration["year_2026_races"]}, "latest_sha"))
    audit = Path(active["winner_adjustment"]["manifest"]["path"]).parent / "year-forward-replay.json"
    validation = validate_update(directory, path, manifest, current, training) if complete else None
    lifecycle.stage(2027, path, directory, manifest, training_calendar, config, audit)
    if validation:
        status = directory / "status.json"
        C.write(status, C.seal({**C.sealed(C.read(status), "status_sha"),
                                "late_2026_validation": winner.ref(validation)}, "status_sha"))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=dt.date.fromisoformat, default=live.now_utc().astimezone(live.JST).date() - dt.timedelta(days=1))
    args = parser.parse_args()
    C.require(dt.date(2026, 11, 7) <= args.through <= dt.date(2026, 12, 31) and args.through < live.now_utc().astimezone(live.JST).date(),
              "ANNUAL_PRIOR_FINISHED_DAYS_REQUIRED")
    with C.lock(OUT / "input-refresh.lock"):
        print(run(through=args.through), flush=True)


if __name__ == "__main__":
    main()
