"""Reconstruct 2026-11-22/23 morning research inputs from timestamped originals."""

import argparse
import datetime as dt
import hashlib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_eval import jrdb_production204 as release
from horseracing_live.source_exclusive180 import JRDB_COLUMNS, RAW_COLUMNS, NativeLiveProjection
from horseracing_scrape.jra.fetch import _decode
from horseracing_scrape.jra.parse.baba import parse_kaisai_info
from horseracing_scrape.jra.parse.changes import parse_changes
from horseracing_scrape.jra.parse.entries import parse_entries_day
from horseracing_training.source_exclusive180 import production
from scripts import jrdb_10am_winner_lifecycle as lifecycle
from scripts import jrdb_expected_payout_score as settlement
from scripts.jrdb_archive200 import candidate_layout, candidate_sources
from scripts.jrdb_clr_update195.canonical import going_evidence
from scripts.jrdb_production183.morning import validate_workout
from scripts.jrdb_production187.past import validate_past
from scripts.jrdb_production191.relative import validate_relative
from scripts.jrdb_production201 import features as sk
from scripts.jrdb_production204 import model as model204
from scripts.source_exclusive180 import manual, official, service


C, live, winner = lifecycle.C, lifecycle.live, lifecycle.winner
KEYS = winner.KEYS
OUT = lifecycle.ROOT / "annual" / "2027"
ARCHIVED = C.ROOT / "artifacts/jra_archive/www.jra.go.jp"
ACTIVATIONS = C.ROOT / "artifacts/source-exclusive180/deployment/config-archive"
SED_RECEIPTS = C.ROOT / "artifacts/jrdb-archive200/raw/receipts"


@dataclass(frozen=True)
class ReplaySource:
    day: dt.date
    entries: dict[str, str]
    changes: str
    going_weather: str
    activation_sha: str
    sed_receipt_sha: str
    sed_member_sha: str
    expected_sed_rows: int

    @property
    def cutoff(self):
        return live.nominal_time(self.day)


SOURCES = {
    "2026-11-22": ReplaySource(
        dt.date(2026, 11, 22),
        {"05": "95880d7520044c16/20261122T005302847101Z.html", "08": "79129a905b1e6f81/20261122T005104996391Z.html"},
        "37255c7412de717d/20261122T005312877014Z.html", "924871266fecb7e8/20261122T005323153219Z.html",
        "0236c9785a620e755198c849830f422d8e4bf0f8758a82ae5073c5583bc890d5",
        "24db6848bf1b52898a55df0c0f2258cc245196f3fa94e15e388b1529642e6ee1",
        "1d943b19073f141b9ae0a607353663cbad5ad6a7dd294e6cabbb18cbea2dbeb5", 334,
    ),
    "2026-11-23": ReplaySource(
        dt.date(2026, 11, 23),
        {"03": "ba0d9b9a38904133/20261123T005142931675Z.html", "05": "4ec3c8bfccd5a18f/20261123T005645850588Z.html"},
        "37255c7412de717d/20261123T005655835347Z.html", "924871266fecb7e8/20261123T005706093044Z.html",
        "1fd21fa40e945454ae7e9063483ffb5b6b1178d36e20f595d62c5d3a908eba74",
        "3fa2b406f96ecf635949c720a61b5869af8aa5de3908f5d648658212ed73e17c",
        "2f0a9e40371c1dfc7e322f53c24abae5391356a2355fd1b7be48d064273b05a1", 359,
    ),
}


def archived_pages(scope):
    bodies, evidence = {}, {}
    routes = {"entries" + venue: (suffix, "accessD.html") for venue, suffix in scope.entries.items()}
    routes.update(changes=(scope.changes, "accessI.html"), going_weather=(scope.going_weather, "accessJ.html"))
    for name, (suffix, route) in routes.items():
        path = C.regular(ARCHIVED / suffix)
        origin = C.regular(path.parent / "url.txt")
        url = urlsplit(origin.read_text().splitlines()[0])
        observed = dt.datetime.strptime(path.stem, "%Y%m%dT%H%M%S%fZ").replace(tzinfo=dt.UTC)
        C.require(url.scheme == "https" and url.hostname == "www.jra.go.jp" and url.path.endswith("/" + route)
                  and observed.astimezone(live.JST).date() == scope.day and observed <= scope.cutoff,
                  "LATE_2026_JRA_ARCHIVE_SCOPE_DIFFERS")
        bodies[name] = _decode(path.read_bytes(), None)
        evidence[name] = {"body": winner.ref(path), "origin": winner.ref(origin), "observed_at": observed.isoformat()}
    return bodies, evidence


def sed_prices(scope):
    path = SED_RECEIPTS / f"{scope.sed_receipt_sha}.json"
    root = path.parent.parent
    receipt = candidate_sources._raw_receipt(root, path)
    (member,) = candidate_sources._archive_contents(root, receipt, {"SED"})
    C.require(member.day == scope.day and member.kind == "SED", "LATE_2026_JRDB_SED_SCOPE_DIFFERS")
    C.require(hashlib.sha256(member.raw).hexdigest() == scope.sed_member_sha, "LATE_2026_JRDB_SED_VERSION_CHANGED")
    rows, rejected, outside, _ = candidate_layout.decode_member("SED", scope.day, member.raw)
    C.require(len(rows) == scope.expected_sed_rows and not rejected and not outside, "LATE_2026_JRDB_SED_FIELD_INCOMPLETE")
    frame = pd.DataFrame(rows, columns=["race_id", "horse_number", "horse_id", "line_number",
                                       *(f.name for f in candidate_layout.FIELDS["SED"])])[KEYS + ["odds10_win"]]
    C.require(not frame.duplicated(KEYS).any(), "NOV23_JRDB_SED_KEYS_AMBIGUOUS")
    return frame, {"receipt": winner.ref(path), "package": winner.ref(receipt["raw_path"]),
                   "member_sha": scope.sed_member_sha, "archive_observed_at": receipt["observed_at"],
                   "time_basis": "JRDB SED field designated 10:00, recovered retrospectively"}


def research_field(scope, runtime, bodies, evidence, prices):
    changes = parse_changes(bodies["changes"], expected_date=scope.day)
    C.require(all(change.kind == "post_time" for change in changes)
              and len({change.race_id for change in changes}) == len(changes), "LATE_2026_JRA_CHANGES_AMBIGUOUS")
    changes = {change.race_id: change for change in changes}
    baba = parse_kaisai_info(bodies["going_weather"], fetched_at=dt.datetime.fromisoformat(evidence["going_weather"]["observed_at"]))
    readings = {(x.venue_code, x.item): x.value_text for x in baba}
    C.require(len(readings) == len(baba) == 6, "NOV23_JRA_TRACK_STATUS_INCOMPLETE")
    entry = pd.DataFrame(runtime["entry"]["native_rows"])
    native = {rid: {row["horse_number"]: row for row in field.to_dict("records")}
              for rid, field in entry.groupby("race_id")}
    rows, post_times = [], {}
    for venue in scope.entries:
        card = parse_entries_day(bodies["entries" + venue], expected_date=scope.day)
        C.require(card.venue_code == venue and len(card.races) == 12 and len(card.published()) == 12,
                  "NOV23_JRA_ROSTER_INCOMPLETE")
        for block in card.races:
            header = block.payload.race
            rid = header.race_id
            post = header.post_time
            if change := changes.get(rid):
                C.require(post in (change.old_post_time, change.new_post_time), "LATE_2026_JRA_POST_CHANGE_DIFFERS")
                post = change.new_post_time
            if header.track_type not in {"芝", "ダ", "ダート"} or "障害" in header.race_name or not live.eligible(post, scope.cutoff):
                continue
            original = native[rid]
            horses = official._canonical_rows(block.payload.horses, original)
            post_times[rid] = post
            shared = {field: getattr(header, field) for field in ("distance", "track_type", "race_class", "grade", "prize_money")
                      if getattr(header, field) is not None}
            surface = "going_turf" if header.track_type == "芝" else "going_dirt"
            shared["going"] = going_evidence(readings[venue, surface])["canonical_value"]
            shared["weather"] = readings[venue, "weather"]
            for number, horse in sorted(horses.items()):
                if horse.entry_status != "started":
                    continue
                data = original[number]
                current = {column: data[column] if column in JRDB_COLUMNS else None for column in RAW_COLUMNS}
                rows.append({**current, **shared, "odds_observed_fallback": True})
    current = pd.DataFrame(rows).merge(prices, on=KEYS, how="left", validate="one_to_one")
    C.require(len(post_times) == 17 and current.race_id.nunique() == 17 and set(current.race_id) == set(post_times)
              and current.odds10_win.ge(1).all() and np.isfinite(current.odds10_win).all(),
              "NOV23_JRDB_JRA_PRERACE_FIELD_DIFFERS")
    current["odds"] = current.pop("odds10_win")
    current["race_date"] = pd.to_datetime(current.race_date)
    current["horse_row_updated_at"] = pd.NaT
    return current.sort_values(["race_id", "horse_number"]).reset_index(drop=True), post_times


def production_features(scope, runtime, current):
    history = runtime["history"].raw_rows
    C.require(pd.to_datetime(history.race_date).dt.date.lt(scope.day).all()
              and not current[["finish_order", "result_status", "margin_sec", "last_3f"]].notna().any().any(),
              "NOV23_TARGET_RESULTS_ENTERED_FEATURES")
    combined = pd.concat([history[list(RAW_COLUMNS)], current[list(RAW_COLUMNS)]], ignore_index=True)
    audit = {"status": "RESEARCH_ONLY", "day": str(scope.day), "cutoff": scope.cutoff.isoformat(),
             "entry_receipt_sha": runtime["entry_sha"], "entry_raw_sha256": runtime["entry"]["raw_sha256"]}
    projection = NativeLiveProjection(combined, current, pd.DataFrame(), audit)
    full = production.build_features(combined)
    for role in ("jockey", "trainer"):
        cols = [c for c in production.BASELINE_FEATURES if c.startswith(role + "_") and c != "jockey_weight"]
        full.loc[full[role + "_id"].isna(), cols] = np.nan
    full.loc[full.jockey_id.isna() | full.trainer_id.isna(),
             [c for c in production.BASELINE_FEATURES if c.startswith("combo_")]] = np.nan
    base = production.finalize_native_features(current[KEYS].merge(full, on=KEYS, how="left", validate="one_to_one"))
    C.require(base.race_ok.fillna(False).all(), "NOV23_BASE_FIELD_UNQUALIFIED")
    config, additions = runtime["config"], runtime["additions"]
    morning, status = production._additions(projection, additions, config)
    C.require(status == "VERIFIED_T2M1", "NOV23_T2M1_INPUT_UNVERIFIED")
    rows112 = (base.merge(morning, on=KEYS, validate="one_to_one")
               .merge(validate_workout(projection, additions["workout"], config), on=KEYS, validate="one_to_one"))
    native = (rows112.merge(validate_past(projection, additions["past"], config), on=KEYS, validate="one_to_one")
              .merge(validate_relative(projection, additions["relative"], config), on=KEYS, validate="one_to_one"))
    pd.testing.assert_frame_equal(native[KEYS], current[KEYS])
    bundle = additions["sk"]
    out, feature_evidence = sk.build_features(native, **{k: bundle[k] for k in ("kyi_rows", "sed_rows", "source_base", "day")})
    pd.testing.assert_frame_equal(out[KEYS], current[KEYS])
    return rows112, out, feature_evidence


def official_labels(day, race_ids):
    labels, proofs = [], {}
    now = live.now_utc()
    root = live.OUTPUT / str(day) / "automatic184"
    for rid in race_ids:
        for marker in sorted(root.glob(f"results-{rid}-*/settlement-receipt.committed.json")):
            source = marker.with_name("settlement-source.json")
            proof = settlement.S._settlement(str(day), rid, marker.parent, source, marker, now, {})
            field = pd.DataFrame(proof["labels"]).assign(race_id=rid)
            active = field.loc[field.result_status.isin({"finished", "stopped", "disqualified"}), KEYS + ["finish_order"]]
            candidate = active.assign(won=active.finish_order.eq(1))[KEYS + ["won"]]
            if rid in proofs:
                pd.testing.assert_frame_equal(candidate.sort_values(KEYS).reset_index(drop=True),
                                              labels[-1].sort_values(KEYS).reset_index(drop=True))
            else:
                labels.append(candidate)
                proofs[rid] = {"committed": winner.ref(marker), "official_source": winner.ref(source)}
        C.require(rid in proofs, "NOV23_JRA_OFFICIAL_OUTCOME_MISSING")
    return pd.concat(labels, ignore_index=True), proofs


def run(scope, directory):
    directory = directory.resolve()
    policy, _ = manual.strict_policy(C.ROOT / "config/source-operations.json")
    snapshot = ACTIVATIONS / f"{scope.activation_sha}.json"
    old_ref = winner.ref(snapshot)
    C.require(old_ref["sha256"] == snapshot.stem, "LATE_2026_ARCHIVED_ACTIVATION_HASH_DIFFERS")
    old = C.sealed(C.read(snapshot), "activation_sha")
    _, active, _ = C.load_settings(live.SETTINGS)
    history_fields = {key: value for key, value in old.items() if key.startswith("history_")}
    day = scope.day.isoformat()
    for field in ("entry_receipts", "morning_inputs", "past_inputs", "workout_inputs", "relative_inputs"):
        C.require(old[field][day] == active[field][day], "NOV23_MORNING_REGISTRATION_DIFFERS")
    cfg = C.seal({**active, **history_fields}, "activation_sha")
    context = C.write(directory / "offline-model-context.json", cfg, immutable=True)
    runtime = service.load_runtime(context, day=scope.day, policy=policy, clock=lambda: scope.cutoff)
    C.require(runtime.get("sk_input_status") == "VERIFIED", "NOV23_MORNING_SK_UNVERIFIED")
    bodies, evidence = archived_pages(scope)
    prices, sed = sed_prices(scope)
    current, posts = research_field(scope, runtime, bodies, evidence, prices)
    rows112, feature_rows, feature_evidence = production_features(scope, runtime, current)
    feature_rows = feature_rows.copy()
    models = runtime["production"].heads
    annual, market, old112 = models[release.ANNUAL_HEAD], models[release.MARKET_HEAD], models["win112"]
    lead = feature_rows.race_id.map({rid: live.lead_minutes(post, scope.cutoff) for rid, post in posts.items()})
    parent = model204.predict(annual, market, feature_rows.assign(lead_minutes=lead))
    parent112 = production._mean(old112, rows112)
    mixed = (1 - release.CONDITIONAL_WEIGHT) * parent112 + release.CONDITIONAL_WEIGHT * parent
    calibrated = np.empty(len(mixed))
    for loc in feature_rows.groupby("race_id", sort=False).indices.values():
        calibrated[loc], _ = release.calibrate_win(mixed[loc].tolist(), release.CALIBRATION_EXPONENT)
    C.require(np.isfinite(calibrated).all() and ((calibrated > 0) & (calibrated <= 1)).all(), "NOV23_FORECAST_INVALID")
    live_release = live.load_release()
    manifest = C.sealed(C.read(winner.verified(live_release["winner_adjustment"]["manifest"])), "manifest_sha")
    raw_columns = [c for c in manifest["columns"] if c not in winner.DERIVED]
    # Outcomes are read only after the posterior has been computed.
    truth, label_proofs = official_labels(scope.day, posts)
    output = feature_rows.assign(race_date=day, year=scope.day.year, current=calibrated)
    output = output[lifecycle.META + raw_columns + ["current"]].merge(truth, on=KEYS, validate="one_to_one",
                                                                    how="left", indicator=True)
    C.require(int(output._merge.eq("both").sum()) == len(truth)
              and truth.groupby("race_id").won.sum().eq(1).all(), "LATE_2026_OFFICIAL_OUTCOME_FIELD_DIFFERS")
    # Later withdrawals would change the at-10:00 race-relative features.
    # Keep the full recorded field at inference and exclude those races after settlement.
    withdrawals = output.loc[output._merge.ne("both"), KEYS].to_dict("records")
    excluded = {row["race_id"] for row in withdrawals}
    output = output.loc[~output.race_id.isin(excluded)].drop(columns="_merge").reset_index(drop=True)
    output["won"] = output.won.astype(bool)
    matrix = winner.matrix(output.assign(p_raw=output.current), output, manifest["columns"])
    target = directory / "training-rows.parquet"
    lifecycle.save_new_file(target, lambda stream: output.to_parquet(stream, index=False))
    pd.testing.assert_frame_equal(pd.read_parquet(target), output, check_exact=True)
    return C.write(directory / "replay.json", C.seal({
        "status": "RESEARCH_REPLAY_COMPLETE", "implementation": winner.ref(Path(__file__).resolve()),
        "race_date": day, "forecast_cutoff": scope.cutoff.isoformat(), "rows": len(output), "races": output.race_id.nunique(),
        "forecast_races_before_outcomes": len(posts), "excluded_prerace_starters_missing_from_results": withdrawals,
        "training_rows": winner.ref(target), "winner_matrix_sha": winner.native_frame_sha(matrix),
        "pre_race_jra_archive": evidence, "official_settlements": label_proofs, "research_prices": sed,
        "jra_official_10am_quote_claimed": False, "historical_replay": True, "near_post_input_reads": 0,
        "historical_activation": old_ref, "offline_model_context": winner.ref(context),
        "accepted_morning_inputs": {key: old[key][day] for key in ("morning_inputs", "past_inputs", "workout_inputs", "relative_inputs")},
        "historical_raw_sha": runtime["config"]["history_raw_file_sha"], "feature_evidence": feature_evidence,
        "forecast_heads": {key: runtime["production"].binding["model_shas"][key] for key in (release.ANNUAL_HEAD, release.MARKET_HEAD, "win112")},
        "baseline_training_through": "2025-12-31", "base_exponent": release.CALIBRATION_EXPONENT,
    }, "replay_sha"), immutable=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", choices=SOURCES, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    source = SOURCES[args.day]
    print(run(source, args.output or OUT / f"historical-replay-{source.day:%Y%m%d}"))
