"""Fixed R18 comparisons against the full canonical KYI declared roster.

Declared horses absent from native targets still receive their raw-source inputs;
only unknown measurements remain unknown peers.
No final starter, outcome, odds, label or eligibility filter defines a peer.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from horseracing_scrape.jrdb import decode, ids
from horseracing_scrape.jrdb.layout import kyi
from horseracing_scrape.jrdb.research179 import receipts
from horseracing_scrape.jrdb.research179 import layouts as research_layouts
from horseracing_scrape.jrdb.errors import JrdbDecodeError
from horseracing_training.jrdb_feature_cycle179 import records, store
from horseracing_training.jrdb_feature_cycle179 import binding
from horseracing_training.source_exclusive180.runner import _eligible
from scripts.jrdb_feature_probe185 import runner as parent_runner
from scripts.jrdb_production187 import past, past_io

ROOT = Path(__file__).resolve().parents[2]
KEYS = ("race_id", "horse_id", "horse_number", "race_date")
SIGNALS = {
    "workout": "jrdb179_workout_index",
    "finish": "jrdb179_finish_index",
    "early_position": "jrdb181_p_mean3_early_position_frac",
    "last3f_rank": "jrdb181_p_mean3_last3f_rank_frac",
    "position_gain": "jrdb181_p_mean3_position_gain_frac",
    "pace_balance": "jrdb181_p_mean3_pace_rank_balance",
}
PAIRED = tuple(f"jrdb190_r_{alias}_{kind}" for alias in SIGNALS
               for kind in ("peer_median_delta", "peer_percentile"))
META = ("jrdb190_r_declared_count", "jrdb190_r_workout_peer_coverage",
        "jrdb190_r_running_peer_coverage", "jrdb190_r_early_peer_coverage")
PRESSURE = ("jrdb190_r_peer_front_share", "jrdb190_r_self_frontness_x_peer_pressure")
R_FEATURES = PAIRED + META + PRESSURE
R_NUM = R_FEATURES
DEFINITION = {
    "version": "jrdb-race-probe190-r18-v1", "signals": SIGNALS,
    "features": R_FEATURES, "peer_roster": "all canonical selected KYI declarations for the target race/date, before final status/eligibility filtering",
    "peer_inputs": "two direct frozen CYB original indices plus four lag7 P means reconstructed for every KYI declaration from frozen formal past facts; never join native185 membership to create inputs",
    "unknown_peer": "retain declared horse with unknown raw measurements; include in full roster coverage denominators",
    "median_delta": "self raw signal minus median of finite other declared peers; exclude self; NA if self missing or no other finite signal",
    "peer_percentile": "(count other finite raw signal < self + 0.5*count equal)/count other finite raw signal; excludes self; raw direction unchanged",
    "declared_count": "number of all declared KYI horses in target race; not final field_size",
    "workout_peer_coverage": "count finite other peer cells in workout_index and finish_index / (2*(declared_count-1))",
    "running_peer_coverage": "count finite other peer cells in the four P16 running signals / (4*(declared_count-1))",
    "early_peer_coverage": "count finite other mean3_early_position_frac / (declared_count-1)",
    "peer_front_share": "count other finite mean3_early_position_frac <= 1/3 / count other finite early-position signal; no known others => NA",
    "self_frontness_x_peer_pressure": "(1-self mean3_early_position_frac)*peer_front_share; self missing => NA",
    "single_declaration": "declared_count1; all other-peer coverage, percentile, median delta and front pressure unknown",
    "existing_P16_lag_calendar_days": 7, "existing172_values_changed": False,
    "label_or_final_status_selects_peers": False, "fitted_normalization": False,
    "target_native_values_used_for_peer_inputs": False,
    "raw_index_zero": "numeric zero is preserved; blank/invalid is unknown, never imputed",
    "CYB_historical_availability": "same frozen180 additions rule: only Saturday/Sunday has assumed prior-day23:59:59 availability; nonweekend CYB indices unknown for every declaration, independent of native membership; historical proxy only",
    "rank_higher_means_better": False, "historical_revised": True,
    "historical_point_in_time_proven": False, "true_0900_edition_proven": False,
    "automatic_adoption": False,
}
SCHEMA_SHA = records.identity_sha(DEFINITION)
PARENT_REGISTRATION = ROOT / "artifacts/jrdb-feature-probe185/training/registration.json"
PARENT_REGISTRATION_SHA = "d978d57525d6a05faeb3a09423885f107a448620eff1ffc28ef29922bc62d585"
PROVENANCE = ROOT / "artifacts/source-exclusive180/dataset-base/provenance.json"
PROVENANCE_FILE_SHA = "7f2a5b371449f07fd4d6554a9f4fe3f9ce3f707182eedfbfd3056770ade5cfc6"
ORIGINAL_ROOT = ROOT / "artifacts/jrdb-feature-cycle179"
CYB_INVENTORY = ROOT / "artifacts/jrdb-text-probe189/inventory/cyb-local-files.json"
CYB_INVENTORY_SHA = "c1981678a8db65c1ce1bf9e951843bbc80a52078d02be319d45e1f2972c4cc75"
PAST_BUNDLE = ROOT / "artifacts/source-adoption187/past-base-20261117-v4/base-bundle.json"
PAST_BUNDLE_SHA = "168aaddefc917dd7b284014b4ee4f20af9f27332baae98a970d7ae8393fc97bd"
read, regular, file_sha = parent_runner.read, parent_runner.regular, parent_runner.file_sha


class FeatureNotReady(ValueError):
    pass


def require(ok, reason):
    if not ok:
        raise FeatureNotReady(reason)


def required_code_paths():
    paths = set(read(PARENT_REGISTRATION)["code_hashes"])
    paths.update(str(Path(m.__file__).resolve()) for m in (decode, ids, kyi, receipts, research_layouts, binding, records, store, past, past_io))
    paths.add(str(Path(__file__).resolve()))
    paths.add(str(ROOT / "scripts/source_exclusive180/additions.py"))
    return paths


def native_keys(frame):
    require(set(KEYS) <= set(frame), "DECLARED_NATIVE_KEYS_REQUIRED")
    result = frame[list(KEYS)].copy().reset_index(drop=True)
    dates = pd.to_datetime(result.race_date, errors="raise")
    number = pd.to_numeric(result.horse_number, errors="raise")
    require(dates.notna().all() and number.between(1, 18).all() and number.eq(np.floor(number)).all()
            and result.race_id.astype(str).str.fullmatch(r"\d{12}").all()
            and result.horse_id.astype(str).str.fullmatch(r"\d{10}").all(), "DECLARED_NATIVE_KEY_FORMAT_INVALID")
    result["race_date"] = dates.dt.date.astype(str)
    result["horse_number"] = number.astype("int64")
    require(not result.duplicated(["race_id", "horse_id"]).any()
            and not result.duplicated(["race_id", "horse_number"]).any(), "DECLARED_NATIVE_KEYS_AMBIGUOUS")
    require(result.groupby("race_id").race_date.nunique().eq(1).all(), "DECLARED_RACE_DAY_AMBIGUOUS")
    return result


def load_declared_roster(base):
    """Verify every original member and native horse binding; no database access."""
    require(file_sha(PROVENANCE) == PROVENANCE_FILE_SHA, "DECLARED_PROVENANCE_CHANGED")
    proof = read(PROVENANCE)
    require(proof["canonical_raw_watermark_sha"] == records.identity_sha(proof["canonical_raw_watermark"]), "DECLARED_WATERMARK_CHANGED")
    canonical = {(r["kind"], r["data_date"]): r["sha256"] for r in proof["canonical_raw_watermark"]
                 if r["source"] == "jrdb" and r["bytes_verified"] is True}
    rows, references, seen, origins = [], {}, set(), []
    for path in sorted((ORIGINAL_ROOT / "receipts").glob("member-*.json")):
        member = read(path)
        if member["kind"] != "KYI" or not "2007-01-01" <= member["filename_date"] <= "2026-11-08":
            continue
        day = member["filename_date"]
        require(member["member_receipt_id"] == receipts.digest({k: v for k, v in member.items() if k != "member_receipt_id"})
                and canonical.get(("KYI", day)) == member["member_sha256"]
                and member.get("target_match") is not False and day not in seen, "DECLARED_CANONICAL_RECEIPT_INVALID")
        seen.add(day)
        blob = regular(ORIGINAL_ROOT / "blobs/sha256" / member["member_sha256"])
        require(file_sha(blob) == member["member_sha256"], "DECLARED_ORIGINAL_CHANGED")
        framed, rejected, _ = decode.split_records(blob.read_bytes(), 1022)
        require(not rejected, "DECLARED_KYI_FRAMING_INVALID")
        for _, _, raw in framed:
            rid = ids.race_id_from_key(raw[:8].decode("ascii"), file_year=int(day[:4]))
            number = int(raw[8:10].decode("ascii"))
            hid = ids.horse_id_from_blood_no(raw[10:18].decode("ascii"), race_year=int(day[:4]))
            require(rid is not None and hid is not None and 1 <= number <= 18, "DECLARED_KYI_NATIVE_ID_INVALID")
            rows.append((rid, hid, number, day))
        references[str(path)] = file_sha(path)
        references[str(blob)] = member["member_sha256"]
        origins.append({"day": day, "receipt_path": str(path), "receipt_sha": member["member_receipt_id"],
                        "member_sha": member["member_sha256"], "fetched_at": member.get("fetched_at"),
                        "ready_at": member.get("ready_at"), "edition": member.get("edition"), "rows": len(framed)})
    require(len(seen) == 2144, "DECLARED_DAY_COVERAGE_CHANGED")
    roster = native_keys(pd.DataFrame(rows, columns=KEYS)).sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    keys = native_keys(base)
    check = keys.merge(roster, on=list(KEYS), how="left", validate="one_to_one", indicator=True)
    require(check._merge.eq("both").all(), "TARGET_NOT_EXACT_DECLARED_HORSE")
    return roster, references, {"kind": "KYI", "files": len(seen), "declared_rows": len(roster),
                               "declared_races": int(roster.race_id.nunique()), "target_rows_bound": len(keys), "origins": origins}


def _decode_cyb_indices(raw, line=1):
    fields = {f.name: f for f in research_layouts.research_layout("CYB").fields}
    values = {}
    for name in ("workout_index", "finish_index"):
        try:
            values[name] = decode.decode_field(raw, fields[name], line)
        except JrdbDecodeError:
            values[name] = None
    clean, _ = binding.semantic_validate("CYB", values)
    return [clean["workout_index"], clean["finish_index"]]


def cyb_edition_bound(info, member, archive):
    edition, day = info["edition"], info["day"]
    if edition not in {"archive", "daily"}:
        return False
    stage = "YEARLY_ARCHIVE" if edition == "archive" else "SINGLE_FILE"
    return (member["edition"] == member["requested_variant"] == archive["requested_variant"] == edition
            and member["source_stage"] == archive["source_stage"] == stage
            and member["requested_kind"] == archive["requested_kind"] == "CYB"
            and member["target_match"] is True
            and (member["requested_year"] == archive["requested_year"] == int(day[:4])
                 if edition == "archive" else member["requested_date"] == archive["requested_date"] == day))


def cyb_historical_policy(frame):
    """Reproduce the existing calendar proxy, never a target membership mask."""
    result = frame.copy()
    weekend = pd.to_datetime(result.race_date).dt.weekday.isin((5, 6))
    result.loc[~weekend, list(SIGNALS.values())[:2]] = np.nan
    return result


def reconstruct_peer_inputs(roster):
    """Build every declaration independently of current/future native membership."""
    require(file_sha(CYB_INVENTORY) == CYB_INVENTORY_SHA, "PEER_CYB_INVENTORY_CHANGED")
    selected = json.loads(regular(CYB_INVENTORY).read_bytes())
    require(len(selected) == 2145, "PEER_CYB_FILE_COVERAGE_CHANGED")
    refs = {str(CYB_INVENTORY): CYB_INVENTORY_SHA}
    decoded, days, editions = [], set(), {"archive": 0, "daily": 0}
    for info in selected:
        path = regular(info["path"])
        member_path, archive_path = map(regular, (info["member_receipt_path"], info["archive_receipt_path"]))
        member, archive = read(member_path), read(archive_path)
        archive_blob = regular(ORIGINAL_ROOT / "blobs/sha256" / info["archive_sha"])
        require(file_sha(path) == info["file_sha"] == member["member_sha256"]
                and file_sha(member_path) == info["member_receipt_file_sha"]
                and file_sha(archive_path) == info["archive_receipt_file_sha"]
                and member["member_receipt_id"] == receipts.digest({k: v for k, v in member.items() if k != "member_receipt_id"})
                and archive["receipt_id"] == receipts.digest({k: v for k, v in archive.items() if k != "receipt_id"})
                and member["parent_archive_receipt_id"] == archive["receipt_id"]
                and info["archive_sha"] == member["archive_sha256"] == archive["archive_sha256"]
                and member["kind"] == "CYB" and cyb_edition_bound(info, member, archive)
                and member["filename_date"] == info["day"] and info["day"] not in days,
                "PEER_CYB_ORIGIN_BINDING_INVALID")
        # Rehash each yearly archive once, while every member remains independently bound.
        if str(archive_blob) not in refs:
            require(file_sha(archive_blob) == info["archive_sha"], "PEER_CYB_ARCHIVE_CHANGED")
        refs.update({str(path): info["file_sha"], str(member_path): info["member_receipt_file_sha"],
                     str(archive_path): info["archive_receipt_file_sha"], str(archive_blob): info["archive_sha"]})
        days.add(info["day"])
        editions[info["edition"]] += 1
        framed, rejected, _ = decode.split_records(path.read_bytes(), 94)
        require(not rejected, "PEER_CYB_FRAMING_INVALID")
        for line, _, raw in framed:
            rid = ids.race_id_from_key(raw[:8].decode("ascii"), file_year=int(info["day"][:4]))
            number = int(raw[8:10].decode("ascii"))
            require(rid is not None and 1 <= number <= 18, "PEER_CYB_NATIVE_KEY_INVALID")
            decoded.append((rid, number, info["day"], *_decode_cyb_indices(raw, line)))
    columns = ["race_id", "horse_number", "race_date", *list(SIGNALS.values())[:2]]
    workout = pd.DataFrame(decoded, columns=columns)
    require(not workout.duplicated(columns[:3]).any(), "PEER_CYB_NATIVE_KEY_AMBIGUOUS")
    targets = native_keys(roster)
    result = targets.merge(workout, on=columns[:3], how="left", validate="one_to_one", indicator=True)
    matched = result._merge.eq("both")
    require(matched.all(), "PEER_DECLARED_CYB_SOURCE_MISSING")
    result = result.drop(columns="_merge")
    raw_cyb_known = {s: int(result[s].notna().sum()) for s in list(SIGNALS.values())[:2]}
    result = cyb_historical_policy(result)
    require(file_sha(PAST_BUNDLE) == PAST_BUNDLE_SHA, "PEER_FORMAL_PAST_BUNDLE_CHANGED")
    bundle = past.sealed(read(PAST_BUNDLE), "receipt_sha")
    require(bundle["status"] == "SEALED_FORMAL_PAST_BASE" and bundle["facts_rows"] == 937475
            and file_sha(bundle["facts_path"]) == bundle["facts_file_sha"]
            and file_sha(bundle["proof_path"]) == bundle["proof_file_sha"], "PEER_FORMAL_PAST_CHANGED")
    refs.update({str(PAST_BUNDLE): PAST_BUNDLE_SHA, bundle["facts_path"]: bundle["facts_file_sha"],
                 bundle["proof_path"]: bundle["proof_file_sha"]})
    for info in read(bundle["proof_path"])["selected"]:
        require(file_sha(regular(info["path"])) == info["receipt"]["sha256"]
                and info["receipt"]["edition"] == "formal", "PEER_FORMAL_ORIGINAL_CHANGED")
        refs[info["path"]] = info["receipt"]["sha256"]
    facts = pd.read_parquet(bundle["facts_path"])
    require(len(facts) == 937475 and facts.source_exists.all(), "PEER_FORMAL_FACTS_POPULATION_CHANGED")
    running = past.p_features(targets, facts)
    require(native_keys(running).equals(targets), "PEER_PAST_TARGET_ORDER_CHANGED")
    for signal in list(SIGNALS.values())[2:]:
        result[signal] = running[signal].to_numpy(float)
    require(native_keys(result).equals(targets), "PEER_SOURCE_TARGET_ORDER_CHANGED")
    return result, refs, {"declarations_reconstructed": len(result), "CYB_files": len(days), "CYB_editions": editions,
                          "CYB_rows": len(workout), "CYB_declared_rows_matched": int(matched.sum()),
                          "CYB_raw_known_all_declarations": raw_cyb_known,
                          "CYB_usable_known_all_declarations": {s: int(result[s].notna().sum()) for s in list(SIGNALS.values())[:2]},
                          "formal_facts_rows": len(facts), "formal_source_lag_days": 7,
                          "native185_membership_read_for_inputs": False,
                          "signal_missing_all_declarations": {s: int(result[s].isna().sum()) for s in SIGNALS.values()}}


def build_rows(base, peer_inputs):
    """Pure, label-blind full-declaration comparison with explicit coverage."""
    require(not set(R_FEATURES).intersection(base), "RELATIVE_COLUMNS_PREEXIST")
    keys, declared = native_keys(base), native_keys(peer_inputs)
    signals = list(SIGNALS.values())
    require(set(signals) <= set(peer_inputs), "RELATIVE_SIGNALS_REQUIRED")
    numeric = peer_inputs[signals].apply(pd.to_numeric, errors="raise").to_numpy(float)
    require((np.isfinite(numeric) | np.isnan(numeric)).all(), "RELATIVE_NONFINITE_SIGNAL")
    target_check = keys.merge(declared, on=list(KEYS), how="left", validate="one_to_one", indicator=True)
    require(target_check._merge.eq("both").all(), "TARGET_NOT_EXACT_DECLARED_HORSE")
    # Target position is used only to return rows, never to select measurements.
    target_positions = keys.assign(_base_position=np.arange(len(base)))
    inputs = declared.copy()
    for i, name in enumerate(signals):
        inputs[name] = numeric[:, i]
    peer = inputs.loc[inputs.race_id.isin(keys.race_id.unique())].merge(
        target_positions, on=list(KEYS), how="left", validate="one_to_one"
    ).sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    values = np.full((len(base), len(R_FEATURES)), np.nan)
    # These groups contain every declared horse, including native-unknown peers.
    for _, block in peer.groupby("race_id", sort=False):
        array = block[signals].to_numpy(float)
        n = len(block)
        own = block._base_position.to_numpy(float)
        present = block._base_position.notna().to_numpy(bool)
        eye = np.eye(n, dtype=bool)
        others = ~eye
        known = np.isfinite(array)
        known_other = others[:, :, None] & known[None, :, :]
        count = known_other.sum(axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            medians = np.nanmedian(np.where(others[:, :, None], array[None, :, :], np.nan), axis=1)
        delta = array - medians
        less = (known_other & (array[None, :, :] < array[:, None, :])).sum(axis=1)
        equal = (known_other & (array[None, :, :] == array[:, None, :])).sum(axis=1)
        percentile = np.full(array.shape, np.nan)
        np.divide(less + 0.5 * equal, count, out=percentile, where=count > 0)
        percentile[~known] = np.nan
        paired = np.empty((n, 12), dtype=float)
        paired[:, 0::2], paired[:, 1::2] = delta, percentile
        meta = np.full((n, 4), np.nan)
        meta[:, 0] = n
        if n > 1:
            meta[:, 1] = count[:, :2].sum(axis=1) / (2 * (n - 1))
            meta[:, 2] = count[:, 2:].sum(axis=1) / (4 * (n - 1))
            meta[:, 3] = count[:, 2] / (n - 1)
        front = np.full(n, np.nan)
        np.divide((others & known[None, :, 2] & (array[None, :, 2] <= 1 / 3)).sum(axis=1),
                  count[:, 2], out=front, where=count[:, 2] > 0)
        pressure = np.column_stack([front, (1 - array[:, 2]) * front])
        assembled = np.column_stack([paired, meta, pressure])
        values[own[present].astype(int)] = assembled[present]
    result = base.copy()
    for i, name in enumerate(R_FEATURES):
        result[name] = values[:, i]
    require(result[list(base)].equals(base), "RELATIVE_EXISTING_CELLS_CHANGED")
    selected_peers = peer[list(KEYS) + signals].copy()
    audit = {"target_rows": len(base), "target_races": int(keys.race_id.nunique()),
             "declared_peer_rows": len(peer), "declared_peers_absent_target_population": int(peer._base_position.isna().sum()),
             "race_declared_count_histogram": {str(k): int(v) for k, v in peer.groupby("race_id").size().value_counts().sort_index().items()},
             "signal_missing_declared_peer_rows": {s: int(selected_peers[s].isna().sum()) for s in signals},
             "feature_nonmissing_rows": {s: int(result[s].notna().sum()) for s in R_FEATURES},
             "source_roster_before_final_status_filter": True, "eligibility_used_for_peer_selection": False}
    return result, selected_peers, audit


def prepare(out, *, clock=lambda: dt.datetime.now(dt.UTC)):
    out = Path(out).absolute()
    require(out == ROOT / "artifacts/jrdb-race-probe190/dataset" and ".." not in out.parts, "RELATIVE_OUTPUT_SCOPE_INVALID")
    require(not (out / "manifest.json").exists(), "RELATIVE_DATASET_ALREADY_COMPLETE")
    started = records.aware_utc(clock())
    pins = {p: file_sha(regular(p)) for p in sorted(required_code_paths())}
    parent = parent_runner.validate_registration(PARENT_REGISTRATION)
    require(parent["registration_sha"] == PARENT_REGISTRATION_SHA, "RELATIVE_PARENT_REGISTRATION_CHANGED")
    info = parent["dataset"]["P128"]
    require(file_sha(regular(info["path"])) == info["file_sha"], "RELATIVE_PARENT_DATA_CHANGED")
    base = pd.read_parquet(info["path"])
    require(len(base) == 937475 and len(base.columns) == 172, "RELATIVE_PARENT_POPULATION_CHANGED")
    inputs = {str(PARENT_REGISTRATION): file_sha(PARENT_REGISTRATION), info["path"]: info["file_sha"], str(PROVENANCE): file_sha(PROVENANCE)}
    roster, raw_refs, source_audit = load_declared_roster(base)
    all_peers, peer_refs, input_audit = reconstruct_peer_inputs(roster)
    raw_refs.update(peer_refs)
    signal_check = native_keys(base).merge(all_peers, on=list(KEYS), how="left", validate="one_to_one")
    signal_matches = {s: np.array_equal(signal_check[s].to_numpy(float), base[s].to_numpy(float), equal_nan=True) for s in SIGNALS.values()}
    require(all(signal_matches.values()), "RELATIVE_RAW_SIX_TARGET_SIGNAL_REPLAY_DIFFERS")
    rows, peers, peer_audit = build_rows(base, all_peers)
    peer_audit["raw_six_target_signal_replay_exact"] = signal_matches
    require(rows[list(base)].equals(base) and _eligible(rows)[list(base)].equals(_eligible(base)), "RELATIVE_ORIGINAL172_OR_ELIGIBLE_CHANGED")
    require(len(rows.columns) == 190 and len(_eligible(rows)) == 895515, "RELATIVE_OUTPUT_POPULATION_CHANGED")
    destination, outputs = store.ArtifactStore(out), {}
    for name, frame in (("rows", rows), ("roster", roster), ("peer_inputs", peers)):
        path = destination.write_parquet(name + ".parquet", frame)
        require(pd.read_parquet(path).equals(frame), "RELATIVE_PARQUET_PERSISTENCE_CHANGED")
        outputs[name] = {"path": str(path), "file_sha": file_sha(path), "rows": len(frame), "columns": len(frame.columns)}
    raw_proof = {"status": "DECLARED_KYI_ROSTER_VERIFIED", "source": source_audit, "peer_input_source_audit": input_audit,
                 "physical_references": raw_refs, "input_files": inputs, "peer_audit": peer_audit}
    raw_proof["source_sha"] = records.identity_sha(raw_proof)
    raw_path = destination.write_json("sources.json", raw_proof)
    require(all(file_sha(regular(p)) == h for p, h in {**pins, **inputs, **raw_refs}.items()), "RELATIVE_SOURCE_OR_CODE_CHANGED")
    annual = {}
    for year, block in rows.groupby(pd.to_datetime(rows.race_date).dt.year):
        annual[str(year)] = {"rows": len(block), "feature_nonmissing": {s: int(block[s].notna().sum()) for s in R_FEATURES}}
    value = {"status": "DATA_READY", "experiment": "190", "definition": DEFINITION, "schema_sha": SCHEMA_SHA,
             "started_at": started.isoformat(), "observed_at": records.aware_utc(clock()).isoformat(),
             "code_hashes": pins, "input_files": inputs, "parent_registration_path": str(PARENT_REGISTRATION),
             "parent_registration_sha": parent["registration_sha"], "parent_dataset": info,
             "dataset": outputs["rows"], "roster": outputs["roster"], "peer_inputs": outputs["peer_inputs"],
             "raw_source_audit_path": str(raw_path), "raw_source_audit_file_sha": file_sha(raw_path),
             "source_provenance_path": str(PROVENANCE), "source_provenance_file_sha": PROVENANCE_FILE_SHA,
             "base_rows": len(base), "columns": len(rows.columns), "eligible_rows": len(_eligible(rows)),
             "numeric": list(R_FEATURES), "peer_audit": peer_audit, "annual_coverage": annual,
             "base172_values_dtypes_order_identical": True, "eligible_population_identical": True,
             "all_targets_exact_native_declared_members": True, "all_declared_peers_retained": True,
             "historical_revised": True, "historical_point_in_time_proven": False, "true_0900_edition_proven": False,
             "automatic_adoption": False, "HTTP": 0, "database_connections": 0, "database_writes": 0, "fits": 0}
    value["manifest_sha"] = records.identity_sha(value)
    destination.write_json("manifest.json", value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    value = prepare(args.out)
    print({"status": value["status"], "manifest_sha": value["manifest_sha"], "rows": value["base_rows"], "columns": value["columns"]})


if __name__ == "__main__":
    main()
