"""Append audited provisional targets; never put速報 into formal past sources.

No collection, database access, fitting, production seal or old-artifact writes.
The research-only raw quote is not the business decoder's final_win_odds.
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque, Counter
import datetime as dt
import hashlib
import io
import json
from pathlib import Path
import re
import unicodedata
import zipfile

import numpy as np
import pandas as pd

from horseracing_scrape.jrdb import decode, ids, files, fetch
from horseracing_scrape.jrdb.layout.sed import LAYOUT as SED
from horseracing_scrape.jrdb.research179 import receipts
from horseracing_scrape.jrdb.research179.layouts import research_layout_sha
from horseracing_training.jrdb_feature_cycle179 import records, store
from horseracing_training.jrdb_feature_cycle179.model import BASELINE_FEATURES
from horseracing_training.market_ev import build_features
from horseracing_training.source_exclusive180.runner import _eligible
from horseracing_training.source_exclusive180 import schema as native_schema
from scripts.source_exclusive180 import history, entries, additions
from scripts.jrdb_feature_probe181 import features as F181
from scripts.jrdb_race_probe190 import features as R
from scripts.jrdb_clr_probe192 import features as F192
from scripts.jrdb_production187 import past

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts/jrdb-refresh193"
PARENT = ROOT / "artifacts/jrdb-clr-probe192/dataset/manifest.json"
PARENT_FILE_SHA = "0b3d247048e61c808a6281baba7b9d05bec145d08abe8753bc07944e99a5d39e"
HISTORY = (
    ROOT / "artifacts/source-exclusive180/history/through-20261115-v2/manifest.json"
)
RAW_BASE = ROOT / "artifacts/source-exclusive180/dataset-base/raw.parquet"
HISTORY_FILE_SHA = "b3600ee0c02cb8fe7b9b7a4e4301bae37108a68dd7d55241b50db4bfba76b52c"
QUALIFICATION_FILE_SHA = (
    "1613970cb51126478619984100c707f9ad08ac9f4d5f67a2f49ab0f2a63c790c"
)
KEYS = list(R.KEYS)
R_NUM, W_NUM, OPP_NUM = R.R_NUM, F192.W_NUM, F192.OPP_NUM
P_NUM = past.P_FEATURES
DAYS = (dt.date(2026, 11, 14), dt.date(2026, 11, 15))
QUOTE_LABEL = "速報SED記載単勝オッズ（確定未証明）"
DEFINITION = {
    "version": "jrdb-refresh193-append-provisional-target-v1",
    "old192_cells_dtypes_order_identical": True,
    "columns": 210,
    "quote": QUOTE_LABEL,
    "quote_used_as_model_input": True,
    "quote_final_verified": False,
    "business_sokuho_decoder_changed": False,
    "latest_use": "evaluation targets only; never model-weight training or formal P16/OPP source",
    "base77": "unchanged market_ev recipe, native unknown-person masks and frozen180 finalization(current popularity=price rank, prior popularity unchanged), queried separately for each target date against only qualified old formal history throughNov8; no other latest target date feeds horse/human/combo statistics",
    "T2M1_T12": "same historical_revised Saturday/Sunday availability proxy and fixed semantic validation as180/181; no before09/PIT claim",
    "R18": R.DEFINITION,
    "W14": F192.W_DEFINITION,
    "OPP6": F192.OPP_DEFINITION,
    "source_separation": "W source starts only immutable190; OPP source events only immutable192 formal-source events; no latest event generated even pending",
    "P16": "pure187 p_features from frozen formal facts throughNov8; lag7 for all declared horses",
    "missing": "unknown stays NA; no zero/odds/style/person substitution",
    "historical_point_in_time_proven": False,
    "automatic_adoption": False,
}
SCHEMA_SHA = records.identity_sha(DEFINITION)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    p = Path(path).absolute()
    require(
        p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)),
        "193_UNSAFE_INPUT",
    )
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def sealed(doc, key):
    require(
        doc[key] == records.identity_sha({k: v for k, v in doc.items() if k != key}),
        "193_SEAL_CHANGED",
    )
    return doc


def required_code_paths():
    paths = set(F192.required_code_paths())
    paths.update(
        str(Path(m.__file__).resolve())
        for m in (
            history,
            entries,
            additions,
            F181,
            decode,
            ids,
            files,
            fetch,
            receipts,
        )
    )
    paths.add(str(Path(__file__).resolve()))
    from horseracing_training import market_ev

    paths.add(str(Path(market_ev.__file__).resolve()))
    paths.add(str(Path(native_schema.__file__).resolve()))
    return paths


class Inputs:
    def __init__(self):
        self.refs = {}

    def file(self, path, expected=None):
        path = Path(path).absolute()
        actual = sha(path)
        require(expected is None or actual == expected, "193_INPUT_SHA_CHANGED")
        self.refs[str(path)] = actual
        return path

    def json(self, path, expected=None, seal=None):
        value = read(self.file(path, expected))
        return sealed(value, seal) if seal else value

    def unchanged(self):
        require(
            all(sha(p) == h for p, h in self.refs.items()),
            "193_INPUT_CHANGED_DURING_BUILD",
        )


def captured(inputs, path=BASE / "capture/result.json"):
    result = inputs.json(path, seal="result_sha")
    plan = inputs.json(BASE / "capture/plan.json", seal="plan_sha")
    require(
        result["plan_sha"] == plan["plan_sha"] and plan["max_GET_requests"] == 6,
        "193_CAPTURE_PLAN_DIFFERS",
    )
    inputs.file(ROOT / "scripts/jrdb_refresh193/capture.py", plan["source_sha"])
    inputs.file(plan["policy_path"], plan["policy_file_sha"])
    require(
        result["status"] == "CAPTURE_COMPLETE_QUARANTINED"
        and result["requests_sent"] == 6,
        "193_CAPTURE_INCOMPLETE",
    )
    expected = {(k, str(d)) for k in ("CYB", "CHA", "SED") for d in DAYS}
    require(
        {(f["kind"], f["day"]) for f in result["files"]} == expected
        and len(result["files"]) == 6,
        "193_CAPTURE_TARGETS_DIFFER",
    )
    blobs, members, origins = {}, {}, []
    for item in result["files"]:
        kind, day = item["kind"], dt.date.fromisoformat(item["day"])
        archive = inputs.json(
            BASE / f"capture/receipts/archive-{item['archive_receipt_id']}.json"
        )
        member = inputs.json(
            BASE / f"capture/receipts/member-{item['member_receipt_id']}.json"
        )
        require(
            archive["receipt_id"]
            == receipts.digest({k: v for k, v in archive.items() if k != "receipt_id"})
            and member["member_receipt_id"]
            == receipts.digest(
                {k: v for k, v in member.items() if k != "member_receipt_id"}
            ),
            "193_CAPTURE_RECEIPT_CHANGED",
        )
        require(
            archive["status"] == "CAPTURED"
            and archive["requested_kind"] == member["requested_kind"] == kind
            and archive["requested_date"]
            == member["filename_date"]
            == member["requested_date"]
            == str(day)
            and archive["requested_variant"]
            == member["edition"]
            == member["requested_variant"]
            == "daily"
            and archive["source_stage"] == member["source_stage"] == "SINGLE_FILE"
            and member["target_match"] is True
            and member["parent_archive_receipt_id"] == archive["receipt_id"]
            and member["archive_sha256"] == archive["archive_sha256"]
            and item["member_sha"] == member["member_sha256"]
            and item["fetched_at"] == member["fetched_at"]
            and member["ready_at"] == archive["processing_completed_at"]
            and archive["requested_year"] is None
            and member["requested_year"] is None
            and archive["source_url_sha256"]
            == fetch.source_url_sha256(fetch.url_single(kind, day)),
            "193_CAPTURE_ORIGIN_UNPROVEN",
        )
        times = [
            records.aware_utc(archive[k])
            for k in ("requested_at", "fetched_at", "processing_completed_at")
        ]
        require(
            times == sorted(times) and member["fetched_at"] == archive["fetched_at"],
            "193_CAPTURE_TIME_INVALID",
        )
        packed = inputs.file(
            BASE / "capture/blobs/sha256" / archive["archive_sha256"],
            archive["archive_sha256"],
        ).read_bytes()
        raw = inputs.file(
            BASE / "capture/blobs/sha256" / member["member_sha256"],
            member["member_sha256"],
        ).read_bytes()
        with zipfile.ZipFile(io.BytesIO(packed)) as z:
            names = z.namelist()
            require(
                len(names) == len(set(names))
                and all("/" not in n and "\\" not in n for n in names),
                "193_ARCHIVE_PATH_INVALID",
            )
            permitted = {f"{kind}{day:%y%m%d}.txt".lower()}
            if kind == "SED":
                permitted.add(f"SRB{day:%y%m%d}.txt".lower())
            require(
                all(
                    n.lower() in permitted for n in names if n.lower().endswith(".txt")
                ),
                "193_UNEXPECTED_ARCHIVE_MEMBER",
            )
            require(
                z.read(member["member_name"]) == raw
                and member["member_name"].upper() == f"{kind}{day:%y%m%d}.TXT",
                "193_MEMBER_BYTES_DIFFER",
            )
        if kind == "SED":
            require(
                item["SED_edition"] == files.sed_edition(day, times[1]) == "sokuho",
                "193_TARGET_EDITION_DIFFERS",
            )
        blobs[member["member_sha256"]] = raw
        members[kind, day] = member
        origins.append(
            {
                **item,
                "source_stage": "SINGLE_FILE",
                "source_url_sha256": archive["source_url_sha256"],
                "archive_sha": archive["archive_sha256"],
                "requested_at": archive["requested_at"],
                "processing_completed_at": archive["processing_completed_at"],
            }
        )
    return result, blobs, members, origins


def sed_target(raw, day):
    """Research-only raw fields. This never returns a JrdbResult or formal facts."""
    names = {
        "horse_number",
        "blood_reg_no",
        "race_date",
        "finish_order",
        "abnormal_code",
        "head_count",
        "final_win_odds",
        "final_win_popularity",
        "jockey_code",
        "trainer_code",
        "jockey_name",
        "trainer_name",
        "weight",
        "weight_diff",
        "jockey_weight",
        "last_3f",
        "first_3f",
        "running_style_code",
    }
    fields_ = [f for f in SED.fields if f.name in names]
    framed, rejected, _ = decode.split_records(raw, SED.record_length - 2)
    require(framed and not rejected, "193_TARGET_SED_FRAMING_INVALID")
    result = []
    for line, _, record in framed:
        values = {f.name: decode.decode_field(record, f, line) for f in fields_}
        rid = ids.race_id_from_key(record[:8].decode("ascii"), file_year=day.year)
        hid = ids.horse_id_from_blood_no(values["blood_reg_no"], race_year=day.year)
        require(
            rid is not None and hid is not None and values["race_date"] == day,
            "193_TARGET_SED_KEY_INVALID",
        )
        # The raw field's business name is deliberately not exposed as a final quote.
        values["provisional_win_quote"] = values.pop("final_win_odds")
        result.append({"race_id": rid, "horse_id": hid, **values})
    frame = pd.DataFrame(result)
    require(not frame.duplicated(KEYS[:3]).any(), "193_TARGET_SED_DUPLICATE")
    return frame


def norm_name(value):
    return "".join(unicodedata.normalize("NFKC", value or "").split())


def same_optional_number(value, expected):
    missing, expected_missing = bool(pd.isna(value)), bool(pd.isna(expected))
    if missing or expected_missing:
        return missing and expected_missing
    return (
        np.isfinite(float(value))
        and np.isfinite(float(expected))
        and float(value) == float(expected)
    )


def audit_targets(inputs, blobs, members, origins):
    from horseracing_scrape.jra.fetch import _decode
    from horseracing_scrape.jra.parse.results import parse_results_day

    historical = inputs.json(HISTORY, HISTORY_FILE_SHA)
    watermark = historical["history_watermark"]
    require(
        historical["status"] == "DATA_READY"
        and watermark["through"] == "2026-11-15"
        and watermark["unexplained_races"] == 0,
        "193_HISTORY_NOT_READY",
    )
    raw_history = pd.read_parquet(
        inputs.file(HISTORY.parent / "raw.parquet", historical["raw_file_sha"])
    )
    result, roster_rows, quotes, diagnostics = [], [], [], []
    for day in DAYS:
        bundle, refs = history.load_entry_bundle(day)
        for ref in refs:
            inputs.file(ref["path"], ref["sha256"])
        programs = entries._prepare(bundle, day)
        selected_official = [
            r for r in watermark["official_raw_files"] if r["day"] == str(day)
        ]
        official = {}
        for source in selected_official:
            path = inputs.file(source["path"], source["sha256"])
            origin = history.verify_official_file(path, day)
            require(origin.sha256 == source["sha256"], "193_OFFICIAL_ORIGIN_DIFFERS")
            anchor = path.parent / "url.txt"
            if anchor.is_file():
                inputs.file(anchor)
            for block in parse_results_day(
                _decode(path.read_bytes(), None), expected_date=day
            ).races:
                require(
                    block.state == "published" and block.race_id not in official,
                    "193_OFFICIAL_RACE_SCOPE_INVALID",
                )
                official[block.race_id] = (block.payload, source)
        sed_member = members["SED", day]
        sed = sed_target(blobs[sed_member["member_sha256"]], day)
        lookup = {
            (r["race_id"], r["horse_id"], int(r["horse_number"])): r
            for r in sed.to_dict("records")
        }
        flat_keys, counts = [], Counter()
        for rid, (program, declared) in programs.items():
            require(rid in official, "193_OFFICIAL_RACE_MISSING")
            published, origin = official[rid]
            actual = {r.horse_number: r for r in published.rows}
            require(
                len(actual) == len(declared)
                and published.race.distance == program.distance,
                "193_WHOLE_FIELD_DIFFERS",
            )
            counts["races"] += 1
            for entry, master, hid, _jockey, _trainer in declared:
                key = rid, hid, int(entry.horse_number)
                require(
                    key in lookup and entry.horse_number in actual,
                    "193_DECLARED_SED_KEY_MISSING",
                )
                s, a = lookup[key], actual[entry.horse_number]
                require(
                    a.horse_id == hid and s["head_count"] == len(declared),
                    "193_DECLARED_IDENTITY_DIFFERS",
                )
                counts["all_declared"] += 1
                if program.track_code == 3:
                    counts["jump_declared"] += 1
                    continue
                counts["flat_declared"] += 1
                roster_rows.append((*key, str(day)))
                status = {
                    0: "finished",
                    1: "cancelled",
                    2: "excluded",
                    3: "stopped",
                    4: "disqualified",
                    5: "finished",
                    6: "finished",
                }.get(s["abnormal_code"])
                require(status == a.result_status, "193_JRA_TARGET_STATUS_DIFFERS")
                if status in {"cancelled", "excluded"}:
                    counts["flat_nonstarter"] += 1
                    continue
                require(
                    status == "finished" and s["finish_order"] == a.finish_order,
                    "193_JRA_TARGET_RANK_DIFFERS",
                )
                for name, expected in (
                    ("final_win_popularity", a.popularity),
                    ("weight", a.weight),
                    ("weight_diff", a.weight_diff),
                    ("jockey_weight", a.jockey_weight),
                    ("last_3f", a.last_3f),
                ):
                    value = s[name]
                    require(
                        same_optional_number(value, expected),
                        "193_JRA_TARGET_FIELD_DIFFERS",
                    )
                for kind in ("jockey", "trainer"):
                    code = s[kind + "_code"]
                    require(
                        isinstance(code, str)
                        and re.fullmatch(r"\d{5}", code)
                        and code != "00000"
                        and code == getattr(entry, kind + "_code"),
                        "193_TARGET_NATIVE_PERSON_UNPROVEN",
                    )
                    if norm_name(s[kind + "_name"]) != norm_name(
                        getattr(a, kind + "_name")
                    ):
                        counts[kind + "_official_name_different_diagnostic_only"] += 1
                q = s["provisional_win_quote"]
                require(
                    q is not None and np.isfinite(float(q)) and float(q) >= 1,
                    "193_TARGET_QUOTE_INVALID",
                )
                require(
                    s["first_3f"] is None and s["running_style_code"] is None,
                    "193_UNEXPECTED_SOKUHO_DETAILS",
                )
                counts["flat_actual"] += 1
                flat_keys.append(key)
                quotes.append(
                    {
                        "race_id": rid,
                        "horse_id": hid,
                        "horse_number": key[2],
                        "race_date": str(day),
                        "provisional_win_quote": float(q),
                        "quote_label": QUOTE_LABEL,
                        "SED_edition": "sokuho",
                        "member_sha": sed_member["member_sha256"],
                        "fetched_at": sed_member["fetched_at"],
                        "final_verified": False,
                        "formal_past_source_allowed": False,
                        "weight_training_allowed": False,
                        "jockey_code": s["jockey_code"],
                        "trainer_code": s["trainer_code"],
                        "official_label_sha": origin["sha256"],
                    }
                )
        require(len(lookup) == counts["all_declared"], "193_EXTRA_SED_DECLARATION")
        current = raw_history.loc[
            pd.to_datetime(raw_history.race_date).dt.date.eq(day)
        ].copy()
        require(
            set(
                zip(current.race_id, current.horse_id, current.horse_number.astype(int))
            )
            == set(flat_keys),
            "193_TARGET_HISTORY_PARTICIPANTS_DIFFER",
        )
        current["odds"] = [
            float(
                lookup[(r.race_id, r.horse_id, int(r.horse_number))][
                    "provisional_win_quote"
                ]
            )
            for r in current.itertuples()
        ]
        for kind in ("jockey", "trainer"):
            current[kind + "_id"] = pd.Series(
                [
                    f"jrdb:{kind}:"
                    + lookup[(r.race_id, r.horse_id, int(r.horse_number))][
                        kind + "_code"
                    ]
                    for r in current.itertuples()
                ],
                index=current.index,
                dtype="string",
            )
        current["horse_row_updated_at"] = pd.Timestamp(sed_member["fetched_at"])
        current["odds_observed_fallback"] = True
        result.append(current)
        diagnostics.append(
            {
                "day": str(day),
                **dict(counts),
                "flat_races": int(current.race_id.nunique()),
                "JRA_key_status_rank_numeric_fields_equal": True,
                "person_name_crosswalk_used": False,
            }
        )
    raw = pd.concat(result, ignore_index=True)
    roster = (
        pd.DataFrame(roster_rows, columns=KEYS)
        .sort_values(["race_id", "horse_number"])
        .reset_index(drop=True)
    )
    require(
        len(raw) == 985 and len(roster) == 987 and raw.race_id.nunique() == 69,
        "193_LATEST_POPULATION_DIFFERS",
    )
    require(raw.running_style.isna().all(), "193_STYLE_SUBSTITUTED")
    proof = {
        "status": "PROVISIONAL_TARGET_FIELDS_APPROVED",
        "quote_label": QUOTE_LABEL,
        "quote_used_as_model_input": True,
        "final_odds_verified": False,
        "business_decoder_changed": False,
        "latest_weight_training_allowed": False,
        "latest_formal_past_source_allowed": False,
        "rows": len(raw),
        "races": 69,
        "flat_declared_rows": len(roster),
        "daily": diagnostics,
        "origins": origins,
        "historical_revised": True,
        "historical_point_in_time_proven": False,
    }
    return raw, roster, pd.DataFrame(quotes), proof, bundle


def native77(raw):
    frame = build_features(raw)
    for kind in ("jockey", "trainer"):
        cols = [
            c
            for c in BASELINE_FEATURES
            if c.startswith(kind + "_") and c != "jockey_weight"
        ]
        frame.loc[frame[kind + "_id"].isna(), cols] = np.nan
    frame.loc[
        frame.jockey_id.isna() | frame.trainer_id.isna(),
        [c for c in BASELINE_FEATURES if c.startswith("combo_")],
    ] = np.nan
    frame["complete_results"] = frame.finished.groupby(frame.race_id).transform(
        "all"
    ) & frame.won.groupby(frame.race_id).transform("sum").eq(1)
    frame["race_date"] = pd.to_datetime(frame.race_date).dt.strftime("%Y-%m-%d")
    return native_schema.finalize_native_features(frame)


def query_native77(formal_raw, target_raw):
    """Target-only dates never become another target's history, even for77."""
    source_end = pd.to_datetime(formal_raw.race_date).max()
    dates = pd.to_datetime(target_raw.race_date).dt.date
    require(
        all(pd.Timestamp(d) > source_end for d in dates),
        "193_BASE_SOURCE_TARGET_OVERLAP",
    )
    pieces, old_replay = [], None
    for day in sorted(set(dates)):
        current = target_raw.loc[dates.eq(day)]
        result = native77(
            pd.concat([formal_raw, current[list(formal_raw)]], ignore_index=True)
        )
        is_target = result.race_id.isin(current.race_id)
        pieces.append(result.loc[is_target].reset_index(drop=True))
        if old_replay is None:
            old_replay = result.loc[~is_target].reset_index(drop=True)
    return pd.concat(pieces, ignore_index=True), old_replay


class MemoryBlobs:
    def __init__(self, blobs):
        self.blobs = blobs

    def get_blob(self, digest):
        raw = self.blobs[digest]
        require(hashlib.sha256(raw).hexdigest() == digest, "193_MEMORY_BLOB_CHANGED")
        return raw


def current_additions(base, kyi_members, cyb_members, cha_members, memory):
    """Independent components receive the same clean native binding projection."""
    require(
        not set(additions.EXTRA + list(F181.T_FEATURES)).intersection(base),
        "193_CURRENT_COMPONENT_ALREADY_PRESENT",
    )
    clean = base[KEYS + ["days_since_last"]].copy()
    add, add_audit = additions.decode_year(clean, kyi_members + cyb_members, memory)
    workout, workout_audit = F181.build_t_year(clean, kyi_members + cha_members, memory)
    result = base.copy()
    for c in additions.EXTRA:
        result[c] = add[c].to_numpy()
    for c in F181.T_FEATURES:
        result[c] = workout[c].to_numpy()
    require(result[list(base)].equals(base), "193_CURRENT_COMPONENT_CHANGED_BASE")
    return result, add_audit, workout_audit


def append_preserving(old, new):
    require(list(new) == list(old), "193_APPEND_SCHEMA_DIFFERS")
    typed = new.copy()
    for column in old:
        typed[column] = typed[column].astype(old[column].dtype)
    require(
        not old[KEYS[:3]].merge(typed[KEYS[:3]], on=KEYS[:3]).shape[0],
        "193_APPEND_OLD_KEY_OVERLAP",
    )
    result = pd.concat([old, typed], ignore_index=True)
    require(
        result.iloc[: len(old)]
        .reset_index(drop=True)
        .equals(old.reset_index(drop=True))
        and result.dtypes.equals(old.dtypes),
        "193_OLD_CELLS_OR_DTYPES_CHANGED",
    )
    return result


def query_opponent(events, targets):
    """Only sealed old formal-source events exist; target outcomes are not inputs."""
    needed = {
        "horse_id",
        "race_id",
        "source_day",
        "available_day",
        "valid",
        "delta",
        "opponent_strength",
        "residual",
        "opponent_known_fraction",
    }
    require(
        needed <= set(events) and (events.available_day == events.source_day + 7).all(),
        "193_OPP_EVENT_SCHEMA_INVALID",
    )
    require(
        int(events.source_day.max())
        <= int(np.datetime64("2026-11-08", "D").astype(int)),
        "193_OPP_NONFORMAL_SOURCE",
    )
    order = events.sort_values(["available_day", "race_id", "horse_id"]).to_dict(
        "records"
    )
    result = np.full((len(targets), 6), np.nan)
    ratings, counts, histories = (
        defaultdict(lambda: 1500.0),
        defaultdict(int),
        defaultdict(lambda: deque(maxlen=3)),
    )
    target_days = (
        pd.to_datetime(targets.race_date).to_numpy(dtype="datetime64[D]").astype(int)
    )
    cursor = 0
    for day in np.unique(target_days):
        while cursor < len(order) and order[cursor]["available_day"] <= day:
            available_day, sums = order[cursor]["available_day"], defaultdict(list)
            while (
                cursor < len(order) and order[cursor]["available_day"] == available_day
            ):
                event = order[cursor]
                cursor += 1
                horse = event["horse_id"]
                histories[horse].append(
                    (
                        event["opponent_strength"],
                        event["residual"],
                        event["opponent_known_fraction"],
                    )
                )
                if event["valid"]:
                    sums[horse].append(event["delta"])
                    counts[horse] += 1
            for horse in sorted(sums):
                ratings[horse] += float(np.sum(sums[horse], dtype=np.float64))
        for target in np.flatnonzero(target_days == day):
            horse = targets.iloc[target].horse_id
            n = counts.get(horse, 0)
            if n:
                result[target, 0] = ratings[horse] - 1500.0
            result[target, 1] = np.log1p(n)
            result[target, 5] = 0
            selected = list(histories.get(horse, ()))
            if selected:
                values = np.asarray(selected, float)
                for c in range(3):
                    valid = values[:, c][np.isfinite(values[:, c])]
                    if len(valid):
                        result[target, c + 2] = float(np.mean(valid))
                result[target, 5] = np.isfinite(values[:, 0]).sum()
    return pd.DataFrame(result, columns=OPP_NUM)


def query_workout(sources, targets):
    """Identical192 arithmetic, with a physically separate prior-source cursor."""
    s = sources.copy()
    t = targets.copy()
    require(
        pd.to_datetime(s.race_date).max() < pd.to_datetime(t.race_date).min(),
        "193_W_SOURCE_TARGET_OVERLAP",
    )
    keys, days, order = F192._inputs(s)
    horses = keys.horse_id.to_numpy()
    target_days = (
        pd.to_datetime(t.race_date).to_numpy(dtype="datetime64[D]").astype(int)
    )
    values = s[list(F192.WORKOUT_SIGNALS)].to_numpy(float)
    current = t[list(F192.WORKOUT_SIGNALS)].to_numpy(float)
    trainers = [F192._trainer(v) for v in s.trainer_id]
    courses = [F192._course(v) for v in s.jrdb179_course_type]
    histories = defaultdict(lambda: deque(maxlen=3))
    groups, course_groups, global_stats = {}, {}, F192._stats()
    active = deque()
    cursor = 0
    result = np.full((len(t), len(W_NUM)), np.nan)

    def change(i, sign):
        F192._change(global_stats, values[i], sign)
        if courses[i] is not None:
            F192._change(
                course_groups.setdefault(courses[i], F192._stats()), values[i], sign
            )
            if trainers[i] is not None:
                F192._change(
                    groups.setdefault((trainers[i], courses[i]), F192._stats()),
                    values[i],
                    sign,
                )

    for day in np.unique(np.r_[days, target_days]):
        while cursor < len(order) and days[order[cursor]] <= day - 7:
            i = int(order[cursor])
            cursor += 1
            histories[horses[i]].append(i)
            active.append(i)
            change(i, 1)
        while active and days[active[0]] < day - 736:
            change(active.popleft(), -1)
        for target in np.flatnonzero(target_days == day):
            row = t.iloc[target]
            selected = list(histories.get(row.horse_id, ()))
            matrix = values[selected] if selected else np.empty((0, 2))
            trainer, course = (
                F192._trainer(row.trainer_id),
                F192._course(row.jrdb179_course_type),
            )
            group, course_stat = (
                groups.get((trainer, course), F192._stats()),
                course_groups.get(course, F192._stats()),
            )
            for signal in range(2):
                offset = signal * 7
                measured = matrix[:, signal][np.isfinite(matrix[:, signal])]
                n = len(measured)
                result[target, offset + 1] = n
                if selected:
                    result[target, offset + 2] = n / len(selected)
                if n and np.isfinite(current[target, signal]):
                    result[target, offset] = current[target, signal] - float(
                        np.median(measured)
                    )
                if trainer is None or course is None:
                    continue
                result[target, offset + 4] = np.log1p(group[1][signal])
                if group[0]:
                    result[target, offset + 5] = group[1][signal] / group[0]
                known = global_stats[1][signal] > 0
                result[target, offset + 6] = float(known)
                if not known:
                    continue
                gm = global_stats[2][signal] / global_stats[1][signal]
                cm = (course_stat[2][signal] + 200 * gm) / (
                    course_stat[1][signal] + 200
                )
                mean = (group[2][signal] + 20 * cm) / (group[1][signal] + 20)
                if np.isfinite(current[target, signal]):
                    result[target, offset + 3] = current[target, signal] - mean
    return pd.DataFrame(result, columns=W_NUM)


def project_latest_components(
    base,
    roster,
    kyi_members,
    cyb_members,
    cha_members,
    memory,
    formal_facts,
    workout_sources,
    opponent_events,
):
    latest, add_audit, workout_audit = current_additions(
        base, kyi_members, cyb_members, cha_members, memory
    )
    p = past.p_features(latest[KEYS], formal_facts)
    for c in P_NUM:
        latest[c] = p[c].to_numpy(float)
    all_p = past.p_features(roster, formal_facts)
    peers, direct = roster.copy(), {}
    for member in cyb_members:
        day = dt.date.fromisoformat(member["filename_date"])
        framed, rejected, _ = decode.split_records(
            memory.get_blob(member["member_sha256"]), 94
        )
        require(framed and not rejected, "193_CYB_ROSTER_FRAMING_INVALID")
        for n, _, record in framed:
            rid = ids.race_id_from_key(record[:8].decode("ascii"), file_year=day.year)
            number = int(record[8:10])
            require((rid, number) not in direct, "193_CYB_DUPLICATE")
            direct[rid, number] = R._decode_cyb_indices(record, n)
    for i, name in enumerate(list(R.SIGNALS.values())[:2]):
        peers[name] = [
            direct[(r.race_id, int(r.horse_number))][i] for r in roster.itertuples()
        ]
    peers = R.cyb_historical_policy(peers)
    for name in list(R.SIGNALS.values())[2:]:
        peers[name] = all_p[name].to_numpy(float)
    latest, peer_rows, peer_audit = R.build_rows(latest, peers)
    w = query_workout(workout_sources, latest)
    for c in W_NUM:
        latest[c] = w[c].to_numpy(float)
    o = query_opponent(opponent_events, latest[KEYS])
    for c in OPP_NUM:
        latest[c] = o[c].to_numpy(float)
    return latest, peer_rows, add_audit, workout_audit, peer_audit


def prepare(out):
    out = Path(out).absolute()
    require(
        out == BASE / "dataset" and not (out / "manifest.json").exists(),
        "193_OUTPUT_NOT_NEW_DATASET",
    )
    begun = dt.datetime.now(dt.UTC)
    inputs = Inputs()
    pins = {p: sha(p) for p in sorted(required_code_paths())}
    parent = inputs.json(PARENT, PARENT_FILE_SHA, seal="manifest_sha")
    require(
        parent["status"] == "DATA_READY" and parent["schema_sha"] == F192.SCHEMA_SHA,
        "193_PARENT_SCHEMA_CHANGED",
    )
    old = pd.read_parquet(
        inputs.file(parent["dataset"]["path"], parent["dataset"]["file_sha"])
    )
    require(
        old.shape == (937475, 210) and len(_eligible(old)) == 895515,
        "193_PARENT_POPULATION_CHANGED",
    )
    # Bind the already independently verified192 formal-source closure.
    source = inputs.json(
        parent["raw_source_audit"]["path"],
        parent["raw_source_audit"]["file_sha"],
        seal="source_sha",
    )
    for p, h in source["input_files"].items():
        inputs.file(p, h)
    for p, h in source["physical_references"].items():
        inputs.file(p, h)
    _, blobs, members, origins = captured(inputs)
    latest_raw, roster, quote_rows, target_contract, _ = audit_targets(
        inputs, blobs, members, origins
    )
    # qualification.final.json is the actual native-source authorization, not a fabricated DB snapshot.
    qualification = inputs.json(
        RAW_BASE.parent / "qualification.final.json", QUALIFICATION_FILE_SHA
    )
    raw_receipt = inputs.json(
        RAW_BASE.parent / "export-receipt.json",
        qualification["export_receipt_file_sha"],
    )
    inputs.file(RAW_BASE, raw_receipt["files"]["raw.parquet"])
    require(
        qualification["status"] == "SOURCE_QUALIFIED"
        and qualification["raw_coverage_complete"] is True
        and qualification["identity_bytes_verified"] is True,
        "193_NATIVE_BASE_NOT_QUALIFIED",
    )
    old_raw = pd.read_parquet(RAW_BASE)
    require(
        len(old_raw) == len(old)
        and pd.to_datetime(old_raw.race_date).max().date() == dt.date(2026, 11, 8),
        "193_RAW_BASE_POPULATION_CHANGED",
    )
    latest, previous = query_native77(old_raw, latest_raw)
    # Recompute base recipe as an assertion; the stored old block remains the output.
    base_columns = list(previous)
    previous = previous.astype({c: old[c].dtype for c in base_columns})
    require(previous.equals(old[base_columns]), "193_BASE77_REPLAY_DIFFERS")
    del previous, old_raw
    imported = []
    for day in DAYS:
        path = inputs.file(
            ROOT / f"artifacts/jrdb/KYI/{day:%Y%m%d}/KYI{day:%y%m%d}.txt"
        )
        raw = path.read_bytes()
        digest = sha(path)
        blobs[digest] = raw
        imported.append(
            receipts.make_member_receipt(
                None,
                path.name,
                raw,
                kind="KYI",
                data_date=day,
                layout_sha=research_layout_sha("KYI"),
                imported_at=begun,
                source_ref=digest,
            )
        )
    memory = MemoryBlobs(blobs)
    past_bundle = inputs.json(R.PAST_BUNDLE, R.PAST_BUNDLE_SHA)
    facts = pd.read_parquet(
        inputs.file(past_bundle["facts_path"], past_bundle["facts_file_sha"])
    )
    require(past_bundle["through"] == "2026-11-08", "193_FORMAL_SOURCE_CUTOFF_DIFFERS")
    event_info = parent["opponent_events"]
    events = pd.read_parquet(inputs.file(event_info["path"], event_info["file_sha"]))
    require(len(events) == len(old), "193_FORMAL_EVENT_CLOSURE_DIFFERS")
    latest, peer_rows, add_audit, workout_audit, peer_audit = project_latest_components(
        latest,
        roster,
        imported,
        [members["CYB", d] for d in DAYS],
        [members["CHA", d] for d in DAYS],
        memory,
        facts,
        old[KEYS + list(F192.WORKOUT_SIGNALS) + ["trainer_id", "jrdb179_course_type"]],
        events,
    )
    latest = latest[list(old)]
    rows = append_preserving(old, latest)
    require(
        len(_eligible(latest)) == len(latest) == 985,
        "193_LATEST_COMPLETE_ELIGIBILITY_FAILED",
    )
    destination = store.ArtifactStore(out)
    outputs = {}
    for name, frame in (
        ("rows", rows),
        ("latest_roster", roster),
        ("latest_peers", peer_rows),
        ("provisional_quotes", quote_rows),
    ):
        path = destination.write_parquet(name + ".parquet", frame)
        require(pd.read_parquet(path).equals(frame), "193_PERSISTENCE_DIFFERS")
        outputs[name] = {
            "path": str(path),
            "file_sha": sha(path),
            "rows": len(frame),
            "columns": len(frame.columns),
        }
    target_contract.update(
        quote_sidecar=outputs["provisional_quotes"],
        imported_KYI_members=imported,
        producer_code_hashes=pins,
    )
    target_contract["contract_sha"] = records.identity_sha(target_contract)
    target_path = destination.write_json("target-contract.json", target_contract)
    proof = {
        "status": "SOURCE_SPLIT_VERIFIED",
        "producer_code_hashes": pins,
        "latest_formal_source_rows": 0,
        "latest_OPP_events_generated": 0,
        "OPP_formal_event_rows": len(events),
        "OPP_event_file": event_info,
        "formal_P16_bundle": {
            "path": str(R.PAST_BUNDLE),
            "file_sha": R.PAST_BUNDLE_SHA,
        },
        "W_source_rows": len(old),
        "W_source_through": "2026-11-08",
        "inputs": inputs.refs,
        "base77_replay_exact": True,
        "additions": add_audit,
        "workout": workout_audit,
        "peers": peer_audit,
        "quote_label": QUOTE_LABEL,
        "HTTP": 0,
        "database_connections": 0,
        "fits": 0,
    }
    proof["source_sha"] = records.identity_sha(proof)
    source_path = destination.write_json("sources.json", proof)
    inputs.unchanged()
    require(all(sha(p) == h for p, h in pins.items()), "193_CODE_CHANGED")
    value = {
        "status": "DATA_READY",
        "experiment": "193",
        "definition": DEFINITION,
        "schema_sha": SCHEMA_SHA,
        "code_hashes": pins,
        "input_files": inputs.refs,
        "dataset": outputs["rows"],
        "parent192_manifest_path": str(PARENT),
        "parent192_manifest_file_sha": sha(PARENT),
        "parent192_dataset": parent["dataset"],
        "old192_cells_dtypes_order_identical": True,
        "old_rows": len(old),
        "latest_rows": 985,
        "latest_races": 69,
        "columns": 210,
        "eligible_rows": len(_eligible(rows)),
        "old_eligible_rows": 895515,
        "latest_eligible_rows": 985,
        "latest_roster": outputs["latest_roster"],
        "latest_peers": outputs["latest_peers"],
        "provisional_quotes": outputs["provisional_quotes"],
        "target_contract": {"path": str(target_path), "file_sha": sha(target_path)},
        "raw_source_audit": {"path": str(source_path), "file_sha": sha(source_path)},
        "source_proofs": [
            {
                "path": str(BASE / "capture/result.json"),
                "file_sha": sha(BASE / "capture/result.json"),
            },
            {"path": str(target_path), "file_sha": sha(target_path)},
            {"path": str(source_path), "file_sha": sha(source_path)},
            {
                "path": outputs["latest_roster"]["path"],
                "file_sha": outputs["latest_roster"]["file_sha"],
            },
        ],
        "latest_weight_training_allowed": False,
        "latest_formal_past_source_allowed": False,
        "historical_revised": True,
        "historical_point_in_time_proven": False,
        "automatic_adoption": False,
        "started_at": begun.isoformat(),
        "observed_at": dt.datetime.now(dt.UTC).isoformat(),
        "HTTP": 0,
        "database_connections": 0,
        "fits": 0,
        "old_artifact_writes": 0,
    }
    value["manifest_sha"] = records.identity_sha(value)
    destination.write_json("manifest.json", value)
    return value


def audit_only(out):
    out = Path(out).absolute()
    require(out == BASE / "target-preflight", "193_PREFLIGHT_OUTPUT_SCOPE_INVALID")
    inputs = Inputs()
    pins = {p: sha(p) for p in sorted(required_code_paths())}
    _, blobs, members, origins = captured(inputs)
    raw, roster, quotes, proof, _ = audit_targets(inputs, blobs, members, origins)
    destination = store.ArtifactStore(out)
    outputs = {}
    for name, frame in (("quotes", quotes), ("roster", roster), ("target_raw", raw)):
        path = destination.write_parquet(name + ".parquet", frame)
        outputs[name] = {
            "path": str(path),
            "file_sha": sha(path),
            "rows": len(frame),
            "columns": len(frame.columns),
        }
    inputs.unchanged()
    require(all(sha(p) == h for p, h in pins.items()), "193_PREFLIGHT_CODE_CHANGED")
    proof.update(
        files=outputs,
        physical_references=inputs.refs,
        code_hashes=pins,
        HTTP=0,
        database_connections=0,
        fits=0,
    )
    proof["contract_sha"] = records.identity_sha(proof)
    destination.write_json("manifest.json", proof)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if args.audit_only:
        proof = audit_only(args.out)
        print(
            json.dumps(
                {
                    "status": proof["status"],
                    "contract_sha": proof["contract_sha"],
                    "rows": proof["rows"],
                }
            )
        )
        return
    m = prepare(args.out)
    print(
        json.dumps(
            {
                "status": m["status"],
                "dataset": m["dataset"],
                "manifest_sha": m["manifest_sha"],
            }
        )
    )


if __name__ == "__main__":
    main()
