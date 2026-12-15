"""Bind the 197 features to the official, pre-race 191 input chain."""

from __future__ import annotations

import argparse
import datetime as dt
from hashlib import sha256
from pathlib import Path

import pandas as pd

from horseracing_training.jrdb_feature_cycle179.records import aware_utc, identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scripts.jrdb_production187 import past, past_io as io
from scripts.jrdb_production191 import relative

from . import features

ROOT = past.ROOT
RELEASE_ROOT = ROOT / "artifacts/source-adoption201"
KEYS = past.KEYS
STATUS = "SEALED_SK_FORMAL_SED_BASE"


def _document(path, digest):
    past.require(io.file_sha(path) == digest, "SK_SOURCE_DOCUMENT_CHANGED")
    return past.sealed(io.read(path), "receipt_sha")


def build_base(activation, out, *, clock=lambda: dt.datetime.now(dt.UTC)):
    """Precompute the exact historical SED field universe from the verified P16 originals."""
    out = Path(out).absolute()
    past.require(out.is_relative_to(RELEASE_ROOT) and ".." not in out.parts,
                 "SK_SOURCE_OUTPUT_SCOPE_INVALID")
    store = ArtifactStore(out)
    past.require(not store.path("manifest.json").exists(), "SK_SOURCE_OUTPUT_USED")
    started = aware_utc(clock())
    features_sha = io.file_sha(features.__file__)
    metadata = activation["past_base_bundle"]
    parent, base = past._open_base(metadata, lambda: started)
    originals = io.read(parent["proof_path"])["selected"]
    facts = []
    for source in originals:
        receipt = source["receipt"]
        raw = io.regular(source["path"]).read_bytes()
        past.require(sha256(raw).hexdigest() == receipt["sha256"], "SK_SED_BASE_MEMBER_CHANGED")
        facts.append(features.decode_sed(raw, dt.date.fromisoformat(receipt["data_date"])))
    sed = pd.concat(facts, ignore_index=True)
    joined = base[KEYS].merge(sed, how="left", on=KEYS, validate="one_to_one", indicator=True)
    past.require(joined.pop("_merge").eq("both").all(), "SK_SED_BASE_FIELD_INCOMPLETE")
    frame = joined.sort_values(["horse_id", "race_date", "race_id"], kind="stable").reset_index(drop=True)
    frame_path = store.write_parquet("formal-sed.parquet", frame)
    available = aware_utc(clock())
    past.require(started <= available and io.file_sha(features.__file__) == features_sha,
                 "SK_SED_BASE_BUILD_CONTEXT_CHANGED")
    document = {
        "status": STATUS,
        "source_contract_sha": past.CONTRACT_SHA,
        "past_base_bundle": metadata,
        "through": parent["through"],
        "source_proof_file_sha": parent["proof_file_sha"],
        "originals_observed_at": parent["observed_at"],
        "available_at": available.isoformat(),
        "features_file_sha": features_sha,
        "frame_path": str(frame_path),
        "frame_file_sha": io.file_sha(frame_path),
        "rows": len(frame),
    }
    document["receipt_sha"] = identity_sha(document)
    path = store.write_json("manifest.json", document)
    return {"manifest_path": str(path), "file_sha": io.file_sha(path), "receipt_sha": document["receipt_sha"]}


def load_inputs(activation, relative_bundle, *, clock):
    """Use only JRDB originals sealed by the relative and formal-SED workflows."""
    entry = relative_bundle["entry"]
    day = dt.date.fromisoformat(entry["day"])
    cutoff = dt.datetime.combine(day, dt.time(9), past.JST)
    now = aware_utc(clock())
    seal = relative_bundle["seal"]
    past.require(seal["day"] == day.isoformat()
                 and aware_utc(seal["inputs_durable_at"]) <= min(now, cutoff), "SK_MORNING_SEAL_UNAVAILABLE")
    context = seal["context"]
    metadata = activation["sk_formal_base"]
    base = _document(metadata["manifest_path"], metadata["file_sha"])
    past.require(
        Path(metadata["manifest_path"]).is_relative_to(RELEASE_ROOT)
        and base["status"] == STATUS and base["receipt_sha"] == metadata["receipt_sha"]
        and base["source_contract_sha"] == past.CONTRACT_SHA
        and base["past_base_bundle"] == activation["past_base_bundle"]
        and base["through"] == past.BASE_THROUGH.isoformat()
        and aware_utc(base["originals_observed_at"]) <= aware_utc(base["available_at"]) <= min(now, cutoff)
        and base["features_file_sha"] == io.file_sha(features.__file__)
        and Path(base["frame_path"]).parent == Path(metadata["manifest_path"]).parent
        and io.file_sha(base["frame_path"]) == base["frame_file_sha"],
        "SK_SED_BASE_UNAVAILABLE",
    )
    morning = context["morning_metadata"]
    inputs, _ = relative._proof(morning)
    kyi_sha = inputs["kyi_member"]["member_sha256"]
    past.require(kyi_sha == entry["raw_sha256"]["KYI"], "SK_ENTRY_KYI_BYTES_DIFFER")
    kyi = features.decode_kyi(inputs["blobs"][kyi_sha], day)
    horses = set(kyi.horse_id)
    sed_pieces = [pd.read_parquet(base["frame_path"], filters=[("horse_id", "in", sorted(horses))])]
    source_bases = [sed_pieces[0][KEYS]]
    history = relative_bundle["history"].raw_rows
    verified_past = _document(context["past_metadata"]["manifest_path"], context["past_metadata"]["file_sha"])
    source_metadata = verified_past["audit"]["source_metadata"]
    required = past.required_days(activation, day)
    past.require(set(source_metadata) == {d.isoformat() for d in required}, "SK_FORMAL_COVERAGE_INCOMPLETE")
    sources = {}
    for source_day in required:
        stamp = source_day.isoformat()
        source = source_metadata[stamp]
        doc = _document(source["manifest_path"], source["file_sha"])
        past.require(doc["receipt_sha"] == source["receipt_sha"] and doc["data_date"] == stamp
                     and seal["input_files"].get(doc["member_path"]) == doc["member_sha"]
                     and aware_utc(doc["processed_at"]) <= min(now, cutoff)
                     and io.file_sha(doc["member_path"]) == doc["member_sha"], "SK_FORMAL_MEMBER_UNAVAILABLE")
        # The loaded 191 relative seal already replayed the formal archive and
        # checked the full field against the authorized native identity history.
        facts = features.decode_sed(io.regular(doc["member_path"]).read_bytes(), source_day)
        selected = history.loc[history.race_date.astype(str).eq(stamp) & history.horse_id.isin(horses), KEYS]
        sed_pieces.append(facts.loc[facts.horse_id.isin(horses)])
        source_bases.append(selected)
        sources[stamp] = doc["receipt_sha"]
    return {
        "kyi_rows": kyi,
        "sed_rows": pd.concat(sed_pieces, ignore_index=True),
        "source_base": pd.concat(source_bases, ignore_index=True),
        "day": day,
        "proof": {
            "relative_receipt_sha": seal["receipt_sha"],
            "kyi_member_sha": kyi_sha,
            "sed_base_receipt_sha": base["receipt_sha"],
            "formal_source_receipts": sources,
            "morning_inputs_durable_at": seal["inputs_durable_at"],
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--activation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(build_base(io.read(args.activation), args.out))


if __name__ == "__main__":
    main()
