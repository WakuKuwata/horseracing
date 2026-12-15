"""The controlled v2 opens exactly one immutable registered-source edge."""

import copy
import json

import pytest

from scripts.jrdb_clr_update195 import dataset as D, reuse as V1, reuse_v2 as V2


def metadata():
    return (
        json.loads(V2.GUARD.read_bytes()),
        json.loads(V2.SUPPLEMENT.read_bytes()),
        json.loads(V2.REG_PATHS["182"].read_bytes()),
    )


def call(before, supplement, reg, **kwargs):
    values = {
        "parent_guard_file_sha": V2.GUARD_SHA,
        "registration_file_sha": before["protected_files"][str(V2.REG_PATHS["182"])],
    }
    values.update(kwargs)
    return V2.extended_protection(before, supplement, reg, **values)


def test_actual_sealed_metadata_opens_one_edge_and_leaves54_mapping_unchanged():
    before, supplement, reg = metadata()
    assert D.file_sha(V2.SUPPLEMENT) == V2.SUPPLEMENT_SHA
    old = copy.deepcopy(before)
    extended = call(before, supplement, reg)
    assert before == old
    assert len(extended) == 17921
    assert {
        k: v for k, v in extended.items() if k not in before["protected_files"]
    } == supplement["additional_files"]
    assert V1.jobs() == V2.jobs() and len(V2.jobs()) == 54
    descriptors = {f"{s}:{rid}": job for s, rid, job in V2.jobs()}
    assert V1.saved_parents(descriptors) == V2.saved_parents(descriptors)


@pytest.mark.parametrize(
    "change",
    [
        "extra_edge",
        "edge_path",
        "edge_hash",
        "reg_path",
        "reg_hash",
        "reg_seal",
        "descriptor",
        "registered_path",
        "registered_hash",
        "parent_path",
        "parent_hash",
        "parent_seal",
        "old_count",
        "extended_count",
    ],
)
def test_resealed_altered_edge_or_registration_is_rejected(change):
    before, supplement, reg = metadata()
    path = next(iter(supplement["additional_files"]))
    if change == "extra_edge":
        supplement["additional_files"]["/tmp/unrelated"] = "0" * 64
    elif change == "edge_path":
        supplement["additional_files"] = {
            "/tmp/changed": supplement["additional_files"][path]
        }
    elif change == "edge_hash":
        supplement["additional_files"][path] = "0" * 64
    elif change in {"reg_path", "reg_hash", "reg_seal"}:
        field = {
            "reg_path": "registration_path",
            "reg_hash": "registration_file_sha",
            "reg_seal": "registration_sha",
        }[change]
        supplement["provenance"][field] = "different"
    elif change == "descriptor":
        supplement["provenance"]["descriptor"]["rows"] += 1
    elif change in {"registered_path", "registered_hash"}:
        reg["dataset"]["C112"][
            "path" if change == "registered_path" else "file_sha"
        ] = "different"
        reg["registration_sha"] = D.identity(
            {k: v for k, v in reg.items() if k != "registration_sha"}
        )
    elif change in {"parent_path", "parent_hash", "parent_seal"}:
        field = {
            "parent_path": "parent_guard_path",
            "parent_hash": "parent_guard_file_sha",
            "parent_seal": "parent_guard_sha",
        }[change]
        supplement[field] = "different"
    else:
        supplement[
            "old_guard_count" if change == "old_count" else "extended_count"
        ] += 1
    supplement["supplement_sha"] = D.identity(
        {k: v for k, v in supplement.items() if k != "supplement_sha"}
    )
    with pytest.raises(ValueError, match="EXACT_ONE_REGISTERED_EDGE"):
        call(before, supplement, reg)


def test_wrong_actual_parent_guard_or_registration_physical_hash_is_rejected():
    before, supplement, reg = metadata()
    for kwargs in (
        {"parent_guard_file_sha": "0" * 64},
        {"registration_file_sha": "0" * 64},
    ):
        with pytest.raises(ValueError, match="EXACT_ONE_REGISTERED_EDGE"):
            call(before, supplement, reg, **kwargs)
