"""219 第 2 段 b: 版の選び方(annual_vintage219)。第 1 段(延長の記録)を当てた木で動く。今の木では飛ばす。"""

from __future__ import annotations

import datetime as dt
import json

import pytest

X = pytest.importorskip("horseracing_eval.vintage_extension219")

from horseracing_eval import annual_vintage219 as A  # noqa: E402
from horseracing_eval.source_exclusive180 import SourceNotReady, digest  # noqa: E402

D = dt.date


def base_activation():
    return {
        "model_year": 2026,
        "serving_from": "2026-11-09",
        "serving_through": "2026-12-31",
        "quality_file_sha": "a" * 64,
        **{k: {"k": k} for k in X.MODEL_KEYS if k != "quality_file_sha"},
    }


def extended(activation, tmp_path, expires=D(2027, 2, 28)):
    evidence = tmp_path / "extension-evidence.json"
    evidence.write_text("{}")
    record = X.build(
        activation, authorized_on=D(2026, 12, 20), expires=expires, evidence_path=evidence
    )
    return {**activation, X.KEY: record}


def manifest(tmp_path, activation, status="COMPLETE"):
    doc = {
        "schema_version": A.MANIFEST_SCHEMA,
        "serving_year": 2027,
        "data_through": "2026-11-08",
        "reused_from_activation": {"quality_file_sha": activation["quality_file_sha"]},
        "status": status,
    }
    doc["annual_sha"] = digest(doc)
    path = tmp_path / "annual-2027.json"
    path.write_text(json.dumps(doc))
    return path, doc


def with_annual(activation, tmp_path, first=D(2027, 2, 6), status="COMPLETE"):
    path, doc = manifest(tmp_path, activation, status)
    evidence = tmp_path / "annual-evidence.json"
    evidence.write_text("{}")
    record = A.build(
        activation,
        authorized_on=first - dt.timedelta(days=1),
        effective_from=first,
        manifest_path=path,
        manifest_doc=doc,
        evidence_path=evidence,
    )
    return {**activation, A.KEY: record}


def test_without_a_record_nothing_changes(tmp_path):
    act = base_activation()
    assert A.validate(act) is None
    assert A.vintage_for_day(act, D(2026, 12, 27)) == A.REGISTERED
    with pytest.raises(SourceNotReady):
        A.vintage_for_day(act, D(2027, 1, 4))
    ext = extended(act, tmp_path)
    assert A.vintage_for_day(ext, D(2027, 1, 4)) == A.EXTENDED
    assert A.last_day(ext) == D(2027, 2, 28)
    assert A.audit(ext, D(2027, 1, 4)) is None


def test_switch_day_boundary(tmp_path):
    act = with_annual(extended(base_activation(), tmp_path), tmp_path)
    assert A.vintage_for_day(act, D(2026, 12, 27)) == A.REGISTERED
    assert A.vintage_for_day(act, D(2027, 2, 5)) == A.EXTENDED
    assert A.vintage_for_day(act, D(2027, 2, 6)) == A.ANNUAL
    assert A.vintage_for_day(act, D(2027, 12, 31)) == A.ANNUAL
    with pytest.raises(SourceNotReady):
        A.vintage_for_day(act, D(2028, 1, 1))
    assert A.last_day(act) == D(2027, 12, 31)
    audit = A.audit(act, D(2027, 2, 6))
    assert audit["model_vintage"] == 2027 and audit["quality_claimed_for_serving_year"] is False
    assert A.audit(act, D(2027, 2, 5)) is None


def test_mixing_vintages_is_refused(tmp_path):
    act = with_annual(extended(base_activation(), tmp_path), tmp_path)
    assert A.require_vintage(act, D(2027, 2, 5), A.EXTENDED) == A.EXTENDED
    assert A.require_vintage(act, D(2026, 12, 20), A.REGISTERED) == A.REGISTERED
    assert A.require_vintage(act, D(2027, 2, 6), A.ANNUAL) == A.ANNUAL
    for day, used in (
        (D(2027, 2, 6), A.EXTENDED),
        (D(2027, 2, 6), A.REGISTERED),
        (D(2027, 2, 5), A.ANNUAL),
        (D(2026, 12, 20), A.ANNUAL),
    ):
        with pytest.raises(SourceNotReady, match="ANNUAL_VINTAGE_MIXED"):
            A.require_vintage(act, day, used)


def test_a_gap_after_the_extension_is_refused(tmp_path):
    ext = extended(base_activation(), tmp_path, expires=D(2027, 1, 31))
    assert A.validate(with_annual(ext, tmp_path, first=D(2027, 2, 1)))
    with pytest.raises(SourceNotReady, match="ANNUAL_VINTAGE_LEAVES_A_GAP"):
        with_annual(ext, tmp_path, first=D(2027, 2, 2))
    with pytest.raises(SourceNotReady, match="ANNUAL_VINTAGE_LEAVES_A_GAP"):
        with_annual(base_activation(), tmp_path, first=D(2027, 1, 2))


def test_manifest_must_be_complete(tmp_path):
    with pytest.raises(SourceNotReady, match="ANNUAL_VINTAGE_INVALID"):
        with_annual(extended(base_activation(), tmp_path), tmp_path, status="PENDING_G3")


def test_altered_record_stops_2026_days_too(tmp_path):
    act = with_annual(extended(base_activation(), tmp_path), tmp_path)
    bad = {**act, A.KEY: {**act[A.KEY], "effective_from": "2027-01-10"}}
    for day in (D(2026, 12, 20), D(2027, 2, 6)):
        with pytest.raises(SourceNotReady, match="ANNUAL_VINTAGE_INVALID"):
            A.vintage_for_day(bad, day)


def test_bound_to_the_model_set_it_replaces(tmp_path):
    act = with_annual(extended(base_activation(), tmp_path), tmp_path)
    other = {**act, "jrdb_sk_adoption": {"k": "other"}}
    with pytest.raises(SourceNotReady):
        A.vintage_for_day(other, D(2027, 2, 6))
    quality = {**act, "quality_file_sha": "b" * 64}
    with pytest.raises(SourceNotReady):
        A.vintage_for_day(quality, D(2027, 2, 6))


def test_changed_manifest_file_is_caught_at_release(tmp_path):
    act = with_annual(extended(base_activation(), tmp_path), tmp_path)
    assert A.validate(act, check_evidence=True)
    (tmp_path / "annual-2027.json").write_text("{}")
    with pytest.raises(SourceNotReady, match="ANNUAL_VINTAGE_EVIDENCE_CHANGED"):
        A.validate(act, check_evidence=True)
