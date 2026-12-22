import json

from horseracing_api import roi_loop as r


def item(**kw):
    base = {"id": "R5_X21@tyb", "round": 5, "code": "X21", "description": "馬連", "angle": "券種", "bet_type": "quinella",
            "timing": "tyb", "roi": 1.155, "roi_ci_low": 0.84, "roi_ci_high": 1.5, "races": 1683, "race_share": 0.16,
            "bets": 2119, "hits": 67, "hit_races": 67, "few_hits": True, "roi_without_top10": 0.72,
            "yearly_roi": [1.18, 1.04, 1.26], "chance_by_luck": 0.18, "dev_roi": 1.64, "status": "not_adopted",
            "reasons": ["chance_not_excluded", "too_few_hits"]}
    return base | kw


def body(items):
    return {"schema_version": r.SCHEMA_VERSION, "generated_at": "2026-12-11T10:00:00+00:00", "ledger_sha256": "ab",
            "period": {"start": "2023-11-09", "end": "2026-11-08"}, "period_races": 10383, "tried": 58, "adopted": 0,
            "baseline_roi": 0.79, "items": items}


def test_missing_file_is_typed_unavailable(tmp_path):
    out = r.read_display(tmp_path / "none.json")
    assert out.status == "unavailable" and out.reason == "not_generated" and out.items == []


def test_reads_items_and_empty_list_is_available(tmp_path):
    p = tmp_path / "d.json"
    p.write_text(json.dumps(body([item()]), ensure_ascii=False))
    out = r.read_display(p)
    assert out.status == "available" and out.items[0].hit_races == 67 and out.tried == 58
    p.write_text(json.dumps(body([])))
    out = r.read_display(p)
    assert out.status == "available" and out.items == []


def test_roi_exactly_100_is_listed_but_below_is_rejected(tmp_path):
    p = tmp_path / "d.json"
    p.write_text(json.dumps(body([item(roi=1.0)])))
    assert r.read_display(p).status == "available"
    p.write_text(json.dumps(body([item(roi=0.999)])))
    assert r.read_display(p).reason == "invalid_file"


def test_corrupt_unknown_version_or_unknown_reason_fails_closed(tmp_path):
    p = tmp_path / "d.json"
    p.write_text("{")
    assert r.read_display(p).reason == "invalid_file"
    p.write_text(json.dumps(body([item()]) | {"schema_version": "roi-loop-display-v2"}))
    assert r.read_display(p).reason == "invalid_file"
    p.write_text(json.dumps(body([item(reasons=["mystery"])])))
    assert r.read_display(p).reason == "invalid_file"
    p.write_text(json.dumps(body([item(timing="final")])))
    assert r.read_display(p).reason == "invalid_file"
