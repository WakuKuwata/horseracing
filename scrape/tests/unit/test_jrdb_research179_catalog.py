from horseracing_scrape.jrdb.layout import all_layouts
from horseracing_scrape.jrdb.research179.catalog import build_catalog, summarize_inventory


def test_catalog_has_every_existing_unused_declaration_and_new_sources():
    catalog = build_catalog()
    keys = {(x["kind"], x["field_name"]) for x in catalog}
    expected = {
        (lay.kind, f.name)
        for lay in all_layouts()
        for f in lay.fields
        if f.target in {"skip", "canonical_only"}
    }
    assert len(expected) == 154
    assert expected <= keys
    assert {"CYB", "CHA", "SKB"} <= {x["kind"] for x in catalog}
    for item in catalog:
        assert {
            "source",
            "meaning",
            "unit_status",
            "availability",
            "storage_status",
            "feature_permission",
            "missing_policy",
        } <= item.keys()


def test_empty_inventory_is_unmeasured_not_zero_coverage():
    out = summarize_inventory([])
    assert out["CYB"]["status"] == "NOT_FETCHED"
    assert out["CYB"]["coverage"] is None


def test_inventory_separates_yearly_raw_presence_and_semantic_validity():
    out = summarize_inventory(
        [
            {
                "kind": "KYI",
                "race_id": "202605040101",
                "raw_field_codes": {"blinker_code": "9"},
                "validated_values": {"blinker_code": None},
                "field_missing_reasons": {"blinker_code": "INVALID"},
            },
            {
                "kind": "KYI",
                "race_id": "202505040101",
                "raw_field_codes": {"blinker_code": "1"},
                "validated_values": {"blinker_code": "1"},
            },
        ]
    )
    assert out["KYI"]["by_year"]["2026"]["nonblank_rates"]["blinker_code"] == 1
    assert out["KYI"]["by_year"]["2026"]["semantically_valid"] == {}
    assert out["KYI"]["by_year"]["2025"]["semantic_rates"]["blinker_code"] == 1
