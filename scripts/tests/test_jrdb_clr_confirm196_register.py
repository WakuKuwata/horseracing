"""Failed, fitted, changed or unsealed test evidence cannot authorize a registration."""
import pytest

from scripts.jrdb_clr_confirm196 import common as C, register as R


@pytest.mark.parametrize("damage", [None, "failed", "native_fit", "empty", "source_changed", "seal"])
def test_only_unchanged_zero_fit_pass_evidence_is_accepted(tmp_path, damage):
    root = tmp_path.resolve()
    source = root/"source.py"
    source.write_text("fixed study196 source\n")
    value = {"status": "PASS", "actual_native_fit_operations": 0,
             "physical_references": {str(source): C.sha(source)}}
    if damage == "failed":
        value["status"] = "FAIL"
    elif damage == "native_fit":
        value["actual_native_fit_operations"] = 1
    elif damage == "empty":
        value["physical_references"] = {}
    store = C.ArtifactStore(root)
    C.write_sealed(store, "unit.json", value, "evidence_sha")
    if damage == "source_changed":
        source.write_text("changed\n")
    elif damage == "seal":
        p = root/"unit.json"
        p.write_text(p.read_text().replace('"status":"PASS"', '"status":"FAIL"'))
    if damage is None:
        R.validate_unit_evidence([root/"unit.json"])
    else:
        with pytest.raises(ValueError):
            R.validate_unit_evidence([root/"unit.json"])


def test_empty_evidence_cannot_register():
    with pytest.raises(ValueError, match="UNIT_EVIDENCE_REQUIRED"):
        R.validate_unit_evidence([])
