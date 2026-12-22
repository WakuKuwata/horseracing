import copy
import pytest
from scripts.jrdb_text_probe189 import pilot as P


def blank():
    return {key: {"value": None, "evidence": None} for key in P.FIELDS}


def test_unknown_is_null_and_explicit_false_has_evidence():
    result = blank()
    assert P.validate(result, "普通の文") == result
    result["interference"] = {"value": False, "evidence": "不利なし"}
    assert P.validate(result, "全馬不利なし。") == result


@pytest.mark.parametrize("bad", [0, 1, "false", [], {}])
def test_boolean_coercion_forbidden(bad):
    result = blank()
    result["interference"] = {"value": bad, "evidence": "不利なし"}
    with pytest.raises(P.T.TransformRefused):
        P.validate(result, "全馬不利なし。")


def test_non_verbatim_and_null_claims_rejected():
    for value, evidence in ((True, "接触"), (None, "不利なし"), (False, None)):
        result = copy.deepcopy(blank())
        result["interference"] = {"value": value, "evidence": evidence}
        with pytest.raises(P.T.TransformRefused):
            P.validate(result, "不利なし")
