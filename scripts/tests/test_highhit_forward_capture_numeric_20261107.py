"""Limited numeric-serialization repair; no DB access or native model inference."""
from __future__ import annotations

import ast
import copy
import datetime as dt
from decimal import Decimal
import hashlib
import importlib.util
from pathlib import Path
import textwrap

import numpy as np
import pandas as pd
from pandas.io.sql import _convert_arrays_to_dataframe
import pyarrow as pa
import pytest

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT/"scripts/roi_explore/highhit_forward_capture_20261107/run.py"
RETRY = CORE.with_name("retry01.py")
SPEC = importlib.util.spec_from_file_location("highhit_forward_numeric_retry_test", RETRY)
R = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(R)
EXPECTED_CORE_SHA = "31ad71f5d1be979a23b85378503cbb647e63cbcfa2180c07af36f03cd2c50f21"
EXPECTED_CONTRACT_SHA = "440e7b54df5887c7e3548a3ed55de44fc949c089edcaf02d04ab3987efc7a023"
NUMERIC = ("jockey_weight", "weight", "weight_diff", "odds", "place_odds_low", "place_odds_high")
RAW_EXPRESSION = '''publish(out/"raw-target-sql-before-coercion.json", {
    "recipe": C.RECIPE, "proof": proof, "targets": targets, "rejected": rejected, "sql": ledger,
    "decimal_encoding": "C.encode exact numeric Decimal strings before DataFrame conversion",
    "numeric_conversion": "pandas.DataFrame.from_records(coerce_float=True), same contract as read_sql",
    "static_and_price_comparisons_use_original_sql_dicts": True,
    "new_fits": 0,
})'''


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def derivation_proof():
    """Reverse precisely two constructor changes and one known raw-only publication."""
    expected_raw = ast.parse(textwrap.dedent(RAW_EXPRESSION)).body[0]
    source = ast.parse(RETRY.read_text())
    restored, removed = [], []
    fn = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == "first_snapshot")

    class Restore(ast.NodeTransformer):
        def visit_Expr(self, node):
            if ast.dump(node, include_attributes=False) == ast.dump(expected_raw, include_attributes=False):
                removed.append(True)
                return None
            return self.generic_visit(node)

        def visit_Assign(self, node):
            if (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id in {"target_races", "target_entries"}):
                call = node.value
                assert isinstance(call, ast.Call)
                assert ast.dump(call.func, include_attributes=False) == ast.dump(ast.parse("pd.DataFrame.from_records").body[0].value, include_attributes=False)
                assert len(call.keywords) == 1 and call.keywords[0].arg == "coerce_float"
                assert isinstance(call.keywords[0].value, ast.Constant) and call.keywords[0].value.value is True
                call.func = ast.parse("pd.DataFrame").body[0].value
                call.keywords = []
                restored.append(node.targets[0].id)
            return self.generic_visit(node)

    Restore().visit(fn)
    assert sorted(restored) == ["target_entries", "target_races"] and len(removed) == 1
    unchanged = ast.dump(source, include_attributes=False) == ast.dump(ast.parse(CORE.read_text()), include_attributes=False)
    assert unchanged
    return {"status": "PASS", "original_core_sha256": sha(CORE), "retry_source_sha256": sha(RETRY),
            "constructor_changes": sorted(restored), "raw_publications_added": len(removed),
            "all_other_module_ast_identical": unchanged}


def records():
    return [{"horse_id": "000001", **dict(zip(NUMERIC, map(Decimal, ["55", "480", "0", "2.6", "1.2", "1.8"])))},
            {"horse_id": "000002", **dict(zip(NUMERIC, [Decimal("55.5"), None, Decimal("-2"), Decimal("13.4"), None, None]))}]


def reference_sql_frame(rows):
    columns = list(rows[0])
    return _convert_arrays_to_dataframe([tuple(row[c] for c in columns) for row in rows], columns, coerce_float=True)


def test_original_core_and_contract_are_unchanged_and_derivation_exact():
    assert sha(CORE) == EXPECTED_CORE_SHA
    assert sha(CORE.with_name("contract.py")) == EXPECTED_CONTRACT_SHA
    assert derivation_proof()["all_other_module_ast_identical"]


def test_old_failure_reproduced_and_all_numeric_columns_roundtrip(tmp_path):
    historical = pd.DataFrame([{"horse_id": "history", **{c: float(i+1) for i, c in enumerate(NUMERIC)}}])
    old = pd.concat([historical, pd.DataFrame(records())], ignore_index=True)
    with pytest.raises(pa.ArrowInvalid, match="Decimal"):
        old.to_parquet(tmp_path/"expected-old-failure.parquet", index=False)
    converted = pd.DataFrame.from_records(records(), coerce_float=True)
    fixed = pd.concat([historical, converted], ignore_index=True)
    assert all(str(fixed[c].dtype) == "float64" for c in NUMERIC)
    R.publish_frame(tmp_path/"new.parquet", fixed)
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path/"new.parquet"), fixed)


def test_constructor_matches_the_actual_read_sql_coerce_float_path():
    target = pd.DataFrame.from_records(records(), coerce_float=True)
    reference = reference_sql_frame(records())
    pd.testing.assert_frame_equal(target, reference)
    assert target.horse_id.tolist() == ["000001", "000002"]


def test_missing_values_are_preserved_not_imputed():
    target = pd.DataFrame.from_records(records(), coerce_float=True)
    assert pd.isna(target.loc[1, "weight"])
    assert pd.isna(target.loc[1, "place_odds_low"])
    assert pd.isna(target.loc[1, "place_odds_high"])
    assert target.loc[1, "weight_diff"] == -2


def test_raw_decimal_dicts_and_comparison_digest_are_unchanged(tmp_path):
    raw = records()
    before = copy.deepcopy(raw)
    before_digest = R.C.digest(raw)
    R.publish(tmp_path/"raw.json", {"targets": raw, "clock": dt.datetime.now(dt.timezone.utc)})
    pd.DataFrame.from_records(raw, coerce_float=True)
    assert raw == before and R.C.digest(raw) == before_digest
    import json
    saved = json.loads((tmp_path/"raw.json").read_text())["targets"]
    for original, preserved in zip(raw, saved):
        assert original["horse_id"] == preserved["horse_id"]
        for column in NUMERIC:
            if original[column] is None:
                assert preserved[column] is None
            else:
                assert Decimal(preserved[column]) == original[column]


def test_raw_capture_precedes_both_constructors():
    fn = next(n for n in ast.parse(RETRY.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "first_snapshot")
    expected = ast.dump(ast.parse(textwrap.dedent(RAW_EXPRESSION)).body[0], include_attributes=False)
    blocks = [n.body for n in ast.walk(fn) if isinstance(n, ast.Try)
              and any(ast.dump(x, include_attributes=False) == expected for x in n.body)]
    assert len(blocks) == 1
    block = blocks[0]
    publication = next(i for i, n in enumerate(block) if ast.dump(n, include_attributes=False) == expected)
    constructors = []
    for i, node in enumerate(block):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in {"target_races", "target_entries"} for t in node.targets):
            assert publication < i
            constructors.append(i)
    assert len(constructors) == 2


def test_integer_and_all_null_target_columns_follow_read_sql_contract():
    raw = [{"id": "0001", "integer": 3, "unknown": None, "numeric": Decimal("1.1")},
           {"id": "0002", "integer": None, "unknown": None, "numeric": None}]
    pd.testing.assert_frame_equal(pd.DataFrame.from_records(raw, coerce_float=True), reference_sql_frame(raw))


def test_static_model_input_matches_original_serving_sql_numeric_semantics():
    from horseracing_features.loader import Frames
    from horseracing_features.static_features import build_static_features
    day = dt.date(2026, 11, 7)
    race_records = [{"race_id": "202605050110", "race_date": day, "venue_code": "05", "distance": 1600,
                     "track_type": "芝", "going": "良", "weather": "晴", "race_class": "1勝", "race_number": 10,
                     "prize_money": 800}]
    entry_records = [{"race_id": "202605050110", "horse_id": f"00000{i}", "age": 3, "sex": "牡",
                      "frame": i//2+1, "horse_number": i+1, "jockey_id": f"j{i}", "trainer_id": f"t{i}",
                      "weight": Decimal(str(480+i)), "weight_diff": Decimal("0"),
                      "jockey_weight": Decimal(str(55+i%2)), "entry_status": "started"} for i in range(6)]
    horses = pd.DataFrame({"horse_id": [r["horse_id"] for r in entry_records], "sire_line": ["s"]*6, "damsire_line": ["d"]*6})
    def built(constructor):
        races = constructor(race_records)
        races["race_date"] = pd.to_datetime(races.race_date)
        frame = Frames(races, constructor(entry_records), pd.DataFrame(), horses)
        values = build_static_features(frame)
        values[[k for k in R.C.WEIGHT_MASK if k in values]] = np.nan
        return values
    actual = built(lambda rows: pd.DataFrame.from_records(rows, coerce_float=True))
    expected = built(reference_sql_frame)
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.carried_weight.tolist() == [55., 56., 55., 56., 55., 56.]
    assert actual.weight.isna().all() and actual.carried_weight_ratio.isna().all()
