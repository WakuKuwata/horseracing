from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "scripts/roi_explore/highhit_calibrated_market_20261107/run.py"
RETRY = OLD.with_name("retry01.py")
SPEC = importlib.util.spec_from_file_location("highhit_calibrated_market_identity", RETRY)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)
FIXTURE_SPEC = importlib.util.spec_from_file_location("highhit_calibrated_market_fixture", Path(__file__).with_name("test_highhit_calibrated_market_20261107.py"))
fixture = importlib.util.module_from_spec(FIXTURE_SPEC)
FIXTURE_SPEC.loader.exec_module(fixture)


def inputs_with_known_bad_race():
    source, _, raw = fixture.inputs()
    bad = pd.DataFrame([{"race_id": "202504040407", "horse_id": horse, "horse_number": number,
                         "race_date": "2025-10-26", "year": 2025, "odds": 10., "q": 1/16,
                         "won": int(number == 1), "race_ok": True, "dead_heat": False,
                         "p_ens": .1, "p_calibrated_q_ens": 1/16}
                        for horse, number in sorted(m.KNOWN_BAD_FIELD, key=lambda v: (v[1], v[0]))])
    next_year = source.iloc[:6].copy()
    next_year["race_id"] = "202601010101"
    next_year["race_date"] = "2026-01-04"
    next_year["year"] = 2026
    source = pd.concat([source, bad, next_year], ignore_index=True)
    bad_raw = bad.drop(columns=["p_ens", "p_calibrated_q_ens"]).assign(field_size=16)
    next_raw = next_year.drop(columns=["p_ens", "p_calibrated_q_ens"]).assign(field_size=6)
    raw = pd.concat([raw, bad_raw, next_raw], ignore_index=True)
    recipes = {}
    for year, part in source.groupby("year"):
        train = raw.loc[raw.year.lt(year)]
        recipes[str(year)] = {"training_min": train.race_date.min(), "training_max": train.race_date.max(),
                              "training_races": train.race_id.nunique(), "training_horses": len(train),
                              "application_min": part.race_date.min(), "application_max": part.race_date.max(),
                              "application_races": part.race_id.nunique(),
                              "fits": {m.MODEL: {"success": True, "coefficients": [.5, .5]}}}
    return source, recipes, raw


def ast_evidence():
    original = ast.parse(OLD.read_text())
    retry = ast.parse(RETRY.read_text())
    def dump(tree):
        return ast.dump(tree, include_attributes=False)
    added_definitions = {"known_bad_identity_matches", "unexpected_duplicate_numbers", "exclude_invalid_identity_race"}
    added_constants = {"KNOWN_BAD_RACE", "KNOWN_BAD_DATE", "KNOWN_BAD_FIELD"}
    old_functions = {node.name: node for node in original.body if isinstance(node, ast.FunctionDef)}
    new_functions = {node.name: node for node in retry.body if isinstance(node, ast.FunctionDef)}
    assert set(new_functions)-set(old_functions) == added_definitions
    unchanged = [name for name in old_functions if name not in {"prepare", "main"}]
    assert all(dump(old_functions[name]) == dump(new_functions[name]) for name in unchanged)

    class RestoreGuard(ast.NodeTransformer):
        changes = 0

        def visit_Call(self, node):
            if isinstance(node.func, ast.Name) and node.func.id == "unexpected_duplicate_numbers":
                assert dump(node) == dump(ast.parse("unexpected_duplicate_numbers(frame)", mode="eval").body)
                self.changes += 1
                return ast.parse('frame.duplicated(["race_id", "horse_number"]).any()', mode="eval").body
            return self.generic_visit(node)

    restored_prepare = copy.deepcopy(new_functions["prepare"])
    guard = RestoreGuard()
    restored_prepare = guard.visit(restored_prepare)
    assert guard.changes == 1 and dump(restored_prepare) == dump(old_functions["prepare"])

    main = copy.deepcopy(new_functions["main"])
    removal = {dump(ast.parse('original_frame = frame').body[0]),
               dump(ast.parse('frame, identity_quality = exclude_invalid_identity_race(frame)').body[0]),
               dump(ast.parse('summary["cohorts"]["alloriginal"]["identity_scope"] = identity_quality["alloriginal_sensitivity_scope"]').body[0])}
    found = {dump(node) for node in main.body if dump(node) in removal}
    assert found == removal
    main.body = [node for node in main.body if dump(node) not in removal]

    class RestoreMetadata(ast.NodeTransformer):
        renamed = 0
        removed_keys = []

        def visit_Name(self, node):
            if node.id == "original_frame":
                self.renamed += 1
                return ast.Name(id="frame", ctx=node.ctx)
            return node

        def visit_Dict(self, node):
            remove = [i for i, key in enumerate(node.keys) if isinstance(key, ast.Constant)
                      and key.value in {"identity_quality", "evaluation_races"}]
            self.removed_keys.extend(node.keys[i].value for i in remove)
            node.keys = [key for i, key in enumerate(node.keys) if i not in remove]
            node.values = [value for i, value in enumerate(node.values) if i not in remove]
            return self.generic_visit(node)

    metadata = RestoreMetadata()
    main = metadata.visit(main)
    assert metadata.renamed == 3 and sorted(metadata.removed_keys) == ["evaluation_races", "identity_quality"]
    assert dump(main) == dump(old_functions["main"])
    canonical = []
    for node in retry.body:
        if isinstance(node, ast.FunctionDef):
            if node.name in added_definitions:
                continue
            if node.name == "prepare":
                node = restored_prepare
            elif node.name == "main":
                node = main
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in added_constants:
                continue
        canonical.append(node)
    retry.body = canonical
    assert dump(retry) == dump(original)
    return {"status": "PASS", "original_source_sha256": hashlib.sha256(OLD.read_bytes()).hexdigest(),
            "retry_source_sha256": hashlib.sha256(RETRY.read_bytes()).hexdigest(),
            "unchanged_functions": unchanged, "prepare_changes": "exactly one duplicate-number predicate",
            "main_changes": "exclude entire known race after provenance and before evaluate; metadata only",
            "added_identity_helpers": sorted(added_definitions), "scientific_module_equal_after_allowed_normalization": True}


def test_static_derivative_has_only_allowed_ast_changes():
    evidence = ast_evidence()
    assert evidence["status"] == "PASS"
    assert evidence["original_source_sha256"] == "e98995d8f3c763a14edc403d63e083b2eb92fb4d3cd6bbd613e1c5f388302986"


def test_original_full_recipe_is_verified_before_identity_exclusion():
    source, recipes, raw = inputs_with_known_bad_race()
    prepared, reconstruction = m.prepare(source, recipes, raw)
    assert len(prepared) == 46 and prepared.race_id.nunique() == 6
    assert reconstruction["2025"]["application_races"] == 3
    assert reconstruction["2026"]["training_horses"] == 52
    clean, quality = m.exclude_invalid_identity_race(prepared)
    assert len(clean) == 30 and clean.race_id.nunique() == 5
    assert not clean.race_id.eq(m.KNOWN_BAD_RACE).any()
    assert not clean.duplicated(["race_id", "horse_number"]).any()
    assert quality["excluded_rows"] == 16 and quality["original_2026_coefficient_training_contains_excluded_race"]
    columns = [*m.KEYS, "p_calibrated_q_ens", "p_ens", "q", "closing_win_odds", "win_return_yen"]
    unchanged = prepared.loc[~prepared.race_id.eq(m.KNOWN_BAD_RACE), columns].reset_index(drop=True)
    assert clean[columns].equals(unchanged)
    summary, bets, _, _, _, _ = m.evaluate(clean, b=20)
    assert summary["cohorts"]["alloriginal"]["races"] == 5
    assert not bets.race_id.eq(m.KNOWN_BAD_RACE).any()


@pytest.mark.parametrize("fault", ["race", "date", "alias", "other_identity", "extra_duplicate"])
def test_any_unknown_duplicate_or_known_field_change_is_rejected(fault):
    source, recipes, raw = inputs_with_known_bad_race()
    if fault == "race":
        source.loc[source.race_id.eq(m.KNOWN_BAD_RACE), "race_id"] = "202504040408"
        raw.loc[raw.race_id.eq(m.KNOWN_BAD_RACE), "race_id"] = "202504040408"
    elif fault == "date":
        source.loc[source.race_id.eq(m.KNOWN_BAD_RACE), "race_date"] = "2025-10-25"
        raw.loc[raw.race_id.eq(m.KNOWN_BAD_RACE), "race_date"] = "2025-10-25"
    elif fault == "alias":
        source.loc[source.horse_id.eq("nk:2022106098"), "horse_id"] = "nk:2022106099"
        raw.loc[raw.horse_id.eq("nk:2022106098"), "horse_id"] = "nk:2022106099"
    elif fault == "other_identity":
        source.loc[source.horse_id.eq("2022110125"), "horse_id"] = "unexpected"
        raw.loc[raw.horse_id.eq("2022110125"), "horse_id"] = "unexpected"
    else:
        source.loc[1, "horse_number"] = source.loc[0, "horse_number"]
        raw.loc[raw.race_id.eq(source.race_id.iloc[1]) & raw.horse_id.eq(source.horse_id.iloc[1]), "horse_number"] = source.horse_number.iloc[0]
    with pytest.raises(ValueError, match="Invalid saved started identity"):
        m.prepare(source, recipes, raw)


def test_removing_the_race_before_provenance_is_not_allowed():
    source, recipes, raw = inputs_with_known_bad_race()
    early_removed = source.loc[~source.race_id.eq(m.KNOWN_BAD_RACE)]
    with pytest.raises(ValueError, match="application population"):
        m.prepare(early_removed, recipes, raw)
    prepared, _ = m.prepare(source, recipes, raw)
    with pytest.raises(ValueError, match="Known identity exclusion differs"):
        m.exclude_invalid_identity_race(prepared.loc[~prepared.race_id.eq(m.KNOWN_BAD_RACE)])
