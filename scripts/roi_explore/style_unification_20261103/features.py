"""Frozen corner rule and strictly-past style features, preserving original history pools."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SOURCE143 = ROOT / "scripts/roi_explore/roi_improvement_143/features.py"
_spec = importlib.util.spec_from_file_location("style_unification143_features", SOURCE143)
old = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(old)
Frames = old.Frames
KEYS = ["race_id", "horse_id"]
RULE_SOURCE = ROOT / "scripts/killtest_running_style.py"
_tree = ast.parse(RULE_SOURCE.read_text())
_nodes = [node for node in _tree.body if
          (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in
           {"FRONT_MAX", "CLOSER_MIN_GAIN", "LABEL"} for t in node.targets))
          or (isinstance(node, ast.FunctionDef) and node.name == "derived_style")]
_namespace = {}
exec(compile(ast.Module(body=_nodes, type_ignores=[]), str(RULE_SOURCE), "exec"), _namespace)
RULE = _namespace["derived_style"]
assert _namespace["FRONT_MAX"] == .25 and _namespace["CLOSER_MIN_GAIN"] == .14
assert _namespace["LABEL"] == {"front": "先行", "closer": "差し", "mid": "中団"}
PACE = list(old.PACE_COLUMNS)
STYLE_PACE = ["front_runner_rate", "closer_rate", "field_front_rate_ex_self", "field_closer_rate_ex_self",
              "pace_imbalance_ex_self", "front_pressure", "closer_setup"]
assert len(PACE) == 14 and set(STYLE_PACE).issubset(PACE)


def source_files():
    return [Path(__file__), RULE_SOURCE, *old.source_files(),
            ROOT / "training/src/horseracing_training/market_ev.py"]


def load_history():
    import json
    folder = ROOT / "artifacts/143-existing-feature-roi/data"
    manifest = json.loads((folder / "manifest.json").read_text())
    tables = {}
    for name in ("races", "race_horses", "race_results"):
        path = folder / f"{name}.parquet"
        assert old.sha(path) == manifest["files"][name]["sha256"]
        tables[name] = pd.read_parquet(path)
    return old.bounded_frames(Frames(**tables))


def load_lag_history(path):
    """The full market rows are already STARTED/flat, before result-quality filtering."""
    cols = KEYS + ["race_date", "track_type", "running_style", "prev_running_style"]
    d = pd.read_parquet(path, columns=cols, filters=[("race_date", ">=", old.LOWER), ("race_date", "<=", old.UPPER)])
    d = d.loc[d.race_date.between(old.LOWER, old.UPPER)].copy()
    old.validate_keys(d, "all-started-flat lag history")
    if not d.track_type.isin(["芝", "ダ"]).all():
        raise ValueError("lag history must retain the original all-started flat pool")
    dates = pd.to_datetime(d.race_date)
    if d.assign(_date=dates).duplicated(["horse_id", "_date"]).any():
        raise ValueError("multiple flat starts per horse/day violate original lag contract")
    return d.sort_values(["horse_id", "race_date", "race_id"], kind="stable").reset_index(drop=True)


def corner_list(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return list(value)
    if value is None or (isinstance(value, (float, np.floating)) and np.isnan(value)):
        return None
    if not isinstance(value, list):
        raise ValueError("unsupported nonmissing corner representation")
    return value


def classify_frames(frames):
    """Use ALL STARTED counts (not only finishers); never fall back to old labels."""
    rh = frames.race_horses.copy()
    starts = rh.entry_status.eq("started").groupby(rh.race_id).transform("sum")
    records = rh[KEYS + ["entry_status", "running_style"]].rename(columns={"running_style": "old_style"})
    records["n_started"] = starts
    records = records.merge(frames.races[["race_id", "race_date"]], on="race_id", how="left", validate="many_to_one")
    records = records.merge(frames.race_results[KEYS + ["corner_orders"]], on=KEYS, how="left", validate="one_to_one", sort=False)
    records["corner_orders"] = records.corner_orders.map(corner_list)
    values, reasons = [], []
    for row in records.itertuples(index=False):
        corner = row.corner_orders
        if row.entry_status != "started":
            value, reason = None, "not_started"
        elif not corner or row.n_started < 2:
            value, reason = None, "missing_corner_or_small_field"
        else:
            converted = [int(v) for v in corner]
            if any(v < 1 or v > row.n_started for v in converted):
                raise ValueError("corner order outside started field; do not clip")
            value = RULE(corner, int(row.n_started))
            reason = "original_corner_rule"
        values.append(value)
        reasons.append(reason)
    records["unified_style"], records["style_reason"] = values, reasons
    assert records[KEYS].equals(rh[KEYS].reset_index(drop=True))
    rh["running_style"] = records.unified_style.to_numpy()
    return Frames(races=frames.races, race_horses=rh, race_results=frames.race_results), records


def classify_lag_source(lag_source, classifications):
    """A missing exact corner key remains None, including the two excluded history races."""
    old.validate_keys(lag_source, "lag source")
    old.validate_keys(classifications, "classification")
    part = classifications[KEYS + ["race_date", "unified_style", "n_started", "style_reason"]].rename(
        columns={"race_date": "classification_source_date"})
    out = lag_source.merge(part,
                           on=KEYS, how="left", sort=False, validate="one_to_one")
    assert out[KEYS].equals(lag_source[KEYS].reset_index(drop=True))
    matched = out.classification_source_date.notna()
    assert (pd.to_datetime(out.loc[matched, "race_date"]).dt.normalize().to_numpy() ==
            pd.to_datetime(out.loc[matched, "classification_source_date"]).dt.normalize().to_numpy()).all()
    out["style_reason"] = out.style_reason.fillna("no_143_exact_key")
    out["unified_style"] = out.unified_style.where(out.unified_style.notna(), None)
    return out


def previous_style(lag_history, reference, value="running_style"):
    """Latest prior STARTED flat appearance, including a missing style; same day excluded."""
    old.validate_keys(reference, "reference")
    source = lag_history[KEYS + ["race_date", value]].rename(
        columns={"race_id": "prev_source_race_id", "race_date": "prev_source_date", value: "prev_running_style"}).copy()
    source["prev_source_date"] = pd.to_datetime(source.prev_source_date)
    target = reference[KEYS + ["race_date"]].copy()
    target["race_date"] = pd.to_datetime(target.race_date)
    target["_order"] = np.arange(len(target))
    target = target.sort_values(["race_date", "horse_id", "race_id"], kind="stable")
    source = source.sort_values(["prev_source_date", "horse_id", "prev_source_race_id"], kind="stable")
    out = pd.merge_asof(target, source, left_on="race_date", right_on="prev_source_date", by="horse_id",
                        direction="backward", allow_exact_matches=False).sort_values("_order", kind="stable").reset_index(drop=True)
    present = out.prev_source_date.notna()
    assert out.loc[present, "prev_source_date"].lt(out.loc[present, "race_date"]).all()
    assert out[KEYS].equals(reference[KEYS].reset_index(drop=True))
    return out[KEYS + ["prev_running_style", "prev_source_race_id", "prev_source_date"]]


def pace_features(frames, reference, unify=False):
    old.validate_reference(frames, reference)
    if unify:
        frames, _ = classify_frames(frames)
    targets = frozenset(reference.race_id)
    pace = old.pace.build_pace_features(frames, target_race_ids=targets)
    parts = [pace[KEYS + old.pace.POSITION_STYLE_COLUMNS],
             old.scenario.build_pace_scenario_features(frames, pace=pace),
             old.corner.build_corner_trajectory_features(frames, target_race_ids=targets)]
    out = reference[KEYS].copy()
    for part in parts:
        old.validate_keys(part, "pace builder")
        if not old.key_index(reference).isin(old.key_index(part)).all():
            raise ValueError("pace builder lost target key")
        out = out.merge(part, on=KEYS, sort=False, how="left", validate="one_to_one")
    assert out[KEYS].equals(reference[KEYS].reset_index(drop=True))
    return out[KEYS + PACE]
