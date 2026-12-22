"""188 history variability and condition-matched pace features, without new raw fields.

Only a horse's formal SED sources at least seven calendar days old may enter.
Source selection precedes metric missingness checks. No labels, prices or current
race aggregates select any source or define any added value.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.runner import _eligible
from scripts.jrdb_feature_probe185 import runner as parent_runner
from scripts.jrdb_production187 import past

ROOT = Path(__file__).resolve().parents[2]
KEYS = tuple(past.KEYS)
METRICS = tuple(past.METRICS)
P_NUM = tuple(past.P_FEATURES)
V_NUM = tuple(f"jrdb188_v_std3_{m}" for m in METRICS) + tuple(
    f"jrdb188_v_valid_count3_{m}" for m in METRICS
)
C_NUM = (
    tuple(f"jrdb188_c_prev_{m}" for m in METRICS)
    + tuple(f"jrdb188_c_mean3_{m}" for m in METRICS)
    + ("jrdb188_c_eligible_source_count_max3", "jrdb188_c_days_since_source_race")
)
FEATURE_RECIPES = {
    "V142": {"numeric": list(V_NUM), "categorical": []},
    "C144": {"numeric": list(C_NUM), "categorical": []},
    "VC158": {"numeric": list(V_NUM + C_NUM), "categorical": []},
}
DEFINITION = {
    "version": "jrdb-feature-probe188-formal-history-v1",
    "numeric_V": V_NUM,
    "numeric_C": C_NUM,
    "lag_calendar_days": 7,
    "last_n_sources": 3,
    "source_selection_before_metric_missingness": True,
    "missing_source": "no eligible source => all added features NA",
    "missing_metric": "retain source; never skip to an older valid measurement",
    "V_std": "population std,ddof0,min2 valid measurements in last3 sources",
    "V_valid_count": "0..3 valid metric measurements in the same last3 sources",
    "C_surface": "exact same known native track_type: 芝 or ダ; no aliases",
    "C_distance": "abs(current_distance-source_distance)<=200m inclusive",
    "C_unknown_conditions": "unknown/nonpositive/nonfinite distance or unknown surface does not match",
    "C_source": "native conditions from exactly the same formal-source race keys",
    "C_previous": "latest matching eligible source, including all-metric-NA sources",
    "C_mean": "valid-value mean in last3 matching sources,min_periods1",
    "C_count": "matching eligible source count,max3; not valid measurement count",
    "C_age": "target race date minus latest matching source race date",
    "maximum_source_age_days": None,
    "target_results_used": False,
    "race_relative_features": False,
    "raw_fields_added": [],
    "historical_revised": True,
    "historical_point_in_time_proven": False,
    "automatic_adoption": False,
    "recipes": FEATURE_RECIPES,
}
SCHEMA_SHA = identity_sha(DEFINITION)
PARENT_REGISTRATION = ROOT / "artifacts/jrdb-feature-probe185/training/registration.json"
EXPECTED_PARENT_REGISTRATION_SHA = (
    "d978d57525d6a05faeb3a09423885f107a448620eff1ffc28ef29922bc62d585"
)
PAST_MANIFEST = ROOT / "artifacts/source-adoption187/past-base-20261117-v4/base-bundle.json"
EXPECTED_PAST_MANIFEST_FILE_SHA = "168aaddefc917dd7b284014b4ee4f20af9f27332baae98a970d7ae8393fc97bd"
read, file_sha, sealed, regular = (
    parent_runner.read,
    parent_runner.file_sha,
    parent_runner.sealed,
    parent_runner.regular,
)


class FeatureNotReady(ValueError):
    pass


def require(value, code):
    if not value:
        raise FeatureNotReady(code)


def required_code_paths():
    """Current module plus the parent/187 dependency closures, without production edits."""
    pins = set(read(PARENT_REGISTRATION)["code_hashes"])
    return pins | past.required_code_paths() | {str(Path(__file__).resolve())}


def _keys(frame):
    require(set(KEYS) <= set(frame), "HISTORY_KEYS_MISSING")
    result = frame[list(KEYS)].copy().reset_index(drop=True)
    dates = pd.to_datetime(result.race_date, errors="raise")
    require(dates.notna().all(), "HISTORY_DATES_MISSING")
    result["race_date"] = dates.dt.date.astype(str)
    number = pd.to_numeric(result.horse_number, errors="raise")
    require(
        result.race_id.astype(str).str.fullmatch(r"[0-9]{12}").all()
        and result.horse_id.astype(str).str.fullmatch(r"[0-9]{10}").all()
        and number.between(1, 18).all()
        and number.eq(np.floor(number)).all(),
        "HISTORY_KEY_FORMAT_INVALID",
    )
    require(
        not result.duplicated(["race_id", "horse_id"]).any()
        and not result.duplicated(["race_id", "horse_number"]).any()
        and not result.duplicated(["horse_id", "race_date"]).any(),
        "HISTORY_KEYS_AMBIGUOUS",
    )
    return result


def _distance(values):
    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    return numeric.where(np.isfinite(numeric) & numeric.gt(0))


def _surface(values):
    # Native180 has exactly these two proven flat-race surface values. Unknown
    # values do not match each other and are never guessed into either class.
    return values.where(values.isin(("芝", "ダ")))


def _window_std_counts(matrix):
    """Direct last3 windows avoid incremental-variance cancellation artifacts."""
    windows = np.full((len(matrix), 3, len(METRICS)), np.nan)
    for lag in range(min(3, len(matrix))):
        windows[lag:, 2 - lag, :] = matrix[: len(matrix) - lag]
    flat = windows.transpose(0, 2, 1).reshape(-1, 3)
    counts = (~np.isnan(flat)).sum(axis=1)
    values = np.full(len(flat), np.nan)
    sufficient = counts >= 2
    low = np.where(np.isnan(flat), np.inf, flat).min(axis=1)
    high = np.where(np.isnan(flat), -np.inf, flat).max(axis=1)
    constant = sufficient & (low == high)
    values[constant] = 0.0
    varied = sufficient & ~constant
    values[varied] = np.nanstd(flat[varied], axis=1, ddof=0)
    shape = (len(matrix), len(METRICS))
    return values.reshape(shape), counts.reshape(shape).astype(float)


def build_additions(base, facts):
    """Return V14+C16, aligned to base, using no target results or eligibility labels."""
    require(
        set(KEYS + ("distance", "track_type")) <= set(base)
        and set(KEYS + METRICS + ("source_exists",)) <= set(facts),
        "HISTORY_INPUT_COLUMNS_MISSING",
    )
    require(not set(V_NUM + C_NUM).intersection(base), "NEW_COLUMNS_PREEXIST")
    targets = _keys(base)
    source_keys = _keys(facts)
    require(
        facts.source_exists.notna().all() and facts.source_exists.isin((True, False)).all(),
        "SOURCE_EXISTENCE_INVALID",
    )
    source = source_keys.copy()
    for name in METRICS:
        values = pd.to_numeric(facts[name], errors="raise").to_numpy(float)
        require(np.isfinite(values[~np.isnan(values)]).all(), "METRIC_NONFINITE")
        source[name] = values
    source["source_exists"] = facts.source_exists.to_numpy(bool)
    conditions = targets.copy()
    conditions["_distance"] = _distance(base.distance).to_numpy(float)
    conditions["_surface"] = _surface(base.track_type).to_numpy()
    source = source.merge(
        conditions,
        on=list(KEYS),
        how="left",
        validate="one_to_one",
        sort=False,
        indicator=True,
    )
    require(source._merge.eq("both").all(), "SOURCE_CONDITION_KEYS_MISSING")
    source = source.loc[source.source_exists].copy()
    source["_day"] = pd.to_datetime(source.race_date).to_numpy(dtype="datetime64[D]")
    source = source.sort_values(["horse_id", "_day", "race_id"])
    groups = {hid: block for hid, block in source.groupby("horse_id", sort=False)}
    targets["_row"] = np.arange(len(targets))
    targets["_distance"] = conditions._distance
    targets["_surface"] = conditions._surface
    output = np.full((len(targets), len(V_NUM + C_NUM)), np.nan)
    for hid, block in targets.groupby("horse_id", sort=False):
        prior = groups.get(hid)
        if prior is None or prior.empty:
            continue
        source_days = prior._day.to_numpy(dtype="datetime64[D]")
        target_days = pd.to_datetime(block.race_date).to_numpy(dtype="datetime64[D]")
        offsets = (
            np.searchsorted(source_days, target_days - np.timedelta64(7, "D"), side="right") - 1
        )
        found = offsets >= 0
        if found.any():
            std, counts = _window_std_counts(prior[list(METRICS)].to_numpy(float))
            locations = block._row.to_numpy()[found]
            output[locations, :7] = std[offsets[found]]
            output[locations, 7:14] = counts[offsets[found]]
        # A separate history exists for every *known current* condition. Filter
        # conditions before looking at metric values, and only then choose last3.
        for (surface, distance), current in block.groupby(
            ["_surface", "_distance"], sort=False, dropna=True
        ):
            matching = prior.loc[
                prior._surface.eq(surface) & prior._distance.sub(distance).abs().le(200)
            ]
            if matching.empty:
                continue
            source_days = matching._day.to_numpy(dtype="datetime64[D]")
            target_days = pd.to_datetime(current.race_date).to_numpy(dtype="datetime64[D]")
            offsets = (
                np.searchsorted(source_days, target_days - np.timedelta64(7, "D"), side="right") - 1
            )
            found = offsets >= 0
            if not found.any():
                continue
            matrix = matching[list(METRICS)].to_numpy(float)
            means = pd.DataFrame(matrix).rolling(3, min_periods=1).mean().to_numpy(float)
            locations, selected = current._row.to_numpy()[found], offsets[found]
            output[locations, 14:21] = matrix[selected]
            output[locations, 21:28] = means[selected]
            output[locations, 28] = np.minimum(selected + 1, 3)
            output[locations, 29] = (target_days[found] - source_days[selected]).astype(int)
    result = pd.DataFrame(output, index=base.index, columns=V_NUM + C_NUM)
    audit = {
        "rows": len(base),
        "formal_source_rows": len(source),
        "source_condition_keys_bound": True,
        "known_target_conditions": int(
            (targets._distance.notna() & targets._surface.notna()).sum()
        ),
        "V_any_rows": int(result[list(V_NUM)].notna().any(axis=1).sum()),
        "V_std_any_rows": int(result[list(V_NUM[:7])].notna().any(axis=1).sum()),
        "C_any_rows": int(result[list(C_NUM)].notna().any(axis=1).sum()),
        "nonmissing": {name: int(result[name].notna().sum()) for name in V_NUM + C_NUM},
        "labels_used": False,
        "race_relative_features": False,
    }
    return result, audit


def prepare(out, *, clock=lambda: dt.datetime.now(dt.UTC)):
    out = Path(out).absolute()
    require(
        out.is_relative_to(ROOT / "artifacts/jrdb-feature-probe188") and ".." not in out.parts,
        "SEPARATE_188_ARTIFACT_ROOT_REQUIRED",
    )
    store = ArtifactStore(out)
    require(not store.path("manifest.json").exists(), "FEATURE_DATASET_ALREADY_COMPLETE")
    parent = parent_runner.validate_registration(PARENT_REGISTRATION)
    require(
        parent["registration_sha"] == EXPECTED_PARENT_REGISTRATION_SHA,
        "PARENT_REGISTRATION_CHANGED",
    )
    parent_manifest = sealed(read(parent["dataset_manifest_path"]), "manifest_sha")
    require(
        file_sha(parent["dataset_manifest_path"]) == parent["dataset_manifest_file_sha"],
        "PARENT_MANIFEST_CHANGED",
    )
    require(
        parent_manifest.get("status") == "DATA_READY"
        and parent_manifest.get("P16_cells_identical") is True
        and parent_manifest.get("base_and_existing112_cells_identical") is True,
        "PARENT_FEATURE_PROOF_INVALID",
    )
    info = parent["dataset"]["P128"]
    require(file_sha(regular(info["path"])) == info["file_sha"], "PARENT_DATA_CHANGED")
    require(
        file_sha(regular(PAST_MANIFEST)) == EXPECTED_PAST_MANIFEST_FILE_SHA,
        "FORMAL_PAST_MANIFEST_CHANGED",
    )
    past_manifest = read(PAST_MANIFEST)
    metadata = {
        "manifest_path": str(PAST_MANIFEST),
        "file_sha": EXPECTED_PAST_MANIFEST_FILE_SHA,
        "receipt_sha": past_manifest["receipt_sha"],
    }
    proof, facts = past._open_base(metadata, clock)
    input_files = {
        str(PARENT_REGISTRATION): file_sha(PARENT_REGISTRATION),
        parent["dataset_manifest_path"]: parent["dataset_manifest_file_sha"],
        info["path"]: info["file_sha"],
        str(PAST_MANIFEST): EXPECTED_PAST_MANIFEST_FILE_SHA,
        proof["facts_path"]: proof["facts_file_sha"],
        proof["proof_path"]: proof["proof_file_sha"],
    }
    pins = {p: file_sha(regular(p)) for p in sorted(required_code_paths())}
    base = pd.read_parquet(info["path"])
    require(len(base) == 937475 and len(base.columns) == 172, "PARENT_POPULATION_CHANGED")
    replay = past.p_features(base[list(KEYS)], facts)
    require(replay[list(P_NUM)].equals(base[list(P_NUM)]), "P16_REPLAY_ALL_CELLS_DIFFERS")
    additions, audit = build_additions(base, facts)
    combined = base.copy()
    for name in V_NUM + C_NUM:
        combined[name] = additions[name]
    require(combined[list(base)].equals(base), "EXISTING_CELLS_CHANGED")
    require(
        _eligible(combined)[list(base)].equals(_eligible(base)),
        "ELIGIBLE_POPULATION_CHANGED",
    )
    require(len(combined.columns) == 202, "COMBINED_SCHEMA_CHANGED")
    path = store.write_parquet("features188.parquet", combined)
    require(pd.read_parquet(path).equals(combined), "DATA_PERSISTENCE_CHANGED")
    coverage = {}
    for year, block in combined.groupby(pd.to_datetime(combined.race_date).dt.year):
        coverage[str(year)] = {
            "rows": len(block),
            "nonmissing": {name: int(block[name].notna().sum()) for name in V_NUM + C_NUM},
        }
    current = {p: file_sha(regular(p)) for p in sorted(required_code_paths())}
    require(current == pins, "FEATURE_SOURCE_CHANGED_DURING_PREPARE")
    require(
        all(file_sha(regular(p)) == sha for p, sha in input_files.items()),
        "FEATURE_INPUT_CHANGED_DURING_PREPARE",
    )
    value = {
        "status": "DATA_READY",
        "experiment": "188",
        "base_rows": len(base),
        "columns": len(combined.columns),
        "eligible_rows": len(_eligible(base)),
        "dataset": {
            "path": str(path),
            "file_sha": file_sha(path),
            "rows": len(combined),
            "columns": len(combined.columns),
        },
        "feature_recipes": FEATURE_RECIPES,
        "definition": DEFINITION,
        "schema_sha": SCHEMA_SHA,
        "code_hashes": pins,
        "input_files": input_files,
        "parent_registration_path": str(PARENT_REGISTRATION),
        "parent_registration_file_sha": file_sha(PARENT_REGISTRATION),
        "parent_registration_sha": parent["registration_sha"],
        "parent_dataset_manifest_path": parent["dataset_manifest_path"],
        "parent_dataset_manifest_file_sha": parent["dataset_manifest_file_sha"],
        "parent_dataset": info,
        "past_manifest_path": str(PAST_MANIFEST),
        "past_manifest_file_sha": EXPECTED_PAST_MANIFEST_FILE_SHA,
        "past_facts_file_sha": proof["facts_file_sha"],
        "past_proof_file_sha": proof["proof_file_sha"],
        "past_original_count": len(proof["days"]),
        "P16_replay_all_cells_identical": True,
        "base_and_existing128_cells_identical": True,
        "eligible_population_identical": True,
        "audit": audit,
        "annual_coverage": coverage,
        "historical_revised": True,
        "historical_point_in_time_proven": False,
        "automatic_adoption": False,
        "HTTP": 0,
        "database_connections": 0,
        "database_writes": 0,
        "fits": 0,
    }
    value["manifest_sha"] = identity_sha(value)
    store.write_json("manifest.json", value)
    # Return the document; its immutable path is always out/manifest.json.
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    value = prepare(args.out)
    print(
        json.dumps(
            {
                "status": value["status"],
                "manifest_path": str(args.out.absolute() / "manifest.json"),
                "manifest_sha": value["manifest_sha"],
                "fits": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
