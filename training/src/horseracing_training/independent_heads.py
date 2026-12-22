"""Load accuracy-adopted independent binary heads and publish a race-bound display cache.

No winner model is trained or updated. Cache publication follows the winner DB commit and uses
a per-race file lock plus a fresh DB lineage check, so an older computation cannot clobber a
newer run's heads. API consumers only read the stdlib cache contract in horseracing_eval.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_db.models import MarketEvPrediction
from horseracing_eval import independent_heads as contract
from sqlalchemy import select
from sqlalchemy.orm import Session


class DisplayHeadsModel:
    def __init__(self, activation_file: Path | None = None):
        self.activation, self.checksum = contract.load_activation(activation_file)
        self._members: dict[tuple[int, str], list[tuple[Any, dict]]] = {}

    def _load(self, year: int, head: str) -> list[tuple[Any, dict]]:
        key = (year, head)
        specification = self.activation["years"].get(str(year), {}).get(head)
        if specification is None:
            raise ValueError("unsupported_year")
        result = []
        for member in specification["members"]:
            model_bytes = contract.artifact_path(member["model"]).read_bytes()
            spec_bytes = contract.artifact_path(member["feature_spec"]).read_bytes()
            if (
                hashlib.sha256(model_bytes).hexdigest() != member["model_sha256"]
                or hashlib.sha256(spec_bytes).hexdigest() != member["feature_spec_sha256"]
            ):
                raise ValueError("head_model_checksum_mismatch")
            spec = json.loads(spec_bytes)
            if (
                spec.get("features") != self.activation["features"]
                or spec.get("head") != head
                or spec.get("year") != year
                or spec.get("seed") != member["seed"]
                or spec.get("training_cutoff") != member["training_cutoff"]
                or dt.date.fromisoformat(spec["training_cutoff"]) >= dt.date(year, 1, 1)
                or not isinstance(spec.get("cat_maps"), dict)
            ):
                raise ValueError("head_feature_spec_mismatch")
            if key in self._members:
                continue
            model = lgb.Booster(model_str=model_bytes.decode("utf-8"))
            if (
                model.feature_name() != self.activation["features"]
                or model.num_trees() != 300
                or not model.dump_model()["objective"].startswith("binary ")
            ):
                raise ValueError("head_native_model_profile_mismatch")
            result.append((model, spec))
        if key not in self._members:
            self._members[key] = result
        return self._members[key]

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        required = [
            "race_id",
            "horse_id",
            "horse_number",
            "race_date",
            *self.activation["features"],
        ]
        if features.empty or not set(required).issubset(features.columns):
            raise ValueError("head_features_missing")
        if features.duplicated(["race_id", "horse_id"]).any():
            raise ValueError("duplicate_head_input")
        dates = pd.to_datetime(features["race_date"], errors="raise")
        result = features[["race_id", "horse_id", "horse_number"]].copy()
        for head in contract.HEADS:
            result[head + "_prob"] = np.nan
        for year, group in features.groupby(dates.dt.year):
            for head in contract.HEADS:
                predictions = []
                for model, spec in self._load(int(year), head):
                    x = group[self.activation["features"]].copy()
                    for column in self.activation["features"]:
                        if column in spec["cat_maps"]:
                            mapping = spec["cat_maps"][column]
                            x[column] = group[column].astype("string").map(mapping)
                        else:
                            x[column] = pd.to_numeric(x[column], errors="raise")
                    matrix = x.to_numpy(dtype=np.float32, na_value=np.nan)
                    predictions.append(model.predict(matrix, num_threads=1))
                values = np.mean(np.vstack(predictions), axis=0)
                if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
                    raise ValueError("invalid_head_probability")
                result.loc[group.index, head + "_prob"] = values
        return result


def _stored_rows(session: Session, race_id: str, version: str) -> list:
    return list(
        session.scalars(
            select(MarketEvPrediction)
            .where(
                MarketEvPrediction.race_id == race_id,
                MarketEvPrediction.model_version == version,
            )
            .execution_options(populate_existing=True)
        )
    )


def publish_record(
    session: Session, record: dict, expected_binding: dict, *, cache: Path | None = None
) -> bool:
    race_id = expected_binding["race_id"]
    if not contract.RACE_ID.fullmatch(race_id):
        raise ValueError("invalid race ID")
    root = cache or contract.cache_root()
    root.mkdir(parents=True, exist_ok=True)
    with (root / f"{race_id}.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            current = _stored_rows(session, race_id, expected_binding["winner_model_version"])
            if not current or contract.binding(current) != expected_binding:
                return False
            contract.atomic_write(root / f"{race_id}.json", record)
            return True
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _make_record(
    model: DisplayHeadsModel,
    rows: list,
    values: pd.DataFrame,
    race_date: dt.date,
    *,
    feature_basis: str,
    feature_sha256: str,
) -> tuple[dict, dict]:
    bound = contract.binding(rows)
    if bound["winner_model_version"] != model.activation["winner_model_version"]:
        raise ValueError("winner_model_mismatch")
    if len(rows) < 4:
        raise ValueError("unsupported_field_size")
    if str(race_date.year) not in model.activation["years"]:
        raise ValueError("unsupported_year")
    if {row.booster for row in rows} != {f"ensemble_{race_date.year}.json"}:
        raise ValueError("winner_year_mismatch")
    if set(values.horse_id.astype(str)) != {str(row.horse_id) for row in rows}:
        raise ValueError("head_field_mismatch")
    record = {
        "schema_version": 1,
        "race_id": bound["race_id"],
        "race_date": race_date.isoformat(),
        "model_version": model.activation["version"],
        "activation_sha256": model.checksum,
        "winner_model_version": bound["winner_model_version"],
        "win_run_id": bound["win_run_id"],
        "win_binding_sha256": bound["win_binding_sha256"],
        "computed_at": dt.datetime.now(dt.UTC).isoformat(),
        "feature_basis": feature_basis,
        "feature_sha256": feature_sha256,
        "horses": [
            {
                "horse_id": str(row.horse_id),
                "horse_number": int(row.horse_number),
                "top2_prob": float(row.top2_prob),
                "top3_prob": float(row.top3_prob),
            }
            for row in values.itertuples()
        ],
    }
    return record, bound


def feature_digest(features: pd.DataFrame, columns: list[str]) -> str:
    """Hash exact values of all 77 shared inputs, excluding outcome labels."""

    def scalar(value):
        if pd.isna(value):
            return None
        if isinstance(value, (float, np.floating)):
            return {"float": float(value).hex()}
        return {"type": type(value).__name__, "value": str(value)}

    names = ["race_id", "horse_id", "horse_number", "race_date", *columns]
    ordered = features.sort_values(["race_id", "horse_id"])
    return contract.digest(
        {
            "columns": names,
            "rows": [
                [scalar(value) for value in row]
                for row in ordered[names].itertuples(index=False, name=None)
            ],
        }
    )


def publish_for_computation(
    session: Session,
    features: pd.DataFrame,
    prediction: pd.DataFrame,
    *,
    model_version: str,
    run_id,
    activation_file: Path | None = None,
    cache: Path | None = None,
) -> dict:
    """Call only after market_ev's successful DB commit, with its original built features."""
    model = DisplayHeadsModel(activation_file)
    if model_version != model.activation["winner_model_version"]:
        return {"status": "unavailable", "reason": "winner_model_mismatch", "written": 0}
    keys = set(zip(prediction.race_id.astype(str), prediction.horse_id.astype(str), strict=True))
    selected = features.loc[
        [
            key in keys
            for key in zip(features.race_id.astype(str), features.horse_id.astype(str), strict=True)
        ]
    ]
    written, skipped = 0, []
    for race_id, shared in selected.groupby("race_id", sort=True):
        rows = _stored_rows(session, str(race_id), model_version)
        if not rows or {str(row.run_id) for row in rows} != {str(run_id)}:
            skipped.append({"race_id": str(race_id), "reason": "stale_prediction"})
            continue
        day = pd.Timestamp(shared["race_date"].iloc[0]).date()
        try:
            if str(day.year) not in model.activation["years"]:
                raise ValueError("unsupported_year")
            if len(shared) < 4:
                raise ValueError("unsupported_field_size")
            part = model.predict(shared)
            record, bound = _make_record(
                model,
                rows,
                part,
                day,
                feature_basis="same_compute_features",
                feature_sha256=feature_digest(shared, model.activation["features"]),
            )
            if publish_record(session, record, bound, cache=cache):
                written += 1
            else:
                skipped.append({"race_id": str(race_id), "reason": "stale_prediction"})
        except (ValueError, OSError) as exc:
            skipped.append({"race_id": str(race_id), "reason": str(exc)[:120]})
    return {
        "status": "available" if not skipped else "partial",
        "written": written,
        "skipped": skipped,
        "model_version": model.activation["version"],
        "activation_sha256": model.checksum,
    }


def backfill_existing(
    session: Session,
    race_ids: list[str],
    *,
    activation_file: Path | None = None,
    cache: Path | None = None,
) -> dict:
    """Fail closed: legacy winner rows do not retain their original 77-feature snapshot.

    Matching the stored winner probability cannot establish identical head inputs: changed
    features can lie in the same winner tree leaves while changing top2/top3 predictions.
    Refresh the normal winner computation to publish all heads from its shared feature frame.
    This diagnostic command deliberately performs no DB or cache reads or writes.
    """
    if (
        not race_ids
        or len(race_ids) > 36
        or any(not contract.RACE_ID.fullmatch(r) for r in race_ids)
    ):
        raise ValueError("provide 1..36 explicit race IDs")
    return {
        "written": 0,
        "winner_rows_rewritten": 0,
        "skipped": [
            {"race_id": race_id, "reason": "original_features_unavailable"} for race_id in race_ids
        ],
    }


def main() -> None:
    from horseracing_db.session import create_session_factory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--race-id", action="append", required=True)
    parser.add_argument("--activation", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    with create_session_factory()() as session:
        result = backfill_existing(
            session, args.race_id, activation_file=args.activation, cache=args.cache
        )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
