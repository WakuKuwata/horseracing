"""Test added JRDB hoof and conformation codes with the existing 204 predictions."""

import argparse
from contextlib import closing
from datetime import date
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse import coo_matrix, csr_matrix, hstack

from scripts import jrdb_10am_place215 as base
from scripts.jrdb_archive200 import candidates

OUT = base.ROOT / "sk-kyi-conformation216"
REG = OUT / "registration.json"
FROZEN = OUT / "frozen.json"
SOURCE = OUT / "kyi-inputs.parquet"
ARMS = {
    "hoof": ("hoof",),
    "body": ("body",),
    "hoof_and_body": ("hoof", "body"),
}
CONTEXT = ["track_type", "distance", "is_debut"]
MIN_COUNT = 100
BODY_CODES = {"1", "2", "3", "4"}
HOOF_CODES = {f"{n:02d}": (n - 1) // 4 for n in (*range(1, 13), *range(17, 25))}


def register():
    OUT.mkdir(mode=0o700, exist_ok=True)
    with closing(candidates.connect(candidates.BASE)) as db:
        query, params = candidates.selection("KYI", date(2021, 1, 1), date(2026, 11, 1))
        projection = pd.read_sql_query(
            f"""SELECT day, race_id, horse_id, horse_number, hoof_code, body_type,
                       member_sha, raw_sha, source_variant
                FROM ({query})""",
            db,
            params=params,
        )
    assert not projection.duplicated(base.KEYS).any()
    assert not SOURCE.exists()
    projection.to_parquet(SOURCE, index=False)
    oof = base.read(base.OOF_REF)["oof"]
    held = base.read(base.BASE_REF)["prediction"]
    data = base.read(base.MARKET)["data"]
    for reference in (oof, held, data["training"], data["evaluation"]):
        base.verify(reference)
    base.write(
        REG,
        {
            "code": base.ref(Path(__file__).resolve()),
            "shared_metrics_and_corrector": base.ref(Path(base.__file__)),
            "kyi_source": base.ref(SOURCE),
            "parent_oof": oof,
            "parent_oof_evidence": base.ref(base.OOF_REF),
            "current_prediction": held,
            "control_training": data["training"],
            "control_evaluation": data["evaluation"],
            "context_features": CONTEXT,
            "context_rule": "registered track and distance; no same-day going or finish inputs",
            "hoof_features": "official shape and size nominal codes with surface interaction",
            "body_features": "slot-character nominal indicators with distance interaction, never whole code numeric",
            "valid_hoof_codes": sorted(HOOF_CODES),
            "body_characters": sorted(BODY_CODES),
            "historical_point_in_time_proven": False,
            "unknown": "no correction on rows with no retained categories",
            "minimum_train_category_rows": MIN_COUNT,
            "models": ARMS,
            "fit": "bounded race-relative correction on chronological 204 parent forecasts",
            "ridge": base.RIDGE,
            "bounds": base.BOUND,
            "strengths": base.STRENGTHS,
            "selection": "per arm minimal strength minimizing pooled 2022/2023 forward race NLL",
            "development_years": [2021, 2022, 2023],
            "held_years": [2024, 2025, 2026],
        },
    )


def registration():
    result = base.read(REG)
    assert base.verify(result["code"]) == Path(__file__).resolve()
    base.verify(result["shared_metrics_and_corrector"])
    return result


def inputs(reg, training):
    parent_key = "parent_oof" if training else "current_prediction"
    cohort_key = "control_training" if training else "control_evaluation"
    parent = pd.read_parquet(base.verify(reg[parent_key]))
    control = pd.read_parquet(
        base.verify(reg[cohort_key]), columns=base.FIELDS + CONTEXT
    )
    if training:
        control = control.loc[
            pd.to_datetime(control.race_date).dt.year.ge(2021)
        ].reset_index(drop=True)
        assert parent.race_id.nunique() == 6747 and set(parent.year) == {
            2021,
            2022,
            2023,
        }
    else:
        assert parent.race_id.nunique() == 6249 and len(parent) == 85515
    assert control[base.FIELDS].equals(parent[base.FIELDS])
    parent[CONTEXT] = control[CONTEXT]

    raw = pd.read_parquet(base.verify(reg["kyi_source"]))
    combined = parent.merge(
        raw,
        how="left",
        on=base.KEYS,
        validate="one_to_one",
        suffixes=("", "_kyi"),
    )
    assert combined[base.FIELDS].equals(parent[base.FIELDS])
    assert combined.horse_number.eq(combined.horse_number_kyi).all()
    assert pd.to_datetime(combined.race_date).eq(pd.to_datetime(combined.day)).all()
    assert set(combined.track_type) <= {"芝", "ダ"}
    assert combined.distance.between(1000, 3600).all()
    return combined


def categories(rows):
    code = rows.hoof_code.where(rows.hoof_code.isin(HOOF_CODES))
    shape = code.map(HOOF_CODES).astype("Int64").astype("string")
    size = (pd.to_numeric(code).astype("Int64").sub(1).mod(4)).astype("string")
    body = rows.body_type.where(rows.body_type.str.len().eq(24))
    tokens = {"hoof": {"size": size, "shape": shape}, "body": {}}
    for i in range(24):
        char = body.str[i]
        tokens["body"][f"slot_{i + 1:02d}"] = char.where(char.isin(BODY_CODES))
    return tokens


def design(rows, tokens, parts, lexicon=None):
    if lexicon is None:
        lexicon = {}
        for part in parts:
            lexicon[part] = {}
            for name, values in tokens[part].items():
                counts = values.value_counts()
                lexicon[part][name] = sorted(counts.loc[counts.ge(MIN_COUNT)].index)
    blocks = []
    present = np.zeros(len(rows), dtype=bool)
    for part in parts:
        interactions = (
            np.where(rows.track_type.eq("芝"), 1.0, -1.0)
            if part == "hoof"
            else np.clip((rows.distance.to_numpy(float) - 1800) / 600, -2, 2)
        )
        for name, allowed in lexicon[part].items():
            if not allowed:
                continue
            encoded = pd.Categorical(tokens[part][name], categories=allowed).codes
            valid = encoded >= 0
            present |= valid
            indices = (np.flatnonzero(valid), encoded[valid].astype(int))
            shape = (len(rows), len(allowed))
            blocks.append(
                coo_matrix((np.ones(int(valid.sum())), indices), shape=shape).tocsr()
            )
            blocks.append(
                coo_matrix((interactions[valid], indices), shape=shape).tocsr()
            )
    return (
        hstack(blocks, format="csr") if blocks else csr_matrix((len(rows), 0)),
        present,
        lexicon,
    )


def fit(rows, forecast, features, known):
    assert features.shape[1] > 0
    field = base.Corrector(rows, forecast, "all_runners", known)
    result = minimize(
        field.likelihood,
        np.zeros(features.shape[1]),
        args=(features,),
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-9, "ftol": 1e-14},
    )
    assert result.success and np.max(np.abs(result.jac)) < 1e-6
    return result.x


def delta(features, model, strength):
    return strength * base.BOUND * np.tanh((features @ model) / base.BOUND)


def train():
    reg = registration()
    parent = base.read(base.verify(reg["parent_oof_evidence"]))
    assert parent["oof"] == reg["parent_oof"]
    assert base.read(base.verify(parent["registration"]))["oof_years"] == [
        2021,
        2022,
        2023,
    ]
    data = inputs(reg, training=True)
    folds = {}
    scores = {arm: np.zeros(len(base.STRENGTHS)) for arm in ARMS}
    for year in (2022, 2023):
        train_rows, valid_rows = (
            data.loc[data.year.lt(year)],
            data.loc[data.year.eq(year)],
        )
        train_tokens, valid_tokens = categories(train_rows), categories(valid_rows)
        unscaled = base.calibrate(train_rows, 1)
        benchmark = base.Corrector(
            train_rows, unscaled, "all_runners", np.ones(len(train_rows), dtype=bool)
        )
        temperature = minimize_scalar(
            lambda alpha: benchmark.nll(base.calibrate(train_rows, alpha)),
            bounds=(0.5, 2),
            method="bounded",
        )
        assert temperature.success
        train_base, valid_base = (
            base.calibrate(rows, temperature.x) for rows in (train_rows, valid_rows)
        )
        fold = {
            "train_races": train_rows.race_id.nunique(),
            "validation_races": valid_rows.race_id.nunique(),
            "calibration": float(temperature.x),
            "arms": {},
        }
        for arm, parts in ARMS.items():
            train_x, train_known, lexicon = design(train_rows, train_tokens, parts)
            valid_x, valid_known, _ = design(
                valid_rows, valid_tokens, parts, lexicon=lexicon
            )
            coefficients = fit(train_rows, train_base, train_x, train_known)
            field = base.Corrector(valid_rows, valid_base, "all_runners", valid_known)
            losses = [
                field.nll(field.predict(delta(valid_x, coefficients, s))[0])
                for s in base.STRENGTHS
            ]
            scores[arm] += np.asarray(losses) * len(field.sizes)
            fold["arms"][arm] = dict(zip(map(str, base.STRENGTHS), losses))
        folds[str(year)] = fold
    n_validation = sum(i["validation_races"] for i in folds.values())
    oof = base.calibrate(data, base.CALIBRATION)
    tokens = categories(data)
    models = {}
    for arm, parts in ARMS.items():
        best = next(
            i for i, loss in enumerate(scores[arm]) if loss <= scores[arm].min() + 1e-10
        )
        values, known, lexicon = design(data, tokens, parts)
        model = fit(data, oof, values, known)
        models[arm] = {
            "strength": base.STRENGTHS[best],
            "lexicon": lexicon,
            "coefficients": model.tolist(),
            "development_scores": dict(
                zip(map(str, base.STRENGTHS), (scores[arm] / n_validation).tolist())
            ),
        }
    base.write(
        FROZEN,
        {
            "registration": base.ref(REG),
            "status": "FROZEN_BEFORE_HELD_EVALUATION",
            "folds": folds,
            "models": models,
        },
    )


def evaluate():
    reg = registration()
    model = base.read(FROZEN)
    assert base.verify(model["registration"]) == REG
    held = inputs(reg, training=False)
    values = categories(held)
    original = held.current.to_numpy(float)
    predictions = held[
        base.FIELDS + ["current", "is_debut", "track_type", "distance"]
    ].copy()
    coverage = {}
    guard_fallbacks = {}
    for arm, parts in ARMS.items():
        parameters = model["models"][arm]
        features, known, _ = design(held, values, parts, lexicon=parameters["lexicon"])
        field = base.Corrector(held, original, "all_runners", known)
        strength = parameters["strength"]
        raw, fallback = field.predict(
            delta(features, np.array(parameters["coefficients"]), strength)
        )
        if strength == 0:
            raw = original.copy()
        np.testing.assert_allclose(
            field.sum(raw), field.sum(original), rtol=0, atol=1e-12
        )
        np.testing.assert_array_equal(raw[~field.mutable], original[~field.mutable])
        assert ((raw > 0) & (raw <= 1)).all()
        predictions[arm] = raw
        coverage[arm] = {
            "rows_with_retained_codes": int(known.sum()),
            "races_with_two_mutable_runners": held.loc[field.mutable].race_id.nunique(),
            "debut_rows_with_retained_codes": int(
                np.sum(known & held.is_debut.astype(bool))
            ),
        }
        guard_fallbacks[arm] = int(fallback[field.starts].sum())
    target = OUT / "paired-predictions.parquet"
    assert not target.exists()
    predictions.to_parquet(target, index=False)
    years = pd.to_datetime(predictions.race_date).dt.year
    results = {}
    for year in ("2024", "2025", "2026", "pooled"):
        rows = predictions if year == "pooled" else predictions.loc[years.eq(int(year))]
        scores = {
            arm: rows[base.FIELDS].assign(p_raw=rows[arm]) for arm in (*ARMS, "current")
        }
        results[year] = {}
        for arm in ARMS:
            compared = base.compare(scores[arm], scores["current"], bootstrap=True)
            results[year][arm] = {
                key: compared[key]
                for key in (
                    "candidate",
                    "control",
                    "delta_nll",
                    "ci_low",
                    "ci_high",
                    "raw_quality_pass",
                    "improvement_supported",
                )
            }
    base.write(
        OUT / "report.json",
        {
            "status": "COMPARED",
            "registration": base.ref(REG),
            "model": base.ref(FROZEN),
            "prediction": base.ref(target),
            "rows": len(predictions),
            "races": held.race_id.nunique(),
            "coverage": coverage,
            "guard_fallback_races": guard_fallbacks,
            "results": results,
        },
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {"register": register, "train": train, "evaluate": evaluate}
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
