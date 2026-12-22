"""Chronologically refit the first three hurdle overlays on signed archive inputs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import NamedTuple

import numpy as np
import pandas as pd

from . import stable_obstacle_clock_followup as research
from . import stable_obstacle_form_release as v4
from . import stable_obstacle_idm_followup as older


c, v3, v2, v1 = research.common, v4.v3, v4.v2, v4.v1
KEYS = tuple(v1.KEYS)
EARLIEST = 2009
LABEL_LAG_DAYS = 8
C7 = {"family": "experience", "focus": "field", "penalty": 0.03, "share": 0.75}
C7_RECIPE_SHA = "c7ecadf0918071c024835b706a3d5cac476604fec105875a35a66a9f0cef1a07"


class Coefficients(NamedTuple):
    c7: np.ndarray | None
    idm: np.ndarray | None
    clock: np.ndarray | None
    form: np.ndarray | None


@dataclass(frozen=True)
class EarlyResult:
    rows: pd.DataFrame
    probabilities: dict[str, np.ndarray]
    fallbacks: dict[str, dict[str, str]]
    coefficients: Coefficients
    clocks: np.ndarray
    form_source: tuple[pd.DataFrame, pd.DataFrame]


def _as_prior(rows, frame, name, keys=KEYS):
    c.require(
        not frame.empty
        and frame.race_date.notna().all()
        and not frame.duplicated(list(keys)).any()
        and frame.race_date.astype(str).str.len().eq(10).all(),
        f"HURDLE_EARLY_{name}_SOURCE",
    )
    upper = (
        date.fromisoformat(str(rows.race_date.max()))
        - timedelta(days=v1.inputs.LAG_DAYS)
    ).isoformat()
    return frame.loc[frame.race_date.le(upper)].reset_index(drop=True)


def _forecasts(rows, raw, coefficients, clocks, form_source):
    probabilities = {"v1": raw}
    fallbacks = {"v1": {}}

    def retain(stage, parent):
        probabilities[stage] = probabilities[parent].copy()
        fallbacks[stage] = dict.fromkeys(
            rows.race_id.astype(str).unique(), f"HURDLE_{stage.upper()}_WARMUP_ONLY"
        )

    if coefficients.c7 is None:
        retain("v2", "v1")
    else:
        probabilities["v2"], fallbacks["v2"] = v2.apply(
            rows, raw, rows.idm, coefficients.c7, coefficients.idm
        )
    if coefficients.clock is None:
        retain("v3", "v2")
    else:
        probabilities["v3"], fallbacks["v3"] = v3.apply(
            rows,
            probabilities["v2"],
            clocks,
            coefficients.clock,
            parent_fallback=fallbacks["v2"],
        )
    if coefficients.form is None:
        retain("v4", "v3")
    else:
        card = rows.assign(venue_code=rows.venue, track_code=3)
        probabilities["v4"], fallbacks["v4"] = v4._apply(
            card,
            probabilities["v3"],
            coefficients.form,
            form=form_source,
            parent_fallback=fallbacks["v3"],
        )
    return probabilities, fallbacks


def apply_alternate(control: EarlyResult, raw: np.ndarray) -> EarlyResult:
    """Apply the annual control's coefficients to the same runners with alternate v1."""
    raw = np.asarray(raw, dtype=float)
    c.require(
        raw.shape == control.probabilities["v1"].shape,
        "HURDLE_EARLY_ALTERNATE_RUNNER_SHAPE",
    )
    probabilities, fallbacks = _forecasts(
        control.rows, raw, control.coefficients, control.clocks, control.form_source
    )
    return EarlyResult(
        control.rows,
        probabilities,
        fallbacks,
        control.coefficients,
        control.clocks,
        control.form_source,
    )


def _full_fields(rows, mask):
    return (
        pd.Series(mask, index=rows.index)
        .groupby(rows.race_id)
        .transform("all")
        .to_numpy()
    )


def _supported(rows, stage):
    start = rows.jump_starts.to_numpy(float, na_value=np.nan)
    idm = rows.idm.to_numpy(float, na_value=np.nan)
    known = (
        np.isfinite(start)
        & (start >= 0)
        & (np.floor(start) == start)
        & np.isfinite(idm)
        & (idm > 0)
        & (idm <= 999.9)
    )
    if stage in ("v3", "v4"):
        kyi = rows[list(v3.KYI)].to_numpy(float, na_value=np.nan)
        known &= (np.isfinite(kyi) & (np.abs(kyi) <= 999.9)).all(axis=1)
    if stage == "v4":
        for key in ("distance", "venue"):
            values = rows[key].to_numpy(float, na_value=np.nan)
            known &= np.isfinite(values) & (values > 0)
    return _full_fields(rows, known)


def _training_panel(by_year, cutoff, stage, parent):
    candidates, field_counts = [], []
    seen = 0
    for result in by_year.values():
        rows = result.rows
        on_time = rows.race_date.le(cutoff)
        seen += rows.loc[on_time, "race_id"].nunique()
        mask = (
            on_time.to_numpy()
            & ~rows.race_id.isin(result.fallbacks[parent]).to_numpy()
            & _supported(rows, stage)
        )
        if not mask.any():
            continue
        block = rows.loc[mask].reset_index(drop=True).assign(v3_fallback="")
        clock = result.clocks[mask]
        candidates.append(
            older.Fold(
                block,
                result.probabilities[parent][mask],
                clock,
                np.zeros((len(block), 8)),
            )
        )
        field_counts.append(int(block.race_id.nunique()))
    if not candidates:
        return None, {"eligible_races": 0, "excluded_races": int(seen)}
    pooled = older._assemble(candidates)
    learn_through = str(pooled.rows.race_date.max())
    c.require(
        learn_through <= cutoff
        and not pooled.rows[list(KEYS)].duplicated().any()
        and sum(field_counts) == pooled.rows.race_id.nunique(),
        "HURDLE_EARLY_STAGE_LEARNING_DATE_OR_KEYS",
    )
    return pooled, {
        "eligible_races": sum(field_counts),
        "excluded_races": int(seen - sum(field_counts)),
        "learning_rows": len(pooled.rows),
        "learning_from": str(pooled.rows.race_date.min()),
        "learn_through": learn_through,
        "parent_outputs": f"chronological_{parent}",
    }


def _matrix_proof(matrix):
    return {"shape": list(matrix.shape), "sha256": c.digest(matrix.tolist())}


def _fit_early(by_year, cutoff, form_source):
    v2_rows, p_v2 = _training_panel(by_year, cutoff, "v2", "v1")
    v3_rows, p_v3 = _training_panel(by_year, cutoff, "v3", "v2")
    v4_rows, p_v4 = _training_panel(by_year, cutoff, "v4", "v3")
    c7, idm, clock, form = None, None, None, None
    if v2_rows is not None:
        c7, idm = v2._validate_coefficients(*older._fit_earlier_base(v2_rows, C7))
        p_v2["coefficients"] = {
            "experience": _matrix_proof(c7),
            "idm": _matrix_proof(idm),
        }
    if v3_rows is not None:
        clock = v3._coefficients(research._fit_clock(v3_rows))
        p_v3["coefficients"] = {"clock": _matrix_proof(clock)}
    if v4_rows is not None:
        values = research._form(form_source[0], v4_rows.rows, form_source[1])
        recipe = v4.RECIPE
        key = recipe["family"], recipe["weight"], recipe["penalty"]
        form = v4._coefficients(research._fit(v4_rows, values, (key,))[key])
        p_v4["coefficients"] = {"form": _matrix_proof(form)}
    return Coefficients(c7, idm, clock, form), {"v2": p_v2, "v3": p_v3, "v4": p_v4}


def fit_predict(
    profile,
    raw_by_year,
    history,
    clock_history,
    *,
    years,
    training_first=EARLIEST,
):
    """Use only the preceding archived annual OOF parents to fit v2, v3, and v4."""
    panel_years = tuple(sorted(int(year) for year in years))
    c.require(bool(panel_years), "HURDLE_EARLY_NO_TARGET_YEARS")
    ordered = range(training_first, panel_years[-1] + 1)
    raw_by_year = {int(year): raw for year, raw in raw_by_year.items()}
    c.require(
        len(set(panel_years)) == len(panel_years)
        and set(panel_years).issubset(ordered)
        and set(ordered).issubset(raw_by_year)
        and c.digest(C7) == C7_RECIPE_SHA
        and C7["share"] == v2.C7_SHARE
        and v1.inputs.LAG_DAYS == 7,
        "HURDLE_EARLY_FIXED_RECIPE_OR_YEARS",
    )
    rows = profile.loc[
        profile.race_date.between(f"{training_first}-01-01", f"{panel_years[-1]}-12-31")
    ].reset_index(drop=True)
    c.require(
        not rows.empty
        and not rows[list(KEYS)].duplicated().any()
        and rows[list(KEYS[:2]) + ["horse_number"]].equals(
            rows.sort_values([*KEYS[:2], "horse_number"])[
                list(KEYS[:2]) + ["horse_number"]
            ].reset_index(drop=True)
        ),
        "HURDLE_EARLY_PROFILE_ORDER",
    )
    known = _as_prior(rows, history[research.HISTORY_COLUMNS], "SED")
    # The historical clock tape has no runner-number column. Its unique identity
    # is the dated race plus the registered horse.
    clocks = _as_prior(rows, clock_history, "CLOCK", KEYS[:3])
    ratings = research._opponent_strength(known, pd.Index(rows.horse_id.unique()))
    clock_design = v3.clock.project(rows, clocks)
    all_years = rows.race_date.str[:4].astype(int).to_numpy()
    results, receipts = {}, {}
    for year in ordered:
        current = all_years == year
        block = rows.loc[current].reset_index(drop=True)
        prior_clocks = clock_design[current]
        raw = np.asarray(raw_by_year[year], dtype=float)
        c.require(
            len(block) > 0 and raw.shape == (len(block), 3),
            "HURDLE_EARLY_V1_ANNUAL_ALIGNMENT",
        )
        cutoff = (date(year, 1, 1) - timedelta(days=LABEL_LAG_DAYS)).isoformat()
        first_target = date.fromisoformat(str(block.race_date.min()))
        latest_target = date.fromisoformat(str(block.race_date.max()))
        target_history_max = (
            latest_target - timedelta(days=v1.inputs.LAG_DAYS)
        ).isoformat()
        form_source = (
            ratings.loc[ratings.race_date.le(target_history_max)].reset_index(
                drop=True
            ),
            clocks.loc[clocks.race_date.le(target_history_max)].reset_index(drop=True),
        )
        coefficients, proof = _fit_early(results, cutoff, form_source)
        probabilities, fallbacks = _forecasts(
            block, raw, coefficients, prior_clocks, form_source
        )
        c.require(
            all(
                date.fromisoformat(stage["learn_through"])
                <= first_target - timedelta(days=v1.inputs.LAG_DAYS)
                for stage in proof.values()
                if stage["eligible_races"]
            )
            and (
                year not in panel_years
                or all(item is not None for item in coefficients)
            ),
            "HURDLE_EARLY_EVALUATION_STAGE_UNFITTED",
        )
        results[year] = EarlyResult(
            block, probabilities, fallbacks, coefficients, prior_clocks, form_source
        )
        receipts[year] = {
            "correction_anchor": f"{year}-01-01",
            "eligible_label_through": cutoff,
            "first_target_racing_date": first_target.isoformat(),
            "latest_target_history_date": target_history_max,
            "stages": proof,
            "field_count": int(block.race_id.nunique()),
            "fallback_races": {name: len(items) for name, items in fallbacks.items()},
        }
    return results, receipts
