"""Describe the signed dirt foundation's residuals on 2024–25 JRDB archives."""

from __future__ import annotations

import argparse
from pathlib import Path
from zoneinfo import ZoneInfo
from datetime import datetime

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_dirt_srb_pace as pace


c, flat, fitting = pace.c, pace.flat, pace.fitting
KEYS, LABELS, HEADS = pace.KEYS, pace.LABELS, pace.HEADS
OUT = pace.OUT.with_name("stable-goal-dirt-annual-diagnostic-20261205-v3")
PERIOD = ("2024-01-01", "2026-01-01")
BINS = {
    "distance": (0, 1200, 1400, 1700, 1800, 2400, np.inf),
    "field_size": (0, 7, 11, 14, 16, 19),
    "age": (0, 2, 3, 4, 5, 7, np.inf),
    "carried_weight": (0, 52, 54, 56, 58, 60, np.inf),
    "previous_days_ago": (-1, 14, 35, 70, 140, 280, np.inf),
    "form_surface_starts": (-1, 0, 1, 3, 5, np.inf),
    "past_relative_clock_rank_300d": (-np.inf, 0.15, 0.35, 0.55, 0.75, np.inf),
    "form_last_distance_gap": (-np.inf, -300, -101, 99, 299, np.inf),
    "maximum_win_probability": (0, 0.15, 0.25, 0.35, 0.5, 0.65, 1),
    "win_rank": (0, 1, 2, 3, 5, 8, 19),
    "srb_dirt_known_starts": (-1, 0, 1, 2, 3, 4),
}
FIELDS = ("venue_code", "grade_code", "sex_code", "form_last_same_surface")


def _signed(pins):
    read = flat.production._doc
    base = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    prep = read(pace.OUT / "inputs.json", "inputs_sha", pins)
    result = read(pace.OUT / "raw-report.json", "report_sha", pins)
    policy = read(pace.OUT / "registration.json", "registration_sha", pins)
    c.require(
        base["inputs_sha"] == prep["source_inputs_sha"]
        and prep["inputs_sha"] == policy["inputs_sha"]
        and policy["registration_sha"] == result["registration_sha"],
        "DIRT_ANNUAL_DIAGNOSTIC_SOURCE_CHAIN",
    )
    features = "dirt_archive_full.parquet"
    projection = "archive.parquet"
    return (
        flat._checked_file(fitting.OUT / features, base["files"][features], pins),
        flat._checked_file(pace.OUT / projection, result["files"][projection], pins),
        flat._checked_file(
            pace.OUT / "inputs" / projection, prep["files"][projection], pins
        ),
    )


def _only_years(path, cols):
    return pd.read_parquet(
        path,
        columns=list(cols),
        filters=[("race_date", ">=", PERIOD[0]), ("race_date", "<", PERIOD[1])],
    )


def _join(paths):
    features = [
        *filter(
            lambda key: (
                key
                not in ("maximum_win_probability", "win_rank", "srb_dirt_known_starts")
            ),
            BINS,
        ),
        *FIELDS,
    ]
    signed = _only_years(paths[0], (*KEYS, *LABELS, *features))
    probabilities = _only_years(
        paths[1], (*KEYS, *LABELS, *(f"current_{head}" for head in HEADS))
    )
    pd.testing.assert_frame_equal(
        flat._order(signed)[[*KEYS, *LABELS]],
        flat._order(probabilities)[[*KEYS, *LABELS]],
        check_exact=True,
        check_dtype=False,
    )
    pace_input = _only_years(paths[2], (*KEYS, "srb_dirt_known_starts"))
    projections = flat._join(
        signed, probabilities, [f"current_{head}" for head in HEADS]
    )
    return flat._order(flat._join(projections, pace_input, ["srb_dirt_known_starts"]))


def _bins(values, bins):
    return pd.cut(values, bins).astype("string").fillna("missing")


def _runner_losses(rows):
    cohort = fitting.parent.scoring.Cohort(
        rows.assign(**{head: rows[f"current_{head}"] for head in HEADS})
    )
    pd.testing.assert_frame_equal(
        rows[KEYS].reset_index(drop=True), cohort.rows[KEYS], check_dtype=False
    )
    label = np.column_stack([cohort.win, cohort.top2, cohort.place])
    model = np.column_stack(
        [cohort.p[:, :2], cohort.p[np.arange(len(rows)), cohort.depth]]
    )
    residual = model - label
    c.require(
        rows.place_training_eligible.all()
        and np.isfinite(residual).all()
        and rows.groupby("race_id").race_date.nunique().eq(1).all(),
        "DIRT_ANNUAL_DIAGNOSTIC_LABELS",
    )
    return model, label, residual


def _summary(groups, rows, values):
    model, label, residual = values
    source = rows[["race_date", "race_id"]].copy()
    source["group"] = np.asarray(groups, dtype=str)
    heads = ("win", "top2", "paid_place")
    for i, head in enumerate(heads):
        source[f"forecast_{head}"] = model[:, i]
        source[f"observed_{head}"] = label[:, i]
        source[f"residual_{head}"] = residual[:, i]
        source[f"sq_{head}"] = residual[:, i] ** 2
    source["cross_entropy"] = np.where(
        label[:, 0] == 1, -np.log(model[:, 0].clip(1e-12)), 0
    )
    columns = [name for name in source if name not in ("race_date", "race_id", "group")]
    output = {}
    for key, data in source.groupby("group", sort=True):
        average = data[columns].mean().to_dict()
        days = data.groupby("race_date")[[f"residual_{head}" for head in heads]].mean()
        result = {
            head: {
                "forecast": average[f"forecast_{head}"],
                "observed": average[f"observed_{head}"],
                "predicted_minus_observed": average[f"residual_{head}"],
                "brier": average[f"sq_{head}"],
                "day_residual_sd": float(days[f"residual_{head}"].std(ddof=0)),
            }
            for head in heads
        }
        winners = data.observed_win.sum()
        output[key] = {
            "races": int(data.race_id.nunique()),
            "racing_days": int(data.race_date.nunique()),
            "runners": len(data),
            "conditional_winner_nll": float(data.cross_entropy.sum() / winners)
            if winners
            else None,
            "per_event": result,
        }
    return output


def _describe(rows):
    base = rows["current_win_probability"]
    working = rows.assign(
        maximum_win_probability=base.groupby(rows.race_id).transform("max"),
        win_rank=base.groupby(rows.race_id).rank(method="first", ascending=False),
    )
    values = _runner_losses(working)
    groups = {name: _bins(working[name], bounds) for name, bounds in BINS.items()}
    groups.update(
        {name: working[name].astype("string").fillna("missing") for name in FIELDS}
    )
    for name in ("age", "field_size", "distance"):
        groups[f"{name}_by_win_rank"] = groups[name] + " / " + groups["win_rank"]
    for name in ("age", "sex_code"):
        mixed = working.groupby("race_id")[name].transform("nunique").gt(1)
        groups[f"{name}_by_composition"] = (
            groups[name] + " / " + mixed.map({True: "mixed", False: "uniform"})
        )
    female = working.sex_code.eq(2).astype(int)
    rivals = (female.groupby(working.race_id).transform("sum") - female) / (
        working.field_size - 1
    )
    groups["sex_by_female_rival_share"] = (
        groups["sex_code"] + " / " + _bins(rivals, (-1, 1 / 3, 2 / 3, 1))
    )
    return {name: _summary(group, working, values) for name, group in groups.items()}


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    parent = _signed(pins)
    reg = c.seal(
        {
            "period": list(PERIOD),
            "cohort": "2024–25 revised, one-to-one matched JRDB dirt fields; diagnostic only.",
            "bins": {
                name: [x if np.isfinite(x) else str(x) for x in bounds]
                for name, bounds in BINS.items()
            },
            "categories": list(FIELDS),
            "paid_projection": "Signed official eligible place labels and the canonical race-specific paid depth. Supersedes v1's size-only depth approximation and v2's incomplete pandas-index comparison.",
            "composition_panels": "Supplementary diagnostics on 2024–25 only, after seeing the first age/sex residuals. The candidate holdout is untouched.",
            "uses_saved_morning_results": False,
            "does_not_query_final_cohorts": True,
            "source_pins": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)
    rows = _join(parent)
    c.require(rows.race_id.nunique() == 3324, "DIRT_ANNUAL_DIAGNOSTIC_CENSUS")
    period = {"all": rows}
    period.update(dict(tuple(rows.groupby(rows.race_date.str[:4], sort=True))))
    report = c.seal(
        {
            "registration_sha": reg["registration_sha"],
            "checked_at": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
            "races": int(rows.race_id.nunique()),
            "runners": len(rows),
            "descriptive_only": True,
            "results": {name: _describe(results) for name, results in period.items()},
        },
        "report_sha",
    )
    return store.write_json("report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.output), flush=True)
