"""Replay the frozen preceding-season dirt rule with a strict eight-day first-race lag."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_previous_season as primary

t, c, d, a, mix, cal, common = (
    primary.training,
    primary.c,
    primary.d,
    primary.a,
    primary.mix,
    primary.cal,
    primary.common,
)
STUDY = mix.release.STUDIES / "stable-dirt-previous-season-20261201-v1"
YEAR = 2026
TRAIN_LIMIT = 8


def run(output):
    store = ArtifactStore(output.resolve())
    original = STUDY / "report.json"
    registered = STUDY / "selection.json"
    root = c._sealed(original, "report_sha")
    selection = c._sealed(registered, "selection_sha")
    c.REQUIRE(
        common.file_sha(registered) == root["outputs"]["selection.json"]
        and root["registration_sha"] == selection["registration_sha"]
        and root["decisions"] == selection["decisions"]
        and common.file_sha(Path(primary.__file__))
        == root["source_pins"][str(Path(primary.__file__))],
        "DIRT_PREVIOUS_SEASON_STRICT_SELECTION_CHANGED",
    )
    v5_path = c.serving.distance_release_path(mix.release.ROOT)
    evidence_path = mix.release.EVIDENCE / "report.json"
    anchor_path = cal.STUDY / "report.json"
    pins_path = cal.STUDY / "selection.json"
    model_path = mix.release.EVIDENCE / "2026/models/all_dirt/existing/joint"
    v5 = c._sealed(v5_path, "release_sha")
    evidence = c._sealed(evidence_path, "report_sha")
    anchors = c._sealed(anchor_path, "report_sha")
    pins = c._sealed(pins_path, "selection_sha")
    paths = (
        original,
        registered,
        v5_path,
        evidence_path,
        anchor_path,
        pins_path,
        Path(__file__),
        Path(primary.__file__),
        Path(t.__file__),
        model_path / "inputs.json",
        model_path / "model.txt",
    )
    refs = {str(p): common.file_sha(p) for p in paths}
    c.REQUIRE(
        all(
            refs[str(p)] == root["source_pins"][str(p)]
            for p in (
                v5_path,
                evidence_path,
                anchor_path,
                pins_path,
                model_path / "inputs.json",
                model_path / "model.txt",
            )
        ),
        "DIRT_PREVIOUS_SEASON_STRICT_INPUT_CHANGED",
    )
    registration = common.seal(
        {
            "original_report_sha": root["report_sha"],
            "original_selection_sha": selection["selection_sha"],
            "minimum_calendar_lag": TRAIN_LIMIT,
            "historical_availability": "Original formal SED times for fine-grained historical entries are not verified. Exclude the preceding result date exactly seven days before the first archived evaluation.",
            "rules": selection["rules"],
            "training_fits": 1,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    spec = common.read(model_path / "inputs.json")
    rows, raw, form, episodes = t._data(refs, spec, v5)
    target = rows.loc[rows.race_date.str.startswith(str(YEAR))]
    first = date.fromisoformat(target.race_date.min())
    cutoff = (first - timedelta(days=TRAIN_LIMIT)).isoformat()
    removed = rows.loc[
        rows.race_date.gt(cutoff) & rows.race_date.le(f"{YEAR - 1}-12-31")
    ]
    excluded = set(removed.race_date)
    c.REQUIRE(
        len(excluded) == 1
        and (first - date.fromisoformat(next(iter(excluded)))).days == a.LAG
        and all(
            r["days_between"] >= TRAIN_LIMIT
            for y, r in root["model_fits"].items()
            if y != str(YEAR)
        ),
        "DIRT_PREVIOUS_SEASON_STRICT_EXCLUSION_CHANGED",
    )
    models, fitted_spec, fit = primary._fit(
        rows.loc[~rows.race_date.isin(excluded)], YEAR, first.isoformat(), spec, store
    )
    c.REQUIRE(
        fit["last_training_day"] <= cutoff and fit["days_between"] >= TRAIN_LIMIT,
        "DIRT_PREVIOUS_SEASON_STRICT_LAG_NOT_APPLIED",
    )
    cohort = cal._read_cohort(str(YEAR), target, anchors, pins, refs)
    history_base = mix._aligned(cohort[1], episodes[str(YEAR)])
    history = t._eval(
        cohort,
        history_base,
        models,
        fitted_spec,
        selection["rules"],
        store,
        development=False,
    )
    morning = t._morning(form, raw, evidence, refs)
    morning_cohort = cal._read_cohort("morning", morning, anchors, pins, refs)
    name = "morning/predictions.parquet"
    stored = mix._read(mix.release.EVIDENCE / name, evidence["output_pins"][name], refs)
    base = mix._aligned(
        morning_cohort[1],
        stored.rename(columns={f"production_{k}": k for k in primary.PRED}),
    )
    sizes = d.refine.prev._fast_layout(morning_cohort[1])[0]
    p = t._marginals(
        lgb.Booster(model_file=str(model_path / "model.txt")),
        morning_cohort[1],
        spec,
        sizes,
    )
    w = np.repeat(
        np.where(d._fields(morning_cohort[1], sizes)["short"], 0.25, 0.5), sizes
    )[:, None]
    c.REQUIRE(
        np.allclose(base + w * (p - base), morning_cohort[2][t.V5], atol=1e-12, rtol=0),
        "DIRT_PREVIOUS_SEASON_STRICT_MORNING_ANCHOR_CHANGED",
    )
    live = t._eval(
        morning_cohort,
        base,
        models,
        fitted_spec,
        selection["rules"],
        store,
        development=False,
    )
    result = common.seal(
        {
            "registration_sha": registration["registration_sha"],
            "strict_cutoff": cutoff,
            "excluded_races": int(removed.race_id.nunique()),
            "excluded_runners": int(len(removed)),
            "excluded_dates": sorted(excluded),
            "fit": fit,
            "evidence": {str(YEAR): history, "morning": live},
            "other_historical_years_unchanged": ["2023", "2024", "2025"],
            "source_pins": refs,
            "outputs": {
                str(p.relative_to(store.root)): common.file_sha(p)
                for p in store.root.rglob("*")
                if p.is_file()
            },
        },
        "report_sha",
    )
    return store.write_json("report.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
