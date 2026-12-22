"""Verify frozen obstacle campaign timing candidates in earlier chronological replays."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_v4_campaign_timing as timing
from . import stable_obstacle_v4_field_rematches as replay

ref, old, common, study = replay.ref, replay.old, replay.common, replay.study
EARLY = (2015, 2016, 2017)
MIDDLE = (2018, 2019, 2020, 2021, 2022)
TRAIN = replay.older.TRAIN


def _base_vintages(rows, history, coefficients, base, evidence, signed, pins):
    years = (2009, *TRAIN, *EARLY, *MIDDLE)
    eligible = rows.loc[rows.race_date.str[:4].astype(int).isin(years)].reset_index(
        drop=True
    )
    dates = eligible.race_date.str[:4].astype(int).to_numpy()
    clocks = replay.champion.clock.project(eligible, coefficients[3])
    _, experience, _ = old.replay._recipe(pins)
    folds, chronology = {}, {}
    for year in years:
        frame, prob, borders = ref._historical(rows, base, evidence, year)
        mask = dates == year
        common.require(
            borders["train_last"] < borders["calibration_last"] < borders["eval_first"],
            "OBSTACLE_CAMPAIGN_CONFIRMATION_CHRONOLOGY",
        )
        pd.testing.assert_frame_equal(
            frame[replay.KEYS],
            eligible.loc[mask, replay.KEYS].reset_index(drop=True),
            check_exact=True,
        )
        folds[year] = old.Fold(frame, prob, clocks[mask], np.zeros((len(prob), 8)))
        chronology[str(year)] = {
            key: borders[key]
            for key in ("train_last", "calibration_last", "eval_first")
        }

    def earlier_fit(years):
        return old._fit_earlier_base(
            old._assemble([folds[y] for y in years]), experience
        )

    early_base = earlier_fit(replay.champion.clock.OLD_FIT)
    v2_training, v3_training = [], []
    for year in TRAIN:
        v2 = old._rebased(folds[year], earlier_fit(range(2009, year)))
        if v2_training:
            clock_fit = study._fit_clock(old._assemble(v2_training))
            p, failures = replay.champion.v3.apply(
                v2.rows, v2.probabilities, v2.clock, clock_fit
            )
        else:
            p, failures = v2.probabilities, {}
        v3_training.append(
            v2._replace(
                rows=v2.rows.assign(
                    v3_fallback=v2.rows.race_id.map(failures).fillna("")
                ),
                probabilities=p,
            )
        )
        v2_training.append(v2)
    clock_fit = study._fit_clock(old._assemble(v2_training))
    form = study._opponent_strength(history, pd.Index(eligible.horse_id.unique()))
    form_key = tuple(replay.champion.RECIPE[k] for k in ("family", "weight", "penalty"))
    v3_training = old._assemble(v3_training)
    form_fit = study._fit(
        v3_training, study._form(form, v3_training.rows, coefficients[3]), [form_key]
    )
    panels = {}
    for year in (*EARLY, *MIDDLE):
        fold = study._clock_baseline(folds[year], early_base, clock_fit)
        features = study._form(form, fold.rows, coefficients[3])
        p = next(study._score(fold, features, form_fit, (replay.champion.RECIPE,)))[1]
        panels[year] = (
            ref._panel(fold.rows, p),
            fold.rows.v3_fallback.eq("").to_numpy(bool),
        )

    path = ref.ROOT / replay.champion.STUDY / "older_pooled-predictions.parquet"
    frame = replay.reference._parquet(
        path, signed["prediction_files"]["older_pooled"], pins
    )
    names = [f"{replay.champion.RULE[:12]}_{head}" for head in replay.HEADS]
    for year in EARLY:
        rows = frame.loc[frame.race_date.str.startswith(str(year))].reset_index(
            drop=True
        )
        panel, guard = panels[year]
        pd.testing.assert_frame_equal(
            rows[replay.KEYS], panel.rows[replay.KEYS], check_exact=True
        )
        np.testing.assert_allclose(
            panel.p, rows[names].to_numpy(float), atol=1e-12, rtol=0
        )
        np.testing.assert_array_equal(guard, rows.v3_fallback.eq("").to_numpy(bool))
    return panels, chronology


@threadpool_limits.wrap(limits=1)
def run(source, output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    report = replay.reference._read(source / "report.json", "report_sha", pins)
    registration = replay.reference._read(
        source / "registration.json", "registration_sha", pins
    )
    selection = replay.reference._read(source / "selection.json", "selection_sha", pins)
    common.require(
        report["registration_sha"]
        == selection["registration_sha"]
        == registration["registration_sha"]
        and report["selection_sha"] == selection["selection_sha"]
        and registration["source_sha"][str(Path(timing.__file__))]
        == common.file_sha(Path(timing.__file__))
        and not report["same_day_odds_used"]
        and report["all_three_all_periods"],
        "OBSTACLE_CAMPAIGN_CONFIRMATION_LOCK",
    )
    predictions = replay.reference._parquet(
        source / "morning-predictions.parquet",
        report["prediction_files"]["morning"],
        pins,
    )
    finalists = {
        key: report["selected"][key] for key in report["all_three_all_periods"]
    }
    actual_changed = {}
    heads = [f"v4_{h}" for h in replay.HEADS]
    for rule in finalists:
        values = predictions[[f"{rule[:12]}_{h}" for h in replay.HEADS]].to_numpy()
        changed = np.max(np.abs(values - predictions[heads].to_numpy()), axis=1) > 1e-12
        actual_changed[rule] = {
            "races": int(predictions.loc[changed, "race_id"].nunique()),
            "runners": int(changed.sum()),
        }

    anchor, _, signed, base, _, evidence, coefficients, history, rows = (
        replay._signed_prior(pins)
    )
    common.require(
        anchor["release_sha"] == report["v4_release_sha"],
        "OBSTACLE_CAMPAIGN_CONFIRMATION_PARENT",
    )
    learn = replay.older._older_training(
        rows, history, coefficients[3], base, evidence, pins
    )
    fit = timing._fit(learn, finalists.values(), history)
    panels, chronology = _base_vintages(
        rows, history, coefficients, base, evidence, signed, pins
    )
    scores = {}
    grouped = {str(year): (panel, guard) for year, (panel, guard) in panels.items()}
    for period, years in [("older_pooled", EARLY), ("middle_pooled", MIDDLE)]:
        subset = [panels[y] for y in years]
        frame = pd.concat([p.rows for p, _ in subset], ignore_index=True)
        grouped[period] = (
            ref._panel(frame, np.concatenate([p.p for p, _ in subset])),
            np.concatenate([g for _, g in subset]),
        )
    for period, (panel, guard) in grouped.items():
        features = timing._composition(panel, timing._features(history, panel.rows))
        scores[period] = {
            k: result
            for k, _, _, result in timing._evaluate(
                panel,
                guard,
                features,
                fit,
                list(finalists.values()),
            )
        }
    wins = {
        k: [
            name
            for name, results in scores.items()
            if results[k]["races_adjusted"] > 0
            and max(results[k]["delta"].values()) < 0
        ]
        for k in finalists
    }
    result = {
        "v4_release_sha": anchor["release_sha"],
        "source_report_sha": report["report_sha"],
        "time_order": chronology,
        "fit_years": list(TRAIN),
        "frozen_rules": finalists,
        "same_day_odds_used": False,
        "older_anchor_prediction_parity_atol": 1e-12,
        "original_morning_changed_above_1e12": actual_changed,
        "passes": wins,
        "results": scores,
        "source_sha": pins,
        "limits": [
            "Earlier v4 and challenger coefficients are separately fit before 2015."
        ],
    }
    print(
        store.write_json("confirmation.json", common.seal(result, "report_sha")),
        flush=True,
    )
    print("Simultaneous earlier improvement:", wins, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.source.resolve(), args.output.resolve())
