"""Freeze a turf open-class form attenuation on the 2024 development window."""

from __future__ import annotations

import argparse
from datetime import date
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v12_turf_juvenile_lineage as turf
from . import stable_v12_turf_runner_scope_diagnostic as diagnosis
from . import stable_v7_dirt_transfer_replay as old22
from . import stable_v7_probability_candidates_older as old

s = diagnosis.study
p, c, audit = diagnosis.p, diagnosis.c, diagnosis.a
METRICS, HEADS, KEYS = diagnosis.METRICS, diagnosis.HEADS, diagnosis.KEYS
PRIOR = p.ROOT / "stable-v12-turf-runner-scope-diagnostic-20261202-v1"
MATCHED = (
    p.ROOT / "stable-morning-matched-diagnostics-20261202-v2" / "matched-fields.parquet"
)
SHARES = (0.05, 0.10, 0.15, 0.25, 0.35)
OPEN_MULTIPLIERS = (0.0, 0.25, 0.50, 0.75)
RULES = {f"uniform_{share:.2f}": (share, 1.0) for share in SHARES} | {
    f"open_{share:.2f}_{ratio:.2f}": (share, ratio)
    for share, ratio in product(SHARES, OPEN_MULTIPLIERS)
}


def _open(panel, source):
    meta = panel.rows[KEYS].merge(
        source[[*KEYS, "joken_code"]], on=KEYS, how="left", validate="one_to_one"
    )
    pd.testing.assert_frame_equal(panel.rows[KEYS], meta[KEYS], check_dtype=False)
    c.require(meta.joken_code.notna().all(), "TURF_OP_ATTENUATION_CLASS_MISSING")
    classes = meta.joken_code.astype(str).str.strip().to_numpy()
    np.testing.assert_array_equal(classes, classes[panel.starts][panel.races])
    return classes[panel.starts] == "OP"


def _predictions(period, coeff, prior_rule, is_open, frozen):
    panel, features, trust, _, _ = period
    adjusted = panel._balanced(
        (features[prior_rule["family"]] @ coeff) * trust[prior_rule["trust"]][:, None]
    )
    residual = adjusted - panel.p
    predictions = {"previous": panel.p + prior_rule["share"] * residual}
    for label, (share, ratio) in frozen.items():
        weights = np.where(is_open, share * ratio, share)
        predictions[label] = panel.p + weights[panel.races, None] * residual
        if label == "open_aware":
            predictions["equal_mean_uniform"] = panel.p + weights.mean() * residual
        if ratio == 0:
            np.testing.assert_array_equal(
                predictions[label][is_open[panel.races]], panel.p[is_open[panel.races]]
            )
    for values in predictions.values():
        panel.check(values)
    return predictions


def _compare(panel, predictions, cohorts):
    output = {}
    for name, mask in cohorts.items():
        if not mask.any():
            continue
        alternatives = {
            "v12": panel,
            **{
                label: p.Panel(
                    panel.rows.assign(
                        **dict(zip(HEADS, predictions[label].T, strict=True))
                    )
                )
                for label in ("previous", "uniform", "equal_mean_uniform")
            },
        }
        output[name] = {
            label: {
                ref: s.scores._score(other, values, mask, detail=True)
                for ref, other in alternatives.items()
                if ref == "v12" or (label == "open_aware" and ref != label)
            }
            for label, values in predictions.items()
        }
    return output


def _older(pins, frozen, prior_rule, rule_check):
    incumbent = audit._sealed(turf.v10.release_path(turf.ROOT), "release_sha", pins)
    _, metadata, raw_manifest = turf.v10.verify_release(turf.ROOT, incumbent)
    form_path = turf.serving.artifact_root(turf.ROOT) / "release/form.parquet"
    c.require(
        c.file_sha(form_path) == raw_manifest["files"][form_path.name],
        "TURF_OP_VINTAGE_FORM",
    )
    pins[str(form_path)] = raw_manifest["files"][form_path.name]
    needed = list(dict.fromkeys([*KEYS, *s.clock.RAW, *turf.H.RAW]))
    form = pd.read_parquet(
        form_path, columns=needed, filters=[("race_date", "<", "2023-01-01")]
    )
    clocks = turf.H._clock_facts(form[[*KEYS, *turf.H.RAW]], metadata)
    facts = s.clock._facts(
        form.loc[form.race_date.ge(s.clock.EARLIEST), [*KEYS, *s.clock.RAW]]
    )
    evidence = s._evidence(facts, s.clock._pars(facts))
    older, sources, features_sha = old._older_panels()
    joined = {y: older["turf", y] for y in ("2020", "2021")}
    report = audit._sealed(old22.VINTAGE / "report.json", "report_sha", pins)
    name = "turf/forecasts.parquet"
    joined["2022"] = p.Panel(
        audit._table(old22.VINTAGE / name, report["outputs"][name], pins)
    )
    path = p.forecast.dirt.t.HISTORY
    c.require(c.file_sha(path) == features_sha, "TURF_OP_VINTAGE_CARDS")
    pins[str(path)] = features_sha
    columns = list(
        dict.fromkeys([*KEYS, *turf.CARD, *diagnosis.COLUMNS, *s.clock.CARD])
    )
    cards = pd.read_parquet(
        path,
        columns=columns,
        filters=[
            ("track_code", "==", 1),
            ("race_date", ">=", "2020-01-01"),
            ("race_date", "<", "2023-01-01"),
        ],
    )
    prepared = {}
    for year, panel in joined.items():
        raw = panel.rows[KEYS].merge(cards, on=KEYS, how="left", validate="one_to_one")
        c.require(
            raw.track_code.eq(1).all() and raw.distance.gt(0).all(),
            "TURF_OP_VINTAGE_ROW",
        )
        anchors = turf.H._design(panel, raw, clocks)[0][turf.v10.RECIPE["family"]]
        prepared[year] = panel, raw, anchors, s._project(raw, evidence)
    output = {}
    for fit_year, held in (("2020", "2021"), ("2021", "2022")):
        base_fit, _, fit_x, fit_evidence = prepared[fit_year]
        base_held, raw, held_x, held_evidence = prepared[held]
        c.require(
            (
                date.fromisoformat(base_held.days.min())
                - date.fromisoformat(base_fit.days.max())
            ).days
            > s.LAG,
            "TURF_OP_VINTAGE_TIME",
        )
        slope = turf.prior.residual._fit(base_fit, fit_x, turf.v10.RECIPE["penalty"])
        train = turf.replay._incumbent(base_fit, fit_x, slope)
        panel = turf.replay._incumbent(base_held, held_x, slope)
        x, _ = s._design(train, fit_evidence)
        x_test, trust = s._design(panel, held_evidence)
        coeff = s.scores._fit(train, x[prior_rule["family"]], "runner_calibrated", 0.18)
        is_open = _open(panel, raw)
        predictions = _predictions(
            (panel, x_test, trust, held_evidence, None),
            coeff,
            prior_rule,
            is_open,
            frozen,
        )
        scores = _compare(
            panel,
            predictions,
            {"whole": np.ones(len(is_open), bool), "OP": is_open, "non_OP": ~is_open},
        )
        for name, stage in scores.items():
            key = {"whole": "whole", "OP": "OP", "non_OP": "other"}[name]
            expected = rule_check["results"][held]["results"][key]["comparisons"]["v12"]
            values = stage["previous"]["v12"]
            for metric in diagnosis.ALL_METRICS:
                found = (
                    values["runner_win_brier_delta"]
                    if metric == "runner_win_brier"
                    else values["delta"][metric]
                )
                c.require(
                    abs(found - expected[metric]["delta"]) <= 1e-12,
                    "TURF_OP_VINTAGE_REPLAY_CHANGED",
                )
        output[held] = {"fit_year": fit_year, "results": scores}
    return {"results": output, "vintage_sources": sources}


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path)): c.file_sha(Path(path))
        for path in (__file__, diagnosis.__file__, s.__file__)
    }
    source_diag = audit._sealed(PRIOR / "report.json", "report_sha", pins)
    vintage_diag = audit._sealed(
        PRIOR / "earlier-op-confirmation.json", "report_sha", pins
    )
    c.require(
        vintage_diag["parent_report_sha"] == source_diag["report_sha"],
        "TURF_OP_DIAGNOSTIC_PARENTS",
    )
    active, panels = s._inputs(pins)
    history = p.forecast.dirt.t.HISTORY
    c.require(c.file_sha(history) == pins[str(history)], "TURF_OP_ARCHIVE_HASH")
    cards = pd.read_parquet(
        history,
        columns=[*KEYS, "joken_code"],
        filters=[("race_date", ">=", "2024-01-01")],
    )
    previous_selection = {}
    previous, signed, parent = diagnosis._verify_replay(
        diagnosis.REF, previous_selection, active, pins
    )
    c.require(source_diag["parent_report_sha"] == parent, "TURF_OP_PARENT_RELIABILITY")
    previous_rule = previous_selection["locked"][diagnosis.CANDIDATE]
    coeff = np.asarray(previous_selection["coefficients"][previous_rule["family"]])
    matched_report, matches = s.pace._matched_fields(MATCHED.resolve(), pins)
    c.require(
        matched_report["flat_release_sha"] == active["release_sha"]
        and active["release_sha"] == source_diag["release_sha"],
        "TURF_OP_RELEASE",
    )
    panel_2024 = panels["turf"]["2024"][0]
    op_2024 = _open(panel_2024, cards)
    registry = c.seal(
        {
            "rules": RULES,
            "parent_report_sha": parent,
            "motivating_diagnostic_sha": source_diag["report_sha"],
            "release_sha": active["release_sha"],
            "fit_cutoff": s.FIT_END,
            "same_day_odds_used": False,
            "selection": "Minimize the maximum candidate relative change in winner NLL, top2 Brier and actual paid-place Brier on 2024 H2. Freeze one per family.",
            "row_level_control": "Same runner-specific risk correction as the frozen recipe; equal-mean comparator changes share averaging alone.",
            "source_sha": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", registry)
    dev = panel_2024.days > s.FIT_END
    forecasts = _predictions(
        panels["turf"]["2024"], coeff, previous_rule, op_2024, RULES
    )
    dev_scores = {
        key: s.scores._score(panel_2024, values, dev)
        for key, values in forecasts.items()
    }
    winners = {
        label: min(
            (key for key in RULES if key.startswith(prefix)),
            key=lambda key: (dev_scores[key]["worst_relative"], key),
        )
        for label, prefix in (("open_aware", "open_"), ("uniform", "uniform_"))
    }
    frozen = {label: RULES[k] for label, k in winners.items()}
    plan = c.seal(
        {
            "registration_sha": registry["registration_sha"],
            "selected": winners,
            "parameters": frozen,
            "2024_h2_races": int(dev.sum()),
            "2024_h2_OP": int((op_2024 & dev).sum()),
            "development": dev_scores,
        },
        "selection_sha",
    )
    store.write_json("selection.json", plan)
    print("Frozen", winners, frozen, flush=True)
    scores, rows = {}, []
    morning, native, added, _ = s.morning.load("turf", pins)
    for year in diagnosis.PERIODS:
        period = panels["turf"][year]
        panel = period[0]
        is_open = _open(panel, native if year == "morning" else cards)
        scopes = {
            "whole": np.ones(len(is_open), bool),
            "OP": is_open,
            "non_OP": ~is_open,
        }
        values = _predictions(period, coeff, previous_rule, is_open, frozen)
        if year == "morning":
            np.testing.assert_array_equal(morning.p, panel.p)
            np.testing.assert_array_equal(period[-1], added)
            old_saved = signed.loc[signed.candidate.eq(diagnosis.CANDIDATE)]
            np.testing.assert_allclose(
                values["previous"],
                old_saved[[f"candidate_{h}" for h in HEADS]].to_numpy(),
                atol=1e-12,
                rtol=0,
            )
            scopes.update(original=~added, additional=added)
            for label, vector in {"v12": panel.p, **values}.items():
                frame = panel.rows[KEYS].assign(candidate=label)
                for col, series in zip(HEADS, vector.T, strict=True):
                    frame[col] = series
                rows.append(frame)
        else:
            names = panel.rows.race_id.iloc[panel.starts].astype(str)
            is_match = names.isin(matches["turf", year]).to_numpy(bool)
            c.require(
                is_match.sum() == len(matches["turf", year]), "TURF_OP_MATCHED_KEYS"
            )
            scopes["matched"] = is_match
        scores[year] = _compare(panel, values, scopes)
        trial = scores[year]["whole"]["open_aware"]["v12"]
        print(
            year,
            trial["races"],
            trial["delta"],
            trial["runner_win_brier_delta"],
            flush=True,
        )
        reliability_check = previous["scores"][
            "morning_all" if year == "morning" else year
        ][diagnosis.CANDIDATE]
        replay = scores[year]["whole"]["previous"]["v12"]
        for m in METRICS:
            c.require(
                abs(replay["delta"][m] - reliability_check["delta"][m]) <= 1e-12,
                "TURF_OP_PARENT_REPLAY",
            )
    path = store.write_parquet(
        "morning-vectors.parquet", pd.concat(rows, ignore_index=True)
    )
    older_result = _older(pins, frozen, previous_rule, vintage_diag)
    report = c.seal(
        {
            "release_sha": active["release_sha"],
            "registration_sha": registry["registration_sha"],
            "selection_sha": plan["selection_sha"],
            "source_sha": pins,
            "same_day_odds_used": False,
            "screened": len(RULES),
            "fixed": frozen,
            "scores": scores,
            "older_chronological_replays": older_result,
            "morning_vectors_sha": c.file_sha(path),
            "limitations": [
                "The OP mechanism was motivated by earlier evaluation results. All numeric choices here use only 2024 H2; replay cohorts were previously inspected.",
                "Archived native cards are reconstructed and all six saved dates were previously observed.",
                "The same correction coefficient vector is used in both share policies; only race-level calibration share changes.",
            ],
        },
        "report_sha",
    )
    print(store.write_json("report.json", report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
