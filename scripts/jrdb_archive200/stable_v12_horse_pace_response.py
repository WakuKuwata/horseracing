"""Evaluate a single rank correction driven by each horse's causal pace response."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import stable_v12_pace_scenarios as pace

p, common, scores, baseline = pace.p, pace.common, pace.scores, pace.baseline
KEYS, HEADS, LAG = pace.KEYS, pace.HEADS, pace.LAG
FAMILIES = ("traits_only", "style_pace", "horse_response", "joint")
SCOPES = ("clock", "two_scenarios")
SHARES = (0.15, 0.35, 0.60)
REF_END = "2021-12-31"
RESPONSE_LOOKBACK = 730
RESPONSE_PRIOR_RUNS = 1.5
ARCHIVE_PATH = baseline.serving.artifact_root(baseline.ROOT) / "release/form.parquet"


class Period(NamedTuple):
    panel: object
    race: np.ndarray
    traits: np.ndarray
    response: np.ndarray
    scenarios: np.ndarray
    scopes: dict
    outcome: np.ndarray
    additional: np.ndarray | None


def _early_fields(raw):
    valid = (
        raw.first_3f.between(28, 46)
        & raw.finish_order.notna()
        & ~raw.abnormal_code.isin((3, 4))
    )
    rows = raw.loc[
        valid, ["race_id", "race_date", "track_code", "distance", "first_3f"]
    ]
    exists = rows.groupby("race_id").first_3f.transform("size") >= 5
    leaders = rows.loc[exists].sort_values("first_3f", kind="stable")
    leaders = leaders.loc[leaders.groupby("race_id").cumcount() < 3]
    fields = leaders.groupby(
        ["race_id", "race_date", "track_code", "distance"], as_index=False
    ).first_3f.median()
    fields["venue"] = fields.race_id.str[4:6].astype(int)
    fields["distance_band"] = np.digitize(fields.distance, [1401, 1801, 2201])
    return fields


def _thresholds(fields):
    reference = fields.loc[fields.race_date <= REF_END]
    common.require(not reference.empty, "PACE_RESPONSE_REFERENCE_EMPTY")
    by = (
        ["track_code", "venue", "distance"],
        ["track_code", "distance"],
        ["track_code", "distance_band"],
    )
    result = []
    for group in by:
        clock = reference.groupby(group).first_3f
        quantiles = clock.quantile([1 / 3, 2 / 3]).unstack()
        quantiles.columns = ["fast_limit", "normal_limit"]
        supported = (clock.size() >= 30) & (
            quantiles.fast_limit < quantiles.normal_limit
        )
        result.append((group, quantiles.loc[supported]))
    return result


def _pace_classes(fields, tables):
    limits = np.full((len(fields), 2), np.nan)
    for group, thresholds in tables:
        current = (
            fields[group]
            .join(thresholds, on=group)[["fast_limit", "normal_limit"]]
            .to_numpy(float)
        )
        use = ~np.isfinite(limits[:, 0]) & np.isfinite(current).all(axis=1)
        limits[use] = current[use]
    known = np.isfinite(limits[:, 0])
    clock = fields.first_3f.to_numpy(float)
    values = np.where(known, np.sum(clock[:, None] > limits, axis=1), -1)
    result = pd.Series(values, index=fields.race_id, name="scenario")
    common.require(result.index.is_unique, "PACE_RESPONSE_RACE_DUPLICATE")
    return result


def _response_ledger(raw, scenario):
    n = raw.groupby("race_id").finish_order.transform("size")
    order = raw.finish_order
    valid = order.between(1, n) & ~raw.abnormal_code.isin((3, 4))
    late = raw.last_3f.where(raw.last_3f.between(28, 51) & valid)
    group_late = late.groupby(raw.race_id).transform("median")
    return (
        raw[["horse_id", "race_date", "track_code", "distance"]]
        .assign(
            day=pd.to_datetime(raw.race_date)
            .to_numpy("datetime64[D]")
            .astype(np.int64),
            scenario=raw.race_id.map(scenario).fillna(-1).astype(int),
            finish=((n - order) / (n - 1).clip(lower=1) - 0.5).where(valid),
            late=((group_late - late) / 3.0).clip(-1, 1),
        )
        .sort_values(["horse_id", "day"], kind="stable")
        .reset_index(drop=True)
    )


def _project_response(card, history):
    data = history[
        ["day", "track_code", "distance", "scenario", "finish", "late"]
    ].to_numpy(float)
    indices = history.groupby("horse_id", sort=False).indices
    days = pd.to_datetime(card.race_date).to_numpy("datetime64[D]").astype(np.int64)
    estimates = np.zeros((len(card), 3, 2))
    counts = np.zeros((len(card), 3), int)
    for row, (horse, day, surface, distance) in enumerate(
        zip(card.horse_id, days, card.track_code, card.distance, strict=True)
    ):
        entries = indices.get(horse)
        if entries is None:
            continue
        start, stop = np.searchsorted(
            data[entries, 0], [day - RESPONSE_LOOKBACK, day - LAG + 1]
        )
        sample = data[entries[start:stop]]
        mask = (
            (sample[:, 1] == surface) & (sample[:, 3] >= 0) & np.isfinite(sample[:, 4])
        )
        sample = sample[mask]
        if not len(sample):
            continue
        y = sample[:, 4:]
        w = np.exp(
            (sample[:, 0] - day) / 290.0 - np.abs(sample[:, 2] - distance) / 750.0
        )
        present = np.isfinite(y)
        centered = np.nan_to_num(y) - np.einsum("i,ij->j", w, np.nan_to_num(y)) / (
            1e-9 + (w[:, None] * present).sum(axis=0)
        )
        centered[~present] = 0
        classes = sample[:, 3].astype(int)
        counts[row] = np.bincount(classes, minlength=3)
        for group in range(3):
            selected = classes == group
            weights = w[selected, None] * present[selected]
            estimates[row, group] = (weights * centered[selected]).sum(axis=0) / (
                RESPONSE_PRIOR_RUNS + weights.sum(axis=0)
            )
    return estimates, counts


def _features(panel, card, traits, response, scenarios, outcome, additional):
    race, centered, scopes = pace._features(panel, card, traits)
    dual = np.count_nonzero(scenarios, axis=1) >= 2
    dual_share = np.add.reduceat(dual, panel.starts) / panel.sizes
    use = {
        "clock": scopes["supported"],
        "two_scenarios": scopes["supported"] & (dual_share >= 0.35),
    }
    return Period(panel, race, centered, response, scenarios, use, outcome, additional)


def _inputs(pins):
    active, _, baseline_panels = baseline._baselines(pins)
    archive = pd.read_parquet(
        pace._read(ARCHIVE_PATH, pins[str(ARCHIVE_PATH)], pins),
        columns=[*KEYS, *pace.RAW],
        filters=[("race_date", ">=", pace.EARLIEST)],
    )
    fields = _early_fields(archive)
    tables = _thresholds(fields)
    labels = _pace_classes(fields, tables)
    trait_history = pace._ledger(archive)
    response_history = _response_ledger(
        archive, labels.where(fields.set_index("race_id").race_date > REF_END, -1)
    )
    del archive
    card_path = p.forecast.dirt.t.HISTORY
    archival_cards = pd.read_parquet(
        pace._read(card_path, pins[str(card_path)], pins), columns=pace.CARD
    )
    plans = {}
    for surface in pace.SURFACES:
        periods = {}
        for year in ("2024", "2025", "2026"):
            panel = baseline_panels[surface][year]
            card = panel.rows[KEYS].merge(
                archival_cards, on=KEYS, how="left", validate="one_to_one"
            )
            pd.testing.assert_frame_equal(
                card[KEYS], panel.rows[KEYS], check_dtype=False
            )
            common.require(
                card.track_code.eq(p.SURFACES[surface]).all(),
                "PACE_RESPONSE_ARCHIVED_CARD",
            )
            traits = pace._project(card, trait_history)
            response, scenarios = _project_response(card, response_history)
            target = (
                labels.reindex(card.race_id.iloc[panel.starts]).fillna(-1).to_numpy(int)
            )
            periods[year] = _features(
                panel, card, traits, response, scenarios, target, None
            )
        panel, card, additional, receipts = pace.morning.load(surface, pins)
        traits_all, response_all, counts_all = [], [], []
        for stamp, runners in card.groupby("race_date", sort=False):
            day = date.fromisoformat(stamp)
            cutoff = datetime.fromisoformat(receipts[stamp]["cutoff"])
            members = pace.publisher._recent(day - timedelta(days=LAG), cutoff)
            refs = [pace.publisher.morning.reference(member) for member in members]
            common.require(
                refs == receipts[stamp]["formal_sed"], "PACE_RESPONSE_FORMAL_SOURCES"
            )
            history = trait_history.loc[trait_history.horse_id.isin(runners.horse_id)]
            response = response_history.loc[
                response_history.horse_id.isin(runners.horse_id)
            ]
            recent = [pace._formal(member) for member in members]
            for raw in recent:
                common.require(
                    raw.race_date.le((day - timedelta(days=LAG)).isoformat()).all(),
                    "PACE_RESPONSE_FORMAL_DATE",
                )
            if recent:
                traits_recent = [pace._ledger(raw) for raw in recent]
                responses_recent = [
                    _response_ledger(raw, _pace_classes(_early_fields(raw), tables))
                    for raw in recent
                ]
                history = pd.concat(
                    [history, *traits_recent], ignore_index=True
                ).sort_values(["horse_id", "day"], kind="stable")
                response = pd.concat(
                    [response, *responses_recent], ignore_index=True
                ).sort_values(["horse_id", "day"], kind="stable")
            traits_all.append(pace._project(runners, history))
            row, count = _project_response(runners, response)
            response_all.append(row)
            counts_all.append(count)
        arrays = tuple(
            np.concatenate(segments)
            for segments in (traits_all, response_all, counts_all)
        )
        targets = np.full(len(panel.sizes), -1)
        clean = _features(panel, card, *arrays, targets, additional)
        shock = _features(
            panel,
            card.assign(win_odds=1.1, place_odds=99.0),
            *arrays,
            targets,
            additional,
        )
        for name in ("race", "traits", "response", "scenarios"):
            np.testing.assert_array_equal(getattr(clean, name), getattr(shock, name))
        for k in SCOPES:
            np.testing.assert_array_equal(clean.scopes[k], shock.scopes[k])
        periods["morning"] = clean
        plans[surface] = periods
    return active, plans


def _pace_model(race, outcome, mask):
    targets = outcome[mask]
    n = np.bincount(targets, minlength=3)
    common.require(n.min() >= 20, "PACE_RESPONSE_TRAIN_CLASS_SUPPORT")
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=250))
    model.fit(race[mask], targets)
    return model, n / n.sum(), n


def _out_of_time(period):
    valid = (period.panel.days <= pace.FIT_END) & (period.outcome >= 0)
    dates = np.unique(period.panel.days[valid])
    models = []
    contrast = np.zeros((len(period.panel.sizes), 3))
    fit = np.zeros(len(valid), bool)
    for holdout in np.array_split(dates, 4)[1:]:
        cutoff = (date.fromisoformat(holdout[0]) - timedelta(days=LAG)).isoformat()
        train = valid & (period.panel.days <= cutoff)
        test = valid & np.isin(period.panel.days, holdout)
        model, prior, n = _pace_model(period.race, period.outcome, train)
        contrast[test] = model.predict_proba(period.race[test]) - prior
        fit |= test
        models.append(
            {
                "last_fit_day": max(period.panel.days[train]),
                "first_prediction_day": holdout[0],
                "training_races": int(train.sum()),
                "prediction_races": int(test.sum()),
                "scenario_counts": n.tolist(),
            }
        )
    return fit, contrast, models


def _response_features(period, contrast):
    panel = period.panel
    shift = contrast[panel.races]
    pace_index = shift[:, 0] - shift[:, 2]
    ordinary = period.traits
    style = np.column_stack(
        [pace_index[:, None] * ordinary, shift[:, 1, None] * ordinary]
    )
    response = np.einsum("rs,rsk->rk", shift, period.response) * 4.0
    extreme = (period.response[:, 0] - period.response[:, 2]) * pace_index[:, None]
    relative = np.column_stack([response, extreme])
    relative -= (
        np.add.reduceat(relative, panel.starts, axis=0) / panel.sizes[:, None]
    )[panel.races]
    return {
        "traits_only": ordinary,
        "style_pace": np.column_stack([ordinary, style]),
        "horse_response": np.column_stack([ordinary, relative]),
        "joint": np.column_stack([ordinary, style, relative]),
    }


def _fit(period):
    trained = (period.panel.days <= pace.FIT_END) & (period.outcome >= 0)
    model, prior, n = _pace_model(period.race, period.outcome, trained)
    fit, contrast, timeline = _out_of_time(period)
    designs = _response_features(period, contrast)
    short = pace._subset(period.panel, fit)
    coefficients = {
        k: scores._fit(short, value[fit[period.panel.races]], "balanced", 0.18)
        for k, value in designs.items()
    }
    return model, prior, n.tolist(), coefficients, timeline


def _predict(period, trained):
    model, prior, _, coefficients, _ = trained
    learned = model.predict_proba(period.race)
    design = _response_features(period, learned - prior)
    return learned, {
        k: period.panel._balanced(design[k] @ co) for k, co in coefficients.items()
    }


def _select(period, trained, rules):
    panel = period.panel
    _, proposals = _predict(period, trained)
    dev = panel.days > pace.FIT_END
    checks = {}
    for key, rule in rules.items():
        scope, values = pace._values(panel, rule, proposals, period.scopes)
        checks[key] = scores._score(panel, values, dev & scope)
    chosen = {}
    for method in FAMILIES:
        allowed = [
            key
            for key, rule in rules.items()
            if rule["method"] == method and checks[key]["races"]
        ]
        best = min(allowed, key=lambda key: (checks[key]["worst_relative"], key))
        chosen[best] = rules[best]
    return chosen, checks


def _check(surface, periods, trained, chosen, matches):
    outcome, morning_values = {}, []
    for split in ("2025", "2026", "morning"):
        period = periods[split]
        panel = period.panel
        learned, proposals = _predict(period, trained)
        all_rows = np.ones(len(panel.sizes), bool)
        if split == "morning":
            splits = {
                "morning_all": all_rows,
                "morning_original": ~period.additional,
                "morning_additional": period.additional,
            }
        else:
            ids = matches[surface, split]
            matched = panel.rows.race_id.iloc[panel.starts].isin(ids).to_numpy(bool)
            common.require(matched.sum() == len(ids), "PACE_RESPONSE_MATCHED_COUNT")
            splits = {split: all_rows, f"{split}_matched": matched}
        for name, mask in splits.items():
            outcome[name] = {
                "races": int(mask.sum()),
                "pace": pace._pace_metrics(period.outcome, learned, trained[1], mask),
                "candidates": {},
            }
        for key, rule in chosen.items():
            applied, pred = pace._values(panel, rule, proposals, period.scopes)
            np.testing.assert_array_equal(
                pred[~applied[panel.races]], panel.p[~applied[panel.races]]
            )
            for name, mask in splits.items():
                outcome[name]["candidates"][key] = {
                    "whole": scores._score(panel, pred, mask, detail=True),
                    "scope": scores._score(panel, pred, mask & applied, detail=True),
                }
            if split == "morning":
                vector = panel.rows[KEYS].assign(
                    candidate=key, applied=applied[panel.races]
                )
                for prefix, matrix in (("base", panel.p), ("candidate", pred)):
                    for column, values in zip(HEADS, matrix.T, strict=True):
                        vector[f"{prefix}_{column}"] = values
                morning_values.append(vector)
    return outcome, pd.concat(morning_values, ignore_index=True)


@threadpool_limits.wrap(limits=1)
def run(output, matched):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(src)): common.file_sha(Path(src))
        for src in (__file__, pace.__file__, scores.__file__, baseline.__file__)
    }
    diagnostic, matches = pace._matched_fields(matched, pins)
    active, periods = _inputs(pins)
    common.require(
        diagnostic["flat_release_sha"] == active["release_sha"],
        "PACE_RESPONSE_SIGNED_RELEASE",
    )
    rules = {
        common.digest(rule): rule
        for method, scope, share in product(FAMILIES, SCOPES, SHARES)
        for rule in (dict(method=method, scope=scope, share=share),)
    }
    protocol = common.seal(
        {
            "v12_release_sha": active["release_sha"],
            "diagnostic_sha": diagnostic["report_sha"],
            "same_day_odds_used": False,
            "rules": rules,
            "phase_rules": "Pace thresholds 2019–2021; horse response from 2022 onward, D−7, 730 days, same surface, weighted by date and distance. Pace classifier walk-forward cross-fitted on early 2024 holdout blocks; target pace never used as rank feature. Late-2024 fixes variants.",
            "source_sha": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", protocol)
    result = {}
    for surface, age in periods.items():
        trained = _fit(age["2024"])
        chosen, dev = _select(age["2024"], trained, rules)
        selection = common.seal(
            {
                "registration_sha": protocol["registration_sha"],
                "rules": chosen,
                "walk_forward_folds": trained[4],
                "full_pace_training_counts": trained[2],
                "development": dev,
            },
            "selection_sha",
        )
        store.write_json(f"{surface}-selection.json", selection)
        assessed, vectors = _check(surface, age, trained, chosen, matches)
        path = store.write_parquet(f"{surface}-morning-vectors.parquet", vectors)
        subsets = (
            "2025",
            "2026",
            "2025_matched",
            "2026_matched",
            "morning_original",
            "morning_additional",
        )
        passing = [
            key
            for key in chosen
            if all(
                assessed[subset]["candidates"][key]["scope"]["delta"] is not None
                and max(assessed[subset]["candidates"][key]["scope"]["delta"].values())
                < 0
                for subset in subsets
            )
        ]
        panel = age["morning"].panel
        result[surface] = {
            "selection_sha": selection["selection_sha"],
            "rules_evaluated": len(dev),
            "fixed": chosen,
            "passes_all": passing,
            "holdouts": assessed,
            "morning_vectors_sha": common.file_sha(path),
            "morning_scope_races": {
                k: int(v.sum()) for k, v in age["morning"].scopes.items()
            },
            "morning_horses_two_scenarios": int(
                (np.count_nonzero(age["morning"].scenarios, axis=1) >= 2).sum()
            ),
            "morning_horses": len(panel.p),
        }
        print(
            surface,
            "passing",
            passing,
            "morning coverage",
            result[surface]["morning_scope_races"],
            flush=True,
        )
    report = common.seal(
        {
            "v12_release_sha": active["release_sha"],
            "registration_sha": protocol["registration_sha"],
            "same_day_odds_used": False,
            "future_cutoff_days": LAG,
            "results": result,
            "limits": [
                "Prior saved morning cohorts, recent formal JRDB files bound to original receipt times.",
                "Historical comparisons reconstruct original features and lack morning receipt times.",
                "Pace response is conditional association in past same-surface starts.",
            ],
            "source_sha": pins,
        },
        "report_sha",
    )
    print(store.write_json("report.json", report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--matched", type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.matched)
