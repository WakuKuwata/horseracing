"""Cross-period JRDB early-pace scenario replay against the active flat rank model."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import stable_forecast as publisher
from . import stable_v12_expanded_morning as morning
from . import stable_v12_v4_depth_calibration as baseline
from . import stable_v12_v4_joint_scores as scores

p, common = baseline.probe, baseline.common
KEYS, HEADS, METRICS = p.KEYS, p.HEADS, p.METRICS
SURFACES = ("turf", "dirt")
RAW = (
    "track_code",
    "distance",
    "finish_order",
    "abnormal_code",
    "first_3f",
    "last_3f",
    "corner_1",
    "corner_2",
    "corner_3",
    "corner_4",
)
CARD = (*KEYS, "track_code", "distance", "venue_code", "frame")
SCENARIOS = ("fast", "normal", "slow")
METHODS = ("unconditional", "climate_mixture", "predicted_mixture", "predicted_mode")
SCOPES = ("all", "supported")
SHARES = (0.15, 0.35, 0.60)
RULES = tuple(
    dict(method=m, scope=s, share=w) for m, s, w in product(METHODS, SCOPES, SHARES)
)
FIT_END = "2024-06-30"
EARLIEST = "2019-01-01"
LAG = publisher.ability.LAG


def _read(path, expected, pins):
    check = common.file_sha(path)
    common.require(check == expected, "PACE_SCENARIO_SOURCE_HASH")
    pins[str(path)] = check
    return path


def _formal(member):
    """Decode the agreed formal past performances with a small source whitelist."""
    day = member.day
    offsets = {field.name: field for field in publisher.LAYOUT.fields}
    records, rejects, _ = publisher.split_records(
        member.raw, publisher.LAYOUT.data_length
    )
    common.require(not rejects, "PACE_SCENARIO_SED_FORMAT")
    result = []
    for row_number, _, raw in records:
        rid = publisher.race_id_from_key(raw[:8].decode("ascii"), file_year=day.year)
        if rid is None:
            continue
        common.require(
            raw[18:26] == day.strftime("%Y%m%d").encode(), "PACE_SCENARIO_SED_DATE"
        )
        v = {
            name: publisher.decode_field(raw, offsets[name], row_number) for name in RAW
        }
        status, finish = v["abnormal_code"], v["finish_order"]
        if v["track_code"] not in (1, 2) or not (
            status in (0, 3, 4, 5, 6) or (status is None and (finish or 0) > 0)
        ):
            continue
        horse_id = publisher.horse_id_from_blood_no(
            raw[10:18].decode("ascii"), race_year=day.year
        )
        result.append(
            (day.isoformat(), rid, horse_id, int(raw[8:10]), *(v[name] for name in RAW))
        )
    output = pd.DataFrame(result, columns=[*KEYS, *RAW])
    return output.assign(**{name: pd.to_numeric(output[name]) for name in RAW})


def _pace_label_table(raw):
    """Categorize realized early speed using only pre-2024 reference races."""
    eligible = (
        raw.first_3f.between(28, 46)
        & raw.finish_order.notna()
        & ~raw.abnormal_code.isin((3, 4))
    )
    early = raw.loc[
        eligible, ["race_id", "race_date", "track_code", "distance", "first_3f"]
    ].copy()
    coverage = early.groupby("race_id").first_3f.transform("size")
    early = early.loc[coverage >= 5].sort_values("first_3f", kind="stable")
    lead = early.loc[early.groupby("race_id").cumcount() < 3]
    field = lead.groupby(
        ["race_id", "race_date", "track_code", "distance"], as_index=False
    ).first_3f.median()
    field["venue"] = field.race_id.str[4:6].astype(int)
    field["band"] = np.digitize(field.distance, [1401, 1801, 2201])
    ref = field.loc[field.race_date.between(EARLIEST, "2023-12-31")]
    rel = field.loc[field.race_date.ge("2024-01-01")].reset_index(drop=True)

    def limits(group):
        by = ref.groupby(group).first_3f
        quantiles = by.quantile([1 / 3, 2 / 3]).unstack()
        quantiles.columns = ["fast_end", "normal_end"]
        return quantiles.loc[by.size() >= 30]

    groups = [
        ("track_code", "venue", "distance"),
        ("track_code", "distance"),
        ("track_code", "band"),
    ]
    values = np.full((len(rel), 2), np.nan)
    route = np.zeros(len(rel), int)
    for index, names in enumerate(groups, start=1):
        selected = (
            rel[list(names)]
            .join(limits(list(names)), on=list(names))[["fast_end", "normal_end"]]
            .to_numpy(float)
        )
        valid = (
            np.isfinite(selected).all(axis=1)
            & (selected[:, 1] > selected[:, 0])
            & ~np.isfinite(values[:, 0])
        )
        values[valid] = selected[valid]
        route[valid] = index
    valid = route > 0
    labels = np.full(len(rel), -1)
    clocks = rel.first_3f.to_numpy(float)
    labels[valid] = np.sum(clocks[:, None] > values, axis=1)[valid]
    common.require(
        (ref.race_date < "2024").all() and valid.sum() > 0, "PACE_SCENARIO_REFERENCE"
    )
    return (
        rel[["race_id"]]
        .assign(scenario=labels, reference_depth=route)
        .set_index("race_id")
    )


def _ledger(raw):
    common.require(not raw.duplicated(KEYS).any(), "PACE_SCENARIO_SED_DUPLICATE")
    n = raw.groupby("race_id").race_id.transform("size")
    d = np.maximum(n - 1, 1)
    invalid = raw.finish_order.isna() | raw.abnormal_code.isin((3, 4))
    early = raw.corner_1.fillna(raw.corner_2).fillna(raw.corner_3)
    early = early.where(early.ge(1) & early.le(n) & ~invalid)
    late = raw.corner_4.where(raw.corner_4.ge(1) & raw.corner_4.le(n) & ~invalid)
    first_3f = raw.first_3f.where(raw.first_3f.between(28, 46) & ~invalid)
    last_3f = raw.last_3f.where(raw.last_3f.between(28, 51) & ~invalid)
    first_relative = (
        first_3f.groupby(raw.race_id).transform("median") - first_3f
    ).clip(-3, 3)
    last_relative = (last_3f.groupby(raw.race_id).transform("median") - last_3f).clip(
        -3, 3
    )
    front = (1 - (early - 1) / d).fillna((0.5 + first_relative / 4).clip(0, 1))
    return (
        raw[["horse_id", "race_date", "track_code", "distance"]]
        .assign(
            day=pd.to_datetime(raw.race_date)
            .to_numpy("datetime64[D]")
            .astype(np.int64),
            front=front,
            fast_relative=first_relative,
            late_relative=last_relative,
            gain=((late - raw.finish_order) / d).where(~invalid),
        )
        .sort_values(["horse_id", "day"], kind="stable")
        .reset_index(drop=True)
    )


def _project(card, history):
    """Apply the same D−7 rule and race-day-independent history transform to every row."""
    data = history[
        [
            "day",
            "track_code",
            "distance",
            "front",
            "fast_relative",
            "late_relative",
            "gain",
        ]
    ].to_numpy(float)
    index = history.groupby("horse_id", sort=False).indices
    days = pd.to_datetime(card.race_date).to_numpy("datetime64[D]").astype(np.int64)
    target = zip(card.horse_id, days, card.track_code, card.distance, strict=True)
    projected = np.zeros((len(card), 8))
    for row, (horse, day, surface, distance) in enumerate(target):
        runs = index.get(horse)
        if runs is None:
            continue
        stop = np.searchsorted(data[runs, 0], day - LAG, side="right")
        compatible = data[runs[max(0, stop - 10) : stop]]
        sample = compatible[
            (compatible[:, 1] == surface) & (compatible[:, 0] >= day - 540)
        ]
        if not len(sample):
            continue
        w = np.exp((sample[:, 0] - day) / 200 - np.abs(sample[:, 2] - distance) / 800)
        known = np.isfinite(sample[:, 3:])
        enough = known[:, 0].any()
        sample_values = sample[:, 3:].copy()
        sample_values[:, 0] -= 0.5
        support = (w[:, None] * known).sum(axis=0)
        avg = np.einsum("i,ij->j", w, np.nan_to_num(sample_values)) / (0.5 + support)
        front_observed = sample[known[:, 0], 3]
        projected[row, :4] = avg
        projected[row, 4] = enough
        projected[row, 5] = np.sum(w[known[:, 0] & (sample[:, 3] >= 0.72)]) / (
            0.5 + support[0]
        )
        projected[row, 6] = float(front_observed[-1] - 0.5) if enough else 0
        projected[row, 7] = known[:, 1].any()
    return projected


def _features(panel, card, traits):
    def reduce(val):
        return np.add.reduceat(val, panel.starts)

    size = panel.sizes
    draw = card.frame.to_numpy(float, na_value=np.nan)
    inside = np.where(np.isfinite(draw), (8.5 - draw) / 8, 0) - 0.5
    inside[~np.isfinite(draw)] = 0
    seen = traits[:, 4] > 0
    support = reduce(seen) / size
    front, first, late, gain, _, follower, last, clock_seen = traits.T
    clock_support = reduce(clock_seen) / size
    leader = (front >= 0.16) & seen
    venue = card.venue_code.iloc[panel.starts].to_numpy(int)
    trip = card.distance.iloc[panel.starts].to_numpy(float) / 1000
    race = np.column_stack(
        [
            size / 14,
            trip,
            support,
            clock_support,
            reduce(leader) / size,
            reduce(front) / size,
            reduce(follower) / size,
            reduce(front * front) / size,
            reduce(first) / size,
            reduce(late) / size,
            reduce(leader * inside) / size,
            np.maximum.reduceat(front, panel.starts),
            *(venue == v for v in range(1, 11)),
        ]
    )
    # All corrections use identical horse-level covariates.
    raw = np.column_stack(
        [
            front,
            first * 0.45,
            late * 0.45,
            gain,
            follower,
            last,
            inside * front,
            inside * late,
            (front + first * 0.2) * late,
        ]
    )
    centered = raw - (reduce(raw) / size[:, None])[panel.races]
    scopes = {"all": np.ones(len(size), bool), "supported": clock_support >= 0.60}
    return race, centered, scopes


def _inputs(pins):
    active, _, baseline_panels = baseline._baselines(pins)
    source = p.forecast.dirt.t.HISTORY
    archive_form = (
        baseline.serving.artifact_root(baseline.ROOT) / "release/form.parquet"
    )
    data = pd.read_parquet(
        _read(archive_form, pins[str(archive_form)], pins),
        columns=[*KEYS, *RAW],
        filters=[("race_date", ">=", EARLIEST)],
    )
    history = _ledger(data)
    pace = _pace_label_table(data)
    archive_cards = pd.read_parquet(
        _read(source, pins[str(source)], pins), columns=CARD
    )
    del data
    plans = {}
    for surface in SURFACES:
        slots = {}
        for year in ("2024", "2025", "2026"):
            panel = baseline_panels[surface][year]
            card = panel.rows[KEYS].merge(
                archive_cards, on=KEYS, how="left", validate="one_to_one"
            )
            common.require(
                card.track_code.eq(p.SURFACES[surface]).all(),
                "PACE_SCENARIO_ARCHIVED_CARD",
            )
            pd.testing.assert_frame_equal(
                panel.rows[KEYS], card[KEYS], check_dtype=False, check_exact=True
            )
            traits = _project(card, history)
            targets = (
                pace.reindex(card.race_id.iloc[panel.starts])
                .scenario.fillna(-1)
                .to_numpy(int)
            )
            slots[year] = (panel, *_features(panel, card, traits), targets, None)
        panel, card, extra, receipts = morning.load(surface, pins)
        parts = []
        for stamp, runners in card.groupby("race_date", sort=False):
            day = date.fromisoformat(stamp)
            cutoff = datetime.fromisoformat(receipts[stamp]["cutoff"])
            members = publisher._recent(day - timedelta(days=LAG), cutoff)
            refs = [publisher.morning.reference(member) for member in members]
            common.require(
                refs == receipts[stamp]["formal_sed"], "PACE_SCENARIO_FORMAL_SOURCES"
            )
            recent = [_ledger(_formal(member)) for member in members]
            known = history.loc[history.horse_id.isin(runners.horse_id)]
            if recent:
                combined = pd.concat([known, *recent], ignore_index=True).sort_values(
                    ["horse_id", "day"], kind="stable"
                )
            else:
                combined = known
            parts.append(_project(runners, combined))
        traits = np.concatenate(parts)
        clean = _features(panel, card, traits)
        shocked = _features(panel, card.assign(win_odds=1.1, place_odds=99.0), traits)
        for first, second in zip(clean[:2], shocked[:2], strict=True):
            np.testing.assert_array_equal(first, second)
        for named in clean[2]:
            np.testing.assert_array_equal(clean[2][named], shocked[2][named])
        slots["morning"] = panel, *clean, np.full(len(panel.sizes), -1), extra
        plans[surface] = slots
    return active, plans


def _subset(panel, mask):
    return p.Panel(panel.rows.loc[mask[panel.races]].copy())


def _fit_challenger(panel, x, mask):
    return scores._fit(_subset(panel, mask), x[mask[panel.races]], "balanced", 0.18)


def _fit(period):
    panel, race, horse, _, target, _ = period
    early = panel.days <= FIT_END
    learn = early & (target >= 0)
    n = np.bincount(target[learn], minlength=3)
    common.require(n.min() >= 30, "PACE_SCENARIO_TRAIN_SUPPORT")
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=250))
    model.fit(race[learn], target[learn])
    shared = _fit_challenger(panel, horse, learn)
    locals_by_scenario = np.stack(
        [_fit_challenger(panel, horse, learn & (target == s)) for s in range(3)]
    )
    return model, n / n.sum(), shared, locals_by_scenario, n


def _predict(period, trained):
    panel, race, horse, scopes, _, _ = period
    model, prior, shared, locals_by_scenario, _ = trained
    learned = model.predict_proba(race)
    predicted = np.eye(3)[learned.argmax(axis=1)]
    scenario_predictions = np.stack(
        [panel._balanced(horse @ coef) for coef in locals_by_scenario], axis=1
    )
    return (
        learned,
        {
            "unconditional": panel._balanced(horse @ shared),
            "climate_mixture": np.einsum("rkh,k->rh", scenario_predictions, prior),
            "predicted_mixture": np.einsum(
                "rkh,rk->rh", scenario_predictions, learned[panel.races]
            ),
            "predicted_mode": np.einsum(
                "rkh,rk->rh", scenario_predictions, predicted[panel.races]
            ),
        },
        scopes,
    )


def _pace_metrics(target, learned, prior, mask):
    chosen = np.flatnonzero(mask & (target >= 0))
    if not len(chosen):
        return {"race_labels": 0}
    actual = target[chosen]
    logloss = np.log(np.maximum(learned[chosen, actual], 1e-15))
    base = np.log(np.maximum(prior[actual], 1e-15))
    return {
        "race_labels": len(chosen),
        "pace_logloss": float(-logloss.mean()),
        "climate_logloss": float(-base.mean()),
        "delta": float((base - logloss).mean()),
    }


def _values(panel, rule, proposals, scopes):
    applied = scopes[rule["scope"]]
    target = proposals[rule["method"]]
    values = np.where(
        applied[panel.races, None],
        panel.p + rule["share"] * (target - panel.p),
        panel.p,
    )
    panel.check(values)
    return applied, values


def _selection(period, trained):
    panel = period[0]
    learned, proposals, scopes = _predict(period, trained)
    dev = panel.days > FIT_END
    by_id = {common.digest(rule): rule for rule in RULES}
    board = {}
    for key, rule in by_id.items():
        scope, values = _values(panel, rule, proposals, scopes)
        if (dev & scope).any():
            board[key] = scores._score(panel, values, dev & scope)
    selected = {
        min(
            (k for k in board if by_id[k]["method"] == method),
            key=lambda k: (board[k]["worst_relative"], k),
        )
        for method in METHODS
    }
    return (
        {k: by_id[k] for k in sorted(selected)},
        board,
        _pace_metrics(period[-2], learned, trained[1], dev),
    )


def _matched_fields(path, pins):
    path = path.resolve()
    diagnostic = baseline.audit._sealed(
        path.with_name("report.json"), "report_sha", pins
    )
    common.require(
        diagnostic["same_day_odds_used"] is False, "PACE_SCENARIO_DIAGNOSTIC_INPUT"
    )
    table = pd.read_parquet(_read(path, diagnostic["match_pairs_sha"], pins))
    common.require(
        {"surface", "stage", "historical_date", "historical_race_id"}
        <= set(table.columns),
        "PACE_SCENARIO_MATCHED_SCHEMA",
    )
    pins[str(path)] = common.file_sha(path)
    selected = table.loc[table.stage.eq("input_coverage")].copy()
    selected["year"] = selected.historical_date.astype(str).str[:4]
    matched = {
        (str(surface), str(year)): set(group.historical_race_id.astype(str))
        for (surface, year), group in selected.groupby(["surface", "year"])
        if str(surface) in SURFACES and str(year) in ("2025", "2026")
    }
    return diagnostic, matched


def _evaluate(surface, periods, trained, selected, matches):
    outcome, forecasts = {}, []
    for period in ("2025", "2026", "morning"):
        item = periods[period]
        panel, _, _, _, target, extra = item
        learned, proposals, scopes = _predict(item, trained)
        if period == "morning":
            masks = {
                "morning_all": np.ones(len(panel.sizes), bool),
                "morning_original": ~extra,
                "morning_additional": extra,
            }
        else:
            matched = matches[surface, period]
            masks = {
                period: np.ones(len(panel.sizes), bool),
                f"{period}_matched": panel.rows.race_id.iloc[panel.starts]
                .isin(matched)
                .to_numpy(bool),
            }
            common.require(
                masks[f"{period}_matched"].sum() == len(matched),
                "PACE_SCENARIO_MATCH_COVERAGE",
            )
        for name, mask in masks.items():
            outcome[name] = {
                "races": int(mask.sum()),
                "pace": _pace_metrics(target, learned, trained[1], mask),
                "candidates": {},
            }
        for key, rule in selected.items():
            applied, values = _values(panel, rule, proposals, scopes)
            for name, mask in masks.items():
                outcome[name]["candidates"][key] = {
                    "whole": scores._score(panel, values, mask, detail=True),
                    "scope": scores._score(panel, values, mask & applied, detail=True),
                }
            if period == "morning":
                result = panel.rows[KEYS].assign(
                    candidate=key, applied=applied[panel.races]
                )
                for prefix, matrix in (("base", panel.p), ("candidate", values)):
                    for idx, col in enumerate(HEADS):
                        result[f"{prefix}_{col}"] = matrix[:, idx]
                for idx, scenario in enumerate(SCENARIOS):
                    result[f"pace_{scenario}"] = learned[:, idx][panel.races]
                forecasts.append(result)
    return outcome, pd.concat(forecasts, ignore_index=True)


@threadpool_limits.wrap(limits=1)
def run(output, matched):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(src)): common.file_sha(Path(src))
        for src in (__file__, scores.__file__, baseline.__file__)
    }
    diagnostic, matches = _matched_fields(matched, pins)
    active, plans = _inputs(pins)
    common.require(
        diagnostic["flat_release_sha"] == active["release_sha"],
        "PACE_SCENARIO_DIAGNOSTIC_RELEASE",
    )
    protocol = common.seal(
        {
            "v12_release_sha": active["release_sha"],
            "stage_1_report_sha": diagnostic["report_sha"],
            "source_sha": pins,
            "same_day_odds_used": False,
            "target_pace": "Median first_3f of the three fastest valid official SED runners. Pre-2024 terciles by surface/course/distance, then surface/distance, then surface/distance band.",
            "historic_feature_min_days": LAG,
            "train_end": FIT_END,
            "selection": "2024-07-01 to 2024-12-31; minimum worst relative loss change, one recipe per method.",
            "assessment": "2025 and 2026 full and distinct matched fields; original/additional mornings separately. The supported scope needs at least 60% of runners with causal past early clocks.",
            "rules": RULES,
        },
        "registration_sha",
    )
    store.write_json("registration.json", protocol)
    results = {}
    for surface in SURFACES:
        periods = plans[surface]
        trained = _fit(periods["2024"])
        fixed, scores_2024, pace_2024 = _selection(periods["2024"], trained)
        selection = common.seal(
            {
                "registration_sha": protocol["registration_sha"],
                "by_rule_2024": scores_2024,
                "frozen": fixed,
                "training_scenarios": trained[4].tolist(),
                "pace_2024": pace_2024,
            },
            "selection_sha",
        )
        store.write_json(f"{surface}-selection.json", selection)
        evals, forecasts = _evaluate(surface, periods, trained, fixed, matches)
        vector_path = store.write_parquet(
            f"{surface}-morning-vectors.parquet", forecasts
        )
        passing = [
            key
            for key in fixed
            if all(
                group["candidates"][key]["scope"]["delta"]
                and max(group["candidates"][key]["scope"]["delta"].values()) < 0
                for group in evals.values()
            )
        ]
        results[surface] = {
            "selection_sha": selection["selection_sha"],
            "evaluated_count": len(scores_2024),
            "fixed": fixed,
            "all_three_everywhere": passing,
            "scores": evals,
            "morning_vectors_sha": common.file_sha(vector_path),
        }
        print(surface, len(scores_2024), len(fixed), passing, flush=True)
    report = {
        "v12_release_sha": active["release_sha"],
        "registration_sha": protocol["registration_sha"],
        "results": results,
        "same_day_odds_used": False,
        "limitations": [
            "Saved morning outcomes come from reused fields on six dates.",
            "A target race's actual scenario is an archive training label or diagnostics only.",
            "Observed race pace cannot account for same-day changes unavailable in archived JRDB cutoffs.",
        ],
        "source_sha": pins,
    }
    print(
        store.write_json("report.json", common.seal(report, "report_sha")), flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--matched", type=Path, required=True)
    params = parser.parse_args()
    run(params.output, params.matched)
