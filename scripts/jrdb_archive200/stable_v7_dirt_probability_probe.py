"""Replay race-level specialist weights for the deployed v7 dirt forecast."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import UTC, date, datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb import normalize as jrdb_codes
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_expert_consensus as experts
from . import stable_dirt_v6_weight_grid as prior
from . import stable_v7_roi as roi
from . import stable_v7_roi_forecasts as forecast

d, c, mix, cal, common = (
    forecast.d,
    forecast.c,
    forecast.mix,
    forecast.cal,
    forecast.common,
)
q = forecast.q
ROOT = Path(__file__).resolve().parents[2]
STUDIES = ROOT / "artifacts/jrdb-morning-dataset"
V7 = STUDIES / "stable-v7-roi-forecasts-20261202-v1"
V6_GRID = STUDIES / "stable-dirt-v6-weight-grid-20261201-v1"
EARLY = (
    STUDIES
    / "stable-slots-roi-archive-2023-2026-v3/model-refit/2023/predictions.parquet"
)
PRICE = STUDIES / "stable-v7-roi-prices-20261202-v1"
HISTORY = c.PRIOR / "features.parquet"
METRICS = ("winner_nll", "top2_brier", "place_brier")
DEVELOPMENT = ("2023", "2024")
EVALUATION = ("2025", "2026", "morning")
WEIGHTS = prior.BASE_W
OLDER_SHARE = prior.BASE_Q[0]
FEATURES = [
    "track_code",
    "distance",
    "joken_code",
    "form_last_same_surface",
    "form_surface_starts",
    "previous_days_ago",
    "form_last_distance_gap",
    "idm",
    "cyb_workout_index",
    "form_early_pos_frac_mean3",
    "form_last3f_frac_mean3",
    "form_finish_frac_last",
    "form_finish_frac_mean3",
]
FACTORS = (
    "first_observed_dirt",
    "returning_to_dirt",
    "distance_unfamiliar",
    "closely_rated",
    "workout_gap",
    "recent_fitness",
    "early_late_conflict",
    "recent_form_change",
    "debut",
    "maiden",
    "weather_independent_distance_and_pace",
)
SHIFTS = (
    ("specialist", (0.0625, 0)),
    ("specialist", (0.125, 0)),
    ("specialist", (0.1875, 0)),
    ("preceding", (0, 0.0625)),
    ("preceding", (0, 0.125)),
    ("combined", (0.0625, 0.0625)),
    ("combined", (0.125, -0.0625)),
)


def _cases():
    cases = []
    for factor, (family, (outer, inner)), direction, branch in product(
        FACTORS, SHIFTS, (-1, 1), ("high", "low", "contrast")
    ):
        rule = {
            "family": family,
            "factor": factor,
            "outer": outer * direction,
            "preceding": inner * direction,
            "branch": branch,
        }
        cases.append({**rule, "id": common.digest(rule)})
    return cases


def _as_float(rows, name):
    return rows[name].to_numpy(dtype=float, na_value=np.nan)


def _conditions(rows, sizes, starts):
    code = rows.joken_code.astype("string").str.strip().str.upper().fillna("")
    values = code.to_numpy(dtype=str)
    c.REQUIRE(
        np.array_equal(values, np.repeat(values[starts], sizes)),
        "V7_DIRT_PROBE_RACE_CLASS_DIFFERS_WITHIN_FIELD",
    )
    per_race = values[starts]
    return np.where(
        np.isin(per_race, list(jrdb_codes.CLASS_FROM_JOKEN)), per_race, "unknown"
    )


def _factors(rows, sizes, starts):
    days = _as_float(rows, "previous_days_ago")
    last = _as_float(rows, "form_last_same_surface")
    starts_dirt = _as_float(rows, "form_surface_starts")
    gap = _as_float(rows, "form_last_distance_gap")
    workout = _as_float(rows, "cyb_workout_index")
    early = _as_float(rows, "form_early_pos_frac_mean3")
    late = _as_float(rows, "form_last3f_frac_mean3")
    recent = _as_float(rows, "form_finish_frac_last")
    form = _as_float(rows, "form_finish_frac_mean3")
    idm = _as_float(rows, "idm")
    conditions = _conditions(rows, sizes, starts)

    def fraction(mask):
        return np.add.reduceat(mask.astype(float), starts) / sizes

    def verified(known, decision):
        return np.where(known, decision.astype(float), np.nan)

    rated = fraction(np.isfinite(idm)) >= 0.75
    idm_max = np.maximum.reduceat(np.where(np.isfinite(idm), idm, -np.inf), starts)
    field_top = idm >= np.repeat(idm_max - 5.0, sizes)
    clock_available = np.isfinite(early) & np.isfinite(late)
    fit_available = np.isfinite(recent) & np.isfinite(form)
    covered = fraction(np.isfinite(last)) >= 0.5
    switched = np.isfinite(days) & (last == 0)
    distance_adjustment = fraction(np.isfinite(gap) & (gap >= 200)) >= 0.35
    early_pressure = fraction(np.isfinite(early) & (early <= 0.25)) >= 0.25
    return {
        "first_observed_dirt": verified(
            covered, fraction(switched & ~np.isfinite(starts_dirt)) >= 0.125
        ),
        "returning_to_dirt": verified(
            covered, fraction(switched & (starts_dirt >= 1)) >= 0.125
        ),
        "distance_unfamiliar": verified(
            fraction(np.isfinite(gap)) >= 0.5, distance_adjustment
        ),
        "closely_rated": verified(rated, fraction(field_top) >= 0.35),
        "workout_gap": (fraction(~np.isfinite(workout)) >= 0.15).astype(float),
        "recent_fitness": verified(
            fraction(np.isfinite(days)) >= 0.5,
            fraction((days >= 7) & (days <= 35)) >= 0.6,
        ),
        "early_late_conflict": verified(
            fraction(clock_available) >= 0.5,
            fraction(clock_available & (np.abs(early - late) >= 0.35)) >= 0.25,
        ),
        "recent_form_change": verified(
            fraction(fit_available) >= 0.5,
            fraction(fit_available & (np.abs(recent - form) >= 0.22)) >= 0.25,
        ),
        "debut": verified(conditions != "unknown", conditions == "A1"),
        "maiden": verified(conditions != "unknown", conditions == "A3"),
        "weather_independent_distance_and_pace": verified(
            (fraction(np.isfinite(gap)) >= 0.5) & (fraction(np.isfinite(early)) >= 0.5),
            distance_adjustment & early_pressure,
        ),
    }


def _check_catalog(refs):
    def read(path, key):
        refs[str(path)] = common.file_sha(path)
        return c._sealed(path, key)

    report = read(V7 / "report.json", "report_sha")
    v7_activation = c.serving.turf_identity_activation_path(ROOT)
    configured = read(v7_activation, "active_sha")
    actual = c.serving.release_for(
        ROOT, date.fromisoformat(configured["effective_date"]), now=datetime.now(UTC)
    )
    v7_release = read(c.serving.turf_identity_release_path(ROOT), "release_sha")
    v6_release = read(c.serving.season_release_path(ROOT), "release_sha")
    source = read(cal.STUDY / "report.json", "report_sha")
    selection = read(cal.STUDY / "selection.json", "selection_sha")
    detail = read(mix.release.EVIDENCE / "report.json", "report_sha")
    older = read(V6_GRID / "report.json", "report_sha")
    c.REQUIRE(
        actual == configured
        and report["release_sha"] == actual["release_sha"] == v7_release["release_sha"]
        and v7_release["season_release_sha"] == v6_release["release_sha"]
        and v6_release["replacement_share"] == OLDER_SHARE
        and v6_release["dirt_weights"] == list(WEIGHTS)
        and source["outputs"]["selection.json"]
        == refs[str(cal.STUDY / "selection.json")],
        "V7_DIRT_PROBE_ANCHOR_CHANGED",
    )
    return report, source, selection, detail, older


def _read_period(period, history, catalogs, refs):
    report, source, selected, detail, older = catalogs
    path = f"{period}/forecasts.parquet"
    forecasts = mix._read(V7 / path, report["outputs"][path], refs)
    if period == "morning":
        base_path = c.serving.refined_release_path(ROOT)
        rows, _, _, _, _ = c.observed_inputs(base_path, refs)
        rows = rows.loc[rows.track_code.eq(2)].reset_index(drop=True)
    else:
        rows = history.loc[history.race_date.str.startswith(period)].reset_index(
            drop=True
        )
    _, rows, components, _ = cal._read_cohort(period, rows, source, selected, refs)
    forecasts = forecasts.loc[forecasts.race_id.isin(rows.race_id)].reset_index(
        drop=True
    )
    v7 = mix._aligned(
        rows,
        forecasts.rename(
            columns=dict(zip(forecast.PREDICTIONS, forecast.NATIVE, strict=True))
        ),
    )
    v5 = components["previous_25_50_50"]
    if period == "2023":
        frame = mix._read(EARLY, older["source_pins"][str(EARLY)], refs)
        base = mix._aligned(
            rows, frame.loc[frame.race_id.isin(rows.race_id)].reset_index(drop=True)
        )
    elif period == "2024":
        name = "2024/predictions.parquet"
        frame = mix._read(cal.STUDY / name, source["outputs"][name], refs)
        base = mix._aligned(
            rows, frame.rename(columns={f"base_{k}": k for k in forecast.NATIVE})
        )
    else:
        base = experts._base(period, rows, refs, detail)
    labels = d.refine.prev._fast_layout(rows)
    sizes = labels[0]
    starts = np.r_[0, sizes.cumsum()[:-1]]
    groups = d._fields(rows, sizes)
    weight = np.where(groups["short"], WEIGHTS[0], WEIGHTS[1])
    expanded = np.repeat(weight, sizes)[:, None]
    specialist = base + (v5 - base) / expanded
    preceding = specialist + (v7 - v5) / (OLDER_SHARE * expanded)
    for proba in (base, v7, specialist, preceding):
        q._probability_contract(proba, sizes)
    restored = base + expanded * (
        specialist - base + OLDER_SHARE * (preceding - specialist)
    )
    c.REQUIRE(
        np.allclose(restored, v7, atol=1e-12, rtol=0),
        "V7_DIRT_PROBE_ANCHOR_NOT_REPRODUCED",
    )
    return (
        rows,
        labels,
        sizes,
        starts,
        groups,
        v7,
        weight,
        specialist - base,
        preceding - specialist,
    )


def _adjust(v7, sizes, weight, specialist_edge, innovation, signal, rule):
    if rule["branch"] == "contrast":
        shift = np.where(np.isfinite(signal), 2 * signal - 1, 0)
    else:
        shift = signal == (1 if rule["branch"] == "high" else 0)
    outer = weight + shift * rule["outer"]
    inner = OLDER_SHARE + shift * rule["preceding"]
    c.REQUIRE(
        np.all((0 <= outer) & (outer <= 1) & (0 <= inner) & (inner <= 1)),
        "V7_DIRT_PROBE_OUTSIDE_CONVEX_RANGE",
    )
    old_delta = np.repeat(outer - weight, sizes)[:, None]
    newer_delta = np.repeat(outer * inner - weight * OLDER_SHARE, sizes)[:, None]
    return v7 + old_delta * specialist_edge + newer_delta * innovation, shift != 0


def _delta(values, control):
    return {m: values[m] - control[m] for m in METRICS}


def _score(batch, rules, *, store=None):
    rows, labels, sizes, starts, groups, v7, weight, edge, innovation = batch
    days = rows.race_date.to_numpy()[starts]
    factors = _factors(rows, sizes, starts)
    bench_events = q._metrics(v7, labels)
    reference = forecast.w.a._summarize(bench_events)
    board, values = [], {}
    for rule in rules:
        p, active = _adjust(
            v7, sizes, weight, edge, innovation, factors[rule["factor"]], rule
        )
        q._probability_contract(p, sizes)
        events = q._metrics(p, labels)
        info = {
            **rule,
            "delta": _delta(forecast.w.a._summarize(events), reference),
            "affected_races": int(active.sum()),
            "affected_days": len(set(days[active])),
            "prediction_sha": c._hash(p),
        }
        if store is not None:
            info["day95"] = q._day_interval(events, bench_events, days)
            info["by_distance"] = {
                k: {
                    "races": int(mask.sum()),
                    "delta": _delta(
                        *(
                            forecast.w.a._summarize(forecast.w.lite.s._subset(e, mask))
                            for e in (events, bench_events)
                        )
                    ),
                }
                for k, mask in groups.items()
                if k != "all_dirt" and mask.any()
            }
            values[rule["id"]] = p
        board.append(info)
    if store is not None:
        columns = {
            f"{name}_{metric}": p[:, j]
            for name, p in {"v7": v7, **values}.items()
            for j, metric in enumerate(forecast.NATIVE)
        }
        store.write_parquet("predictions.parquet", rows[c.KEYS].assign(**columns))
    return {
        "races": len(sizes),
        "days": len(set(days)),
        "class_code_counts": dict(
            sorted(Counter(_conditions(rows, sizes, starts).tolist()).items())
        ),
        "baseline": reference,
        "rules": board,
    }, values


def _freeze(development, registration):
    by_year = [{r["id"]: r for r in x["rules"]} for x in development]
    eligible = {
        key
        for key in by_year[0]
        if all(
            y[key]["affected_races"] >= 75 and y[key]["affected_days"] >= 20
            for y in by_year
        )
    }

    def order(key):
        return max(
            y[key]["delta"][m] / b["baseline"][m]
            for y, b in zip(by_year, development, strict=True)
            for m in METRICS
        ), key

    nominations = {"all": min(eligible, key=order)}
    for by, groups in (
        ("factor", FACTORS),
        ("family", ("specialist", "preceding", "combined")),
    ):
        for group in groups:
            pool = {key for key in eligible if by_year[0][key][by] == group}
            if pool:
                nominations[group] = min(pool, key=order)
    keys = ("id", "family", "factor", "outer", "preceding", "branch")
    return common.seal(
        {
            "registration_sha": registration["registration_sha"],
            "nominations": nominations,
            "rules": [
                {k: by_year[0][key][k] for k in keys}
                for key in dict.fromkeys(nominations.values())
            ],
        },
        "selection_sha",
    )


def _roi_sensitivity(store, main, baseline_report):
    price_report = c._sealed(PRICE / "report.json", "report_sha")
    prices = pd.read_parquet(roi._pinned(PRICE, price_report, "prices.parquet"))
    output, predictions, source_pins = {}, {}, {}
    for candidate in main["passes_every_period"]:
        output[candidate] = {}
        for period in EVALUATION:
            official = period == "morning"
            book = prices.source_book.eq("official" if official else "archive_proxy")
            if not official:
                book &= prices.race_date.str[:4].eq(period)
            path = roi._pinned(store.root, main, f"{period}/predictions.parquet")
            source_pins[str(path)] = common.file_sha(path)
            rows = pd.read_parquet(path)
            frames = [
                rows[c.KEYS].assign(
                    **{
                        name: rows[f"{key}_{column}"]
                        for name, column in zip(
                            forecast.PREDICTIONS, forecast.NATIVE, strict=True
                        )
                    }
                )
                for key in ("v7", candidate)
            ]
            matched, excluded = zip(
                *(roi._join(prices.loc[book], frame) for frame in frames), strict=True
            )
            c.REQUIRE(excluded[0] == excluded[1], "V7_DIRT_PROBE_ROI_COVERAGE_DIFFERS")
            views = {}
            for (slot, market), old_rows in matched[0].groupby(["slot", "market"]):
                new_rows = matched[1].loc[
                    matched[1].slot.eq(slot) & matched[1].market.eq(market)
                ]
                c.REQUIRE(
                    old_rows[c.KEYS].equals(new_rows[c.KEYS]),
                    "V7_DIRT_PROBE_ROI_KEYS_DIFFERS",
                )
                old, new = [
                    roi.Book(frame, market, slot) for frame in (old_rows, new_rows)
                ]
                family = (
                    "current_win"
                    if market == "win"
                    else (
                        "current_t90_place"
                        if official and slot == "t90"
                        else "place_ev_control"
                    )
                )
                mask = np.ones(len(new.days), dtype=bool)
                ref, selected = [
                    inventory.pick({"family": family}) for inventory in (old, new)
                ]
                views[f"{slot}_{market}"] = {
                    "candidate": new.stats(selected, mask),
                    "v7": old.stats(ref, mask),
                    "paired": new.compare(selected, ref, mask),
                    "rule": family,
                    "ticket_changes": int(np.count_nonzero(selected != ref)),
                }
            output[candidate][period] = views
            if official:
                predictions[candidate] = frames
    label_path = roi._pinned(V7, baseline_report, "morning/forecasts.parquet")
    source_pins[str(label_path)] = common.file_sha(label_path)
    targets = pd.read_parquet(label_path, columns=[*c.KEYS, *forecast.LABELS])
    sensitivity = {}
    for candidate, (reference, alternative) in predictions.items():
        rows = reference[c.KEYS].merge(
            targets, on=c.KEYS, validate="one_to_one", sort=False
        )
        c.REQUIRE(
            list(rows[c.KEYS].itertuples(index=False, name=None))
            == list(reference[c.KEYS].itertuples(index=False, name=None)),
            "V7_DIRT_PROBE_MORNING_LABELS_CHANGED",
        )
        labels = d.refine.prev._fast_layout(rows)
        sizes = labels[0]
        days = rows.race_date.to_numpy()[np.r_[0, sizes.cumsum()[:-1]]]
        events = [
            q._metrics(frame[forecast.PREDICTIONS].to_numpy(), labels)
            for frame in (reference, alternative)
        ]
        sensitivity[candidate] = {
            day: _delta(
                *(
                    forecast.w.a._summarize(
                        forecast.w.lite.s._subset(item, days != day)
                    )
                    for item in reversed(events)
                )
            )
            for day in sorted(set(days))
        }
    store.write_json(
        "supplement/roi-and-morning-sensitivity.json",
        common.seal(
            {
                "main_report_sha": main["report_sha"],
                "price_report_sha": price_report["report_sha"],
                "source_pins": source_pins,
                "cohorts": output,
                "morning_excluding_one_day": sensitivity,
                "scope": "Fixed existing win and T90 place thresholds with exact payouts. Other place slots use the previous lower-quote research control. Separate archive proxy and saved JRA evidence. No threshold is selected.",
            },
            "sensitivity_sha",
        ),
    )


def run(output):
    store = ArtifactStore(output.resolve())
    code_paths = (Path(__file__), Path(jrdb_codes.__file__))
    refs = {str(path): common.file_sha(path) for path in code_paths}
    catalogs = _check_catalog(refs)
    report = catalogs[0]
    history = mix._read(
        HISTORY,
        report["sources"][str(HISTORY)],
        refs,
        list(dict.fromkeys([*c.KEYS, *forecast.LABELS, *FEATURES])),
    )
    history = history.loc[
        history.track_code.eq(2) & history.race_date.str[:4].isin(forecast.YEARS)
    ]
    grid = _cases()
    registration = common.seal(
        {
            "release_sha": report["release_sha"],
            "input_refs": refs.copy(),
            "rules": grid,
            "selection": "Select by worst relative outcome loss on 2023 and 2024 only. Freeze before scoring 2025, 2026 and saved morning.",
            "method": "Race-wide convex interpolation of existing chronologically fitted global, existing dirt specialist, and preceding-season dirt specialist. Hold weights fixed at v7 for unknown context; exclude current-race market prices.",
            "evidence_limit": "Existing historical and saved-morning cohorts were used in earlier studies.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    development = []
    for period in DEVELOPMENT:
        batch = _read_period(period, history, catalogs, refs)
        board, _ = _score(batch, grid)
        store.write_json(f"{period}/results.json", board)
        development.append(board)
        print(period, len(grid), board["races"], flush=True)
    freeze = _freeze(development, registration)
    store.write_json("selection.json", freeze)
    replay = {}
    for period in EVALUATION:
        batch = _read_period(period, history, catalogs, refs)
        board, _ = _score(
            batch, freeze["rules"], store=ArtifactStore(store.root / period)
        )
        store.write_json(f"{period}/results.json", board)
        replay[period] = board
        print(period, len(freeze["rules"]), board["races"], flush=True)
    passes = {
        p: [x["id"] for x in b["rules"] if max(x["delta"].values()) < 0]
        for p, b in replay.items()
    }
    final = common.seal(
        {
            "registration_sha": registration["registration_sha"],
            "selection_sha": freeze["selection_sha"],
            "release_sha": report["release_sha"],
            "fits": 0,
            "candidates": len(grid),
            "distinct_development_predictions": {
                p: len({r["prediction_sha"] for r in b["rules"]})
                for p, b in zip(DEVELOPMENT, development, strict=True)
            },
            "development_class_counts": {
                p: b["class_code_counts"]
                for p, b in zip(DEVELOPMENT, development, strict=True)
            },
            "finalists": len(freeze["rules"]),
            "fresh_future_holdout": False,
            "evidence": replay,
            "passes": passes,
            "passes_every_period": sorted(
                set.intersection(*(set(v) for v in passes.values()))
            ),
            "source_pins": refs,
            "outputs": {
                str(p.relative_to(store.root)): common.file_sha(p)
                for p in store.root.rglob("*")
                if p.is_file()
            },
        },
        "report_sha",
    )
    path = store.write_json("report.json", final)
    _roi_sensitivity(store, final, report)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
