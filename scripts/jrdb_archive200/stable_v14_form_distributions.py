"""Evaluate historical performance ranges and sectional resilience against flat v14."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_forecast as publisher
from . import stable_turf_matchup_amplified_release as amplified
from . import stable_v13_forward_residuals as prior
from .stable_v7_residual_morning_parity import _morning_raw

p, c, serving, scores = prior.p, prior.c, prior.serving, prior.scores
KEYS, HEADS, LABELS = prior.KEYS, prior.HEADS, prior.LABELS
METRICS = tuple(prior.METRICS)
ROOT = prior.ROOT
RELEASE_ROOT = serving.artifact_root(c.ROOT)
DEPLOYMENT = RELEASE_ROOT / "deployment/turf-obstacle-adjustments-20261202-v1"
PRIOR = ROOT / "stable-v13-forward-residuals-20261202-v2"
SURFACES = {"turf": 1, "dirt": 2}
RAW = (
    "track_code",
    "distance",
    "finish_order",
    "abnormal_code",
    "finish_time",
    "first_3f",
    "last_3f",
    "corner_4",
)
CARD = ("track_code", "distance")
PROFILE_NAMES = (
    "finishing_floor",
    "finishing_ceiling",
    "within_horse_asymmetry",
    "paced_collapse",
    "isolated_setback_rebound",
    "sustained_breakout",
    "section_agreement",
    "matched_route_profile",
    "short_rest_resilience",
    "combined_profile",
)
WIDTH = 12
HISTORY_DAYS = 540
LAG = publisher.ability.LAG
PENALTIES = (0.025, 0.12)
BLENDS = (0.15, 0.4, 0.7)
GATES = ("available", "broad_support")
FIT_YEARS = ("2023", "2024", "2025", "2026", "morning")


def _document(path, seal, pins):
    pins[str(path)] = c.file_sha(path)
    return c.sealed(c.read(path), seal)


def _read(path, expected, pins, **kwargs):
    c.require(c.file_sha(path) == expected, "V14_FORM_FILE_CHANGED")
    pins[str(path)] = expected
    return pd.read_parquet(path, **kwargs)


def _sources(pins):
    receipt = _document(DEPLOYMENT / "receipt.json", "receipt_sha", pins)
    stamp = date.fromisoformat(receipt["effective_date"])
    active = serving.release_for(c.ROOT, stamp, now=datetime.now(UTC))
    path = amplified.release_path(c.ROOT)
    manifest = _document(path, "release_sha", pins)
    c.require(
        active == receipt["scheduled"]["flat"]
        and active["model_version"] == amplified.MODEL
        and active["release_sha"] == manifest["release_sha"]
        and not receipt["including_same_day_odds_as_probability_input"]
        and not manifest["target_market_prices_used"],
        "V14_FORM_ACTIVE_RELEASE",
    )
    saved = _read(
        path.with_name("morning-predictions.parquet"),
        manifest["files"]["morning-predictions.parquet"],
        pins,
    )
    archives, reports = {}, {}
    for surface, directory in (("turf", prior.TURF), ("dirt", prior.DIRT)):
        report = _document(directory / "report.json", "report_sha", pins)
        archives[surface] = _read(
            directory / "predictions.parquet",
            report["output_file_sha"]["predictions.parquet"],
            pins,
        )
        reports[surface] = report
        c.require(not report["same_day_odds_used"], "V14_FORM_HISTORICAL_MARKET_INPUT")
    c.require(
        reports["turf"]["flat_release_sha"] == manifest["grandparent_release_sha"]
        and reports["dirt"]["release_sha"] == manifest["parent_release_sha"],
        "V14_FORM_HISTORICAL_RELEASE_CHAIN",
    )
    history = p.forecast.dirt.t.HISTORY
    reference = reports["turf"]["source_sha"][str(history)]
    c.require(
        reference == reports["dirt"]["source_sha"][str(history)],
        "V14_FORM_CARD_REFERENCE",
    )
    cards = _read(history, reference, pins, columns=[*KEYS, *CARD])
    form_path = RELEASE_ROOT / "release/form.parquet"
    form_manifest = _document(form_path.with_name("manifest.json"), "release_sha", pins)
    form = _read(
        form_path,
        form_manifest["files"][form_path.name],
        pins,
        columns=[*KEYS, *RAW],
        filters=[("race_date", ">=", "2020-07-01")],
    )
    return receipt, manifest, form_manifest, form, cards, archives, saved


def _panel(rows, prefix):
    return p.Panel(
        rows[[*KEYS, *LABELS]].assign(
            **{head: rows[f"{prefix}_{head}"] for head in HEADS}
        )
    )


def _historical(surface, table, cards, pins):
    base = _panel(table, "candidate")
    matches = base.rows[KEYS].merge(cards, on=KEYS, how="left", validate="one_to_one")
    c.require(
        matches.track_code.eq(SURFACES[surface]).all() and matches.distance.gt(0).all(),
        "V14_FORM_HISTORICAL_CARD",
    )
    old = base.rows[KEYS].merge(table, on=KEYS, validate="one_to_one")
    v12 = old[[f"baseline_{head}" for head in HEADS]].to_numpy(float)
    chosen, _, _ = amplified.apply(matches, base.sizes, base.p, v12)
    frozen = _document(PRIOR / "report.json", "report_sha", pins)
    path = PRIOR / f"{surface}-frozen-predictions.parquet"
    selection = amplified.RULE if surface == "turf" else ""
    names = [f"{selection}_{h}" for h in HEADS] if selection else HEADS
    vectors = _read(
        path,
        frozen["results"][surface]["forecast_sha"][path.name],
        pins,
        columns=[*KEYS, "cohort", *names],
    )
    vectors = vectors.loc[vectors.cohort.ne("morning")]
    observed = pd.DataFrame(chosen, columns=HEADS)
    observed[KEYS] = matches[KEYS]
    joined = vectors[KEYS].merge(observed, on=KEYS, validate="one_to_one")
    np.testing.assert_array_equal(
        vectors[names].to_numpy(float), joined[HEADS].to_numpy(float)
    )
    base = p.Panel(base.rows.assign(**dict(zip(HEADS, chosen.T, strict=True))))
    return base, matches


def _relative(form, col):
    return col.groupby(form.race_id, sort=False).transform("median").sub(col)


def _facts(form):
    c.require(
        not form.duplicated(KEYS).any() and form.distance.gt(0).all(),
        "V14_FORM_PAST_KEYS",
    )
    sizes = form.groupby("race_id", sort=False).horse_number.transform("size")
    official = form.finish_order.between(1, 18)
    order = ((sizes - form.finish_order) / (sizes - 1).clip(lower=1) - 0.5).where(
        official
    )
    end = (
        form.finish_time.where(form.finish_time.between(45, 300)) * 1000 / form.distance
    )
    fast = (_relative(form, end) / 5).clip(-1, 1)
    one = (
        _relative(form, form.first_3f.where(form.first_3f.between(27, 52))) / 3
    ).clip(-1, 1)
    last = (_relative(form, form.last_3f.where(form.last_3f.between(27, 52))) / 3).clip(
        -1, 1
    )
    corner = (sizes - form.corner_4) / (sizes - 1).clip(lower=1) - 0.5
    gain = (order - corner).clip(-1, 1).where(form.corner_4.between(1, 18))
    return form[[*KEYS, *CARD]].assign(
        order=order, fast=fast, first=one, late=last, gain=gain
    )


def _ordinal(values):
    return np.asarray(values, dtype="datetime64[D]").astype(np.int64)


def _compact(history, cards):
    ids = pd.concat([history.horse_id, cards.horse_id], ignore_index=True)
    codes, _ = pd.factorize(ids, sort=True)
    older, target = np.split(codes, [len(history)])
    past_day, now = _ordinal(history.race_date), _ordinal(cards.race_date)
    stride = 1_000_000
    c.require((codes >= 0).all() and (now < stride).all(), "V14_FORM_INDEX_GEOMETRY")
    key = older * stride + past_day
    order = np.argsort(key, kind="stable")
    cut = np.searchsorted(key[order], target * stride + now - LAG, side="right")
    offsets = cut[:, None] - np.arange(1, WIDTH + 1)
    idx = order[np.maximum(offsets, 0)]
    ages = now[:, None] - past_day[idx]
    eligible = (offsets >= 0) & (older[idx] == target[:, None]) & (ages <= HISTORY_DAYS)
    c.require(np.all(ages[eligible] >= LAG), "V14_FORM_FUTURE_DATE")
    same = history.track_code.to_numpy()[idx] == cards.track_code.to_numpy()[:, None]
    near = (
        abs(history.distance.to_numpy()[idx] - cards.distance.to_numpy()[:, None])
        <= 250
    )
    measures = history[["order", "fast", "first", "late", "gain"]].to_numpy(float)[idx]
    clean = np.where(eligible[:, :, None], measures, np.nan)
    return clean, eligible, same & near & eligible, ages


def _means(values, mask, shrink=2.0):
    valid = np.isfinite(values) & mask[:, :, None]
    return np.where(valid, values, 0).sum(axis=1) / (shrink + valid.sum(axis=1))


def _quantiles(values, mask):
    present = np.isfinite(values) & mask[:, :, None]
    counts = present.sum(axis=1)
    ordered = np.sort(np.where(present, values, np.inf), axis=1)
    output = []
    for q in (0.20, 0.50, 0.80):
        rank = np.maximum(counts - 1, 0) * q
        base = np.take_along_axis(
            ordered, np.floor(rank[:, None, :]).astype(int), axis=1
        )[:, 0]
        high = np.take_along_axis(
            ordered, np.ceil(rank[:, None, :]).astype(int), axis=1
        )[:, 0]
        base, high = np.where(counts, base, 0), np.where(counts, high, 0)
        avg = base + (high - base) * (rank - np.floor(rank))
        output.append(avg * counts / (counts + 2.0))
    return (*output, counts)


def _profiles(values, eligible, route, ages):
    low, mid, high, n = _quantiles(values, eligible)
    local_low, local_mid, local_high, _ = _quantiles(values, route)
    wider = np.column_stack([mid, n / (1 + n)])
    floor_gap, ceiling_gap = mid - low, high - mid
    data = np.moveaxis(values, -1, 0)
    first, late, gain = data[2:]
    closing = first - late
    collapses = np.dstack(
        [(first > 0.08) & (late < -0.10), closing, gain.clip(None, 0)]
    ).astype(float)
    rallies = np.dstack(
        [(first < -0.10) & (late > 0.08), -closing, gain.clip(0)]
    ).astype(float)
    collapse_m = _means(collapses, eligible & np.isfinite(closing))
    rally_m = _means(rallies, eligible & np.isfinite(closing))
    both_good = np.dstack(
        [(first > 0) & (late > 0), (first <= 0) & (late <= 0), first * late]
    )
    agreement = _means(both_good, eligible & np.isfinite(closing))
    after_low = values[:, 1:] < (mid - 0.10)[:, None]
    later = values[:, :-1] - values[:, 1:]
    rebound = _means(
        np.where(after_low, later, np.nan), eligible[:, :-1] & eligible[:, 1:]
    )
    past_last = np.nan_to_num(values[:, 0] - mid, nan=0.0)
    persistence = np.nan_to_num(np.minimum(values[:, 0], values[:, 1]) - mid, nan=0.0)
    active = n / (n + 2.0)
    downturn = (past_last < -0.12) * past_last * active
    rest = np.diff(ages, axis=1)
    pairs = eligible[:, :-1] & eligible[:, 1:]
    short_prior = np.pad(
        pairs & (rest >= 1) & (rest <= 24),
        ((0, 0), (0, 1)),
        constant_values=False,
    )
    short_window = _means(values, eligible & short_prior)
    normal_window = _means(values, eligible & ~short_prior)
    recent = eligible & (ages <= 80)
    fresh_collapse = _means(collapses, recent & np.isfinite(closing))
    routes = np.column_stack(
        [
            local_low[:, :2] - low[:, :2],
            local_mid[:, :2],
            local_high[:, :2] - high[:, :2],
        ]
    )
    aligned = dict(
        zip(
            PROFILE_NAMES,
            (
                np.column_stack([low[:, :2], floor_gap[:, [0, 1, 3]], wider[:, 5:7]]),
                np.column_stack(
                    [high[:, :2], ceiling_gap[:, [0, 1, 3]], wider[:, 5:7]]
                ),
                np.column_stack(
                    [
                        floor_gap[:, :4] - ceiling_gap[:, :4],
                        floor_gap[:, :2],
                        ceiling_gap[:, :2],
                    ]
                ),
                np.column_stack(
                    [collapse_m, fresh_collapse - collapse_m, rally_m - collapse_m]
                ),
                np.column_stack(
                    [
                        downturn[:, [0, 1, 3]],
                        rebound[:, [0, 1, 3]],
                        downturn[:, :2] * rebound[:, :2],
                    ]
                ),
                np.column_stack(
                    [
                        persistence[:, :4] * active[:, :4],
                        (past_last > 0.15) * past_last * active,
                    ]
                ),
                np.column_stack(
                    [
                        agreement,
                        collapse_m,
                        rally_m,
                        ceiling_gap[:, 2:4] - floor_gap[:, 2:4],
                    ]
                ),
                routes,
                np.column_stack(
                    [
                        short_window[:, [0, 1, 3]],
                        (short_window - normal_window)[:, [0, 1, 3]],
                        fresh_collapse - collapse_m,
                    ]
                ),
                np.column_stack(
                    [
                        floor_gap[:, :2],
                        ceiling_gap[:, :2],
                        rebound[:, :2],
                        agreement,
                        collapse_m,
                        rally_m,
                        routes,
                    ]
                ),
            ),
            strict=True,
        )
    )
    return {k: np.clip(x, -1.5, 1.5) for k, x in aligned.items()}, eligible.sum(axis=1)


def _morning(saved, form_manifest, form, pins):
    dataset = p.forecast.c.MORNING
    manifest = publisher.rank._manifest(dataset, "jrdb-morning-dataset-v1")
    pins[str(dataset)] = c.file_sha(dataset)
    days = sorted(saved.race_date.unique())
    originals = _morning_raw(manifest, days)
    data = []
    for stamp in days:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        c.require(
            datetime.fromisoformat(form_manifest["archive_ready_at"]) <= cutoff,
            "V14_FORM_AM_ARCHIVE_AVAILABILITY",
        )
        actual = publisher.morning.build_features(day, originals[stamp], cutoff)
        positions = saved.loc[saved.race_date.eq(stamp), [*KEYS, "surface"]]
        matches = positions.merge(
            actual[[*KEYS, *CARD]], on=KEYS, how="left", validate="one_to_one"
        )
        c.require(
            matches.track_code.eq(matches.surface.map(SURFACES)).all()
            and matches.distance.gt(0).all(),
            "V14_FORM_AM_CARD",
        )
        end = day - timedelta(days=LAG)
        formal = publisher._recent(end, cutoff)
        recent = [
            publisher._result_fields(member)[0][[*KEYS, *RAW]] for member in formal
        ]
        known = pd.concat(
            [form.loc[form.race_date.le(end.isoformat())], *recent], ignore_index=True
        )
        facts = _facts(known)
        features, counts = _profiles(*_compact(facts, matches))
        altered = matches.assign(win_odds=123.0, place_odds=456.0, odds10_win=789.0)
        alternative, support = _profiles(*_compact(facts, altered))
        for k in features:
            np.testing.assert_array_equal(features[k], alternative[k])
        np.testing.assert_array_equal(counts, support)
        source = {
            "cutoff": cutoff.isoformat(),
            "formal_sed": [publisher.morning.reference(m) for m in formal],
        }
        data.append((matches[KEYS], features, counts, stamp, source))
    keys = pd.concat([part[0] for part in data], ignore_index=True)
    features = {k: np.concatenate([part[1][k] for part in data]) for k in PROFILE_NAMES}
    return (
        keys,
        features,
        np.concatenate([part[2] for part in data]),
        dict((v[3], v[4]) for v in data),
    )


def _gates(panel, counts):
    known = ((counts >= 2).astype(int), (counts >= 5).astype(int))
    return {
        "available": np.add.reduceat(known[0], panel.starts) > 0,
        "broad_support": np.add.reduceat(known[1], panel.starts) / panel.sizes >= 0.35,
    }


def _rules():
    return {
        c.digest(recipe)[:16]: recipe
        for family, penalty, share, gate in product(
            PROFILE_NAMES, PENALTIES, BLENDS, GATES
        )
        for recipe in (dict(family=family, penalty=penalty, share=share, gate=gate),)
    }


def _record(panel, design, gates, rules, estimates, *, capture=()):
    results, events, candidates = {}, {}, {}
    cache = {}
    gate_all = np.ones(len(panel.sizes), dtype=bool)
    for key, rule in rules.items():
        pair = rule["family"], rule["penalty"]
        if pair not in cache:
            # Center within the declared field before adapting rank probability mass.
            cache[pair] = panel._balanced(design[pair[0]] @ estimates[pair]) - panel.p
        mask = gates[rule["gate"]]
        adjusted = panel.p + rule["share"] * np.where(
            mask[panel.races, None], cache[pair], 0
        )
        panel.check(adjusted)
        results[key] = scores._score(panel, adjusted, gate_all)
        results[key]["changed"] = int(
            np.logical_or.reduceat(
                (abs(adjusted - panel.p) > 1e-12).any(axis=1), panel.starts
            ).sum()
        )
        events[key] = (panel.base, prior._vector_scores(panel, adjusted), panel.days)
        if key in capture:
            candidates[key] = adjusted
    return results, events, candidates


def _assess(
    surface,
    hist,
    exact,
    designs,
    archived_counts,
    morning_design,
    morning_counts,
    rules,
    store,
):
    def part(which):
        mask = which[hist.races]
        sub = scores._subset(hist, which)
        return (
            sub,
            {k: v[mask] for k, v in designs.items()},
            _gates(sub, archived_counts[mask]),
        )

    def fits(panel, x, chosen):
        centered = {k: prior._center(panel, v) for k, v in x.items()}
        return {
            (family, penalty): scores._fit(
                panel, centered[family], "runner_calibrated", penalty
            )
            for family, penalty in sorted(
                {(r["family"], r["penalty"]) for r in chosen.values()}
            )
        }

    def record(panel, x, gates, chosen, coefficients, *, capture=()):
        centered = {k: prior._center(panel, v) for k, v in x.items()}
        return _record(panel, centered, gates, chosen, coefficients, capture=capture)

    early = "2022-07-01"
    build, x, _ = part(hist.days < early)
    estimates = fits(build, x, rules)
    dev, x, gates = part((hist.days >= early) & (hist.days < "2023"))
    selection, _, _ = record(dev, x, gates, rules, estimates)
    frozen = {
        min(
            (key for key, r in rules.items() if r["family"] == name),
            key=lambda key: (selection[key]["worst_relative"], key),
        )
        for name in PROFILE_NAMES
    }
    decision = c.seal(
        {
            "setting_selection_on_2022_h2": selection,
            "frozen_settings": sorted(frozen),
            "rules": rules,
            "training_first": str(build.days.min()),
            "training_last": str(build.days.max()),
            "decision_first": str(dev.days.min()),
            "decision_last": str(dev.days.max()),
        },
        "selection_sha",
    )
    store.write_json(f"{surface}-selection.json", decision)
    by_year, events, vectors, dates = {}, {}, [], {}
    for year in FIT_YEARS:
        limit = "2025-12-31" if year == "morning" else f"{int(year) - 1}-12-31"
        fit, x, _ = part(hist.days <= limit)
        estimates = fits(fit, x, rules)
        if year == "morning":
            target, query, gates = exact, morning_design, _gates(exact, morning_counts)
        else:
            target, query, gates = part(np.char.startswith(hist.days.astype(str), year))
        c.require(fit.days.max() < target.days.min(), "V14_FORM_FIT_CHRONOLOGY")
        result, evidence, forecasts = record(
            target, query, gates, rules, estimates, capture=frozen
        )
        by_year[year], events[year] = result, evidence
        dates[year] = {
            "train_last": str(fit.days.max()),
            "train_races": len(fit.sizes),
            "evaluated_first": str(target.days.min()),
            "evaluated_last": str(target.days.max()),
            "up_to_540_d_prior_history": True,
        }
        frame = target.rows[[*KEYS, *LABELS, *HEADS]].assign(period=year)
        for key in sorted(frozen):
            frame[[f"{key}_{head}" for head in HEADS]] = forecasts[key]
        vectors.append(frame)
        print(surface, year, len(target.sizes), flush=True)

    def result(key):
        grouped = {period: values[key] for period, values in events.items()}
        teacher = prior._summary(grouped, ("2023", "2024"))
        morning = prior._summary(grouped, ("morning",))
        return {
            "teacher": teacher,
            "morning": morning,
            "frozen": key in frozen,
            "morning_fields_changed": by_year["morning"][key]["changed"],
            "by_year": {year: rows[key] for year, rows in by_year.items()},
        }

    table = {key: result(key) for key in rules}
    passing = [
        k
        for k, r in table.items()
        if all(r[label]["all_three_improved"] for label in ("teacher", "morning"))
    ]
    path = store.write_parquet(
        f"{surface}-frozen-predictions.parquet", pd.concat(vectors, ignore_index=True)
    )
    return {
        "chronology": dates,
        "forecast_sha": c.file_sha(path),
        "evaluated_settings": len(table),
        "frozen_settings": len(frozen),
        "settings": table,
        "selection_sha": decision["selection_sha"],
        "passing": passing,
        "frozen_passing": sorted(set(passing) & frozen),
        "AM_prior_profile_runners": int((morning_counts >= 2).sum()),
        "AM_prior_profile_runners_broad": int((morning_counts >= 5).sum()),
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(f)): c.file_sha(Path(f))
        for f in (__file__, amplified.__file__, prior.__file__, scores.__file__)
    }
    receipt, release, form_manifest, raw, cards, archives, saved = _sources(pins)
    keys, profiles, available, provenance = _morning(saved, form_manifest, raw, pins)
    preliminary = {
        surface: _historical(surface, rows, cards, pins)
        for surface, rows in archives.items()
    }
    rules = _rules()
    reg = c.seal(
        {
            "same_day_win_place_odds_prediction_input": False,
            "production_release_sha": release["release_sha"],
            "production_release": receipt["scheduled"]["flat"]["model_version"],
            "history_rule": "Signed JRDB archival form, each observation at D−7 or earlier, at most 12 starts and 540 days",
            "fits": "2022 H1 fits and 2022 H2 selection of one setting per hypothesis; then expanding earlier-year refits",
            "test": "2023–24 teacher pool, separately scored 2025/26 historical diagnostics, exact signed production v14 morning",
            "morning_history": provenance,
            "rules": rules,
            "input_sha": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)
    facts = _facts(raw)
    surface_results = {}
    for surface, (base, matches) in preliminary.items():
        exact = _panel(saved.loc[saved.surface.eq(surface)], "candidate")
        find = exact.rows[KEYS].merge(
            keys.assign(index=np.arange(len(keys))), on=KEYS, validate="one_to_one"
        )
        idx = find["index"].to_numpy(int)
        design, supported = _profiles(*_compact(facts, matches))
        surface_results[surface] = _assess(
            surface,
            base,
            exact,
            design,
            supported,
            {k: x[idx] for k, x in profiles.items()},
            available[idx],
            rules,
            store,
        )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "production_release_sha": release["release_sha"],
                "same_day_odds_mutation_invariant": True,
                "results": surface_results,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    print(run(parser.parse_args().output), flush=True)
