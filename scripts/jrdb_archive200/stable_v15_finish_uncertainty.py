"""Test outcome weighting and soft finish labels using historical JRDB clock gaps."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from . import stable_v12_v4_joint_scores as joint
from . import stable_v15_research_baseline as base

p, c, ROOT = base.p, base.c, base.ROOT
KEYS, HEADS, LABELS = base.KEYS, base.HEADS, base.LABELS
ROLES = ("2023", "2024", "2025", "2026", "morning")
FIELDS = ("track_code", "distance", "finish_time", "finish_order", "abnormal_code")
FAMILIES = (
    "all_boundaries",
    "winner_only",
    "top2_and_top3",
    "field_scaled_gaps",
    "downweight_close",
)
WIDTH = (0.14, 0.36)
PENALTIES, SHARES = (0.025, 0.12), (0.20, 0.50, 0.80)
SPLIT = "2022-07-01"


def _clock_facts(pins):
    path = base.serving.artifact_root(c.ROOT) / "release/form.parquet"
    manifest = base._doc(path.with_name("manifest.json"), "release_sha", pins)
    c.require(
        c.file_sha(path) == manifest["files"][path.name], "V15_FINISH_CLOCK_SOURCE"
    )
    pins[str(path)] = manifest["files"][path.name]
    facts = pd.read_parquet(
        path,
        columns=[*KEYS, *FIELDS],
        filters=[("race_date", ">=", "2022-01-01"), ("race_date", "<", "2026-01-01")],
    )
    c.require(not facts.duplicated(KEYS).any(), "V15_FINISH_CLOCK_KEYS")
    return facts


def _features(panel):
    shapes, _ = joint._features(panel)
    return np.column_stack(
        (shapes["rank_curve"], shapes["upper_shape"], shapes["concentration"])
    )


def _target(panel, clock):
    graded = panel.rows[KEYS].merge(clock, on=KEYS, how="left", validate="one_to_one")
    pd.testing.assert_frame_equal(graded[KEYS], panel.rows[KEYS], check_dtype=False)
    raw = graded.finish_time.to_numpy(dtype=float, na_value=np.nan)
    distance = graded.distance.to_numpy(dtype=float, na_value=np.nan)
    positions = graded.finish_order.to_numpy(dtype=float, na_value=np.nan)
    official = np.column_stack(
        [panel.rows[name].to_numpy(bool) for name in ("win", "top2", "top3")]
    )
    finish_depth = 4 - official.sum(axis=1)
    good = (
        np.isfinite(raw)
        & np.isfinite(distance)
        & (distance > 0)
        & (raw >= 45.0)
        & (raw <= 300.0)
        & ~graded.abnormal_code.isin((3, 4, 5, 6)).to_numpy(bool)
    )
    rows = np.arange(len(raw))
    # Gaps are computed only when the exact archived rank agrees with the official binary labels.
    result = []
    for gap in (1, 2, 3):
        earlier = np.where((positions == gap) & (finish_depth == gap) & good, rows, -1)
        later = np.where(
            (positions == gap + 1) & (finish_depth == gap + 1) & good, rows, -1
        )
        if gap == 3:
            later = np.where((positions == 4) & (finish_depth == 4) & good, rows, -1)
        c1 = np.add.reduceat(earlier >= 0, panel.starts)
        c2 = np.add.reduceat(later >= 0, panel.starts)
        left = np.maximum.reduceat(earlier, panel.starts)
        right = np.maximum.reduceat(later, panel.starts)
        dif = raw[right] - raw[left]
        ok = (
            (c1 == 1)
            & (c2 == 1)
            & np.isfinite(dif)
            & (dif >= 0.0)
            & (distance[left] == distance[right])
        )
        raw_gap = np.divide(
            1000 * dif, distance[left], out=np.full(len(dif), np.nan), where=ok
        )
        result.append((left, right, raw_gap))
    packed = np.column_stack([x[2] for x in result])
    median_gap = np.ma.median(np.ma.masked_invalid(packed), axis=1).filled(np.nan)
    return official.astype(float), result, median_gap


def _variant(panel, official, descriptors, median, family, width):
    adjusted = official.copy()
    race_weight = np.ones(len(panel.sizes))
    active = np.zeros(len(panel.sizes), dtype=bool)
    bounds = (
        (0,)
        if family == "winner_only"
        else ((1, 2) if family == "top2_and_top3" else (0, 1, 2))
    )
    for slot in bounds:
        left, right, gap = descriptors[slot]
        scaled = (
            gap / np.clip(median, 0.07, 0.75) * 0.25
            if family == "field_scaled_gaps"
            else gap
        )
        amount = 0.24 * np.maximum(0.0, 1 - scaled / width)
        mask = np.isfinite(amount) & (amount > 0)
        active |= mask
        if family == "downweight_close":
            # Keep the official label and reduce loss leverage for that close race.
            race_weight[mask] = np.minimum(race_weight[mask], 1 - amount[mask])
        else:
            adjusted[left[mask], slot] -= amount[mask]
            adjusted[right[mask], slot] += amount[mask]
    c.require(
        np.isfinite(adjusted).all()
        and (adjusted >= 0).all()
        and (np.diff(adjusted, axis=1) >= -1e-12).all(),
        "V15_SOFT_FINISH_LABELS",
    )
    np.testing.assert_allclose(
        np.add.reduceat(adjusted, panel.starts, axis=0),
        np.add.reduceat(official, panel.starts, axis=0),
        atol=1e-12,
        rtol=0,
    )
    return adjusted, race_weight[panel.races], int(active.sum())


def _fit(panel, design, target, weight, penalty):
    """Fit categorical probabilities with win NLL and cumulative Brier."""
    _, official_win, official_top2, paid, qualifying, depth = panel.labels
    n = len(panel.p)
    paid_j = np.zeros(n, int)
    paid_j[qualifying] = depth
    paid_y = np.zeros(n)
    paid_y[qualifying] = paid + (
        target[qualifying, depth]
        - np.column_stack(
            (official_win, official_top2, panel.rows.top3.to_numpy(bool))
        )[qualifying, depth]
    )
    ww = weight / weight[panel.starts].sum()
    wr = weight / weight.sum()
    wp = weight[qualifying] / weight[qualifying].sum()
    scale = np.array(
        [
            -np.log(np.maximum(panel.p[official_win, 0], 1e-15)).mean(),
            np.square(panel.p[:, 1] - official_top2).mean(),
            np.square(panel.p[qualifying, depth] - paid).mean(),
            np.square(panel.p[:, 0] - official_win).mean(),
        ]
    )
    metric = np.array([0.75, 1.0, 1.0, 1.0]) / scale
    reference = np.log(np.maximum(panel.mass, 1e-16))

    def objective(theta):
        fitted = softmax(reference + design @ theta.reshape(design.shape[1], 4), axis=1)
        running = fitted.cumsum(axis=1)
        win_error = running[:, 0] - target[:, 0]
        second_error = running[:, 1] - target[:, 1]
        place_error = running[qualifying, depth] - paid_y[qualifying]
        value = (
            -metric[0]
            * (ww * target[:, 0] * np.log(np.maximum(fitted[:, 0], 1e-15))).sum()
            + metric[1] * np.dot(wr, np.square(second_error))
            + metric[2] * np.dot(wp, np.square(place_error))
            + metric[3] * np.dot(wr, np.square(win_error))
        )
        dz = np.zeros_like(fitted)
        dz[:, :2] += (2 * metric[1] * wr * second_error)[:, None]
        dz[:, 0] += 2 * metric[3] * wr * win_error
        dz[qualifying] += (2 * metric[2] * wp * place_error)[:, None] * (
            np.arange(4) <= depth[:, None]
        )
        step = fitted * (dz - (fitted * dz).sum(axis=1, keepdims=True))
        win_weight = metric[0] * ww * target[:, 0]
        step += win_weight[:, None] * fitted
        step[:, 0] -= win_weight
        return float(value + 0.5 * penalty * (theta @ theta)), (
            design.T @ step
        ).ravel() + penalty * theta

    result = minimize(
        objective, np.zeros(design.shape[1] * 4), jac=True, method="L-BFGS-B"
    )
    c.require(
        result.success and np.isfinite(result.x).all(), "V15_SOFT_FINISH_OPTIMIZE"
    )
    return result.x.reshape(design.shape[1], 4)


def _rules():
    recipes = (
        dict(family=f, threshold=w, penalty=r, mode=m, share=s)
        for f, w, r, m, s in product(
            FAMILIES, WIDTH, PENALTIES, ("direct", "incremental"), SHARES
        )
    )
    return {c.digest(rule)[:16]: rule for rule in recipes}


def _fit_suite(panel, clocks):
    features = _features(panel)
    exact, distances, median = _target(panel, clocks)
    control = {
        penalty: _fit(panel, features, exact, np.ones(len(panel.p)), penalty)
        for penalty in PENALTIES
    }
    suite = {}
    coverage = {}
    for family, width in product(FAMILIES, WIDTH):
        target, weight, count = _variant(panel, exact, distances, median, family, width)
        coverage[f"{family}:{width}"] = count
        for penalty in PENALTIES:
            fit = _fit(panel, features, target, weight, penalty)
            suite[(family, width, penalty, "direct")] = fit
            suite[(family, width, penalty, "incremental")] = fit - control[penalty]
    return suite, coverage


def _predict(panel, rules, suite):
    design = _features(panel)
    cache = {}
    for key, rule in rules.items():
        component = tuple(
            rule[tag] for tag in ("family", "threshold", "penalty", "mode")
        )
        if component not in cache:
            cache[component] = panel._balanced(design @ suite[component]) - panel.p
        output = panel.p + rule["share"] * cache[component]
        panel.check(output)
        yield key, output


def _surface(surface, data, clock, rules, store):
    archive, morning = data
    cutoff = archive.race_date.str.startswith("2022")
    train = p.Panel(archive.loc[cutoff & archive.race_date.lt(SPLIT)])
    dev = p.Panel(archive.loc[cutoff & archive.race_date.ge(SPLIT)])
    scoring_clock = clock.loc[clock.track_code.eq({"turf": 1, "dirt": 2}[surface])]
    suite, first = _fit_suite(train, scoring_clock)
    masks = np.ones(len(dev.sizes), bool)
    development = {
        key: joint._score(dev, p_, masks) for key, p_ in _predict(dev, rules, suite)
    }
    locks = {
        min(
            (key for key, r in rules.items() if (r["family"], r["mode"]) == f),
            key=lambda key: (development[key]["worst_relative"], key),
        )
        for f in product(FAMILIES, ("direct", "incremental"))
    }
    select = c.seal(
        {
            "fit": "2022 H1",
            "selection": "2022 H2",
            "locked": sorted(locks),
            "overlap_coverage": first,
            "selection_board": development,
        },
        "selection_sha",
    )
    store.write_json(f"{surface}-selection.json", select)
    report, vectors, fit_history = {}, [], {}
    for year in ROLES:
        last = "2025" if year == "morning" else str(int(year) - 1)
        training = p.Panel(archive.loc[archive.race_date.le(last + "-12-31")])
        test = p.Panel(
            morning
            if year == "morning"
            else archive.loc[archive.race_date.str.startswith(year)]
        )
        c.require(training.days.max() < test.days.min(), "V15_SOFT_FINISH_FOLD")
        if year != "morning":
            suite, coverage = _fit_suite(training, scoring_clock)
        fit_history[year] = {
            "fit_last": str(training.days.max()),
            "training_races": len(training.sizes),
            "first_eval": str(test.days.min()),
            "tested_races": len(test.sizes),
            "clock_training_coverage": coverage,
        }
        values = test.rows[[*KEYS, *LABELS, *HEADS]].assign(cohort=year)
        score = {}
        shadow = None
        if year == "morning":
            altered = p.Panel(
                morning.assign(
                    win_odds=1.02,
                    place_odds=90.1,
                    odds10_win=300.0,
                    market_rank=1,
                    place_low=43.0,
                    place_high=899.0,
                )
            )
            shadow = dict(_predict(altered, rules, suite))
        for k, q in _predict(test, rules, suite):
            if shadow is not None:
                np.testing.assert_array_equal(shadow[k], q)
            score[k] = (
                test.base,
                base.precedent.prior._vector_scores(test, q),
                test.days,
            )
            if k in locks:
                values[[f"{k}_{h}" for h in HEADS]] = q
        report[year] = score
        vectors.append(values)
        print(surface, year, len(test.sizes), flush=True)
    output = {}
    for rule in rules:
        event = {n: tbl[rule] for n, tbl in report.items()}
        periods = {**{y: (y,) for y in ROLES}, "teacher": ("2023", "2024")}
        output[rule] = {
            period: base.precedent.prior._summary(event, years)
            for period, years in periods.items()
        }
    passed = [
        k
        for k, x in output.items()
        if all(x[p]["all_three_improved"] for p in ("teacher", "morning"))
    ]
    sums = store.write_parquet(
        f"{surface}-frozen-predictions.parquet", pd.concat(vectors, ignore_index=True)
    )
    return {
        "setting_count": len(rules),
        "frozen_pass": [k for k in passed if k in locks],
        "retrospective_pass_including_frozen": passed,
        "outcomes": output,
        "frozen_settings": sorted(locks),
        "selection_sha": select["selection_sha"],
        "predictions_sha": c.file_sha(sums),
        "fit_history": fit_history,
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(n)): c.file_sha(Path(n))
        for n in (__file__, base.__file__, joint.__file__)
    }
    active, data = base.load(pins)
    clock = _clock_facts(pins)
    rules = _rules()
    reg = c.seal(
        {
            "release_sha": active["release_sha"],
            "rules": rules,
            "source_sha": pins,
            "same_day_odds_in_features": False,
            "design": "Use only v15 predicted ordinal shape at inference. In earlier-year fitting, discount near-tied "
            "official outcomes or transfer a small fraction of supervision across adjacent finishers based "
            "on verified JRDB time gaps. Preserve rank-label mass. Official paid depth used to assign paid training "
            "label and for evaluation only. Compare direct corrections and incremental corrections after subtracting "
            "hard-label control parameters.",
            "selection": "Fit first half of 2022, fix one per family and mode in second half; teacher 2023–24, later yearly "
            "diagnostics through 2026, exact v15 saved morning; no clock outcomes from evaluated races used.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)
    scores = {s: _surface(s, data[s], clock, rules, store) for s in base.SURFACES}
    return store.write_json(
        "report.json",
        c.seal(
            {
                "release_sha": active["release_sha"],
                "registration_sha": reg["registration_sha"],
                "results": scores,
                "same_day_odds_mutation_invariant": True,
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
