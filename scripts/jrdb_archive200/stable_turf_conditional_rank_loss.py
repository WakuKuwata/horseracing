"""Test turf specialist losses whose rank weights depend on pre-race field context."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np

from . import stable_turf_prior_season_blend as previous

w, q, c, common = previous.w, previous.q, previous.c, previous.common
prior = previous.previous
REFERENCE = previous.SOURCE
CONDITIONS = {
    "thin_form": 0.35,
    "surface_change": 0.10,
    "long_rest": 0.25,
    "debut": 0.5,
}
TILT = (0.12, -0.04, -0.08)
METRICS = previous.METRICS


def _book():
    proposals = []
    for signal, direction in product(CONDITIONS, (-1, 1)):
        for scope, trees, share in product(
            (*previous.GATES, signal), (35, 50, 70), (0.125, 0.25, 0.5)
        ):
            trial = {
                "signal": signal,
                "direction": direction,
                "scope": scope,
                "trees": trees,
                "share": share,
            }
            proposals.append({**trial, "id": common.digest(trial)})
    return proposals


def _conditions(rows, sizes):
    first = np.r_[0, sizes.cumsum()[:-1]]
    days = rows.previous_days_ago.astype(float)
    last_surface = rows.form_last_same_surface.astype(float)
    observed_change = days.notna() & last_surface.eq(0)
    flags = {
        "thin_form": rows.form_finish_frac_mean3.isna(),
        "surface_change": observed_change,
        "long_rest": days.ge(84),
        "debut": rows.joken_code.astype("string").eq("A1").fillna(False),
    }
    return {
        name: np.add.reduceat(values.to_numpy(dtype=float), first) / sizes
        for name, values in flags.items()
    }


def _rounds(trials):
    required = {}
    for row in trials:
        required.setdefault((row["signal"], row["direction"]), set()).add(row["trees"])
    return required


def _name(signal, direction):
    return f"{signal}-{direction:+d}"


def _fit(train, test, native, snapshot, year, required, folder):
    end = min(date(year - 1, 12, 31), snapshot - timedelta(days=8))
    train = train.loc[
        train.track_code.eq(1) & train.race_date.le(end.isoformat())
    ].reset_index(drop=True)
    c.REQUIRE(
        train.race_date.max().startswith(str(year - 1))
        and (snapshot - date.fromisoformat(train.race_date.max())).days >= 8,
        "TURF_CONDITIONAL_LOSS_TRAINING_DATE",
    )
    cat, num = native["categorical"], native["numeric"]
    vocab, known = w.a.category_maps(train, cat)
    spec = {
        "numeric": num,
        "categorical": cat,
        "cat_maps": vocab,
        "observed_categories": known,
        "reference_offset": 0.65,
        "temperatures": w.lite.s.TEMPERATURES,
    }
    ranks, sizes, start, stages = w.rank._stage_layout(train)
    dataset = lgb.Dataset(
        np.asfortranarray(w.a.design_matrix(train, spec)),
        label=ranks,
        init_score=w.refine._offset(train),
        feature_name=num + cat,
        categorical_feature=cat,
    )
    signals = _conditions(train, sizes)
    leaves, minimum, penalty = w.lite.PROFILES["compact"]
    predictions, evidence = {}, {}
    for (signal, direction), rounds in required.items():
        weights = np.array([0.25, 0.30, 0.45]) + direction * signals[signal][
            :, None
        ] * np.asarray(TILT)
        c.REQUIRE(
            (weights > 0).all() and np.allclose(weights.sum(axis=1), 1),
            "TURF_CONDITIONAL_LOSS_WEIGHT_INVALID",
        )
        per_runner = np.repeat(weights, sizes, axis=0)

        def objective(scores, data, coefficients=per_runner):
            c.REQUIRE(
                np.array_equal(data.get_label(), ranks),
                "TURF_CONDITIONAL_LOSS_LABEL_ORDER",
            )
            grad, hess = np.zeros_like(scores), np.zeros_like(scores)
            for (at_risk, hit), weight, temp in zip(
                stages, coefficients.T, spec["temperatures"], strict=True
            ):
                probability = w.rank._stage_prob(scores / temp, at_risk, sizes, start)
                grad += (weight / temp) * (probability - hit)
                hess += (weight / temp**2) * probability * (1 - probability)
            return grad, np.maximum(hess, w.rank.race.PROFILE["hessian_floor"])

        model = lgb.train(
            {
                **w.rank.PARAMS,
                "objective": objective,
                "learning_rate": 0.08,
                "num_leaves": leaves,
                "min_data_in_leaf": minimum,
                "lambda_l2": penalty,
            },
            dataset,
            num_boost_round=max(rounds),
        )
        name = _name(signal, direction)
        evidence[name] = {
            "races": len(sizes),
            "last_day": train.race_date.max(),
            "mean_condition": float(signals[signal].mean()),
        }
        if folder is not None:
            store = w.ArtifactStore(folder / name)
            store.write_bytes("model.txt", model.model_to_string().encode())
            store.write_json(
                "inputs.json",
                {**spec, "trained_rounds": sorted(rounds), "training": evidence[name]},
            )
        predictions[signal, direction] = w._project(test, spec, model, rounds)
        print(year, name, len(sizes), max(rounds), flush=True)
    return predictions, evidence


def _evaluate(rows, control, predictions, trials, reference, store=None):
    labels = w.refine.prev._fast_layout(rows)
    sizes = labels[0]
    first = np.r_[0, sizes.cumsum()[:-1]]
    days = rows.race_date.to_numpy()[first]
    gates = w.lite._masks(rows, sizes)
    gates.update(
        {
            name: values >= CONDITIONS[name]
            for name, values in _conditions(rows, sizes).items()
        }
    )
    p = control[w.ANCHOR]
    reference_events = q._metrics(p, labels)
    baseline = w.a._summarize(reference_events)
    c.REQUIRE(
        reference["baseline"] == baseline and reference["races"] == len(sizes),
        "TURF_CONDITIONAL_LOSS_COHORT_CHANGED",
    )
    original = next(
        t["delta"]
        for t in reference["trials"]
        if t["models"] == ["full_100"]
        and t["gate"] == "all_turf"
        and t["trees"] == 50
        and t["replace"] == 0.25
    )
    board = []
    for t in trials:
        gate = gates[t["scope"]]
        mask = np.repeat(gate, sizes)
        alternative = (
            0.6 * control["production"][mask]
            + 0.4 * predictions[t["signal"], t["direction"]][t["trees"]][mask]
        )
        forecast = p.copy()
        forecast[mask] += t["share"] * (alternative - p[mask])
        q._probability_contract(forecast, sizes)
        events = q._metrics(forecast, labels)
        scores = w.a._summarize(events)
        delta = {m: scores[m] - baseline[m] for m in METRICS}
        item = {
            **t,
            "races_applied": int(gate.sum()),
            "days_applied": len(set(days[gate])),
            "delta_v5": delta,
            "delta_prior_season": {m: delta[m] - original[m] for m in METRICS},
            "prediction_sha": c._hash(forecast),
        }
        if store is not None:
            item["day95"] = q._day_interval(events, reference_events, days)
            store.write_parquet(
                f"predictions/{t['id']}.parquet",
                rows[c.KEYS].assign(
                    **dict(zip(w.rank.PREDICTIONS, forecast.T, strict=True))
                ),
            )
        board.append(item)
    return {
        "races": len(sizes),
        "days": len(set(days)),
        "baseline": baseline,
        "trials": board,
    }


def _select(grid, results):
    lookup = {t["id"]: t for t in grid}
    boards = [{x["id"]: x for x in result["trials"]} for result in results]
    eligible = [
        key
        for key in lookup
        if all(
            b[key]["races_applied"] >= 60 and b[key]["days_applied"] >= 20
            for b in boards
        )
    ]

    def score(key, comparator):
        return max(
            b[key][comparator][m] / result["baseline"][m]
            for b, result in zip(boards, results, strict=True)
            for m in METRICS
        ), key

    picks = {}
    for name in (*CONDITIONS, *previous.GATES):
        group = [
            key
            for key in eligible
            if (lookup[key]["signal"] if name in CONDITIONS else lookup[key]["scope"])
            == name
        ]
        if group:
            picks[name] = min(group, key=lambda key: score(key, "delta_v5"))
    picks["prior_season_comparison"] = min(
        eligible, key=lambda key: score(key, "delta_prior_season")
    )
    return common.seal(
        {"picks": picks, "trials": [lookup[i] for i in dict.fromkeys(picks.values())]},
        "selection_sha",
    )


def run(output):
    store = w.ArtifactStore(output.resolve())
    reference = c._sealed(REFERENCE / "report.json", "report_sha")
    protocol = c._sealed(REFERENCE / "registration.json", "registration_sha")
    data, native, base_path, release, refs, snapshots, choices, evidence = (
        q._load_history()
    )
    active = previous.serving.distance_activation(q.ROOT, now=datetime.now(UTC))
    c.REQUIRE(
        active["release_sha"] == protocol["release_sha"]
        and reference["registration_sha"] == protocol["registration_sha"],
        "TURF_CONDITIONAL_LOSS_BASELINE_CHANGED",
    )
    archive = c._sealed(previous.audit.LONG / "report.json", "report_sha")
    early = previous.audit._probabilities(base_path, release, archive, refs)[2023]
    baseline = next(t for t in choices["candidates"] if t["id"] == w.ANCHOR)
    for p in (
        Path(__file__),
        Path(prior.__file__),
        REFERENCE / "report.json",
        c.MORNING,
        c.REPLAY,
        c.RESULT_EVIDENCE,
    ):
        refs[str(p)] = common.file_sha(p)
    grid = _book()
    registration = common.seal(
        {
            "source_pins": refs,
            "trials": grid,
            "signals_and_gate_thresholds": CONDITIONS,
            "stage_tilt": TILT,
            "method": "Apply one conditional stage weight per full race to both gradient and Hessian. Use observed JRDB history without current-race JRA odds. Refit to the prior season with the existing eight-day boundary and freeze on 2023/2024.",
            "prior_exposure": "All scored cohorts were used in previous research.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    years = data.race_date.str[:4].astype(int)
    boards, trials, training = {}, grid, {}
    model_folder = store.root / "2026/models"
    for year in (2023, 2024, 2025, 2026):
        stamp = str(year)
        rows = data.loc[years.eq(year)].reset_index(drop=True)
        snapshot = date.fromisoformat(rows.race_date.min())
        older = data.loc[years.between(2016, year - 2)].reset_index(drop=True)
        control = prior._anchor_for(
            year, older, rows, native, early, snapshots, baseline, evidence
        )
        rows, control = w._slice(rows, control)
        eligible = data.loc[years.between(2016, year - 1)].reset_index(drop=True)
        projected, training[stamp] = _fit(
            eligible,
            rows,
            native,
            snapshot,
            year,
            _rounds(trials),
            model_folder if year == 2026 else None,
        )
        path = f"{stamp}/results.json"
        c.REQUIRE(
            common.file_sha(REFERENCE / path) == reference["outputs"][path],
            "TURF_CONDITIONAL_LOSS_PRIOR_CHANGED",
        )
        scored = _evaluate(
            rows,
            control,
            projected,
            trials,
            common.read(REFERENCE / path),
            w.ArtifactStore(store.root / stamp) if year >= 2025 else None,
        )
        boards[stamp] = scored
        store.write_json(path, scored)
        print(stamp, len(trials), scored["races"], flush=True)
        if year == 2024:
            selection = _select(grid, [boards[y] for y in ("2023", "2024")])
            store.write_json("selection.json", selection)
            trials = selection["trials"]
    rows, control, sources = q._morning(base_path, [baseline], evidence)
    rows, control = w._slice(rows, control)
    projected = {}
    for key, rounds in _rounds(trials).items():
        folder = model_folder / _name(*key)
        projected[key] = w._project(
            rows,
            common.read(folder / "inputs.json"),
            lgb.Booster(model_file=str(folder / "model.txt")),
            rounds,
        )
    boards["morning"] = _evaluate(
        rows,
        control,
        projected,
        trials,
        reference["saved_morning"],
        w.ArtifactStore(store.root / "morning"),
    )
    store.write_json("morning/results.json", boards["morning"])
    periods = ("2025", "2026", "morning")
    passes = {
        comparison: {
            period: sorted(
                t["id"]
                for t in boards[period]["trials"]
                if max(t[comparison].values()) < 0
            )
            for period in periods
        }
        for comparison in ("delta_v5", "delta_prior_season")
    }
    return store.write_json(
        "report.json",
        common.seal(
            {
                "candidate_count": len(grid),
                "distinct_development": {
                    year: len({r["prediction_sha"] for r in boards[year]["trials"]})
                    for year in ("2023", "2024")
                },
                "registration_sha": registration["registration_sha"],
                "selection_sha": selection["selection_sha"],
                "training": training,
                "evidence": {k: boards[k] for k in periods},
                "morning_sources": sources,
                "passes": passes,
                "passes_all": {
                    comparison: sorted(
                        set.intersection(*(set(ids) for ids in by_period.values()))
                    )
                    for comparison, by_period in passes.items()
                },
                "forward_holdout": False,
                "outputs": {
                    str(f.relative_to(store.root)): common.file_sha(f)
                    for f in store.root.rglob("*")
                    if f.is_file()
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
