"""Adjust turf rank-category probabilities while preserving the whole field."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

import numpy as np
from horseracing_eval import stable_forecast as serving

from . import stable_turf_training_weights as experiment

q, c, common, lite = (
    experiment.ensemble,
    experiment.c,
    experiment.common,
    experiment.lite,
)
a, refine, rank = experiment.a, experiment.refine, experiment.rank
ANCHOR, METRICS = experiment.ANCHOR, experiment.METRICS
SIGNALS = ("temperature", "time_and_position", "pace_pressure", "workout_readiness")
COEFFICIENT = {
    "order": (1.0, 0.5, 0.125, -0.5),
    "placed": (0.3, 1.0, 0.75, -0.5),
}
GATES = (
    "all_turf",
    *experiment.BANDS,
    "full_history",
    "mixed_history",
    "large_field",
    "fast_pace",
)
SHARE = (0.125, 0.25, 0.50, 0.75)


def _grid():
    options = [
        {
            "family": "temperature",
            "value": p,
            "template": "order",
            "gate": gate,
            "share": share,
        }
        for p, gate, share in product((0.85, 0.925, 1.075, 1.15), GATES, SHARE)
    ]
    options += [
        {"family": f, "value": v, "template": name, "gate": gate, "share": share}
        for f, v, name, gate, share in product(
            SIGNALS[1:],
            (-0.10, -0.05, 0.05, 0.10),
            COEFFICIENT,
            GATES,
            SHARE,
        )
    ]
    return [{**t, "id": common.digest(t)} for t in options]


def _conditions(rows, sizes):
    starts = np.r_[0, sizes.cumsum()[:-1]]
    race = rows.race_id
    history = rows.previous_days_ago.notna().groupby(race, sort=False).transform("mean")
    early = rows.early_fast_share.astype(float)
    finite_early = early.fillna(1 / 3)
    gates = lite._masks(rows, sizes)
    coverage = history.to_numpy()[starts]
    gates.update(
        full_history=coverage >= 0.90,
        mixed_history=(coverage >= 0.30) & (coverage < 0.90),
        large_field=sizes >= 15,
        fast_pace=early.to_numpy()[starts] >= 0.40,
    )
    z = c._normal
    rest = np.log1p(rows.previous_days_ago.astype(float).clip(lower=0).fillna(0))
    signals = {
        "time_and_position": -0.55 * z(rows.form_time_gap_km_mean3, race)
        - 0.45 * z(rows.form_finish_frac_mean3, race),
        "pace_pressure": -z(rows.form_last3f_frac_mean3, race)
        * (np.asarray(finite_early) - 1 / 3).clip(-0.5, 0.5)
        * 3,
        "workout_readiness": z(rows.cyb_workout_index, race)
        * (np.asarray(rest).clip(0, 5) / 5),
    }
    return gates, signals


def _reweight(probs, sizes, *, power, signal, magnitude, profile):
    """Redistribute category probabilities with the same race and runner totals."""
    starts = np.r_[0, sizes.cumsum()[:-1]]
    plain = np.diff(
        np.column_stack([np.zeros(len(probs)), probs, np.ones(len(probs))]),
        axis=1,
    )
    result = np.empty_like(probs)
    for size in np.unique(sizes):
        keys = starts[sizes == size, None] + np.arange(size)
        categories = 3 if size == 3 else 4
        needed = np.array([1, 1, 1, size - 3], float)[:categories]
        factors = np.maximum(plain[keys, :categories], 1e-14) ** power
        if signal is not None:
            factors *= np.exp(
                magnitude * signal[keys, None] * profile[None, None, :categories]
            )
        for _ in range(200):
            factors /= factors.sum(axis=2, keepdims=True)
            factors *= needed[None, None, :] / factors.sum(axis=1, keepdims=True)
            if np.max(np.abs(factors.sum(axis=2) - 1)) < 1e-12:
                break
        c.REQUIRE(
            np.max(np.abs(factors.sum(axis=2) - 1)) < 1e-10,
            "TURF_RANK_MASS_DID_NOT_CONVERGE",
        )
        result[keys] = np.cumsum(factors, axis=2)[:, :, :3].clip(0, 1)
    return result


def _evaluate(rows, p, candidates, store, stamp):
    labels = refine.prev._fast_layout(rows)
    sizes = labels[0]
    gates, signals = _conditions(rows, sizes)
    reference = q._metrics(p, labels)
    base = a._summarize(reference)
    days = rows.race_date.to_numpy()[np.r_[0, sizes.cumsum()[:-1]]]
    adjusted, board = {}, []
    for t in candidates:
        key = t["family"], t["value"], t["template"]
        if key not in adjusted:
            power, strength = (
                (t["value"], 0.0) if t["family"] == "temperature" else (1.0, t["value"])
            )
            adjusted[key] = _reweight(
                p,
                sizes,
                power=power,
                signal=signals.get(t["family"]),
                magnitude=strength,
                profile=np.asarray(COEFFICIENT[t["template"]]),
            )
        gate = gates[t["gate"]]
        mask = np.repeat(gate, sizes)
        values = p.copy()
        values[mask] += t["share"] * (adjusted[key][mask] - p[mask])
        q._probability_contract(values, sizes)
        got = q._metrics(values, labels)
        score = a._summarize(got)
        item = {
            **t,
            "affected_races": int(gate.sum()),
            "affected_days": len(set(days[gate])),
            "delta": {k: score[k] - base[k] for k in METRICS},
            "metrics": score,
            "forecast_sha": c._hash(values),
        }
        if stamp != "2024":
            item["paired_day95"] = q._day_interval(got, reference, days)
            path = store.write_parquet(
                f"{stamp}/predictions/{t['id']}.parquet",
                rows[c.KEYS].assign(
                    **dict(zip(rank.PREDICTIONS, values.T, strict=True))
                ),
            )
            item["file_sha"] = common.file_sha(path)
        board.append(item)
    return {"races": len(sizes), "baseline": base, "trials": board}


def _select(board, candidates):
    index = {t["id"]: t for t in candidates}
    eligible = [
        t
        for t in board["trials"]
        if t["affected_races"] >= 100 and t["affected_days"] >= 20
    ]

    def best(t):
        return max(t["delta"][m] / board["baseline"][m] for m in METRICS), t["id"]

    choices = {}
    for family in SIGNALS:
        choices[family] = min((t for t in eligible if t["family"] == family), key=best)[
            "id"
        ]
    for gate in ("all_turf", *experiment.BANDS):
        choices[gate] = min((t for t in eligible if t["gate"] == gate), key=best)["id"]
    return common.seal(
        {
            "choices": choices,
            "trials": [index[i] for i in dict.fromkeys(choices.values())],
        },
        "selection_sha",
    )


def run(output):
    store = experiment.ArtifactStore(output.resolve())
    axes, spec, release_path, base, refs, snapshots, selection, proof = (
        q._load_history()
    )
    active = serving.distance_activation(q.ROOT, now=datetime.now(UTC))
    surface = c._sealed(serving.surface_release_path(q.ROOT), "release_sha")
    turf = c._sealed(serving.turf_release_path(q.ROOT), "release_sha")
    c.REQUIRE(
        active
        and active["surface_release_sha"] == surface["release_sha"]
        and surface["turf_release_sha"] == turf["release_sha"]
        and base["release_sha"] == turf["base_release_sha"]
        and turf["recipe"] == ANCHOR
        and turf["weight"] == 0.40,
        "TURF_RANK_MASS_ANCHOR_CHANGED",
    )
    original = next(t for t in selection["candidates"] if t["id"] == ANCHOR)
    grid = _grid()
    for file in (Path(__file__), c.MORNING, c.REPLAY, c.RESULT_EVIDENCE):
        refs[str(file)] = common.file_sha(file)
    registration = common.seal(
        {
            "anchor": ANCHOR,
            "release_sha": active["release_sha"],
            "source_pins": refs,
            "candidates": grid,
            "method": "Preserve per-runner and whole-field masses for win, second, third and other. Fixed changes to selected categories on approved morning JRDB inputs. Never use actual JRA market prices.",
            "selection": "Minimize worst relative loss in 2024 only. Later periods and saved morning were used in past studies.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    results, candidates = {}, grid
    years = axes.race_date.str[:4].astype(int)
    for year in (2024, 2025, 2026):
        train = axes.loc[years.between(2016, year - 2)].reset_index(drop=True)
        rows = axes.loc[years.eq(year)].reset_index(drop=True)
        sizes = refine.prev._fast_layout(rows)[0]
        base, scores = snapshots[year]
        projections = q._trained(
            year,
            train,
            rows,
            spec,
            [original],
            base,
            scores,
            sizes,
            lite._masks(rows, sizes),
            1,
            proof,
        )
        rows, projections = experiment._slice(rows, projections)
        stamp = str(year)
        result = _evaluate(rows, projections[ANCHOR], candidates, store, stamp)
        store.write_json(f"{stamp}/results.json", result)
        results[stamp] = result
        if year == 2024:
            locked = _select(result, grid)
            store.write_json("selection.json", locked)
            candidates = locked["trials"]
        print(year, len(result["trials"]), flush=True)
    rows, predictions, morning_source = q._morning(release_path, [original], proof)
    rows, predictions = experiment._slice(rows, predictions)
    observed = _evaluate(rows, predictions[ANCHOR], candidates, store, "saved_morning")
    store.write_json("saved_morning/results.json", observed)
    groups = (results["2025"], results["2026"], observed)
    passed = set.intersection(
        *[
            {t["id"] for t in v["trials"] if max(t["delta"].values()) < 0}
            for v in groups
        ]
    )
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "selection_sha": locked["selection_sha"],
                "candidate_count": len(grid),
                "distinct_development_forecasts": len(
                    {t["forecast_sha"] for t in results["2024"]["trials"]}
                ),
                "replays": {k: results[k] for k in ("2025", "2026")},
                "saved_morning": observed,
                "morning_evidence": morning_source,
                "all_three_all_cohorts": sorted(passed),
                "fresh_future_holdout": False,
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    print(run(p.parse_args().output), flush=True)
