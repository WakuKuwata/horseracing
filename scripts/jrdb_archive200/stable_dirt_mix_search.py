"""Evaluate race-wise weights for the unchanged deployed dirt specialist."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_probability_search as dirt
from . import stable_dirt_release as release

c, m, s = dirt.c, dirt.a, dirt.s
common = dirt.common
VK = "jrdb-stable-pl-600-pace-workout-turf40-dirt25-v4"
PREDICTIONS = dirt.rank.PREDICTIONS
METRICS = dirt.METRICS
WEIGHTS = (0.125, 0.25, 0.375, 0.5)
FAMILIES = ("distance", "field_size", "dirt_experience", "disagreement")


def _read(path, digest, refs, columns=None):
    c.REQUIRE(common.file_sha(path) == digest, f"DIRT_MIX_SOURCE_CHANGED {path}")
    refs[str(path)] = digest
    return pd.read_parquet(path, columns=columns)


def _aligned(rows, frame):
    c.REQUIRE(
        list(rows[c.KEYS].itertuples(index=False, name=None))
        == list(frame[c.KEYS].itertuples(index=False, name=None)),
        "DIRT_MIX_RACE_KEYS_DIFFER",
    )
    return frame[PREDICTIONS].to_numpy()


def _historical(refs, study, reference, board, *, fit_development):
    rows, numeric, spec, baseline, _, data_refs = dirt.distance._input()
    refs.update(data_refs)
    by_year = rows.race_date.str[:4].astype(int)
    dirt_rows = rows.track_code.eq(2)
    if fit_development:
        train = rows.loc[dirt_rows & by_year.between(2016, 2022)].reset_index(drop=True)
        test = rows.loc[dirt_rows & by_year.eq(2024)].reset_index(drop=True)
        dirt._job_state(train, test, {}, numeric, spec["categorical"])
        raw, train_races = dirt._fit(("all_dirt", "existing", "joint"), None)
        dirt.STATE.clear()
        sizes = dirt.refine.prev._fast_layout(test)[0]
        all_dirt = dirt_rows[by_year.eq(2024)].to_numpy()
        base, stages = baseline[2024]
        base = base[all_dirt]
        specialist = s._compose(
            "joint",
            raw + dirt.refine._offset(test),
            tuple(p[all_dirt] for p in stages),
            sizes,
        )
        recent = 0.75 * base + 0.25 * specialist
        c.REQUIRE(
            board["training_races"]["all_dirt/existing/joint"] == train_races,
            "DIRT_MIX_DEVELOPMENT_TRAINING_CHANGED",
        )
        yield "2024", test, base, recent, board["controls"]
    for year in (2025, 2026):
        stamp = str(year)
        subset = dirt_rows[by_year.eq(year)].to_numpy()
        rows_year = rows.loc[dirt_rows & by_year.eq(year)].reset_index(drop=True)
        base = baseline[year][0][subset]
        prior_file = f"{year}/predictions/{release.RECIPE}.parquet"
        prior = _read(
            release.SPECIALISTS / prior_file, reference["outputs"][prior_file], refs
        )
        c.REQUIRE(not prior.duplicated(c.KEYS).any(), "DIRT_MIX_PRIOR_KEY_DUPLICATED")
        prior = prior.loc[prior.race_id.isin(rows_year.race_id)].reset_index(drop=True)
        v4 = _aligned(rows_year, prior)
        if year == 2026:
            for name, expected in (("production", base), ("previous_dirt", v4)):
                name = f"2026/predictions/{name}.parquet"
                frozen = _read(
                    release.EVIDENCE / name, study["output_pins"][name], refs
                )
                c.REQUIRE(
                    np.allclose(
                        _aligned(rows_year, frozen), expected, rtol=0, atol=1e-12
                    ),
                    "DIRT_MIX_HISTORIC_ANCHOR_DIFFERS",
                )
        yield stamp, rows_year, base, v4, study["replays"][stamp]["controls"]


def _morning(refs, study):
    released = c.serving.refined_release_path(release.ROOT)
    rows, _, _, bounds, _ = c.observed_inputs(released, refs)
    cohort = study["morning"]["cohort"]
    horse_predictions = "morning/predictions.parquet"
    saved = _read(
        release.EVIDENCE / horse_predictions,
        study["output_pins"][horse_predictions],
        refs,
    )
    dates = saved[c.KEYS[:2]].drop_duplicates()
    c.REQUIRE(
        len(dates) == 49
        and set(dates.itertuples(index=False, name=None))
        == {(item["day"], item["race_id"]) for item in cohort["settled_dirt"]},
        "DIRT_MIX_MORNING_COHORT_CHANGED",
    )
    c.REQUIRE(
        all(
            bounds[item["day"], item["race_id"]][3] == item["settlement_sha256"]
            for item in cohort["settled_dirt"]
        ),
        "DIRT_MIX_MORNING_SETTLEMENT_CHANGED",
    )
    rows = rows.loc[rows.race_id.isin(saved.race_id)].reset_index(drop=True)
    production = [
        _aligned(
            rows,
            saved.rename(columns={f"{name}_{p}": p for p in PREDICTIONS}),
        )
        for name in ("production", "previous_dirt")
    ]
    return "morning", rows, *production, study["morning"]["controls"]


def _conditions(rows, base, v4, sizes):
    start = np.r_[0, sizes.cumsum()[:-1]]
    distances = dirt._fields(rows, sizes)
    inexperienced = rows.form_surface_starts.fillna(0).le(2).to_numpy()
    specialist_gap = np.add.reduceat(np.abs(v4[:, 0] - base[:, 0]), start) * 2
    return {
        "distance": np.select(
            [distances["short"], distances["middle"]], [0, 1], default=2
        ),
        "field_size": (sizes >= 12).astype(int),
        "dirt_experience": (np.add.reduceat(inexperienced, start) * 2 >= sizes).astype(
            int
        ),
        "disagreement": (specialist_gap >= 0.08).astype(int),
    }


def _rules():
    uniform = [{"family": "uniform", "weights": [w]} for w in (0, *WEIGHTS)]
    races = [
        {"family": family, "weights": list(values)}
        for family in FAMILIES
        for values in product(WEIGHTS, repeat=3 if family == "distance" else 2)
        if len(set(values)) > 1
    ]
    return [{**rule, "id": common.digest(rule)} for rule in uniform + races]


def _predictions(rules, conditions, base, v4, sizes):
    for rule in rules:
        family, weights = rule["family"], np.array(rule["weights"])
        weight = (
            np.full(len(sizes), weights[0])
            if family == "uniform"
            else weights[conditions[family]]
        )
        weight = np.repeat(weight, sizes)[:, None]
        values = v4 + (v4 - base) * (weight * 4 - 1)
        yield rule, values, weight


def _compare(item, rules, replay, store):
    name, rows, base, v4, prior = item
    labels = dirt.refine.prev._fast_layout(rows)
    sizes = labels[0]
    days = rows.race_date.to_numpy()[np.r_[0, sizes.cumsum()[:-1]]]
    conditions = _conditions(rows, base, v4, sizes)
    gates = dirt._fields(rows, sizes)
    all_dirt = gates["all_dirt"]
    anchor = m._events(rows, v4, labels)
    unfitted_base = m._events(rows, base, labels)
    anchors = {
        "v4": dirt._summaries(anchor, gates),
        "pre_dirt_base": dirt._summaries(unfitted_base, gates),
    }
    for current, saved in (("v4", "previous_dirt"), ("pre_dirt_base", "production")):
        for band, scores in anchors[current].items():
            c.REQUIRE(
                all(
                    abs(scores[key] - prior[saved][band][key]) <= 1e-12
                    for key in METRICS
                )
                and scores["races"] == prior[saved][band]["races"],
                "DIRT_MIX_FROZEN_METRIC_DIFFERS",
            )
    board, output = [], {}
    for rule, values, weight in _predictions(rules, conditions, base, v4, sizes):
        c.REQUIRE(
            np.isfinite(values).all()
            and values.min() >= -1e-12
            and values.max() <= 1 + 1e-12
            and np.all(np.diff(values, axis=1) >= -1e-12)
            and np.allclose(
                np.add.reduceat(values, np.r_[0, sizes.cumsum()[:-1]], axis=0),
                [1, 2, 3],
                rtol=0,
                atol=1e-10,
            ),
            "DIRT_MIX_PROBABILITIES_INVALID",
        )
        events = m._events(rows, values, labels)
        summary = dirt._summaries(events, gates)
        scores = summary["all_dirt"]
        delta = {
            metric: scores[metric] - anchors["v4"]["all_dirt"][metric]
            for metric in METRICS
        }
        result = {
            **rule,
            "metrics": scores,
            "by_band": summary,
            "delta_v4": delta,
            "worst_relative_delta_v4": max(
                delta[key] / anchors["v4"]["all_dirt"][key] for key in METRICS
            ),
            "races_changed": int(
                np.count_nonzero(weight[np.r_[0, sizes.cumsum()[:-1]], 0] != 0.25)
            ),
            "prediction_values_sha256": c._hash(values),
        }
        if replay:
            result["paired_day95_v4"] = dirt._paired(events, anchor, all_dirt, days)
            result["paired_day95_v4_by_band"] = {
                k: dirt._paired(events, anchor, mask, days)
                for k, mask in gates.items()
                if k != "all_dirt" and mask.any()
            }
            for index, key in enumerate(PREDICTIONS):
                output[f"{rule['id']}_{key}"] = values[:, index]
        board.append(result)
    if replay:
        for j, key in enumerate(PREDICTIONS):
            output[f"v4_{key}"] = v4[:, j]
        store.write_parquet(
            f"{name}/predictions.parquet", rows[c.KEYS].assign(**output)
        )
    print("completed", name, len(sizes), "races", len(board), "rules", flush=True)
    return {
        "races": len(sizes),
        "days": len(set(days)),
        "anchors": anchors,
        "rules": board,
    }


def run(output):
    store = ArtifactStore(output.resolve())
    study_path = release.EVIDENCE / "report.json"
    previous_path = release.SPECIALISTS / "report.json"
    active_path = c.serving.surface_release_path(release.ROOT)
    study = c._sealed(study_path, "report_sha")
    previous = c._sealed(previous_path, "report_sha")
    active = c._sealed(active_path, "release_sha")
    activation = c.serving.surface_activation(release.ROOT, now=datetime.now(UTC))
    c.REQUIRE(
        activation["model_version"] == active["model"] == VK
        and activation["release_sha"] == active["release_sha"]
        and active["recipe"]
        == previous["selections"]["dirt_winner_nll"]
        == release.RECIPE
        and active["dirt_weight"] == 0.25
        and active["study_sha"] == study["report_sha"],
        "DIRT_MIX_V4_RELEASE_NOT_ACTIVE",
    )
    dev_path = release.EVIDENCE / "2024/results.json"
    c.REQUIRE(
        common.file_sha(dev_path) == study["output_pins"]["2024/results.json"],
        "DIRT_MIX_PRIOR_DEVELOPMENT_CHANGED",
    )
    previous_2024 = c._sealed(dev_path, "results_sha")
    refs = {
        str(p): common.file_sha(p)
        for p in (study_path, previous_path, active_path, dev_path, Path(__file__))
    }
    grid = _rules()
    protocol = {
        "scope": "dirt only",
        "market": "No same-race JRA win or place quotes in probabilities or gates.",
        "anchor": VK,
        "anchor_sha": active["release_sha"],
        "fit_count": 1,
        "fit": "2024 development anchor reproduction through 2022, one thread. 2025/2026/morning use frozen predictions.",
        "selection": "2024 only. Include the incumbent as a valid choice. Minimize the largest relative difference among winner NLL, top-2 and place Brier.",
        "gates": {
            "distance": ["<=1400", "1401–1800", ">1800"],
            "field_size": ["<12 runners", ">=12 runners"],
            "dirt_experience": [
                "< half of field with no more than two prior dirt starts",
                ">= half",
            ],
            "disagreement": ["win-probability total variation <0.08", ">=0.08"],
        },
        "rules": grid,
    }
    store.write_json("registration.json", common.seal(protocol, "registration_sha"))
    report_path = store.root / "2024/results.json"
    fit_development = not report_path.exists()
    history = _historical(
        refs, study, previous, previous_2024, fit_development=fit_development
    )
    if fit_development:
        development = _compare(next(history), grid, False, store)
        store.write_json("2024/results.json", development)
    else:
        frozen = c._sealed(store.root / "selection.json", "selection_sha")
        c.REQUIRE(
            common.file_sha(report_path) == frozen["2024_results_sha"],
            "DIRT_MIX_SAVED_DEVELOPMENT_CHANGED",
        )
        development = common.read(report_path)

    def score(rule):
        return (rule["worst_relative_delta_v4"], rule["races_changed"], rule["id"])

    picks = {
        family: min(
            [
                r
                for r in development["rules"]
                if r["family"] == family or r["races_changed"] == 0
            ],
            key=score,
        )["id"]
        for family in ("uniform", *FAMILIES)
    }
    selected = min(development["rules"], key=score)["id"]
    finalists = [rule for rule in grid if rule["id"] in {*picks.values(), selected}]
    store.write_json(
        "selection.json",
        common.seal(
            {
                "2024_results_sha": common.file_sha(report_path),
                "selected": selected,
                "picks": picks,
            },
            "selection_sha",
        ),
    )
    histories = {item[0]: _compare(item, finalists, True, store) for item in history}
    histories["morning"] = _compare(_morning(refs, study), finalists, True, store)
    return store.write_json(
        "report.json",
        common.seal(
            {
                **protocol,
                "selected": selected,
                "picks": picks,
                "development_distinct_predictions": len(
                    {rule["prediction_values_sha256"] for rule in development["rules"]}
                ),
                "evidence": histories,
                "fresh_future_holdout": False,
                "source_pins": refs,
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
    parser.add_argument("--output", required=True, type=Path)
    print(run(parser.parse_args().output))
