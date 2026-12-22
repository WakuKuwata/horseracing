"""Compare averaging turf scores before rank decoding with averaging final probabilities."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from itertools import combinations, product
from pathlib import Path

import lightgbm as lgb
import numpy as np

from . import stable_turf_prior_season_blend as previous

w, q, c, common = previous.w, previous.q, previous.c, previous.common
prior, source = previous.previous, previous.SOURCE
PROBABILITY_STUDY = source.with_name("stable-turf-prior-season-blend-20261201-v1")
PROFILES = {
    "same_share": (0.50, 0.50, 0.50),
    "first_to_second_head": (0.25, 0.50, 0.75),
    "last_to_second_head": (0.75, 0.50, 0.25),
    "change_second_and_third": (0.50, 0.25, 0.75),
    "reverse_second_and_third": (0.50, 0.75, 0.25),
}
METRICS = previous.METRICS


def _book(heads):
    grid = []
    for pair, profile, scope, share in product(
        combinations(sorted(heads), 2), PROFILES, previous.GATES, (0.125, 0.25)
    ):
        row = {
            "pair": pair,
            "profile": profile,
            "scope": scope,
            "specialist_share": share,
        }
        grid.append({**row, "id": common.digest(row)})
    return grid


def _rounds(trials):
    required = {}
    for trial in trials:
        for key, trees in trial["pair"]:
            required.setdefault(key, set()).add(trees)
    return required


def _scores(rows, folder, required):
    result = {}
    for key, rounds in required.items():
        model_folder = folder / key
        spec = common.read(model_folder / "inputs.json")
        model = lgb.Booster(model_file=str(model_folder / "model.txt"))
        c.REQUIRE(
            rounds <= set(spec["rounds"])
            and model.feature_name() == spec["numeric"] + spec["categorical"]
            and tuple(spec["temperatures"]) == tuple(w.lite.s.TEMPERATURES)
            and spec["reference_offset"] == 0.65,
            "TURF_STAGE_SCORE_MODEL_CHANGED",
        )
        matrix = w.a.design_matrix(rows, spec)
        offset = w.refine._offset(rows)
        for n in sorted(rounds):
            score = (
                model.predict(matrix, raw_score=True, num_threads=1, num_iteration=n)
                + offset
            )
            result[key, n] = tuple(score / temp for temp in spec["temperatures"])
    return result


def _evaluate(rows, control, stages, trials, previous_board, lead, out=None):
    labels = w.refine.prev._fast_layout(rows)
    sizes = labels[0]
    days = rows.race_date.to_numpy()[np.r_[0, sizes.cumsum()[:-1]]]
    gates = {k: np.repeat(v, sizes) for k, v in w.lite._masks(rows, sizes).items()}
    baseline = control[w.ANCHOR]
    base_event = q._metrics(baseline, labels)
    base_loss = w.a._summarize(base_event)
    c.REQUIRE(
        base_loss == previous_board["baseline"]
        and len(sizes) == previous_board["races"],
        "TURF_STAGE_SCORE_COHORT_CHANGED",
    )
    previous_lead = next(
        t["delta"] for t in previous_board["trials"] if t["id"] == lead
    )
    models = {head: c._marginals(z, sizes, (1, 1, 1)) for head, z in stages.items()}
    pairs, means = {}, {}
    output = []
    for trial in trials:
        idx = trial["pair"]
        left, right = idx
        key = idx, trial["profile"]
        if key not in pairs:
            z = tuple(
                (1 - mix) * f + mix * g
                for mix, f, g in zip(
                    PROFILES[trial["profile"]], stages[left], stages[right], strict=True
                )
            )
            pairs[key] = c._marginals(z, sizes, (1, 1, 1))
        if idx not in means:
            means[idx] = (models[left] + models[right]) / 2
        active = gates[trial["scope"]]
        scale = trial["specialist_share"]
        target = 0.6 * control["production"][active] - baseline[active]
        pred, average = baseline.copy(), baseline.copy()
        pred[active] += scale * (target + 0.4 * pairs[key][active])
        average[active] += scale * (target + 0.4 * means[idx][active])
        q._probability_contract(pred, sizes)
        events = q._metrics(pred, labels)
        losses = w.a._summarize(events)
        arithmetic = w.a._summarize(q._metrics(average, labels))
        delta = {m: losses[m] - base_loss[m] for m in METRICS}
        record = {
            **trial,
            "delta_v5": delta,
            "delta_arithmetic_same_pair": {
                m: losses[m] - arithmetic[m] for m in METRICS
            },
            "delta_previous_best": {m: delta[m] - previous_lead[m] for m in METRICS},
            "prediction_sha": c._hash(pred),
            "active_races": int(
                np.count_nonzero(active[np.r_[0, sizes.cumsum()[:-1]]])
            ),
        }
        if out:
            record["day95"] = q._day_interval(events, base_event, days)
            out.write_parquet(
                f"predictions/{trial['id']}.parquet",
                rows[c.KEYS].assign(
                    **dict(zip(w.rank.PREDICTIONS, pred.T, strict=True))
                ),
            )
        output.append(record)
    return {
        "races": len(sizes),
        "days": len(set(days)),
        "baseline": base_loss,
        "trials": output,
    }


def _freeze(grid, development):
    indices = [{t["id"]: t for t in board["trials"]} for board in development]

    def loss(t):
        key = t["id"]
        return max(
            i[key]["delta_v5"][m] / b["baseline"][m]
            for i, b in zip(indices, development, strict=True)
            for m in METRICS
        ), key

    groups = list(PROFILES) + list(previous.GATES)
    picks = {
        key: min((t for t in grid if key in (t["profile"], t["scope"])), key=loss)
        for key in groups
    }
    return common.seal({"picks": picks}, "selection_sha")


def run(output):
    store = w.ArtifactStore(output.resolve())
    training = c._sealed(source / "registration.json", "registration_sha")
    evidence = c._sealed(source / "report.json", "report_sha")
    head_selection = c._sealed(source / "selection.json", "selection_sha")
    prob_report = c._sealed(PROBABILITY_STUDY / "report.json", "report_sha")
    prob_pick = c._sealed(PROBABILITY_STUDY / "selection.json", "selection_sha")
    c.REQUIRE(
        evidence["registration_sha"] == training["registration_sha"]
        and evidence["selection_sha"] == head_selection["selection_sha"]
        and prob_report["selection_sha"] == prob_pick["selection_sha"]
        and all(
            common.file_sha(source / p) == sha for p, sha in evidence["outputs"].items()
        ),
        "TURF_STAGE_SCORE_SOURCE_CHANGED",
    )
    grid = _book({(x["family"], x["trees"]) for x in head_selection["trials"]})
    data, spec, base_path, release, refs, snapshots, choices, lite_report = (
        q._load_history()
    )
    archive = c._sealed(previous.audit.LONG / "report.json", "report_sha")
    early = previous.audit._probabilities(base_path, release, archive, refs)[2023]
    active = previous.serving.distance_activation(q.ROOT, now=datetime.now(UTC))
    c.REQUIRE(
        active["release_sha"] == training["release_sha"],
        "TURF_STAGE_SCORE_ANCHOR_CHANGED",
    )
    base_id = next(x for x in choices["candidates"] if x["id"] == w.ANCHOR)
    lead_id = prob_pick["nominations"]["all_turf"]["id"]
    for p in (
        Path(__file__),
        Path(prior.__file__),
        source / "report.json",
        PROBABILITY_STUDY / "report.json",
        PROBABILITY_STUDY / "selection.json",
        c.MORNING,
        c.REPLAY,
        c.RESULT_EVIDENCE,
    ):
        refs[str(p)] = common.file_sha(p)
    registration = common.seal(
        {
            "source_pins": refs,
            "profiles": PROFILES,
            "trials": grid,
            "anchor_release_sha": active["release_sha"],
            "method": "Combine raw scores after adding the fixed JRDB reference offset and using each stage temperature. Decode complete conditional order once. Preserve global 60% and original specialist remainder. No current-race JRA odds.",
            "selection": "2023 and 2024 minimize worst relative loss among three goals by profile and scope. Later archives and morning are reused data.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    years = data.race_date.str[:4].astype(int)
    boards, trials = {}, grid
    for year in (2023, 2024, 2025, 2026):
        stamp = str(year)
        original = data.loc[years.between(2016, year - 2)].reset_index(drop=True)
        rows = data.loc[years.eq(year)].reset_index(drop=True)
        snapshot = date.fromisoformat(rows.race_date.min())
        control = prior._anchor_for(
            year, original, rows, spec, early, snapshots, base_id, lite_report
        )
        rows, control = w._slice(rows, control)
        rounds = _rounds(trials)
        folder = source / "2026/models"
        if year != 2026:
            folder = store.root / stamp / "models"
            eligible = data.loc[years.between(2016, year - 1)].reset_index(drop=True)
            for model, checkpoints in sorted(rounds.items()):
                prior._train(
                    eligible,
                    rows,
                    spec,
                    training["recipes"][model],
                    year,
                    snapshot,
                    checkpoints,
                    folder,
                )
        old_board_path = PROBABILITY_STUDY / stamp / "results.json"
        c.REQUIRE(
            common.file_sha(old_board_path)
            == prob_report["outputs"][f"{stamp}/results.json"],
            "TURF_STAGE_SCORE_COMPARISON_CHANGED",
        )
        previous_board = common.read(old_board_path)
        results = _evaluate(
            rows,
            control,
            _scores(rows, folder, rounds),
            trials,
            previous_board,
            lead_id,
            w.ArtifactStore(store.root / stamp) if year >= 2025 else None,
        )
        boards[stamp] = results
        store.write_json(f"{stamp}/results.json", results)
        print(stamp, len(trials), results["races"], flush=True)
        if year == 2024:
            selection = _freeze(grid, [boards[y] for y in ("2023", "2024")])
            store.write_json("selection.json", selection)
            trials = list({r["id"]: r for r in selection["picks"].values()}.values())
    rows, control, morning_sources = q._morning(base_path, [base_id], lite_report)
    rows, control = w._slice(rows, control)
    boards["morning"] = _evaluate(
        rows,
        control,
        _scores(rows, folder, _rounds(trials)),
        trials,
        prob_report["morning"],
        lead_id,
        w.ArtifactStore(store.root / "morning"),
    )
    store.write_json("morning/results.json", boards["morning"])
    periods = ("2025", "2026", "morning")
    passes = {
        metric: {
            period: sorted(
                r["id"]
                for r in boards[period]["trials"]
                if all(v < 0 for v in r[metric].values())
            )
            for period in periods
        }
        for metric in ("delta_v5", "delta_arithmetic_same_pair", "delta_previous_best")
    }
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "selection_sha": selection["selection_sha"],
                "development_candidates": len(grid),
                "distinct_development_predictions": {
                    year: len({r["prediction_sha"] for r in boards[year]["trials"]})
                    for year in ("2023", "2024")
                },
                "finalists": len(trials),
                "evidence": {period: boards[period] for period in periods},
                "three_score_pass_by_period": passes,
                "three_score_pass_all_periods": {
                    m: sorted(set.intersection(*(set(ids) for ids in per.values())))
                    for m, per in passes.items()
                },
                "fresh_holdout": False,
                "morning_sources": morning_sources,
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
