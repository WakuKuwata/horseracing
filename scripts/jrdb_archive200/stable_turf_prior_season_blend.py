"""Compare blends of independently trained turf heads with single-head updates."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from itertools import combinations, product
from pathlib import Path

import lightgbm as lgb
import numpy as np

from . import stable_turf_prior_season as previous

w, q, c, common = previous.experiment, previous.q, previous.c, previous.common
serving, audit = previous.serving, previous.audit
SOURCE = q.ROOT / "artifacts/jrdb-morning-dataset/stable-turf-prior-season-20261201-v1"
METRICS = previous.METRICS
GATES = ("all_turf", *w.BANDS)
SHARES = (0.125, 0.25, 0.5)
ALL = ("full_100", 50)


def _book(heads):
    panels = {"control": [(head,) for head in sorted(heads)]}
    for pair in combinations(sorted(heads), 2):
        (left, left_round), (right, right_round) = pair
        if left == right:
            family = "checkpoint"
        elif (
            left_round == right_round
            and left.startswith("full_")
            and right.startswith("full_")
        ):
            family = "recency_weight"
        elif "autumn_100" in (left, right):
            family = "autumn_full"
        else:
            family = "cross_recipe"
        panels.setdefault(family, []).append(pair)
    panels["multi_head"] = [
        tuple(sorted(heads)),
        tuple(sorted(h for h in heads if h[0] == "full_100")),
        tuple(sorted(h for h in heads if h[1] == 70)),
        tuple(sorted(h for h in heads if h[1] == 50)),
    ]
    grid = []
    for family, mixes in panels.items():
        if family == "multi_head":
            mixes = sorted({panel for panel in mixes if len(panel) >= 3})
        for panel, gate, share in product(mixes, GATES, SHARES):
            trial = dict(family=family, panel=panel, gate=gate, replacement=share)
            grid.append({**trial, "id": common.digest(trial)})
    return grid


def _rounds(trials):
    rounds = {}
    for t in trials:
        for recipe, trees in t["panel"]:
            rounds.setdefault(recipe, set()).add(trees)
    return rounds


def _score(rows, projection, heads, trials, output=None):
    labels = w.refine.prev._fast_layout(rows)
    sizes = labels[0]
    starts = np.r_[0, sizes.cumsum()[:-1]]
    days = rows.race_date.to_numpy()[starts]
    gates = w.lite._masks(rows, sizes)
    reference = projection[w.ANCHOR]
    reference_events = q._metrics(reference, labels)
    baseline = w.a._summarize(reference_events)
    pools = {
        panel: np.mean([heads[name][trees] for name, trees in panel], axis=0)
        for panel in {t["panel"] for t in trials}
    }
    output_rows = []
    for t in trials:
        gate = gates[t["gate"]]
        applied = np.repeat(gate, sizes)
        target = (
            0.6 * projection["production"][applied] + 0.4 * pools[t["panel"]][applied]
        )
        pred = reference.copy()
        pred[applied] += t["replacement"] * (target - reference[applied])
        q._probability_contract(pred, sizes)
        events = q._metrics(pred, labels)
        scores = w.a._summarize(events)
        record = {
            **t,
            "delta": {m: scores[m] - baseline[m] for m in METRICS},
            "races": int(gate.sum()),
            "days": len(set(days[gate])),
            "prediction_sha": c._hash(pred),
        }
        if output is not None:
            record["paired_day95"] = q._day_interval(events, reference_events, days)
            record["leave_one_day_out_all_three"] = sum(
                all(
                    (events[m][0] - reference_events[m][0])[days != day].sum() < 0
                    for m in METRICS
                )
                for day in np.unique(days)
            )
            path = output.write_parquet(
                f"predictions/{t['id']}.parquet",
                rows[c.KEYS].assign(
                    **dict(zip(w.rank.PREDICTIONS, pred.T, strict=True))
                ),
            )
            record["file_sha"] = common.file_sha(path)
        output_rows.append(record)
    return {
        "races": len(sizes),
        "days": len(set(days)),
        "baseline": baseline,
        "trials": output_rows,
    }


def _select(grid, development, lead):
    boards = [{r["id"]: r for r in d["trials"]} for d in development]

    def worst(t):
        return max(
            b[t["id"]]["delta"][m] / d["baseline"][m]
            for b, d in zip(boards, development, strict=True)
            for m in METRICS
        ), t["id"]

    nominated = {}
    for name in sorted({t["family"] for t in grid}):
        pool = [t for t in grid if t["family"] == name]
        nominated[name] = min(pool, key=worst)
    for gate in GATES:
        pool = [t for t in grid if t["gate"] == gate and t["family"] != "control"]
        nominated[gate] = min(pool, key=worst)
    nominated["previous_lead"] = lead
    return common.seal({"nominations": nominated}, "selection_sha")


def run(output):
    store = w.ArtifactStore(output.resolve())
    parent = c._sealed(SOURCE / "report.json", "report_sha")
    protocol = c._sealed(SOURCE / "registration.json", "registration_sha")
    earlier_selection = c._sealed(SOURCE / "selection.json", "selection_sha")
    c.REQUIRE(
        protocol["registration_sha"] == parent["registration_sha"]
        and earlier_selection["selection_sha"] == parent["selection_sha"]
        and all(
            common.file_sha(SOURCE / p) == sha for p, sha in parent["outputs"].items()
        ),
        "TURF_BLEND_PREVIOUS_EVIDENCE_CHANGED",
    )
    heads = {(t["family"], t["trees"]) for t in earlier_selection["trials"]}
    grid = _book(heads)
    single_head = next(
        t
        for t in grid
        if t["panel"] == (ALL,) and t["gate"] == "all_turf" and t["replacement"] == 0.25
    )
    axes, spec, base_path, release, refs, snapshots, choices, prior = q._load_history()
    manifest = c._sealed(audit.LONG / "report.json", "report_sha")
    earlier = audit._probabilities(base_path, release, manifest, refs)[2023]
    active = serving.distance_activation(q.ROOT, now=datetime.now(UTC))
    c.REQUIRE(
        active["release_sha"] == protocol["release_sha"], "TURF_BLEND_BASELINE_CHANGED"
    )
    control = next(t for t in choices["candidates"] if t["id"] == w.ANCHOR)
    for f in (
        Path(__file__),
        Path(previous.__file__),
        Path(w.__file__),
        SOURCE / "report.json",
        serving.distance_activation_path(q.ROOT),
        c.MORNING,
        c.REPLAY,
        c.RESULT_EVIDENCE,
    ):
        refs[str(f)] = common.file_sha(f)
    registration = common.seal(
        {
            "sources": refs,
            "trials": grid,
            "release_sha": active["release_sha"],
            "selection": "2023 and 2024 only within this run. Minimize the worst relative loss across the two years and three metrics, by family and distance scope.",
            "prior_exposure": "Component recipes and evaluation cohorts were used in prior studies. 2025, 2026 and saved morning remain retrospective replays, without independent new dates.",
            "method": "Average nonnegative complete-field distributions, keeping the general turf component at 60%. Prior-season model recipes and pre-evaluation eight-day restriction are inherited. No current-race JRA price inputs.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    years = axes.race_date.str[:4].astype(int)
    boards, trials = {}, grid

    def project_saved(rows):
        result = {}
        for name, rounds in _rounds(trials).items():
            path = SOURCE / "2026/models" / name
            inputs = common.read(path / "inputs.json")
            c.REQUIRE(rounds <= set(inputs["rounds"]), "TURF_BLEND_MISSING_CHECKPOINT")
            result[name] = w._project(
                rows, inputs, lgb.Booster(model_file=str(path / "model.txt")), rounds
            )
        return result

    for year in (2023, 2024, 2025, 2026):
        older = axes.loc[years.between(2016, year - 2)].reset_index(drop=True)
        rows = axes.loc[years.eq(year)].reset_index(drop=True)
        snapshot = date.fromisoformat(rows.race_date.min())
        reference = previous._anchor_for(
            year, older, rows, spec, earlier, snapshots, control, prior
        )
        rows, reference = w._slice(rows, reference)
        if year == 2026:
            raw = project_saved(rows)
        else:
            eligible = axes.loc[years.between(2016, year - 1)].reset_index(drop=True)
            raw = {
                name: previous._train(
                    eligible,
                    rows,
                    spec,
                    protocol["recipes"][name],
                    year,
                    snapshot,
                    rounds,
                    None,
                )[0]
                for name, rounds in _rounds(trials).items()
            }
        stamp = str(year)
        board = _score(
            rows,
            reference,
            raw,
            trials,
            w.ArtifactStore(store.root / stamp) if year >= 2025 else None,
        )
        benchmark = common.read(SOURCE / stamp / "results.json")
        c.REQUIRE(
            board["baseline"] == benchmark["baseline"]
            and board["races"] == benchmark["races"],
            "TURF_BLEND_HISTORIC_COHORT_CHANGED",
        )
        if year >= 2025:
            lead = next(r for r in board["trials"] if r["id"] == single_head["id"])
            original = next(
                r
                for r in benchmark["trials"]
                if r["gate"] == "all_turf"
                and tuple(r["models"]) == (ALL[0],)
                and r["trees"] == ALL[1]
                and r["replace"] == 0.25
            )
            c.REQUIRE(
                lead["prediction_sha"] == original["prediction_sha"],
                "TURF_BLEND_SINGLE_HEAD_CHANGED",
            )
        boards[stamp] = board
        store.write_json(f"{stamp}/results.json", board)
        print(stamp, "scored", len(trials), "on", board["races"], "races", flush=True)
        if year == 2024:
            selection = _select(
                grid, [boards[y] for y in ("2023", "2024")], single_head
            )
            store.write_json("selection.json", selection)
            trials = list(
                {t["id"]: t for t in selection["nominations"].values()}.values()
            )

    rows, reference, evidence = q._morning(base_path, [control], prior)
    rows, reference = w._slice(rows, reference)
    morning = _score(
        rows,
        reference,
        project_saved(rows),
        trials,
        w.ArtifactStore(store.root / "morning"),
    )
    c.REQUIRE(
        morning["baseline"] == parent["saved_morning"]["baseline"]
        and morning["races"] == parent["saved_morning"]["races"],
        "TURF_BLEND_MORNING_COHORT_CHANGED",
    )
    store.write_json("morning/results.json", morning)

    def improves(board):
        return {
            t["id"]
            for t in board["trials"]
            if len(t["panel"]) > 1 and max(t["delta"].values()) < 0
        }

    historical = improves(boards["2025"]) & improves(boards["2026"])
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "selection_sha": selection["selection_sha"],
                "new_blends": sum(len(t["panel"]) > 1 for t in grid),
                "single_head_controls": sum(len(t["panel"]) == 1 for t in grid),
                "distinct_development_predictions": {
                    y: len({t["prediction_sha"] for t in boards[y]["trials"]})
                    for y in ("2023", "2024")
                },
                "replays": {y: boards[y] for y in ("2025", "2026")},
                "morning": morning,
                "morning_evidence": evidence,
                "joint_historical": sorted(historical),
                "joint_with_morning": sorted(historical & improves(morning)),
                "prospective": False,
                "outputs": {
                    str(p.relative_to(store.root)): common.file_sha(p)
                    for p in store.root.rglob("*")
                    if p.is_file()
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
