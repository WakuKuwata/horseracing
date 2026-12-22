"""Compare fixed flat candidate probabilities in the signed production graph."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pandas as pd

from . import stable_goal_availability_replay as replay
from . import stable_goal_availability_train as fitting

c, flat, KEYS, HEADS, LABELS = (
    replay.c,
    replay.flat,
    replay.KEYS,
    replay.HEADS,
    replay.LABELS,
)


def run(rows, arms, references, pins):
    history, witness, turf_v4 = replay._witnesses(pins)
    release, receipt = flat.production._active(pins)
    now = datetime.now(UTC)
    parent = replay.serving.turf_connection_activation(c.ROOT, now=now)
    c.require(
        history["active_graph"] == release["release_sha"]
        and release["turf_connection_release_sha"] == parent["release_sha"],
        "GOAL_FLAT_CANDIDATE_GRAPH",
    )
    manifest = replay.publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    pins[str(flat.MORNING)] = c.file_sha(flat.MORNING)
    originals = replay.REPLAY._morning_raw(manifest, sorted(rows.race_date.unique()))
    tables, dates = [], {}
    for stamp, today in rows.groupby("race_date", sort=True):
        targets = flat._order(today)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        raw, corrected, dates[stamp] = replay._day(
            targets,
            date.fromisoformat(stamp),
            cutoff,
            originals[stamp],
            release,
            parent,
            now,
            arms=arms,
        )
        fields = targets[[*KEYS, *LABELS, "track_code"]].copy()
        for stage, variants in (("raw", raw), ("corrected", corrected)):
            for arm, vector in variants.items():
                numbers = flat._join(fields[KEYS], vector, HEADS)
                if arm == replay.PUBLIC:
                    replay._assert_witness(
                        numbers, flat._join(fields[KEYS], witness[stage], HEADS)
                    )
                fields = fields.assign(
                    **{
                        f"{stage}_{arm}_{head}": numbers[head].to_numpy()
                        for head in HEADS
                    }
                )
        tables.append(fields)
        print(
            stamp, "exact native graph, source and price mutation verified", flush=True
        )
    result = flat._order(pd.concat(tables, ignore_index=True))
    scores = {}
    for stage in ("raw", "corrected"):
        group = [*KEYS, *LABELS, "track_code"]
        group.extend(name for name in result if name.startswith(f"{stage}_"))
        data = result[group].rename(columns=lambda name: name.removeprefix(f"{stage}_"))
        scores[stage] = {}
        for side, track in fitting.SURFACES.items():
            actual = data.loc[data.track_code.eq(track)]
            comparisons = {
                reference: fitting.measure(actual, reference=reference, arms=arms)
                for reference in (*references, replay.PUBLIC)
            }
            if side == "turf":
                rename = {
                    f"repaired_{stage}_v4_{head}": f"training_v4_{head}"
                    for head in HEADS
                }
                actual = flat._join(
                    actual, turf_v4.rename(columns=rename), rename.values()
                )
                comparisons["training_v4"] = fitting.measure(
                    actual, reference="training_v4", arms=arms
                )
            scores[stage][side] = comparisons
    return result, {
        "scores": scores,
        "source_receipts": dates,
        "release_sha": release["release_sha"],
        "activation_receipt_sha": receipt["receipt_sha"],
        "same_day_odds_mutation_bitwise": True,
    }
