"""Score both stages of the frozen private hurdle comparison on signed results."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_hurdle_halfyear_shadow as shadow


c, prior = shadow.c, shadow.prior
KEYS, LABELS = shadow.KEYS, shadow.LABELS
OUT = shadow.OUT.with_name("stable-goal-hurdle-halfyear-shadow-paired-20261205-v1")
REHEARSAL_DAY = "2026-11-21"
STAGES = {
    "raw": ("installed_raw", "july_halfyear_raw"),
    "corrected": (shadow.STOCK, shadow.SHADOW),
}


def _open_observation(path, registry, now, *, rehearsal):
    entry = c.sealed(c.read(path), "receipt_sha")
    stamp = entry["day"]
    day = date.fromisoformat(stamp)
    cutoff = datetime.fromisoformat(entry["cutoff"])
    first_post = datetime.fromisoformat(entry["earliest_post"])
    completed = datetime.fromisoformat(entry["prediction_completed_at"])
    committed = datetime.fromisoformat(entry["committed_before_post_at"])
    c.require(
        stamp == path.parent.name
        and cutoff == shadow.publisher.morning_cutoff(day)
        and entry["registry_sha"] == registry["registry_sha"]
        and entry["rehearsal"] is rehearsal
        and entry["quote_mutation_bitwise_all_stages"] is True
        and cutoff <= completed <= committed <= now,
        "HURDLE_SHADOW_PAIRED_OBSERVATION_BINDING",
    )
    if rehearsal:
        c.require(
            stamp == REHEARSAL_DAY and stamp in registry["rehearsal_days"],
            "HURDLE_SHADOW_PAIRED_REHEARSAL_SCOPE",
        )
    else:
        c.require(
            registry["earliest_observation_day"]
            <= stamp
            < registry["observation_end_exclusive"]
            and stamp not in registry["rehearsal_days"]
            and datetime.fromisoformat(registry["frozen_at"])
            < cutoff
            <= committed
            < first_post,
            "HURDLE_SHADOW_PAIRED_PROSPECTIVE_TIMING",
        )
    frame = prior._table(path.with_name("probabilities.parquet"), entry["tape_sha"], {})
    c.require(
        frame.race_date.eq(stamp).all()
        and not frame.duplicated(KEYS).any()
        and sorted(frame.race_id.unique()) == entry["race_ids"]
        and frame.race_id.nunique() == entry["races"]
        and min(datetime.fromisoformat(post) for post in frame.post_at) == first_post,
        "HURDLE_SHADOW_PAIRED_TAPE",
    )
    return entry, day, cutoff, committed, frame


def _field_result(field, end, jrdb, jrdb_members):
    stamp, race_id = field.race_date.iloc[0], field.race_id.iloc[0]
    post = datetime.fromisoformat(field.post_at.iloc[0])
    if post >= end:
        return None, None, "pre_post"
    runners = set(field[KEYS[2:]].itertuples(index=False, name=None))
    official, reason = shadow.official._settled_field(
        stamp, race_id, post, runners, end, None
    )
    if reason not in (None, "no_settlement"):
        return None, None, reason
    jrdb_labels = jrdb.get(race_id)
    if jrdb_labels is not None and any(
        datetime.fromisoformat(member["available_at"]) <= post
        for member in jrdb_members.values()
    ):
        jrdb_labels = None
    jra_labels, official_sha = official if official else (None, None)
    if jra_labels is None and jrdb_labels is None:
        return None, None, "signed_results_pending"
    if jra_labels is not None and jrdb_labels is not None:
        aligned = jra_labels[[*KEYS, *LABELS]].merge(
            jrdb_labels[[*KEYS, *LABELS]],
            on=KEYS,
            validate="one_to_one",
            suffixes=("_jra", "_jrdb"),
        )
        if len(aligned) != len(field) or any(
            not np.array_equal(aligned[f"{label}_jra"], aligned[f"{label}_jrdb"])
            for label in LABELS
        ):
            return None, None, "official_jrdb_label_disagreement"
    labels = jra_labels if jra_labels is not None else jrdb_labels
    merged = field.merge(labels[[*KEYS, *LABELS]], on=KEYS, validate="one_to_one")
    if len(merged) != len(field) or not merged.place_training_eligible.all():
        return None, None, "labelled_field_incomplete"
    return (
        merged,
        {
            "official_settlement_sha": official_sha,
            "jrdb_members": jrdb_members if jrdb_labels is not None else None,
        },
        None,
    )


def _compare(frame):
    return {
        name: shadow.study._score(
            frame,
            prior.replay.old._array(frame, candidate),
            prior.replay.old._array(frame, incumbent),
        )
        for name, (incumbent, candidate) in STAGES.items()
    }


@threadpool_limits.wrap(limits=1)
def score(now, *, rehearsal=False):
    source = ArtifactStore(shadow.OUT.resolve())
    registry = shadow._verify_registry(source)
    if rehearsal:
        paths = [source.path(f"rehearsal/{REHEARSAL_DAY}/receipt.json")]
    else:
        paths = sorted(source.root.glob("observations/*/receipt.json"))
    observations, eligible, excluded, fields = {}, {}, {}, []
    for path in paths:
        entry, day, cutoff, committed, tape = _open_observation(
            source.path(path), registry, now, rehearsal=rehearsal
        )
        jrdb, jrdb_members = shadow._jrdb_labels(
            day, cutoff, entry["morning_members"], now
        )
        observations[entry["day"]] = {
            "observation_sha": entry["receipt_sha"],
            "probability_tape_sha": entry["tape_sha"],
            "cutoff": entry["cutoff"],
            "prediction_completed_at": entry["prediction_completed_at"],
            "committed_at": entry["committed_before_post_at"],
            "earliest_post": entry["earliest_post"],
            "race_ids": entry["race_ids"],
            "fallback": entry["fallback"],
            "all_stages_quote_mutation_bitwise": True,
        }
        for race_id, field in tape.groupby("race_id", sort=False):
            c.require(
                race_id not in eligible
                and race_id not in excluded
                and field.post_at.nunique() == 1
                and (
                    rehearsal
                    or committed < datetime.fromisoformat(field.post_at.iloc[0])
                )
                and all(
                    shadow.deploy.v2._valid_forecast(
                        prior.replay.old._array(field, arm)
                    )
                    for comparison in STAGES.values()
                    for arm in comparison
                ),
                "HURDLE_SHADOW_PAIRED_FIELD",
            )
            scored, provenance, reason = _field_result(field, now, jrdb, jrdb_members)
            if scored is None:
                excluded[race_id] = reason
                continue
            eligible[race_id] = {
                "observation_sha": entry["receipt_sha"],
                "post_at": field.post_at.iloc[0],
                **provenance,
            }
            fields.append(scored)
    roster = pd.concat(fields, ignore_index=True) if fields else None
    results = _compare(roster) if roster is not None else None
    paired = c.seal(
        {
            "registry_sha": registry["registry_sha"],
            "installed_v7_release_sha": registry["v7_release_sha"],
            "candidate_foundation_files": registry["foundation_model_files"],
            "score_code_sha": c.file_sha(__file__),
            "rehearsal_only": rehearsal,
            "prospective_scored_races": 0 if rehearsal else len(eligible),
            "rehearsal_scored_races": len(eligible) if rehearsal else 0,
            "total_eligible_runners": len(roster) if roster is not None else 0,
            "stages_and_arms": STAGES,
            "observations": observations,
            "signed_results_by_race": eligible,
            "unresolved_by_race": excluded,
            "compared_on_identical_fields": results,
            "public_release_changed": False,
        },
        "report_sha",
    )
    store = ArtifactStore(OUT.resolve())
    mode = "rehearsal" if rehearsal else "prospective"
    return store.write_json(f"{mode}/{paired['report_sha']}.json", paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rehearsal", action="store_true")
    args = parser.parse_args()
    print(score(datetime.now(UTC), rehearsal=args.rehearsal), flush=True)
