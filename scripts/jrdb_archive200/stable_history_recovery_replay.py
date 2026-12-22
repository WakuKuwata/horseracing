"""Measure the effect of the history repair on identical saved original flat cards."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_context_cycles as dirt
from . import stable_turf_three_year_cycles as turf
from . import stable_turf_v4_native_replay as native

flat, c = native.flat, native.c
publisher = native.native.publisher
replay = native.native.native.replay
KEYS, HEADS = flat.KEYS, flat.HEADS
OUT = turf.OUT.with_name("stable-history-recovery-replay-20261204-v1")
PRIOR_FIELDS = (
    "previous_finish_order",
    "previous_days_ago",
    "previous_top3_rate_last3_observed",
)


@threadpool_limits.wrap(limits=1)
def run():
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, publisher.__file__, publisher.history_sources.__file__)
    }
    read = flat.production._doc
    t = read(turf.OUT / "report.json", "report_sha", pins)
    turf_saved = flat.production._table(
        turf.OUT / "frozen-candidate.parquet", t["forecast_sha"], pins
    )
    t = turf_saved.loc[
        turf_saved.source.eq("saved_morning_original"), [*KEYS, *turf.LABELS]
    ].assign(track_code=1)
    _, tapes = dirt._tapes(pins)
    d = tapes["morning"][[*KEYS, *turf.LABELS]].assign(track_code=2)
    labels = flat._order(pd.concat([t, d], ignore_index=True))
    c.require(
        not labels.duplicated(KEYS).any() and labels.race_id.nunique() == 117,
        "HISTORY_RECOVERY_REPLAY_FIELDS",
    )
    release, _ = flat.production._active(pins)
    now = datetime.now(UTC)
    parent = publisher.serving.turf_connection_activation(c.ROOT, now=now)
    manifest = publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    pins[str(flat.MORNING)] = c.file_sha(flat.MORNING)
    days = sorted(labels.race_date.unique())
    originals = replay._morning_raw(manifest, days)
    history, recent, predict = (
        publisher._history_with_form,
        publisher._recent,
        publisher._predict,
    )
    outputs, refs = {}, {}
    with TemporaryDirectory(prefix="flat-history-recovery-") as scratch:
        workspace = Path(scratch).resolve()
        for stamp in days:
            day = date.fromisoformat(stamp)
            cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
            wanted = labels.loc[labels.race_date.eq(stamp), KEYS].reset_index(drop=True)
            refs[stamp] = {}
            for role in ("legacy", "recovered"):
                recover = role == "recovered"
                stage = {}

                def history_capture(*args, **kwargs):
                    frame, proofs, previous, all_form = history(
                        *args, recover=recover, **kwargs
                    )
                    refs[stamp][role] = proofs
                    stage["prior"] = frame[[*KEYS, *PRIOR_FIELDS]].copy()
                    return frame, proofs, previous, all_form

                def select_sources(*args, **kwargs):
                    return recent(
                        *args,
                        **(
                            kwargs
                            if recover
                            else {**kwargs, "include_formal_receipts": False}
                        ),
                    )

                def predict_capture(rows, spec, model, sizes):
                    values = predict(rows, spec, model, sizes)
                    stage["base"] = rows[KEYS].assign(
                        **dict(zip(HEADS, values.T, strict=True))
                    )
                    return values

                with (
                    patch.object(
                        publisher, "_history_with_form", side_effect=history_capture
                    ),
                    patch.object(publisher, "_recent", side_effect=select_sources),
                    patch.object(publisher, "_predict", side_effect=predict_capture),
                ):
                    values, _ = replay._replay_day(
                        "flat",
                        workspace / role,
                        originals[stamp],
                        day,
                        wanted,
                        cutoff,
                        now,
                        release,
                        parent,
                    )
                stage["served"] = flat._join(wanted, values, HEADS)
                outputs.setdefault(role, []).append(stage)
            print(stamp, wanted.race_id.nunique(), "corrected and original", flush=True)
    joined = {
        role: {
            item: flat._order(pd.concat([day[item] for day in temp], ignore_index=True))
            for item in ("base", "served", "prior")
        }
        for role, temp in outputs.items()
    }
    store = ArtifactStore(OUT)
    metrics, files = {}, {}
    for role, by_stage in joined.items():
        for stage, frame in by_stage.items():
            target = store.write_parquet(f"{role}-{stage}.parquet", frame)
            files[target.name] = c.file_sha(target)
    for track in (1, 2):
        truth = labels.loc[labels.track_code.eq(track)]
        score = turf.Scores(truth)
        metrics[str(track)] = {"races": int(truth.race_id.nunique())}
        a, b = [
            flat._join(truth[KEYS], joined[role]["prior"], list(PRIOR_FIELDS))
            for role in ("legacy", "recovered")
        ]
        metrics[str(track)]["prior_feature_changes"] = {
            f: int((~(a[f].eq(b[f]) | (a[f].isna() & b[f].isna()))).fillna(True).sum())
            for f in PRIOR_FIELDS
        }
        for stage in ("base", "served"):
            matrices = [
                flat._join(truth[KEYS], joined[role][stage], HEADS)[HEADS].to_numpy(
                    float
                )
                for role in ("legacy", "recovered")
            ]
            metrics[str(track)][stage] = score.compare(
                *(score.events(values) for values in matrices),
                intervals=True,
            )
            metrics[str(track)][stage]["max_probability_delta"] = np.max(
                abs(matrices[1] - matrices[0]),
                axis=0,
            ).tolist()
    return store.write_json(
        "report.json",
        c.seal(
            {
                "sources": pins,
                "same_fields": 117,
                "active_graph": release["release_sha"],
                "old_and_recovered_same_saved_jrdb_card": True,
                "same_day_jra_odds_in_predictors": False,
                "acquisition_proofs": refs,
                "results": metrics,
                "files": files,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
