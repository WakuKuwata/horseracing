"""Replay locked turf forecasts before and after timestamp-verified past-run repair."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_history_sources as recovery
from . import stable_turf_v4_matched_diagnostics as legacy

c, flat, history, native = legacy.c, legacy.flat, legacy.history, legacy.native
KEYS, HEADS = legacy.KEYS, legacy.HEADS
OUT = legacy.OUT.with_name("stable-turf-v4-repaired-history-diagnostics-20261204-v1")


def _frame_change(before, after):
    pd.testing.assert_frame_equal(before[KEYS], after[KEYS], check_dtype=False)
    results = {}
    for name in sorted(set(legacy.candidate.CARD) | set(legacy.v4.study.CARD)):
        first = pd.to_numeric(before[name]).to_numpy(float, na_value=np.nan)
        updated = pd.to_numeric(after[name]).to_numpy(float, na_value=np.nan)
        changed = ~np.isclose(first, updated, rtol=0, atol=1e-10, equal_nan=True)
        if changed.any():
            results[name] = int(changed.sum())
    return results


def _compare(table, turf, public):
    canonical = table.rename(
        columns=lambda n: (
            n.replace("repaired_", "reconstructed_", 1)
            if n.startswith("repaired_")
            else n
        )
    )
    scores, interaction = legacy._score(canonical, turf)
    scores = {k.replace("reconstructed", "repaired"): v for k, v in scores.items()}
    labels = flat._join(table[KEYS], turf, legacy.LABELS)
    book = legacy.v4.study.Scores(labels)
    public_events = book.events(public)
    for model in ("v4", "candidate"):
        frame = table[[f"repaired_corrected_{model}_{head}" for head in HEADS]]
        scores[f"repaired_corrected_{model}_vs_repaired_public_v16"] = book.compare(
            public_events, book.events(frame.to_numpy(float)), intervals=True
        )
    return scores, interaction


@threadpool_limits.wrap(limits=1)
def run():
    store = ArtifactStore(OUT)
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (
            __file__,
            legacy.__file__,
            native.__file__,
            recovery.__file__,
            history.__file__,
            history.publisher.__file__,
        )
    }
    bundle, adopted, frozen, layer, turf = legacy._bundle(pins)
    active, controls = flat.production.load(pins)
    bridge = history.Archive(pins)
    registration = c.seal(
        {
            "inputs": pins,
            "v4_sha": adopted["report_sha"],
            "hypothesis_sha": frozen["report_sha"],
            "dates": sorted(turf.race_date.unique()),
            "target_entries": "Same full original saved 09:00 KYI, BAC and workout receipts and official completed fields as legacy replay.",
            "treatment": "Current publisher history recovery, with the publication clock and seven-day cutoff held fixed. Only past-race evidence proven available at the target morning.",
            "corrections": "Exact stable publisher v16 graph in temporary stores; same fixed release, coefficients and prices per day; v4 and fixed candidate computed from native input rows in the predictor callback.",
            "same_day_odds_in_probability": False,
            "archive_revisions_assumed_available": False,
            "reused_validation": True,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    current = history.publisher._history_with_form
    recent = history.publisher._recent

    def old_history(*args, **kwargs):
        return current(*args, **{**kwargs, "recover": False})

    def old_receipts(*args, **kwargs):
        return recent(*args, **{**kwargs, "include_formal_receipts": False})

    output, daily = [], {}
    now = datetime.now(UTC)
    for stamp in registration["dates"]:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(bridge.morning["days"][stamp]["cutoff"])
        day_turf = turf.loc[turf.race_date.eq(stamp)]
        country = flat._order(day_turf[KEYS])
        with (
            patch.object(
                history.publisher, "_history_with_form", side_effect=old_history
            ),
            patch.object(history.publisher, "_recent", side_effect=old_receipts),
        ):
            old_rows, old_form, _ = bridge.project(day, country)
        old_refs = bridge.traces[f"{day}/live_history"]
        repaired_rows, repaired_form, role = bridge.project(day, country)
        repaired_refs = bridge.traces[f"{day}/live_history"]
        c.require(role == "saved_morning_original", "TURF_REPAIR_REQUIRES_ORIGINAL")
        old_card, old_raw = legacy._predict(bundle, layer, old_rows, old_form, day)
        repaired_card, repaired_raw = legacy._predict(
            bundle, layer, repaired_rows, repaired_form, day
        )
        features = _frame_change(old_card, repaired_card)
        candidate_names = [f"candidate_{head}" for head in HEADS]
        raw_names = [*HEADS, *candidate_names]
        np.testing.assert_allclose(
            old_raw[raw_names],
            flat._join(country, day_turf, raw_names)[raw_names],
            atol=2e-12,
            rtol=0,
        )
        dirt = controls["dirt"][1]
        wanted = pd.concat(
            (
                repaired_raw.assign(track_code=1),
                dirt.loc[dirt.race_date.eq(stamp), KEYS].assign(track_code=2),
            ),
            ignore_index=True,
        )

        def estimate(rows, form, _sizes, publish_day, _layers):
            _, computed = legacy._predict(bundle, layer, rows, form, publish_day)
            keys = rows.loc[rows.track_code.eq(1), KEYS].reset_index(drop=True)
            ordered = flat._join(keys, computed, raw_names)
            return (
                keys,
                ordered[HEADS].to_numpy(float),
                ordered[candidate_names].to_numpy(float),
            )

        with patch.object(native, "_estimate", side_effect=estimate):
            corrected, replay_refs = native._run_day(
                day,
                cutoff,
                now,
                bridge.saved[stamp],
                wanted,
                {"release": active, "layers": []},
                rehearsal=True,
            )
        c.require(repaired_refs == replay_refs, "TURF_REPAIR_NATIVE_RECEIPTS_DRIFT")
        corrected = flat._join(
            country,
            corrected,
            [
                f"{model}_{head}"
                for model in ("v16", "v3", "campaign")
                for head in HEADS
            ],
        )
        table = country.assign(
            **{
                **{f"repaired_raw_v4_{head}": repaired_raw[head] for head in HEADS},
                **{
                    f"repaired_raw_candidate_{head}": repaired_raw[f"candidate_{head}"]
                    for head in HEADS
                },
                **{
                    f"repaired_corrected_v4_{head}": corrected[f"v3_{head}"]
                    for head in HEADS
                },
                **{
                    f"repaired_corrected_candidate_{head}": corrected[
                        f"campaign_{head}"
                    ]
                    for head in HEADS
                },
                **{
                    f"repaired_public_v16_{head}": corrected[f"v16_{head}"]
                    for head in HEADS
                },
            }
        )
        output.append(table)
        recovered_refs = [ref for ref in repaired_refs if ref not in old_refs]
        daily[stamp] = {
            "changed_feature_runner_counts": features,
            "history_repair_evidence": recovered_refs,
            "form_days_added": sorted(
                set(repaired_form.race_date) - set(old_form.race_date)
            ),
            "form_rows_before": len(old_form),
            "form_rows_after": len(repaired_form),
            "race_count": int(table.race_id.nunique()),
        }
        print(stamp, len(features), "features changed", flush=True)
    old = flat.production._doc(legacy.OUT / "report.json", "report_sha", pins)
    old_table = flat.production._table(
        legacy.OUT / "matched-runners.parquet",
        old["files"]["matched-runners.parquet"],
        pins,
    )
    table = flat._order(pd.concat(output, ignore_index=True))
    table = flat._join(
        table, old_table, [n for n in old_table if n.startswith("original_")]
    )
    public = table[[f"repaired_public_v16_{h}" for h in HEADS]].to_numpy(float)
    scores, interaction = _compare(table, turf, public)
    file = store.write_parquet("matched-runners.parquet", table)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "legacy_replay_sha": old["report_sha"],
                "races": int(table.race_id.nunique()),
                "runner_rows": len(table),
                "scores": scores,
                "repair_by_candidate_delta_interaction": interaction,
                "daily": daily,
                "same_day_odds_mutation_bitwise": True,
                "all_prices_may_change_ev_only": True,
                "same_saved_morning_dates_reused": True,
                "serving_release_changed_by_experiment": False,
                "files": {file.name: c.file_sha(file)},
                "source_pins": pins,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
