"""Prepare exact AM v7 and the signed prior-time obstacle research cohorts."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_collateral_release as deployed
from . import stable_v6_obstacle_collateral_form as past

common, serving, src = deployed.common, deployed.serving, deployed.src
v6, v1 = deployed.v6, deployed.v1
risk, ref = past.prior.risk, past.ref
KEYS, HEADS, LABELS = deployed.KEYS, deployed.HEADS, deployed.LABELS
OUT = ref.ROOT / "stable-v7-obstacle-research-baseline-20261202-v1"
PERIODS = ("2023", "2024", "2025", "2026", "morning")
MORNING_SPLITS = "2023-06-30"


def _p(frame, prefix):
    return frame[[f"{prefix}_{head}" for head in HEADS]].to_numpy(float)


def _align(left, right, columns=KEYS):
    pd.testing.assert_frame_equal(
        left[columns].reset_index(drop=True),
        right[columns].reset_index(drop=True),
        check_exact=True,
        check_dtype=False,
    )


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(mod)): common.file_sha(Path(mod))
        for mod in (__file__, past.__file__, deployed.__file__, risk.__file__)
    }
    read = risk.reference._read
    root = deployed.ROOT
    marker = serving.obstacle_collateral_activation_path(root)
    active = read(marker, "active_sha", pins)
    common.require(
        serving.obstacle_release_for(
            root, date.fromisoformat(active["effective_date"]), now=datetime.now(UTC)
        )
        == active,
        "V7_BASELINE_ACTIVE_ROUTE",
    )
    release_path = serving.obstacle_collateral_release_path(root)
    release = read(release_path, "release_sha", pins)
    common.require(
        active["release_sha"] == release["release_sha"], "V7_BASELINE_ACTIVE_RELEASE"
    )
    parent, loaded, coefficients = deployed.verify_release(root, release)
    _, (_, _, (beta, meta)), coefficients_v6 = loaded
    research, evidence, _rows, formal = deployed._research(root)
    del research
    prior_report = read(ref.ROOT / deployed.STUDY / "report.json", "report_sha", pins)
    registration = read(
        ref.ROOT / deployed.STUDY / "registration.json", "registration_sha", pins
    )
    _ = read(ref.ROOT / deployed.STUDY / "selection.json", "selection_sha", pins)
    common.require(
        prior_report["report_sha"] == deployed.RESEARCH_SHA
        and registration["registration_sha"] == deployed.REGISTRATION_SHA
        and registration["selection"] == "2023 H2 only"
        and registration["fit_last"] == MORNING_SPLITS
        and registration["same_day_odds_prediction_input"] is False,
        "V7_BASELINE_FREEZE",
    )
    vectors = risk.reference._parquet(
        ref.ROOT / deployed.STUDY / "predictions.parquet",
        prior_report["predictions_sha"],
        pins,
    )
    installed = risk.reference._parquet(
        release_path.with_name("morning-predictions.parquet"),
        release["files"]["morning-predictions.parquet"],
        pins,
    )
    previous = risk.reference._parquet(
        v6.release_path(root).with_name("morning-predictions.parquet"),
        parent["files"]["morning-predictions.parquet"],
        pins,
    )
    hidden = {
        serving.obstacle_collateral_activation_path(root),
        serving.obstacle_shift_activation_path(root),
        serving.obstacle_support_activation_path(root),
    }
    activation = serving._surface_activation

    def preceding_v4(path, model, *, now):
        return None if path in hidden else activation(path, model, now=now)

    # The shared v4 verifier expects the old selector to choose v4. Scope
    # this adaptation to a read-only legacy replay of the 2023 baseline.
    with (
        patch.object(serving, "_surface_activation", preceding_v4),
        patch.object(risk, "FIT", ()),
    ):
        _, _, periods, receipts = risk._periods(pins)
    common.require(receipts == formal, "V7_BASELINE_RECEIPT_PARITY")
    dataset = read(ref.DATA / "manifest.json", "manifest_sha", pins)
    archive = v1._manifest_file(ref.DATA, dataset, "history.parquet")
    pins[str(archive)] = common.file_sha(archive)
    raw = pd.read_parquet(archive, columns=src.HISTORY)
    pure = raw.loc[raw.race_date.ge("2019-01-01")]
    historical = past.CollateralBook(pure)
    rows = {}
    for name in PERIODS:
        old, guard, form = periods[name]
        if name == "2023":
            intermediate, fail = v6.v5._apply(
                old.rows, old.p, (beta, meta), projected=(old.rows, form)
            )
            blocked = {k: "v4" for k in old.rows.loc[~guard, "race_id"]}
            common.require(set(fail) <= blocked.keys(), "V7_BASELINE_REBUILT_2023_V5")
            intermediate = np.where(guard[:, None], intermediate, old.p)
            history = past.prior.History(raw)
            incumbent, failure, _ = v6._apply(
                old.rows,
                intermediate,
                old.p,
                coefficients_v6,
                bridged=history.bridge_gate(old),
                parent_fallback=blocked,
            )
            common.require(
                set(failure) <= blocked.keys(), "V7_BASELINE_REBUILT_2023_V6"
            )
            candidate, failure, _ = deployed._apply(
                old.rows.assign(venue_code=old.rows.venue, track_code=3),
                incumbent,
                coefficients,
                historical,
                parent_fallback=blocked,
            )
            common.require(
                set(failure) <= blocked.keys(), "V7_BASELINE_REBUILT_2023_V7"
            )
            # The new release's coefficients use 2023 H1. Avoid stacking an
            # in-sample version of v7 on the 2023 H1 development labels.
            candidate = np.where(
                old.rows.race_date.le(MORNING_SPLITS).to_numpy()[:, None],
                incumbent,
                candidate,
            )
        elif name == "morning":
            expected = vectors.loc[vectors.period.eq(name)]
            _align(old.rows, installed, [*KEYS, *LABELS])
            _align(installed, expected, [*KEYS, *LABELS])
            _align(installed, previous)
            np.testing.assert_array_equal(
                _p(installed, "v6"), _p(previous, "candidate")
            )
            np.testing.assert_allclose(
                _p(installed, "candidate"),
                _p(expected, deployed.RULE),
                atol=1e-12,
                rtol=0,
            )
            candidate = _p(installed, "candidate")
        else:
            expected = vectors.loc[vectors.period.eq(name)]
            _align(old.rows, expected, [*KEYS, *LABELS])
            candidate = _p(expected, deployed.RULE)
            archive_incumbent = _p(expected, "v6")
            changed, _, _ = deployed._apply(
                old.rows.assign(venue_code=old.rows.venue, track_code=3),
                archive_incumbent,
                coefficients,
                historical,
                parent_fallback={k: "v4" for k in old.rows.loc[~guard, "race_id"]},
            )
            np.testing.assert_allclose(changed, candidate, atol=1e-12, rtol=0)
        panel = ref._panel(old.rows, candidate)
        panel.check(candidate)
        columns = [*KEYS, *LABELS, "venue", "distance", "open_race", "jump_starts"]
        part = old.rows[columns].assign(
            **dict(zip(HEADS, candidate.T, strict=True)), guard=guard, cohort=name
        )
        rows[name] = part
        print(name, len(old.sizes), len(part), flush=True)
    path = store.write_parquet(
        "incumbent.parquet", pd.concat(rows.values(), ignore_index=True)
    )
    common.require(
        read(marker, "active_sha", pins) == active, "V7_BASELINE_MARKER_DRIFT"
    )
    return store.write_json(
        "report.json",
        common.seal(
            {
                "v7_release_sha": release["release_sha"],
                "input_sha": pins,
                "same_day_odds_prediction_input": False,
                "incumbent_sha": common.file_sha(path),
                "cohorts": {
                    k: {"races": v.race_id.nunique(), "runners": len(v)}
                    for k, v in rows.items()
                },
                "morning_formal_sed": receipts,
                "basis": "2023 H1 uses v6 warmup; 2023 H2 uses the frozen v7 correction; 2024–26 signed chronological v7 analogue, independently regenerated; morning exact installed v7.",
            },
            "report_sha",
        ),
    )


def load(pins, output=OUT):
    path = Path(output)
    result = risk.reference._read(path / "report.json", "report_sha", pins)
    installed = risk.reference._read(
        serving.obstacle_collateral_release_path(deployed.ROOT), "release_sha", pins
    )
    common.require(
        result["v7_release_sha"] == installed["release_sha"]
        and result["same_day_odds_prediction_input"] is False,
        "V7_BASELINE_SOURCE",
    )
    frame = risk.reference._parquet(
        path / "incumbent.parquet", result["incumbent_sha"], pins
    )
    return result, frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
