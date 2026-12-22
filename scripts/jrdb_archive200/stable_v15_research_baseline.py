"""Reconstruct chronological v15 recipes and publish the exact signed morning baseline."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_connection_release as deployed
from . import stable_v14_conditional_order as precedent

p, c, ROOT = precedent.p, precedent.c, precedent.ROOT
KEYS, HEADS, LABELS = precedent.KEYS, precedent.HEADS, precedent.LABELS
COLS = [*KEYS, *LABELS, *HEADS]
SURFACES, YEARS = ("turf", "dirt"), tuple(str(y) for y in range(2022, 2027))
DIRECTORY = ROOT / "stable-v15-research-baseline-20261202-v1"
RECEIPT = (
    serving.artifact_root(c.ROOT)
    / "deployment/turf-connection-20261202-v1/receipt.json"
)
NATIVE_FIELDS = ("track_code", "jockey_id", "trainer_id")


def _doc(path, field, pins):
    return precedent._document(path, field, pins)


def _table(path, expected, pins):
    return precedent.prior._table(path, expected, pins)


def _active(pins):
    receipt = _doc(RECEIPT, "receipt_sha", pins)
    meeting = date.fromisoformat(receipt["effective_date"])
    active = serving.release_for(c.ROOT, meeting, now=datetime.now(UTC))
    c.require(
        active == receipt["scheduled"]["flat"]
        and active["model_version"] == deployed.MODEL
        and receipt["including_same_day_odds_as_probability_input"] is False,
        "V15_VINTAGE_ACTIVE_MODEL",
    )
    return active, receipt


def _source(pins, active):
    new_path = serving.turf_connection_release_path(c.ROOT)
    release = _doc(new_path, "release_sha", pins)
    c.require(
        release["release_sha"] == active["release_sha"]
        and release["target_market_prices_used"] is False,
        "V15_VINTAGE_RELEASE",
    )
    files, signed_fit, proof = deployed.verify_release(c.ROOT, release)
    for name, path in files.items():
        pins[str(path)] = release["files"][name]
    signed = _table(
        files[deployed.PREDICTIONS_FILE],
        release["files"][deployed.PREDICTIONS_FILE],
        pins,
    )
    parent = _doc(
        serving.turf_matchup_amplified_release_path(c.ROOT), "release_sha", pins
    )
    previous_report = _doc(precedent.prior.TURF / "report.json", "report_sha", pins)
    native = p.forecast.dirt.t.HISTORY
    digest = c.file_sha(native)
    c.require(
        digest == previous_report["source_sha"][str(native)], "V15_VINTAGE_CARD_ORIGIN"
    )
    pins[str(native)] = digest
    cards = pd.read_parquet(
        native,
        columns=[*KEYS, *NATIVE_FIELDS],
        filters=[
            ("track_code", "==", 1),
            ("race_date", ">=", "2022"),
        ],
    )
    result = {}
    for surface, root in (
        ("turf", precedent.prior.TURF),
        ("dirt", precedent.prior.DIRT),
    ):
        evidence = _doc(root / "report.json", "report_sha", pins)
        c.require(
            set(evidence["annual_training"]) == set(YEARS)
            and evidence["same_day_odds_used"] is False,
            "V15_VINTAGE_UPSTREAM",
        )
        csv = root / "predictions.parquet"
        archived = precedent._order(
            _table(csv, evidence["output_file_sha"][csv.name], pins)
        )
        expected_release = (
            parent["grandparent_release_sha"]
            if surface == "turf"
            else parent["parent_release_sha"]
        )
        observed_release = evidence[
            "flat_release_sha" if surface == "turf" else "release_sha"
        ]
        c.require(observed_release == expected_release, "V15_VINTAGE_ANCESTOR")
        p13, p12 = (
            archived[[f"{prefix}_{h}" for h in HEADS]].to_numpy(float)
            for prefix in ("candidate", "baseline")
        )
        labels = [*KEYS, *LABELS]
        if surface == "turf":
            turf = archived[labels].merge(
                cards, on=KEYS, how="left", validate="one_to_one"
            )
            c.require(turf.track_code.eq(1).all(), "V15_VINTAGE_CARD_COVERAGE")
            sizes = turf.groupby(KEYS[:2], sort=False, observed=True).size().to_numpy()
            prior, fallback, _ = deployed.amplified.apply(turf, sizes, p13, p12)
            c.require(not fallback, "V15_VINTAGE_V14_ANCESTOR")
        else:
            turf, prior = archived[labels], p13
        history = turf.assign(**dict(zip(HEADS, prior.T, strict=True)))
        morning = precedent._order(signed.loc[signed.surface.eq(surface)])
        values = morning[labels].assign(**{h: morning[f"candidate_{h}"] for h in HEADS})
        c.require(
            not set(history.race_id) & set(values.race_id)
            and values.race_id.nunique() == {"turf": 56, "dirt": 60}[surface]
            and history.race_date.max() < values.race_date.min(),
            "V15_VINTAGE_MORNING_COVERAGE",
        )
        result[surface] = history, values
    return result, signed_fit, proof


def _rolling(rows, signed_fit, release_evidence):
    panels = {y: p.Panel(rows.loc[rows.race_date.str.startswith(y)]) for y in YEARS}
    ledger = rows[deployed.LEDGER_COLUMNS]
    designs = {
        y: precedent.prior._center(
            panels[y],
            deployed._signals(
                panels[y].rows,
                ledger.loc[ledger.race_date.str[:4].le(y)],
                deployed.RECIPE["half_life"],
            ),
        )
        for y in YEARS[:-1]
    }
    result = [panels["2022"].rows[COLS]]
    metadata = {
        "2022": {"role": "warmup_parent_v14", "races": len(panels["2022"].sizes)}
    }
    for k, year in enumerate(YEARS[1:], 1):
        years = YEARS[:k]
        prior = ledger.loc[ledger.race_date.str[:4].isin(years)]
        train = p.Panel(rows.loc[rows.race_date.str[:4].isin(years)])
        target = panels[year]
        c.require(
            train.days.max() == prior.race_date.max() < target.days.min(),
            "V15_VINTAGE_PRIOR_YEAR",
        )
        coefficient = deployed.research.scores._fit(
            train,
            np.concatenate([designs[y] for y in years]),
            "runner_calibrated",
            deployed.RECIPE["penalty"],
        )
        if year == "2026":
            np.testing.assert_allclose(coefficient, signed_fit, atol=3e-12, rtol=0)
            c.require(
                prior.race_date.max() == release_evidence["history_last_day"]
                and len(prior) == release_evidence["ledger_rows"],
                "V15_VINTAGE_LEDGER_PARITY",
            )
        revised, unavailable, changed = deployed.apply(
            target.rows, target.sizes, target.p, prior, coefficient
        )
        c.require(not unavailable and changed > 0, "V15_VINTAGE_APPLY_COVERAGE")
        result.append(
            target.rows[COLS].assign(**dict(zip(HEADS, revised.T, strict=True)))
        )
        metadata[year] = {
            "races": len(target.sizes),
            "changed": changed,
            "first_day": str(target.days.min()),
            "last_day": str(target.days.max()),
            "fit_and_history_through": str(prior.race_date.max()),
        }
        print(year, metadata[year], flush=True)
    return pd.concat(result, ignore_index=True), metadata


def load(pins, directory=DIRECTORY):
    active, receipt = _active(pins)
    path = Path(directory) / "report.json"
    report = _doc(path, "report_sha", pins)
    c.require(
        report["flat_release_sha"] == active["release_sha"]
        and report["deployment_receipt_sha"] == receipt["receipt_sha"]
        and report["same_day_win_place_odds_prediction_input"] is False,
        "V15_VINTAGE_OUTPUT_SOURCE",
    )
    frames = {
        key: tuple(
            _table(
                path.with_name(f"{key}-{role}.parquet"),
                report["output_file_sha"][f"{key}-{role}.parquet"],
                pins,
            )
            for role in ("archive", "morning")
        )
        for key in SURFACES
    }
    return active, frames


@threadpool_limits.wrap(limits=1)
def prepare(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): c.file_sha(Path(__file__))}
    active, receipt = _active(pins)
    sources, estimator, evidence = _source(pins, active)
    historic, chronology = _rolling(sources["turf"][0], estimator, evidence)
    registered = {
        "turf": (historic, sources["turf"][1]),
        "dirt": tuple(table[COLS] for table in sources["dirt"]),
    }
    paths = {}
    counts = {}
    for surface, frames in registered.items():
        counts[surface] = {}
        for role, table in zip(("archive", "morning"), frames, strict=True):
            name = f"{surface}-{role}.parquet"
            panel = p.Panel(table)
            paths[name] = c.file_sha(store.write_parquet(name, panel.rows[COLS]))
            counts[surface][role] = {
                y: int(np.char.startswith(panel.days.astype(str), y).sum())
                for y in YEARS
            }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "flat_release_sha": active["release_sha"],
                "deployment_receipt_sha": receipt["receipt_sha"],
                "turf_historical_folds": chronology,
                "race_counts": counts,
                "input_sha": pins,
                "output_file_sha": paths,
                "same_day_win_place_odds_prediction_input": False,
                "basis": "Signed v15 exact saved mornings. Historical turf uses released v15 recipe and preceding-calendar-year frozen ledger/refit; "
                "2026 coefficients match release. The 2022 parent-only v14 warmup is not a test cohort. Historical dirt uses unchanged recipe.",
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DIRECTORY)
    print(prepare(parser.parse_args().output), flush=True)
