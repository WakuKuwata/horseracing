"""Build preceding-year turf v16 vintages and expose signed morning comparison vectors."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_clock_profile_release as engine
from . import stable_v15_research_baseline as earlier

p, c, ROOT, serving = earlier.p, earlier.c, earlier.ROOT, earlier.serving
KEYS, HEADS, LABELS, COLS = earlier.KEYS, earlier.HEADS, earlier.LABELS, earlier.COLS
SURFACES, YEARS = earlier.SURFACES, earlier.YEARS
DIRECTORY = ROOT / "stable-v16-research-baseline-20261202-v1"
RECEIPT = (
    serving.artifact_root(c.ROOT)
    / "deployment/turf-clock-profile-20261202-v1/receipt.json"
)
_doc, _table = earlier._doc, earlier._table
r = engine.research


def _active(pins):
    receipt = _doc(RECEIPT, "receipt_sha", pins)
    meeting = date.fromisoformat(receipt["effective_date"])
    active = serving.release_for(c.ROOT, meeting, now=datetime.now(UTC))
    c.require(
        active == receipt["scheduled"]["flat"]
        and active["model_version"] == engine.MODEL
        and receipt["including_same_day_odds_as_probability_input"] is False,
        "V16_VINTAGE_ACTIVE_MODEL",
    )
    return active, receipt


def _sources(active, pins):
    manifest = _doc(engine.release_path(c.ROOT), "release_sha", pins)
    c.require(manifest["release_sha"] == active["release_sha"], "V16_VINTAGE_RELEASE")
    files, coeff, _ = engine.verify_release(c.ROOT, manifest)
    for name, path in files.items():
        pins[str(path)] = manifest["files"][name]
    signed = pd.read_parquet(files[engine.PREDICTIONS_FILE])
    older_path = earlier.DIRECTORY / "report.json"
    older = _doc(older_path, "report_sha", pins)
    c.require(
        older["flat_release_sha"] == manifest["parent_release_sha"]
        and older["same_day_win_place_odds_prediction_input"] is False,
        "V16_VINTAGE_PARENT",
    )
    results = {}
    for side in SURFACES:
        name = f"{side}-archive.parquet"
        history = _table(
            older_path.with_name(name), older["output_file_sha"][name], pins
        )
        saved = earlier.precedent._order(signed.loc[signed.surface.eq(side)])
        older_am = f"{side}-morning.parquet"
        previous = _table(
            older_path.with_name(older_am), older["output_file_sha"][older_am], pins
        )
        pd.testing.assert_frame_equal(saved[KEYS], previous[KEYS], check_dtype=False)
        np.testing.assert_array_equal(
            saved[[f"v15_{h}" for h in HEADS]].to_numpy(), previous[HEADS].to_numpy()
        )
        live = saved[[*KEYS, *LABELS]].assign(
            **{h: saved[f"candidate_{h}"] for h in HEADS}
        )
        c.require(
            not set(history.race_id) & set(live.race_id)
            and history.race_date.max() < live.race_date.min()
            and live.race_id.nunique() == {"turf": 56, "dirt": 60}[side],
            "V16_VINTAGE_MORNING_FIELDS",
        )
        if side == "dirt":
            np.testing.assert_array_equal(
                live[HEADS].to_numpy(), previous[HEADS].to_numpy()
            )
        results[side] = history, live
    return results, coeff, manifest


def _clock_inputs(manifest, pins):
    form_seal, path = engine._archive(c.ROOT, manifest["history_release_sha"])
    pins[str(path.with_name("manifest.json"))] = c.file_sha(
        path.with_name("manifest.json")
    )
    pins[str(path)] = form_seal["files"][path.name]
    raw = pd.read_parquet(
        path,
        columns=engine.HISTORY_COLUMNS,
        filters=[("race_date", ">=", "2020-07-01")],
    )
    source = p.forecast.dirt.t.HISTORY
    parent = _doc(earlier.DIRECTORY / "report.json", "report_sha", pins)
    c.require(
        c.file_sha(source) == parent["input_sha"][str(source)],
        "V16_VINTAGE_CURRENT_CARDS",
    )
    pins[str(source)] = parent["input_sha"][str(source)]
    cards = pd.read_parquet(
        source,
        columns=[*KEYS, *r.CARD],
        filters=[("track_code", "==", 1), ("race_date", ">=", "2022-01-01")],
    )
    return raw, cards


def _annual(turf, coefficient, manifest, pins):
    raw, cards = _clock_inputs(manifest, pins)
    panel = p.Panel(turf)
    aligned = r._attach(panel, cards, "turf")
    design = r._features(panel, aligned, r._facts(raw))[engine.RECIPE["half_life"]][
        engine.RECIPE["family"]
    ]
    reference_path = ROOT / "stable-v15-clock-cutoff-profiles-20261202-v1/report.json"
    evidence = _doc(reference_path, "report_sha", pins)
    tape = _table(
        reference_path.with_name("turf-frozen-predictions.parquet"),
        evidence["results"]["turf"]["prediction_sha"],
        pins,
    )
    c.require(
        evidence["release_sha"] == manifest["parent_release_sha"]
        and engine.RULE in evidence["results"]["turf"]["frozen_pass"],
        "V16_VINTAGE_TRIAL_RECIPE",
    )
    previous = turf.loc[turf.race_date.str.startswith("2022"), COLS]
    assembled = [previous]
    details = {
        "2022": {
            "role": "parent-only warm-up",
            "races": int(previous.race_id.nunique()),
        }
    }
    for year in YEARS[1:]:
        train_mask = panel.days < year
        test_mask = np.char.startswith(panel.days.astype(str), year)
        train = r.scoring._subset(panel, train_mask)
        test = r.scoring._subset(panel, test_mask)
        c.require(train.days.max() < test.days.min(), "V16_VINTAGE_PRIOR_FOLD")
        fitted = r.scoring._fit(
            train,
            design[train_mask[panel.races]],
            "runner_calibrated",
            engine.RECIPE["penalty"],
        )
        if year == "2026":
            np.testing.assert_allclose(fitted, coefficient, atol=3e-12, rtol=0)
            fitted = coefficient
        changed, held, count = engine.apply(
            test.rows[KEYS].merge(cards, on=KEYS, how="left", validate="one_to_one"),
            test.sizes,
            test.p,
            r._facts(raw.loc[raw.race_date.le(str(test.days.max()))]),
            fitted,
        )
        c.require(not held and count > 0, "V16_VINTAGE_PREDICT_HOLD")
        check = tape.loc[tape.cohort.eq(year)].reset_index(drop=True)
        pd.testing.assert_frame_equal(test.rows[KEYS], check[KEYS], check_dtype=False)
        expected = check[[f"{engine.RULE}_{h}" for h in HEADS]].to_numpy()
        max_gap = float(np.max(np.abs(expected - changed)))
        c.require(max_gap < 1e-12, "V16_VINTAGE_RESEARCH_VECTOR_PARITY")
        assembled.append(
            test.rows[COLS].assign(**dict(zip(HEADS, changed.T, strict=True)))
        )
        details[year] = {
            "races": len(test.sizes),
            "changed": count,
            "fit_through": str(train.days.max()),
            "first_day": str(test.days.min()),
            "last_day": str(test.days.max()),
            "max_research_vector_gap": max_gap,
        }
        print(year, details[year], flush=True)
    return pd.concat(assembled, ignore_index=True), details


def load(pins, directory=DIRECTORY):
    active, receipt = _active(pins)
    path = Path(directory) / "report.json"
    report = _doc(path, "report_sha", pins)
    c.require(
        report["flat_release_sha"] == active["release_sha"]
        and report["deployment_receipt_sha"] == receipt["receipt_sha"]
        and report["same_day_odds_probability_input"] is False,
        "V16_VINTAGE_LOAD_BINDING",
    )
    frames = {
        side: tuple(
            _table(
                path.with_name(f"{side}-{role}.parquet"),
                report["output_file_sha"][f"{side}-{role}.parquet"],
                pins,
            )
            for role in ("archive", "morning")
        )
        for side in SURFACES
    }
    return active, frames


@threadpool_limits.wrap(limits=1)
def prepare(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(m)): c.file_sha(Path(m))
        for m in (__file__, engine.__file__, r.__file__, earlier.__file__)
    }
    active, receipt = _active(pins)
    frames, coefficient, manifest = _sources(active, pins)
    revised, context = _annual(frames["turf"][0], coefficient, manifest, pins)
    output = {}
    for side, (archive, morning) in frames.items():
        history = revised if side == "turf" else archive
        for role, frame in (("archive", history), ("morning", morning)):
            panel = p.Panel(frame)
            name = f"{side}-{role}.parquet"
            output[name] = c.file_sha(store.write_parquet(name, panel.rows[COLS]))
    return store.write_json(
        "report.json",
        c.seal(
            {
                "flat_release_sha": active["release_sha"],
                "deployment_receipt_sha": receipt["receipt_sha"],
                "input_sha": pins,
                "output_file_sha": output,
                "same_day_odds_probability_input": False,
                "turf_folds": context,
                "basis": "Exact installed v16 saved original mornings. Turf 2023–26 reuses v16 production transformation "
                "and prior-year-only coefficients, with actual deployed coefficient in 2026. 2022 parent v15 is warm-up only. "
                "Dirt v16 remains the inherited v15 recipe.",
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DIRECTORY)
    print(prepare(parser.parse_args().output), flush=True)
