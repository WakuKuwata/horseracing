"""Compare alternative ensembles on the adopted 82-tree half-year foundation."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_flat_base_improvement as study
from . import stable_flat_direct_heads_2023_replay as earlier_direct
from . import stable_flat_direct_heads_walkforward as direct

flat, c, policy = study.flat, study.c, study.production
KEYS, HEADS = study.KEYS, study.HEADS
OUT = flat.production.ROOT / "stable-flat-adopted-base-ensembles-20261203-v1"
EARLY = study.OUT.with_name("stable-flat-base-2023-20261203-v1")
YEARS = ("2023", "2024", "2025", "2026")
CURRENT = "small_leaves"
ARMS = {
    **{
        f"{pool}_{model}_{share}": (pool, model, share / 100)
        for pool in ("linear", "geometric")
        for model in ("ordinal_cal", "cumulative_cal")
        for share in (12, 25, 50)
    },
    **{
        f"previous_half_{share}": ("linear", "previous_half", share / 100)
        for share in (12, 25, 50)
    },
    "ordinal_and_previous": ("joint", "ordinal_cal", 0.25),
    "ordinal_open_field_25": ("open", "ordinal_cal", 0.25),
    "ordinal_standout_field_25": ("standout", "ordinal_cal", 0.25),
}


def _source(directory, pins):
    report = flat.production._doc(directory / "report.json", "report_sha", pins)
    registration = flat.production._doc(
        directory / "registration.json", "registration_sha", pins
    )
    c.require(
        report["registration_sha"] == registration["registration_sha"],
        "BASE_ENSEMBLE_REPORT_BINDING",
    )
    return report, registration


def _load_model(directory, files, pins):
    paths = {
        Path(name).name: flat._checked_file(directory / name, sha, pins)
        for name, sha in files.items()
    }
    return lgb.Booster(model_file=str(paths["model.txt"])), c.read(
        paths["model-inputs.json"]
    )


def _prefix(name):
    return [f"{name}_{column}" for column in HEADS]


def _assign(frame, name, values):
    return frame.assign(**dict(zip(_prefix(name), values.T, strict=True)))


def _verify(current, tape):
    np.testing.assert_array_equal(
        current[HEADS], flat._join(current[KEYS], tape, HEADS)[HEADS]
    )


def _earlier_ordinal(metadata, frame, pins):
    fold = next(
        x
        for x in metadata["fits"]
        if x["anchor"] == _anchor(frame.race_date.iloc[0]).isoformat()
    )
    files = {
        Path(name).name: flat._checked_file(earlier_direct.OUT / name, sha, pins)
        for name, sha in fold["hashes"].items()
    }
    spec = c.read(files["halfyear-pl.json"])
    model = [lgb.Booster(model_file=str(files["ordinal.txt"]))]
    scale = c.read(files["ordinal-scale.json"])["scale"]
    return direct._project(
        direct._raw(model, design_matrix(frame, spec), "ordinal"),
        direct._sizes(frame),
        scale,
    )


def _anchor(stamp):
    day = date.fromisoformat(stamp)
    return date(day.year, 1 if day.month <= 6 else 7, 1)


def _periods(rows, morning, anchors):
    for ix, anchor in enumerate(anchors[1:], start=1):
        first = anchor.isoformat()
        last = anchors[ix + 1].isoformat() if ix + 1 < len(anchors) else "2027-01-01"
        for role, frame in (("archive", rows), ("morning", morning)):
            selected = frame.loc[frame.race_date.ge(first) & frame.race_date.lt(last)]
            if len(selected):
                yield role, anchor, anchors[ix - 1], selected


def _mass(probability):
    return np.diff(
        np.column_stack(
            [np.zeros(len(probability)), probability, np.ones(len(probability))]
        ),
        axis=1,
    )


def _ensemble(panel, paired, arm):
    method, name, share = arm
    current = paired[_prefix(CURRENT)].to_numpy(float)
    candidate = paired[_prefix(name)].to_numpy(float)
    if method == "geometric":
        mass = (
            np.maximum(_mass(current), 1e-11) ** (1 - share)
            * np.maximum(_mass(candidate), 1e-11) ** share
        )
        return direct._project(mass, panel.sizes, 1.0)
    if method == "joint":
        return (
            0.625 * current
            + share * candidate
            + 0.125 * paired[_prefix("previous_half")].to_numpy(float)
        )
    if method in ("open", "standout"):
        standout = np.maximum.reduceat(current[:, 0], panel.starts) >= 0.35
        active = (standout if method == "standout" else ~standout)[panel.races, None]
        return current + (share * active) * (candidate - current)
    return (1 - share) * current + share * candidate


def _score(controls, tapes):
    results = {}
    for side, (historical, morning) in controls.items():
        samples = {
            year: historical.loc[historical.race_date.str[:4].eq(year)]
            for year in YEARS
        }
        samples["morning"] = morning
        events = {name: {} for name in ARMS}
        for period, frame in samples.items():
            panel = flat.p.Panel(frame)
            supported = {
                n: v
                for n, v in ARMS.items()
                if v[1] != "cumulative_cal" or period != "2023"
            }
            columns = set(_prefix(CURRENT) + _prefix("previous_half"))
            for _, name, _ in supported.values():
                columns.update(_prefix(name))
            tape = tapes.loc[
                tapes.group.eq("morning" if period == "morning" else "archive")
            ]
            paired = flat._join(panel.rows[KEYS], tape, sorted(columns))
            reference = flat.comparison._vector_scores(
                panel, paired[_prefix(CURRENT)].to_numpy(float)
            )
            for name, arm in supported.items():
                predicted = _ensemble(panel, paired, arm)
                panel.check(predicted)
                events[name][period] = (
                    panel.base,
                    reference,
                    flat.comparison._vector_scores(panel, predicted),
                    panel.days,
                )
        results[side] = {}
        for name, blocks in events.items():
            periods = {k: [k] for k in blocks}
            periods["2024-25"] = ["2024", "2025"]
            periods["archive"] = [y for y in YEARS if y in blocks]
            results[side][name] = {
                period: {
                    ref: flat.comparison._summary(
                        {
                            year: (block[i], block[2], block[3])
                            for year, block in blocks.items()
                        },
                        years,
                    )
                    for i, ref in enumerate(("vs_v16", "vs_small_leaves"))
                }
                for period, years in periods.items()
            }
    return results


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {}
    main, _ = _source(study.OUT, pins)
    early, _ = _source(EARLY, pins)
    old_direct, direct_reg = _source(direct.OUT, pins)
    old_early, _ = _source(earlier_direct.OUT, pins)
    active, controls = flat.production.load(pins)
    c.require(
        early["parents"] == main["report_sha"]
        and direct_reg["production"] == active
        and old_direct["same_day_jra_odds_in_input"] is False
        and old_early["same_day_jra_odds_in_input"] is False
        and main["same_day_odds_mutation_invariance"] is True,
        "BASE_ENSEMBLE_MISMATCH",
    )
    folder = policy.OUTPUT / "2026-07-01" / policy.FLAT_RECIPE["id"]
    production, production_reg = _source(folder, pins)
    research_model = {
        Path(k).name: v for k, v in main["fits"]["2026-07-01"][CURRENT]["files"].items()
    }
    c.require(
        {Path(k).name: v for k, v in production["models"]["flat"]["files"].items()}
        == research_model
        and production_reg["policy"]["flat_recipe"] == policy.FLAT_RECIPE,
        "BASE_ENSEMBLE_ADOPTED_WEIGHTS",
    )
    for file, sha in production["models"]["flat"]["files"].items():
        flat._checked_file(folder / file, sha, pins)
    models = {
        date.fromisoformat(anchor): _load_model(
            study.OUT, parts[CURRENT]["files"], pins
        )
        for anchor, parts in main["fits"].items()
    }
    for month, files in zip((1, 7), early["models"], strict=True):
        models[date(2023, month, 1)] = _load_model(EARLY, files[CURRENT]["files"], pins)
    verified_tapes = {
        "2023": pd.read_parquet(
            flat._checked_file(
                EARLY / "small_leaves.parquet",
                early["predictions_sha"]["small_leaves.parquet"],
                pins,
            )
        ),
        **{
            role: pd.read_parquet(
                flat._checked_file(study.OUT / path, main["prediction_sha"][path], pins)
            )
            for role in ("archive", "morning")
            if (path := f"predictions/{CURRENT}-{role}.parquet")
        },
    }
    direct_tape = pd.read_parquet(
        flat._checked_file(
            direct.OUT / "predictions.parquet", old_direct["prediction_sha"], pins
        )
    )
    early_tape = pd.read_parquet(
        flat._checked_file(
            earlier_direct.OUT / "predictions.parquet",
            old_early["prediction_sha"],
            pins,
        )
    )
    rows, raw_morning, form, archive, manifest, numeric, _, limit = flat._inputs(pins)
    rows = rows.assign(
        **dict(zip(flat.CLOCK, flat._clock_history(rows, form).T, strict=True))
    )
    morning, receipts = flat._clock_morning(
        raw_morning, controls, form, archive, manifest
    )
    config = policy.policy()
    warmup = date(2022, 7, 1)
    contract = production_reg["contracts"]["flat"]
    c.require(contract["numeric"] == numeric + flat.CLOCK, "BASE_ENSEMBLE_FEATURES")
    registration = c.seal(
        {
            "arms": ARMS,
            "fixed_share_for_standout": 0.35,
            "source_sha": c.file_sha(Path(__file__)),
            "adopted_base_report_sha": production["report_sha"],
            "initial_previous_half_anchor": warmup.isoformat(),
            "evidence": pins,
            "same_day_jra_odds_in_input": False,
            "retrospective_input_limit": limit,
            "development": "2024-25 only, all three point metrics must improve on each surface",
            "confirm": "2026 signed archive and saved actual 09:00, with earlier 2023 diagnostic if components exist",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    train, tune = policy._split(
        rows, "flat", policy.period(warmup, config), config, rows.race_date.max()
    )
    prior, prior_spec = policy._fit_flat(train, tune, contract, warmup)
    model_path = store.write_bytes(
        "warm-up/model.txt", prior.model_to_string().encode()
    )
    spec_path = store.write_json("warm-up/model-inputs.json", prior_spec)
    models[warmup] = lgb.Booster(model_file=str(model_path)), prior_spec
    parts = []
    for role, anchor, previous, frame in _periods(rows, morning, sorted(models)):
        value = study._predict(models[anchor][0], frame, models[anchor][1])
        older = study._predict(models[previous][0], frame, models[previous][1])[
            HEADS
        ].to_numpy(float)
        if role == "morning" or anchor.year in (2023, 2026):
            _verify(value, verified_tapes["2023" if anchor.year == 2023 else role])
        if role == "morning":
            mutated = frame.assign(**direct.ODDS)
            for chosen, probabilities in ((anchor, value[HEADS]), (previous, older)):
                np.testing.assert_array_equal(
                    probabilities,
                    study._predict(models[chosen][0], mutated, models[chosen][1])[
                        HEADS
                    ],
                )
        portion = _assign(value[KEYS], CURRENT, value[HEADS].to_numpy(float))
        portion = _assign(portion, "previous_half", older)
        if anchor.year == 2023:
            ordinal = _earlier_ordinal(old_early, frame, pins)
            names = _prefix("base") + _prefix("mix")
            matched = flat._join(frame[KEYS], early_tape, names)
            np.testing.assert_array_equal(
                0.75 * matched[_prefix("base")].to_numpy(float) + 0.25 * ordinal,
                matched[_prefix("mix")].to_numpy(float),
            )
            portion = _assign(portion, "ordinal_cal", ordinal)
        else:
            portion = flat._join(
                portion,
                direct_tape.loc[direct_tape.group.eq(role)],
                _prefix("ordinal_cal") + _prefix("cumulative_cal"),
            )
        parts.append(portion.assign(group=role))
        print(anchor, role, len(portion), flush=True)
    predictions = pd.concat(parts, ignore_index=True)
    results = _score(controls, predictions)
    supported = [
        name
        for name in ARMS
        if all(
            results[side][name]["2024-25"]["vs_small_leaves"]["all_three_improved"]
            for side in controls
        )
    ]
    confirmed = [
        name
        for name in supported
        if all(
            results[side][name][period]["vs_small_leaves"]["all_three_improved"]
            for side in controls
            for period in ("2026", "morning")
        )
    ]
    path = store.write_parquet("component-predictions.parquet", predictions)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "prediction_sha": c.file_sha(path),
                "warmup_files": {
                    str(p.relative_to(store.root)): c.file_sha(p)
                    for p in (model_path, spec_path)
                },
                "additional_full_tree_fits": 1,
                "candidate_count": len(ARMS),
                "out_of_time_development_supported": supported,
                "confirmed_all_three": confirmed,
                "saved_morning_original_receipts": receipts,
                "same_day_jra_odds_in_input": False,
                "additional_model_evidence": pins,
                "results": results,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUT)
    print(run(cli.parse_args().output), flush=True)
