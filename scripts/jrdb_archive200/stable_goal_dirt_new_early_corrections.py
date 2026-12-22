"""Build a signed chronological v4–v7 dirt bank for the fixed peer model."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_archived_adoption as vintage
from . import stable_dirt_distance_release as distance
from . import stable_dirt_season_shadow as season
from . import stable_goal_dirt_new_peer_composition as peer


c, flat = peer.c, peer.flat
KEYS, LABELS, HEADS = peer.KEYS, peer.LABELS, peer.HEADS
WARMUP = 2018
YEARS = (WARMUP, *peer.HOLDOUT_YEARS)
OUT = peer.OUT.with_name("stable-goal-dirt-new-peer-early-corrections-20261205-v1")
STAGES = ("raw", "v4", "v5", "v6", "v7")


def columns(stage, arm):
    return [f"{stage}_{arm}_{head}" for head in HEADS]


def _counts(rows):
    return {
        "runners": len(rows),
        "races": int(rows.race_id.nunique()),
        "days": int(rows.race_date.nunique()),
        "from": str(rows.race_date.min()),
        "through": str(rows.race_date.max()),
    }


def _warmup_roster(training, manifest, pins):
    sources = manifest["years"][str(WARMUP)]["files"]
    labels = pd.read_parquet(
        peer._file(peer.LONG, sources, "labels", pins),
        columns=[*KEYS, *LABELS, "training_eligible"],
    )
    form = pd.read_parquet(
        peer._file(peer.LONG, sources, "features", pins),
        columns=[*KEYS, "track_code", "entry_status"],
    )
    expected = form.loc[form.track_code.eq(2) & form.entry_status.eq("started"), KEYS]
    labels = flat._join(expected, labels, [*LABELS, "training_eligible"])
    labels = labels.loc[labels.training_eligible & labels.place_training_eligible]
    native = training.loc[
        training.race_date.str.startswith(str(WARMUP)) & training.track_code.eq(2)
    ]
    compared = labels.merge(
        native, on=KEYS, suffixes=("_signed", ""), validate="one_to_one"
    )
    sizes = compared.groupby("race_id").size()
    complete = sizes.index[
        sizes.eq(expected.groupby("race_id").size().reindex(sizes.index))
    ]
    warm = flat._order(compared.loc[compared.race_id.isin(complete)])
    for label in set(LABELS).intersection(native.columns):
        pd.testing.assert_series_equal(
            warm[label], warm[f"{label}_signed"], check_dtype=False, check_names=False
        )
    quarters = warm.groupby(pd.PeriodIndex(warm.race_date, freq="Q"))
    c.require(
        len(quarters) == 4
        and warm.field_size.eq(
            warm.groupby("race_id").horse_id.transform("size")
        ).all(),
        "DIRT_PEER_EARLY_WARMUP_INCOMPLETE",
    )
    inputs = list(dict.fromkeys([*native.columns, *LABELS]))
    return warm[inputs], {str(q): _counts(rows) for q, rows in quarters}


def _specialist_inputs(pins):
    read = flat.production._doc
    old = vintage.mix.release.EVIDENCE
    release = read(old / "report.json", "report_sha", pins)
    rel = "2026/models/all_dirt/existing/joint/inputs.json"
    spec = c.read(flat._checked_file(old / rel, release["output_pins"][rel], pins))
    accuracy = vintage.t.a
    raw, form, original, _, _, sources = accuracy._read_inputs()
    pins.update(sources)
    until = f"{YEARS[-1] + 1}-01-01"
    raw = raw.loc[raw.race_date.lt(until)].reset_index(drop=True)
    form = form.loc[form.race_date.lt(until)].reset_index(drop=True)
    inputs, groups = accuracy._feature_groups(raw, form)
    experience = vintage.t.s._prior_experience(inputs, form)
    numeric = (
        original["numeric"]
        + [
            name
            for group in accuracy.FAMILIES["combined_jrdb"]
            for name in groups[group]
        ]
        + experience.columns.tolist()
    )
    categorical = original["categorical"]
    c.require(
        numeric == spec["numeric"]
        and categorical == spec["categorical"]
        and not set(numeric + categorical).intersection(
            (*LABELS, *peer.parent.ODDS_PROBES)
        ),
        "DIRT_PEER_EARLY_SPECIALIST_INPUTS",
    )
    selected = list(
        dict.fromkeys([*vintage.c.KEYS, *vintage.c.LABELS, *numeric, *categorical])
    )
    rows = pd.concat([inputs, experience], axis=1).loc[
        inputs.track_code.eq(2), selected
    ]
    return flat._order(rows), spec, int(accuracy.LAG)


def _context(store):
    read, table = flat.production._doc, flat.production._table
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (
            peer,
            vintage,
            vintage.previous,
            vintage.t.a,
            vintage.t.s,
            distance,
            season,
        )
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    initial = read(peer.OUT / "registration.json", "registration_sha", pins)
    report = read(peer.OUT / "report.json", "report_sha", pins)
    c.require(
        report["registration_sha"] == initial["registration_sha"]
        and report["saved_morning_used"] is False
        and initial["candidate_blind_window"] == ["2019-01-01", "2021-01-01"],
        "DIRT_PEER_EARLY_ORIGINAL_LOCK",
    )
    # Read only heldout runner fields, never its report metrics as an input to the graph.
    raw = table(peer.OUT / "heldout.parquet", report["files"]["heldout.parquet"], pins)
    raw = flat._order(raw)
    inputs = read(peer.fitting.OUT / "inputs.json", "inputs_sha", pins)
    training_path = peer.fitting.OUT / "training_full.parquet"
    training = table(training_path, inputs["files"][training_path.name], pins)
    training = flat._order(training.loc[training.race_date.lt(f"{WARMUP + 1}-01-01")])
    archive = read(peer.LONG / "manifest.json", "manifest_sha", pins)
    warm, quarters = _warmup_roster(training, archive, pins)
    specialists, specialist_spec, feature_lag = _specialist_inputs(pins)
    c.require(feature_lag >= 7, "DIRT_PEER_EARLY_HISTORY_AVAILABILITY")
    case_keys = flat._order(pd.concat([warm[KEYS], raw[KEYS]], ignore_index=True))
    lower_case = case_keys.merge(
        specialists, on=KEYS, how="left", validate="one_to_one"
    )
    c.require(
        lower_case.track_code.eq(2).all()
        and lower_case.field_size.eq(
            lower_case.groupby("race_id").horse_id.transform("size")
        ).all(),
        "DIRT_PEER_EARLY_SPECIALIST_ROSTER_MISMATCH",
    )
    config = peer.parent.train.policy()
    contract = peer.parent.train._contracts(pins, flat_recipe=config["flat_recipe"])[
        "flat"
    ]
    stamps = [
        peer.parent.train.period(date(WARMUP, month, 1), config) for month in (1, 7)
    ]
    annual = {}
    for year, cards in lower_case.groupby(lower_case.race_date.str[:4]):
        first = date.fromisoformat(cards.race_date.min())
        older = specialists.loc[
            specialists.race_date.str[:4].astype(int).between(2016, int(year) - 2)
        ]
        cutoff = min(date(int(year) - 1, 12, 31), first - timedelta(days=8))
        newer = specialists.loc[specialists.race_date.le(cutoff.isoformat())]
        c.require(
            older.race_date.min().startswith("2016")
            and older.race_date.max().startswith(str(int(year) - 2))
            and newer.race_date.max().startswith(str(int(year) - 1)),
            "DIRT_PEER_EARLY_SPECIALIST_TRAINING_BOUNDS",
        )
        annual[year] = {
            "targets": _counts(cards),
            "old_fit_available": _counts(older),
            "previous_season_fit_available": _counts(newer),
            "previous_season_cutoff": cutoff.isoformat(),
        }
    registration = c.seal(
        {
            "original_registration_sha": initial["registration_sha"],
            "original_report_sha": report["report_sha"],
            "candidate_blind_window": initial["candidate_blind_window"],
            "uses_saved_morning": False,
            "warmup_only": quarters,
            "warmup_halfyear_fits": stamps,
            "upper_boundary": "This only computes through v7. An upper-layer chronological archive projection must separately be frozen and verified before evaluating production-corrected adoption.",
            "stages": {
                "v3": "Turf only, passes dirt raw unchanged.",
                "v4": "Published original 50-tree specialist; predicted once per year by the annual vintage recipe, through y−2. Mix 25 percent with each arm's raw.",
                "v5": "Published distance bands and exact v4 algebra; 25/50/50 specialist weight.",
                "v6": "Published 12.5 percent update toward prior-season 50-tree specialist blended at the same distance weights. Each specialist fits on only strictly preceding labels.",
                "v7": "Turf only, passes dirt v6 unchanged.",
            },
            "source_history_lag_days": feature_lag,
            "actual_published_vintage_claimed": False,
            "specialists_and_targets": annual,
            "sources": pins.copy(),
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    return (
        registration,
        raw,
        warm,
        training,
        specialists,
        specialist_spec,
        contract,
        config,
        pins,
    )


def register(output):
    store = ArtifactStore(output.resolve())
    _context(store)
    return store.root / "registration.json"


def _warmup_fit(store, warm, training, config, contract, stamps, pins):
    train = peer._project_verified(training)
    rows = peer._project_verified(warm)
    next_spec = {**contract, "numeric": [*contract["numeric"], *peer.FEATURES]}
    tapes, receipts = [], {}
    for rules in stamps:
        stamp = rules["anchor"]
        anchor = date.fromisoformat(stamp)
        learn, calibrate = peer.parent.train._split(
            train, "flat", rules, config, train.race_date.max()
        )
        models = {
            peer.CONTROL: peer._fit_components(
                learn, calibrate, contract, anchor, pins
            ),
            peer.CANDIDATE: peer._fit_components(
                learn, calibrate, next_spec, anchor, pins
            ),
        }
        target = peer.fitting._rows_for_fold(rows, rules)
        tape = peer._predict(target, models)
        pd.testing.assert_frame_equal(
            tape,
            peer._predict(target.assign(**peer.parent.ODDS_PROBES), models),
            check_exact=True,
        )
        tapes.append(tape)
        receipts[stamp] = {
            "learning": _counts(learn),
            "calibration": _counts(calibrate),
            "forecast": _counts(tape),
            "files": {
                arm: peer.parent._weights_files(
                    store,
                    stamp,
                    arm,
                    {name: ([model], spec) for name, (model, spec) in fits.items()},
                )
                for arm, fits in models.items()
            },
        }
        print(stamp, "warmup foundations sealed", len(tape), flush=True)
    return flat._order(pd.concat(tapes, ignore_index=True)), receipts


def _to_stages(values, first, newer, metres):
    surface = vintage.mix.release
    bands = np.searchsorted(distance.LIMITS, metres, side="left")
    weights = np.asarray(distance.WEIGHTS)[bands, None]
    v4 = (1 - surface.WEIGHT) * values + surface.WEIGHT * first
    v5 = v4.copy()
    apply = weights[:, 0] != surface.WEIGHT
    factor = weights[apply] / surface.WEIGHT - 1
    v5[apply] = np.maximum.accumulate(
        np.clip(v4[apply] + (v4[apply] - values[apply]) * factor, 0, 1), axis=1
    )
    v6 = season._blend(v5, values, newer, metres)
    return {"raw": values, "v4": v4, "v5": v5, "v6": v6, "v7": v6}


def _lower_fit(store, rows, tape, spec, year):
    target = tape[KEYS].merge(rows, on=KEYS, validate="one_to_one")
    pd.testing.assert_frame_equal(
        tape[KEYS], target[KEYS], check_dtype=False, check_exact=True
    )
    first = date.fromisoformat(target.race_date.min())
    cutoff = min(date(year - 1, 12, 31), first - timedelta(days=8)).isoformat()
    former, former_spec, former_fit = vintage._specialist(
        rows, target, year, spec, store.root / "lower" / str(year) / "older"
    )
    updates, updated_spec, updated_fit = vintage.previous._fit(
        rows.loc[rows.race_date.le(cutoff)],
        year,
        first.isoformat(),
        spec,
        ArtifactStore(store.root / "lower" / str(year) / "season"),
    )
    c.require(
        former_fit["last_day"].startswith(str(year - 2))
        and updated_fit["last_training_day"] <= cutoff,
        "DIRT_PEER_EARLY_SPECIALIST_TRAINING_LEAKAGE",
    )
    sizes = vintage.refine.prev._fast_layout(target)[0]
    metres = target.distance.to_numpy(dtype=int)
    source = vintage.mix.release

    def predict(card):
        estimates = []
        for model, contract in (
            (former, former_spec),
            (updates[vintage.previous.SCHEME], updated_spec),
        ):
            scores = vintage.residual._raw(
                model, card, contract
            ) + vintage.refine._offset(card)
            estimates.append(
                vintage.refine._marginals(scores, sizes, source.TEMPERATURES)
            )
        return estimates

    old, newer = predict(target)
    mutated = predict(target.assign(**peer.parent.ODDS_PROBES))
    np.testing.assert_array_equal(old, mutated[0])
    np.testing.assert_array_equal(newer, mutated[1])
    vectors = {"older_specialist": old, "updated_specialist": newer}
    out = tape[[*KEYS, *LABELS]].copy()
    for name, values in vectors.items():
        out[[f"{name}_{head}" for head in HEADS]] = values
    for arm in peer.ARMS:
        raw = tape[[f"{arm}_{head}" for head in HEADS]].to_numpy(float)
        for stage, values in _to_stages(raw, old, newer, metres).items():
            c.require(
                np.isfinite(values).all() and (np.diff(values, axis=1) >= -1e-12).all(),
                "DIRT_PEER_EARLY_INVALID_PROBABILITIES",
            )
            out[columns(stage, arm)] = values
    return out, {"older_fit": former_fit, "previous_season_fit": updated_fit}


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    reg, raw, warm, training, specialists, spec, contract, config, pins = _context(
        store
    )
    warm_tape, warm_fits = _warmup_fit(
        store, warm, training, config, contract, reg["warmup_halfyear_fits"], pins
    )
    all_rosters = flat._order(pd.concat([warm_tape, raw], ignore_index=True))
    results, models = {}, {}
    for year, cards in all_rosters.groupby(all_rosters.race_date.str[:4]):
        projected, models[year] = _lower_fit(
            store, specialists, cards.reset_index(drop=True), spec, int(year)
        )
        path = store.write_parquet(f"v7-{year}.parquet", projected)
        results[path.name] = c.file_sha(path)
        print(year, "lower stages sealed", len(projected), flush=True)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "warmup_foundations": warm_fits,
                "annual_specialists": models,
                "allows_upper_stage_replay": True,
                "uses_saved_morning": False,
                "same_day_odds_mutation_bitwise": True,
                "production_changed": False,
                "files": results,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "run"))
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print({"register": register, "run": run}[args.action](args.output), flush=True)
