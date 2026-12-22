"""Recreate early dirt correction coefficients with nested archive-only fits."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_draw_release as draw
from . import stable_dirt_opponent_release as opponent
from . import stable_dirt_opponent_weight_release as weighting
from . import stable_dirt_pace_release as pace
from . import stable_goal_dirt_new_early_corrections as lower
from . import stable_recent_teacher_flat_release as recent
from . import stable_trip_incident_unseen_2023 as incident
from . import stable_v7_dirt_feature_combinations as draw_study
from . import stable_v7_feature_residual as residual
from . import stable_v9_dirt_weight_older as preparation


c, flat, peer = lower.c, lower.flat, lower.peer
KEYS, LABELS, HEADS = lower.KEYS, lower.LABELS, lower.HEADS
OUT = lower.OUT.with_name("stable-goal-dirt-new-peer-early-full-correction-20261205-v1")
LAYERS = (("v7", "v8"), ("v8", "v9"), ("v9", "v12"), ("v12", "v13"))
PACE_PENALTY = 0.04
LAG = 8
ANALOGUE_START = date(2016, 1, 1)
FORECAST_THROUGH = date(2020, 12, 27)
CARD_COLS = [*KEYS, "track_code", "distance", *pace.RAW_FEATURES]


def _path(path, pins):
    pins[str(path)] = c.file_sha(path)
    return path


def _count(rows):
    return {} if rows.empty else lower._counts(rows)


def _contexts(tapes):
    warm = tapes[lower.WARMUP]
    period = pd.PeriodIndex(warm.race_date, freq="Q")
    return [
        *[
            (str(key), rows.reset_index(drop=True))
            for key, rows in warm.groupby(period)
        ],
        *[(str(year), tapes[year]) for year in peer.HOLDOUT_YEARS],
    ]


def _incident_archive(pins, earliest, latest):
    pub = incident.prior.publisher
    days, receipt = pub.long_dataset._inventory(pub.ROOT, earliest, latest)
    table = pub.ROOT / receipt["path"]
    flat._checked_file(table, receipt["sha256"], pins)
    flat._checked_file(
        table.with_name("qualification.final.json"),
        receipt["qualification_sha256"],
        pins,
    )
    runs, issues, signed_days = [], [], {}
    for day, files in sorted(days.items()):
        members = files["SED"]
        if len(members) != 1:
            issues.append(day.isoformat())
            continue
        source = members[0]
        member = pub.long_dataset._member(pub.ROOT, source, day)
        if not pub.morning.has_formal_details(member):
            issues.append(day.isoformat())
            continue
        runs.extend(incident.prior._parse_sed(member))
        signed_days[day.isoformat()] = source["sha256"]
    c.require(not issues and bool(runs), "DIRT_PEER_EARLY_INCOMPLETE_FORMAL_SED")
    return incident.prior._table(runs), receipt, signed_days


def _context(store):
    pins = {
        str(Path(mod.__file__).resolve()): c.file_sha(mod.__file__)
        for mod in (
            lower,
            draw,
            draw_study,
            pace,
            opponent,
            opponent.research,
            weighting,
            recent,
            incident,
            incident.prior,
            incident.increment,
            residual,
            preparation,
        )
    }
    _path(Path(__file__).resolve(), pins)
    read, table = flat.production._doc, flat.production._table
    previous = read(lower.OUT / "registration.json", "registration_sha", pins)
    report = read(lower.OUT / "report.json", "report_sha", pins)
    c.require(
        previous["registration_sha"] == report["registration_sha"]
        and previous["uses_saved_morning"] is False
        and report["uses_saved_morning"] is False
        and previous["candidate_blind_window"] == ["2019-01-01", "2021-01-01"]
        and incident.EXPECTED_RULE == recent.RECIPES["dirt"]
        and incident.prior.LAG == opponent.research.LAG == 7,
        "DIRT_PEER_EARLY_FULL_ORIGINAL_LOCK",
    )
    tapes = {
        year: table(
            lower.OUT / f"v7-{year}.parquet",
            report["files"][f"v7-{year}.parquet"],
            pins,
        )
        for year in lower.YEARS
    }
    contexts = _contexts(tapes)
    for name, rows in contexts:
        c.require(
            rows.race_date.min() < rows.race_date.max()
            and not rows.duplicated(KEYS).any(),
            f"DIRT_PEER_EARLY_CONTEXT_GEOMETRY: {name}",
        )
    all_keys = flat._order(pd.concat(list(tapes.values()), ignore_index=True))[KEYS]
    card_source = opponent.research.probe.forecast.dirt.t.HISTORY
    cards = pd.read_parquet(
        _path(card_source, pins),
        columns=CARD_COLS,
        filters=[("race_date", ">=", "2018-01-01"), ("race_date", "<", "2021-01-01")],
    )
    cards = flat._join(all_keys, cards, CARD_COLS[len(KEYS) :])
    c.require(
        cards.track_code.eq(2).all()
        and cards.distance.gt(0).all()
        and not cards.duplicated(KEYS).any(),
        "DIRT_PEER_EARLY_FULL_SIGNED_CARD_PROJECTION",
    )
    stages = {
        "v8": (draw.release_path(c.ROOT), draw.RULE),
        "v9": (pace.release_path(c.ROOT), pace.RULE),
        "v11": (opponent.release_path(c.ROOT), opponent.RULE),
        "v12": (weighting.release_path(c.ROOT), weighting.RULE),
        "v13": (recent.release_path(c.ROOT), recent.DIRT_RULE),
    }
    release = {
        name: read(path, "release_sha", pins) for name, (path, _) in stages.items()
    }
    c.require(
        all(
            release[name]["recipe"] == stages[name][1]
            for name in ("v8", "v9", "v11", "v12")
        )
        and release["v13"]["rules"]["dirt"] == recent.DIRT_RULE,
        "DIRT_PEER_EARLY_INSTALLED_RECIPE_BINDING",
    )
    opponent_path = stages["v11"][0].with_name("rating-ledger.parquet")
    opponents = pd.read_parquet(
        flat._checked_file(
            opponent_path, release["v11"]["files"][opponent_path.name], pins
        ),
        filters=[
            ("race_date", "<=", (FORECAST_THROUGH - timedelta(days=7)).isoformat())
        ],
    )
    c.require(
        opponents.race_date.min().startswith("2007")
        and pd.to_datetime(opponents.race_date).eq(opponents.past_day).all(),
        "DIRT_PEER_EARLY_OPPONENT_LEDGER_DATES",
    )
    past, archive_receipt, originals = _incident_archive(
        pins, ANALOGUE_START, FORECAST_THROUGH - timedelta(days=7)
    )
    reg = c.seal(
        {
            "same_day_odds_used": False,
            "uses_saved_morning": False,
            "post_correction_comparator": "Chronologically refitted archive analogue of the installed dirt v16 production mathematics. Installed v13 release contains a 2025-01-01 minimum historical source date and did not run in 2019–20. These predictions do not certify prospective product artifacts, exact historic snapshot readiness, or actual release binary parity.",
            "same_coefficients_for_both_arms": True,
            "locked_primary": previous["candidate_blind_window"],
            "score_only": [str(y) for y in peer.HOLDOUT_YEARS],
            "fit_policy": "For each ordered 2018 quarter, then 2019 and 2020, refit each reached correction only on control stage outputs from prior blocks, cutting outcomes 8 days before the first target race. A stage is unavailable during warmup until its immediately earlier correction has out-of-time outputs. Never score warmup. Use all four 2018 quarters to initialize nested parents. Never optimize these policies on results.",
            "contexts": {name: lower._counts(rows) for name, rows in contexts},
            "lower_bank_sha": report["report_sha"],
            "predecessor_assumptions": {"v10": "v9 on dirt", "v14-v16": "v13 on dirt"},
            "recipes": {
                "v8": {"penalty": draw_study.PENALTY, "weight": draw.SHARE},
                "v9": {"penalty": PACE_PENALTY, "weight": pace.SHARE},
                "v11": opponent.RECIPE,
                "v12": weighting.RECIPE,
                "v13": recent.RECIPES["dirt"],
            },
            "official_installed_manifest_pins": {
                name: {"release_sha": release[name]["release_sha"], "rule": rule}
                for name, (_, rule) in stages.items()
            },
            "v13_signed_historical_sed": {
                "runtime_release_earliest": recent.HISTORY_START.isoformat(),
                "retro_start": ANALOGUE_START.isoformat(),
                "rolling_history_days": 450,
                "availability_lag_days": incident.prior.LAG,
                "archive_receipt": archive_receipt,
                "formal_original_sha_by_date": originals,
            },
            "sources": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)
    return reg, contexts, cards, opponents, past


def register(output):
    store = ArtifactStore(output.resolve())
    _context(store)
    return store.root / "registration.json"


def _panel(rows, prediction):
    return preparation.probe.Panel(
        rows[[*KEYS, *LABELS]].assign(**dict(zip(HEADS, prediction.T, strict=True)))
    )


def _design_terms(panel, cards, profiles):
    return opponent.research._design(panel, cards, profiles)[0][
        opponent.RECIPE["family"]
    ]


def _input_card(rows, full_cards):
    return rows[KEYS].merge(full_cards, on=KEYS, validate="one_to_one")


def _parent_prediction(rows):
    return rows[HEADS].to_numpy(float)


def _earlier(bank, through):
    if not bank:
        return pd.DataFrame()
    rows = flat._order(pd.concat(bank, ignore_index=True))
    c.require(not rows.duplicated(KEYS).any(), "DIRT_PEER_EARLY_TRAIN_OVERLAP")
    return rows.loc[rows.race_date.le(through)].reset_index(drop=True)


def _fit(stage, rows, card_source, opponent_ledger, incident_ledger):
    panel = _panel(rows, _parent_prediction(rows))
    if stage == "v13":
        estimated = incident._fixed_fit(panel, incident_ledger, recent.RECIPES["dirt"])
        return next(iter(estimated.values()))
    cards, draw_x, pace_x = preparation._project(panel, card_source)
    if stage == "v8":
        return residual._fit(panel, draw_x, draw_study.PENALTY)
    if stage == "v9":
        return residual._fit(panel, pace_x, PACE_PENALTY)
    prof = opponent.research._project(cards, opponent_ledger)
    return residual._fit(
        panel, _design_terms(panel, cards, prof), opponent.RECIPE["penalty"]
    )


def _v11(cards, sizes, matrix, coefficients, profiles):
    full = opponent._geometry(sizes, matrix)
    values = full.p.copy()
    eligible = cards[["distance", "age", "carried_weight", "frame"]].to_numpy(float)
    distance, age, weight, frame = eligible.T
    c.require(
        np.isfinite(eligible).all()
        and (distance > 0).all()
        and (distance % 1 == 0).all()
        and (age > 0).all()
        and (age % 1 == 0).all()
        and (weight > 0).all()
        and ((frame >= 1) & (frame <= 8) & (frame % 1 == 0)).all()
        and (distance == np.repeat(distance[full.starts], sizes)).all(),
        "DIRT_PEER_EARLY_FULL_V11_CARD_UNAVAILABLE",
    )
    shift = _design_terms(full, cards, profiles) @ coefficients
    failures = {}
    for first, count in zip(full.starts, full.sizes, strict=True):
        field = slice(first, first + count)
        reference = matrix[field]
        geometry = opponent._geometry(np.asarray([count]), reference)
        alternative = preparation.probe.Panel._balanced(geometry, shift[field])
        forecast = reference + opponent.RECIPE["share"] * (alternative - reference)
        if draw._valid(forecast, [0]):
            values[field] = forecast
        else:
            failures[str(cards.race_id.iloc[first])] = (
                "DIRT_OPPONENT_ADJUSTMENT_INVALID"
            )
    return values, failures


def _v13(cards, sizes, matrix, coefficients, ledger, blocked):
    results = matrix.copy()
    starts = np.r_[0, sizes.cumsum()[:-1]]
    raw = incident.prior._project(cards, ledger, 2)
    rule = recent.RECIPES["dirt"]
    token = rule["family"], rule["penalty"], rule["mode"]
    values = {token: coefficients}
    for first, count in zip(starts, sizes, strict=True):
        sl = slice(first, first + count)
        own = cards.iloc[sl]
        if own.race_id.iloc[0] in blocked:
            continue
        day = date.fromisoformat(own.race_date.iloc[0])
        field = recent._Field(own, matrix[sl], day)
        design, gates = incident.increment._matrix(field, raw[sl], None)
        if gates["affected"][0]:
            ((_, prediction, _),) = incident.increment._predict(
                field, design, gates, {recent.DIRT_RULE: rule}, values
            )
            c.require(
                draw._valid(prediction, [0]), "DIRT_PEER_EARLY_FULL_V13_PROBABILITY"
            )
            results[sl] = prediction
    return results


def _apply(fitted, cards, rows, opponent_profiles, incident_ledger, arm):
    stages = {"v7": rows[lower.columns("v7", arm)].to_numpy(float)}
    sizes = preparation.probe.scores._fast_layout(rows)[0]
    fallback = {}
    if "v8" in fitted:
        stages["v8"] = draw.apply(
            cards, sizes, stages["v7"], fitted["v8"], on_fallback=fallback.update
        )
    if "v9" in fitted:
        stages["v9"] = pace.apply(
            cards, sizes, stages["v8"], fitted["v9"], on_fallback=fallback.update
        )
    if "v12" in fitted:
        stages["v11"], held = _v11(
            cards, sizes, stages["v9"], fitted["v12"], opponent_profiles
        )
        stages["v12"], held_weighting = weighting.apply(
            cards, sizes, stages["v9"], stages["v11"], parent_fallback=held
        )
        fallback.update(held)
        fallback.update(held_weighting)
    if "v13" in fitted:
        stages["v13"] = _v13(
            cards, sizes, stages["v12"], fitted["v13"], incident_ledger, fallback
        )
    for values in stages.values():
        c.require(
            draw._valid(values, np.r_[0, sizes.cumsum()[:-1]]),
            "DIRT_PEER_EARLY_ALL_STAGE_MASSES",
        )
    return stages, fallback


def _prove_history_cutoff(cards, ratings, incidents, ledger):
    probes = cards.groupby(cards.race_date.str[:4]).race_date.agg(["min", "max"])
    for stamp in sorted(set(probes.to_numpy().reshape(-1))):
        card = cards.loc[cards.race_date.eq(stamp)].reset_index(drop=True)
        cutoff = date.fromisoformat(stamp) - timedelta(days=7)
        as_of = ratings.loc[ratings.race_date.le(cutoff.isoformat())]
        for full, partial in zip(
            opponent.research._project(card, ratings),
            opponent.research._project(card, as_of),
            strict=True,
        ):
            np.testing.assert_array_equal(full, partial)
        direct = incident.prior._ledger(
            incidents.loc[incidents.day.le(cutoff.toordinal())]
        )
        np.testing.assert_array_equal(
            incident.prior._project(card, ledger, 2),
            incident.prior._project(card, direct, 2),
        )
    return sorted(set(probes.to_numpy().reshape(-1)))


def _stage_metrics(rows, stage):
    pairs = rows[[*KEYS, *LABELS]].copy()
    for arm in peer.ARMS:
        for head in HEADS:
            pairs[f"{arm}_{head}"] = rows[f"{stage}_{arm}_{head}"]
    return peer.fitting.measure(pairs, reference=peer.CONTROL, arms=peer.ARMS)


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    reg, contexts, cards, ratings, incidents = _context(store)
    ledger = incident.prior._ledger(incidents)
    history_dates = _prove_history_cutoff(cards, ratings, incidents, ledger)
    bank = {name: [] for name in ("v7", "v8", "v9", "v12", "v13")}
    forecast, signed, phases = [], {}, {}
    for name, rows in contexts:
        first = date.fromisoformat(rows.race_date.min())
        cutoff = (first - timedelta(days=LAG)).isoformat()
        fitted, receipts, predictions = {}, {}, {}
        for before, stage in LAYERS:
            source = _earlier(bank[before], cutoff)
            if source.empty:
                continue
            c.require(source.race_date.max() <= cutoff, "DIRT_PEER_EARLY_LAYER_LEAKAGE")
            fitted[stage] = _fit(stage, source, cards, ratings, ledger)
            receipts[stage] = {
                "layer_input": before,
                "fit": _count(source),
                "coefficients": fitted[stage].tolist(),
            }
        target = _input_card(rows, cards)
        projected = (
            opponent.research._project(target, ratings) if "v12" in fitted else None
        )
        fallbacks = {}
        for arm in peer.ARMS:
            predictions[arm], fallbacks[arm] = _apply(
                fitted, target, rows, projected, ledger, arm
            )
            mutation, retry = _apply(
                fitted,
                target.assign(**peer.parent.ODDS_PROBES),
                rows,
                projected,
                ledger,
                arm,
            )
            for stage in predictions[arm]:
                np.testing.assert_array_equal(predictions[arm][stage], mutation[stage])
            c.require(fallbacks[arm] == retry, "DIRT_PEER_EARLY_FULL_QUOTE_MUTATION")
        c.require(
            fallbacks[peer.CONTROL] == fallbacks[peer.CANDIDATE],
            "DIRT_PEER_EARLY_PAIRED_FALLBACK_DIFFERS",
        )
        for stage in bank.keys() & predictions[peer.CONTROL].keys():
            bank[stage].append(
                rows[[*KEYS, *LABELS]].assign(
                    **dict(zip(HEADS, predictions[peer.CONTROL][stage].T, strict=True))
                )
            )
        phases[name] = {
            "training_day_cutoff": cutoff,
            "fits": receipts,
            "target": _count(rows),
            "pair_exact_fallback": fallbacks[peer.CONTROL],
        }
        if name in reg["score_only"]:
            c.require(
                set(fitted) == {stage for _, stage in LAYERS},
                "DIRT_PEER_EARLY_LAYER_NOT_READY",
            )
            vectors = rows.copy()
            for arm, stages in predictions.items():
                for stage, values in stages.items():
                    if stage == "v7":
                        np.testing.assert_array_equal(
                            vectors[lower.columns(stage, arm)].to_numpy(), values
                        )
                    vectors[lower.columns(stage, arm)] = values
            target_path = store.write_parquet(f"corrected-{name}.parquet", vectors)
            signed[target_path.name] = c.file_sha(target_path)
            forecast.append(vectors)
        print(name, "nested stages sealed", sorted(fitted), flush=True)
    all_ = flat._order(pd.concat(forecast, ignore_index=True))
    results = {
        part: {
            stage: _stage_metrics(rows, stage)
            for stage in ("raw", "v7", "v8", "v9", "v12", "v13")
        }
        for part, rows in {
            "pooled": all_,
            **dict(tuple(all_.groupby(all_.race_date.str[:4]))),
        }.items()
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "stage_scores": results,
                "phases": phases,
                "files": signed,
                "cutoff_removal_preserved_features": history_dates,
                "same_day_odds_mutation_bitwise": True,
                "saved_morning_used": False,
                "actual_historical_binary_parity_claimed": False,
                "production_changed": False,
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
