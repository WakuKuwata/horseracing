"""Install and apply the verified all-dirt JRDB probability specialist."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common

from . import refine_stable_features as fields, refine_stable_search as refinement

ROOT = common.ROOT
RECIPE = "7a1f91cc60f03ddf20b130f29b459936d0640d2d7c77e9fa7ec2f26c3caa206a"
STUDIES = ROOT / "artifacts/jrdb-morning-dataset"
EVIDENCE = STUDIES / "stable-dirt-probability-20261201-v2"
SPECIALISTS = STUDIES / "stable-specialists224-20261201-v2"
HISTORICAL = STUDIES / "stable-refinement300-20261130-v1"
MORNING = HISTORICAL / "morning-replay"
WEIGHT = 0.25
TREES = 50
TEMPERATURES = (0.85, 1.0, 1.18)
METRICS = ("winner_nll", "top2_brier", "place_brier")
CARD_COLS = fields.rank.KEYS + [
    "distance",
    "carried_weight",
    "joken_code",
    "grade_code",
    "jockey_id",
    "trainer_id",
    "idm",
    "track_code",
]
RATE_COLS = [
    "race_date",
    "field_size",
    "distance",
    "age",
    "win",
    "top3",
    "sire_line",
    "damsire_line",
    "track_code",
    "jockey_id",
    "venue_code",
    "trainer_id",
]


def _sealed(path, key):
    return common.sealed(common.read(path), key)


def _file(path, expected):
    common.require(common.file_sha(path) == expected, "STABLE_DIRT_ARTIFACT_CHANGED")
    return path


def _load(directory, files, base_spec):
    spec = common.read(_file(directory / "inputs.json", files["inputs.json"]))
    model = lgb.Booster(
        model_file=str(_file(directory / "model.txt", files["model.txt"]))
    )
    common.require(
        spec["categorical"] == base_spec["categorical"]
        and spec["numeric"][: len(base_spec["numeric"])] == base_spec["numeric"]
        and model.feature_name() == spec["numeric"] + spec["categorical"]
        and spec["reference_offset"] == base_spec["reference_offset"] == 0.65
        and TREES in spec["tested_rounds"]
        and model.num_trees() >= TREES,
        "STABLE_DIRT_INFERENCE_SPEC_CHANGED",
    )
    return model, spec


def prepare():
    study = _sealed(EVIDENCE / "report.json", "report_sha")
    protocol = _sealed(EVIDENCE / "registration.json", "registration_sha")
    source = _sealed(SPECIALISTS / "report.json", "report_sha")
    morning = _sealed(MORNING / "morning-inputs.json", "morning_sha")
    base_path = serving.refined_release_path(ROOT)
    base = _sealed(base_path, "release_sha")
    turf = _sealed(serving.turf_release_path(ROOT), "release_sha")
    common.require(
        study["registration_sha"] == protocol["registration_sha"]
        and protocol["reference"] == source["selections"]["dirt_winner_nll"] == RECIPE
        and protocol["release_sha"] == turf["base_release_sha"] == base["release_sha"]
        and morning["odd_prices_at_target_used"] is False,
        "STABLE_DIRT_SELECTION_CHANGED",
    )
    for cohort in (*study["replays"].values(), study["morning"]):
        old = cohort["controls"]["previous_dirt"]["all_dirt"]
        incumbent = cohort["controls"]["production"]["all_dirt"]
        common.require(
            old["races"] == incumbent["races"]
            and all(old[m] < incumbent[m] for m in METRICS),
            "STABLE_DIRT_PROBABILITY_EVIDENCE_CHANGED",
        )
    candidate = Path("2026/models/dirt/experience/joint")
    files = {
        n: source["outputs"][str(candidate / n)] for n in ("inputs.json", "model.txt")
    }
    replay_path = Path("2026/models/all_dirt/existing/joint")
    replay_model = _file(
        EVIDENCE / replay_path / "model.txt",
        study["output_pins"][str(replay_path / "model.txt")],
    )
    replay_inputs = common.read(
        _file(
            EVIDENCE / replay_path / "inputs.json",
            study["output_pins"][str(replay_path / "inputs.json")],
        )
    )
    _, spec = _load(
        SPECIALISTS / candidate,
        files,
        common.read(base_path.parent / "model-inputs.json"),
    )
    common.require(
        common.file_sha(replay_model) == files["model.txt"]
        and all(
            replay_inputs[k] == spec[k]
            for k in ("numeric", "categorical", "cat_maps", "observed_categories")
        ),
        "STABLE_DIRT_REPLAY_MODEL_DIFFERS",
    )
    hist_path = HISTORICAL / "features.parquet"
    morning_path = MORNING / "morning-features.parquet"
    rates_path = refinement.PRIOR / "features.parquet"
    cards = pd.concat(
        [
            pd.read_parquet(
                _file(hist_path, protocol["source_pins"][str(hist_path)]),
                columns=CARD_COLS,
            ),
            pd.read_parquet(
                _file(morning_path, morning["files"][morning_path.name]["sha256"]),
                columns=CARD_COLS,
            ),
        ],
        ignore_index=True,
    )
    rates = pd.read_parquet(
        _file(rates_path, morning["historical_features"]), columns=RATE_COLS
    )
    store = ArtifactStore(serving.surface_release_path(ROOT).parent)
    for n in files:
        store.write_bytes(n, (SPECIALISTS / candidate / n).read_bytes())
    for name, frame in (
        ("previous-cards.parquet", cards),
        ("context-rates.parquet", rates),
    ):
        files[name] = common.file_sha(store.write_parquet(name, frame))
    return store.write_json(
        "manifest.json",
        common.seal(
            {
                "model": serving.SURFACE_MODEL,
                "model_year": base["model_year"],
                "recipe": RECIPE,
                "trees": TREES,
                "dirt_weight": WEIGHT,
                "base_release_sha": base["release_sha"],
                "turf_release_sha": turf["release_sha"],
                "history_release_sha": base["history_release_sha"],
                "study_sha": study["report_sha"],
                "source_study_sha": source["report_sha"],
                "card_archive_through": cards.race_date.max(),
                "rates_archive_through": rates.race_date.max(),
                "files": files,
            },
            "release_sha",
        ),
    )


def _past_cards(archive, day, runs, horses, archive_through):
    from . import stable_forecast as forecast

    end = day - dt.timedelta(days=fields.ability.LAG)
    cards = [
        archive.loc[
            archive.race_date.le(end.isoformat()) & archive.horse_id.isin(horses)
        ]
    ]
    sources = {}
    for directory in sorted(runs.glob("????-??-??")):
        stamp = directory.name
        state = directory / "morning/pipeline-state.json"
        if not archive_through < stamp <= end.isoformat() or not state.exists():
            continue
        past_day = dt.date.fromisoformat(stamp)
        proof = _sealed(state, "state_sha")
        if not proof.get("collection_path"):
            continue
        collection = Path(proof["collection_path"])
        common.require(
            proof["day"] == stamp and collection.parent.parent == state.parent,
            "STABLE_DIRT_PAST_CARD_SOURCE_INVALID",
        )
        _file(collection, proof["collection_file_sha"])
        fixed_cutoff = forecast.morning_cutoff(past_day)
        kinds = forecast.morning.KINDS
        members = forecast._member_subset(
            collection.parent, fixed_cutoff, kinds=kinds, required=False
        )
        if not kinds <= members.keys():
            continue
        prior = forecast.morning.build_features(past_day, members, fixed_cutoff)
        eligible = (
            prior.entry_status.eq("started")
            & prior.track_code.isin((1, 2))
            & prior.field_size.ge(3)
        )
        cards.append(prior.loc[eligible & prior.horse_id.isin(horses), CARD_COLS])
        sources[stamp] = proof["collection_file_sha"]
    return pd.concat(cards, ignore_index=True), sources


def _hydrate(rows, form, prior_cards, rates):
    from . import (
        stable_accuracy_search as accuracy,
        stable_specialist_search as specialist,
    )

    def bands(frame):
        return frame.assign(
            distance_band=fields._band(frame.distance),
            age_band=frame.age.clip(upper=6).astype("string"),
        )

    form = form.assign(
        win=form.finish_order.eq(1),
        abnormal_code=form.abnormal_code.fillna(0).astype(int),
    )
    entrants = form.horse_id.isin(rows.horse_id)
    whole_fields = form.loc[form.race_id.isin(form.loc[entrants, "race_id"])]
    current = fields._horse_history(bands(fields._field_context(rows)), whole_fields)
    rates = bands(rates)
    for block in fields.RATE_SPECS.values():
        for name, *keys in block:
            columns = ["race_date", "field_size", *keys]
            # As-of joins exclude the current card's dummy labels until day + LAG.
            query = current[columns].assign(win=False, top3=False)
            pooled = pd.concat(
                [rates[columns + ["win", "top3"]], query], ignore_index=True
            )
            value = (
                fields._context_rate(pooled, name, keys)
                .iloc[-len(rows) :]
                .reset_index(drop=True)
            )
            current = pd.concat([current, value], axis=1)
    # Previous cards supply changes. Opposition uses full SED history, including the
    # opponents' starts in other races, to preserve the verified feature definition.
    combined = pd.concat([prior_cards, current], ignore_index=True)
    augmented, _ = accuracy._feature_groups(combined, form)
    target = augmented.iloc[-len(rows) :].reset_index(drop=True)
    experience = specialist._prior_experience(target, form.loc[entrants])
    return pd.concat([target, experience], axis=1)


def mix(
    root,
    active,
    turf,
    base,
    base_spec,
    rows,
    form,
    sizes,
    probabilities,
    day,
    runs,
    *,
    on_projection=None,
):
    path = serving.surface_release_path(root)
    release = _sealed(path, "release_sha")
    common.require(
        release["model"] == active["model_version"] == serving.SURFACE_MODEL
        and release["release_sha"] == active["release_sha"]
        and release["base_release_sha"]
        == active["base_release_sha"]
        == base["release_sha"]
        and release["turf_release_sha"]
        == active["turf_release_sha"]
        == turf["release_sha"]
        and release["history_release_sha"] == base["history_release_sha"]
        and release["model_year"] == base["model_year"]
        and (release["recipe"], release["trees"], release["dirt_weight"])
        == (RECIPE, TREES, WEIGHT),
        "STABLE_DIRT_RELEASE_BINDING_INVALID",
    )
    tracks = rows.track_code.to_numpy()
    race_tracks = tracks[np.r_[0, sizes.cumsum()[:-1]]]
    common.require(
        np.array_equal(tracks, np.repeat(race_tracks, sizes))
        and np.isin(race_tracks, (1, 2)).all(),
        "STABLE_DIRT_FIELD_ROUTE_INVALID",
    )
    dirt = race_tracks == 2
    if not dirt.any():
        return probabilities, {}
    mask = np.repeat(dirt, sizes)
    model, spec = _load(path.parent, release["files"], base_spec)
    tables = {
        name: pd.read_parquet(_file(path.parent / name, release["files"][name]))
        for name in ("previous-cards.parquet", "context-rates.parquet")
    }
    target = rows.loc[mask].reset_index(drop=True)
    previous, sources = _past_cards(
        tables["previous-cards.parquet"],
        day,
        runs,
        target.horse_id,
        release["card_archive_through"],
    )
    enriched = _hydrate(target, form, previous, tables["context-rates.parquet"])
    common.require(
        enriched[fields.rank.KEYS].equals(target[fields.rank.KEYS])
        and set(spec["numeric"]) <= set(enriched),
        "STABLE_DIRT_FIELD_CHANGED",
    )
    raw = model.predict(
        design_matrix(enriched, spec),
        num_iteration=TREES,
        raw_score=True,
        num_threads=1,
    )
    scores = raw + refinement._offset(enriched)
    specialist = refinement._marginals(scores, sizes[dirt], TEMPERATURES)
    out = probabilities.copy()
    out[mask] = (1 - WEIGHT) * probabilities[mask] + WEIGHT * specialist
    if on_projection is not None:
        on_projection(
            (
                enriched,
                sizes[dirt],
                spec,
                scores,
                specialist,
                release["files"]["model.txt"],
            )
        )
    return out, sources


def activate(effective, *, clock=lambda: dt.datetime.now(dt.UTC)):
    now = clock()
    path = serving.surface_activation_path(ROOT)
    with common.lock(serving.artifact_root(ROOT) / "activation.lock"):
        base = serving.active_release(ROOT, now=now)
        turf = serving.turf_activation(ROOT, now=now)
        manifest = serving.surface_release_path(ROOT)
        release = _sealed(manifest, "release_sha")
        common.require(
            base
            and turf
            and base["release_sha"] == release["base_release_sha"]
            and turf["release_sha"] == release["turf_release_sha"]
            and effective >= dt.date.fromisoformat(turf["effective_date"]),
            "STABLE_DIRT_PARENT_RELEASE_CHANGED",
        )
        prior = serving.surface_activation(ROOT, now=now)
        if prior is not None:
            common.require(
                prior["release_sha"] == release["release_sha"]
                and prior["effective_date"] == effective.isoformat(),
                "STABLE_DIRT_ACTIVE_DIFFERS",
            )
            return path
        common.require(
            effective > now.astimezone(serving.JST).date(),
            "STABLE_DIRT_EFFECTIVE_DATE_INVALID",
        )
        for name, expected in release["files"].items():
            _file(manifest.parent / name, expected)
        return common.write(
            path,
            common.seal(
                {
                    "model_version": serving.SURFACE_MODEL,
                    "release_sha": release["release_sha"],
                    "base_release_sha": base["release_sha"],
                    "turf_release_sha": turf["release_sha"],
                    "activated_at": now.isoformat(),
                    "effective_date": effective.isoformat(),
                },
                "active_sha",
            ),
            immutable=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare")
    activation = commands.add_parser("activate")
    activation.add_argument(
        "--effective-date", type=dt.date.fromisoformat, required=True
    )
    args = parser.parse_args()
    print(prepare() if args.action == "prepare" else activate(args.effective_date))
