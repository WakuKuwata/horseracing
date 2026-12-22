"""Refit hurdle foundations with JRDB same-trainer peer evidence."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_hurdle_v7_algebra as algebra
from . import stable_goal_hurdle_v7_algebra_sensitivity as parity
from . import stable_obstacle_halfyear_release as v8

c, src, study, prior = algebra.c, algebra.src, algebra.study, algebra.prior
native = algebra.native
KEYS, HEADS, LABELS = algebra.KEYS, algebra.HEADS, algebra.LABELS
OUT = study.OUT.with_name("stable-goal-hurdle-stablemates-20261205-v1")
CANDIDATE = "stablemate_peer_form"
WINDOW_DAYS = 730
PRIOR_COUNT = 8
FEATURES = (
    "stablemate_count",
    "stablemate_experience_delta",
    "stablemate_jump_form_delta",
    "stablemate_flat_form_delta",
    "stablemate_mixed_experience_edge",
)
OBSERVABLE = ("jump_starts", "jump_rank_score3", "flat_rank_score3")


def _attach(rows, cards):
    result = rows.merge(
        cards[[*KEYS, "trainer_id"]].assign(_card_join=True),
        on=KEYS,
        how="left",
        sort=False,
        validate="one_to_one",
    )
    study.prior.baseline._align(rows, result)
    c.require(result._card_join.all(), "HURDLE_STABLEMATE_DECLARATION_KEYS")
    return result.drop(columns="_card_join")


def _archive_cards(source, pins):
    path = Path(source["path"])
    c.require(c.file_sha(path) == source["sha256"], "HURDLE_STABLEMATE_LONG_MANIFEST")
    manifest = prior._read(path, "manifest_sha", pins)
    pieces = []
    for year, item in sorted(manifest["years"].items()):
        signed = item["files"]["features"]
        file = path.parent / signed["path"]
        c.require(c.file_sha(file) == signed["sha256"], "HURDLE_STABLEMATE_LONG_CARD")
        pins[str(file)] = signed["sha256"]
        field = pd.read_parquet(
            file,
            columns=[*KEYS, "trainer_id"],
            filters=[("track_code", "==", 3), ("entry_status", "==", "started")],
        )
        c.require(field.race_date.str.startswith(year).all(), "HURDLE_STABLEMATE_YEAR")
        pieces.append(field)
    return pd.concat(pieces, ignore_index=True)


class TrainerPeers:
    """Observe mixed-experience same-stable runners only after the result lag."""

    def __init__(self, history):
        history = history.loc[
            history.track_code.eq(3) & history.result_status.isin(src.STARTED)
        ].copy()
        c.require(not history.duplicated(KEYS).any(), "HURDLE_STABLEMATE_SED_KEYS")
        history["ordinal"] = pd.to_datetime(history.race_date).map(date.toordinal)
        history = history.sort_values(["ordinal", "race_id", "horse_number"])
        days = {
            horse: rows.ordinal.to_numpy(int)
            for horse, rows in history.groupby("horse_id", sort=False)
        }
        history["debut"] = [
            np.searchsorted(days[item.horse_id], item.ordinal - src.LAG_DAYS, "right")
            == 0
            for item in history.itertuples(index=False)
        ]
        placing = history.finish_order.to_numpy(float, na_value=np.nan)
        size = history.field_size.to_numpy(float, na_value=np.nan)
        history["merit"] = np.where(
            history.result_status.eq("finished") & np.isfinite(placing) & (size > 1),
            np.clip((size - placing) / np.maximum(size - 1, 1), 0, 1),
            0,
        )
        self.observations = defaultdict(list)
        for (trainer, _), group in history.groupby(
            ["trainer_id", "race_id"], sort=False
        ):
            if group.debut.any() and not group.debut.all():
                difference = (
                    group.loc[group.debut, "merit"].mean()
                    - group.loc[~group.debut, "merit"].mean()
                )
                self.observations[trainer].append(
                    (int(group.ordinal.iloc[0]), frozenset(group.horse_id), difference)
                )

    def project(self, rows):
        out = np.full((len(rows), len(FEATURES)), np.nan)
        out[:, 0] = 0
        known = rows[[*KEYS, "trainer_id", *OBSERVABLE]].reset_index(drop=True)
        for (trainer, _), group in known.groupby(["trainer_id", "race_id"], sort=False):
            if len(group) < 2:
                continue
            where = group.index.to_numpy()
            out[where, 0] = len(group) - 1
            experience = np.log1p(group.jump_starts.clip(lower=0)).to_numpy(
                float, na_value=np.nan
            )
            for slot, values in enumerate(
                (
                    experience,
                    *(
                        group[n].to_numpy(float, na_value=np.nan)
                        for n in OBSERVABLE[1:]
                    ),
                ),
                1,
            ):
                if np.isfinite(values).sum() >= 2:
                    out[where, slot] = values - np.nanmean(values)
            debut = group.jump_starts.eq(0).fillna(False).to_numpy(bool)
            if not group.jump_starts.notna().all() or not debut.any() or debut.all():
                continue
            day = date.fromisoformat(group.race_date.iloc[0]).toordinal()
            runners = frozenset(group.horse_id)
            observed = [
                delta
                for previous, horses, delta in self.observations[trainer]
                if day - WINDOW_DAYS <= previous <= day - src.LAG_DAYS
                and runners.isdisjoint(horses)
            ]
            out[where, 4] = (
                (debut - debut.mean()) * sum(observed) / (PRIOR_COUNT + len(observed))
            )
        return rows.assign(**dict(zip(FEATURES, out.T, strict=True)))


def _available_mornings(witness, dataset, events, pins):
    source = dataset["original_morning_manifest"]
    path = Path(source["path"])
    c.require(
        c.file_sha(path) == source["sha256"], "HURDLE_STABLEMATE_MORNING_MANIFEST"
    )
    pins[str(path)] = source["sha256"]
    adoption = v8.v5.risk.study.adoption
    manifest = adoption.publisher.rank._manifest(path, "jrdb-morning-dataset-v1")
    members = adoption._morning_raw(manifest, sorted(witness.race_date.unique()))
    cards = {}
    for stamp, tape in witness.groupby("race_date", sort=False):
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        card = adoption.publisher.morning.build_features(day, members[stamp], cutoff)
        card = (
            card.loc[card.race_id.isin(tape.race_id) & card.entry_status.eq("started")]
            .sort_values([*KEYS[:2], "horse_number"])
            .reset_index(drop=True)
        )
        study.prior.baseline._align(tape, card)
        history, formal = src.production_history(
            v8.ROOT,
            day,
            cutoff,
            events,
            archive_ready_at=datetime.fromisoformat(dataset["archive_ready_at"]),
        )
        c.require(
            history.race_date.max() <= (day - timedelta(days=src.LAG_DAYS)).isoformat(),
            "HURDLE_STABLEMATE_MORNING_PRIOR_CUTOFF",
        )
        cards[stamp] = (card, day, cutoff, history, formal)
    return cards


def _source(pins):
    active_path = v8.serving.artifact_root(v8.ROOT) / "obstacle-halfyear-active.json"
    active = prior._read(active_path, "active_sha", pins)
    release = prior._read(v8.release_path(v8.ROOT), "release_sha", pins)
    verified = v8.verify_release(v8.ROOT, release)
    c.require(
        active["release_sha"] == release["release_sha"]
        and active["model_version"] == v8.MODEL,
        "HURDLE_STABLEMATE_SCHEDULED_V8",
    )
    witnessed = prior._read(parity.OUT / "report.json", "report_sha", pins)
    c.require(witnessed["both_numeric_gates_pass"], "HURDLE_STABLEMATE_ARCHIVE_PARITY")
    corrected = prior._table(
        parity.OUT / "fixed-algebra-predictions.parquet", witnessed["tape_sha"], pins
    )
    scope, _ = algebra._expected(pins)
    deployment, base, stages, clock = algebra._frozen(pins)
    _, rows, stage_history, _, fixed = algebra._inputs(clock, scope, base, pins)
    c.require(
        deployment["release_sha"] == release["parent_release_sha"],
        "HURDLE_STABLEMATE_CHAIN_MATCH",
    )
    study.prior.baseline._align(rows, corrected, [*KEYS, *LABELS])
    raw = prior.replay.old._array(corrected, "canonical_v1")
    np.testing.assert_array_equal(raw, fixed)
    reports = prior._read(study.OUT / "archive-inputs.json", "cache_sha", pins)
    filed = prior._table(
        study.OUT / "archive-training.parquet",
        reports["files"]["archive-training.parquet"],
        pins,
    )
    archive = prior._read(algebra.ref.DATA / "manifest.json", "manifest_sha", pins)
    cards = _archive_cards(archive["original_long_manifest"], pins)
    prior_results = prior._table(
        algebra.v1._manifest_file(algebra.ref.DATA, archive, "history.parquet"),
        archive["files"]["history.parquet"]["sha256"],
        pins,
        src.HISTORY,
    )
    signed = prior._read(native.OUT / "report.json", "report_sha", pins)
    names = ("native-inputs.parquet", "native-predictions.parquet")
    morning_input, morning = (
        prior._table(native.OUT / name, signed["artifacts"][name], pins)
        for name in names
    )
    c.require(
        signed["authentic_morning_races"] == 6
        and signed["same_day_odds_mutation_all_stages_bitwise"]
        and _same_price_free_inputs(
            reports["numeric"], verified.specification["numeric"]
        ),
        "HURDLE_STABLEMATE_V8_INPUT_CONTRACT",
    )
    study.prior.baseline._align(morning_input, morning)
    native_cards = _available_mornings(morning, archive, prior_results, pins)
    # The historical projection and signed native card use only matched complete fields.
    working = prior._table(
        study.OUT / "official-obstacle-projections.parquet",
        prior._read(
            study.OUT / "official-obstacle-projections.json", "report_sha", pins
        )["projection_sha"],
        pins,
    )
    working = working.loc[working.race_id.isin(rows.race_id)].reset_index(drop=True)
    study.prior.baseline._align(rows, working, [*KEYS, *LABELS])
    return (
        release,
        verified,
        active,
        reports,
        filed,
        cards,
        prior_results,
        rows,
        working,
        raw,
        corrected,
        stages,
        stage_history,
        morning_input,
        morning,
        native_cards,
    )


def _same_price_free_inputs(left, right):
    return left == right and all(
        "odds" not in name.lower() for name in (*left, *FEATURES)
    )


def _fit(rows, archive, recipe, store):
    numeric = [*recipe["numeric"], *FEATURES]
    periods = rows.race_date.map(study.prior._anchor)
    results = np.full((len(rows), 3), np.nan)
    receipts, forecasts = {}, {}
    for anchor, (fit, tune, fold) in study._fit_parts(archive).items():
        selected = periods.eq(anchor)
        if not selected.any():
            continue
        target = rows.loc[selected]
        c.require(
            fit.race_date.max() < tune.race_date.min()
            and tune.race_date.max() <= (anchor - timedelta(days=8)).isoformat()
            and target.race_date.min() >= anchor.isoformat(),
            "HURDLE_STABLEMATE_TRAINING_CLOCK",
        )
        model, spec = study.training._model(
            fit, tune, recipe["original_recipe"], numeric
        )
        prediction = study._predict(model, target, spec)
        np.testing.assert_array_equal(
            prediction, study._predict(model, target.assign(**v8.ODDS_PROBE), spec)
        )
        results[selected] = prediction
        receipts[str(anchor)] = {
            "fold": fold,
            "files": study.prior._persist_fit(store, CANDIDATE, anchor, model, spec),
            "forecast_fields": int(target.race_id.nunique()),
            "trees_using_same_trainer_features": {
                name: int(model.feature_importance()[model.feature_name().index(name)])
                for name in FEATURES
            },
        }
        forecasts[str(anchor)] = (model, spec)
        print(anchor, "half-year fit done", flush=True)
    c.require(np.isfinite(results).all(), "HURDLE_STABLEMATE_FORECAST_COVERAGE")
    return results, receipts, forecasts


def _morning_predictions(witness, inputs, cards, loaded, model):
    tapes, reports = [], {}
    for stamp, (card, day, cutoff, history, formal) in cards.items():
        eligible = witness.race_date.eq(stamp)
        rows = witness.loc[eligible].reset_index(drop=True)
        source = inputs.loc[eligible].reset_index(drop=True)
        stock, first = v8._foundation(v8.ROOT, loaded, card, day, cutoff)
        c.require(
            first.proof["recent_formal_sed"] == formal, "HURDLE_STABLEMATE_SED_BINDING"
        )
        before = v8._chain(v8.ROOT, loaded, card, day, cutoff, stock, first)[-1]
        np.testing.assert_array_equal(
            first.probabilities, prior.replay.old._array(rows, "july_direct_root")
        )
        np.testing.assert_array_equal(
            before.probabilities, prior.replay.old._array(rows, "july_exact_v7")
        )
        book = TrainerPeers(history)
        model_input = book.project(_attach(source, card))
        predictor = study._predict(model[0], model_input, model[1])
        repriced = card.assign(**v8.ODDS_PROBE)
        price_input = book.project(_attach(source.assign(**v8.ODDS_PROBE), repriced))
        np.testing.assert_array_equal(
            predictor, study._predict(model[0], price_input, model[1])
        )
        start = v8.Stage(predictor, first.proof)
        candidate = v8._chain(v8.ROOT, loaded, card, day, cutoff, stock, start)[-1]
        check = v8._chain(v8.ROOT, loaded, repriced, day, cutoff, stock, start)[-1]
        np.testing.assert_array_equal(candidate.probabilities, check.probabilities)
        c.require(
            candidate.proof == check.proof, "HURDLE_STABLEMATE_MORNING_PRICE_PROOF"
        )
        tapes.append(
            study._frame(
                rows,
                {
                    "baseline_raw": first.probabilities,
                    "baseline_corrected": before.probabilities,
                    "candidate_raw": predictor,
                    "candidate_corrected": candidate.probabilities,
                },
            )
        )
        reports[stamp] = {
            "cutoff": cutoff.isoformat(),
            "formal_sed": formal,
            "race_ids": sorted(set(card.race_id)),
            "stablemate_races": sorted(
                set(model_input.loc[model_input.stablemate_count.gt(0), "race_id"])
            ),
            "base_fallbacks": before.proof.get("fallback_races", {}),
            "candidate_fallbacks": candidate.proof.get("fallback_races", {}),
        }
    return pd.concat(tapes, ignore_index=True), reports


def _read_array(tape, prefix):
    return prior.replay.old._array(tape, prefix)


def _scores(tape):
    return {
        name: study._score(
            tape,
            _read_array(tape, f"candidate_{name}"),
            _read_array(tape, f"baseline_{name}"),
        )
        for name in ("raw", "corrected")
    }


@threadpool_limits.wrap(limits=1)
def run(output, *, prepare_only):
    store = ArtifactStore(output.resolve())
    registration_path = store.path("registration.json")
    c.require(
        not store.path("report.json").exists(), "HURDLE_STABLEMATE_EXISTING_REPORT"
    )
    modules = (algebra, parity, native, prior, v8, study, study.training, src)
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in modules
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    (
        release,
        loaded,
        active,
        recipe,
        archive,
        cards,
        events,
        rows,
        working,
        raw,
        corrected,
        chain,
        replay,
        morning_input,
        morning,
        saved_cards,
    ) = _source(pins)
    panels = {
        "teacher_2024_25": rows.race_date.str[:4].isin(("2024", "2025")),
        **{year: rows.race_date.str[:4].eq(year) for year in ("2024", "2025", "2026")},
    }
    registration = c.seal(
        {
            "hypothesis": "JRDB obstacle horses declared by the same trainer in one race offer an additional within-stable peer comparison beyond each horse's and trainer's separate history.",
            "prediction_fields": list(FEATURES),
            "unproven_trainer_group_policy": "Numeric count zero and other new features missing. No raw trainer code as model input.",
            "historical_trainer_edge": "Average finished percentile for known first-time hurdle starters minus experienced stablemates in mixed fields. Completion failure contributes zero. Retain D−7 through D−730, exclude the current stablemates from that estimator, and shrink against eight neutral pseudo-observations.",
            "lookback_days": WINDOW_DAYS,
            "result_lag_days": src.LAG_DAYS,
            "train_label_embargo_days": 8,
            "current_control": release["release_sha"],
            "scheduled_route": active["active_sha"],
            "effective_date": active["effective_date"],
            "matched_source": "Signed revised 2024–26 raw v8 chronological foundation and fixed same v2–v7 algebra; six authentic saved mornings compared against the exact signed scheduled July-v8 model.",
            "historical_not_exact_live": True,
            "model_recipe": recipe["original_recipe"],
            "training": "Refit the same canonical LightGBM top-three Plackett–Luce foundation and recalibrate temperature each half-year, adding only the five registered features.",
            "strict_adoption_rule": "All three paired losses must decrease before and after corrections on pooled teachers and on saved mornings. This reused exploratory study alone does not authorize activation.",
            "panels": {
                n: sorted(set(rows.loc[s, "race_id"])) for n, s in panels.items()
            },
            "saved_morning_fields": sorted(set(morning.race_id)),
            "source_sha": pins,
            "same_day_odds_predictors": False,
        },
        "registration_sha",
    )
    if registration_path.exists():
        c.require(
            prior._read(registration_path, "registration_sha", {}) == registration,
            "HURDLE_STABLEMATE_LOCK_DRIFT",
        )
    else:
        store.write_json("registration.json", registration)
    print("sealed registration", registration["registration_sha"], flush=True)
    book = TrainerPeers(events)
    train = book.project(_attach(archive, cards))
    project = book.project(_attach(working, cards))
    for year in ("2024", "2025"):
        day = project.loc[project.race_date.str[:4].eq(year), "race_date"].iloc[37]
        end = (date.fromisoformat(day) - timedelta(days=src.LAG_DAYS)).isoformat()
        subset = working.loc[working.race_date.eq(day)].reset_index(drop=True)
        independent = TrainerPeers(events.loc[events.race_date.le(end)])
        rebuilt = independent.project(_attach(subset, cards))
        np.testing.assert_array_equal(
            project.loc[project.race_date.eq(day), list(FEATURES)],
            rebuilt[list(FEATURES)],
        )
    if prepare_only:
        print(
            "registered inputs ready",
            len(train),
            len(project),
            int(project.loc[project.stablemate_count.gt(0), "race_id"].nunique()),
            flush=True,
        )
        return registration_path
    candidate, fits, models = _fit(project, train, recipe, store)
    baseline = _read_array(corrected, "canonical_v7")
    rebuilt, _ = algebra._apply(rows, raw, chain, replay)
    np.testing.assert_allclose(rebuilt["v7"], baseline, atol=1e-12, rtol=0)
    plain, _ = algebra._apply(rows, candidate, chain, replay)
    repriced, _ = algebra._apply(rows.assign(**v8.ODDS_PROBE), candidate, chain, replay)
    for version, predicted in plain.items():
        np.testing.assert_array_equal(predicted, repriced[version])
    historical = study._frame(
        rows,
        {
            "baseline_raw": raw,
            "baseline_corrected": baseline,
            "candidate_raw": candidate,
            "candidate_corrected": plain["v7"],
        },
    )
    historic_path = store.write_parquet("archived-predictions.parquet", historical)
    print("scoring saved morning against signed v8", flush=True)
    actual, available = _morning_predictions(
        morning, morning_input, saved_cards, loaded, models[release["period"]["anchor"]]
    )
    morning_path = store.write_parquet("morning-predictions.parquet", actual)
    metrics = {name: _scores(historical.loc[mask]) for name, mask in panels.items()}
    metrics["saved_morning"] = _scores(actual)
    passes = all(
        arm["all_three_improved"]
        for key in ("teacher_2024_25", "saved_morning")
        for arm in metrics[key].values()
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "control_release_sha": release["release_sha"],
                "actual_halfyear_refits": len(fits),
                "fits": fits,
                "archive_matching": {
                    key: int(mask.groupby(rows.race_id).any().sum())
                    for key, mask in panels.items()
                },
                "coentered_races_by_panel": {
                    key: int(
                        rows.loc[
                            mask & project.stablemate_count.gt(0), "race_id"
                        ].nunique()
                    )
                    for key, mask in panels.items()
                },
                "morning_receipts": available,
                "scores": metrics,
                "same_day_odds_mutation_bitwise": True,
                "historical_seven_stage_control_replayed_to_1e_12": True,
                "saved_exact_v8_bitwise": True,
                "strict_metrics_gate_passed": passes,
                "new_independent_holdout_races": 0,
                "production_changed": False,
                "files": {
                    path.name: c.file_sha(path)
                    for path in (historic_path, morning_path)
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    print(run(args.output, prepare_only=args.prepare_only), flush=True)
