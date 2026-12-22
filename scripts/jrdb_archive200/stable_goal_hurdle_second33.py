"""Run the second fixed 33-round v8 hurdle campaign and its historical confirmation."""

from __future__ import annotations

import argparse
import signal
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_hurdle_33_early_confirmation as earlier
from . import stable_goal_hurdle_33_hypotheses as first
from . import stable_goal_hurdle_second_catalog as catalog

c, study, prior, source, v8 = first.c, first.study, first.prior, first.source, first.v8
OUT = first.OUT.with_name("stable-goal-hurdle-second33-20261205-v2")
CONFIRM = first.OUT.with_name("stable-goal-hurdle-second33-early-20261205-v2")


def _inference(rule, rows):
    if rule.mode == "replace":
        return rule.transform(rows)
    return rows


def _train(rule, train, tune, recipe, anchor):
    training = study.training
    numeric = recipe["numeric"]
    settings = recipe["original_recipe"]
    if rule.mode == "train_only":
        train = rule.transform(train, fitting=True)
    else:
        train = _inference(rule, train)
    tune = _inference(rule, tune)
    if rule.mode == "calibrate":
        tune = tune.loc[rule.transform(tune, anchor)]
        c.require(tune.race_id.nunique() >= 20, "HURDLE_SECOND_CALIBRATION_SUPPORT")
    if rule.mode not in ("weight", "stages"):
        return training._model(train, tune, settings, numeric)

    ranking = training.ranking
    label, sizes, starts, stages = ranking._stage_layout(train)
    weights = np.ones(len(train))
    phase = np.broadcast_to(
        np.asarray(settings["stage_weights"], float), (len(train), len(stages))
    ).copy()
    proposed = rule.transform(train, anchor)
    if rule.mode == "weight":
        weights = proposed / np.mean(proposed)
    else:
        phase *= proposed
    phase /= phase.sum(axis=1, keepdims=True)
    c.require(
        np.isfinite(weights).all()
        and np.isfinite(phase).all()
        and (weights > 0).all()
        and (phase > 0).all()
        and np.array_equal(weights, np.repeat(weights[starts], sizes))
        and np.array_equal(phase, np.repeat(phase[starts], sizes, axis=0)),
        "HURDLE_SECOND_TRAINING_RACE_UNITS",
    )

    def objective(score, data):
        c.require(
            np.array_equal(data.get_label(), label), "HURDLE_SECOND_TRAINING_LABELS"
        )
        gradient = np.zeros_like(score)
        hessian = np.zeros_like(score)
        for (risk, observed), w in zip(stages, phase.T, strict=True):
            forecast = ranking._stage_prob(score, risk, sizes, starts)
            gradient += w * (forecast - observed)
            hessian += w * forecast * (1 - forecast)
        floor = ranking.race.PROFILE["hessian_floor"]
        return weights * gradient, np.maximum(weights * hessian, floor)

    model = lgb.train(
        {
            **ranking.PARAMS,
            "objective": objective,
            "num_leaves": settings["leaves"],
            "min_data_in_leaf": 55,
            "lambda_l2": 10.0,
        },
        lgb.Dataset(
            training._matrix(train, numeric), label=label, feature_name=list(numeric)
        ),
        num_boost_round=settings["trees"],
    )
    logits = model.predict(
        training._matrix(tune, numeric), raw_score=True, num_threads=1
    )
    spec = {
        "numeric": list(numeric),
        "temperatures": training.v7._temperatures(logits, tune, "shared"),
        "objective": "top-three-plackett-luce",
    }
    return model, spec


def _forecast(rule, parts, rows, recipe, store):
    periods = rows.race_date.map(study.prior._anchor)
    variant = np.full((len(rows), 3), np.nan)
    receipts, latest = {}, None
    for anchor, (learn, tune, fold) in parts.items():
        match = periods.eq(anchor)
        if not match.any():
            continue
        selected = rows.loc[match]
        c.require(
            learn.race_date.max() < tune.race_date.min()
            and tune.race_date.max() <= (anchor - timedelta(days=8)).isoformat()
            and selected.race_date.min() >= anchor.isoformat(),
            "HURDLE_SECOND_HALF_YEAR_CLOCK",
        )
        model, spec = _train(rule, learn, tune, recipe, anchor)
        predicted = study._predict(model, _inference(rule, selected), spec)
        np.testing.assert_array_equal(
            predicted,
            study._predict(
                model, _inference(rule, selected.assign(**v8.ODDS_PROBE)), spec
            ),
        )
        variant[match] = predicted
        receipts[str(anchor)] = {
            "fold": fold,
            "files": study.prior._persist_fit(store, rule.name, anchor, model, spec),
        }
        latest = str(anchor), model, spec
    c.require(np.isfinite(variant).all(), "HURDLE_SECOND_PREDICTION_COVERAGE")
    return variant, receipts, latest


class Morning:
    def __init__(self, witness, inputs, cards, loaded):
        self.witness = witness
        self.inputs = inputs
        self.cards = cards
        self.loaded = loaded
        self.control = {}

    def _graph(self, card, day, cutoff, stock, initial):
        return v8._chain(v8.ROOT, self.loaded, card, day, cutoff, stock, initial)[-1]

    def evaluate(self, rule, model, spec, graph):
        witness = self.witness
        raw = study._predict(model, _inference(rule, self.inputs), spec)
        altered = _inference(rule, self.inputs.assign(**v8.ODDS_PROBE))
        np.testing.assert_array_equal(raw, study._predict(model, altered, spec))
        control_raw = source._read_array(witness, "july_direct_root")
        vectors = {"candidate_raw": raw, "baseline_raw": control_raw}
        if graph:
            control_adjusted = source._read_array(witness, "july_exact_v7")
            corrected = np.empty(raw.shape)
            for stamp, (card, day, cutoff, _, formal) in self.cards.items():
                on = witness.race_date.eq(stamp)
                if stamp not in self.control:
                    stock, start = v8._foundation(
                        v8.ROOT, self.loaded, card, day, cutoff
                    )
                    old = self._graph(card, day, cutoff, stock, start)
                    np.testing.assert_array_equal(start.probabilities, control_raw[on])
                    np.testing.assert_array_equal(
                        old.probabilities, control_adjusted[on]
                    )
                    c.require(
                        start.proof["recent_formal_sed"] == formal,
                        "HURDLE_SECOND_NATIVE_SED",
                    )
                    self.control[stamp] = stock, start.proof
                stock, proof = self.control[stamp]
                initial = v8.Stage(raw[on], proof)
                candidate = self._graph(card, day, cutoff, stock, initial)
                changed = self._graph(
                    card.assign(**v8.ODDS_PROBE), day, cutoff, stock, initial
                )
                np.testing.assert_array_equal(
                    candidate.probabilities, changed.probabilities
                )
                c.require(
                    candidate.proof == changed.proof,
                    "HURDLE_SECOND_NATIVE_PRICE_PARITY",
                )
                corrected[on] = candidate.probabilities
            vectors.update(
                candidate_corrected=corrected, baseline_corrected=control_adjusted
            )
        scores = {"raw": study._score(witness, raw, control_raw)}
        if graph:
            scores["corrected"] = study._score(witness, corrected, control_adjusted)
        return study._frame(witness, vectors), scores


def _lock(store, registration):
    filename = store.path("registration.json")
    if filename.exists():
        c.require(
            prior._read(filename, "registration_sha", {}) == registration,
            "HURDLE_SECOND_REGISTRATION_DRIFT",
        )
    else:
        store.write_json(filename.name, registration)
    return filename


def _status(store, registration, rounds):
    count = len(rounds)
    report = c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "rounds_completed": count,
            "remaining": len(catalog.CATALOG) - count,
            "actual_halfyear_fits": sum(len(item["model_fits"]) for item in rounds),
            "shortlisted_for_independent_replay": [
                r["hypothesis"] for r in rounds if r["teacher_and_forward_improved"]
            ],
            "nonidentical_prediction_rounds": sum(
                r["changed_raw_runner_rows"] > 0 for r in rounds
            ),
            "decisions": {r["hypothesis"]: r["round_sha"] for r in rounds},
            "worker_elapsed_seconds": sum(r["elapsed_seconds"] for r in rounds),
            "same_day_market_odds_used": False,
            "production_changed": False,
        },
        "report_sha",
    )
    path = (
        "final-report.json" if not report["remaining"] else f"progress/{count:03d}.json"
    )
    return store.write_json(path, report)


def _stop_request():
    state = [False]

    def stop(*_):
        state[0] = True

    signal.signal(signal.SIGUSR1, stop)
    return state


def _exercise(rules, parts, archive, inputs, working, numeric):
    prep = {}
    for rule in rules:
        changes = 0
        for anchor, (learn, tune, _) in parts.items():
            if rule.mode in ("weight", "stages"):
                variation = np.asarray(rule.transform(learn, anchor), dtype=float)
                c.require(
                    np.isfinite(variation).all() and (variation > 0).all(),
                    "HURDLE_SECOND_PREP_WEIGHT",
                )
                if rule.mode == "weight":
                    variation /= variation.mean()
                changes += int(np.count_nonzero(variation != 1))
            elif rule.mode == "calibrate":
                eligible = rule.transform(tune, anchor)
                c.require(
                    tune.loc[eligible].race_id.nunique() >= 20,
                    "HURDLE_SECOND_PREP_CALIBRATION",
                )
                changes += int(np.count_nonzero(~eligible))
        if rule.mode in ("replace", "train_only"):
            changed = (
                rule.transform(archive, fitting=True)
                if rule.mode == "train_only"
                else _inference(rule, archive)
            )
            base_value = study.training._matrix(archive, numeric)
            new_value = study.training._matrix(changed, numeric)
            changes = int(
                np.count_nonzero(
                    ~(
                        (base_value == new_value)
                        | (np.isnan(base_value) & np.isnan(new_value))
                    )
                )
            )
        c.require(changes > 0, f"HURDLE_SECOND_NO_EXPERIMENT:{rule.name}")
        for cohort in (inputs, working):
            after = _inference(rule, cohort)
            np.testing.assert_array_equal(after[earlier.KEYS], cohort[earlier.KEYS])
            transformed = study.training._matrix(after, numeric)
            price_probe = _inference(rule, cohort.assign(**v8.ODDS_PROBE))
            np.testing.assert_array_equal(
                transformed, study.training._matrix(price_probe, numeric)
            )
        prep[rule.name] = changes
    return prep


@threadpool_limits.wrap(limits=1)
def run(output, *, prepare_only, maximum):
    store = ArtifactStore(output.resolve())
    stop = _stop_request()
    pins = {
        str(Path(m.__file__).resolve()): c.file_sha(m.__file__)
        for m in (catalog, earlier, first, source, v8, study, study.training)
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    (
        release,
        loaded,
        active,
        recipe,
        archive,
        _,
        _,
        rows,
        working,
        raw,
        corrected,
        chain,
        history,
        morning_input,
        morning,
        cards,
    ) = source._source(pins)
    last = prior._read(first.OUT / "final-report.json", "report_sha", pins)
    original = prior._read(first.OUT / "registration.json", "registration_sha", pins)
    prior_replay = prior._read(
        first.OUT / "historical-replay-receipt.json", "receipt_sha", pins
    )
    older = prior._read(earlier.OUT / "registration.json", "registration_sha", pins)
    c.require(
        last["rounds_completed"] == 33
        and last["registration_sha"]
        == original["registration_sha"]
        == prior_replay["registration_sha"]
        and prior_replay["all_7_stages_cache_vs_uncached_bitwise"]
        and original["control_release_sha"] == release["release_sha"],
        "HURDLE_SECOND_FIRST_CAMPAIGN_CONTROL",
    )
    masks = {
        "teacher_2024_25": rows.race_date.str[:4].isin(("2024", "2025")),
        **{year: rows.race_date.str[:4].eq(year) for year in ("2024", "2025", "2026")},
    }
    rules = catalog.CATALOG
    c.require(
        len({rule.name for rule in rules}) == len(rules) == 33
        and not set(last["decisions"]).intersection(rule.name for rule in rules),
        "HURDLE_SECOND_DISTINCT_HYPOTHESES",
    )
    parts = study._fit_parts(archive)
    lock = c.seal(
        {
            "control_release_sha": release["release_sha"],
            "control_route_sha": active["active_sha"],
            "first_campaign_report_sha": last["report_sha"],
            "hypotheses": [
                {"name": rule.name, "mode": rule.mode, "reason": rule.reason}
                for rule in rules
            ],
            "features": recipe["numeric"],
            "canonical_training_recipe": recipe["original_recipe"],
            "same_day_market_odds_used": False,
            "primary_race_ids": {
                key: sorted(set(rows.loc[mask, "race_id"]))
                for key, mask in masks.items()
            },
            "saved_native_race_ids": sorted(set(morning.race_id)),
            "selection_rule": "All three score decreases in each raw/corrected view on pooled 2024–25 and 2026. Apply original point-in-time saved morning stages to those candidates; six saved races are a secondary diagnostic.",
            "preregistered_confirmation": {
                "independent_of_this_selection": True,
                "older_baseline_previously_evaluated": True,
                "race_ids_by_year": older["field_ids"],
                "basis_registration_sha": older["registration_sha"],
                "selection": "All fixed survivors, independently refit at the four preexisting signed 2019/20 January/July folds. No model or rule changes after primary scores.",
                "comparison": "Same pre-anchor vintage analogues and earlier-only v2–v7 fit. Three losses decrease in each year and pooled, before and after corrections.",
            },
            "sources": pins,
        },
        "registration_sha",
    )
    if prepare_only:
        probe = _exercise(
            rules, parts, archive, morning_input, working, recipe["numeric"]
        )
        path = _lock(store, lock)
        store.write_json(
            "prefit-probe.json",
            c.seal(
                {
                    "registration_sha": lock["registration_sha"],
                    "operations_affected_by_rule": probe,
                },
                "receipt_sha",
            ),
        )
        return path
    _lock(store, lock)
    proof = prior._read(store.path("prefit-probe.json"), "receipt_sha", {})
    c.require(
        proof["registration_sha"] == lock["registration_sha"],
        "HURDLE_SECOND_PREFIT_PROBE_REQUIRED",
    )
    observer = first.HistoricalReplay(rows, history, chain)
    stock = observer.apply(raw)
    np.testing.assert_allclose(
        stock["v7"], source._read_array(corrected, "canonical_v7"), atol=1e-12, rtol=0
    )
    shifted = observer.apply(raw, price_probe=True)
    for stage in stock:
        np.testing.assert_array_equal(stock[stage], shifted[stage])
    base = study._frame(rows, {"baseline_raw": raw, "baseline_corrected": stock["v7"]})
    prior_tape = prior._table(
        first.OUT / "historic-baseline.parquet", prior_replay["control_tape_sha"], {}
    )
    study.prior.baseline._align(base, prior_tape, [*earlier.KEYS, *earlier.LABELS])
    np.testing.assert_array_equal(
        source._read_array(base, "baseline_raw"),
        source._read_array(prior_tape, "baseline_raw"),
    )
    np.testing.assert_allclose(
        source._read_array(base, "baseline_corrected"),
        source._read_array(prior_tape, "baseline_corrected"),
        atol=1e-12,
        rtol=0,
    )
    native = Morning(morning, morning_input, cards, loaded)
    print(
        "frozen control and prompt-independent early cohort verified",
        lock["registration_sha"],
        flush=True,
    )
    rounds = []
    for index, rule in enumerate(rules, 1):
        if maximum is not None and index > maximum:
            break
        file = f"rounds/{index:03d}-{rule.name}.json"
        if store.path(file).exists():
            rounds.append(first._read_round(store, file, lock["registration_sha"]))
            continue
        if stop[0]:
            break
        start = monotonic()
        variant, models, latest = _forecast(rule, parts, working, recipe, store)
        graph = observer.apply(variant)["v7"]
        archive_tape = base.assign(
            **{
                f"candidate_{stage}_{head}": p[:, i]
                for stage, p in (("raw", variant), ("corrected", graph))
                for i, head in enumerate(source.HEADS)
            }
        )
        archive_scores = {
            key: source._scores(archive_tape.loc[mask]) for key, mask in masks.items()
        }
        shortlist = all(
            points["all_three_improved"]
            for key in ("teacher_2024_25", "2026")
            for points in archive_scores[key].values()
        )
        c.require(
            latest[0] == release["period"]["anchor"] and len(models) == 6,
            "HURDLE_SECOND_MODERN_RETRAIN_COVERAGE",
        )
        saved, requested = native.evaluate(rule, *latest[1:], shortlist)
        files = {
            f"forecasts/{index:03d}-{name}.parquet": frame
            for name, frame in (("archive", archive_tape), ("morning", saved))
        }
        puts = {
            path: c.file_sha(store.write_parquet(path, frame))
            for path, frame in files.items()
        }
        for item in models.values():
            puts.update(item["files"])
        record = c.seal(
            {
                "registration_sha": lock["registration_sha"],
                "round": index,
                "hypothesis": rule.name,
                "mode": rule.mode,
                "teacher_and_forward_improved": shortlist,
                "decision": "independent_replay_needed"
                if shortlist
                else "retain_control",
                "model_fits": models,
                "past_scores": archive_scores,
                "saved_morning_scores": requested,
                "changed_raw_runner_rows": int(np.any(variant != raw, axis=1).sum()),
                "same_day_market_odds_used": False,
                "elapsed_seconds": monotonic() - start,
                "files": puts,
            },
            "round_sha",
        )
        store.write_json(file, record)
        rounds.append(record)
        _status(store, lock, rounds)
        print(
            f"{index:02d}/33 {rule.name}: {record['decision']} ({record['elapsed_seconds']:.1f}s)",
            flush=True,
        )
    return _status(store, lock, rounds)


@threadpool_limits.wrap(limits=1)
def confirm(output, campaign_path):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(m.__file__).resolve()): c.file_sha(m.__file__)
        for m in (catalog, earlier, earlier.archive, earlier.layers, earlier.middle)
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    main = prior._read(campaign_path / "registration.json", "registration_sha", pins)
    report = prior._read(campaign_path / "final-report.json", "report_sha", pins)
    c.require(
        report["rounds_completed"] == 33
        and report["registration_sha"] == main["registration_sha"],
        "HURDLE_SECOND_CONFIRM_MAIN_SCOPE",
    )
    locked = main["preregistered_confirmation"]
    basis = prior._read(earlier.OUT / "registration.json", "registration_sha", pins)
    c.require(
        basis["registration_sha"] == locked["basis_registration_sha"]
        and basis["field_ids"] == locked["race_ids_by_year"],
        "HURDLE_SECOND_CONFIRM_FIELDS_DRIFT",
    )
    selected_names = report["shortlisted_for_independent_replay"]
    rules = [rule for rule in catalog.CATALOG if rule.name in selected_names]
    c.require(
        sorted(rule.name for rule in rules) == sorted(selected_names),
        "HURDLE_SECOND_CONFIRM_UNKNOWN_SETTING",
    )
    chosen = {}
    source_store = ArtifactStore(campaign_path)
    for index, rule in enumerate(catalog.CATALOG, 1):
        if rule not in rules:
            continue
        filename = f"rounds/{index:03d}-{rule.name}.json"
        item = first._read_round(source_store, filename, main["registration_sha"])
        c.require(
            item["round_sha"] == report["decisions"][rule.name],
            "HURDLE_SECOND_CONFIRM_CANDIDATE_DRIFT",
        )
        chosen[rule.name] = item["round_sha"]
        pins[str(campaign_path / filename)] = c.file_sha(campaign_path / filename)
    (
        _,
        _,
        folds,
        recipe,
        profile,
        selected,
        features,
        reference,
        training,
        history,
        clocks,
        coefficients,
    ) = earlier._source(pins)
    for year in earlier.YEARS:
        actual = sorted(
            set(selected.loc[selected.race_date.str[:4].eq(str(year)), "race_id"])
        )
        c.require(
            actual == locked["race_ids_by_year"][str(year)],
            "HURDLE_SECOND_CONFIRM_MATCHED_FIELDS",
        )
    registration = c.seal(
        {
            "campaign_report_sha": report["report_sha"],
            "campaign_registration_sha": main["registration_sha"],
            "lock_confirmed": locked,
            "selected": chosen,
            "sources": pins,
            "same_day_market_odds_used": False,
        },
        "registration_sha",
    )
    _lock(store, registration)
    results = {}
    if rules:
        controls = earlier._controls(
            profile, selected, reference, history, clocks, coefficients
        )
        parts = {}
        for key, meta in folds["folds"].items():
            anchor = date.fromisoformat(key)
            if anchor.year in earlier.YEARS:
                fit, tune = (
                    training.loc[
                        training.race_date.between(
                            meta[f"{key}_first"], meta[f"{key}_last"]
                        )
                    ]
                    for key in ("fit", "calibration")
                )
                parts[anchor] = fit, tune, meta
        print("2019–20 matched control replayed across seven stages", flush=True)
    for rule in rules:
        raw, model_fits, _ = _forecast(rule, parts, features, recipe, store)
        c.require(len(model_fits) == 4, "HURDLE_SECOND_CONFIRM_HALF_YEAR_COVERAGE")
        results_by_year, pieces = {}, []
        for year, (
            stage,
            projected,
            higher,
            book,
            baseline,
            fallback,
            support,
        ) in controls.items():
            include = selected.race_date.str[:4].eq(str(year))
            candidate, checks, observed = earlier.archive._alternate(
                stage, raw[include], projected, *higher, book
            )
            changed_stage = replace(stage, rows=stage.rows.assign(**v8.ODDS_PROBE))
            changed, price_checks, price_observed = earlier.archive._alternate(
                changed_stage, raw[include], projected, *higher, book
            )
            for key in earlier.STAGES:
                np.testing.assert_array_equal(candidate[key], changed[key])
            c.require(
                checks == fallback == price_checks
                and observed == support == price_observed,
                "HURDLE_SECOND_CONFIRM_SUPPORT_SCOPE",
            )
            results_by_year[str(year)] = earlier.archive._scores(
                stage.rows, baseline, candidate
            )
            pieces.append(
                study._frame(
                    stage.rows,
                    {
                        **{f"baseline_{key}": val for key, val in baseline.items()},
                        **{f"candidate_{key}": val for key, val in candidate.items()},
                    },
                )
            )
        combined = pd.concat(pieces, ignore_index=True)
        pooled = earlier.archive._scores(
            combined,
            {
                key: source._read_array(combined, f"baseline_{key}")
                for key in earlier.STAGES
            },
            {
                key: source._read_array(combined, f"candidate_{key}")
                for key in earlier.STAGES
            },
        )
        tape = store.write_parquet(f"forecasts/{rule.name}.parquet", combined)
        record = c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "candidate_source_round_sha": chosen[rule.name],
                "by_year": results_by_year,
                "combined": pooled,
                "strictly_improved_every_period": all(
                    period[key]["all_three_improved"]
                    for period in (*results_by_year.values(), pooled)
                    for key in ("v1", "v7")
                ),
                "model_fits": model_fits,
                "prediction_sha": c.file_sha(tape),
                "same_day_market_odds_used": False,
            },
            "candidate_sha",
        )
        store.write_json(f"candidates/{rule.name}.json", record)
        results[rule.name] = record
        print(rule.name, record["strictly_improved_every_period"], flush=True)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "candidate_count": len(results),
                "races": selected.race_id.nunique() if results else 0,
                "runners": len(selected) if results else 0,
                "results": results,
                "actual_halfyear_fits": sum(
                    len(m["model_fits"]) for m in results.values()
                ),
                "suitable_for_further_adoption_review": sorted(
                    name
                    for name, row in results.items()
                    if row["strictly_improved_every_period"]
                ),
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--campaign", type=Path, default=OUT)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--max-rounds", type=int)
    args = parser.parse_args()
    if args.confirm:
        print(confirm(args.output or CONFIRM, args.campaign.resolve()), flush=True)
    else:
        print(
            run(
                args.output or OUT,
                prepare_only=args.prepare_only,
                maximum=args.max_rounds,
            ),
            flush=True,
        )
