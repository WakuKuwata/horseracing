"""Relearn 33 distinct hurdle hypotheses against the signed v8 foundation."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_hurdle_hypothesis_catalog as catalog
from . import stable_goal_hurdle_stablemates as source

c, study, prior, algebra, v8 = (
    source.c,
    source.study,
    source.prior,
    source.algebra,
    source.v8,
)
KEYS, LABELS = source.KEYS, source.LABELS
OUT = study.OUT.with_name("stable-goal-hurdle-33-hypotheses-20261205-v1")


class HistoricalReplay:
    """Cache only deterministic JRDB projections shared across control and candidates."""

    def __init__(self, rows, history, chain):
        self.rows = rows
        self.history = history
        self.chain = chain
        self.form = {}
        self.collateral = {}
        self.bridge = None
        self.form_project = algebra.v4.research._form
        self.collateral_project = history["collateral"].project
        self.bridge_project = history["bridge"].bridge_gate

    def project_form(self, ratings, field, clocks):
        race = field.race_id.iloc[0]
        horses = tuple(field.horse_number)
        if race not in self.form:
            self.form[race] = horses, self.form_project(ratings, field, clocks)
        numbers, feature = self.form[race]
        c.require(numbers == horses, "HURDLE_CATALOG_FORM_CACHE_ROSTER")
        return feature.copy()

    def project_collateral(self, panel):
        field = panel.rows
        race = field.race_id.iloc[0]
        horses = tuple(field.horse_number)
        if race not in self.collateral:
            self.collateral[race] = horses, self.collateral_project(panel)
        numbers, feature = self.collateral[race]
        c.require(numbers == horses, "HURDLE_CATALOG_COLLATERAL_CACHE_ROSTER")
        return feature.copy()

    def project_bridge(self, panel):
        c.require(
            self.rows[KEYS].equals(panel.rows[KEYS]),
            "HURDLE_CATALOG_BRIDGE_CACHE_ROSTER",
        )
        if self.bridge is None:
            self.bridge = self.bridge_project(panel)
        return self.bridge.copy()

    def apply(self, raw, *, price_probe=False):
        rows = self.rows.assign(**v8.ODDS_PROBE) if price_probe else self.rows
        with (
            patch.object(algebra.v4.research, "_form", self.project_form),
            patch.object(
                self.history["collateral"], "project", self.project_collateral
            ),
            patch.object(self.history["bridge"], "bridge_gate", self.project_bridge),
        ):
            result, _ = algebra._apply(rows, raw, self.chain, self.history)
        c.require(len(result) == 7, "HURDLE_CATALOG_HISTORICAL_STAGE_COUNT")
        return result


def _column(frame, name, calculate):
    values = calculate(catalog.InputField(frame))
    c.require(
        values.index.equals(frame.index)
        and not np.isinf(values.to_numpy(float, na_value=np.nan)).any(),
        "HURDLE_CATALOG_FEATURE_VALUES",
    )
    return frame.assign(**{name: values})


def _fit(parts, rows, recipe, name, store):
    numeric = [*recipe["numeric"], name]
    variant = np.full((len(rows), 3), np.nan)
    periods = rows.race_date.map(study.prior._anchor)
    receipts, latest = {}, None
    for anchor, (learn, tune, fold) in parts.items():
        target = periods.eq(anchor)
        if not target.any():
            continue
        fields = rows.loc[target]
        c.require(
            learn.race_date.max() < tune.race_date.min() < fields.race_date.min(),
            "HURDLE_CATALOG_FIT_CHRONOLOGY",
        )
        model, spec = study.training._model(
            learn, tune, recipe["original_recipe"], numeric
        )
        variant[target] = study._predict(model, fields, spec)
        np.testing.assert_array_equal(
            variant[target], study._predict(model, fields.assign(**v8.ODDS_PROBE), spec)
        )
        receipts[str(anchor)] = {
            "fit_races": fold["fit_races"],
            "calibration_races": fold["calibration_races"],
            "latest_result": fold["calibration_last"],
            "files": study.prior._persist_fit(store, name, anchor, model, spec),
            "new_feature_split_count": int(model.feature_importance()[-1]),
        }
        latest = str(anchor), model, spec
    c.require(
        np.isfinite(variant).all() and len(receipts) == 6,
        "HURDLE_CATALOG_REFIT_COVERAGE",
    )
    return variant, receipts, latest


class NativeMorning:
    def __init__(self, witness, original_input, cards, loaded):
        self.witness = witness
        self.input = original_input
        self.cards = cards
        self.loaded = loaded
        self.source = {}

    def evaluate(self, model, spec, name, calculate, *, full_graph):
        augmented = _column(self.input, name, calculate)
        probe = _column(self.input.assign(**v8.ODDS_PROBE), name, calculate)
        result = study._predict(model, augmented, spec)
        np.testing.assert_array_equal(result, study._predict(model, probe, spec))
        old_raw = source._read_array(self.witness, "july_direct_root")
        baseline = {"baseline_raw": old_raw, "candidate_raw": result}
        if full_graph:
            before, after = [], []
            for stamp, (card, day, cutoff, _, formal) in self.cards.items():
                selection = self.witness.race_date.eq(stamp)
                if stamp not in self.source:
                    stock, first = v8._foundation(
                        v8.ROOT, self.loaded, card, day, cutoff
                    )
                    original = v8._chain(
                        v8.ROOT, self.loaded, card, day, cutoff, stock, first
                    )[-1]
                    np.testing.assert_array_equal(
                        first.probabilities, old_raw[selection]
                    )
                    np.testing.assert_array_equal(
                        original.probabilities,
                        source._read_array(
                            self.witness.loc[selection], "july_exact_v7"
                        ),
                    )
                    c.require(
                        first.proof["recent_formal_sed"] == formal,
                        "HURDLE_CATALOG_SAVED_CUTOFF",
                    )
                    self.source[stamp] = stock, first, original
                stock, first, original = self.source[stamp]
                candidate_start = v8.Stage(result[selection], first.proof)
                candidate = v8._chain(
                    v8.ROOT, self.loaded, card, day, cutoff, stock, candidate_start
                )[-1]
                price_card = card.assign(**v8.ODDS_PROBE)
                changed = v8._chain(
                    v8.ROOT,
                    self.loaded,
                    price_card,
                    day,
                    cutoff,
                    stock,
                    candidate_start,
                )[-1]
                np.testing.assert_array_equal(
                    candidate.probabilities, changed.probabilities
                )
                c.require(
                    candidate.proof == changed.proof,
                    "HURDLE_CATALOG_SAVED_PRICE_PARITY",
                )
                before.append(original.probabilities)
                after.append(candidate.probabilities)
            baseline["baseline_corrected"] = np.concatenate(before)
            baseline["candidate_corrected"] = np.concatenate(after)
        scores = {"raw": study._score(self.witness, result, old_raw)}
        if full_graph:
            scores["corrected"] = study._score(
                self.witness,
                baseline["candidate_corrected"],
                baseline["baseline_corrected"],
            )
        return study._frame(self.witness, baseline), scores


def _read_round(store, filename, expected):
    log = prior._read(store.path(filename), "round_sha", {})
    c.require(
        log["registration_sha"] == expected
        and all(
            c.file_sha(store.path(f)) == digest for f, digest in log["files"].items()
        ),
        "HURDLE_CATALOG_ROUND_DRIFT",
    )
    return log


def _progress(store, registration, records):
    shortlist = [r["hypothesis"] for r in records if r["teacher_and_forward_improved"]]
    result = c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "rounds_completed": len(records),
            "remaining": len(catalog.HYPOTHESES) - len(records),
            "actual_halfyear_fits": sum(len(item["model_fits"]) for item in records),
            "shortlisted_for_independent_replay": shortlist,
            "maximum_fit_workers": 1,
            "same_day_market_odds_used": False,
            "production_changed": False,
            "decisions": {r["hypothesis"]: r["round_sha"] for r in records},
            "worker_elapsed_seconds": sum(r["elapsed_seconds"] for r in records),
        },
        "report_sha",
    )
    return store.write_json("report.json", result)


@threadpool_limits.wrap(limits=1)
def run(output, *, prepare_only=False, max_rounds=None):
    store = ArtifactStore(output.resolve())
    modules = (catalog, source, algebra, v8, study, study.training)
    pins = {str(Path(m.__file__).resolve()): c.file_sha(m.__file__) for m in modules}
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
    control = source._read_array(corrected, "canonical_v7")
    control_tape = study._frame(
        rows, {"baseline_raw": raw, "baseline_corrected": control}
    )
    masks = {
        "teacher_2024_25": rows.race_date.str[:4].isin(("2024", "2025")),
        **{year: rows.race_date.str[:4].eq(year) for year in ("2024", "2025", "2026")},
    }
    registration = c.seal(
        {
            "control_release_sha": release["release_sha"],
            "control_route_sha": active["active_sha"],
            "hypotheses": [
                {"feature": name, "reason": why} for name, why, _ in catalog.HYPOTHESES
            ],
            "history": "Use existing signed v8 JRDB numeric inputs only, D−7 formal SED semantics on revised archive and exact information cutoff on saved mornings.",
            "score_policy": "Compare paired winner NLL, top-two Brier and paid-place Brier before and after fixed v2–v7 corrections. Require all three decreases in both stages on pooled 2024–25 teachers and 2026 forward fields for shortlist; full saved native graph is supplementary on eligible candidates.",
            "roster_role": "Previously evaluated full matched fields; 2026 is chronological forward in each fit, not independent selection evidence.",
            "races_by_panel": {
                name: sorted(set(rows.loc[mask, "race_id"]))
                for name, mask in masks.items()
            },
            "saved_morning_races": sorted(set(morning.race_id)),
            "fixed_recipe": recipe["original_recipe"],
            "archive_field_features": "Within-race transforms use only the matched card and already-available JRDB predictors. Missing inputs preserve unavailable status in numerical features.",
            "fixed_feature_order": recipe["numeric"],
            "label_embargo_days": 8,
            "control_input_pins": pins,
            "same_day_jra_odds_predictors": False,
        },
        "registration_sha",
    )
    path = store.path("registration.json")
    if path.exists():
        c.require(
            prior._read(path, "registration_sha", {}) == registration,
            "HURDLE_CATALOG_REGISTRATION_DRIFT",
        )
    else:
        store.write_json("registration.json", registration)
    c.require(
        len({name for name, _, _ in catalog.HYPOTHESES}) == 33,
        "HURDLE_CATALOG_NOT_DISTINCT",
    )
    parts = study._fit_parts(archive)
    if prepare_only:
        sample = working.loc[working.race_date.eq(working.race_date.iloc[0])]
        for name, _, calculate in catalog.HYPOTHESES:
            all_rows = _column(working, name, calculate)
            just_one = _column(sample, name, calculate)
            np.testing.assert_array_equal(
                all_rows.loc[sample.index, name], just_one[name]
            )
            _column(morning_input, name, calculate)
        print(
            "33 distinct hypotheses frozen",
            registration["registration_sha"],
            flush=True,
        )
        return path
    prep = monotonic()
    replay = HistoricalReplay(rows, history, chain)
    rebuilt = replay.apply(raw)
    np.testing.assert_allclose(rebuilt["v7"], control, atol=1e-12, rtol=0)
    exact, _ = algebra._apply(rows, raw, chain, history)
    for stage, values in rebuilt.items():
        np.testing.assert_array_equal(exact[stage], values)
    price_probe = replay.apply(raw, price_probe=True)
    for stage, values in rebuilt.items():
        np.testing.assert_array_equal(values, price_probe[stage])
    baseline_file = store.write_parquet("historic-baseline.parquet", control_tape)
    store.write_json(
        "historical-replay-receipt.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "control_tape_sha": c.file_sha(baseline_file),
                "all_7_stages_cache_vs_uncached_bitwise": True,
                "all_7_stages_same_day_odds_mutation_bitwise": True,
                "cached_race_forms": len(replay.form),
                "cached_race_collateral": len(replay.collateral),
            },
            "receipt_sha",
        ),
    )
    print(
        f"signed historical control verified in {monotonic() - prep:.1f}s", flush=True
    )
    native = NativeMorning(morning, morning_input, cards, loaded)
    records = []
    for index, (name, hypothesis, calculate) in enumerate(catalog.HYPOTHESES, 1):
        if max_rounds is not None and index > max_rounds:
            break
        filename = f"rounds/{index:03d}-{name}.json"
        if store.path(filename).exists():
            records.append(
                _read_round(store, filename, registration["registration_sha"])
            )
            continue
        started = monotonic()
        new_rows = _column(working, name, calculate)
        new_archive = _column(archive, name, calculate)
        augmented = {
            anchor: (new_archive.loc[learn.index], new_archive.loc[tune.index], meta)
            for anchor, (learn, tune, meta) in parts.items()
        }
        variant, fits, latest = _fit(augmented, new_rows, recipe, name, store)
        corrected_variant = replay.apply(variant)["v7"]
        new_tape = control_tape.assign(
            **{
                f"candidate_{stage}_{head}": probabilities[:, i]
                for stage, probabilities in (
                    ("raw", variant),
                    ("corrected", corrected_variant),
                )
                for i, head in enumerate(source.HEADS)
            }
        )
        historic = {
            panel: source._scores(new_tape.loc[mask]) for panel, mask in masks.items()
        }
        qualified = all(
            score["all_three_improved"]
            for period in ("teacher_2024_25", "2026")
            for score in historic[period].values()
        )
        c.require(
            latest[0] == release["period"]["anchor"],
            "HURDLE_CATALOG_NATIVE_MODEL_ANCHOR",
        )
        saved_tape, saved = native.evaluate(
            *latest[1:], name, calculate, full_graph=qualified
        )
        files = {
            path: c.file_sha(store.write_parquet(path, frame))
            for path, frame in (
                (f"forecasts/{index:03d}-{name}-archive.parquet", new_tape),
                (f"forecasts/{index:03d}-{name}-morning.parquet", saved_tape),
            )
        }
        for model in fits.values():
            files.update(model["files"])
        decision = c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "round": index,
                "hypothesis": name,
                "reason": hypothesis,
                "decision": "independent_replay_needed"
                if qualified
                else "retain_control",
                "teacher_and_forward_improved": qualified,
                "model_fits": fits,
                "past_scores": historic,
                "saved_morning_scores": saved,
                "native_corrected_replay": qualified,
                "same_day_market_odds_used": False,
                "files": files,
                "elapsed_seconds": monotonic() - started,
            },
            "round_sha",
        )
        store.write_json(filename, decision)
        records.append(decision)
        _progress(store, registration, records)
        print(
            f"{index:02d}/33 {name}: {decision['decision']} ({decision['elapsed_seconds']:.1f}s)",
            flush=True,
        )
    return _progress(store, registration, records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--max-rounds", type=int)
    args = parser.parse_args()
    print(
        run(args.output, prepare_only=args.prepare_only, max_rounds=args.max_rounds),
        flush=True,
    )
