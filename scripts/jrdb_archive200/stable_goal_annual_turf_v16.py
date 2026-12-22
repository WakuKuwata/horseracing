"""Compare fixed turf foundations through the dated archival v16 graph."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_turf_long_rival_factorial as frozen
from . import stable_probability_audit as raw_control
from . import stable_turf_matchup_recent_forward as previous
from . import stable_turf_release as specialist
from . import stable_v16_research_baseline as v16_base
from . import stable_v7_roi_forecasts as ancestry_v7

c, flat = frozen.c, frozen.flat
KEYS, HEADS, LABELS = frozen.KEYS, frozen.HEADS, frozen.LABELS
OUT = frozen.OUT.with_name("stable-goal-annual-turf-v16-20261205-v1")
p, v15, v16 = previous.p, v16_base.earlier.deployed, v16_base.engine
chronology, matchup = previous.vintage, previous.graph
v10, v14 = chronology.turf.v10, v15.amplified
YEARS = ("2024", "2025")
SUPPORT = ("2022", "2023", *YEARS)
BASE, CANDIDATE, PUBLIC = "adopted_v4", "fixed_long_v4_category", "archival_v16"
ARMS = (BASE, CANDIDATE, PUBLIC)
EPS = 2e-12


def _table(path, digest, pins):
    return flat.production._table(path, digest, pins)


def _frame(path, key, pins):
    return flat.production._doc(path, key, pins)


def _forecast(rows, label=""):
    return rows[[f"{label}_{head}" if label else head for head in HEADS]].to_numpy(
        float
    )


def _with_predictions(rows, values, key=""):
    return rows.assign(
        **{
            f"{key}_{name}" if key else name: values[:, i]
            for i, name in enumerate(HEADS)
        }
    )


def _assert_vectors(current, expected):
    np.testing.assert_allclose(current, expected, atol=EPS, rtol=0)
    return float(np.max(np.abs(current - expected)))


def _paired_keys(left, right):
    return pd.DataFrame(
        sorted(
            set(left[KEYS].itertuples(index=False, name=None))
            & set(right[KEYS].itertuples(index=False, name=None))
        ),
        columns=KEYS,
    )


def _whole_targets(development, control):
    all_matched = development.merge(
        control[KEYS], on=KEYS, how="inner", validate="one_to_one"
    )
    accepted = (
        _paired_keys(development, control)
        .groupby("race_id")
        .size()
        .to_frame("common")
        .join(development.groupby("race_id").size().rename("dev"))
        .join(control.groupby("race_id").size().rename("v16"))
    )
    full = accepted.index[
        (accepted.common == accepted.dev) & (accepted.common == accepted.v16)
    ]
    match = flat._order(all_matched.loc[all_matched.race_id.isin(full)])
    compare = flat._order(control.loc[control.race_id.isin(full)])
    check = [*KEYS, *LABELS]
    pd.testing.assert_frame_equal(
        match[check], compare[check], check_dtype=False, check_exact=True
    )
    return match


def _ancestry(pins):
    control_report = _frame(v16_base.DIRECTORY / "report.json", "report_sha", pins)
    parent_dir = v16_base.earlier.DIRECTORY
    parent_report = _frame(parent_dir / "report.json", "report_sha", pins)
    manifest = _frame(v16.release_path(c.ROOT), "release_sha", pins)
    c.require(
        manifest["release_sha"] == control_report["flat_release_sha"]
        and manifest["parent_release_sha"] == parent_report["flat_release_sha"]
        and control_report["same_day_odds_probability_input"] is False
        and parent_report["same_day_win_place_odds_prediction_input"] is False,
        "GOAL_ANNUAL_TURF_SIGNED_V16",
    )
    outputs = {
        model: flat._order(
            _table(
                path / "turf-archive.parquet",
                doc["output_file_sha"]["turf-archive.parquet"],
                pins,
            )
        )
        for model, path, doc in (
            ("v15", parent_dir, parent_report),
            ("v16", v16_base.DIRECTORY, control_report),
        )
    }
    root13 = parent_dir.parent / "stable-turf-matchup-recent-forward-20261202-v2"
    the13 = _frame(root13 / "report.json", "report_sha", pins)
    outputs["v13"] = flat._order(
        _table(
            root13 / "predictions.parquet",
            the13["output_file_sha"]["predictions.parquet"],
            pins,
        )
    )
    c.require(
        the13["same_day_odds_used"] is False
        and the13["same_day_quote_mutation_invariant"] is True
        and set(YEARS) <= set(the13["annual_training"]),
        "GOAL_ANNUAL_TURF_FORWARD_V13",
    )
    return manifest, outputs, control_report, the13


def _frozen_inputs(pins, canon):
    report = _frame(frozen.OUT / "report.json", "report_sha", pins)
    plan = _frame(frozen.OUT / "registration.json", "registration_sha", pins)
    c.require(
        report["registration_sha"] == plan["registration_sha"]
        and plan["branch_probability_share"] == 0.25
        and report["same_day_jra_odds_mutation_bitwise"] is True,
        "GOAL_ANNUAL_TURF_FIXED_CANDIDATE",
    )
    name = "strict-archive-raw.parquet"
    foundation = _table(frozen.OUT / name, report["files"][name], pins)
    foundation = foundation.loc[foundation.race_date.str[:4].isin(YEARS)]
    witness = canon["v16"].loc[canon["v16"].race_date.str[:4].isin(YEARS)]
    matched = _whole_targets(foundation, witness)
    census = {
        year: {
            "foundation": foundation.loc[
                foundation.race_date.str.startswith(year), "race_id"
            ].nunique(),
            "signed_v16": witness.loc[
                witness.race_date.str.startswith(year), "race_id"
            ].nunique(),
            "matched": matched.loc[
                matched.race_date.str.startswith(year), "race_id"
            ].nunique(),
        }
        for year in YEARS
    }
    c.require(
        all(row["matched"] > 1000 for row in census.values()),
        "GOAL_ANNUAL_TURF_COMPLETE_FIELD_CENSUS",
    )
    return matched, census, report


def _public_roots(pins):
    spec = raw_control.core.serving.refined_release_path(c.ROOT)
    backbone = _frame(spec, "release_sha", pins)
    prepared = _frame(raw_control.LONG / "report.json", "report_sha", pins)
    points = raw_control._probabilities(spec, backbone, prepared, pins)
    return {str(year): flat._order(rows) for year, rows in points.items()}


def _v13_projection(panel, card, x10, clock, coefficient, history):
    corrected = chronology.turf.replay._incumbent(panel, x10, clock)
    design, _ = matchup._window_features(corrected, card, history)
    revised = previous.earlier._predict(corrected, design, coefficient)
    return corrected.p, revised


def _v14_with_cards(rows, local_cards, v10_values, v13_values):
    card = flat._join(rows[KEYS], local_cards, [*v15.CONNECTIONS, "track_code"])
    count = flat.refinement.odds.sizes_from_ids(card.race_id.to_numpy())
    output, held, n = v14.apply(card, count, v13_values, v10_values)
    return (
        _with_predictions(
            flat._join(rows[[*KEYS, *LABELS]], card, [*v15.CONNECTIONS, "track_code"]),
            output,
        ),
        held,
        n,
    )


def _history_ledger(rows):
    return rows[v15.LEDGER_COLUMNS]


def _fit_v15(v14_rows, prediction_year):
    known = v14_rows.loc[v14_rows.race_date.str[:4].lt(prediction_year)].reset_index(
        drop=True
    )
    outcome_panel = p.Panel(known)
    ledger = _history_ledger(known)
    design = v16_base.earlier.precedent.prior._center(
        outcome_panel,
        v15._signals(outcome_panel.rows, ledger, v15.RECIPE["half_life"]),
    )
    params = v15.research.scores._fit(
        outcome_panel, design, "runner_calibrated", v15.RECIPE["penalty"]
    )
    return params, ledger


def _v15_apply(rows, prior, coeff, *, parent=None):
    size = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    revised, held, count = v15.apply(
        rows, size, _forecast(rows), prior, coeff, parent_fallback=parent
    )
    return _with_predictions(rows, revised), held, count


def _fit_v16(v15_rows, raw, cards, prediction_year):
    known = v15_rows.loc[v15_rows.race_date.str[:4].lt(prediction_year)]
    panel = p.Panel(known)
    paired = v16.research._attach(panel, cards, "turf")
    data = v16.research._features(panel, paired, v16.research._facts(raw))[
        v16.RECIPE["half_life"]
    ][v16.RECIPE["family"]]
    fitted = v16.research.scoring._fit(
        panel, data, "runner_calibrated", v16.RECIPE["penalty"]
    )
    return fitted, str(panel.days.max())


def _v16_apply(rows, raw, cards, fitted, *, parent=None):
    history = v16.research._facts(raw.loc[raw.race_date.le(rows.race_date.max())])
    subset = flat._join(rows[KEYS], cards, v16.research.CARD)
    size = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    return v16.apply(
        subset, size, _forecast(rows), history, fitted, parent_fallback=parent
    )


def _year(rows, year):
    return rows.loc[rows.race_date.str.startswith(year)].reset_index(drop=True)


def _annual_reference(manifest, ancestry, registered, pins):
    panels, features, history, training, rule = previous._sources(pins)
    form, cards = v16_base._clock_inputs(manifest, pins)
    native = p.forecast.dirt.t.HISTORY
    c.require(pins[str(native)] == c.file_sha(native), "GOAL_ANNUAL_TURF_CARD_LINEAGE")
    connection = pd.read_parquet(
        native,
        columns=[*KEYS, *v15.CONNECTIONS],
        filters=[("track_code", "==", 1), ("race_date", ">=", "2022-01-01")],
    )
    cards = flat._join(cards, connection, v15.CONNECTIONS)
    sources = {}
    for year in SUPPORT:
        past = str(int(year) - 1)
        learn, target = panels[past], panels[year]
        c.require(
            (
                date.fromisoformat(target.days.min())
                - date.fromisoformat(learn.days.max())
            ).days
            >= matchup.LAG,
            "GOAL_ANNUAL_TURF_CLOCK_AND_MATCHUP_CUTOFF",
        )
        learn_card, x_learn = features[past]
        card, design = features[year]
        clock = matchup.residual._fit(learn, x_learn, rule["penalty"])
        from_prior = chronology.turf.replay._incumbent(learn, x_learn, clock)
        x13, _ = matchup._window_features(from_prior, learn_card, history)
        fresh = matchup.residual._fit(
            from_prior, x13[previous.RECIPE["family"]], previous.RECIPE["penalty"]
        )
        expected = registered["annual_training"][year]
        c.require(
            c.digest(clock.tolist()) == expected["turf_clock_coefficients_sha"]
            and c.digest(fresh.tolist()) == expected["matchup_coefficients_sha"]
            and str(learn.days.max()) == expected["training_last"],
            "GOAL_ANNUAL_TURF_SIGNED_V13_COEFFICIENT_PARITY",
        )
        p10, p13 = _v13_projection(target, card, design, clock, fresh, history)
        archive13 = _year(ancestry["v13"], year)
        pd.testing.assert_frame_equal(
            target.rows[KEYS], archive13[KEYS], check_dtype=False
        )
        after_v14, held, changed = _v14_with_cards(target.rows, cards, p10, p13)
        c.require(not held and changed > 0, "GOAL_ANNUAL_TURF_REFERENCE_V14_FALLBACK")
        sources[year] = {
            "card": card,
            "x10": design,
            "v7": target,
            "v10_fit": clock,
            "v13_fit": fresh,
            "v14": after_v14,
            "v7_vintage": training[year],
            "before_v13_fit_through": str(learn.days.max()),
            "v10_witness_max_gap": _assert_vectors(
                p10, _forecast(archive13, "baseline")
            ),
            "v13_witness_max_gap": _assert_vectors(
                p13, _forecast(archive13, "candidate")
            ),
        }
        print(year, "canonical v10/v13 archive reference matched", flush=True)

    # As in the signed historical reference, 2022 v14 is used as v15 warm-up.
    v14_all = flat._order(
        pd.concat([s["v14"] for s in sources.values()], ignore_index=True)
    )
    final = [sources["2022"]["v14"]]
    for year in SUPPORT[1:]:
        source = sources[year]
        coeff, ledger = _fit_v15(v14_all, year)
        target, held, changed = _v15_apply(source["v14"], ledger, coeff)
        c.require(not held and changed > 0, "GOAL_ANNUAL_TURF_REFERENCE_V15_FALLBACK")
        expected = _year(ancestry["v15"], year)
        pd.testing.assert_frame_equal(target[KEYS], expected[KEYS], check_dtype=False)
        source["v15_fit"], source["v15_ledger"] = coeff, ledger
        source["v15_witness_max_gap"] = _assert_vectors(
            _forecast(target), _forecast(expected)
        )
        source["v15_fit_through"] = str(ledger.race_date.max())
        if year in YEARS:
            fitted, through = _fit_v16(
                pd.concat(final, ignore_index=True), form, cards, year
            )
            frozen16, held, count = _v16_apply(target, form, cards, fitted)
            c.require(not held and count > 0, "GOAL_ANNUAL_TURF_REFERENCE_V16_FALLBACK")
            expected16 = _year(ancestry["v16"], year)
            pd.testing.assert_frame_equal(
                target[KEYS], expected16[KEYS], check_dtype=False
            )
            source["v16_witness_max_gap"] = _assert_vectors(
                frozen16, _forecast(expected16)
            )
            source["v16_fit"], source["v16_fit_through"] = fitted, through
            print(year, "canonical v15/v16 archive reference matched", flush=True)
        final.append(target)
        c.require(
            source["v15_fit_through"] < year
            and source.get("v16_fit_through", source["v15_fit_through"]) < year,
            "GOAL_ANNUAL_TURF_CLOCK_PROFILE_FIT_CUTOFF",
        )
    return sources, history, form, cards


def _inject(target, source, history, form, cards, canonical_raw, root):
    signed_v7 = source["v7"].rows
    ordinal = signed_v7[KEYS].assign(row_in_reference=np.arange(len(signed_v7)))
    positions = flat._join(
        target[KEYS], ordinal, ["row_in_reference"]
    ).row_in_reference.to_numpy()
    raw_parent = flat._join(target[KEYS], canonical_raw, HEADS)
    expected = _forecast(raw_parent)
    signed = _forecast(signed_v7.iloc[positions])
    weight = specialist.WEIGHT
    companion = (signed - (1 - weight) * expected) / weight
    panel = p.Panel(_with_predictions(target[[*KEYS, *LABELS]], signed))
    panel.check(companion)
    replaced = signed + (1 - weight) * (root - expected)
    active = p.Panel(_with_predictions(panel.rows, replaced))
    card, x10 = (
        source["card"].iloc[positions].reset_index(drop=True),
        source["x10"][positions],
    )
    p10, p13 = _v13_projection(
        active, card, x10, source["v10_fit"], source["v13_fit"], history
    )
    v14_rows, held14, n14 = _v14_with_cards(active.rows, cards, p10, p13)
    v15_rows, held15, n15 = _v15_apply(
        v14_rows, source["v15_ledger"], source["v15_fit"], parent=held14
    )
    result, held16, n16 = _v16_apply(
        v15_rows, form, cards, source["v16_fit"], parent={**held14, **held15}
    )
    return (
        result,
        {
            "v14": {"held_by_race": held14, "fields_changed": n14},
            "v15": {"held_by_race": held15, "fields_changed": n15},
            "v16": {"held_by_race": held16, "fields_changed": n16},
        },
        {
            "v7": replaced,
            "v10": p10,
            "v13": p13,
            "v14": _forecast(v14_rows),
            "v15": _forecast(v15_rows),
        },
    )


def _evaluate(rows, corrected):
    analysis = frozen.long.study.Scores(rows)
    names = ARMS if corrected else ARMS[:2]
    values = {name: analysis.events(_forecast(rows, name)) for name in names}
    return {
        f"{CANDIDATE}_vs_{ref}": analysis.compare(
            values[ref], values[CANDIDATE], intervals=True
        )
        for ref in (BASE, PUBLIC)
        if ref in names
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (
            frozen,
            raw_control,
            previous,
            v16_base,
            v14,
            v15,
            v16,
            ancestry_v7,
            specialist,
        )
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    manifest, ancestry, signed, old_turf = _ancestry(pins)
    targets, census, registry = _frozen_inputs(pins, ancestry)
    registration = c.seal(
        {
            "definition": "Compare one fixed long-history turf v4 (75%) plus 2016+ category PL (25%) against the adopted turf v4 through the same analogue of v16, with annual upstream corrections.",
            "fixed_full_calendar_years": YEARS,
            "year_use": "2024 and 2025 were used previously to develop and judge this fixed candidate; this is a retrospective pipeline transfer test.",
            "fit_windows": {
                "root": "Frozen signed Jan/Jul model vintages with prior calibration",
                "v7": "Signed year-specific archival forecast with verified affine root dependency, holding both specialists fixed",
                "v10_and_v13": "Immediately preceding calendar year only",
                "v15_and_v16": "Rolling previous-year archived reference; v14 in 2022 is the published warm-up",
            },
            "canonical_reference": signed["report_sha"],
            "fixed_candidate": registry["report_sha"],
            "census": census,
            "keys": sorted(targets.race_id.unique()),
            "source_pins": dict(pins),
            "target_quotes_enter_forecast": False,
            "saved_morning_performance_used": False,
            "separate_independence_extension": "Any earlier reconstruction is a separate preregistered run; this report's scope is fixed.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)

    canonical = _public_roots(pins)
    sources, history, form, cards = _annual_reference(
        manifest, ancestry, old_turf, pins
    )
    outputs, details = [], {}
    for year in YEARS:
        target, source = _year(targets, year), sources[year]
        ordinary = _year(ancestry["v16"], year)
        expected = flat._join(target[KEYS], ordinary, HEADS)
        raw = _forecast(flat._join(target[KEYS], canonical[year], HEADS))
        neutral, receipts, neutral_stages = _inject(
            target, source, history, form, cards, canonical[year], raw
        )
        parity = _assert_vectors(neutral, _forecast(expected))
        c.require(
            all(not item["held_by_race"] for item in receipts.values()),
            "GOAL_ANNUAL_TURF_REFERENCE_SUBSET_FALLBACK",
        )
        origins = {
            PUBLIC: raw,
            BASE: _forecast(target, frozen.CURRENT),
            CANDIDATE: _forecast(target, frozen.BOTH),
        }
        forecasts, layer_stats, layers = (
            {PUBLIC: neutral},
            {PUBLIC: receipts},
            {PUBLIC: neutral_stages},
        )
        for label in (BASE, CANDIDATE):
            scores, fallback, witness = _inject(
                target, source, history, form, cards, canonical[year], origins[label]
            )
            forecasts[label], layer_stats[label], layers[label] = (
                scores,
                fallback,
                witness,
            )
        result = target[[*KEYS, *LABELS]]
        for name in ARMS:
            result = _with_predictions(result, origins[name], f"raw_{name}")
            result = _with_predictions(result, forecasts[name], f"corrected_{name}")
            for stage, vals in layers[name].items():
                result = _with_predictions(result, vals, f"{stage}_{name}")
        outputs.append(result)
        details[year] = {
            key: value
            for key, value in source.items()
            if key.endswith(("gap", "through", "vintage"))
        }
        details[year]["canonical_subset_max_gap"] = parity
        details[year]["fallbacks_and_active_fields"] = layer_stats
        print(
            year,
            len(target),
            "matched historical target runners fully corrected",
            flush=True,
        )
    rows = flat._order(pd.concat(outputs, ignore_index=True))
    pd.testing.assert_frame_equal(targets[KEYS], rows[KEYS], check_dtype=False)
    score = {}
    for scope, data in [
        *((year, _year(rows, year)) for year in YEARS),
        ("combined", rows),
    ]:
        score[scope] = {
            stage: _evaluate(
                data[
                    [
                        *KEYS,
                        *LABELS,
                        *(col for col in data if col.startswith(stage + "_")),
                    ]
                ].rename(columns=lambda name: name.removeprefix(stage + "_")),
                corrected=stage == "corrected",
            )
            for stage in ("raw", "corrected")
        }
    tape = store.write_parquet("historical-paired-predictions.parquet", rows)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "vintage_applied": details,
                "census": census,
                "results": score,
                "retrospective_v16_analogue": True,
                "live_readiness_recreated": False,
                "saved_morning_evaluated_races": 0,
                "genuinely_unused_dates": [],
                "production_changed": False,
                "prediction_tape_sha": c.file_sha(tape),
                "source_pins": dict(pins),
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
