"""Confirm the fixed 25% distance-response core mixture on the latest archived year."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v23_distance_transition_2022 as distance


latest, previous, frozen, c, flat = (
    distance.latest,
    distance.baseline.roundoff,
    distance.frozen,
    distance.c,
    distance.flat,
)
paired, graph, fit, peer = (
    latest.paired,
    distance.graph,
    distance.fitting,
    distance.peer,
)
KEYS, LABELS, HEADS = distance.KEYS, distance.LABELS, distance.HEADS
CONTROL, CANDIDATE = ARMS = (
    distance.CONTROL,
    "v23_quarter_core_sed_distance_on_supported_fields",
)
OUT = distance.OUT.with_name(
    "stable-goal-annual-dirt-v23-distance-gate-latest-20261205-v1"
)
MODERN_SHA = distance.baseline.MODERN_SHA
DEVELOPMENT_SHA = "e8a6cf5d3af3a20d344c1c998163c80c3a6d32d0caf33c884fcaec8a3302b02c"
SHARE = 0.25


def _experts(rolling, receipt, pins):
    read = flat.production._doc
    modern_models = {}
    for window in rolling["windows"][:-1]:
        anchor = window["anchor"]
        dates = read(latest.OUT / anchor / "fit-receipt.json", "fit_sha", pins)
        c.require(
            dates["fit_sha"] == receipt["earlier_fit_receipts"][anchor]
            and dates["period"] == window
            and dates["registration_sha"] == rolling["registration_sha"],
            "DIRT_DISTANCE_GATE_LATEST_ACTUAL_SIGNED_EARLY_SPECIALIST",
        )
        refs = {}
        for role in frozen.parent.adopted.COMPONENTS:
            files = {
                Path(name).name: flat._checked_file(latest.OUT / name, sha, pins)
                for name, sha in dates["specialist_weights"][CONTROL].items()
                if Path(name).parent.name == role
            }
            refs[role] = files["stage-1.txt"], c.read(files["model-inputs.json"])
        modern_models[anchor] = refs
    package = previous.replay.released
    models = read(package.OUT / "report.json", "report_sha", pins)
    schedule = read(package.OUT / "registration.json", "registration_sha", pins)
    c.require(
        models["report_sha"]
        == receipt["july_fit_receipt"]
        == distance.baseline.JULY_SHA
        and models["registration_sha"] == schedule["registration_sha"]
        and schedule["period"] == rolling["windows"][-1]
        and schedule["gate_denominator"]
        == rolling["fixed_dirt_runners_per_supported_runner"]
        and schedule["fixed_specialist_share"] == frozen.SHARE,
        "DIRT_DISTANCE_GATE_LATEST_EXACT_ADOPTED_JULY_DIRECTIONAL_SPECIALIST",
    )
    modern_models[latest.JULY_ANCHOR] = {
        role: (
            flat._checked_file(
                package.OUT / f"{package.CANDIDATE}/{role}/model.txt",
                models["files"][f"{package.CANDIDATE}/{role}/model.txt"],
                pins,
            ),
            c.read(
                flat._checked_file(
                    package.OUT / f"{package.CANDIDATE}/{role}/model-inputs.json",
                    models["files"][f"{package.CANDIDATE}/{role}/model-inputs.json"],
                    pins,
                )
            ),
        )
        for role in frozen.parent.adopted.COMPONENTS
    }
    return modern_models


def _support(rows):
    finite_nonzero = rows[distance.FIELD].notna() & rows[distance.FIELD].ne(0)
    return finite_nonzero.groupby(rows.race_id, sort=False).transform("any")


def _registration(store):
    with TemporaryDirectory(prefix="v23-distance-latest-controls-") as scratch:
        latest_plan, eligible, policy, contract, spec, controls, pins = (
            latest._register(ArtifactStore(Path(scratch)))
        )
    for module in (latest, distance, frozen, previous, previous.replay.released):
        pins[str(Path(module.__file__).resolve())] = c.file_sha(module.__file__)
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    read, table = flat.production._doc, flat.production._table
    historical = read(distance.OUT / "report.json", "report_sha", pins)
    historic_reg = read(distance.OUT / "registration.json", "registration_sha", pins)
    incumbent = read(latest.OUT / "report.json", "report_sha", pins)
    c.require(
        historical["report_sha"] == DEVELOPMENT_SHA
        and historical["registration_sha"] == historic_reg["registration_sha"]
        and historic_reg["confirmation_period"] == ["2022-01-01", "2023-01-01"]
        and len(historic_reg["frozen_nonzero_feature_fields"]) == 928
        and incumbent["report_sha"] == MODERN_SHA
        and incumbent["registration_sha"] == latest_plan["registration_sha"]
        and incumbent["passes_both_pooled_3_head_point_gates"]
        and not any(
            (historical["saved_morning_used"], incumbent["saved_morning_scores_used"])
        ),
        "DIRT_DISTANCE_GATE_SEPARATE_DEVELOPMENT_AND_MODERN_SCHEDULE",
    )
    expert = _experts(latest_plan, incumbent, pins)
    witness = {
        stage: table(
            latest.OUT / f"{stage}.parquet",
            incumbent["files"][f"{stage}.parquet"],
            pins,
        )
        for stage in ("raw", "corrected")
    }
    for data in witness.values():
        pd.testing.assert_frame_equal(
            data[KEYS], eligible, check_dtype=False, check_exact=True
        )
    cards, official, _, _ = latest.reservoir.official_scope(pins)
    pd.testing.assert_frame_equal(
        cards[KEYS], eligible, check_exact=True, check_dtype=False
    )
    available = date.fromisoformat(cards.race_date.max()) - timedelta(days=distance.LAG)
    start = date.fromisoformat(cards.race_date.min()) - timedelta(
        days=distance.LAG + distance.WINDOW + distance.GAP_MAX
    )
    historic_facts = distance._history(distance._form(start, available, pins))
    fresh = distance.project(cards, historic_facts)
    support = _support(fresh)
    plan = c.seal(
        {
            "control": CONTROL,
            "candidate": CANDIDATE,
            "fixed_definition_sha": historic_reg["registration_sha"],
            "fixed_2022_development_only_sha": DEVELOPMENT_SHA,
            "fixed_full_year": latest_plan["untuned_latest_range"],
            "cohort_prior_use": "This reservoir participated in other distinct experiments, including adoption of the v23 control and body/load diagnostic. The new feature and nonzero field rule were chosen from 2022 and 2024 source coverage only; no recent candidate outcomes were inspected for selection.",
            "frozen_eligibility_rule": "Same diagnostic rule as 2022: at least one runner has a nonzero pre-target formal SED distance response. The entire field uses the fixed mixture; otherwise retain the unchanged v23 root exactly.",
            "frozen_mixture": "25% new distance core only within the main root on eligible fields. Outside these fields keep the old main root. The subsequent v23 directional 25% specialist mixture remains identical; on races with both gates the effective new weight is 18.75%. Keep all correction coefficients fixed.",
            "full_vs_matched_census": latest_plan["field_counts"],
            "official_races": official.race_id.nunique(),
            "locked_cohort_key_sha": latest_plan["frozen_cohort_sha"],
            "supported_field_ids": sorted(fresh.loc[support, "race_id"].unique()),
            "nonzero_feature_rows": int(fresh[distance.FIELD].ne(0).sum()),
            "frozen_latest_v23_archive_witness": MODERN_SHA,
            "same_v23_components": [
                incumbent["earlier_fit_receipts"],
                incumbent["july_fit_receipt"],
            ],
            "same_archived_correction_proofs": latest_plan[
                "same_annual_rosters_and_stock_coefficients"
            ],
            "windows": latest_plan["windows"],
            "cutoff_mutation": distance._guard(cards, historic_facts),
            "roundoff_rule": "Noneligible raw and live probability JSON must match exactly. For archived full annual correction, allow only <=1e-14 in individual ungated entries and only after bitwise immediate inputs and per-field isolation. Same-day quote mutation and archived stock identity stay bitwise.",
            "fixed_decision_gate": "All three losses improve before and after shared corrections on the entire matched 1517 fields, with CIs, support cohort and latest-July change diagnostics. Do not substitute subset for main decision.",
            "same_day_odds_used_by_models": False,
            "saved_morning_scores_used": False,
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    return (
        plan,
        latest_plan,
        eligible,
        policy,
        contract,
        spec,
        controls,
        expert,
        witness,
        pins,
    )


def _predict(rows, controls, direction):
    scores = peer._predict(rows, controls)
    base = scores[[f"{CONTROL}_{head}" for head in HEADS]].to_numpy(float, copy=True)
    new = scores[[f"{CANDIDATE}_{head}" for head in HEADS]].to_numpy(float)
    available = _support(rows).to_numpy()
    gate = frozen._gate(rows).to_numpy()
    middle = base.copy()
    middle[available] = (1 - SHARE) * base[available] + SHARE * new[available]
    same = "unchanged_specialist"
    local = peer._predict(flat._order(rows.loc[gate]), {same: direction})
    pd.testing.assert_frame_equal(
        rows.loc[gate, KEYS].reset_index(drop=True),
        local[KEYS],
        check_exact=True,
        check_dtype=False,
    )
    expert = local[[f"{same}_{head}" for head in HEADS]].to_numpy(float)
    for values in (base, middle):
        values[gate] = (1 - frozen.SHARE) * values[gate] + frozen.SHARE * expert
    np.testing.assert_array_equal(middle[~available], base[~available])
    return scores[[*KEYS, *LABELS]].assign(
        **{
            f"{arm}_{head}": values[:, i]
            for arm, values in ((CONTROL, base), (CANDIDATE, middle))
            for i, head in enumerate(HEADS)
        }
    )


def _correct(raw, unsupported, pins):
    apply = graph.apply
    calls = []

    def remember(panel, cards, opponent, form, weights):
        values = apply(panel, cards, opponent, form, weights)
        calls.append((panel, cards, opponent, form, weights, values))
        return values

    with (
        patch.object(paired, "ARMS", ARMS),
        patch.object(paired, "CONTROL", CONTROL),
        patch.object(graph, "apply", remember),
    ):
        corrected = paired._correct(raw, pins)
    c.require(
        len(calls) == 5 * raw.race_date.str[:4].nunique(),
        "DIRT_DISTANCE_GATE_DATED_STOCK_AND_EXACT_QUOTES",
    )
    proof = {}
    for i in range(0, len(calls), 5):
        control, candidate = calls[i + 1], calls[i + 3]
        panel, cards, opponent, form, weights, before = control
        alternative, *_, after = candidate
        pd.testing.assert_frame_equal(
            panel.rows[KEYS], alternative.rows[KEYS], check_exact=True
        )
        outside = panel.rows.race_id.isin(unsupported).to_numpy()
        np.testing.assert_array_equal(panel.p[outside], alternative.p[outside])
        suspects, stats = set(), {}
        for step in graph.STAGES:
            values, other = before[step][outside], after[step][outside]
            stats[step] = previous._deviation(values, other)
            np.testing.assert_allclose(
                values, other, atol=previous.ABSOLUTE_TOLERANCE, rtol=0
            )
            suspects.update(
                panel.rows.loc[outside, "race_id"].to_numpy()[
                    np.any(values != other, axis=1)
                ]
            )
        with patch.object(graph.dirt.parents, "_panel", previous.stock._panel):
            isolated = previous._stage_locality(
                panel.rows, cards, opponent, form, panel, alternative, suspects, weights
            )
        proof[panel.rows.race_date.min()[:4]] = {
            "stages": stats,
            "isolated_fields": isolated,
        }
    return corrected, proof


@threadpool_limits.wrap(limits=1)
def run(output, register_only):
    store = ArtifactStore(output.resolve())
    (
        plan,
        source_plan,
        eligible,
        policy,
        contract,
        spec,
        models,
        expert,
        witness,
        pins,
    ) = _registration(store)
    if register_only:
        return store.root / "registration.json"
    base, through, train, target, _ = latest._inputs(
        source_plan, eligible, policy, contract, pins
    )
    last = date.fromisoformat(target.race_date.max()) - timedelta(days=distance.LAG)
    first = date.fromisoformat(train.race_date.min()) - timedelta(
        days=distance.LAG + distance.WINDOW + distance.GAP_MAX
    )
    historic = distance._history(distance._form(first, last, pins))
    train, target = (distance.project(rows, historic) for rows in (train, target))
    supported = set(target.loc[_support(target), "race_id"])
    c.require(
        sorted(supported) == plan["supported_field_ids"],
        "DIRT_DISTANCE_GATE_PRELOCKED_MATCHED_WHOLE_RACE_GATE",
    )
    numeric = {**spec, "numeric": [*spec["numeric"], distance.FIELD]}
    slices, receipts = [], {}
    for window in plan["windows"]:
        stamp = window["anchor"]
        components, roles = models[stamp]
        split = latest.train._split(base, "flat", window, policy, through)
        learn, tune = (
            flat._join(
                part,
                train,
                [*peer.FEATURES, *latest.v20.NEW, *latest.july.AGE, distance.FIELD],
            )
            for part in split
        )
        c.require(
            learn.race_date.max() == components["train_last"]
            and tune.race_date.max() == components["calibration_last"]
            and len(learn) == components["train_rows"]
            and len(tune) == components["calibration_rows"],
            "DIRT_DISTANCE_GATE_MATCHED_PRE_ANCHOR_CORE_LEARNING",
        )
        control = latest._models(roles)
        variant = peer._fit_components(
            learn, tune, numeric, date.fromisoformat(stamp), pins
        )
        direction = latest._models(expert[stamp])
        for role, (tree, amended) in variant.items():
            root, layout = control[role]
            c.require(
                root.num_trees() == tree.num_trees()
                and amended["numeric"] == [*layout["numeric"], distance.FIELD]
                and all(
                    layout[k] == amended[k]
                    for k in ("categorical", "cat_maps", "reference_offset")
                ),
                "DIRT_DISTANCE_GATE_ONLY_ONE_NEW_PREDICTOR_IN_CORE",
            )
        cards = fit._rows_for_fold(target, window)
        predictions = _predict(cards, {CONTROL: control, CANDIDATE: variant}, direction)
        distance._parity(predictions, fit._rows_for_fold(witness["raw"], window))
        pd.testing.assert_frame_equal(
            predictions,
            _predict(
                cards.assign(**frozen.parent.ODDS_PROBES),
                {CONTROL: control, CANDIDATE: variant},
                direction,
            ),
            check_exact=True,
        )
        slices.append(predictions)
        files = frozen.parent._weights_files(
            store,
            stamp,
            CANDIDATE,
            {role: ([model], meta) for role, (model, meta) in variant.items()},
        )
        receipt = c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "window": window,
                "same_dated_v21_reference": components["fit_sha"],
                "source_board": {
                    "race_count": cards.race_id.nunique(),
                    "gated": cards.loc[_support(cards), "race_id"].nunique(),
                },
                "train_calibration_final_dates": [
                    learn.race_date.max(),
                    tune.race_date.max(),
                ],
                "raw_v23_stock_bitwise": True,
                "new_distance_core_model_fits": len(variant),
                "distance_feature_split_count": {
                    role: int(
                        dict(
                            zip(
                                tree.feature_name(),
                                tree.feature_importance(),
                                strict=True,
                            )
                        )[distance.FIELD]
                    )
                    for role, (tree, _) in variant.items()
                },
                "weights": files,
            },
            "fit_sha",
        )
        store.write_json(f"{stamp}/fit-receipt.json", receipt)
        receipts[stamp] = receipt["fit_sha"]
        print(
            stamp,
            "two actual v23 core refits completed; signed v23 parity passed",
            flush=True,
        )
    raw = flat._order(pd.concat(slices, ignore_index=True))
    unsupported = set(raw.race_id.unique()) - supported
    corrected, proof = _correct(raw, unsupported, pins)
    distance._parity(corrected, witness["corrected"])
    metrics, effects, files = {}, {}, {}
    for layer, data in (("raw", raw), ("corrected", corrected)):
        pd.testing.assert_frame_equal(
            data[KEYS], eligible, check_exact=True, check_dtype=False
        )
        eligible_fields = data.loc[data.race_id.isin(supported)]
        newest = fit._rows_for_fold(eligible_fields, plan["windows"][-1])
        change = (
            newest[[f"{CANDIDATE}_{head}" for head in HEADS]].to_numpy()
            - newest[[f"{CONTROL}_{head}" for head in HEADS]].to_numpy()
        )
        different = np.any(change != 0, axis=1)
        effects[layer] = {
            "races": newest.loc[different, "race_id"].nunique(),
            "runners": int(different.sum()),
            "max_abs": float(np.max(np.abs(change))),
        }
        measure = fit.measure
        metrics[layer] = {
            "full_decision": measure(data, reference=CONTROL, arms=ARMS),
            "eligible_field_diagnostic": measure(
                eligible_fields, reference=CONTROL, arms=ARMS
            ),
            "by_semester": {
                window["anchor"]: measure(
                    fit._rows_for_fold(data, window), reference=CONTROL, arms=ARMS
                )
                for window in plan["windows"]
            },
        }
        filename = f"{layer}.parquet"
        files[filename] = c.file_sha(store.write_parquet(filename, data))
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "paired_fixed_latest_year_2022_development_only": True,
                "all_pooled_proper_losses_improved_raw_and_corrected": all(
                    max(item["full_decision"]["arms"][CANDIDATE]["delta"].values()) < 0
                    for item in metrics.values()
                ),
                "earlier_and_exact_july_v23_raw_corrected_bitwise": True,
                "unaffected_fields_raw_bitwise": True,
                "unaffected_fields_annual_roundoff": proof,
                "same_day_quote_mutation_exact": True,
                "july_archive_effect": effects,
                "actual_new_core_tree_fits": 2 * len(receipts),
                "fit_receipts": receipts,
                "metrics": metrics,
                "files": files,
                "source_pins": pins,
                "production_changed": False,
                "saved_morning_used": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "fit"))
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print(run(args.output, args.action == "register"), flush=True)
