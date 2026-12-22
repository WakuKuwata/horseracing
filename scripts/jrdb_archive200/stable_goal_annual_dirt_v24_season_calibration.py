"""Test fixed same-calendar-half weighting of the v24 core calibration races."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.records import canonical_json
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v24_connection_self_exclusion_fit as exact_v24


ref, exact, exposure, comparator = exact_v24.reference, exact_v24.exact, exact_v24.exposure, exact_v24.comparator
c, flat, peer, train = exact_v24.c, exact_v24.flat, exact_v24.peer, exact_v24.train
KEYS, LABELS, HEADS = exact_v24.KEYS, exact_v24.LABELS, exact_v24.HEADS
CONTROL, CANDIDATE = ARMS = (exact_v24.CONTROL, "v24_same_calendar_half_temperature_weights")
INITIAL = exact_v24.OUT.with_name("stable-goal-annual-dirt-v24-season-calibration-20261205-v1")
OUT = INITIAL.with_name("stable-goal-annual-dirt-v24-season-calibration-20261205-v2")
MATCH_WEIGHT = 2.0


def _half_weight(rows, anchor):
    dates = pd.to_datetime(rows.race_date)
    return np.where(dates.dt.month.ge(7).eq(anchor.month >= 7), MATCH_WEIGHT, 1.0)


def _temperature(scores, calibration, row_weights):
    ranking = flat.refinement.rank
    _, counts, starts, stages = ranking._stage_layout(calibration)
    np.testing.assert_array_equal(row_weights, np.repeat(row_weights[starts], counts))
    temperatures = []
    for risk, selected in stages:
        race_weights = row_weights[selected]

        def loss(log_temp):
            prob = ranking._stage_prob(scores / np.exp(log_temp), risk, counts, starts)
            nll = -np.log(np.maximum(prob[selected], 1e-15))
            return np.average(nll, weights=race_weights)

        fitted = minimize_scalar(loss, bounds=(-.7, .7), method="bounded")
        c.require(fitted.success and np.isfinite(fitted.fun), "DIRT_HEMI_TEMPERATURE_OPTIMIZATION")
        temperatures.append(float(np.exp(fitted.x)))
    return temperatures


def _prove_weights():
    rows = pd.DataFrame({"race_date": ["2024-05-12"]*4+["2024-08-18"]*5,
                         "race_id": ["a"]*4+["b"]*5, "finish_order": [1,3,2,4,2,4,1,5,3]})
    score = np.array([.4,-.4,.1,-1.0,.9,-.5,.4,-1.2,0.0])
    equal = _temperature(score, rows, np.ones(len(rows)))
    np.testing.assert_array_equal(equal, flat.refinement._temperatures(score, rows, "stage"))
    summer = _half_weight(rows, date(2025,7,1))
    winter = _half_weight(rows, date(2025,1,1))
    np.testing.assert_array_equal(summer, np.repeat([1.0,2.0],[4,5]))
    np.testing.assert_array_equal(winter, np.repeat([2.0,1.0],[4,5]))
    c.require(_temperature(score, rows, summer) != _temperature(score, rows, winter), "DIRT_HEMI_FIXTURE_WEIGHT_EFFECT")


def _register(store):
    read=flat.production._doc
    with TemporaryDirectory(prefix="v24-hemi-calibration-") as scratch:
        temp=ArtifactStore(Path(scratch).resolve())
        source_registration=exact_v24.OUT/"registration.json"
        previous=read(source_registration,"registration_sha",{})
        temporary_registration=temp.write_json("registration.json",previous)
        base_exact,inputs,calendar,tapes,experts=exact_v24._register(temp)
    plan,eligible,_,_,_,_,pins=inputs
    copied_hash=pins.pop(str(temporary_registration))
    c.require(copied_hash==c.file_sha(source_registration),"DIRT_HEMI_CANONICAL_REUSED_REGISTRATION_BYTES")
    pins[str(source_registration)]=copied_hash
    first=read(INITIAL/"registration.json","registration_sha",pins)
    reservoir=read(exact.reservoir.OUT/"report.json","report_sha",pins)
    stock=read(exact.stock.OUT/"report.json","report_sha",pins)
    c.require(base_exact["exact_v24_archived_baseline"]==exact_v24.alternate.BASELINE_SHA
              and len(eligible)==21522 and eligible.race_id.nunique()==1517
              and reservoir["report_sha"]==exact.RESERVOIR_SHA and stock["report_sha"]==exact.STOCK_SHA
              and stock["full_bitwise_equality"],"DIRT_HEMI_FROZEN_V24_RESERVE")
    for m in (exact_v24, flat.refinement, train, ref, comparator, exposure):
        path=Path(m.__file__).resolve(); pins[str(path)]=c.file_sha(path)
    for name in ("stable_dirt_previous_season.py","stable_goal_flat_joint_paid_calibration.py","stable_dirt_rank_calibration.py"):
        path=Path(__file__).with_name(name).resolve(); pins[str(path)]=c.file_sha(path)
    pins[str(Path(__file__).resolve())]=c.file_sha(__file__)
    card_manifest=read(flat.SOURCE/"registration.json","registration_sha",pins)
    path=flat.SOURCE/"features.parquet"
    data=flat._checked_file(path,card_manifest["sources"][str(path)],pins)
    rooms=pd.read_parquet(data,columns=["race_date","race_id","track_code"],filters=[("race_date",">=","2024-01-01"),("race_date","<","2025-01-01")]).drop_duplicates()
    c.require(not rooms.race_id.duplicated().any(),"DIRT_HEMI_OUTCOME_FREE_CARD_ROSTER")
    support={label:{str(surface):int(n) for surface,n in block.groupby("track_code").size().items()}
             for label,block in rooms.groupby(np.where(rooms.race_date.str[5:7].astype(int).ge(7),"July_to_December","January_to_June"))}
    _prove_weights()
    registration=c.seal({
        "candidate":"double same-calendar-half calibration field weight for both v24 dirt core trees",
        "control_release":exact_v24.alternate.BASELINE,"fixed_v24_archive_report_sha":base_exact["exact_v24_archived_baseline"],
        "only_estimation_change":"Equal race-level weight 2 if the historical calibration race's calendar half equals the forecast anchor's half, and 1 otherwise. All 3 original conditional NLL stages and both original roots use this same race weight. Use all original calibration dates. Forecast labels start strictly after each fit/calibration cutoff.",
        "learning_rate_or_stage_objective_tuned":False,"both_expert_components_and_gates_retained":True,
        "fixed_parameters":{"matching_half_weight":MATCH_WEIGHT,"other_half_weight":1.0,"bounded_log_temperature":[-.7,.7],"method":"bounded","legacy_reference_offset":0.65},
        "same_fitted_tree_and_metadata_before_alternative_calibration":"Require 6 actual v24 always-on component refits with exact original model texts, input contracts, and original ordinary temperatures. Explicit all-one alias of weighted routine must also be bitwise identical.",
        "distinct_prior_art":"Prior-season dirt studies retrain alternative specialists with preexisting fixed temperatures; archived rank-calibration and joint-paid study change target loss/shape. This trial scales historical samples in the identical stock PL calibration objective, preserving both specialists and gate.",
        "outcome_free_2024_input_counts_by_half_and_surface":support,
        "tested_interval_end_exclusive":reservoir["locked_interval_end_exclusive"],"matched_races":1517,"matched_runners":21522,
        "registered_halfyear_fits":plan["windows"],"same_common_correction_annual_graph_sha":stock["report_sha"],"scope_sha":reservoir["report_sha"],
        "reused_year_for_other_frozen_hypotheses":True,"score_gate":"All three proper losses improve raw and corrected over the candidate-specific continuous annual cohort; report paired day 95% and latest semester sensitivity.",
        "initial_immutable_registration_sha":first["registration_sha"],
        "administrative_retry":"A random path to a byte-identical copied sealed dependency prevented re-opening the research registration. Bind that same file through its canonical persistent source path. No earlier model had fit, and the prior model, thresholds, sampling, and evaluation cohort are identical.",
        "new_candidate_scores_before_registration":False,"saved_morning_used":False,"same_day_jra_prices_used":False,"source_pins":pins.copy(),
    },"registration_sha")
    store.write_json("registration.json",registration)
    return registration,inputs,calendar,tapes,experts


def _fit(store,registration,inputs,protocol,tapes,experts):
    plan,eligible,schedule,contract,spec,comparisons,pins=inputs
    base,through,learned,target,source=ref._inputs(plan,eligible,schedule,contract,pins)
    store.write_json("sources.json",c.seal({"registration_sha":registration["registration_sha"],"input_proof":source,
        "source_pins":pins.copy(),"candidate_scores_read":False},"sources_sha"))
    addition=[*peer.FEATURES,*exact.v20.NEW,*exact.july.AGE]
    results,receipts=[],{}
    for rules in reversed(plan["windows"]):
        stamp=rules["anchor"]; anchor=date.fromisoformat(stamp)
        fit,components=comparisons[stamp]
        learning,calibration=(flat._join(rows,learned,addition) for rows in train._split(base,"flat",rules,schedule,through))
        c.require(len(learning)==fit["train_rows"] and len(calibration)==fit["calibration_rows"]
                  and learning.race_date.max()==fit["train_last"]<calibration.race_date.min()
                  and calibration.race_date.max()==fit["calibration_last"]<=rules["results_through"]<stamp,
                  "DIRT_HEMI_ORIGINAL_EXACT_TIME_SPLIT")
        direction,direction_sha=comparator._existing_specialist(rules,plan,base,learned,through,schedule,fit,protocol,pins)
        exposure_receipt,local=experts[stamp]; novice=ref._models(local)
        cards=exact.fitting._rows_for_fold(target,rules)
        turn=ref.frozen._gate(cards); limited=exposure.gate.applies(cards)
        c.require(not (turn&limited).any(),"DIRT_HEMI_UNCHANGED_DISJOINT_EXPERT_ROUTES")
        routes=((turn,"direction",ref.frozen.SHARE),(limited,"exposure",exposure.gate.MIX))
        specialists=[]
        for (selected,tag,_),models in zip(routes,(direction,novice),strict=True):
            gated=flat._order(cards.loc[selected]); pred=peer._predict(gated,{tag:models})
            pd.testing.assert_frame_equal(pred,peer._predict(gated.assign(**peer.parent.ODDS_PROBES),{tag:models}),check_exact=True)
            specialists.append(pred)
        actual=peer._fit_components(learning,calibration,spec,anchor,pins)
        new,temperature_proofs={},{}
        weights=_half_weight(calibration,anchor)
        for role,(tree,old_spec) in actual.items():
            expected_tree,expected_spec=components[role]
            c.require(tree.model_to_string().encode()==expected_tree.read_bytes()
                      and canonical_json(old_spec)==canonical_json(expected_spec),"DIRT_HEMI_ORIGINAL_V24_TREE_AND_SPEC_BYTES")
            raw=tree.predict(train.design_matrix(calibration,old_spec),raw_score=True,num_threads=1)+flat.refinement._offset(calibration)
            unweighted=_temperature(raw,calibration,np.ones(len(raw)))
            np.testing.assert_array_equal(unweighted,old_spec["temperatures"])
            fitted=_temperature(raw,calibration,weights)
            new[role]=tree,{**old_spec,"temperatures":fitted}
            temperature_proofs[role]={"old":unweighted,"same_half_weighted":fitted,"same_model_text_sha":c.file_sha(expected_tree)}
        forecast=peer._predict(cards,{CONTROL:actual,CANDIDATE:new})
        pd.testing.assert_frame_equal(forecast,peer._predict(cards.assign(**peer.parent.ODDS_PROBES),{CONTROL:actual,CANDIDATE:new}),check_exact=True)
        result=forecast[[*KEYS,*LABELS]].assign(**exact_v24._combo(cards,forecast,CONTROL,routes,specialists),
                                               **exact_v24._combo(cards,forecast,CANDIDATE,routes,specialists))
        exact_v24._parity(result,exact.fitting._rows_for_fold(tapes["raw.parquet"],rules))
        results.append(result)
        race_starts=~calibration.race_id.duplicated()
        weight_counts={"same_half":int((weights[race_starts]==MATCH_WEIGHT).sum()),"other_half":int((weights[race_starts]==1).sum())}
        c.require(min(weight_counts.values())>0,"DIRT_HEMI_PREANCHOR_BOTH_HALVES_REPRESENTED")
        model_files=peer.parent._weights_files(store,stamp,CANDIDATE,{role:([tree],meta) for role,(tree,meta) in new.items()})
        receipt=c.seal({"registration_sha":registration["registration_sha"],"both_exact_model_bytes_verified":True,"both_exact_calibration_objective_A_A":True,
            "actual_original_v24_component_refits":len(actual),"candidate_tree_weights_change":False,"temperature_comparisons":temperature_proofs,
            "training_latest":learning.race_date.max(),"calibration_latest":calibration.race_date.max(),"calibration_races_by_weight":weight_counts,
            "shared_fixed_direction":direction_sha,"shared_fixed_exposure":exposure_receipt["fit_sha"],"tested_races":int(cards.race_id.nunique()),"files":model_files},"fit_sha")
        store.write_json(f"{stamp}/fit-receipt.json",receipt); receipts[stamp]=receipt["fit_sha"]
        print(stamp,"exact v24 cores refit and weighted temperature-only candidate complete",flush=True)
    return flat._order(pd.concat(results,ignore_index=True)),receipts


@threadpool_limits.wrap(limits=1)
def run(output,*,register_only):
    store=ArtifactStore(output.resolve())
    registration,inputs,calendar,tapes,experts=_register(store)
    if register_only:
        return store.root/"registration.json"
    plan,eligible,_,_,_,_,pins=inputs
    raw,receipts=_fit(store,registration,inputs,calendar,tapes,experts)
    with patch.object(exact,"ARMS",ARMS),patch.object(exact,"CONTROL",CONTROL):
        corrected=exact._correct(raw,pins)
    report,files,movement={},{},{}
    for key,rows in (("raw",raw),("corrected",corrected)):
        pd.testing.assert_frame_equal(rows[KEYS],eligible,check_exact=True,check_dtype=False)
        exact_v24._parity(rows,tapes[f"{key}.parquet"])
        def summarize(frame):
            return exact.fitting.measure(frame,reference=CONTROL,arms=ARMS)
        report[key]={"pooled":summarize(rows),"by_halfyear":{r["anchor"]:summarize(exact.fitting._rows_for_fold(rows,r)) for r in plan["windows"]}}
        recent=exact.fitting._rows_for_fold(rows,plan["windows"][-1]);before,after=(recent[[f"{version}_{h}" for h in HEADS]].to_numpy(float) for version in ARMS)
        diff=np.abs(before-after);movement[key]={"latest_changed_runners":int((diff>0).any(axis=1).sum()),"latest_max_delta":float(diff.max())}
        file=f"{key}.parquet";files[file]=c.file_sha(store.write_parquet(file,rows))
    return store.write_json("report.json",c.seal({"registration_sha":registration["registration_sha"],"frozen_v24_reference":registration["fixed_v24_archive_report_sha"],
        "six_actual_original_component_refits":True,"no_alternative_tree_train_or_logic_changes":True,"same_v24_experts_and_routes":True,
        "raw_and_corrected_v24_bitwise":True,"raw_and_corrected_odds_mutation_bitwise":True,
        "scores":report,"latest_actual_movement":movement,"files":files,"fit_receipts":receipts,
        "all_three_pooled_raw_and_corrected_better":all(max(x["pooled"]["arms"][CANDIDATE]["delta"].values())<0 for x in report.values()),
        "saved_morning_used":False,"live_changes":False},"report_sha"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("register","fit"))
    parser.add_argument("--output",type=Path,default=OUT)
    args=parser.parse_args()
    print(run(args.output,register_only=args.action=="register"),flush=True)
