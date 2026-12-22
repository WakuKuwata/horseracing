"""Test a single fixed .50 JRDB win offset in the v24 always-on dirt root."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.records import canonical_json
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v24_connection_self_exclusion_fit as exact_v24
from . import stable_goal_annual_dirt_v24_market_input_audit as readout


ref, exact, exposure, comparator = exact_v24.reference, exact_v24.exact, exact_v24.exposure, exact_v24.comparator
c, flat, peer, train = exact_v24.c, exact_v24.flat, exact_v24.peer, exact_v24.train
KEYS, LABELS, HEADS = exact_v24.KEYS, exact_v24.LABELS, exact_v24.HEADS
CONTROL, CANDIDATE = ARMS = (exact_v24.CONTROL, "v24_current_JRDB_win_offset_050")
INITIAL = exact_v24.OUT.with_name("stable-goal-annual-dirt-v24-reference-offset-050-20261205-v1")
OUT = INITIAL.with_name("stable-goal-annual-dirt-v24-reference-offset-050-20261205-v2")
ORIGINAL, REPLACEMENT = .65, .50


def _offset(rows, coefficient):
    ref_win = rows.ref_win.astype(float)
    center = ref_win.groupby(rows.race_id).transform("mean")
    return coefficient * (ref_win - center).fillna(0).to_numpy()


def _fit_components(learning, tune, schema, anchor, coefficient, pins):
    """Mirror the ordinary fitter with the coefficient explicit at both fit stages."""
    numeric, categorical = schema["numeric"], schema["categorical"]
    mapped, observed = train.category_maps(learning, categorical)
    recipe, ranker = schema["recipe"], flat.refinement
    prepared = peer.parent.margin._join_teacher(learning, pins)
    spec = {
        "numeric": numeric, "categorical": categorical, "cat_maps": mapped,
        "observed_categories": observed, "reference_offset": coefficient,
    }
    prefit = np.asfortranarray(train.design_matrix(learning, spec))
    initial = _offset(learning, coefficient)
    learned = {}
    for role in peer.parent.adopted.COMPONENTS:
        if role == peer.parent.adopted.CONTROL:
            labels, objective = ranker._weighted_objective(learning, "reference_residual", None, anchor.year)
        else:
            labels, objective = peer.parent.margin._objective(prepared, peer.parent.margin.ARMS[role])
        metadata = spec.copy()
        data = lgb.Dataset(
            prefit, label=labels, init_score=initial, feature_name=numeric+categorical, categorical_feature=categorical,
        )
        weights = lgb.train({**ranker.rank.PARAMS,"objective":objective,
            **{name:recipe[name] for name in ("num_leaves","learning_rate","min_data_in_leaf","lambda_l2")}},
            data,num_boost_round=recipe["trees"])
        raw = weights.predict(train.design_matrix(tune, metadata), raw_score=True, num_threads=1)
        metadata["temperatures"] = ranker._temperatures(raw + _offset(tune, coefficient), tune, "stage")
        learned[role] = weights, metadata
    return learned


def _candidate_probabilities(rows, fitted):
    ranker = flat.refinement
    sizes = ranker.odds.sizes_from_ids(rows.race_id.to_numpy())
    estimates = np.zeros((len(rows),len(HEADS)))
    for role,(tree,spec) in fitted.items():
        raw = tree.predict(train.design_matrix(rows,spec),raw_score=True,num_threads=1)
        offsets = _offset(rows,spec["reference_offset"])
        estimates += peer.parent.adopted.WEIGHTS[role] * ranker._marginals(raw+offsets,sizes,spec["temperatures"])
    c.require(np.isfinite(estimates).all() and (np.diff(estimates,axis=1)>=-1e-10).all(), "DIRT_V24_OFFSET_PROPER_MARGINALS")
    return rows[[*KEYS,*LABELS]].assign(**{f"{CANDIDATE}_{head}":v for head,v in zip(HEADS,estimates.T,strict=True)})


def _register(store):
    read=flat.production._doc
    with TemporaryDirectory(prefix="v24-reference-coefficient-") as tmp:
        scratch=ArtifactStore(Path(tmp).resolve())
        prev=exact_v24.OUT/"registration.json"
        temp_file=scratch.write_json("registration.json",read(prev,"registration_sha",{}))
        actual,inputs,protocol,tapes,experts=exact_v24._register(scratch)
    plan,eligible,_,_,spec,_,pins=inputs
    ephemeral=pins.pop(str(temp_file))
    c.require(ephemeral==c.file_sha(prev),"DIRT_V24_OFFSET_REBIND_EXACT_SOURCE")
    pins[str(prev)]=ephemeral
    audit=read(readout.OUT/"report.json","audit_sha",pins)
    reserve=read(exact.reservoir.OUT/"report.json","report_sha",pins)
    stock=read(exact.stock.OUT/"report.json","report_sha",pins)
    before=read(INITIAL/"registration.json","registration_sha",pins)
    c.require(audit["installed_v24_model"]==exact_v24.alternate.BASELINE and not audit["target_outcomes_read"]
              and reserve["report_sha"]==exact.RESERVOIR_SHA and stock["report_sha"]==exact.STOCK_SHA
              and len(eligible)==21522 and eligible.race_id.nunique()==1517
              and set(readout.REFERENCE).issubset(spec["numeric"]) and not set(peer.parent.ODDS_PROBES).intersection(spec["numeric"]),
              "DIRT_V24_OFFSET_STOCK_INPUT_SEPARATION")
    for mod in (readout,exact_v24,flat.refinement,train,ref,comparator,exposure):
        path=Path(mod.__file__).resolve();pins[str(path)]=c.file_sha(path)
    for name in ("stable_flat_base_improvement.py","stable_goal_annual_dirt_reference_offset.py"):
        path=Path(__file__).with_name(name).resolve(); pins[str(path)]=c.file_sha(path)
    pins[str(Path(__file__).resolve())]=c.file_sha(__file__)
    fixture=pd.DataFrame({"race_id":["a","a","a","b","b","b"],"ref_win":[-.25,-1.0,-.7,None,-.8,-.3]})
    np.testing.assert_array_equal(_offset(fixture,ORIGINAL),flat.refinement._offset(fixture))
    np.testing.assert_allclose(_offset(fixture,REPLACEMENT),_offset(fixture,ORIGINAL)*(REPLACEMENT/ORIGINAL),rtol=0,atol=1e-15)
    plan_doc=c.seal({
        "candidate":".50 instead of .65 fixed JRDB win log-share offset, v24 always-on dirt core only",
        "fixed_v24_archive_report_sha":actual["exact_v24_archived_baseline"],"deployed_market_source_audit":audit["audit_sha"],
        "single_candidate_coefficient":REPLACEMENT,"incumbent_coefficient":ORIGINAL,
        "fixed_difference":"The centered JRDB reference win log-share coefficient is .50 for both core trees' LightGBM initial score, unchanged ordinary pre-anchor stage calibration, and their final raw rank inputs. Both JRDB reference columns and all earlier price features remain learnable. Preserve the same .65 direction/exposure expert predictions, rule precedence, 25% weights, and official historical correction graph.",
        "prior_art":"Earlier pre-v24 flat offset trial used .30; separate ablation removed both direct reference odds columns while holding the fixed .65 contribution. No coefficient tuned in this trial, and candidate does not touch specialist routing or targets.",
        "causal_scope":"The offset is one component of model dependence; retained direct reference features may compensate during real refitting. Comparison concerns proper predictive losses, not attributable share or market causality.",
        "whole_races":1517,"matched_runners":21522,"calendar_end_exclusive":reserve["locked_interval_end_exclusive"],
        "past_ready_halfyear_anchors":plan["windows"],"prior_common_annual_graph_sha":stock["report_sha"],"official_cohort_sha":reserve["report_sha"],
        "control_proof":"Same-date ordinary archived v24 both raw and corrected A/A; July .65 reimplemented paths must reproduce original two actual v21 core booster bytes, input contracts and marginal forecasts.",
        "initial_registration_sha":before["registration_sha"],
        "pre_fit_recovery":"Original runner reached exact v24 raw scope but stopped before model fitting because the design matrix call lacked the already-computed observed categories in its local contract. Use the original full specification when building the matrix; no candidate, label, offset, or decision change.",
        "latest_annual_scope_previously_used_for_different_fixed_hypotheses":True,"new_candidate_scores_seen":False,"no_saved_morning_used":True,
        "same_day_jra_odds_predictor":False,"source_pins":pins.copy(),
    },"registration_sha")
    store.write_json("registration.json",plan_doc)
    return plan_doc,inputs,protocol,tapes,experts


def _fit(store,doc,inputs,protocol,tapes,experts):
    plan,eligible,schedule,contract,spec,comparisons,pins=inputs
    base,through,learning,target,sources=ref._inputs(plan,eligible,schedule,contract,pins)
    store.write_json("sources.json",c.seal({"registration_sha":doc["registration_sha"],"sources":sources,"source_pins":pins.copy()},"source_sha"))
    projected=[*peer.FEATURES,*exact.v20.NEW,*exact.july.AGE]
    data,receipts=[],{}
    for window in reversed(plan["windows"]):
        stamp=window["anchor"]; anchor=date.fromisoformat(stamp)
        fit,baseline_components=comparisons[stamp]
        learn,tune=(flat._join(rows,learning,projected) for rows in train._split(base,"flat",window,schedule,through))
        c.require(len(learn)==fit["train_rows"] and len(tune)==fit["calibration_rows"]
                  and learn.race_date.max()<tune.race_date.min()<=tune.race_date.max()<=window["results_through"]<stamp,
                  "DIRT_V24_OFFSET_EXACT_PAST_FOLD")
        cards=exact.fitting._rows_for_fold(target,window)
        old=ref._models(baseline_components)
        directional,direction_sha=comparator._existing_specialist(window,plan,base,learning,through,schedule,fit,protocol,pins)
        exposure_receipt,novice=experts[stamp]
        exposure_models=ref._models(novice)
        turning=ref.frozen._gate(cards); limited=exposure.gate.applies(cards)
        c.require(not (turning & limited).any(),"DIRT_V24_OFFSET_EXISTING_BRANCH_PRIORITY")
        routes=((turning,"direction",ref.frozen.SHARE),(limited,"novice",exposure.gate.MIX))
        local=[]
        for (flags,name,_),fit_expert in zip(routes,(directional,exposure_models),strict=True):
            small=flat._order(cards.loc[flags]); y=peer._predict(small,{name:fit_expert})
            pd.testing.assert_frame_equal(y,peer._predict(small.assign(**peer.parent.ODDS_PROBES),{name:fit_expert}),check_exact=True)
            local.append(y)
        old_core=peer._predict(cards,{CONTROL:old})
        current=old_core[[*KEYS,*LABELS]].assign(**exact_v24._combo(cards,old_core,CONTROL,routes,local))
        exact_v24._parity(current,exact.fitting._rows_for_fold(tapes["raw.parquet"],window))
        if stamp=="2026-07-01":
            a_a=_fit_components(learn,tune,spec,anchor,ORIGINAL,pins)
            for role,(tree,obj) in a_a.items():
                path,expected=baseline_components[role]
                c.require(tree.model_to_string().encode()==path.read_bytes() and canonical_json(obj)==canonical_json(expected),
                          "DIRT_V24_OFFSET_REIMPLEMENTED_ORIGINAL_BYTES_AND_TEMPERATURES")
            by_candidate_name=_candidate_probabilities(cards,a_a)
            np.testing.assert_array_equal(by_candidate_name[[f"{CANDIDATE}_{h}" for h in HEADS]],old_core[[f"{CONTROL}_{h}" for h in HEADS]])
        adjusted=_fit_components(learn,tune,spec,anchor,REPLACEMENT,pins)
        for role,(tree,model_spec) in adjusted.items():
            old_tree,old_spec=old[role]
            c.require(tree.current_iteration()==old_tree.current_iteration()
                      and all(model_spec[k]==old_spec[k] for k in ("numeric","categorical","cat_maps","observed_categories"))
                      and model_spec["reference_offset"]==REPLACEMENT,"DIRT_V24_OFFSET_ONLY_FIXED_PATH_CHANGE")
        core=_candidate_probabilities(cards,adjusted)
        pd.testing.assert_frame_equal(core,_candidate_probabilities(cards.assign(**peer.parent.ODDS_PROBES),adjusted),check_exact=True)
        data.append(current.assign(**exact_v24._combo(cards,core,CANDIDATE,routes,local)))
        files=peer.parent._weights_files(store,stamp,CANDIDATE,{role:([tree],meta) for role,(tree,meta) in adjusted.items()})
        receipt=c.seal({"registration_sha":doc["registration_sha"],"actual_candidate_fits":len(adjusted),"current_exposure_witness":exposure_receipt["fit_sha"],
            "current_direction_witness":direction_sha,"same_rows":len(cards),"races":int(cards.race_id.nunique()),"train_last":learn.race_date.max(),
            "calibrate_last":tune.race_date.max(),"exact_raw_v24_preexisting_composite":True,"July_actual_point65_refits":2 if stamp=="2026-07-01" else 0,
            "files":files},"fit_sha")
        store.write_json(f"{stamp}/fit-receipt.json",receipt); receipts[stamp]=receipt["fit_sha"]
        print(stamp,"fixed .50 paired core refit complete",flush=True)
    return flat._order(pd.concat(data,ignore_index=True)),receipts


@threadpool_limits.wrap(limits=1)
def run(output,*,register_only):
    store=ArtifactStore(output.resolve())
    doc,inputs,protocol,tapes,experts=_register(store)
    if register_only:
        return store.root/"registration.json"
    plan,eligible,_,_,_,_,pins=inputs
    raw,receipts=_fit(store,doc,inputs,protocol,tapes,experts)
    with patch.object(exact,"ARMS",ARMS),patch.object(exact,"CONTROL",CONTROL):
        corrected=exact._correct(raw,pins)
    reports,files,movement={}, {}, {}
    for name,rows in (("raw",raw),("corrected",corrected)):
        exact_v24._parity(rows,tapes[f"{name}.parquet"])
        pd.testing.assert_frame_equal(rows[KEYS],eligible,check_exact=True,check_dtype=False)
        def score(frame):
            return exact.fitting.measure(frame,reference=CONTROL,arms=ARMS)
        reports[name]={"pooled":score(rows),"by_halfyear":{r["anchor"]:score(exact.fitting._rows_for_fold(rows,r)) for r in plan["windows"]}}
        recent=exact.fitting._rows_for_fold(rows,plan["windows"][-1]); before,after=(recent[[f"{arm}_{head}" for head in HEADS]].to_numpy(float) for arm in ARMS)
        delta=np.abs(after-before)
        movement[name]={"latest_changed_runners":int((delta>0).any(axis=1).sum()),"max_delta":float(delta.max())}
        file=f"{name}.parquet";files[file]=c.file_sha(store.write_parquet(file,rows))
    return store.write_json("report.json",c.seal({"registration_sha":doc["registration_sha"],"fixed_coefficient":REPLACEMENT,
        "exact_unmodified_v24_raw_and_corrected":True,"six_actual_candidate_core_refits":True,"July_point65_exact_model_spec_and_prediction_A_A":True,
        "same_directional_and_exposure_experts_and_routers":True,"JRA_quote_absent_and_mutation_invariant":True,
        "scores":reports,"real_July_prediction_movement":movement,"fit_receipts":receipts,"files":files,
        "annual_raw_and_after_all_three_improved":all(max(x["pooled"]["arms"][CANDIDATE]["delta"].values())<0 for x in reports.values()),
        "saved_morning_used":False,"production_changed":False},"report_sha"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("register","fit"))
    cli.add_argument("--output",type=Path,default=OUT)
    args=cli.parse_args()
    print(run(args.output,register_only=args.action=="register"),flush=True)
