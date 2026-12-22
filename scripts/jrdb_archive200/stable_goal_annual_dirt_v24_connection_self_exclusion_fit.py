"""Compare the single frozen horse-exclusion trial with the exact v24 expert graph."""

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

from . import stable_goal_annual_dirt_v24_connection_self_exclusion as alternate


exposure, exact, v20 = alternate.exposure, alternate.exact, alternate.v20
reference, comparator = exposure.reference, exposure.comparator
c, flat, peer, train = exact.c, exact.flat, exact.peer, exact.train
KEYS, LABELS, HEADS = exact.KEYS, exact.LABELS, exact.HEADS
CONTROL, CANDIDATE = ARMS = ("current_v24", "v24_connection_prior_excludes_own_horse")
OUT = alternate.OUT


def _register(store):
    read, table = flat.production._doc, flat.production._table
    with TemporaryDirectory(prefix="v24-exclude-horse-") as scratch:
        inputs = reference._register(ArtifactStore(Path(scratch).resolve()))
    plan, eligible, _, _, spec, comparisons, pins = inputs
    registration = read(store.root / "registration.json", "registration_sha", pins)
    parent = read(exposure.gate.OUT / "report.json", "report_sha", pins)
    parent_plan = read(exposure.gate.OUT / "registration.json", "registration_sha", pins)
    parent_impl = read(exposure.gate.OUT / "implementation.json", "implementation_sha", pins)
    direction = read(reference.OUT / "replay-protocol.json", "protocol_sha", pins)
    c.require(parent["report_sha"] == alternate.BASELINE_SHA == registration["signed_v24_latest_baseline_report_sha"]
              and parent["registration_sha"] == parent_plan["registration_sha"] == parent_impl["registration_sha"]
              and parent["implementation_sha"] == parent_impl["implementation_sha"]
              and direction["registration_sha"] == plan["registration_sha"]
              and registration["source_pins"][str(Path(alternate.__file__).resolve())] == c.file_sha(alternate.__file__)
              and tuple(registration["holdout_end_exclusive"]) == exact.physical.CONFIRMATION
              and len(eligible) == 21522 and eligible.race_id.nunique() == 1517
              and set(alternate.trial.FEATURES.values()).issubset(spec["numeric"]), "DIRT_V24_SELF_EXCLUSION_FROZEN_PARENT")
    for source in (alternate, reference, comparator, exposure, exposure.gate):
        path=Path(source.__file__).resolve(); pins[str(path)]=c.file_sha(path)
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    current_tapes = {}
    for name in ("raw.parquet", "corrected.parquet"):
        data = table(exposure.gate.OUT / name, parent["files"][name], pins)
        mapping = {f"{exposure.CANDIDATE}_{head}": f"{CONTROL}_{head}" for head in HEADS}
        current_tapes[name] = data[[*KEYS, *LABELS, *mapping]].rename(columns=mapping)
        pd.testing.assert_frame_equal(current_tapes[name][KEYS], eligible, check_exact=True, check_dtype=False)
    experts = {}
    for stamp in sorted(comparisons):
        report=read(exposure.gate.OUT/stamp/"fit-receipt.json","fit_sha",pins)
        c.require(report["fit_sha"]==parent["fit_receipts"][stamp]
                  and report["implementation_sha"]==parent_impl["implementation_sha"]
                  and report["exact_v23_original_fit"]==comparisons[stamp][0]["fit_sha"],"DIRT_V24_SELF_EXCLUSION_EXACT_EXPOSURE_EXPERT")
        files=report["model_files"]; entries={}
        for role in peer.parent.adopted.COMPONENTS:
            root=f"fits/{stamp}/{exposure.CANDIDATE}/{role}"
            weights,meta=(flat._checked_file(exposure.gate.OUT/f"{root}/{name}",files[f"{root}/{name}"],pins)
                          for name in ("stage-1.txt","model-inputs.json"))
            contract=c.read(meta)
            c.require(all(contract[key]==spec[key] for key in ("numeric","categorical")),"DIRT_V24_SELF_EXCLUSION_EXPOSURE_INPUTS")
            entries[role]=(weights,contract)
        experts[stamp]=report,entries
    alternate.assert_structural()
    doc=c.seal({"registration_sha":registration["registration_sha"],"exact_v24_archived_baseline":parent["report_sha"],
        "before_fit_source_pins":pins.copy(),"activated_exposure_protocol_sha":parent_impl["implementation_sha"],
        "existing_exposure_fits":parent["fit_receipts"],"existing_directional_fit_protocol":direction["protocol_sha"],
        "candidate_scores_read":False,"two_fixed_replacements":list(alternate.trial.FEATURES.values())},"implementation_sha")
    store.write_json("implementation.json",doc)
    return doc,inputs,direction,current_tapes,experts


def _parity(left,right):
    cols=[*KEYS,*LABELS,*(f"{CONTROL}_{h}" for h in HEADS)]
    pd.testing.assert_frame_equal(left[cols],right[cols],check_exact=True,check_dtype=False)


def _combo(cards, rooted, role_name, existing, specialists):
    base = rooted[[f"{role_name}_{h}" for h in HEADS]].to_numpy(float)
    result = base.copy()
    for (selected, label, mix), forecast in zip(existing, specialists, strict=True):
        score=forecast[[f"{label}_{h}" for h in HEADS]].to_numpy(float)
        pd.testing.assert_frame_equal(cards.loc[selected,KEYS].reset_index(drop=True),forecast[KEYS],check_exact=True,check_dtype=False)
        result[selected]=(1-mix)*base[selected]+mix*score
    return {f"{role_name}_{h}":values for h,values in zip(HEADS,result.T,strict=True)}


def _fit(store,doc,inputs,protocol,tapes,experts):
    plan,eligible,schedule,contract,spec,comparisons,pins=inputs
    base,through,learning,target,source=reference._inputs(plan,eligible,schedule,contract,pins)
    end=date.fromisoformat(target.race_date.max())-timedelta(days=alternate.trial.LAG)
    connections,connection_proof=v20._fit_history({"results_through":end.isoformat()},pins)
    changed_learn=alternate.project(learning,connections)
    changed_target=alternate.project(target,connections)
    features=list(alternate.trial.FEATURES.values())
    # Changes stay confined to these values. Each old expert receives the unmodified rows.
    unaffected=[key for key in target if key not in features]
    pd.testing.assert_frame_equal(target[unaffected],changed_target[unaffected],check_exact=True,check_dtype=False)
    pd.testing.assert_frame_equal(learning[[key for key in learning if key not in features]],
                                  changed_learn[[key for key in learning if key not in features]],check_exact=True,check_dtype=False)
    store.write_json("source-projection.json",c.seal({"implementation_sha":doc["implementation_sha"],
        "common_archive":source,"unchanged_v20_ledger":connection_proof,"pins":pins.copy(),"no_candidate_scores":True},"source_sha"))
    training_columns=[*peer.FEATURES,*v20.NEW,*exact.july.AGE]
    outputs,receipts,scopes=[],{},[]
    for rules in reversed(plan["windows"]):
        stamp=rules["anchor"]
        current_fit,current_weights=comparisons[stamp]
        learn,tune=(flat._join(phase,changed_learn,training_columns)
                    for phase in train._split(base,"flat",rules,schedule,through))
        c.require(len(learn)==current_fit["train_rows"] and len(tune)==current_fit["calibration_rows"]
                  and learn.race_date.max()==current_fit["train_last"] and tune.race_date.max()==current_fit["calibration_last"],
                  "DIRT_SELF_EXCLUSION_SAME_ROOT_INPUT_ROWS")
        normal=reference._models(current_weights)
        directional_models,direction_sha=comparator._existing_specialist(rules,plan,base,learning,through,schedule,current_fit,protocol,pins)
        exposure_fit,exposure_weights=experts[stamp]
        novice=reference._models(exposure_weights)
        cards=exact.fitting._rows_for_fold(target,rules)
        revised=exact.fitting._rows_for_fold(changed_target,rules)
        turns=reference.frozen._gate(cards)
        exposure_gate=exposure.gate.applies(cards)
        pd.testing.assert_series_equal(turns,reference.frozen._gate(revised),check_exact=True)
        pd.testing.assert_series_equal(exposure_gate,exposure.gate.applies(revised),check_exact=True)
        c.require(not (turns&exposure_gate).any(),"DIRT_SELF_EXCLUSION_EXPERTS_REMAIN_DISJOINT")
        routes=((turns,"direction",reference.frozen.SHARE),(exposure_gate,"exposure",exposure.gate.MIX))
        specialist=[]
        for (chosen,label,_),model in zip(routes,(directional_models,novice),strict=True):
            expert=flat._order(cards.loc[chosen]);prediction=peer._predict(expert,{label:model})
            pd.testing.assert_frame_equal(prediction,peer._predict(expert.assign(**peer.parent.ODDS_PROBES),{label:model}),check_exact=True)
            specialist.append(prediction)
        oldroot=peer._predict(cards,{CONTROL:normal})
        current=oldroot[[*KEYS,*LABELS]].assign(**_combo(cards,oldroot,CONTROL,routes,specialist))
        _parity(current,exact.fitting._rows_for_fold(tapes["raw.parquet"],rules))
        new=peer._fit_components(learn,tune,spec,date.fromisoformat(stamp),pins)
        for role,(model,features) in new.items():
            prior,layout=normal[role]
            c.require(model.current_iteration()==prior.current_iteration()
                      and all(features[key]==layout[key] for key in ("numeric","categorical","cat_maps","reference_offset")),
                      "DIRT_SELF_EXCLUSION_ONLY_TWO_EXISTING_VALUES")
        raw=peer._predict(revised,{CANDIDATE:new})
        pd.testing.assert_frame_equal(raw,peer._predict(revised.assign(**peer.parent.ODDS_PROBES),{CANDIDATE:new}),check_exact=True)
        outputs.append(current.assign(**_combo(cards,raw,CANDIDATE,routes,specialist)))
        scope_label=np.select([turns,exposure_gate],["direction","exposure"],default="core_only")
        scopes.append(cards[KEYS].assign(scope=scope_label))
        data=peer.parent._weights_files(store,stamp,CANDIDATE,{role:([tree],layout) for role,(tree,layout) in new.items()})
        receipt=c.seal({"implementation_sha":doc["implementation_sha"],"unchanged_directional_witness":direction_sha,
            "unchanged_exposure_fit":exposure_fit["fit_sha"],"tree_files":data,"actual_branch_refits":len(new),
            "existing_v24_raw_bitwise":True,"quote_mutation_bitwise":True,
            "races_by_route":{label:int(cards.loc[scope_label==label,"race_id"].nunique()) for label in ("core_only","direction","exposure")}},"fit_sha")
        store.write_json(f"{stamp}/fit-receipt.json",receipt);receipts[stamp]=receipt["fit_sha"]
        print(stamp,"v24 candidate paired root refits complete",flush=True)
    return flat._order(pd.concat(outputs,ignore_index=True)),flat._order(pd.concat(scopes,ignore_index=True)),receipts


@threadpool_limits.wrap(limits=1)
def run(output,*,register_only):
    store=ArtifactStore(output.resolve())
    doc,inputs,direction,tapes,experts=_register(store)
    if register_only:
        return store.root/"implementation.json"
    plan,eligible,_,_,_,_,pins=inputs
    raw,scopes,receipts=_fit(store,doc,inputs,direction,tapes,experts)
    with patch.object(exact,"ARMS",ARMS), patch.object(exact,"CONTROL",CONTROL):
        corrected=exact._correct(raw,pins)
    scores,files,latest={}, {}, {}
    for name,frame in (("raw",raw),("corrected",corrected)):
        pd.testing.assert_frame_equal(frame[KEYS],eligible,check_exact=True,check_dtype=False)
        _parity(frame,tapes[f"{name}.parquet"])
        scoped=frame.merge(scopes,on=KEYS,validate="one_to_one")
        def readout(rows):
            return exact.fitting.measure(rows,reference=CONTROL,arms=ARMS)
        scores[name]={"pooled":readout(frame),"by_halfyear":{fold["anchor"]:readout(exact.fitting._rows_for_fold(frame,fold)) for fold in plan["windows"]},
            "by_v24_route":{label:readout(part) for label,part in scoped.groupby("scope")}}
        cohort=frame.loc[frame.race_date.ge("2026-07-01")]
        before,after=(cohort[[f"{arm}_{h}" for h in HEADS]].to_numpy() for arm in ARMS)
        gap=np.abs(after-before);latest[name]={"2026_July_changed_runners":int((gap>0).any(axis=1).sum()),"maximum_probability_delta":float(gap.max())}
        filename=f"{name}.parquet";files[filename]=c.file_sha(store.write_parquet(filename,frame))
    files["v24-scope-keys.parquet"]=c.file_sha(store.write_parquet("v24-scope-keys.parquet",scopes))
    return store.write_json("report.json",c.seal({"registration_sha":doc["registration_sha"],"implementation_sha":doc["implementation_sha"],
        "frozen_exact_v24_reference":alternate.BASELINE_SHA,"exact_v24_raw_and_corrected_control":True,
        "direction_and_exposure_experts_and_gates_unchanged":True,"actual_candidate_model_fits":2*len(receipts),
        "same_day_odds_mutation_bitwise_raw_and_graph":True,"saved_morning_used":False,"live_changes":False,
        "pooled_all_three_admissible_raw_and_corrected":all(max(s["pooled"]["arms"][CANDIDATE]["delta"].values())<0 for s in scores.values()),
        "scores":scores,"recent_actual_changes":latest,"files":files,"fit_receipts":receipts},"report_sha"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("register","fit"))
    cli.add_argument("--output",type=Path,default=OUT)
    args=cli.parse_args()
    print(run(args.output,register_only=args.action=="register"),flush=True)
