"""Audit signed v24 dirt model gains and label-free raw market input sensitivity."""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import odds_ablation as prices
from . import stable_flat_exposure_specialist_release as v24
from . import stable_goal_annual_dirt_v23_documented_exposure_native as original


c, flat = original.c, original.flat
ROOT = original.ROOT
OUT = original.OUT.with_name("stable-goal-annual-dirt-v24-market-input-audit-20261205-v1")
KEYS, HEADS = original.KEYS, original.HEADS
PROBES = original.runtime.peer.parent.ODDS_PROBES
FORBIDDEN = (*PROBES, "current_win", "current_place", "odds10_place", "final_win_odds", "final_place_odds_low")
REFERENCE = ("ref_win", "ref_place")
KYI_CONTEXT = ("dirt_rider_pre_cutoff_reference_residual_365d", "dirt_trainer_pre_cutoff_reference_residual_365d")


def _models(pins):
    read = flat.production._doc
    installed_path = v24.routes.flat_exposure_specialist_release_path(ROOT)
    ancestor_path = v24.routes.flat_turn_specialist_release_path(ROOT)
    activation_path = v24.routes.flat_exposure_specialist_activation_path(ROOT)
    installed = read(installed_path, "release_sha", pins)
    parent = read(ancestor_path, "release_sha", pins)
    marker = c.read(activation_path)
    pins[str(activation_path)] = c.file_sha(activation_path)
    c.require(
        installed["parent_release_sha"] == parent["release_sha"]
        and marker["release_sha"] == installed["release_sha"]
        and marker["model_version"] == installed["model"] == v24.routes.FLAT_EXPOSURE_SPECIALIST_MODEL
        and installed["code_sha"] == v24._code() and parent["code_sha"] == v24.parent._code()
        and installed["target_market_prices_used"] is False and parent["target_market_prices_used"] is False
        and installed["period"] == parent["period"] == {"anchor":"2026-07-01","next_anchor":"2027-01-01"}
        and v24._binding(installed_path.parent / "dirt", parent) == installed["dirt_foundation"],
        "DIRT_V24_MARKET_SIGNED_ACTIVE_COMPONENT_BINDING",
    )
    ancestor = ancestor_path.parent / "dirt"
    certificate = read(ancestor / "report.json", "report_sha", pins)
    c.require(certificate["report_sha"] == parent["dirt_foundation"]["july_fit_sha"], "DIRT_V24_MARKET_JULY_ORIGINAL")
    deployed = installed_path.parent / "dirt"
    specs = (
        ("core", ancestor, "reference/", certificate["files"]),
        ("direction", ancestor, "direction/", certificate["files"]),
        ("documented_exposure", deployed, "", installed["dirt_foundation"]["files"]),
    )
    inspected = {}
    for group, root, prefix, files in specs:
        by_tree = {}
        for role in original.runtime.MODEL_COMPONENTS:
            names = [f"{prefix}{role}/{name}" for name in ("model.txt", "model-inputs.json")]
            model, config = (flat._checked_file(root / name, files[name], pins) for name in names)
            data = c.read(config)
            booster = lgb.Booster(model_file=str(model))
            features = booster.feature_name()
            c.require(features == data["numeric"] + data["categorical"] and not set(FORBIDDEN).intersection(features)
                      and set(REFERENCE+KYI_CONTEXT).issubset(features) and data["reference_offset"] == .65,
                      "DIRT_V24_MARKET_ACTUAL_MODEL_FEATURE_SCOPE")
            gain = dict(zip(features, booster.feature_importance(importance_type="gain"), strict=True))
            splits = dict(zip(features, booster.feature_importance(importance_type="split"), strict=True))
            total = sum(gain.values())
            c.require(total > 0, "DIRT_V24_MARKET_NONZERO_GAIN")
            order = {name: index for index, name in enumerate(sorted(features,key=gain.__getitem__,reverse=True),1)}

            def aggregate(columns):
                found = [key for key in columns if key in gain]
                return {"present": found, "gain_fraction": float(sum(gain[key] for key in found)/total),
                        "split_count": int(sum(splits[key] for key in found))}

            by_tree[role] = {"model_path": str(model.relative_to(ROOT)), "model_sha":files[names[0]],
                "input_contract_path":str(config.relative_to(ROOT)),"input_contract_sha":files[names[1]],
                "leaf_growing_tree_count":booster.num_trees(),"predictor_count":len(features),
                "total_gain":float(total),"current_jrdb_reference":aggregate(REFERENCE),
                "direct_previous_prices":aggregate(prices.GROUPS["H"]),
                "historical_reference_derived_connections":aggregate(KYI_CONTEXT),
                "current_reference_win":{**aggregate(("ref_win",)),"gain_rank":order["ref_win"]},
                "current_reference_place":{**aggregate(("ref_place",)),"gain_rank":order["ref_place"]},
                "reference_offset":data["reference_offset"],"stage_temperatures":data["temperatures"],
                "forbidden_inputs_present":[]}
        inspected[group] = by_tree
    return installed,parent,marker["effective_date"],inspected


def _native(installed,pins):
    read,table=flat.production._doc,flat.production._table
    saved=read(original.OUT/"report.json","report_sha",pins)
    reference_name="original-label-free-mixed-card.parquet"
    witness=table(original.OUT/reference_name,saved["artifact_files"][reference_name],pins)
    day,cutoff,members,base,refs,form,formal,sizes,current=original._originals(pins)
    pd.testing.assert_frame_equal(base[KEYS].reset_index(drop=True),witness[KEYS],check_exact=True,check_dtype=False)
    c.require(not set(original.confirm.LABELS).intersection(base),"DIRT_V24_MARKET_REAL_CARD_HAS_NO_OUTCOMES")
    publisher=original.runtime.publisher
    root_path=publisher.serving.refined_release_path(ROOT)
    root=read(root_path,"release_sha",pins)
    model,config=(flat._checked_file(root_path.with_name(name),root["files"][name],pins)
                  for name in ("model.txt","model-inputs.json"))
    stock=lgb.Booster(model_file=str(model)); inputs=c.read(config)

    def show(cards):
        incumbent=publisher._predict(cards,inputs,stock,sizes)
        return v24.predict(ROOT,installed,day,cutoff,cards,form,incumbent,history_receipts=refs,
            ukc_member=members["UKC"],bac_member=members["BAC"],form_archive_sha=formal["release_sha"])

    baseline,baseline_proof=show(base)
    np.testing.assert_array_equal(baseline,witness[[f"v23_exposure_{h}" for h in HEADS]].to_numpy(float))
    dirt=base.track_code.eq(2).to_numpy(bool)
    jra=base.assign(**{key:val+np.arange(len(base))*0.013*(i+1) for i,(key,val) in enumerate(PROBES.items())})
    with_jra,jra_proof=show(jra)
    np.testing.assert_array_equal(baseline,with_jra)
    changed=base.copy()
    for raw,feature in zip(publisher.REF_FIELDS,REFERENCE,strict=True):
        subset=changed.loc[dirt,raw].groupby(changed.loc[dirt,"race_id"],sort=False).transform(lambda x:np.roll(x.to_numpy(),1))
        changed.loc[dirt,raw]=subset.to_numpy()
        changed.loc[dirt,feature]=prices._log_share(changed.loc[dirt,raw],changed.loc[dirt,"race_id"]).to_numpy()
    with_reference,reference_proof=show(changed)
    np.testing.assert_array_equal(baseline[~dirt],with_reference[~dirt])
    gate_names=lambda proof:proof["dirt_exposure_specialist"]["gated_races"]
    c.require(gate_names(baseline_proof)==gate_names(jra_proof)==gate_names(reference_proof),"DIRT_V24_MARKET_CONSISTENT_ROUTE_ON_QUOTE_PROBE")
    delta=np.abs(with_reference-baseline)
    c.require(np.any(delta[dirt]>0),"DIRT_V24_MARKET_JRDB_REFERENCE_REACHES_PROBABILITIES")
    offset=flat.refinement._offset(changed)-flat.refinement._offset(base)
    np.testing.assert_array_equal(offset[~dirt],np.zeros((~dirt).sum()))
    race_changed=base.loc[(delta>0).any(axis=1),"race_id"].nunique()
    pairs={head:{"mean_absolute":float(delta[dirt,i].mean()),"max_absolute":float(delta[dirt,i].max())} for i,head in enumerate(HEADS)}
    return {"signed_original_technical_report_sha":saved["report_sha"],"tested_source_date":day.isoformat(),"09JST_cutoff":cutoff.isoformat(),
        "baseline_same_actual_v24_raw_foundation_probabilities_bitwise":True,"days":1,"official_dirt_fields":int(base.loc[dirt,"race_id"].nunique()),
        "dirt_runners":int(dirt.sum()),"untouched_turf_races":int(base.loc[~dirt,"race_id"].nunique()),
        "JRA_only_mutation":{"columns":list(PROBES),"pattern":"deterministic different values on each runner","all_probabilities_bitwise":True},
        "JRDB_reference_mutation":{"official_source_field_names":list(publisher.REF_FIELDS),"pattern":"rotate within dirt race by one runner, preserve the empirical values, recompute both signed log-share feature definitions","changed_races":int(race_changed),
            "changed_runners":int((delta>0).any(axis=1).sum()),"same_exposure_gate":gate_names(reference_proof),"probability_deltas":pairs,
            "maximum_absolute_win_logit_offset_delta":float(np.abs(offset).max())},
        "scope":"raw dirt foundation after actual v23/v24 expert routing, before later legacy corrections; original JRDB inputs altered synthetically, target outcomes and accuracy unexamined"}


@threadpool_limits.wrap(limits=1)
def run(output):
    store=ArtifactStore(output.resolve())
    pins={}
    for module in (v24, v24.parent, original, prices, flat.refinement):
        path=Path(module.__file__).resolve(); pins[str(path)]=c.file_sha(path)
    pins[str(Path(__file__).resolve())]=c.file_sha(__file__)
    installed,parent,effective,gain=_models(pins)
    sensitivity=_native(installed,pins)
    return store.write_json("report.json",c.seal({"installed_v24_model":installed["model"],"installed_v24_release_sha":installed["release_sha"],
        "installed_v23_root_and_direction_parent_sha":parent["release_sha"],"activation_effective_date":effective,
        "current_2026_July_training_anchor":installed["period"]["anchor"],"tree_component_gain_audit":gain,
        "forbidden_current_market_names_absent":list(FORBIDDEN),"fixed_offset_definition":"0.65 × (JRDB current win log-share − field mean), applied outside tree output; during training it initializes the raw score, and before prediction it is added back. This is not 65% of forecast probability or of model dependence.",
        "gain_interpretation":"LightGBM split-gain fraction sums objective gains attributed to the selected split feature over one component's 82 trees. Correlated predictors, fixed logit offset, calibration, and branch mixing render these fractions unsuitable as causal, ablation, contribution, or accuracy estimates.",
        "real_original_label_free_raw_probe":sensitivity,"new_fits":False,"target_outcomes_read":False,"live_changes":False,"source_pins":pins},"audit_sha"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    args=parser.parse_args()
    print(run(args.output),flush=True)
