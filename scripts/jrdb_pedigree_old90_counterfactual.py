"""Offline replay of pre-cutover T90; NEVER marks late-generated forecasts as pre-race.

Historical source-code hash gate is bypassed only in this process. Every accepted
race must independently match the recorded projection, 112 vector, SK matrix, and
published 204 probabilities byte-for-byte before any new forecast is scored.
"""
from __future__ import annotations
import datetime as dt
import hashlib
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.jrdb_morning184 import common as C
from scripts.jrdb_clr_shadow199 import score
from scripts.source_exclusive180 import service,manual
from scripts import jrdb_annual15_forward as annual, jrdb_pedigree_41_inference as ped41, jrdb_pedigree_161_inference as ped161
from scripts.jrdb_production201.features import build_features
from horseracing_eval import jrdb_production204 as live204
from horseracing_training.source_exclusive180 import production
from horseracing_training.source_exclusive180.production import native_frame_sha

ROOT=C.ROOT
OUT=ROOT/'artifacts/sk-pedigree-old90-counterfactual-v2-20261128'
DAYS=('2026-11-22','2026-11-23')

def ref(path):return {'path':str(Path(path).absolute()),'sha256':score.sha(path)}

def select_events(cfg,clock):
    chosen={}; stats=Counter()
    for day in DAYS:
        folder=ROOT/'artifacts/source-exclusive180/service'/day/'automatic184';settlements={}
        for marker in sorted(folder.glob('results-*/settlement-receipt.committed.json')):
            rid=marker.parent.name.split('-')[1]
            if rid in settlements:continue
            try:settlements[rid]=score._settlement(day,rid,marker.parent,marker.parent/'settlement-source.json',marker,clock,{})
            except Exception:stats['invalid_settlement']+=1
        candidates=[]
        for path in folder.glob('prediction-*-90/compute-receipt.json'):
            try:
                r=score.read(path,'receipt_sha');qpath=path.with_name('official-win-place-odds.json');q=score.read(qpath,'quote_sha');mpath=path.with_name('compute-receipt.committed.json');m=score.read(mpath,'commit_sha');rid=r['race_id'];post=score.aware(q['scheduled_post_at']);obs=score.aware(q['observed_at']);computed=score.aware(r['computed_at']);commit=score.aware(m['committed_at']);quoted=score.aware(q['official_at']);
                require=(q['race_id']==rid and q['nominal_offset_minutes']==90 and q['source']=='jra_official' and q['kind']=='win_place_odds'
                  and quoted<=obs<=computed<=commit<post and r['receipt_sha']==m['receipt_sha'] and m['receipt_file_sha']==score.sha(path)
                  and r['entry_receipt_sha']==cfg['entry_receipts'][day]['semantic_sha'] and r['official_win_place_snapshot']['file_sha']==score.sha(qpath)
                  and r['official_win_place_snapshot']['quote_sha']==q['quote_sha'] and q['win_odds_receipt_sha'] in r['official_receipt_shas']
                  and r['prediction_audit']['head']=='winSK204' and 'annual_winner_promotion_sha' not in r['prediction_audit']['sk_blend'])
                if not require:stats['invalid_prerace_contract']+=1;continue
                pr={(v['horse_id'],v['horse_number']):v for v in r['predictions']};qr={(v['horse_id'],v['horse_number']):v['values']['win_odds'] for v in q['rows'] if v['values']['entry_status']=='started'}
                if len(pr)!=len(r['predictions']) or set(pr)!=set(qr) or any(pr[k]['odds']!=v for k,v in qr.items()):stats['quote_field_mismatch']+=1;continue
                candidates.append((commit,rid,path,qpath,mpath,post,obs))
            except Exception as e:stats['evidence_error_'+type(e).__name__]+=1
        first={}
        for item in sorted(candidates):first.setdefault(item[1],item)
        stats['duplicates_excluded']+=len(candidates)-len(first)
        for rid,(_,_,path,qpath,mpath,post,obs) in first.items():
            if rid not in settlements:stats['missing_result']+=1;continue
            s=settlements[rid]
            if post!=s['post']:stats['post_changed']+=1;continue
            r=C.read(path);pred={(v['horse_id'],v['horse_number']) for v in r['predictions']};labels={(v['horse_id'],v['horse_number']):v for v in s['labels'] if v['result_status'] not in {'cancelled','excluded'}}
            if set(labels)!=pred or sum(v['finish_order']==1 for v in labels.values())!=1:stats['result_field_or_winner']+=1;continue
            chosen[(day,rid)]={'day':day,'race_id':rid,'prediction':ref(path),'quote':ref(qpath),'commit':ref(mpath),
             'config_snapshot':ref(path.with_name('model-config.snapshot.json')),'settlement_marker':ref(Path(s['marker']['receipt_path']).with_name('settlement-receipt.committed.json')),
             'post':post.isoformat(),'observed':obs.isoformat(),'winner':next({'horse_id':h,'horse_number':n} for (h,n),v in labels.items() if v['finish_order']==1)}
    return list(chosen.values()),dict(stats)

def verify_old_and_replay(event, runtime, reg, stage41,stage161,features, source_pin_mismatches):
    r=score.read(event['prediction']['path'],'receipt_sha',expected=event['prediction']['sha256']);day=dt.date.fromisoformat(event['day']);stamp=score.aware(r['computed_at']);cutoff=score.aware(r['projection_audit']['cutoff']);
    C.require(runtime['sk_input_status']=='VERIFIED' and runtime['entry_sha']==r['entry_receipt_sha'],'OFFLINE_INPUT_NOT_VERIFIED')
    projection=service.build_native_live_projection(runtime['history'],entry_receipt=runtime['entry'],expected_entry_receipt_sha=runtime['entry_sha'],official_receipts=r['official_receipts'],expected_official_receipt_shas=r['official_receipt_shas'],expected_history_sha=runtime['config']['history_raw_rows_sha'],day=day,cutoff=cutoff,policy=POLICY,race_ids=[r['race_id']],expected_history_fast_sha=runtime['history'].audit.get('fast_frame_sha'))
    C.require(projection.audit['projection_sha']==r['projection_audit']['projection_sha'],'OFFLINE_PROJECTION_SHA_DIFFERS')
    prediction=service.predict_native(runtime['production'],projection,clock=lambda:stamp,additions=runtime['additions'],capture_clr=True)
    old=pd.DataFrame(r['predictions']);new=prediction.frame;keys=['race_id','horse_id','horse_number']
    C.require(old[keys].equals(new[keys]) and np.array_equal(old.p_raw.to_numpy(float),new.p_raw.to_numpy(float)),'OFFLINE_OLD_WINNER_DIFFERS')
    clr,parent112,_=prediction.clr_snapshot;sk=runtime['additions']['sk'];rows,_=build_features(clr,**{k:sk[k] for k in ('kyi_rows','sed_rows','source_base','day')})
    p112sha=hashlib.sha256(parent112.astype('<f8').tobytes()).hexdigest()
    C.require(native_frame_sha(rows)==r['prediction_audit']['native_features_sha'] and p112sha==r['prediction_audit']['sk_blend']['parent112_probability_sha'],'OFFLINE_OLD_FEATURES_DIFFER')
    C.require(rows[keys].equals(old[keys]) and np.array_equal(rows.odds.to_numpy(),old.odds.to_numpy()),'OFFLINE_OLD_MARKET_DIFFERS')
    lead=r['prediction_audit']['sk_blend']['market_adjustment_by_race'][r['race_id']]['model_lead_minutes'];base=annual.probabilities(reg,rows,parent112,runtime['production'].heads['marketSK204'],lead)
    frame=new.copy().assign(p_raw=base); frame['race_date']=frame['race_date'].astype(str).str[:10]; target=features.loc[features.race_id.eq(r['race_id'])].copy(); target['race_date']=target['race_date'].astype(str).str[:10]
    first,a41=ped41.apply(frame,target,stage41);both,a161=ped161.apply(first,target,stage161)
    C.require(not a41['fallback_race_ids'] and not a161['fallback_race_ids'],'OFFLINE_PEDIGREE_FALLBACK')
    winner=event['winner'];data=[]
    for a,b,c in zip(frame.itertuples(),first.itertuples(),both.itertuples(),strict=True):
        data.append({'horse_id':a.horse_id,'horse_number':int(a.horse_number),'odds':float(a.odds),'won':a.horse_id==winner['horse_id'] and a.horse_number==winner['horse_number'],'current_annual15':float(a.p_raw),'annual15_plus41':float(b.p_raw),'annual15_plus41_plus161':float(c.p_raw)})
    C.require(sum(x['won'] for x in data)==1,'OFFLINE_WINNER_DIFFERS')
    o=score.aware(event['observed']);post=score.aware(event['post']);commit=score.aware(C.read(event['commit']['path'])['committed_at']);seconds=(post-commit).total_seconds()
    return {'status':'VERIFIED_RECONSTRUCTION','race_id':event['race_id'],'race_date':event['day'],'generated_at':dt.datetime.now(dt.UTC).isoformat(),
      'counterfactual_not_saved_prerace':True,'source_hash_check_bypassed_offline_only':True,'source_pin_mismatches':source_pin_mismatches,
      'evidence':event,'projection_sha_exact':True,'native_features_sha_exact':True,'parent112_probability_sha_exact':True,
      'old204_max_probability_difference':float(np.max(np.abs(old.p_raw-new.p_raw))),'same_official_odds':True,
      'annual15_training_through':'2025-12-31','minutes_before_post_quote':(post-o).total_seconds()/60,'minutes_before_post_commit':seconds/60,
      'on_time_3min':87*60 <= (post-o).total_seconds() <= 93*60 and 87*60 <= seconds <= 93*60,'pedigree41_feature_nonmissing':a41['feature_nonmissing'],'pedigree161_feature_nonmissing':a161['feature_nonmissing'],'starters':data}

def main():
    global POLICY
    OUT.mkdir(parents=True,exist_ok=True,mode=0o700); settings,config,_=C.load_settings(ROOT/'config/jrdb-morning184-20261128.json');POLICY,_=manual.strict_policy(settings['policy_path']); now=dt.datetime.now(dt.UTC)
    selected,selection_exclusions=select_events(config,now);C.require(len(selected)==40,'OFFLINE_SELECTED_SCOPE_DIFFERS')
    reg=annual.registration();promotion=live204.validate_annual_winner(config)[0]
    C.require({m['sha256'] for m in reg['models']}=={x['model']['file_sha'] for x in promotion['models']} and len(reg['models'])==15,'OFFLINE_ANNUAL_MODEL_DIFFERS')
    stage41=C.sealed(C.read(ped161.STAGE41),'manifest_sha');stage161=C.sealed(C.read(ped161.STAGE),'manifest_sha')
    plan={'status':'FROZEN','created_at':now.isoformat(),'selection':selected,'selection_exclusions':selection_exclusions,'selection_before_model_results':True,
       'annual_registration':ref(annual.REG),'production_promotion_sha':promotion['promotion_sha'],'stage41':ref(ped161.STAGE41),'stage161':ref(ped161.STAGE),'implementation':ref(Path(__file__)),
       'restrictions':['Outcome-independent first committed snapshot per race; current annual15,41,161 predictions generated retrospectively','Historical source code pin gate bypassed in isolated offline process only','Each result accepted only after old 204 full probability and native/112/projection hashes match','2025-year cutoff for annual15 and pedigree statistics; official labels not model inputs']}
    planpath=OUT/'registration.json'
    if planpath.exists():
        prior=C.sealed(C.read(planpath),'registration_sha');assert all(prior[k]==plan[k] for k in ('selection','selection_exclusions','annual_registration','production_promotion_sha','stage41','stage161','implementation','restrictions'));plan=prior
    else:plan=C.seal(plan,'registration_sha');C.write(planpath,plan,immutable=True)
    # Deliberately confined to this read-only process. This does not change active release, files, or source pins.
    production._code_pins=lambda *args,**kwargs:None
    for day in DAYS:
        events=[e for e in selected if e['day']==day];features,proof=ped161.build(dt.date.fromisoformat(day),min(score.aware(e['observed']) for e in events),ROOT/'artifacts/jrdb-morning184/runs'/day/'morning/collector/entry-manifest.json',config['entry_receipts'][day]);runtimes={}
        for i,event in enumerate(sorted(events,key=lambda e:C.read(e['prediction']['path'])['computed_at'])):
            dest=OUT/'races'/day/(event['race_id']+'.json')
            if dest.exists():continue
            try:
                old=score.read(event['prediction']['path'],'receipt_sha',expected=event['prediction']['sha256']);snap=score.read(event['config_snapshot']['path'],'activation_sha',expected=event['config_snapshot']['sha256']);stamp=score.aware(old['computed_at']);digest=event['config_snapshot']['sha256']
                if digest not in runtimes:
                    t=dt.datetime.now(dt.UTC);print('load',day,digest[:12],flush=True)
                    runtimes[digest]=service.load_runtime(event['config_snapshot']['path'],day=dt.date.fromisoformat(day),policy=POLICY,clock=lambda:stamp)
                mismatches=[]
                for path,sha in snap.get('code_hashes',{}).items():
                    try:actual=score.sha(path)
                    except Exception:actual=None
                    if actual!=sha:mismatches.append({'path':path,'expected_sha256':sha,'actual_sha256':actual})
                result=verify_old_and_replay(event,runtimes[digest],reg,stage41,stage161,features,mismatches)
            except Exception as error:
                result={'status':'REFUSED','race_id':event['race_id'],'race_date':event['day'],'reason':f'{type(error).__name__}:{str(error)}','evidence':event,'generated_at':dt.datetime.now(dt.UTC).isoformat(),'counterfactual_not_saved_prerace':True}
            C.write(dest,C.seal({'registration_sha':plan['registration_sha'],**result},'result_sha'),immutable=True)
            print('progress',day,i+1,'/',len(events),event['race_id'],result['status'],flush=True)
    final=[]
    for event in selected:
        item=C.sealed(C.read(OUT/'races'/event['day']/(event['race_id']+'.json')),'result_sha');final.append(item)
    summary={'status':'COMPLETE','registration':ref(planpath),'completed':len(final),'verified':sum(x['status']=='VERIFIED_RECONSTRUCTION' for x in final),'refused':dict(Counter(x.get('reason') for x in final if x['status']!='VERIFIED_RECONSTRUCTION')),
             'on_time_verified':sum(x.get('on_time_3min',False) for x in final if x['status']=='VERIFIED_RECONSTRUCTION'),'outcomes_not_used_for_forecast':True,'counterfactual_not_saved_prerace':True}
    C.write(OUT/'report.json',C.seal(summary,'report_sha'),immutable=True);print('complete',summary,flush=True)

if __name__=='__main__':
 with C.lock(OUT/'run.lock'):main()
