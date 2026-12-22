"""Audit saved predictions, official quotes/results, and actual slot timing (read-only sources)."""
from pathlib import Path
from collections import Counter, defaultdict
import datetime as dt
import numpy as np
from scripts.jrdb_morning184 import common as C
from scripts.jrdb_clr_shadow199 import score
from scripts import jrdb_pedigree_161_inference as pedigree

ROOT=C.ROOT
OUT=ROOT/'artifacts/sk-pedigree-slot-inventory-20261128'
DAYS=('2026-11-21','2026-11-22','2026-11-23','2026-11-28')
OFFSETS=('90','60','30','15','5')
MODEL_KEYS=('jrdb112_adoption','jrdb_sk_adoption','sk_time_blend_policy','jrdb_sk_market_adoption','jrdb_sk_market_calibration')

def run():
 OUT.mkdir(parents=True,exist_ok=True,mode=0o700);now=dt.datetime.now(dt.UTC)
 settings=C.read(ROOT/'config/jrdb-morning184-20261128.json');cfg=C.sealed(C.read(settings['model_config_path']),'activation_sha')
 records=defaultdict(list);excluded=defaultdict(Counter);days_audit={}
 for day in DAYS:
  d=dt.date.fromisoformat(day);folder=ROOT/'artifacts/source-exclusive180/service'/day/'automatic184';manifest=ROOT/'artifacts/jrdb-morning184/runs'/day/'morning/collector/entry-manifest.json'
  field,proof=pedigree.build(d,dt.datetime.combine(d,dt.time(10),dt.timezone(dt.timedelta(hours=9))),manifest,cfg['entry_receipts'][day])
  ready=score.aware(proof['source']['ready_at']);entry_time=score.aware(proof['source']['entry_observed_at']);valid_horses=set(zip(field.race_id,field.horse_id));settlements={};settle_errors=Counter()
  for path in sorted(folder.glob('results-*/settlement-receipt.committed.json')):
   rid=path.parent.name.split('-')[1]
   if rid in settlements:continue
   try:settlements[rid]=score._settlement(day,rid,path.parent,path.parent/'settlement-source.json',path,now,{})
   except Exception as e:settle_errors[str(e)]+=1
  days_audit[day]={'validated_settlement_races':len(settlements),'settlement_errors':dict(settle_errors),'ukc_ready_at':ready.isoformat(),'entry_observed_at':entry_time.isoformat(),'field_horses':len(field)}
  for path in sorted(folder.glob('prediction-*/compute-receipt.json')):
   off=path.parent.name.rsplit('-',1)[-1]
   if off not in OFFSETS:continue
   try:
    receipt=score.read(path,'receipt_sha'); marker=score.read(path.with_name('compute-receipt.committed.json'),'commit_sha'); qpath=path.with_name('official-win-place-odds.json'); quote=score.read(qpath,'quote_sha');snap=score.read(path.with_name('model-config.snapshot.json'),'activation_sha',expected=receipt['model_config_file_sha']);rid=receipt['race_id']
    post=score.aware(quote['scheduled_post_at']);observed=score.aware(quote['observed_at']);computed=score.aware(receipt['computed_at']);committed=score.aware(marker['committed_at']);official=score.aware(quote['official_at']);blend=receipt['prediction_audit'].get('sk_blend') or {};head=receipt['prediction_audit']['head'];ref=receipt['official_win_place_snapshot']
    if not(quote['nominal_offset_minutes']==int(off) and quote['race_id']==rid and quote['race_date']==day and quote['source']=='jra_official' and quote['kind']=='win_place_odds' and official<=observed<=computed<=committed<post and ready<=observed and entry_time<=observed):excluded[off]['time_or_source']+=1;continue
    if not(receipt['receipt_sha']==marker['receipt_sha'] and marker['race_id']==rid and marker['receipt_file_sha']==score.sha(path) and ref['status']=='CAPTURED' and ref['file_sha']==score.sha(qpath) and ref['quote_sha']==quote['quote_sha']):excluded[off]['binding']+=1;continue
    rows=receipt['predictions'];pred={(t['horse_id'],t['horse_number']):t for t in rows};prices={(t['horse_id'],t['horse_number']):t['values'].get('win_odds') for t in quote['rows'] if t['values']['entry_status']=='started'}
    if len(pred)!=len(rows) or set(pred)!=set(prices) or any(pred[k]['odds']!=v for k,v in prices.items()) or not all((rid,k[0]) in valid_horses for k in pred):excluded[off]['field_or_odds']+=1;continue
    if rid not in settlements:excluded[off]['no_verified_result']+=1;continue
    settlement=settlements[rid]
    if post!=settlement['post']:excluded[off]['post_changed']+=1;continue
    labels={(v['horse_id'],v['horse_number']):v for v in settlement['labels'] if v['result_status'] not in {'cancelled','excluded'}}
    if set(labels)!=set(pred) or sum(v['finish_order']==1 for v in labels.values())!=1:excluded[off]['post_field_changed_or_no_single_winner']+=1;continue
    same=all(snap.get(k)==cfg.get(k) for k in MODEL_KEYS)
    if off=='90':current=head=='winSK204' and blend.get('annual_winner_promotion_sha') is not None and same and snap.get('jrdb_sk_market_annual_winner')==cfg.get('jrdb_sk_market_annual_winner')
    else:current=head=='winSK' and receipt['model_version']=='mev-ens15-native201-sk-v1' and same and (blend.get('weights') or {}).get('winSK')==.5
    if not current:excluded[off]['other_model']+=1;continue
    remain_quote=(post-observed).total_seconds()/60; remain_commit=(post-committed).total_seconds()/60
    records[off].append({'race_date':day,'race_id':rid,'nominal_offset_minutes':int(off),'observed_at':observed.isoformat(),'computed_at':computed.isoformat(),'committed_at':committed.isoformat(),'scheduled_post_at':post.isoformat(),'minutes_before_post_quote':remain_quote,'minutes_before_post_commit':remain_commit,'on_time_3min':remain_quote>=int(off)-3 and remain_commit>=int(off)-3,'prediction_receipt':{'path':str(path),'sha256':score.sha(path)},'prediction_commit':{'path':str(path.with_name('compute-receipt.committed.json')),'sha256':score.sha(path.with_name('compute-receipt.committed.json'))},'quote':{'path':str(qpath),'sha256':score.sha(qpath)},'settlement':{'path':str(folder/f"results-{rid}-{settlement['marker']['run_id']}") if False else settlement['marker']['receipt_path'],'sha256':settlement['marker']['receipt_file_sha']},'starter_count':len(pred),'winner':next({'horse_id':h,'horse_number':n} for (h,n),v in labels.items() if v['finish_order']==1),'input_sha':receipt['entry_receipt_sha']})
   except Exception as e:excluded[off]['invalid_or_missing_evidence:'+type(e).__name__]+=1
 result={}
 for off in OFFSETS:
  unique={}
  for row in sorted(records[off],key=lambda x:x['committed_at']):unique.setdefault((row['race_date'],row['race_id']),row)
  rows=sorted(unique.values(),key=lambda x:(x['race_date'],x['race_id']))
  result[off]={'eligible_records':len(records[off]),'races':len(rows),'duplicate_records':len(records[off])-len(rows),'on_time_3min':sum(r['on_time_3min'] for r in rows),'late_over_3min':sum(not r['on_time_3min'] for r in rows),'by_day':dict(Counter(r['race_date'] for r in rows)),'excluded':dict(excluded[off]),'items':rows}
 payload={'status':'VERIFIED','created_at':now.isoformat(),'sources':'Immutable official quote, compute/commit, UKC receipt, official settlement result and payout',
  'definitions':{'eligibility':'same current model, official quote and runner field, UKC ready and prediction committed prepost, same official post and finished field, one winner','deduplication':'first prediction commit per date/race/offset; selection does not use outcome','on_time_3min':'official quote observation and committed prediction each no later than nominal scheduled offset + 3 minutes; earlier observation counts as on-time','official_quotes':'actual observed JRA odds, not JRDB 10am proxy'},
  'days':days_audit,'slots':result,'limitations':['Recomputing 41/161 now does not make those candidate predictions pre-race saved.','Historical annual15 applied only 11/28; 11/22-23 earlier 204 are excluded.','ECE and significance are unreliable with very small race samples.']}
 C.write(OUT/'inventory.json',C.seal(payload,'inventory_sha'),immutable=True)
 for off in OFFSETS:print(off,{k:v for k,v in result[off].items() if k not in ('items','excluded')},'excluded',result[off]['excluded'])
 print('file',OUT/'inventory.json')

if __name__=='__main__':run()
