"""Post-hoc paired replay on actually saved prepost JRA quote/prediction/result receipts."""
from __future__ import annotations
import datetime as dt
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.jrdb_morning184 import common as C
from scripts import jrdb_pedigree_41_inference as A, jrdb_pedigree_161_inference as B
from scripts import jrdb_pedigree_300_contexts as M
ROOT=C.ROOT
OUT=ROOT/'artifacts/sk-pedigree-slot-official-replay-20261128-v4'
SERVICE=ROOT/'artifacts/source-exclusive180/service'
JST=dt.timezone(dt.timedelta(hours=9))
SLOTS=(90,60,30,15,5)
KEYS=['race_id','horse_id','race_date']

def time(s):
 x=dt.datetime.fromisoformat(s.replace('Z','+00:00'))
 assert x.utcoffset() is not None
 return x

def outcomes(day):
 result={}; conflicts=set(); root=SERVICE/str(day)/'automatic184'
 for path in root.glob('results-*/settlement-receipt.committed.json'):
  try:
   mark=C.sealed(C.read(path),'commit_sha'); src=Path(mark['source_path'])
   assert mark['status']=='COMMITTED' and C.file_sha(src)==mark['source_file_sha']
   s=C.sealed(C.read(src),'receipt_sha');assert s['race_id']==mark['race_id'] and s['day']==str(day)
   assert all(C.digest(r)==h for r,h in zip(s['official_receipts'],s['official_receipt_shas'],strict=True))
   rr=[x for x in s['official_receipts'] if x['kind']=='results' and x['source']=='jra_official' and x['block_state']=='published'];assert len(rr)==1
   wins=[x['horse_id'] for x in rr[0]['rows'] if x['values'].get('finish_order')==1 and x['values'].get('result_status')=='finished'];assert len(wins)==1
   active=[x['horse_id'] for x in rr[0]['rows'] if x['values'].get('result_status') in {'finished','stopped'}]
   assert len(active)==len(set(active)) and wins[0] in active
   race=s['race_id'];post=time(rr[0]['race_header']['post_time']);assert time(rr[0]['observed_at'])>=post
   outcome=(wins[0],frozenset(active),post)
   if race in result and result[race]!=outcome:conflicts.add(race)
   result[race]=outcome
  except (KeyError,ValueError,TypeError,AssertionError,OSError):continue
 for rid in conflicts: result.pop(rid,None)
 return result

def input_for(day,cfg):
 source=ROOT/'artifacts/jrdb-morning184/runs'/str(day)/'morning/collector/entry-manifest.json'
 entry=cfg['entry_receipts'][str(day)]
 cutoff=dt.datetime.combine(day,dt.time(10),JST)
 features,proof=B.build(day,cutoff,source,entry)
 return features,proof,entry

def validated(path,day,offset,entry,ready):
 root=path.parent; rec=C.sealed(C.read(path),'receipt_sha');marker=C.sealed(C.read(root/'compute-receipt.committed.json'),'commit_sha')
 assert marker['status']=='COMMITTED' and marker['receipt_sha']==rec['receipt_sha'] and marker['receipt_file_sha']==C.file_sha(path) and marker['race_id']==rec['race_id'] and marker['run_id']==rec['run_id']
 assert rec['entry_receipt_sha']==entry['semantic_sha']
 snap=root/'official-win-place-odds.json';quote=C.sealed(C.read(snap),'quote_sha');qref=rec['official_win_place_snapshot']
 assert qref['status']=='CAPTURED' and qref['file_sha']==C.file_sha(snap) and qref['quote_sha']==quote['quote_sha'] and qref['path']==str(snap.resolve())
 assert quote['source']=='jra_official' and quote['kind']=='win_place_odds' and quote['nominal_offset_minutes']==offset and quote['race_id']==rec['race_id'] and quote['race_date']==str(day) and quote['win_odds_receipt_sha'] in rec['official_receipt_shas']
 observed,official,available,computed,committed,post=map(time,[quote['observed_at'],quote['official_at'],qref['available_at'],rec['computed_at'],marker['committed_at'],quote['scheduled_post_at']])
 assert time(ready)<=observed and official<=observed<=available<=computed<=committed<post
 assert time(rec['projection_audit']['post_times'][rec['race_id']])==post
 rows=rec['predictions']; quote_rows=[r for r in quote['rows'] if r['values']['entry_status']=='started'];
 q={(r['horse_id'],r['horse_number']):r['values']['win_odds'] for r in quote_rows}
 assert len(q)==len(quote_rows)==len(rows) and len(q)>1
 assert all((r['horse_id'],r['horse_number']) in q and r['odds']==q[(r['horse_id'],r['horse_number'])] and 0<r['p_raw']<=1 for r in rows)
 p=pd.DataFrame(rows);assert not p.duplicated(KEYS).any() and p.race_id.eq(rec['race_id']).all() and p.race_date.eq(str(day)).all()
 return p,rec,observed,committed,post

def main():
 OUT.mkdir(parents=True,exist_ok=True,mode=0o700)
 s=C.read(ROOT/'config/jrdb-morning184-20261128.json');cfg=C.read(s['model_config_path'])
 annual=cfg['jrdb_sk_market_annual_winner'];annual_sha=C.read(annual['promotion_path'])['promotion_sha']
 stage41=C.sealed(C.read(A.C.ROOT/'artifacts/sk-10am-pedigree-41-conservative-20261128/manifest.json'),'manifest_sha')
 stage161=C.sealed(C.read(B.STAGE),'manifest_sha')
 per=[];rejected=Counter();seen={};counts=Counter()
 for daystr in sorted(cfg['entry_receipts']):
  try:day=dt.date.fromisoformat(daystr);features,proof,entry=input_for(day,cfg);out=outcomes(day)
  except Exception as e:rejected[f'{daystr}:source_{type(e).__name__}']+=1;continue
  root=SERVICE/daystr/'automatic184'
  for path in sorted(root.glob('prediction-*/compute-receipt.json')):
   match=re.search(r'-(90|60|30|15|5)$',path.parent.name)
   if not match:continue
   slot=int(match.group(1));counts[(daystr,slot,'receipt_seen')]+=1
   try:
    p,rec,observed,committed,post=validated(path,day,slot,entry,proof['source']['ready_at']);rid=rec['race_id']
    if rid not in out: counts[(daystr,slot,'official_result_missing')]+=1;continue
    y,active,final_post=out[rid]
    if post!=final_post:counts[(daystr,slot,'scheduled_post_changed')]+=1;continue
    if set(p.horse_id)!=active:counts[(daystr,slot,'post_capture_field_changed')]+=1;continue
    q41,a41=A.apply(p[KEYS+['p_raw']],features,stage41)
    q161,a161=B.apply(q41,features,stage161)
    if a41['fallback_race_ids'] or a161['fallback_race_ids']:counts[(daystr,slot,'model_fallback')]+=1;continue
    lag=(post-committed).total_seconds()/60
    # Distinguish receipts more than 3 minutes after nominal target.
    state='on_time' if slot-3<=lag<=slot+1 else 'early' if lag>slot+1 else 'delayed'
    confpath=Path(rec['model_config_snapshot_path']);assert C.file_sha(confpath)==rec['model_config_file_sha']; snapshot=C.read(confpath)
    same_core=all(snapshot.get(k)==cfg.get(k) for k in ('jrdb112_adoption','jrdb_sk_adoption','sk_time_blend_policy','jrdb_sk_market_adoption','jrdb_sk_market_calibration'))
    head=rec['prediction_audit'].get('head');actual_annual=rec['prediction_audit'].get('sk_blend',{}).get('annual_winner_promotion_sha')
    current=same_core and ((slot==90 and head=='winSK204' and actual_annual==annual_sha) or (slot!=90 and head=='winSK'))
    model_group='current' if current else 'earlier_or_different'
    row={'day':daystr,'race_id':rid,'slot':slot,'timing':state,'model_group':model_group,'annual_promotion_sha':actual_annual,'observed_lead_minutes':(post-observed).total_seconds()/60,'committed_lead_minutes':lag,
      'observed_at':observed.isoformat(),'committed_at':committed.isoformat(),'winner_id':y,'receipt':str(path),'baseline_head':rec['prediction_audit'].get('head'),
      'horses':len(p),'supported_41':a41['feature_nonmissing'],'supported_161':a161['feature_nonmissing'],
      'horse_ids':p.horse_id.tolist(),'baseline':p.p_raw.to_list(),'41':q41.p_raw.to_list(),'41_161':q161.p_raw.to_list()}
    key=(daystr,rid,slot)
    if key not in seen or committed<time(seen[key]['committed_at']):seen[key]=row
    counts[(daystr,slot,'valid_result_receipts')]+=1
   except FileNotFoundError:counts[(daystr,slot,'missing_snapshot_or_commit')]+=1
   except Exception as e: counts[(daystr,slot,'invalid_or_unmatched_'+type(e).__name__)]+=1
  print(daystr,'results',len(out),'valid_unique',sum(k[0]==daystr for k in seen),flush=True)
 per=sorted(seen.values(),key=lambda x:(x['day'],x['slot'],x['race_id']))
 def aggregate(rows):
  if not rows:return None
  frame=pd.DataFrame([{'race_id':v['race_id'],'won':h==v['winner_id']} for v in rows for h in v['horse_ids']]);assert frame.won.sum()==len(rows)
  out={}
  for arm in ('baseline','41','41_161'):
   values=np.array([p for v in rows for p in v[arm]],float);out[arm]=M.metrics(frame,values)
  return out
 summaries=[]
 for slot in SLOTS:
  for model in ('current','earlier_or_different'):
   for timing in ('on_time','delayed','early','all_prepost'):
    ss=[v for v in per if v['slot']==slot and v['model_group']==model and (timing=='all_prepost' or v['timing']==timing)]
    summaries.append({'slot':slot,'model_group':model,'timing':timing,'metrics':aggregate(ss),'days':sorted({v['day'] for v in ss}),
      'lead_range':None if not ss else [min(v['committed_lead_minutes'] for v in ss),max(v['committed_lead_minutes'] for v in ss)]})
 report={'status':'COMPLETE','source':'Sealed, matched pre-post JRA official price and committed production prediction, official committed results; compare final post time and active field',
  'timing_definition':'on_time: commit lead between nominal minus 3 min and nominal plus 1 min; other prepost separate; this is a diagnostic convention',
  'model_classification':'current only if parent112, SK promotion, market adoption, market calibration, time policy match current; 90 additionally requires current annual-winner promotion; other slots require winSK head',
  'limitations':['41 and 161 predictions are calculated retrospectively, not saved pre-post','2026 coefficients were selected after evaluating other dates and may incorporate future information relative to 2026 races','Same-date race count small; single cohort results insufficient for causal adoption', '2026-11-28 after 10am produces T90 and T60T30 but no preceding samples for those slots'],
  'counts':[{'day':d,'slot':s,'state':k,'count':v} for (d,s,k),v in sorted(counts.items())], 'rejected_sources':dict(rejected),'summary':summaries,'rows':per}
 C.write(OUT/'report.json',C.seal(report,'report_sha'),immutable=True)
 for v in summaries:
  if v['timing'] in ('on_time','all_prepost'):
   m=v['metrics'];print(v['slot'],v['model_group'],v['timing'],'races',m['baseline']['races'] if m else 0,'nll',[(k,round(m[k]['nll'],6)) for k in ('baseline','41','41_161')] if m else [],'lead',v['lead_range'],flush=True)
 print('rejected',dict(rejected),'report',OUT/'report.json',flush=True)

if __name__=='__main__':
 with C.lock(OUT/'run.lock'):main()
