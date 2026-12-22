"""Verify and activate 2026 safe round-161 on top of production 41; no extra calibration."""
import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
from scripts import jrdb_10am_purchase_live as live, jrdb_10am_winner_lifecycle as lifecycle
from scripts import jrdb_pedigree_161_inference as inference
C=live.C
ROOT=C.ROOT
OUT=ROOT/'artifacts/sk-10am-pedigree-161-stage-20261128'
STAGE=OUT/'manifest.json'
REPLAY=ROOT/'artifacts/sk-10am-pedigree-161-inference-replay-20261128-v2/report.json'
CALIB=ROOT/'artifacts/sk-10am-pedigree-161-calibration-20261128/report.json'

def prepare():
 old=live.load_release(); stage=C.sealed(C.read(STAGE),'manifest_sha'); replay=C.sealed(C.read(REPLAY),'replay_sha'); cal=C.sealed(C.read(CALIB),'report_sha')
 C.require('pedigree41' in old and 'pedigree161' not in old and stage['year']==2026
           and stage['sources']['stage41']==old['pedigree41']['stage'] and replay['stage']==live.ref(STAGE)
           and replay['code']==live.ref(Path(inference.__file__)) and replay['status']=='VERIFIED'
           and cal['overall']['candidate161']['nll'] < cal['overall']['current41']['nll']
           and cal['overall']['candidate161_calibrated']['nll'] > cal['overall']['candidate161']['nll'], 'PEDIGREE161_ADOPTION_PREP_FAILED')
 descriptor={'year':2026,'calibration':'none','stage':live.ref(STAGE),'replay':live.ref(REPLAY),
             'calibration_evidence':live.ref(CALIB),'inference':live.ref(Path(inference.__file__))}
 settings,config,_=C.load_settings(live.SETTINGS);day=dt.date(2026,11,28)
 cutoff=dt.datetime.combine(day,dt.time(10),live.JST);folder=ROOT/'artifacts/source-exclusive180/service/2026-11-28/automatic184'; rows=[]
 for path in sorted(folder.glob('prediction-*-90/compute-receipt.json')):
  receipt=C.sealed(C.read(path),'receipt_sha')
  if receipt['prediction_audit'].get('head')!='winSK204':continue
  f=pd.DataFrame(receipt['predictions'])[['race_id','horse_id','race_date','p_raw']]
  q41,a41=live.adjusted_pedigree_prediction(old,f,{'winner_adjustment':{'status':'PROCESSED'}},{'config':config},day,cutoff)
  if a41['pedigree41']['status']!='PROCESSED':raise RuntimeError(str(a41))
  release={**old,'pedigree161':descriptor}
  q161,a161=live.adjusted_pedigree161_prediction(release,q41,a41,{'config':config},day,cutoff)
  if a161['pedigree161']['status']!='PROCESSED':raise RuntimeError(str(a161))
  assert abs(f.p_raw.sum()-q161.p_raw.sum())<1e-12 and a161['pedigree161']['baseline_prediction_sha']==a41['pedigree41']['adjusted_prediction_sha']
  rows.append({'race_id':receipt['race_id'],'horses':len(f),'feature_nonmissing':a161['pedigree161']['feature_nonmissing'],
               'baseline41_sha':a161['pedigree161']['baseline_prediction_sha'],'candidate161_sha':a161['pedigree161']['adjusted_prediction_sha']})
 C.require(len(rows)>0,'PEDIGREE161_RELEASE_CANARY_MISSING')
 proof={'status':'VERIFIED','stage':descriptor['stage'],'replay':descriptor['replay'],'calibration_evidence':descriptor['calibration_evidence'],
        'production_hook_canaries':rows,'no_additional_calibration':True,
        'limitations':['21 saved 90-minute forecasts replayed offline, not actual 10am forecasts or fresh accuracy evidence.',
          '2024-2026 reused in earlier selection; 161 vs 41 95% CI spans zero.',
          '2022-2026 ECE worsens, though 2023-2026 ECE improves.']}
 path=OUT/'adoption-canary.json'
 if path.exists():assert C.sealed(C.read(path),'canary_sha')==C.seal(proof,'canary_sha')
 else:C.write(path,C.seal(proof,'canary_sha'),immutable=True)
 print('canaries',len(rows),'races',sum(r['horses'] for r in rows),'horses',flush=True)
 return old,descriptor

def activate(old,descriptor):
 root=live.RELEASE.parent/'revisions'/old['release_sha']
 for item,name in ((live.ref(live.RELEASE),'release.json'),(old['implementation'],'jrdb_10am_purchase_live.py'),(old['annual_training_capture'],'jrdb_10am_training_capture.py')):
  lifecycle.preserve(item,root/name)
 assert C.read(root/'release.json')==old
 body={k:v for k,v in old.items() if k!='release_sha'}
 body.update(previous_release=live.ref(root/'release.json'),previous_implementation=live.ref(root/'jrdb_10am_purchase_live.py'),pedigree161=descriptor)
 new=C.seal(body,'release_sha');C.write(live.RELEASE,new)
 try:
  active=live.load_release();assert active['pedigree161']==descriptor
  assert live.run(clock=lambda:dt.datetime(2026,11,29,0,57,tzinfo=dt.UTC))['next_meeting']=='2026-11-29'
 except BaseException:
  C.write(live.RELEASE,old);raise
 print('ACTIVE',new['release_sha'],flush=True)

if __name__=='__main__':
 with C.lock(OUT/'adoption.lock'):
  old,descriptor=prepare();activate(old,descriptor)
