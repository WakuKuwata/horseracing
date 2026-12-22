"""Verify and activate the 2026 round-41 pedigree correction."""
import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
from scripts import jrdb_10am_purchase_live as live, jrdb_pedigree_41_candidate_input as inputs
from scripts import jrdb_pedigree_41_inference as inference, jrdb_pedigree_41_staging as staging
from scripts import jrdb_dam_phenotype_features as dam, jrdb_maternal_clock_features as maternal
from scripts import jrdb_10am_winner_lifecycle as lifecycle
C=live.C
ROOT=C.ROOT
OUT=ROOT/'artifacts/sk-10am-pedigree-41-conservative-20261128'
STAGE=OUT/'manifest.json'
EVIDENCE={
 'parent':ROOT/'artifacts/sk-10am-pedigree-41-parent-audit-20261128/report.json',
 'alias':ROOT/'artifacts/sk-10am-pedigree-41-parent-audit-20261128/alias-sensitivity.json',
 'temporal':ROOT/'artifacts/sk-10am-pedigree-41-temporal-independent-20261128/audit.json',
 'replay':ROOT/'artifacts/sk-10am-pedigree-41-independent-replay-20261128/report.json',
 'conservative_code':ROOT/'scripts/jrdb_pedigree_41_conservative_stage.py',
}

def prepare():
 stage=C.sealed(C.read(STAGE),'manifest_sha')
 parent=C.sealed(C.read(EVIDENCE['parent']),'report_sha'); alias=C.sealed(C.read(EVIDENCE['alias']),'report_sha')
 temporal=C.sealed(C.read(EVIDENCE['temporal']),'audit_sha'); replay=C.sealed(C.read(EVIDENCE['replay']),'report_sha')
 C.require(parent['status']=='AUDITED' and parent['evaluation_2021_2026']['different_from_previous']==2
           and alias['status']=='AUDITED' and alias['changed_evaluation_rows']==alias['changed_canary_rows']==0
           and stage['alias_sensitivity']==live.ref(EVIDENCE['alias'])
           and temporal['status']=='VERIFIED_TEMPORAL_AND_AGGREGATION'
           and temporal['clock_reference_current_or_future_year']==0 and replay['status']=='REPLAYED', 'PEDIGREE41_AUDIT_NOT_PASSED')
 known=pd.read_parquet(live.verify(stage['pins']['keys']))[['race_date','horse_id','sire']]
 profile=pd.read_parquet(live.verify(stage['pins']['profile']),columns=['race_date','horse_id','pp_sire_clock_turf_long'],filters=[('race_date','>=','2026-01-01')])
 check=profile.merge(known,on=['race_date','horse_id'],how='left',validate='many_to_one').merge(pd.read_parquet(live.verify(stage['prior_identities'])),on='horse_id',how='left',validate='many_to_one')
 invalid=check.prior_sire.notna() & (check.ambiguous.fillna(False).astype(bool) | (check.sire.notna() & check.sire.ne(check.prior_sire)))
 C.require(len(check)==25603 and not invalid.any(), 'PEDIGREE41_PREVIOUS_IDENTITY_REPLAY_CHANGED')
 evidence={name:live.ref(path) for name,path in EVIDENCE.items()}
 audit=C.seal({'status':'VERIFIED','stage_sha':stage['manifest_sha'],
   'checks':{'parent_identity':'VERIFIED','temporal':'VERIFIED','replay':'VERIFIED'},'evidence':evidence,
   'identity_2026_evaluation_rows':len(check),'identity_2026_conflicts':int(invalid.sum()),
   'historical_ukc_earliest_availability_proven':False,
   'limitations':['Historical UKC acquisition time unproven; stable parentage and corrections checked across dated records',
     'Parent name plus birth year is not an authoritative identifier; ambiguous prior identities are withheld',
     'Evaluation years previously explored; improvement is not an untouched-holdout estimate'],
   'created_at':dt.datetime.now(dt.UTC).isoformat()},'audit_sha')
 audit_path=OUT/'adoption-audit.json'
 if audit_path.exists():
  old=C.sealed(C.read(audit_path),'audit_sha'); assert all(old[k]==audit[k] for k in ('status','stage_sha','checks','evidence')); audit=old
 else:C.write(audit_path,audit,immutable=True)
 descriptor={'year':2026,'stage':live.ref(STAGE),'adoption_audit':live.ref(audit_path),
  'candidate_input':live.ref(Path(inputs.__file__)),'inference':live.ref(Path(inference.__file__)),
  'staging':live.ref(Path(staging.__file__)),'identity_dependencies':[live.ref(Path(dam.__file__)),live.ref(Path(maternal.__file__))]}
 # Replay the actual release hook with previously saved pre-post 90m predictions.
 settings,config,policy=C.load_settings(live.SETTINGS); day=dt.date(2026,11,28); now=dt.datetime(2026,11,28,10,tzinfo=live.JST)
 folder=ROOT/'artifacts/source-exclusive180/service/2026-11-28/automatic184'; results=[]
 for path in sorted(folder.glob('prediction-*-90/compute-receipt.json')):
  receipt=C.sealed(C.read(path),'receipt_sha')
  if receipt['prediction_audit'].get('head')!='winSK204':continue
  frame=pd.DataFrame(receipt['predictions'])[['race_id','horse_id','race_date','p_raw']]
  updated,proof=live.adjusted_pedigree_prediction({'pedigree41':descriptor},frame,{'winner_adjustment':{'status':'PROCESSED'}},{'config':config},day,now)
  if proof['pedigree41']['status']!='PROCESSED': raise RuntimeError(str(proof))
  assert np.isclose(frame.p_raw.sum(),updated.p_raw.sum(),atol=1e-12,rtol=0)
  results.append({'race_id':receipt['race_id'],'starters':len(frame),'feature_nonmissing':proof['pedigree41']['feature_nonmissing'],
    'baseline_sha':proof['pedigree41']['baseline_prediction_sha'],'adjusted_sha':proof['pedigree41']['adjusted_prediction_sha'],
    'identity_conflicts':proof['pedigree41']['source']['historical_identity_conflicts']})
 C.require(len(results)>0,'PEDIGREE41_RELEASE_CANARY_MISSING')
 canary={'status':'VERIFIED','adoption_audit':live.ref(audit_path),'races':results,
   'limitation':'Saved 90-minute predictions, retrospectively replayed through 10am adjustment hook; not actual 10am prediction or new accuracy test.'}
 path=OUT/'release-hook-canary.json'
 if path.exists():
  old=C.sealed(C.read(path),'canary_sha');assert old==C.seal(canary,'canary_sha')
 else:C.write(path,C.seal(canary,'canary_sha'),immutable=True)
 print('prepared',len(results),'real race canaries,',sum(x['starters'] for x in results),'horses',flush=True)
 return descriptor

def activate(descriptor):
 old=C.sealed(C.read(live.RELEASE),'release_sha'); root=live.RELEASE.parent/'revisions'/old['release_sha']
 assert C.read(root/'release.json')==old and C.file_sha(root/'jrdb_10am_purchase_live.py')==old['implementation']['sha256']
 assert 'pedigree41' not in old
 body={k:v for k,v in old.items() if k!='release_sha'}
 body.update(implementation=live.ref(Path(live.__file__).resolve()),previous_release=live.ref(root/'release.json'),
             previous_implementation=live.ref(root/'jrdb_10am_purchase_live.py'),pedigree41=descriptor)
 new=C.seal(body,'release_sha'); C.write(live.RELEASE,new)
 try:
  active=live.load_release(); assert active['pedigree41']==descriptor
  assert live.run(clock=lambda:dt.datetime(2026,11,29,0,57,tzinfo=dt.UTC))['next_meeting']=='2026-11-29'
 except BaseException:
  C.write(live.RELEASE,old); raise
 print('ACTIVE',new['release_sha'],flush=True)

if __name__=='__main__':
 with C.lock(OUT/'adoption.lock'):
  descriptor=prepare()
  activate(descriptor)
