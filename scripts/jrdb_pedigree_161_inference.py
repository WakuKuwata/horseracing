"""Production-candidate 161 inference and offline replay; does not activate it."""
from __future__ import annotations
import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
from horseracing_training.source_exclusive180.production import native_frame_sha
from scripts import jrdb_pedigree_41_candidate_input as ukc, jrdb_pedigree_41_staging as base
from scripts import jrdb_pedigree_41_inference as model41

C=base.C
ROOT=C.ROOT
OUT=ROOT/'artifacts/sk-10am-pedigree-161-inference-replay-20261128-v2'
STAGE=ROOT/'artifacts/sk-10am-pedigree-161-stage-20261128/manifest.json'
STAGE41=ROOT/'artifacts/sk-10am-pedigree-41-conservative-20261128/manifest.json'
REPORT=ROOT/'artifacts/sk-10am-pedigree-after41-161-independent-safe-20261128/report.json'
KEYS=['race_id','horse_id','race_date']
FEATURE='safe_161_contrast'


def build(day,cutoff,morning_path,entry_ref,stage_path=STAGE,stage41_path=STAGE41):
 """Verify time-stamped morning UKC and construct long-minus-sprint input."""
 stage=C.sealed(C.read(stage_path),'manifest_sha')
 C.require(stage['status']=='STAGED_NOT_ACTIVATED' and stage['year']==day.year==2026,'PEDIGREE161_STAGE_INVALID')
 C.require(stage['sources']['stage41']==base.reference(stage41_path),'PEDIGREE161_BASE_STAGE_DIFFERS')
 field,proof=ukc.build(day,cutoff,morning_path,entry_ref,stage_path=stage41_path)
 for band in ('long','sprint'):
  refs=stage['bands'][band]
  totals=pd.read_parquet(base.E.prior.winner.verified(refs['sire_totals']))
  own=pd.read_parquet(base.E.prior.winner.verified(refs['horse_contributions']))
  field[f'safe_sire_{band}']=base.values(field,totals,own)
 field[FEATURE]=np.subtract(field.safe_sire_long.to_numpy(np.float32),field.safe_sire_sprint.to_numpy(np.float32))
 return field,{'status':'PREPOST_UKC_VERIFIED','stage_sha':stage['manifest_sha'],'source':proof,
               'long_known':int(field.safe_sire_long.notna().sum()),'sprint_known':int(field.safe_sire_sprint.notna().sum()),
               'contrast_known':int(field[FEATURE].notna().sum())}


def apply(frame,feature_frame,manifest):
 """Apply trained 161 log-tilt to the actual 41 probability, preserve race mass."""
 C.require(len(frame)>=2 and not frame.duplicated(KEYS).any() and not feature_frame.duplicated(KEYS).any(),'PEDIGREE161_FIELD_INVALID')
 f=frame.reset_index(drop=True)
 joined=f[KEYS].merge(feature_frame[KEYS+[FEATURE]],on=KEYS,how='left',validate='one_to_one',sort=False,indicator=True)
 C.require(joined['_merge'].eq('both').all() and joined[KEYS].equals(f[KEYS]),'PEDIGREE161_FIELD_UNMATCHED')
 fold=manifest['fold']; score=f.p_raw.to_numpy(float); value=joined[FEATURE].to_numpy(float)
 C.require(f.race_date.astype(str).str[:4].eq(str(fold['year'])).all()
           and np.isfinite([fold['mean'],fold['scale'],fold['coefficient']]).all() and fold['scale']>0
           and np.isfinite(score).all() and (score>0).all() and (score<=1).all() and not np.isinf(value).any(),'PEDIGREE161_INPUT_INVALID')
 valid=np.isfinite(value); z=np.zeros(len(f));z[valid]=np.clip((value[valid]-fold['mean'])/fold['scale'],-4,4)
 race=f.race_id.factorize(sort=False)[0];mass=np.bincount(race,weights=score)[race]
 raw=score*np.exp(np.clip(fold['coefficient']*z,-20,20)); output=mass*raw/np.bincount(race,weights=raw)[race]
 C.require(np.isfinite(output).all() and (output>0).all(),'PEDIGREE161_OUTPUT_INVALID')
 fallback=np.isin(race,race[output>1]);output=np.where(fallback,score,output)
 C.require(np.allclose(np.bincount(race,weights=output)[race],mass,rtol=0,atol=1e-12),'PEDIGREE161_MASS_CHANGED')
 result=f.assign(p_raw=output)
 return result,{'status':'PROCESSED','round':161,'mean':fold['mean'],'scale':fold['scale'],'coefficient':fold['coefficient'],
                'feature_nonmissing':int(valid.sum()),'baseline_prediction_sha':native_frame_sha(f),
                'adjusted_prediction_sha':native_frame_sha(result),'fallback_race_ids':sorted(f.loc[fallback,'race_id'].unique().tolist())}


def replay():
 OUT.mkdir(parents=True,exist_ok=True,mode=0o700)
 stage=C.sealed(C.read(STAGE),'manifest_sha');stage41=C.sealed(C.read(STAGE41),'manifest_sha');report=C.sealed(C.read(REPORT),'report_sha')
 safe=pd.read_parquet(base.E.prior.winner.verified(report['features']))
 predictions=pd.read_parquet(base.E.prior.winner.verified(report['predictions']))
 folds=[]
 for fold in report['folds']:
  year=fold['year'];target=safe.loc[safe.year.eq(year)].sort_values(['race_date','race_id','horse_number'],kind='stable').reset_index(drop=True)
  frame=target[KEYS].assign(p_raw=target.deployed41_oof.to_numpy(float));feat=target[KEYS+[FEATURE]]
  output,audit=apply(frame,feat,{'fold':fold})
  expected=predictions.loc[predictions.year.eq(year)][KEYS+['safe161']]
  merged=output.merge(expected,on=KEYS,validate='one_to_one',how='left',sort=False,indicator=True)
  C.require(merged._merge.eq('both').all(),'PEDIGREE161_REPLAY_ROWS_MISSING')
  error=float(np.max(np.abs(merged.p_raw.to_numpy()-merged.safe161.to_numpy())))
  C.require(error<1e-12 and not audit['fallback_race_ids'],'PEDIGREE161_REPLAY_DIFFERS')
  folds.append({'year':year,'races':int(target.race_id.nunique()),'rows':len(target),'max_abs_error':error})
 settings=C.read(ROOT/'config/jrdb-morning184-20261128.json');config=C.read(settings['model_config_path']);day=dt.date(2026,11,28)
 cutoff=dt.datetime.combine(day,dt.time(10),dt.timezone(dt.timedelta(hours=9)))
 morning=ROOT/'artifacts/jrdb-morning184/runs/2026-11-28/morning/collector/entry-manifest.json'
 features,proof=build(day,cutoff,morning,config['entry_receipts'][day.isoformat()])
 folder=ROOT/'artifacts/source-exclusive180/service/2026-11-28/automatic184'; rows=[]
 for path in sorted(folder.glob('prediction-*-90/compute-receipt.json')):
  saved=C.sealed(C.read(path),'receipt_sha')
  if saved['prediction_audit'].get('head')!='winSK204':continue
  f=pd.DataFrame(saved['predictions'])[KEYS+['p_raw']];same=features.loc[features.race_id.eq(saved['race_id'])]
  if set(f.horse_id)!=set(same.horse_id):continue
  q41,a41=model41.apply(f,same,stage41);q161,a161=apply(q41,same,stage)
  C.require(not a41['fallback_race_ids'] and not a161['fallback_race_ids'] and abs(f.p_raw.sum()-q161.p_raw.sum())<1e-12,'PEDIGREE161_CANARY_FAILED')
  rows.append({'race_id':saved['race_id'],'horses':len(f),'contrast_known':a161['feature_nonmissing'],
               'source_receipt_sha':saved['receipt_sha'],'baseline41_sha':a161['baseline_prediction_sha'],'candidate_sha':a161['adjusted_prediction_sha']})
 C.require(len(rows)>0,'PEDIGREE161_CANARY_MISSING')
 out={'status':'VERIFIED','stage':base.reference(STAGE),'code':base.reference(Path(__file__).resolve()),'independent_report':base.reference(REPORT),
      'folds':folds,'ukc_proof':proof,'prepost_90m_replay':rows,
      'limitations':['Calibration is not included; caller must verify trained annual calibration separately.',
       'Saved 90m predictions replayed offline; not actual 10am forecasts or new accuracy evidence.',
       '2024-2026 reused previously for candidate selection.'],'production_changes':0}
 C.write(OUT/'report.json',C.seal(out,'replay_sha'),immutable=True)
 print('folds',folds,'canary_races',len(rows),'horses',sum(r['horses'] for r in rows),'contrast_known',sum(r['contrast_known'] for r in rows),flush=True)

if __name__=='__main__':
 with C.lock(OUT/'replay.lock'):replay()
