"""Rebuild annual 41 input with the deployed 2026 identity safety policy.

Earlier-year 41 predictions are counterfactual year-specific OOF replays, not
historical evidence that the feature was deployed. Frozen 41 fold parameters
are kept; their fitting inputs used original features before safety masking.
"""
from __future__ import annotations
import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
from scripts import jrdb_pedigree_41_inference as I, jrdb_pedigree_41_staging as S
from scripts import jrdb_maternal_clock204 as M, jrdb_pedigree_300_contexts as R
C=S.C
OUT=C.ROOT/'artifacts/sk-10am-pedigree-41-annual-safety-20261128'


def run():
 OUT.mkdir(parents=True,exist_ok=True,mode=0o700)
 source=R.prior.register(R.prior.OUT)['sources']['annual_panel']
 config=M.registration()
 refs={'panel':source,'history':config['canonical_starts'],'clock':config['clock_labels'],
       'keys':S.reference(S.KEYS),'profile':S.reference(S.PROFILE),'trial':S.reference(S.TRIAL),
       'deployed_stage':S.reference(C.ROOT/'artifacts/sk-10am-pedigree-41-conservative-20261128/manifest.json'),
       'code':S.reference(Path(__file__).resolve())}
 trial=C.sealed(C.read(R.prior.winner.verified(refs['trial'])),'trial_sha')
 stage=C.sealed(C.read(R.prior.winner.verified(refs['deployed_stage'])),'manifest_sha')
 assert trial['round']==41 and stage['fold']==next(f for f in trial['folds'] if f['year']==2026)
 keys=pd.read_parquet(R.prior.winner.verified(refs['keys']))[['race_date','horse_id','sire']].sort_values(['horse_id','race_date'],kind='stable')
 assert not keys.duplicated(['race_date','horse_id']).any()
 panel=pd.read_parquet(R.prior.winner.verified(refs['panel']),columns=I.KEYS+['year','horse_number','current','won'])
 original=pd.read_parquet(R.prior.winner.verified(refs['profile']),columns=I.KEYS+['pp_sire_clock_turf_long'])
 panel=panel.merge(original,on=I.KEYS,how='left',validate='one_to_one',sort=False,indicator=True)
 assert panel['_merge'].eq('both').all();panel=panel.drop(columns='_merge').merge(keys,on=['race_date','horse_id'],how='left',validate='many_to_one',sort=False)
 panel=panel.sort_values(['race_date','race_id','horse_number'],kind='stable').reset_index(drop=True)
 history=pd.read_parquet(R.prior.winner.verified(refs['history']),columns=I.KEYS+['track_type','distance'])
 history=history.loc[history.track_type.eq('芝')&history.distance.gt(2200)&history.distance.le(5000)]
 clock=pd.read_parquet(R.prior.winner.verified(refs['clock']),columns=I.KEYS+['clock_target','reference_last_day'])
 assert clock.reference_last_day.str[:4].lt(clock.race_date.str[:4]).all()
 history=history.merge(clock,on=I.KEYS,how='inner',validate='one_to_one').merge(keys,on=['race_date','horse_id'],how='left',validate='many_to_one').dropna(subset=['sire','clock_target'])
 chunks=[]; years={}; fits={fold['year']:fold for fold in trial['folds']}
 for year,group in panel.groupby('year',sort=True):
  stamp=f'{year}-01-01'; prior_keys=keys.loc[keys.race_date.lt(stamp)]
  n=prior_keys.groupby('horse_id',sort=False).sire.nunique(); ambiguous=set(n[n.gt(1)].index)
  prior_identity=prior_keys.drop_duplicates('horse_id',keep='last')[['horse_id','sire']].rename(columns={'sire':'prior_sire'})
  prior_identity['ambiguous']=prior_identity.horse_id.isin(ambiguous)
  past=history.loc[history.race_date.lt(stamp)]; split_counts=past.groupby('horse_id',sort=False).sire.nunique(); split=set(split_counts[split_counts.gt(1)].index)
  past=past.loc[~past.horse_id.isin(split)]
  individuals=past.groupby(['sire','horse_id'],sort=False).clock_target.mean().rename('value').reset_index()
  totals=individuals.groupby('sire',sort=False).value.agg(['sum','count']).reset_index()
  if year==2026:
   live=pd.read_parquet(R.prior.winner.verified(stage['horse_contributions'])); assert set(zip(individuals.sire,individuals.horse_id))==set(zip(live.sire,live.horse_id))
   assert split==set(stage['exclusions']['excluded_ids'])
  current=group.merge(prior_identity,on='horse_id',how='left',validate='many_to_one',sort=False)
  withheld=current.prior_sire.notna() & (current.ambiguous.fillna(False).astype(bool) | (current.sire.notna() & current.sire.ne(current.prior_sire)))
  current.loc[withheld,'sire']=None
  safe=S.values(current,totals,individuals); orig=current.pp_sire_clock_turf_long.to_numpy(float)
  changed=~np.isclose(safe,orig,rtol=1e-6,atol=1e-7,equal_nan=True)
  numeric=np.isfinite(safe)&np.isfinite(orig)
  result=current[I.KEYS+['year','horse_number','current','won']].copy()
  result['original_41_feature']=orig;result['safe_41_feature']=safe;result['identity_withheld']=withheld.to_numpy()
  result['feature_changed']=changed;result['deployed41_oof']=np.nan
  if year in fits:
   frame=result[I.KEYS].assign(p_raw=result.current.to_numpy(float)); data=result[I.KEYS].assign(candidate_sire_turf_long=safe)
   adjusted,audit=I.apply(frame,data,{'fold':fits[year]});result['deployed41_oof']=adjusted.p_raw.to_numpy(float)
   assert not audit['fallback_race_ids']
  years[str(year)]={'rows':len(result),'races':int(result.race_id.nunique()),'identity_withheld':int(withheld.sum()),
    'feature_changed':int(changed.sum()),'feature_changed_nullness':int((np.isfinite(safe)!=np.isfinite(orig)).sum()),
    'feature_numeric_max_abs_diff':float(np.max(np.abs(safe[numeric]-orig[numeric]))) if numeric.any() else 0.,
    'excluded_split_offspring':len(split),'oof_available':year in fits}
  assert years[str(year)]['feature_changed']==years[str(year)]['feature_changed_nullness'] and years[str(year)]['feature_numeric_max_abs_diff']==0
  print(year,years[str(year)],flush=True); chunks.append(result)
 allrows=pd.concat(chunks,ignore_index=True);assert len(allrows)==239004 and allrows.race_id.nunique()==17487
 out=OUT/'annual-safety-features.parquet'; changed_path=OUT/'identity-changed-rows.parquet'
 if out.exists() or changed_path.exists() or (OUT/'audit.json').exists(): raise FileExistsError('Output already exists')
 allrows.to_parquet(out,index=False);allrows.loc[allrows.feature_changed].to_parquet(changed_path,index=False)
 C.write(OUT/'audit.json',C.seal({'status':'VERIFIED','created_at':dt.datetime.now(dt.UTC).isoformat(),'sources':refs,
  'annual_safety_features':S.reference(out),'changed_rows':S.reference(changed_path),'years':years,
  'feature_difference':'Every changed feature is masked to missing; no changed finite values.',
  'limitations':['Frozen prior-year 41 coefficients were trained on original profiles, not refit with these safety masks.',
   '2021-2025 folds are counterfactual annual replays, not a historical record of a deployed feature.',
   '2019-2020 41 OOF coefficients unavailable; deployed41_oof is null.',
   '2024-2026 previously used for candidate selection; not untouched holdout.']},'audit_sha'),immutable=True)
 print('report',OUT/'audit.json',flush=True)

if __name__=='__main__':
 with C.lock(OUT/'rebuild.lock'):run()
