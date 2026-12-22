"""Stage, but do not activate, 2026 sire turf-long statistics with replay evidence."""
from pathlib import Path
import datetime as dt
import numpy as np
import pandas as pd
from scripts import jrdb_pedigree_300_contexts as E, jrdb_maternal_clock204 as M
C=E.C
OUT=C.ROOT/'artifacts/sk-10am-pedigree-41-staging-20261128'
KEYS=C.ROOT/'artifacts/sk-10am-pedigree-patterns204-20261126/dated-sire-keys.parquet'
PROFILE=C.ROOT/'artifacts/sk-10am-pedigree-profile-retrain-20261126/features.parquet'
TRIAL=C.ROOT/'artifacts/sk-10am-pedigree-context-300-20261128/trials/041.json'

def reference(p):return E.prior.winner.ref(p)

def values(target, totals, individuals):
 cur=target[['sire','horse_id']].reset_index(drop=True)
 grp=cur.merge(totals,on='sire',how='left',validate='many_to_one',sort=False)
 own=cur.merge(individuals,on=['sire','horse_id'],how='left',validate='many_to_one',sort=False)
 count=grp['count'].fillna(0).to_numpy()-own['value'].notna().to_numpy()
 total=grp['sum'].fillna(0).to_numpy()-own['value'].fillna(0).to_numpy()
 assert (count>=0).all()
 return np.where(count>0,total/(count+10),np.nan).astype(np.float32)

def stage():
 OUT.mkdir(parents=True,exist_ok=True,mode=0o700)
 reg=M.registration(); pins={'keys':reference(KEYS),'profile':reference(PROFILE),'history':reg['canonical_starts'],'clock':reg['clock_labels'],'trial':reference(TRIAL),'implementation':reference(Path(__file__).resolve())}
 keys=pd.read_parquet(E.prior.winner.verified(pins['keys']))[['race_date','horse_id','sire']]
 assert not keys.duplicated(['race_date','horse_id']).any()
 h=pd.read_parquet(E.prior.winner.verified(pins['history']),columns=E.KEYS+['track_type','distance'])
 h=h.loc[h.race_date.lt('2026-01-01') & h.track_type.eq('芝') & h.distance.gt(2200) & h.distance.le(5000)]
 clock=pd.read_parquet(E.prior.winner.verified(pins['clock']),columns=E.KEYS+['clock_target','reference_last_day'])
 assert clock.reference_last_day.str[:4].lt(clock.race_date.str[:4]).all()
 h=h.merge(clock,on=E.KEYS,validate='one_to_one').merge(keys,on=['race_date','horse_id'],how='left',validate='many_to_one').dropna(subset=['sire','clock_target'])
 individuals=h.groupby(['sire','horse_id'],sort=False).clock_target.mean().rename('value').reset_index()
 totals=individuals.groupby('sire',sort=False).value.agg(['sum','count']).reset_index()
 assert not individuals.duplicated(['sire','horse_id']).any() and not totals.sire.duplicated().any()
 target=pd.read_parquet(E.prior.winner.verified(pins['profile']),columns=E.KEYS+['pp_sire_clock_turf_long'],filters=[('race_date','>=','2026-01-01')])
 target=target.merge(keys,on=['race_date','horse_id'],how='left',validate='many_to_one',sort=False)
 predicted=values(target,totals,individuals); saved=target.pp_sire_clock_turf_long.to_numpy()
 mismatch=~(np.isclose(predicted,saved,rtol=1e-6,atol=1e-7,equal_nan=True))
 assert not mismatch.any(), f'REPLAY_DIFFERS: {mismatch.sum()}'
 totals_path=OUT/'sire-totals.parquet'; individual_path=OUT/'horse-contributions.parquet'
 totals.to_parquet(totals_path,index=False); individuals.to_parquet(individual_path,index=False)
 trial=C.sealed(C.read(TRIAL),'trial_sha'); fold=next(v for v in trial['folds'] if v['year']==2026)
 assert fold['status']=='OK' and fold['train_last']<'2026-01-01'
 body={'status':'STAGED_NOT_ACTIVATED','created_at':dt.datetime.now(dt.UTC).isoformat(),'pins':pins,'sire_totals':reference(totals_path),'horse_contributions':reference(individual_path),'fold':fold,
       'historical_replay_rows':len(target),'historical_replay_nonmissing':int(np.isfinite(saved).sum()),'historical_replay_mismatch':int(mismatch.sum()),
       'last_historical_start':h.race_date.max(),'historical_ukc_earliest_availability_proven':False,
       'activation_blockers':['Historical UKC receipts do not prove availability by each forecast time','No time-stamped live UKC adapter and production service replay registered','Selected after repeated evaluation on 2024-2026'],
       'forecast_scope':'2026 10:00 only; preserve per-race incumbent probability mass'}
 C.write(OUT/'manifest.json',C.seal(body,'manifest_sha'),immutable=True)
 print('staged',len(totals),'sires',len(individuals),'horses','replayed',len(target),'mismatch',int(mismatch.sum()),flush=True)

if __name__=='__main__':
 with C.lock(OUT/'stage.lock'):stage()
