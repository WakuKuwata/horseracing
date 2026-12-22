"""Stage 2026 round-161 sire turf long/sprint statistics; never activate production."""
from __future__ import annotations
import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
from scripts import jrdb_pedigree_41_candidate_input as source, jrdb_pedigree_41_staging as base

C=base.C
ROOT=C.ROOT
OUT=ROOT/'artifacts/sk-10am-pedigree-161-stage-20261128'
REPORT=ROOT/'artifacts/sk-10am-pedigree-after41-161-independent-safe-20261128/report.json'
STAGE41=ROOT/'artifacts/sk-10am-pedigree-41-conservative-20261128/manifest.json'


def stage():
 OUT.mkdir(parents=True,exist_ok=True,mode=0o700)
 report=C.sealed(C.read(REPORT),'report_sha'); stage41=C.sealed(C.read(STAGE41),'manifest_sha')
 C.require(report['status']=='COMPLETE' and report['hypothesis']['round']==161, 'PEDIGREE161_RESEARCH_INVALID')
 refs={**report['sources'],'independent_report':base.reference(REPORT),'stage41':base.reference(STAGE41),'implementation':base.reference(Path(__file__).resolve())}
 for r in refs.values():base.E.prior.winner.verified(r)
 keys=pd.read_parquet(base.E.prior.winner.verified(refs['keys']))[['race_date','horse_id','sire']].sort_values(['horse_id','race_date'],kind='stable')
 C.require(not keys.duplicated(['race_date','horse_id']).any(), 'PEDIGREE161_DUPLICATE_KEYS')
 past_keys=keys.loc[keys.race_date.lt('2026-01-01')]
 n=past_keys.groupby('horse_id').sire.nunique();ambiguous=set(n[n.gt(1)].index)
 latest=past_keys.drop_duplicates('horse_id',keep='last')[['horse_id','sire']].rename(columns={'sire':'prior_sire'})
 latest['ambiguous']=latest.horse_id.isin(ambiguous)
 base_id=pd.read_parquet(base.E.prior.winner.verified(stage41['prior_identities']))
 merged=latest.merge(base_id,on='horse_id',validate='one_to_one',indicator=True,suffixes=('_new','_base'))
 assert merged._merge.eq('both').all() and len(merged)==len(base_id)
 assert (merged.prior_sire_new.eq(merged.prior_sire_base) & merged.ambiguous_new.eq(merged.ambiguous_base)).all()
 hist=pd.read_parquet(base.E.prior.winner.verified(refs['history']),columns=base.E.KEYS+['track_type','distance'])
 hist=hist.loc[hist.race_date.lt('2026-01-01') & hist.track_type.eq('芝') & ((hist.distance.gt(2200)&hist.distance.le(5000))|(hist.distance.gt(0)&hist.distance.le(1400)))]
 clock=pd.read_parquet(base.E.prior.winner.verified(refs['clock']),columns=base.E.KEYS+['clock_target','reference_last_day'])
 assert clock.reference_last_day.str[:4].lt(clock.race_date.str[:4]).all()
 hist=hist.merge(clock,on=base.E.KEYS,validate='one_to_one').merge(keys,on=['race_date','horse_id'],how='left',validate='many_to_one')
 hist=hist.dropna(subset=['sire','clock_target']);excluded=hist.horse_id.isin(ambiguous)
 excluded_horses=int(hist.loc[excluded,'horse_id'].nunique());hist=hist.loc[~excluded]
 assert hist.empty or hist.race_date.max()<'2026-01-01'
 saved={};sets={}
 for band,mask in [('long',hist.distance.gt(2200)),('sprint',hist.distance.le(1400))]:
  individuals=hist.loc[mask].groupby(['sire','horse_id']).clock_target.mean().rename('value').reset_index()
  totals=individuals.groupby('sire').value.agg(['sum','count']).reset_index()
  assert not individuals.duplicated(['sire','horse_id']).any() and not totals.sire.duplicated().any()
  tp=OUT/f'{band}-sire-totals.parquet';ip=OUT/f'{band}-horse-contributions.parquet'
  if tp.exists() or ip.exists():raise FileExistsError('stage output exists')
  totals.to_parquet(tp,index=False);individuals.to_parquet(ip,index=False)
  saved[band]={'sire_totals':base.reference(tp),'horse_contributions':base.reference(ip),'sires':len(totals),'horse_sire_pairs':len(individuals)}
  sets[band]=(totals,individuals)
 safe=pd.read_parquet(base.E.prior.winner.verified(report['features']),filters=[('year','==',2026)],columns=base.E.KEYS+['safe_sire_long','safe_sire_sprint','safe_161_contrast'])
 selected=safe.merge(keys,on=['race_date','horse_id'],how='left',validate='many_to_one',sort=False).merge(latest,on='horse_id',how='left',validate='many_to_one',sort=False)
 blocked=selected.prior_sire.notna() & (selected.ambiguous.fillna(False).astype(bool)|(selected.sire.notna() & selected.sire.ne(selected.prior_sire)))
 selected.loc[blocked,'sire']=None
 rebuilt={band:base.values(selected,*sets[band]) for band in ('long','sprint')}
 target=rebuilt['long']-rebuilt['sprint']
 for name,actual in [('safe_sire_long',rebuilt['long']),('safe_sire_sprint',rebuilt['sprint']),('safe_161_contrast',target)]:
  expected=selected[name].to_numpy(float)
  assert np.allclose(actual,expected,rtol=0,atol=1e-7,equal_nan=True),name
 assert len(selected)==25603 and not blocked.any()
 settings=C.read(ROOT/'config/jrdb-morning184-20261128.json');conf=C.read(settings['model_config_path']);day=dt.date(2026,11,28)
 ukc=ROOT/'artifacts/jrdb-morning184/runs/2026-11-28/morning/collector/entry-manifest.json'
 cutoff=dt.datetime.combine(day,dt.time(10),dt.timezone(dt.timedelta(hours=9)))
 field,proof=source.build(day,cutoff,ukc,conf['entry_receipts'][day.isoformat()],stage_path=STAGE41)
 field['sire_long']=base.values(field,*sets['long']);field['sire_sprint']=base.values(field,*sets['sprint'])
 field['sire_contrast']=field.sire_long-field.sire_sprint
 C.require(len(field)==338 and int(field.sire.notna().sum())==338, 'PEDIGREE161_CANARY_FIELD_INVALID')
 canary=OUT/'canary-2026-11-28.parquet'
 if canary.exists():raise FileExistsError('canary exists')
 field.to_parquet(canary,index=False)
 fold=next(x for x in report['folds'] if x['year']==2026)
 assert fold['training_last']<'2026-01-01' and fold['evaluation_supported']==int(np.isfinite(target).sum())
 result={'status':'STAGED_NOT_ACTIVATED','created_at':dt.datetime.now(dt.UTC).isoformat(),'year':2026,'sources':refs,
  'bands':saved,'prior_identities':stage41['prior_identities'],'fold':fold,'ambiguous_offspring_excluded':excluded_horses,
  'historical_last_date':hist.race_date.max(),'historical_replay':{'rows':len(selected),'long_mismatches':0,'sprint_mismatches':0,'contrast_mismatches':0},
  'canary':{'rows':len(field),'long_known':int(field.sire_long.notna().sum()),'sprint_known':int(field.sire_sprint.notna().sum()),
            'contrast_known':int(field.sire_contrast.notna().sum()),'source':proof,'features':base.reference(canary)},
  'limitations':['UKC historical timing is not fully documented; sire ambiguity withheld',
   '2024-2026 reused in prior model selection','Time-stamped November 28 UKC canary is not an actual 10am prediction',
   '2027 requires new annual feature statistics and calibrated model'],'production_changes':0}
 C.write(OUT/'manifest.json',C.seal(result,'manifest_sha'),immutable=True)
 print('stage',saved,'excluded',excluded_horses,'replay',len(selected),'canary contrasts',int(field.sire_contrast.notna().sum()),flush=True)

if __name__=='__main__':
 with C.lock(OUT/'stage.lock'):stage()
