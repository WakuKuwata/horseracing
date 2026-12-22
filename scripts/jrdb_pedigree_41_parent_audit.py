"""Audit multi-date JRDB sire keys and their exposure in trial 41."""
from collections import Counter
from pathlib import Path
import datetime as dt
import pandas as pd
from scripts import jrdb_10am_anchored_search as A, jrdb_maternal_clock204 as M
C=A.C
OUT=C.ROOT/'artifacts/sk-10am-pedigree-41-parent-audit-20261128'
KEYS=C.ROOT/'artifacts/sk-10am-pedigree-patterns204-20261126/dated-sire-keys.parquet'
SOURCE=C.ROOT/'artifacts/sk-10am-pedigree-patterns204-20261126/sources.json'
FEATURE=C.ROOT/'artifacts/sk-10am-pedigree-profile-retrain-20261126/features.parquet'

def run():
 OUT.mkdir(parents=True,exist_ok=True,mode=0o700)
 source=C.sealed(C.read(SOURCE),'source_sha'); prior=A.register(A.OUT); reg=M.registration()
 refs={'keys':A.winner.ref(KEYS),'source_proof':A.winner.ref(SOURCE),'panel':prior['sources']['annual_panel'],'history':reg['canonical_starts'],'clock':reg['clock_labels'],'feature':A.winner.ref(FEATURE),'code':A.winner.ref(Path(__file__).resolve())}
 key=pd.read_parquet(KEYS).sort_values(['horse_id','race_date'],kind='stable').reset_index(drop=True)
 assert not key.duplicated(['horse_id','race_date']).any() and key.sire.notna().all()
 key['prior_sire']=key.groupby('horse_id',sort=False).sire.shift(1)
 key['prior_date']=key.groupby('horse_id',sort=False).race_date.shift(1)
 nkeys=key.groupby('horse_id').sire.nunique(); multi=nkeys[nkeys.gt(1)].index
 multi_h=key.loc[key.horse_id.isin(multi)].groupby('horse_id').agg(first=('race_date','min'),last=('race_date','max'),keys=('sire',lambda s: sorted(set(s))))
 multi_h['year_count']=multi_h['keys'].map(lambda v:len({s.rsplit('|',1)[-1] for s in v}))
 variants=key.loc[key.horse_id.isin(multi),['horse_id','sire']].drop_duplicates()
 unstable_sires=set(variants.sire)
 panel=pd.read_parquet(A.winner.verified(refs['panel']),columns=['race_id','horse_id','race_date','year'])
 scope=panel.loc[panel.year.between(2021,2026)].merge(key[['horse_id','race_date','sire','prior_sire','prior_date']],on=['horse_id','race_date'],how='left',validate='many_to_one')
 f=pd.read_parquet(FEATURE,columns=['race_id','horse_id','race_date','pp_sire_clock_turf_long'])
 scope=scope.merge(f,on=['race_id','horse_id','race_date'],how='left',validate='one_to_one')
 def stats(rows):
  prior=rows.prior_sire.notna(); known=rows.sire.notna(); supported=rows.pp_sire_clock_turf_long.notna(); mismatch=prior & known & rows.sire.ne(rows.prior_sire)
  return {'rows':len(rows),'races':rows.race_id.nunique(),'sire_known':int(known.sum()),'sire_missing':int((~known).sum()),
   'feature_present':int(supported.sum()),'prior_observation':int(prior.sum()),'same_as_previous':int((prior & known & ~mismatch).sum()),
   'different_from_previous':int(mismatch.sum()),'ever_multiple_sire_keys':int(rows.horse_id.isin(multi).sum()),
   'sire_used_in_any_changed_horse':int(rows.sire.isin(unstable_sires).sum())}
 h=pd.read_parquet(A.winner.verified(refs['history']),columns=['race_id','horse_id','race_date','track_type','distance'])
 h=h.loc[h.race_date.lt('2026-01-01') & h.track_type.eq('芝') & h.distance.gt(2200) & h.distance.le(5000)]
 clock=pd.read_parquet(A.winner.verified(refs['clock']),columns=['race_id','horse_id','race_date','clock_target'])
 h=h.merge(clock,on=['race_id','horse_id','race_date'],validate='one_to_one').merge(key[['race_date','horse_id','sire']],on=['race_date','horse_id'],how='left',validate='many_to_one')
 used=h.dropna(subset=['sire','clock_target']); unique=used[['horse_id','sire']].drop_duplicates()
 used_mult=unique.loc[unique.horse_id.isin(multi)]
 split=used_mult.groupby('horse_id').sire.nunique()
 byyear={str(year):stats(rows) for year,rows in scope.groupby('year')}
 mismatch=scope.loc[scope.prior_sire.notna() & scope.sire.notna() & scope.sire.ne(scope.prior_sire),['horse_id','race_date','sire','prior_date','prior_sire','year']]
 variants_path=OUT/'changed-sires.parquet'; multi_h.reset_index().to_parquet(variants_path,index=False)
 mismatch_path=OUT/'evaluation-previous-disagreements.parquet'; mismatch.to_parquet(mismatch_path,index=False)
 doc={'status':'AUDITED','created_at':dt.datetime.now(dt.UTC).isoformat(),'sources':refs,
      'historical_keys':{'rows':len(key),'unique_horses':key.horse_id.nunique(),'horses_with_any_sire_change':len(multi),'horses_with_sire_birth_year_change':int(multi_h.year_count.gt(1).sum()),'distinct_unstable_sire_keys':len(unstable_sires),'same_day_conflicts_excluded':source['ukc_audit']['excluded'].get('conflicts'),'missing_source_dates':len(source['ukc_audit']['missing_dates'])},
      'evaluation_2021_2026':stats(scope),'evaluation_by_year':byyear,
      'profile_2026_training':{'used_rows':len(used),'unique_other_horses':used.horse_id.nunique(),'unique_sires':used.sire.nunique(),'horse_sire_pairs':len(unique),'horses_with_sire_key_change_any_time':used_mult.horse_id.nunique(),'horses_split_across_two_sire_keys_inside_history':int(split.gt(1).sum()),'used_rows_with_unstable_sire_key':int(used.sire.isin(unstable_sires).sum())},
      'changed_horses':A.winner.ref(variants_path),'evaluation_prior_disagreements':A.winner.ref(mismatch_path),
      'interpretation':['Different sire keys can reflect transcription aliases, corrections or true identity conflicts; records alone do not identify which.',
        'Name plus birth year is not an authoritative sire identifier; collisions across different sires of identical name and birth year cannot be excluded.',
        'Previous-observation comparison is not independent JRA verification and does not cover first starts.','Historical receipt time is not required as sole criterion for stable parentage; later corrections remain a possible lookahead.']}
 C.write(OUT/'report.json',C.seal(doc,'report_sha'),immutable=True)
 print(doc['historical_keys']); print('evaluation',doc['evaluation_2021_2026']);print('years',byyear);print('training',doc['profile_2026_training']);print('mismatch rows',mismatch.to_dict('records'))

if __name__=='__main__':run()
