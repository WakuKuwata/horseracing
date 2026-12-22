"""Stage round 41 excluding sire-ambiguous historical offspring."""
import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
from scripts import jrdb_pedigree_41_staging as S
C=S.C
OUT=C.ROOT/'artifacts/sk-10am-pedigree-41-conservative-20261128'
ALIAS=C.ROOT/'artifacts/sk-10am-pedigree-41-parent-audit-20261128/alias-sensitivity.json'

def run():
 OUT.mkdir(parents=True,exist_ok=True,mode=0o700)
 base=C.sealed(C.read(S.OUT/'manifest.json'),'manifest_sha'); sensitivity=C.sealed(C.read(ALIAS),'report_sha')
 assert sensitivity['status']=='AUDITED' and sensitivity['excluded_horses']==6 and sensitivity['changed_evaluation_rows']==0
 assert S.reference(S.OUT/'manifest.json')==sensitivity['stage']
 old=pd.read_parquet(S.E.prior.winner.verified(base['horse_contributions']))
 known=pd.read_parquet(S.E.prior.winner.verified(base['pins']['keys']))
 past=known.loc[known.race_date.lt('2026-01-01')].copy().sort_values(['horse_id','race_date'],kind='stable')
 distinct=past.groupby('horse_id').sire.nunique(); ambiguous=set(distinct[distinct.gt(1)].index)
 split=old.groupby('horse_id').sire.nunique(); split_ids=set(split[split.gt(1)].index)
 assert split_ids==set(sensitivity['excluded_horse_ids']) and split_ids.issubset(ambiguous)
 safe=old.loc[~old.horse_id.isin(split_ids)].copy(); totals=safe.groupby('sire',sort=False).value.agg(['sum','count']).reset_index()
 latest=past.drop_duplicates('horse_id',keep='last')[['horse_id','sire']].rename(columns={'sire':'prior_sire'})
 latest['ambiguous']=latest.horse_id.isin(ambiguous)
 tp=OUT/'sire-totals.parquet'; hp=OUT/'horse-contributions.parquet'; kp=OUT/'prior-identities.parquet'
 totals.to_parquet(tp,index=False);safe.to_parquet(hp,index=False);latest.to_parquet(kp,index=False)
 tgt=pd.read_parquet(S.E.prior.winner.verified(base['pins']['profile']),columns=S.E.KEYS+['pp_sire_clock_turf_long'],filters=[('race_date','>=','2026-01-01')])
 tgt=tgt.merge(known[['race_date','horse_id','sire']],on=['race_date','horse_id'],how='left',validate='many_to_one',sort=False)
 vals=S.values(tgt,totals,safe); ref=tgt.pp_sire_clock_turf_long.to_numpy()
 assert np.allclose(vals,ref,rtol=1e-6,atol=1e-7,equal_nan=True)
 body={k:v for k,v in base.items() if k!='manifest_sha'}
 body.update(created_at=dt.datetime.now(dt.UTC).isoformat(),sire_totals=S.reference(tp),horse_contributions=S.reference(hp),
   prior_identities=S.reference(kp),original_stage=S.reference(S.OUT/'manifest.json'),alias_sensitivity=S.reference(ALIAS),
   exclusions={'sire_ambiguous_offspring':len(split_ids),'excluded_ids':sorted(split_ids),'past_identity_ambiguous_horses':len(ambiguous)},
   historical_replay_mismatch=0,historical_replay_rows=len(tgt),identity_policy='Reject mismatched or ambiguous pre-2026 prior UKC identities; missing remains unknown.',
   historical_ukc_earliest_availability_proven=False)
 C.write(OUT/'manifest.json',C.seal(body,'manifest_sha'),immutable=True)
 print('staged',len(safe),'pairs;',len(split_ids),'ambiguous offspring excluded;',len(tgt),'rows matched;',len(ambiguous),'historical ambiguous identities')

if __name__=='__main__':
 with C.lock(OUT/'stage.lock'):run()
