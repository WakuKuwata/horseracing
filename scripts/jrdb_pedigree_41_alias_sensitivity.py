"""Compare 2026 pedigree profiles with and without historically split offspring."""
from pathlib import Path
import numpy as np
import pandas as pd
from scripts import jrdb_pedigree_41_staging as S
C=S.C
OUT=C.ROOT/'artifacts/sk-10am-pedigree-41-parent-audit-20261128'
KEYS=C.ROOT/'artifacts/sk-10am-pedigree-patterns204-20261126/dated-sire-keys.parquet'

def run():
 manifest=C.sealed(C.read(S.OUT/'manifest.json'),'manifest_sha')
 totals=pd.read_parquet(S.E.prior.winner.verified(manifest['sire_totals']))
 own=pd.read_parquet(S.E.prior.winner.verified(manifest['horse_contributions']))
 count=own.groupby('horse_id').sire.nunique(); split=count[count.gt(1)].index
 clean=own.loc[~own.horse_id.isin(split)].reset_index(drop=True)
 clean_totals=clean.groupby('sire',sort=False).value.agg(['sum','count']).reset_index()
 targets=pd.read_parquet(S.E.prior.winner.verified(manifest['pins']['profile']),columns=S.E.KEYS+['pp_sire_clock_turf_long'],filters=[('race_date','>=','2026-01-01')])
 keys=pd.read_parquet(KEYS)[['horse_id','race_date','sire']]
 targets=targets.merge(keys,on=['horse_id','race_date'],how='left',validate='many_to_one')
 original=S.values(targets,totals,own); conservative=S.values(targets,clean_totals,clean)
 compare=pd.DataFrame({'old':original,'new':conservative}); affected=~np.isclose(original,conservative,equal_nan=True,atol=1e-7,rtol=1e-6)
 changes=targets.loc[affected,S.E.KEYS+['sire']].assign(original=original[affected],conservative=conservative[affected])
 path=OUT/'2026-alias-sensitivity-differences.parquet'; changes.to_parquet(path,index=False)
 canary=pd.read_parquet(S.OUT/'canary-2026-11-28.parquet'); cp=S.values(canary,totals,own); cc=S.values(canary,clean_totals,clean)
 flag=~np.isclose(cp,cc,equal_nan=True,atol=1e-7,rtol=1e-6)
 retained=conservative[np.isfinite(original)&np.isfinite(conservative)]-original[np.isfinite(original)&np.isfinite(conservative)]
 C.write(OUT/'alias-sensitivity.json',C.seal({'status':'AUDITED','stage':S.reference(S.OUT/'manifest.json'),
  'excluded_horses':len(split),'excluded_horse_sire_rows':int(own.horse_id.isin(split).sum()),'excluded_horse_ids':sorted(split.tolist()),
  'original_horse_sire_rows':len(own),'conservative_horse_sire_rows':len(clean),'evaluation_rows':len(targets),'changed_evaluation_rows':int(affected.sum()),
  'max_abs_difference':float(np.max(np.abs(retained))) if len(retained) else None,'canary_rows':len(canary),'changed_canary_rows':int(flag.sum()),
  'differences':S.reference(path),'note':'Zero delta does not prove aliases equivalent; conservative recalculation removes every split horse, retaining other offspring.'},'report_sha'),immutable=True)
 print('excluded horse ids',split.tolist(),'original',len(own),'conservative',len(clean),'eval changed',int(affected.sum()),'max delta',float(np.max(np.abs(retained))),'canary changed',int(flag.sum()))

if __name__=='__main__':run()
