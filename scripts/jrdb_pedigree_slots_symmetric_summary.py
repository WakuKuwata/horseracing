"""Summarize independently audited official slot replay within a symmetric 3-minute window."""
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.jrdb_morning184 import common as C
from scripts.jrdb_pedigree_300_contexts import metrics
ROOT=C.ROOT
SOURCE=ROOT/'artifacts/sk-pedigree-slot-official-replay-20261128-v4/report.json'
AUDIT=ROOT/'artifacts/sk-pedigree-slot-official-replay-20261128-v4/day-audit-symmetric.json'
OUT=ROOT/'artifacts/sk-pedigree-slot-official-replay-20261128-v4/summary-symmetric.json'

def run():
 r=C.sealed(C.read(SOURCE),'report_sha');audit=C.sealed(C.read(AUDIT),'audit_sha');result=[]
 for slot in (90,60,30,15,5):
  allrows=[x for x in r['rows'] if x['slot']==slot and x['model_group']=='current']
  rows=[x for x in allrows if abs(x['committed_lead_minutes']-slot)<=3]
  summary={'slot':slot,'prepost_races':len(allrows),'within_3min_races':len(rows),'outside_3min_races':len(allrows)-len(rows),
           'days':sorted({x['day'] for x in rows}),'lead_range_minutes':None if not rows else [min(x['committed_lead_minutes'] for x in rows),max(x['committed_lead_minutes'] for x in rows)],'metrics':None}
  if rows:
   frame=pd.DataFrame([{'race_id':x['race_id'],'won':horse==x['winner_id']} for x in rows for horse in x['horse_ids']])
   assert frame.won.sum()==len(rows)
   summary['metrics']={arm:metrics(frame,np.array([q for x in rows for q in x[arm]],float)) for arm in ('baseline','41','41_161')}
  result.append(summary)
 C.write(OUT,C.seal({'status':'COMPLETE','parent_sha':r['report_sha'],'day_audit_sha':audit['audit_sha'],
  'criterion':'Actual committed prepost forecast within plus or minus 3 minutes of nominal time.',
  'source_limitation':'2026-11-22, 23, 28 only; candidate is post-hoc replay; no calibration or production adoption.',
  'summary':result},'summary_sha'),immutable=True)
 print(OUT)

if __name__=='__main__':run()
