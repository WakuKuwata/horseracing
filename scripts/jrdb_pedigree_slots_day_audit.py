"""Paired race-day uncertainty for committed official slot replay; no re-selection."""
from itertools import product
import math
from pathlib import Path
from scripts.jrdb_morning184 import common as C
ROOT=C.ROOT
SOURCE=ROOT/'artifacts/sk-pedigree-slot-official-replay-20261128-v4/report.json'
OUTPUT=ROOT/'artifacts/sk-pedigree-slot-official-replay-20261128-v4/day-audit-symmetric.json'

def run():
 report=C.sealed(C.read(SOURCE),'report_sha');out=[]
 for slot in (90,60,30,15,5):
  selected=[x for x in report['rows'] if x['slot']==slot and x['model_group']=='current'
            and abs(x['committed_lead_minutes']-slot)<=3]
  grouped={}
  for race in selected:
   index=race['horse_ids'].index(race['winner_id']);base=race['baseline'][index]
   date=race['day'];grouped.setdefault(date,[]).append(-math.log(race['41_161'][index])+math.log(base))
  items=[{'day':day,'races':len(values),'delta_nll':sum(values)/len(values)} for day,values in sorted(grouped.items())]
  boot=None
  if len(items)>=2:
   combinations=list(product(items,repeat=len(items)))
   boot=sorted(sum(d['delta_nll']*d['races'] for d in sample)/sum(d['races'] for d in sample) for sample in combinations)
   # Exact empirical quantiles; higher/lower cannot pretend precision beyond observed days.
   n=len(boot);boot=[boot[math.floor((n-1)*.025)],boot[math.ceil((n-1)*.975)]]
  out.append({'slot':slot,'races':len(selected),'days':items,'exact_day_bootstrap_95_interval':boot})
 proof={'status':'COMPLETE','source':{'path':str(SOURCE),'sha256':C.file_sha(SOURCE)},'results':out,
        'interval':'Exact bootstrap over observed race days; insufficient number of independent days for reliable coverage; no selection correction.',
        'limitations':['Time tolerance is nominal plus or minus 3 minutes by actual committed time; 5-minute samples are around 2 minutes before post.',
                       'Candidates were calculated after races; no prospective candidate record.',
                       '2026 race-day samples are few and overlapping; results do not establish future improvement.']}
 C.write(OUTPUT,C.seal(proof,'audit_sha'),immutable=True)
 print(out)

if __name__=='__main__':run()
