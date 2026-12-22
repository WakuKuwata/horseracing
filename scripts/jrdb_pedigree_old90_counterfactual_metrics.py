"""Score retrospective old-T90 replay separately from pre-race live predictions."""
import collections
import numpy as np
from scripts.jrdb_morning184 import common as C
from scripts.jrdb_clr_shadow199 import score
from scripts import jrdb_pedigree_300_contexts as M

root=C.ROOT/'artifacts/sk-pedigree-old90-counterfactual-v2-20261128'
report=C.sealed(C.read(root/'report.json'),'report_sha')
plan=C.sealed(C.read(root/'registration.json'),'registration_sha')
items=[]
for entry in plan['selection']:
 p=root/'races'/entry['day']/(entry['race_id']+'.json')
 obj=C.sealed(C.read(p),'result_sha')
 C.require(obj['registration_sha']==plan['registration_sha'],'REGISTRATION_MISMATCH')
 if obj['status']=='VERIFIED_RECONSTRUCTION':items.append(obj)

def collect(rows):
 import pandas as pd
 f=pd.DataFrame([{'race_id':r['race_id'],**x} for r in rows for x in r['starters']])
 if not len(f):return {'races':0}
 m={k:M.metrics(f,f[k].to_numpy(float)) for k in ['current_annual15','annual15_plus41','annual15_plus41_plus161']}
 return {'races':len(rows),'race_ids':[r['race_id'] for r in rows],'metrics':m,'nll_delta_vs_current':{k:v['nll']-m['current_annual15']['nll'] for k,v in m.items()}}
scopes={}
for name, selected in [('all_pre_race',items),('within_plus_minus_3min',[r for r in items if r['on_time_3min']])]:
 scopes[name]={'all':collect(selected),'by_day':{d:collect([r for r in selected if r['race_date']==d]) for d in sorted({r['race_date'] for r in selected})}}
output=C.seal({'source_report_sha':report['report_sha'],'registration_sha':plan['registration_sha'],'execution_code_sha256':score.sha(__file__),'cohorts':scopes,'method':'NLL per winner race; Logloss and Brier per horse; ECE 10 equal-frequency bins per horse','limitations':['Counterfactual model predictions generated after race, not a live forecast','Historical source pin bypass only in isolated offline reconstruction, with old per-horse probabilities and hashes matched exactly','Time window applies to both official quote observation and original prediction commit'],'exclusions':plan['selection_exclusions']},'metrics_sha')
C.write(root/'metrics.json',output,immutable=True)
print(output)
