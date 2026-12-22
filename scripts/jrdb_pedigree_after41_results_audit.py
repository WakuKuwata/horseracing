"""Independent reconstruction and clustered uncertainty for selected after-41 trials."""
import numpy as np
import pandas as pd
from pathlib import Path
from scripts import jrdb_pedigree_after41_300 as R
C=R.C

def run():
 reg=C.sealed(C.read(R.OUT/'registration.json'),'registration_sha'); report=C.sealed(C.read(R.OUT/'report.json'),'report_sha')
 p=R.load_panel(reg); ctx={'all':np.ones(len(p),bool),'turf':p.track_type.eq('芝').to_numpy(),
       'dirt':p.track_type.isin(['ダ','ダート']).to_numpy(),'sprint':p.distance.le(1400).to_numpy(),
       'mile':p.distance.gt(1400).to_numpy() & p.distance.le(1800).to_numpy(),
       'middle':p.distance.gt(1800).to_numpy() & p.distance.le(2200).to_numpy(),'long':p.distance.gt(2200).to_numpy(),
       'debut':p.career_starts.eq(0).to_numpy(),'career_1_2':p.career_starts.between(1,2).to_numpy(),'career_3_plus':p.career_starts.ge(3).to_numpy()}
 trials=[]
 # Development top ten fixed before reading 2024–2026, recorded in the main report.
 for selected in report['development_selected_top10']:
  entry=C.sealed(C.read(R.OUT/'trials'/f"{selected['round']:03}.json"),'trial_sha'); raw=p[entry['feature']].to_numpy(float)-p[entry['subtract']].to_numpy(float)
  valid=ctx[entry['context']] & np.isfinite(raw); prediction=np.full(len(p),np.nan); fold_errors=[]
  for fold in entry['folds']:
   if fold['status']!='OK':continue
   idx=np.flatnonzero(p.year.to_numpy()==fold['year']); x=np.zeros(len(idx)); eligible=valid[idx]
   x[eligible]=np.clip((raw[idx[eligible]]-fold['mean'])/fold['scale'],-4,4)
   held=p.iloc[idx]; q=R.forecast(held.baseline41.to_numpy(float),x,R.groups(held),fold['coefficient'])
   metrics=R.B.metrics(held,q);error=max(abs(metrics[k]-fold['candidate'][k]) for k in ('nll','logloss','brier','ece'))
   assert error<1e-12;prediction[idx]=q;fold_errors.append(error)
  scope=p.year.ge(2022).to_numpy(); frame=p.loc[scope];q=prediction[scope]
  if not np.isfinite(q).all(): continue
  groups={}
  for name,take in [('overall',np.ones(len(frame),bool)),('development',frame.year.le(2023).to_numpy()),('evaluation',frame.year.ge(2024).to_numpy())]:
   f=frame.loc[take];groups[name]={'baseline':R.B.metrics(f,f.baseline41.to_numpy(float)),'candidate':R.B.metrics(f,q[take])}
  winners=frame.won.to_numpy(bool); loss=-np.log(q[winners])+np.log(frame.baseline41.to_numpy(float)[winners]); dates=frame.race_date.to_numpy()[winners]
  ci={}
  for name,take in [('overall',np.ones(len(loss),bool)),('evaluation',frame.year.to_numpy()[winners]>=2024)]:
   days=pd.DataFrame({'date':dates[take],'difference':loss[take]}).groupby('date').difference.agg(['sum','size'])
   rng=np.random.default_rng(4100300); boot=[]
   for _ in range(20):
    ix=rng.integers(0,len(days),size=(500,len(days)));boot.append(days['sum'].to_numpy()[ix].sum(axis=1)/days['size'].to_numpy()[ix].sum(axis=1))
   ci[name]={'days':len(days),'draws':10000,'interval':np.quantile(np.concatenate(boot),[.025,.975]).tolist()}
  trials.append({'round':entry['round'],'hypothesis':entry['hypothesis'],'groups':groups,'ci_95_unadjusted':ci,'fold_max_metric_error':max(fold_errors),
                 'annual_delta_nll':{str(f['year']):f['delta_nll'] for f in entry['folds']}})
 out=C.seal({'status':'VERIFIED','registration_sha':reg['registration_sha'],'main_report':R.B.prior.winner.ref(R.OUT/'report.json'),
   'replay_code':R.B.prior.winner.ref(Path(__file__).resolve()),'selected':trials,
   'limitations':['Intervals are not adjusted for screening 300 correlated trials','All 2024–2026 races have been used in previous research',
    '2021–2025 baseline replays identity safety rule with previously fixed 41 coefficients, not a real historical deployed model']},'audit_sha')
 path=R.OUT/'results-audit.json';C.write(path,out,immutable=True)
 for t in trials:
  if t['round'] in (161,131,208):print(t,flush=True)
 print('audit',path,flush=True)

if __name__=='__main__':run()
