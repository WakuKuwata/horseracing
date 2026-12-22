"""Post-selection 161 long/short contrast with same-mask component controls."""
import datetime as dt
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from scripts import jrdb_pedigree_after41_300 as R
C=R.C
OUT=R.OUT/'round-161-component-controls'

def run():
 OUT.mkdir(parents=True,exist_ok=True,mode=0o700)
 reg=C.sealed(C.read(R.OUT/'registration.json'),'registration_sha')
 body={'created_at':dt.datetime.now(dt.UTC).isoformat(),'parent':R.B.prior.winner.ref(R.OUT/'registration.json'),
       'code':R.B.prior.winner.ref(Path(__file__).resolve()),'arms':['long_only','short_only','long_minus_short'],
       'protocol':'Identical observed long AND short mask for all arms; same yearly train/validation folds; fixed L2 penalty 0.02.',
       'limitations':['Post-selection diagnostic, not a fresh holdout.','Original retrospective sire profile before conservative component reconstruction.']}
 path=OUT/'registration.json'
 if path.exists():
  old=C.sealed(C.read(path),'registration_sha');assert all(old[k]==body[k] for k in ('parent','code','arms','protocol','limitations'));registration=old
 else:registration=C.seal(body,'registration_sha');C.write(path,registration,immutable=True)
 panel=R.load_panel(reg); a=panel.pp_sire_clock_turf_long.to_numpy(float);b=panel.pp_sire_clock_turf_sprint.to_numpy(float)
 mask=np.isfinite(a)&np.isfinite(b); preds={}; reports={}
 for name,values in [('long_only',a),('short_only',b),('long_minus_short',a-b)]:
  predicted=np.full(len(panel),np.nan);folds=[]
  for year in range(2022,2027):
   tr=np.flatnonzero(panel.year.to_numpy()<year);te=np.flatnonzero(panel.year.to_numpy()==year); fit=tr[mask[tr]]
   mean=float(values[fit].mean());scale=float(values[fit].std());assert scale>1e-12
   z=np.zeros(len(panel));z[mask]=np.clip((values[mask]-mean)/scale,-4,4)
   train=panel.iloc[tr]; held=panel.iloc[te];starts=R.groups(train);vstarts=R.groups(held);base=train.baseline41.to_numpy(float);won=train.won.to_numpy(bool)
   def objective(x):return float(-np.log(np.clip(R.forecast(base,z[tr],starts,x)[won],1e-15,None)).mean()+.02*x*x)
   result=minimize_scalar(objective,bounds=(-.5,.5),method='bounded',options={'xatol':1e-6});assert result.success
   q=R.forecast(held.baseline41.to_numpy(float),z[te],vstarts,float(result.x));predicted[te]=q
   baseline=R.B.metrics(held,held.baseline41.to_numpy(float));score=R.B.metrics(held,q)
   folds.append({'year':year,'training_last':train.race_date.max(),'coefficient':float(result.x),'supported':int(mask[te].sum()),
                 'baseline':baseline,'candidate':score,'delta_nll':score['nll']-baseline['nll']})
  ix=panel.year.ge(2022).to_numpy();p=panel.loc[ix];q=predicted[ix];assert np.isfinite(q).all()
  overall={'baseline':R.B.metrics(p,p.baseline41.to_numpy(float)),'candidate':R.B.metrics(p,q)}
  reports[name]={'folds':folds,'overall':overall};preds[name]=predicted
 out=C.seal({'status':'COMPLETE','registration_sha':registration['registration_sha'],'arms':reports},'report_sha')
 C.write(OUT/'report.json',out,immutable=True)
 for name,x in reports.items():print(name,'overall',x['overall']['candidate']['nll']-x['overall']['baseline']['nll'],[(f['year'],f['delta_nll']) for f in x['folds']],flush=True)
 print('report',OUT/'report.json',flush=True)

if __name__=='__main__':
 with C.lock(OUT/'run.lock'):run()
