"""Year-forward NLL calibration of conservative 161 forecasts, with 41 control."""
from __future__ import annotations
import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scripts import jrdb_pedigree_after41_300 as P
C=P.C
ROOT=C.ROOT
OUT=ROOT/'artifacts/sk-10am-pedigree-161-calibration-20261128'
INPUT=ROOT/'artifacts/sk-10am-pedigree-after41-161-independent-safe-20261128/report.json'
ARMS=('current41','current41_calibrated','candidate161','candidate161_calibrated')

def calibrate(base, starts, exponent):
    return P.forecast(base,np.log(base),starts,exponent-1)

def run():
    OUT.mkdir(parents=True,exist_ok=True,mode=0o700)
    source=C.sealed(C.read(INPUT),'report_sha'); path=OUT/'registration.json'
    registration=C.seal({'created_at':dt.datetime.now(dt.UTC).isoformat(),'source':P.B.prior.winner.ref(INPUT),
      'code':P.B.prior.winner.ref(Path(__file__).resolve()),'arms':ARMS,
      'protocol':'Fit per-arm per-year temperature using earlier annual OOF winner NLL + 0.02*(temperature-1)^2. Bounds [0.6,1.4]. Preserve each race baseline probability mass and fallback for >1.',
      'train_years':'2022 through prior year; 2023-2026 evaluation. 2022 has no previous 161 OOF.',
      'limitations':['2024-2026 were used in earlier research; 161 was postselected among 300 candidates.',
        '41 annual baseline is a counterfactual safety replay in 2021-2025, not past deployed predictions.',
        'Retrospective JRDB 10am odds are not time-stamped official JRA odds.']},'registration_sha')
    if path.exists():
        old=C.sealed(C.read(path),'registration_sha')
        for k in ('source','code','arms','protocol','train_years','limitations'): assert old[k]==registration[k]
        registration=old
    else:C.write(path,registration,immutable=True)
    df=pd.read_parquet(P.B.prior.winner.verified(source['predictions']))
    df=df.sort_values(['race_date','race_id'],kind='stable').reset_index(drop=True)
    assert df.year.min()==2022 and df.year.max()==2026 and df.groupby('race_id').won.sum().eq(1).all()
    result=[]; preds=[]
    for year in range(2023,2027):
        train=df.loc[df.year.lt(year)];hold=df.loc[df.year.eq(year)]
        assert train.race_date.max()<hold.race_date.min()
        start=P.groups(train);test=P.groups(hold);won=train.won.to_numpy(bool)
        output=hold[['race_id','horse_id','race_date','year','won']].copy().reset_index(drop=True)
        params={}
        for column,arm in [('baseline41','current41_calibrated'),('safe161','candidate161_calibrated')]:
            base=train[column].to_numpy(float); compare=hold[column].to_numpy(float)
            def objective(t): return float(-np.log(np.clip(calibrate(base,start,t)[won],1e-15,None)).mean()+.02*(t-1)**2)
            fit=minimize_scalar(objective,bounds=(.6,1.4),method='bounded',options={'xatol':1e-7});assert fit.success
            calibrated=calibrate(compare,test,float(fit.x));
            assert np.allclose(np.add.reduceat(calibrated,test),np.add.reduceat(compare,test),atol=1e-12,rtol=0)
            params[arm]={'exponent':float(fit.x),'train_first':train.race_date.min(),'train_last':train.race_date.max(),'training_races':len(start)}
            output[arm]=calibrated
        output['current41']=hold.baseline41.to_numpy(float);output['candidate161']=hold.safe161.to_numpy(float)
        metrics={arm:P.B.metrics(output,output[arm].to_numpy(float)) for arm in ARMS}
        result.append({'year':year,'parameters':params,'metrics':metrics});preds.append(output)
        print(year,'temps',[params[x]['exponent'] for x in ('current41_calibrated','candidate161_calibrated')],
              'NLL',[metrics[a]['nll'] for a in ARMS],flush=True)
    allp=pd.concat(preds,ignore_index=True);overall={arm:P.B.metrics(allp,allp[arm].to_numpy(float)) for arm in ARMS}
    uncertainty={}; winners=allp.loc[allp.won.astype(bool)]
    for arm in ARMS[1:]:
        diff=-np.log(winners[arm].to_numpy(float))+np.log(winners.current41.to_numpy(float))
        days=pd.DataFrame({'date':winners.race_date,'d':diff}).groupby('date').d.agg(['sum','size']);rng=np.random.default_rng(161726)
        samples=[]
        for _ in range(20):
            ix=rng.integers(0,len(days),size=(500,len(days)));samples.append(days['sum'].to_numpy()[ix].sum(axis=1)/days['size'].to_numpy()[ix].sum(axis=1))
        uncertainty[arm]={'draws':10000,'days':len(days),'interval':np.quantile(np.concatenate(samples),[.025,.975]).tolist()}
    predpath=OUT/'predictions.parquet';allp.to_parquet(predpath,index=False)
    report=C.seal({'status':'COMPLETE','registration_sha':registration['registration_sha'],'folds':result,'overall':overall,
       'ci_95_against_41':uncertainty,'predictions':P.B.prior.winner.ref(predpath),'limitations':registration['limitations'],'production_changes':0},'report_sha')
    C.write(OUT/'report.json',report,immutable=True)
    print('overall',overall,'CI',uncertainty,flush=True)

if __name__=='__main__':
    with C.lock(OUT/'run.lock'):run()
