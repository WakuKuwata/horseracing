"""Fit winner and upper-finish adjustments independently in crowded turf races."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from . import turf_pressure_specialist as old

KEYS, LABELS, HEADS, RACE, STAGES = old.KEYS, old.LABELS, old.HEADS, old.RACE, old.STAGES
OUT = old.ROOT/"turf-pressure-separated-v1"
SOURCES = {2022:"turf-pressure-holdout-2022-v1",2023:"turf-closer-holdout-2023-v1"}


def _source(pins):
    pieces = []
    for year,directory in SOURCES.items():
        parent = old.ROOT/directory
        receipt = old.base.flat.production._doc(parent/"corrected-report.json","report_sha",pins)
        tape = old.base.flat._checked_file(parent/old.TAPE,receipt["files"][old.TAPE],pins)
        columns = [f"{s}_control_{h}" for s in STAGES for h in HEADS]
        rows = pd.read_parquet(tape,columns=[*KEYS,*LABELS,"training_anchor",*columns])
        assert rows.race_date.str.startswith(str(year)).all() and rows.training_anchor.nunique()==2
        pieces.append(rows)
    signed = pd.concat(pieces,ignore_index=True)
    inputs,_,_ = old.base._load_source(pins)
    cards = pd.read_parquet(inputs["training_full.parquet"],columns=[*KEYS,"track_code",old.base.EARLY],
        filters=[("track_code","=",1),("race_date",">=","2022-01-01"),("race_date","<","2024-01-01")])
    assert len(cards)==len(signed) and not cards.duplicated(KEYS).any()
    pace, info = old.closer.add_features(cards,pins)
    joined = signed.merge(pace,on=KEYS,validate="one_to_one")
    assert len(joined)==len(signed)
    return old.base.flat._order(joined), info


@dataclass
class Layout:
    sizes: np.ndarray
    starts: np.ndarray
    batches: dict

    @classmethod
    def create(cls, rows):
        sizes = rows.groupby(RACE,sort=False).size().to_numpy()
        starts = np.r_[0,sizes.cumsum()[:-1]]
        batches = {n:starts[sizes==n,None]+np.arange(n) for n in np.unique(sizes)}
        return cls(sizes,starts,batches)


def win_forecast(base, x, w, layout):
    values = np.log(np.maximum(base[:,0],1e-15)) + x @ w
    out = np.empty(len(base))
    for idx in layout.batches.values():
        logits = values[idx]
        mass = np.exp(logits-logits.max(axis=1,keepdims=True))
        out[idx] = mass/mass.sum(axis=1,keepdims=True)
    return out


def remaining_forecast(base, fixed, shift, layout):
    prior = np.diff(np.column_stack([base,np.ones(len(base))]),axis=1)
    result = np.empty_like(base)
    for size,idx in layout.batches.items():
        needed = np.array([1.,1.,size-3])
        valid = needed>0
        factor = np.maximum(prior[idx][:,:,valid],1e-15)*np.exp(shift[idx][:,:,valid])
        row_targets = (1-fixed[idx])[:,:,None]
        col_targets = needed[valid][None,None,:]
        for _ in range(250):
            factor *= row_targets/np.maximum(factor.sum(axis=2,keepdims=True),1e-300)
            factor *= col_targets/np.maximum(factor.sum(axis=1,keepdims=True),1e-300)
            if np.max(np.abs(factor.sum(axis=2,keepdims=True)-row_targets))<1e-12:
                break
        assert np.max(np.abs(factor.sum(axis=2,keepdims=True)-row_targets))<1e-10
        result[idx,0] = fixed[idx]
        result[idx,1] = fixed[idx]+factor[:,:,0]
        result[idx,2] = fixed[idx]+factor[:,:,0]+factor[:,:,1]
    result[:,1:] = result[:,1:].clip(0,1)
    assert (np.diff(result,axis=1)>=-1e-12).all()
    assert np.allclose(np.add.reduceat(result,layout.starts,axis=0), [1,2,3],atol=1e-9,rtol=0)
    np.testing.assert_array_equal(result[:,0],fixed)
    return result


def _fit_win(base, layout, x, y, plan):
    penalty=plan["penalty"]
    count=len(layout.sizes)
    def f(w):
        p=win_forecast(base,x,w,layout)
        return (-np.log(np.maximum(p[y],1e-15)).sum()/count + .5*penalty*(w@w),
                x.T@(p-y.astype(float))/count+penalty*w)
    zero=np.zeros(x.shape[1])
    r=minimize(f,zero,method="L-BFGS-B",jac=True,bounds=[(-plan["bound"],plan["bound"])]*len(zero),
               options={"gtol":1e-9,"ftol":1e-13})
    assert r.success and np.isfinite(r.x).all()
    return r.x,{"objective":float(r.fun),"zero":float(f(zero)[0]),"iterations":int(r.nit)}


def _fit_remaining(base,fixed,layout,x,top2,place,depth,plan):
    penalty=plan["penalty"]
    def f(w):
        pair=remaining_forecast(base,fixed,np.column_stack([x@w.reshape(-1,2),np.zeros(len(x))]),layout)
        pp=np.where(depth==2,pair[:,1],pair[:,2])
        return .5*np.mean((pair[:,1]-top2)**2+(pp-place)**2)+.5*penalty*(w@w)
    zero=np.zeros(x.shape[1]*2)
    r=minimize(f,zero,method="L-BFGS-B",bounds=[(-plan["bound"],plan["bound"])]*len(zero),
               options={"gtol":1e-8,"ftol":1e-13})
    assert r.success and np.isfinite(r.x).all()
    return r.x.reshape(-1,2),{"objective":float(r.fun),"zero":float(f(zero)),"iterations":int(r.nit)}


def _predictions(fields,stage,plan,w,remaining):
    feature_keys = [*KEYS,*plan["features"],*(f"{stage}_control_{h}" for h in HEADS)]
    rows = old.base.flat._order(fields[feature_keys])
    layout = Layout.create(rows)
    x = old.design(rows,plan)
    base = rows[[f"{stage}_control_{h}" for h in HEADS]].to_numpy(float)
    p=win_forecast(base,x,w,layout)
    win_only=remaining_forecast(base,p,np.zeros((len(rows),3)),layout)
    candidate=remaining_forecast(base,p,np.column_stack((x@remaining,np.zeros(len(rows)))),layout)
    return rows[KEYS].assign(**{
        f"{stage}_{arm}_{name}": values[:,i]
        for arm,values in (("win_only",win_only),("candidate",candidate)) for i,name in enumerate(HEADS)
    })


def _period(rows,stamp,plan):
    anchor=date.fromisoformat(stamp)
    cutoff=(anchor-timedelta(days=plan["label_lag_days"])).isoformat()
    stop=date(anchor.year,7,1).isoformat() if anchor.month==1 else date(anchor.year+1,1,1).isoformat()
    learn=rows.loc[rows.race_date.between(plan["train_start"],cutoff) & rows.active].copy()
    target=rows.loc[rows.race_date.ge(stamp) & rows.race_date.lt(stop)].copy()
    active=target.loc[target.active].copy()
    assert learn.race_date.max()<=cutoff < target.race_date.min()
    assert learn.race_id.nunique()>=50 and active.race_id.nunique()>=30
    layout=Layout.create(learn)
    x=old.design(learn,plan)
    depth=learn.groupby(RACE,sort=False).place.transform("sum").to_numpy(int)
    assert np.isin(depth,[2,3]).all()
    reports={}
    for stage in STAGES:
        base=learn[[f"{stage}_control_{h}" for h in HEADS]].to_numpy(float)
        w, one = _fit_win(base,layout,x,learn.win.to_numpy(bool),plan["win"])
        fixed=win_forecast(base,x,w,layout)
        rest, upper = _fit_remaining(base,fixed,layout,x,learn.top2.to_numpy(float),
                                     learn.place.to_numpy(float),depth,plan["remain"])
        pred=_predictions(active,stage,plan,w,rest)
        altered=active.assign(jra_win_odds=1e9,jra_place_odds=.01,win=False,top2=True,place=True,finish_order=999)
        pd.testing.assert_frame_equal(pred,_predictions(altered,stage,plan,w,rest),check_exact=True)
        target=target.merge(pred,on=KEYS,how="left",validate="one_to_one")
        for arm in ("win_only","candidate"):
            for h in HEADS:
                key=f"{stage}_{arm}_{h}"
                target[key]=target[key].where(target.active,target[f"{stage}_control_{h}"])
                assert target[key].notna().all()
        np.testing.assert_array_equal(target[f"{stage}_win_only_{HEADS[0]}"],target[f"{stage}_candidate_{HEADS[0]}"])
        reports[stage]={"win":one,"remain":upper,"win_weights":w.tolist(),"remaining_weights":rest.tolist()}
    print(stamp,learn.race_id.nunique(),active.race_id.nunique(),flush=True)
    return target, {"fit_first":learn.race_date.min(),"fit_last":learn.race_date.max(),"fit_races":int(learn.race_id.nunique()),
                    "target_races":int(target.race_id.nunique()),"active_races":int(active.race_id.nunique()),"stages":reports}


@threadpool_limits.wrap(limits=1)
def run():
    path=OUT/"protocol.json"
    plan=json.loads(path.read_text())
    pins={str(p.resolve()):old.base.c.file_sha(p.resolve()) for p in
          (Path(__file__),Path(old.__file__),Path(old.closer.__file__),path)}
    rows, info = _source(pins)
    rows["active"]=old.gate(rows,plan)
    assert rows.groupby(RACE).active.nunique().eq(1).all()
    pieces,reports=[],{}
    for stamp in plan["anchors"]:
        p,reports[stamp]=_period(rows,stamp,plan)
        pieces.append(p)
    paired=old.base.flat._order(pd.concat(pieces,ignore_index=True))
    assert len(paired)==21314 and paired.race_id.nunique()==1590
    names=[f"{stage}_{arm}_{h}" for stage in STAGES for arm in ("control","win_only","candidate") for h in HEADS]
    tape=OUT/"paired.parquet"
    paired[[*KEYS,*LABELS,"active",*names]].to_parquet(tape,index=False)
    report={"file_sha":old.base.c.file_sha(tape),"time_windows":reports,"projection":info,"pins":pins,
            "odds_and_outcome_mutation_bitwise":True,"win_frozen_between_arms":True}
    (OUT/"fitting.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    run()
