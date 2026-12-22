"""Independent distance/time response: scalar moments and 2x2 matrix solve.

No candidate feature imports; true age weights retain the fixed ridge's scale.
"""
from __future__ import annotations
import math
import unicodedata
import numpy as np
import pandas as pd

KEYS=['race_id','horse_id']
EXTRA=['dr_distance_slope','dr_target_delta','dr_target_leverage','dr_effective_n']
LAST='dr_last_observation_date'


def canon_surface(value):
    if not isinstance(value,str):
        return None
    return {'芝':'turf','turf':'turf','ダ':'dirt','ダート':'dirt','dirt':'dirt'}.get(unicodedata.normalize('NFKC',value).strip())


def summarize(z,distances,ages,target_distance,diagnostics=False):
    assert len(z)==len(distances)==len(ages)>0
    xx=[float(d)/400 for d in distances]
    tt=[-float(a)/365 for a in ages]
    assert all(a>0 for a in ages) and all(math.isfinite(v) for v in [*xx,*tt,*z])
    maximum=max(tt)
    relative=[math.exp(t-maximum) for t in tt]
    relsum=math.fsum(relative)
    n=relsum**2/math.fsum(w*w for w in relative)
    xm=math.fsum(w*x for w,x in zip(relative,xx))/relsum
    tm=math.fsum(w*t for w,t in zip(relative,tt))/relsum
    zm=math.fsum(w*float(v) for w,v in zip(relative,z))/relsum
    truew=[math.exp(t) for t in tt]
    cx=[x-xm for x in xx];ct=[t-tm for t in tt];cz=[float(v)-zm for v in z]
    # Constant coordinates are centered exactly; numeric artifacts must not suggest slope.
    if min(xx)==max(xx):cx=[0.]*len(xx)
    if min(tt)==max(tt):ct=[0.]*len(tt)
    moment=lambda a,b:math.fsum(w*x*y for w,x,y in zip(truew,a,b))
    sxx,stt,sxt=moment(cx,cx),moment(ct,ct),moment(cx,ct)
    sxz,stz=moment(cx,cz),moment(ct,cz)
    matrix=np.array([[sxx+5.,sxt],[sxt,stt+5.]],dtype=float)
    beta=np.linalg.solve(matrix,np.array([sxz,stz]))
    dx=float(target_distance)/400-xm
    slope=float(beta[0]);delta=slope*dx
    # Inverse matrix diagonal expresses the distance uncertainty with time nuisance.
    leverage=dx*dx*float(np.linalg.solve(matrix,np.array([1.,0.]))[0])
    slope=0. if abs(slope)<=1e-12 else slope
    delta=0. if abs(delta)<=1e-12 else delta
    result=[slope,delta,leverage,n]
    assert all(math.isfinite(v) for v in result) and leverage>=0 and n>=1-1e-12
    if diagnostics:
        return result,{'xbar':xm,'tbar':tm,'zbar':zm,'true_weight_sum':math.fsum(truew),'distance_constant':min(xx)==max(xx),'true_weights_all_underflow':not any(truew)}
    return result


def build(observations,targets):
    for frame in (observations,targets):
        assert not frame.duplicated(KEYS).any() and not frame[KEYS].isna().any().any()
        dates=pd.to_datetime(frame.race_date,errors='raise')
        assert dates.notna().all() and dates.dt.tz is None and dates.eq(dates.dt.normalize()).all()
    src=observations.copy()
    src['_date']=pd.to_datetime(src.race_date).to_numpy(dtype='datetime64[D]')
    src['_surface']=src.track_type.map(canon_surface)
    src['_distance']=pd.to_numeric(src.distance,errors='coerce')
    assert not src.duplicated(['horse_id','_date']).any()
    assert np.isfinite(src.spdfig_z.to_numpy(float)).all()
    flat=src._surface.notna()
    assert np.isfinite(src.loc[flat,'_distance']).all() and src.loc[flat,'_distance'].gt(0).all()
    pools={}
    for key,g in src[flat].groupby(['horse_id','_surface'],sort=False):
        g=g.sort_values('_date',kind='stable')
        pools[key]=(g._date.to_numpy(dtype='datetime64[D]'),g.spdfig_z.to_numpy(float),g._distance.to_numpy(float))
    values=np.full((len(targets),4),np.nan)
    last=np.full(len(targets),np.datetime64('NaT'),dtype='datetime64[ns]')
    counts=dict(unsupported_target_rows=0,valid_target_no_history_rows=0,valid_target_with_history_rows=0,
                used_observation_pairs=0,rowwise_ridge_descriptor_solves=0,single_observation_rows=0,constant_distance_rows=0,true_weight_all_underflow_rows=0,history_rows=len(observations),flat_history_rows=int(flat.sum()))
    for i,(horse,surface,day,distance) in enumerate(zip(targets.horse_id,targets.track_type.map(canon_surface),
            pd.to_datetime(targets.race_date).to_numpy(dtype='datetime64[D]'),pd.to_numeric(targets.distance,errors='coerce'))):
        if surface is None or pd.isna(surface) or not math.isfinite(distance) or distance<=0:
            counts['unsupported_target_rows']+=1
            continue
        values[i,3]=0.
        pool=pools.get((horse,surface))
        n=0 if pool is None else int(np.searchsorted(pool[0],day,side='left'))
        if not n:
            counts['valid_target_no_history_rows']+=1
            continue
        days,z,d=pool
        ages=(day-days[:n])/np.timedelta64(1,'D')
        values[i],info=summarize(z[:n],d[:n],ages,distance,diagnostics=True)
        last[i]=days[n-1].astype('datetime64[ns]')
        counts['valid_target_with_history_rows']+=1
        counts['used_observation_pairs']+=n
        counts['rowwise_ridge_descriptor_solves']+=1
        counts['single_observation_rows']+=int(n==1)
        counts['constant_distance_rows']+=int(info['distance_constant'])
        counts['true_weight_all_underflow_rows']+=int(info['true_weights_all_underflow'])
    result=targets[KEYS].reset_index(drop=True).copy()
    for j,col in enumerate(EXTRA):result[col]=values[:,j]
    result[LAST]=last
    return result,counts


def f32_diagnostic(actual,expected):
    a,b=np.asarray(actual,dtype=np.float32),np.asarray(expected,dtype=np.float32)
    assert np.array_equal(np.isnan(a),np.isnan(b))
    finite=np.isfinite(a)&np.isfinite(b)
    aa,bb=a[finite],b[finite]
    ba,bbits=aa.view(np.uint32),bb.view(np.uint32)
    ba=np.where(aa==0,np.uint32(0),ba);bbits=np.where(bb==0,np.uint32(0),bbits)
    monotone=lambda bits:np.where((bits&np.uint32(0x80000000))!=0,~bits,bits|np.uint32(0x80000000)).astype(np.int64)
    return dict(finite_count=int(finite.sum()),different_cast_values=int(np.count_nonzero(aa!=bb)),
        maximum_cast_absolute_difference=float(abs(aa.astype(float)-bb.astype(float)).max(initial=0.)),
        maximum_ulp_distance=int(abs(monotone(ba)-monotone(bbits)).max(initial=0)),diagnostic_only=True)
