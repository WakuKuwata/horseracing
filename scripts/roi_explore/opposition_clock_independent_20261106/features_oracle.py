"""Independent dictionary history, scalar leave-self-out median and clock summaries."""
from __future__ import annotations
import math
import statistics
import unicodedata
import numpy as np
import pandas as pd

KEYS=['race_id','horse_id']
EXTRA=['oc_spdfig_recent3','oc_spdfig_last','oc_adjusted_share3','oc_donor_count_mean3']
LAST='oc_last_observation_date'
PRIOR_COLUMNS=KEYS+['race_date','oc_surface','oc_prior_count','oc_prior3_mean','oc_prior_last_date']+sum(([f'oc_prior{j}_race_id',f'oc_prior{j}_date'] for j in (1,2,3)),[])
CLOCK_COLUMNS=KEYS+['race_date','oc_surface','spdfig_z','oc_prior3_mean','oc_residual','oc_peer_count','oc_peer_residual_median','oc_peer_prior_last_date','oc_correction','oc_revalued_z','oc_eligible']


def canon_surface(value):
    if not isinstance(value,str):return None
    return {'芝':'turf','turf':'turf','ダ':'dirt','ダート':'dirt','dirt':'dirt'}.get(unicodedata.normalize('NFKC',value).strip())


def validate(frame):
    assert not frame.columns.duplicated().any() and not frame.duplicated(KEYS).any()
    assert not frame[KEYS].isna().any().any()
    assert all(isinstance(x,str) and x for c in KEYS for x in frame[c])
    dates=pd.to_datetime(frame.race_date,errors='raise')
    assert dates.notna().all() and dates.dt.tz is None and dates.eq(dates.dt.normalize()).all()
    return dates.to_numpy(dtype='datetime64[ns]')


def annotate(original,metadata):
    days=validate(original);n=len(original)
    assert not original.assign(_day=days).duplicated(['horse_id','_day']).any()
    assert not metadata.race_id.duplicated().any() and metadata.race_id.notna().all()
    meta=metadata.set_index('race_id')
    assert original.race_id.isin(meta.index).all()
    exact=meta.loc[original.race_id]
    np.testing.assert_array_equal(days,pd.to_datetime(exact.race_date).to_numpy(dtype='datetime64[ns]'))
    z=original.spdfig_z.to_numpy(float)
    assert np.isfinite(z).all() and np.abs(z).max(initial=0)<=5
    out=original.reset_index(drop=True).copy()
    for c in ('track_type','distance'):out[c]=exact[c].to_numpy()
    out['oc_surface']=out.track_type.map(canon_surface)
    kinds=out.oc_surface.to_numpy(object);horses=out.horse_id.to_numpy(object);races=out.race_id.to_numpy(object)
    pc=np.zeros(n,dtype=np.int64);ability=np.full(n,np.nan)
    prior_last=np.full(n,np.datetime64('NaT','ns'),dtype='datetime64[ns]')
    sid=np.empty((3,n),dtype=object);sid[:]=None
    sday=np.full((3,n),np.datetime64('NaT','ns'),dtype='datetime64[ns]')
    history={}
    flat=[i for i in range(n) if isinstance(kinds[i],str) and kinds[i] in ('turf','dirt')]
    order=sorted(flat,key=lambda i:(horses[i],kinds[i],days[i],races[i]))
    for i in order:
        key=(horses[i],kinds[i]);past=history.setdefault(key,[])
        pc[i]=len(past)
        if past:
            assert days[past[-1]]<days[i]
            prior_last[i]=days[past[-1]]
        for j,k in enumerate(reversed(past[-3:])):
            sid[j,i]=races[k];sday[j,i]=days[k]
        if len(past)>=3:
            q0,q1,q2=(float(z[k]) for k in past[-3:])
            ability[i]=((q0+q1)+q2)/3.
        past.append(i)
    out['oc_prior_count']=pc;out['oc_prior3_mean']=ability;out['oc_prior_last_date']=prior_last
    for j in (1,2,3):
        out[f'oc_prior{j}_race_id']=sid[j-1];out[f'oc_prior{j}_date']=sday[j-1]
    residual=z-ability
    count=np.zeros(n,dtype=np.int64);median=np.full(n,np.nan)
    peerday=np.full(n,np.datetime64('NaT','ns'),dtype='datetime64[ns]')
    correction=np.zeros(n,dtype=np.float64);revalued=z.copy();eligible=np.zeros(n,dtype=bool)
    races_ix={}
    for i,r in enumerate(races):races_ix.setdefault(r,[]).append(i)
    donor_links=0
    for r,ix in races_ix.items():
        donors=[i for i in ix if np.isfinite(ability[i])]
        for i in ix:
            if kinds[i] not in ('turf','dirt'):continue
            peers=[k for k in donors if k!=i]
            count[i]=len(peers);donor_links+=len(peers)
            if peers:
                median[i]=statistics.median(float(residual[k]) for k in peers)
                peerday[i]=max(prior_last[k] for k in peers)
                assert peerday[i]<days[i]
            if len(peers)>=3:
                eligible[i]=True
                correction[i]=len(peers)/(len(peers)+3.)*max(-2.,min(2.,float(median[i])))
                if correction[i]!=0:revalued[i]=float(z[i])-float(correction[i])
    out['oc_residual']=residual;out['oc_peer_count']=count;out['oc_peer_residual_median']=median
    out['oc_peer_prior_last_date']=peerday;out['oc_correction']=correction
    out['oc_revalued_z']=revalued;out['oc_eligible']=eligible
    zero=correction==0
    assert revalued[zero].tobytes()==z[zero].tobytes() and np.abs(revalued).max(initial=0)<=7
    for c in original:
        pd.testing.assert_series_equal(original.reset_index(drop=True)[c],out[c],check_exact=True)
    counts={'history_rows':n,'flat_history_rows':len(flat),'eligible_prior_ability_rows':int(np.isfinite(ability).sum()),
        'eligible_correction_rows':int(eligible.sum()),'zero_correction_rows':int(zero.sum()),'nonzero_correction_rows':int(np.count_nonzero(correction)),
        'peer_count_below_minimum_rows':int((count<3).sum()),'peer_count_one_or_two_rows':int(((count>0)&(count<3)).sum()),
        'positive_correction_rows':int((correction>0).sum()),'negative_correction_rows':int((correction<0).sum()),
        'max_abs_correction':float(abs(correction).max(initial=0.)),'global_target_trained_parameter_fits':0,'rowwise_regression_fits':0}
    return out,counts


def build(observations,targets):
    rdays=validate(observations);tdays=validate(targets)
    assert not observations.assign(_day=rdays).duplicated(['horse_id','_day']).any()
    n=len(targets);values=np.full((n,4),np.nan);values[:,2:]=0.
    last=np.full(n,np.datetime64('NaT','ns'),dtype='datetime64[ns]')
    lookup={}
    for i,h in enumerate(observations.horse_id):lookup.setdefault(h,[]).append(i)
    for h,ix in lookup.items():lookup[h]=sorted(ix,key=lambda k:rdays[k])
    zstar=observations.oc_revalued_z.to_numpy(float);eligible=observations.oc_eligible.to_numpy(bool)
    donors=observations.oc_peer_count.to_numpy(np.int64);corrections=observations.oc_correction.to_numpy(float)
    hist_rows=0;selected_count=0;selected_eligible=0;selected_links=0;any_eligible=0;all_eligible=0;nonzero_selected=0
    for i,(h,day) in enumerate(zip(targets.horse_id,tdays)):
        ix=lookup.get(h,[])
        before=int(np.searchsorted(rdays[ix],day,side='left')) if ix else 0
        chosen=ix[max(0,before-3):before]
        if not chosen:continue
        hist_rows+=1;selected_count+=len(chosen);selected_eligible+=int(eligible[chosen].sum());selected_links+=int(donors[chosen].sum())
        any_eligible+=int(any(eligible[k] for k in chosen));all_eligible+=int(all(eligible[k] for k in chosen))
        nonzero_selected+=sum(corrections[k]!=0 for k in chosen)
        values[i]=math.fsum(float(zstar[k]) for k in chosen)/len(chosen),float(zstar[chosen[-1]]),float(sum(bool(eligible[k]) for k in chosen))/len(chosen),math.fsum(int(donors[k]) for k in chosen)/len(chosen)
        last[i]=rdays[chosen[-1]]
    result=targets[KEYS].reset_index(drop=True).copy()
    for j,c in enumerate(EXTRA):result[c]=values[:,j]
    result[LAST]=last
    counts={'target_rows':n,'history_rows':len(observations),'target_no_history_rows':n-hist_rows,'target_with_history_rows':hist_rows,'selected_observation_pairs':selected_count,
            'selected_adjustment_eligible_pairs':selected_eligible,'target_any_adjustment_eligible_rows':any_eligible,'target_all_adjustment_eligible_rows':all_eligible,
            'selected_nonzero_correction_pairs':int(nonzero_selected),'selected_peer_count_sum':selected_links}
    return result,counts


def f32_diagnostic(actual,expected):
    a,b=np.asarray(actual,dtype=np.float32),np.asarray(expected,dtype=np.float32)
    assert np.array_equal(np.isnan(a),np.isnan(b))
    finite=np.isfinite(a)&np.isfinite(b);aa,bb=a[finite],b[finite]
    ba,bbits=aa.view(np.uint32),bb.view(np.uint32)
    ba=np.where(aa==0,np.uint32(0),ba);bbits=np.where(bb==0,np.uint32(0),bbits)
    monotone=lambda bits:np.where((bits&np.uint32(0x80000000))!=0,~bits,bits|np.uint32(0x80000000)).astype(np.int64)
    return dict(finite_count=int(finite.sum()),different_cast_values=int(np.count_nonzero(aa!=bb)),maximum_cast_absolute_difference=float(abs(aa.astype(float)-bb.astype(float)).max(initial=0.)),maximum_ulp_distance=int(abs(monotone(ba)-monotone(bbits)).max(initial=0)),diagnostic_only=True)
