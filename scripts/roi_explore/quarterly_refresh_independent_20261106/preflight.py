"""Independently check unchanged frames, quarter routes and all31 prior-only splits."""
from common import OWN,ROOT,OUT,OLD,sha,read,write,verify,sources,begin,close,failure
import hashlib
import json
import numpy as np
import pandas as pd
from features_oracle import (YEARS,SEEDS,MAIN,ANNUAL,JULY,KEYS,train_slice,target_slice,
    category_maps,weight_vector,key_sha,route,next_quarter,STATIC)

COHORTS={'long':('prepared-input.parquet',918187,64701),'judged389':('replay-judged389.parquet',5254,389),'nearpost21':('replay-nearpost21.parquet',265,21)}
BASE=ROOT/'artifacts/143-existing-feature-roi'


def preserved(old,new):
    pd.testing.assert_frame_equal(old.reset_index(drop=True),new.reset_index(drop=True),check_exact=True)
    for c in old:
        if old[c].dtype.kind in 'fc': assert old[c].to_numpy().tobytes()==new[c].to_numpy().tobytes(),c


def summary(frame):
    days=pd.to_datetime(frame.race_date)
    return {'rows':len(frame),'races':int(frame.race_id.nunique()),'days':int(days.nunique()),
        'min_date':None if frame.empty else days.min().date().isoformat(),'max_date':None if frame.empty else days.max().date().isoformat(),'key_sha256':key_sha(frame)}


def design(data,numeric,categorical,maps):
    values=[data[numeric].to_numpy(np.float32,copy=True)]
    values.extend(data[c].astype('string').map(maps[c]).to_numpy(np.float32,na_value=np.nan) for c in categorical)
    return np.column_stack(values)


def main():
    prep=read(OUT/'prepare-protocol.json')
    inputs=[ROOT/n for n in prep['input_and_source_sha256']]+[OUT/n for n in read(OUT/'prepare-output-sha256.json')]
    inputs += [OUT/'prepare-output-sha256.json',OWN/'selftest.json']
    dest,bindings,started=begin('preflight',inputs)
    try:
        assert read(OWN/'selftest.json')['status']=='PASS'
        verify(prep['input_and_source_sha256']);verify(read(OUT/'prepare-output-sha256.json'),OUT)
        complete=read(OLD/'completion-validation.json');assert complete['status']==complete['independent_full']==complete['independent_preflight']=='PASS'
        verify(read(OLD/'completion-output-sha256.json'));verify(read(OLD/'protocol.json')['input_and_source_sha256'])
        frames={};reports={};material=read(OUT/'input-summary.json')
        for cohort,(filename,rows,races) in COHORTS.items():
            assert sha(OLD/filename)==sha(OUT/filename)
            old=pd.read_parquet(OLD/filename);frame=pd.read_parquet(OUT/filename)
            preserved(old,frame);assert len(frame)==rows and frame.race_id.nunique()==races
            assert pd.to_datetime(frame.race_date).dt.year.eq(frame.year).all()
            if cohort!='long':
                assert frame.y_win.eq(frame.payout_yen.gt(0).astype(int)).all() and frame.groupby('race_id').y_win.sum().eq(1).all()
                if cohort=='nearpost21': assert not frame.complete_results.fillna(False).any() and frame[['y_top2','y_top3']].isna().all().all()
            else: assert frame.groupby('race_id').won.sum().eq(1).all()
            target=frame.loc[frame.year.isin(YEARS)].reset_index(drop=True) if cohort=='long' else frame
            actual=pd.read_parquet(OUT/f'model-routing-{cohort}.parquet');expected=route(target,replay=cohort!='long')
            pd.testing.assert_frame_equal(actual,expected,check_exact=True)
            assert actual.groupby('race_id').model_cutoff.nunique().eq(1).all()
            frames[cohort]=frame;reports[cohort]={**summary(frame),'old_all_columns_bits_unchanged':True,'parquet_byte_equal':True,'routing_all_rows_equal':True}
        frame=frames['long'];assert summary(frame)['min_date']=='2007-01-06' and summary(frame)['max_date']=='2026-06-21'
        assert material['evaluation']==summary(frame.loc[frame.year.isin(YEARS)].reset_index(drop=True))
        schedule=read(OUT/'cutoff-schedule.json');assert set(schedule['cutoffs'])==set(MAIN+ANNUAL+(JULY,))
        assert schedule['main_new_fits']==66 and schedule['replay_new_fits']==3 and not schedule['october2026_update_verified']
        oof=pd.read_parquet(BASE/'weights.parquet',columns=KEYS+['p_oof','oof_train_through'])
        reference=read(BASE/'weighted_models/seed_01/year_2026/weighted_baseline/feature_spec.json');cats=reference['cats'];nums=reference['features']+STATIC
        proof=read(OUT/'annual-reuse-proof.json');assert proof['status']=='PASS' and len(proof['matched_annual_receipt_sha256'])==48
        expected_receipts={str((BASE/'weighted_models'/f'seed_{s:02}'/f'year_{y}'/'weighted_baseline/receipt.json').relative_to(ROOT)) for y in YEARS for s in SEEDS}
        expected_receipts|={str((OLD/'fits'/f'year_{y}'/'variant'/f'seed_{s:02}/receipt.json').relative_to(ROOT)) for y in YEARS for s in SEEDS}
        assert set(proof['matched_annual_receipt_sha256'])==expected_receipts;verify(proof['matched_annual_receipt_sha256'])
        cutoffs={}
        for cutoff in ANNUAL+MAIN+(JULY,):
            train=train_slice(frame,cutoff);maps=category_maps(train,cats);weights,info=weight_vector(train,oof)
            saved=schedule['cutoffs'][cutoff];assert saved['train']==summary(train)
            assert saved['next_quarter']==next_quarter(cutoff) and train.race_date.max()<cutoff
            target=pd.concat([frames['judged389'],frames['nearpost21']],ignore_index=True) if cutoff==JULY else target_slice(frame,cutoff)
            assert saved['target']==summary(target)
            if cutoff==JULY:
                assert str(train.race_date.max())=='2026-06-21' and (weights[train.year.eq(2026)]==1).all()
            if cutoff in ANNUAL:
                year=int(cutoff[:4]);p=proof['years'][str(year)]
                preserved(train,frame.loc[frame.year.lt(year)].reset_index(drop=True));assert p['train']==summary(train) and p['maps']==maps
                # Compare exact hash of an independently assembled float32 design.
                matrix=design(train,nums,cats,maps);digest=hashlib.sha256(memoryview(np.ascontiguousarray(matrix))).hexdigest();del matrix
                assert p['float32_design_sha256']==p['original_float32_design_sha256']==digest
                assert p['weight_info']==info and p['weight_vector_byte_equal']
                for seed in SEEDS:
                    folder=OLD/'fits'/f'year_{year}'/'variant'/f'seed_{seed:02}'
                    receipt=read(folder/'receipt.json');spec=read(folder/'feature_spec.json')
                    assert spec['cat_maps']==maps and spec['features']==nums and spec['cats']==cats
                    assert receipt['weight_info']==info and receipt['train_key_sha256']==key_sha(train)
                    assert spec['weight_vector_sha256']==info['vector_sha256']
                    verify(receipt['hashes'],folder)
                    old=BASE/'weighted_models'/f'seed_{seed:02}'/f'year_{year}'/'weighted_baseline'
                    assert read(old/'feature_spec.json')['cat_maps']==maps and read(old/'receipt.json')['recipe']['weights']['vector_sha256']==info['vector_sha256']
            cutoffs[cutoff]={'train':summary(train),'target':summary(target),'weight_info':info,'maps_sha256':hashlib.sha256(json.dumps(maps,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest(),'maps':maps}
            print(f'independent_quarterly_preflight cutoff={cutoff}',flush=True)
        result=close(dest,bindings,started,{'cohorts':reports,'cutoffs':cutoffs,'all31_splits_and_routes_verified':True,'Jan8_design_and_weight_identity':True,'matched_annual_receipts_verified':48,'new_features':0,'oldV_provenance_verified':True})
        write(OWN/'preflight.json',{'status':'PASS','result_sha256':sha(dest/'result.json'),'output_sha256':sha(dest/'output-sha256.json'),'rows':{c:v['rows'] for c,v in reports.items()},'new_fits':0})
        write(OWN/'source-sha256.json',{str(p.relative_to(ROOT)):sha(p) for p in sources()})
        return result
    except BaseException as error:
        failure(dest,started,error);raise

if __name__=='__main__':main()
