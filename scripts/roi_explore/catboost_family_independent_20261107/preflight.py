"""Independent byte-identical inputs and yearly native-free training conversion proof."""
from common import OWN, ROOT, OUT, OLD, sha, read, write, verify, sources, begin, close, failure
import hashlib
import importlib.metadata as md
import numpy as np
import pandas as pd
from features_oracle import (RUNTIME, YEARS, SEEDS, KEYS, PARAMS, imports, schema,
    category_maps, matrix, lgb_matrix, train_slice, weight_vector, key_sha)

COHORTS = {'long': ('prepared-input.parquet',918187,64701),
    'judged389': ('replay-judged389.parquet',5254,389), 'nearpost21': ('replay-nearpost21.parquet',265,21)}


def preserved(left, right):
    pd.testing.assert_frame_equal(left, right, check_exact=True)
    for c in left:
        if left[c].dtype.kind in 'fc':
            assert left[c].to_numpy().tobytes() == right[c].to_numpy().tobytes(), c


def summary(frame):
    days = pd.to_datetime(frame.race_date)
    return {'rows':len(frame),'races':int(frame.race_id.nunique()),'days':int(days.nunique()),
        'min_date':days.min().date().isoformat(),'max_date':days.max().date().isoformat(),
        'key_sha256':key_sha(frame)}


def old_dir(year, seed):
    return OLD/'fits'/f'year_{year}'/'variant'/f'seed_{seed:02}'


def main():
    prep = read(OUT/'prepare-protocol.json')
    inputs = [ROOT/n for n in prep['input_and_source_sha256']] + [OUT/n for n in read(OUT/'prepare-output-sha256.json')]
    inputs += [OUT/'prepare-output-sha256.json',OWN/'selftest.json',RUNTIME/'runtime.json',RUNTIME/'site-sha256.json']
    dest, bindings, started = begin('preflight', inputs)
    try:
        assert read(OWN/'selftest.json')['status'] == 'PASS'
        verify(prep['input_and_source_sha256']); verify(read(OUT/'prepare-output-sha256.json'), OUT)
        complete = read(OLD/'completion-validation.json')
        assert complete['status'] == complete['independent_full'] == complete['independent_preflight'] == 'PASS'
        verify(read(OLD/'completion-output-sha256.json')); verify(read(OLD/'protocol.json')['input_and_source_sha256'])
        verify(read(RUNTIME/'site-sha256.json'))
        CB, LGB = imports()
        before = read(RUNTIME/'base-distributions-before.json')
        actual = {d.metadata['Name']:d.version for d in md.distributions(path=[str(ROOT/'training/.venv/lib/python3.12/site-packages')])}
        assert before == actual
        numeric, categorical = schema()
        frames = {}; cohorts = {}
        for name,(filename,rows,races) in COHORTS.items():
            assert sha(OUT/filename) == sha(OLD/filename)
            old, new = pd.read_parquet(OLD/filename), pd.read_parquet(OUT/filename)
            preserved(old,new)
            assert len(new)==rows and new.race_id.nunique()==races
            assert pd.to_datetime(new.race_date).dt.year.eq(new.year).all()
            if name=='long':
                assert new.groupby('race_id').won.sum().eq(1).all()
            else:
                assert new.y_win.eq(new.payout_yen.gt(0).astype(int)).all()
                assert new.groupby('race_id').y_win.sum().eq(1).all()
                if name=='nearpost21':
                    assert not new.complete_results.fillna(False).any() and new[['y_top2','y_top3']].isna().all().all()
            frames[name]=new; cohorts[name]={**summary(new),'parquet_byte_equal':True,'all_old_columns_bits_equal':True}
        frame=frames['long']; assert summary(frame)['min_date']=='2007-01-06' and summary(frame)['max_date']=='2026-06-21'
        evalframe=frame.loc[frame.year.isin(YEARS)].reset_index(drop=True)
        assert (len(evalframe),evalframe.race_id.nunique(),evalframe.race_date.nunique())==(343883,24855,807)
        proof=read(OUT/'annual-reuse-proof.json');assert proof['status']=='PASS' and set(proof['years'])=={str(y) for y in YEARS}
        oof=pd.read_parquet(ROOT/'artifacts/143-existing-feature-roi/weights.parquet',columns=KEYS+['p_oof','oof_train_through'])
        years={}
        for year in (2018,*YEARS):
            train=train_slice(frame,year)
            preserved(train,frame.loc[frame.year.lt(year)].reset_index(drop=True))
            assert train.race_date.max()<f'{year}-01-01'
            maps=category_maps(train,categorical); w,info=weight_vector(train,oof)
            x=matrix(train,maps,numeric,categorical)
            np.testing.assert_array_equal(x[numeric].to_numpy(),train[numeric].to_numpy(np.float32))
            assert x[numeric].to_numpy().tobytes()==train[numeric].to_numpy(np.float32).tobytes()
            lgbx=lgb_matrix(train,maps,numeric,categorical)
            assert lgbx[:,:len(numeric)].tobytes()==x[numeric].to_numpy().tobytes()
            for j,c in enumerate(categorical):
                assert x[c].eq('M').equals(pd.Series(np.isnan(lgbx[:,len(numeric)+j])))
                for token, code in maps[c].items():
                    mask=train[c].astype('string').eq(token).fillna(False).to_numpy(bool)
                    assert x.loc[mask,c].eq(f'C{code}').all()
            numericsha=hashlib.sha256(x[numeric].to_numpy().tobytes()).hexdigest()
            catsha=hashlib.sha256(x[categorical].to_csv(index=False).encode()).hexdigest()
            if year==2018:
                assert (w==1).all() and info['informative_rows']==0
            else:
                py=proof['years'][str(year)]
                assert py['maps']==maps and py['weight_info']==info
                assert py['train_rows']==len(train) and py['train_key_sha256']==key_sha(train)
                assert py['training_cutoff']==str(train.race_date.max())
                assert py['numeric_float32_sha256']==numericsha
                assert py['cb_categorical_tokens_sha256']==catsha
                assert py['category_cardinalities_plus_missing']=={c:len(maps[c])+1 for c in categorical}
                for seed in SEEDS:
                    folder=old_dir(year,seed);receipt=read(folder/'receipt.json');spec=read(folder/'feature_spec.json')
                    verify(receipt['hashes'],folder)
                    assert spec['features']==numeric and spec['cats']==categorical and spec['cat_maps']==maps
                    assert receipt['train_rows']==len(train) and receipt['train_key_sha256']==key_sha(train)
                    assert receipt['weight_info']==info and spec['weight_vector_sha256']==info['vector_sha256']
                    assert spec['training_cutoff']==str(train.race_date.max())
            years[str(year)]={'train':summary(train),'maps':maps,'weight_info':info,
                'numeric_float32_sha256':numericsha,'cb_categorical_tokens_sha256':catsha,
                'lgb_float32_design_sha256':hashlib.sha256(lgbx.tobytes()).hexdigest(),
                'one_hot_cardinality_plus_missing':{c:len(maps[c])+1 for c in categorical},
                'prior_only_vocab':True,'unknown_and_missing_same_M':True}
            print(f'independent_catboost_preflight year={year}',flush=True)
        result=close(dest,bindings,started,{'cohorts':cohorts,'years':years,'numeric':numeric,'categorical':categorical,
            'target_free_conversion_verified':True,'annual_V84_maps_weights_and_keys_verified':True,
            'base_distributions_unchanged':True,'runtime_versions':{'catboost':CB.__version__,'lightgbm':LGB.__version__},
            'requested_parameters':PARAMS,'new_features':0,'AA2018_neutral_weights_verified':True})
        write(OWN/'preflight.json',{'status':'PASS','result_sha256':sha(dest/'result.json'),
            'output_sha256':sha(dest/'output-sha256.json'),'new_fits':0})
        write(OWN/'source-sha256.json',{str(p.relative_to(ROOT)):sha(p) for p in sources()})
        return result
    except BaseException as error:
        failure(dest,started,error)
        raise


if __name__=='__main__':
    main()
