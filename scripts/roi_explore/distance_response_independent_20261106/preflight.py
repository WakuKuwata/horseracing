"""Independent all-row descriptor reconstruction, before 24 candidate model fits."""
from common import OWN,ROOT,OUT,OLD,sha,read,write,verify,sources,begin,close,failure
import numpy as np
import pandas as pd
from features_oracle import build,canon_surface,f32_diagnostic,EXTRA,LAST,KEYS

COHORTS={'long':('prepared-input.parquet',918187,64701),
         'judged389':('replay-judged389.parquet',5254,389),
         'nearpost21':('replay-nearpost21.parquet',265,21)}


def preserved(old,new):
    pd.testing.assert_frame_equal(old,new[old.columns],check_exact=True)
    for c in old:
        if old[c].dtype.kind in 'fc':assert old[c].to_numpy().tobytes()==new[c].to_numpy().tobytes(),c


def main():
    prep=read(OUT/'prepare-protocol.json')
    inputs=[ROOT/n for n in prep['input_and_source_sha256']]
    inputs += [OUT/n for n in read(OUT/'prepare-output-sha256.json')]
    inputs += [OUT/'prepare-output-sha256.json',OWN/'selftest.json']
    dest,bindings,started=begin('preflight',inputs)
    try:
        assert read(OWN/'selftest.json')['status']=='PASS'
        verify(prep['input_and_source_sha256'])
        verify(read(OUT/'prepare-output-sha256.json'),OUT)
        complete=read(OLD/'completion-validation.json')
        assert complete['status']==complete['independent_full']==complete['independent_preflight']=='PASS'
        verify(read(OLD/'completion-output-sha256.json'))
        verify(read(OLD/'protocol.json')['input_and_source_sha256'])
        original=pd.read_parquet(OLD/'observations-corrected.parquet')
        meta=pd.read_parquet(OLD/'history-class-metadata.parquet')
        saved=pd.read_parquet(OUT/'observations-enriched.parquet')
        assert len(original)==747430 and len(meta)==68498 and not meta.race_id.duplicated().any()
        joined=original.merge(meta[['race_id','race_date','track_type','distance']],on='race_id',suffixes=('','_metadata'),how='left',validate='many_to_one',sort=False)
        np.testing.assert_array_equal(pd.to_datetime(joined.race_date).to_numpy('datetime64[ns]'),pd.to_datetime(joined.race_date_metadata).to_numpy('datetime64[ns]'))
        joined=joined.drop(columns='race_date_metadata')
        joined['distance_response_surface']=joined.track_type.map(canon_surface)
        preserved(original,saved)
        pd.testing.assert_frame_equal(saved,joined,check_exact=True)
        flat=joined.track_type.map(canon_surface).notna()
        assert np.isfinite(joined.loc[flat,'distance']).all() and joined.loc[flat,'distance'].gt(0).all()
        assert np.isfinite(joined.spdfig_z).all()
        reports={};summary=read(OUT/'input-summary.json')
        for cohort,(filename,rows,races) in COHORTS.items():
            old=pd.read_parquet(OLD/filename);frame=pd.read_parquet(OUT/filename)
            assert len(frame)==rows and frame.race_id.nunique()==races
            preserved(old,frame)
            assert set(frame)-set(old)==set(EXTRA+[LAST])
            expected,counts=build(joined,frame)
            pd.testing.assert_frame_equal(expected[KEYS],frame[KEYS],check_exact=True)
            differences={}
            for c in EXTRA:
                assert frame[c].dtype==np.dtype('float64')
                a,b=frame[c].to_numpy(float),expected[c].to_numpy(float)
                np.testing.assert_array_equal(np.isnan(a),np.isnan(b))
                finite=np.isfinite(a)&np.isfinite(b)
                error=float(np.max(abs(a[finite]-b[finite]),initial=0.))
                assert error<=1e-10,(cohort,c,error)
                differences[c]={'maximum_float64_absolute_difference':error,**f32_diagnostic(a,b)}
                assert not np.signbit(a[a==0]).any(),(c,'zero must be positive')
            np.testing.assert_array_equal(pd.to_datetime(frame[LAST]).to_numpy('datetime64[ns]'),expected[LAST].to_numpy('datetime64[ns]'))
            used=frame[LAST].notna()
            assert (pd.to_datetime(frame.loc[used,LAST]).to_numpy('datetime64[ns]')<pd.to_datetime(frame.loc[used,'race_date']).to_numpy('datetime64[ns]')).all()
            author=summary['cohorts'][cohort]['feature_audit']
            assert author==counts,(cohort,counts,author)
            if cohort!='long':
                assert frame.y_win.eq(frame.payout_yen.gt(0).astype(int)).all()
                assert frame.groupby('race_id').y_win.sum().eq(1).all()
                if cohort=='nearpost21':
                    assert not frame.complete_results.fillna(False).any()
                    assert frame[['y_top2','y_top3']].isna().all().all()
            reports[cohort]={'rows':rows,'races':races,'old_all_columns_bits_unchanged':True,'counts':counts,'differences':differences}
            print(f'independent_distance_response_features cohort={cohort} rows={rows}',flush=True)
        result=close(dest,bindings,started,{'observations':len(joined),'metadata_rows':len(meta),'enriched_observations_exact':True,
            'cohorts':reports,'strict_prior_same_surface':True,'float32_agreement_is_diagnostic_only':True,
            'global_target_trained_parameter_fits':0,'local_descriptor_solves_reconstructed':sum(v['counts']['rowwise_ridge_descriptor_solves'] for v in reports.values()),
            'oldV_provenance_verified':True})
        write(OWN/'preflight.json',{'status':'PASS','result_sha256':sha(dest/'result.json'),'output_sha256':sha(dest/'output-sha256.json'),
             'rows':{c:v['rows'] for c,v in reports.items()},'new_fits':0})
        write(OWN/'source-sha256.json',{str(p.relative_to(ROOT)):sha(p) for p in sources()})
        return result
    except BaseException as error:
        failure(dest,started,error)
        raise

if __name__=='__main__':main()
