"""Independent full-graph and all-target clock reconstruction before main fits."""
from common import OWN,ROOT,OUT,OLD,sha,read,write,verify,sources,begin,close,failure
import numpy as np
import pandas as pd
from features_oracle import annotate,build,f32_diagnostic,EXTRA,LAST,KEYS,PRIOR_COLUMNS,CLOCK_COLUMNS

COHORTS={'long':('prepared-input.parquet',918187,64701),'judged389':('replay-judged389.parquet',5254,389),'nearpost21':('replay-nearpost21.parquet',265,21)}


def preserved(old,new):
    pd.testing.assert_frame_equal(old.reset_index(drop=True),new[old.columns].reset_index(drop=True),check_exact=True)
    for c in old:
        if old[c].dtype.kind in 'fc':assert old[c].to_numpy().tobytes()==new[c].to_numpy().tobytes(),c


def compare_columns(actual,expected):
    assert actual.columns.tolist()==expected.columns.tolist()
    assert len(actual)==len(expected)
    differences={}
    for c in actual:
        a,b=actual[c],expected[c]
        np.testing.assert_array_equal(a.isna().to_numpy(),b.isna().to_numpy(),err_msg=c)
        known=a.notna().to_numpy()
        if pd.api.types.is_datetime64_any_dtype(a.dtype):
            np.testing.assert_array_equal(pd.to_datetime(a).to_numpy('datetime64[ns]'),pd.to_datetime(b).to_numpy('datetime64[ns]'),err_msg=c)
        elif a.dtype.kind=='f':
            aa,bb=a.to_numpy(float),b.to_numpy(float)
            error=float(abs(aa[known]-bb[known]).max(initial=0.))
            assert error<=1e-10,(c,error)
            differences[c]={'maximum_float64_absolute_difference':error,**f32_diagnostic(aa,bb)}
        else:
            np.testing.assert_array_equal(a.to_numpy(object)[known],b.to_numpy(object)[known],err_msg=c)
    return differences


def main():
    prep=read(OUT/'prepare-protocol.json')
    inputs=[ROOT/n for n in prep['input_and_source_sha256']]+[OUT/n for n in read(OUT/'prepare-output-sha256.json')]
    inputs += [OUT/'prepare-output-sha256.json',OWN/'selftest.json']
    dest,bindings,started=begin('preflight',inputs)
    try:
        assert read(OWN/'selftest.json')['status']=='PASS'
        verify(prep['input_and_source_sha256']);verify(read(OUT/'prepare-output-sha256.json'),OUT)
        complete=read(OLD/'completion-validation.json')
        assert complete['status']==complete['independent_full']==complete['independent_preflight']=='PASS'
        verify(read(OLD/'completion-output-sha256.json'));verify(read(OLD/'protocol.json')['input_and_source_sha256'])
        original=pd.read_parquet(OLD/'observations-corrected.parquet');meta=pd.read_parquet(OLD/'history-class-metadata.parquet')
        saved=pd.read_parquet(OUT/'observations-enriched.parquet')
        assert len(original)==747430 and len(meta)==68498
        expected,obs_counts=annotate(original,meta)
        preserved(original,saved)
        graph_differences=compare_columns(saved,expected)
        for name,columns in [('prior-ability-graph.parquet',PRIOR_COLUMNS),('clock-revaluation-graph.parquet',CLOCK_COLUMNS)]:
            graph=pd.read_parquet(OUT/name)
            compare_columns(graph,expected[columns])
            compare_columns(graph,saved[columns])
        zero=saved.oc_correction.to_numpy(float)==0
        assert saved.loc[zero,'oc_revalued_z'].to_numpy(float).tobytes()==original.loc[zero,'spdfig_z'].to_numpy(float).tobytes()
        assert np.array_equal(saved.oc_eligible.to_numpy(bool),saved.oc_peer_count.to_numpy(int)>=3)
        assert (saved.oc_revalued_z.abs()<=7).all()
        for c in ['oc_prior_last_date','oc_peer_prior_last_date','oc_prior1_date','oc_prior2_date','oc_prior3_date']:
            present=saved[c].notna()
            assert (pd.to_datetime(saved.loc[present,c]).to_numpy('datetime64[ns]')<pd.to_datetime(saved.loc[present,'race_date']).to_numpy('datetime64[ns]')).all()
        reports={};summary=read(OUT/'input-summary.json')
        assert summary['observation_audit']==obs_counts,(summary['observation_audit'],obs_counts)
        for cohort,(filename,rows,races) in COHORTS.items():
            old=pd.read_parquet(OLD/filename);frame=pd.read_parquet(OUT/filename)
            assert len(frame)==rows and frame.race_id.nunique()==races
            preserved(old,frame);assert frame.columns.tolist()==old.columns.tolist()+EXTRA+[LAST]
            target_expected,counts=build(expected,frame)
            actual=frame[KEYS+EXTRA+[LAST]]
            differences=compare_columns(actual,target_expected)
            assert all(frame[c].dtype==np.dtype('float64') for c in EXTRA)
            present=frame[LAST].notna()
            assert (pd.to_datetime(frame.loc[present,LAST]).to_numpy('datetime64[ns]')<pd.to_datetime(frame.loc[present,'race_date']).to_numpy('datetime64[ns]')).all()
            assert summary['cohorts'][cohort]['feature_audit']==counts,(cohort,summary['cohorts'][cohort]['feature_audit'],counts)
            if cohort!='long':
                assert frame.y_win.eq(frame.payout_yen.gt(0).astype(int)).all() and frame.groupby('race_id').y_win.sum().eq(1).all()
                if cohort=='nearpost21':assert not frame.complete_results.fillna(False).any() and frame[['y_top2','y_top3']].isna().all().all()
            reports[cohort]={'rows':rows,'races':races,'old_all_columns_bits_unchanged':True,'counts':counts,'differences':differences}
            print(f'independent_opposition_clock_features cohort={cohort} rows={rows}',flush=True)
        result=close(dest,bindings,started,{'observations':len(expected),'metadata_rows':len(meta),'enriched_observations_verified':True,
            'prior_source_slots_verified':3,'clock_graphs_verified':2,'observation_counts':obs_counts,'graph_differences':graph_differences,
            'cohorts':reports,'strict_S_before_R_before_T':True,'focal_exclusion_verified':True,'true_zero_correction_bitcopy_rows':int(zero.sum()),
            'float32_agreement_is_diagnostic_only':True,'oldV_provenance_verified':True})
        write(OWN/'preflight.json',{'status':'PASS','result_sha256':sha(dest/'result.json'),'output_sha256':sha(dest/'output-sha256.json'),'rows':{c:v['rows'] for c,v in reports.items()},'new_fits':0})
        write(OWN/'source-sha256.json',{str(p.relative_to(ROOT)):sha(p) for p in sources()})
        return result
    except BaseException as error:
        failure(dest,started,error)
        raise

if __name__=='__main__':main()
