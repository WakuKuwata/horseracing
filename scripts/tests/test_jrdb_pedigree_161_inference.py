import datetime as dt
import numpy as np
import pandas as pd
import pytest
from scripts import jrdb_pedigree_161_inference as subject


def example():
    frame=pd.DataFrame({'race_id':['a','a','b','b'],'horse_id':['h1','h2','h3','h4'],
                        'race_date':['2026-11-28']*4,'p_raw':[.4,.5,.55,.48]})
    feature=frame[subject.KEYS].assign(safe_161_contrast=[1.,np.nan,-1.,.5])
    fold={'year':2026,'mean':0.,'scale':1.,'coefficient':.1}
    return frame,feature,{'fold':fold}


def test_model_preserves_each_race_mass_and_missing_is_neutral():
    frame,features,manifest=example(); out,audit=subject.apply(frame,features,manifest)
    np.testing.assert_allclose(out.groupby('race_id').p_raw.sum(),frame.groupby('race_id').p_raw.sum(),rtol=0,atol=1e-12)
    assert audit['feature_nonmissing']==3 and audit['fallback_race_ids']==[]
    assert out.p_raw.iloc[0]>frame.p_raw.iloc[0]


def test_rejects_wrong_fold_year_and_unmatched_field():
    frame,features,manifest=example();manifest['fold']['year']=2027
    with pytest.raises(subject.C.AutomationNotReady,match='PEDIGREE161_INPUT_INVALID'): subject.apply(frame,features,manifest)
    manifest['fold']['year']=2026
    with pytest.raises(subject.C.AutomationNotReady,match='PEDIGREE161_FIELD_UNMATCHED'): subject.apply(frame,features.iloc[:-1],manifest)


def test_build_rejects_different_41_stage():
    if not subject.STAGE.exists():pytest.skip('local stage is not available')
    with pytest.raises(subject.C.AutomationNotReady,match='PEDIGREE161_BASE_STAGE_DIFFERS'):
        subject.build(dt.date(2026,11,28),dt.datetime(2026,11,28,10,tzinfo=dt.timezone(dt.timedelta(hours=9))),
                      subject.ROOT/'unused.json',{},stage41_path=subject.STAGE)
