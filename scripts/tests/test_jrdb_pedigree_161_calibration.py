import numpy as np
from scripts import jrdb_pedigree_161_calibration as calibration


def test_temperature_retains_each_original_race_mass_and_identity():
    base=np.array([.4,.5,.2,.3,.6]);starts=np.array([0,2])
    actual=calibration.calibrate(base,starts,1.1)
    np.testing.assert_allclose(np.add.reduceat(actual,starts),np.add.reduceat(base,starts),rtol=0,atol=1e-14)
    np.testing.assert_allclose(calibration.calibrate(base,starts,1.0),base,rtol=0,atol=1e-14)


def test_calibration_fallback_preserves_race_with_probability_above_one():
    base=np.array([.98,.2]);starts=np.array([0])
    result=calibration.calibrate(base,starts,1.4)
    np.testing.assert_array_equal(result,base)


def test_live_hook_keeps_41_when_baseline_was_not_processed():
    import datetime as dt
    import pandas as pd
    from scripts import jrdb_10am_purchase_live as live
    frame=pd.DataFrame({'race_id':['race'],'p_raw':[.5]})
    day=dt.date(2026,11,28);cutoff=dt.datetime(2026,11,28,10,tzinfo=live.JST)
    result,audit=live.adjusted_pedigree161_prediction({'pedigree161':{}},frame,{'pedigree41':{'status':'INPUT_FALLBACK'}},{},day,cutoff)
    assert result is frame and audit['pedigree161']['status']=='BASE_41_FALLBACK'
    result,audit=live.adjusted_pedigree161_prediction({'pedigree161':{}},frame,{'pedigree41':{'status':'PROCESSED','fallback_race_ids':['race']}},{},day,cutoff)
    assert result is frame and audit['pedigree161']['status']=='BASE_41_FALLBACK'


def test_unconfigured_hook_is_noop():
    import datetime as dt
    import pandas as pd
    from scripts import jrdb_10am_purchase_live as live
    frame=pd.DataFrame({'race_id':['race'],'p_raw':[.5]})
    out,audit=live.adjusted_pedigree161_prediction({},frame,{}, {},dt.date(2026,11,28),dt.datetime(2026,11,28,10,tzinfo=live.JST))
    assert out is frame and audit=={}
