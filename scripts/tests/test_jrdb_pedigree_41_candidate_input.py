import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scripts import jrdb_pedigree_41_candidate_input as candidate
from scripts import jrdb_pedigree_41_staging as staging


def test_profile_excludes_target_horse_and_preserves_missingness():
    target = pd.DataFrame({'sire':['A','A','B'], 'horse_id':['h1','other','h3']})
    totals = pd.DataFrame({'sire':['A','B'],'sum':[6.,2.],'count':[2,1]})
    individuals = pd.DataFrame({'sire':['A','A','B'],'horse_id':['h1','h2','h3'],'value':[2.,4.,2.]})
    output = staging.values(target,totals,individuals)
    np.testing.assert_allclose(output[:2],[4/11,6/12],rtol=1e-6)
    assert np.isnan(output[2])


def test_morning_ukc_requires_capture_before_cutoff():
    root=candidate.C.ROOT
    manifest=root/'artifacts/jrdb-morning184/runs/2026-11-28/morning/collector/entry-manifest.json'
    config=root/'config/jrdb-morning184-20261128.json'
    if not manifest.exists() or not config.exists() or not (staging.OUT/'manifest.json').exists(): pytest.skip('local archived receipt unavailable')
    settings=candidate.C.read(config); activation=candidate.C.read(settings['model_config_path']); day=dt.date(2026,11,28)
    ref=activation['entry_receipts'][day.isoformat()]
    with pytest.raises(candidate.C.AutomationNotReady,match='PEDIGREE_UKC_TIME_INVALID'):
        candidate.build(day,dt.datetime(2026,11,28,7,0,tzinfo=dt.timezone(dt.timedelta(hours=9))),manifest,ref)
    frame,proof=candidate.build(day,dt.datetime(2026,11,28,10,0,tzinfo=dt.timezone(dt.timedelta(hours=9))),manifest,ref)
    assert len(frame)==proof['rows']==338 and proof['sire_matched']==338
    assert proof['status']=='PREPOST_UKC_VERIFIED'
    assert proof['historical_ukc_earliest_availability_proven'] is False


def test_inference_preserves_mass_and_missing_feature_has_zero_adjustment():
    from scripts import jrdb_pedigree_41_inference as inference
    frame = pd.DataFrame({'race_id':['r','r'],'horse_id':['h1','h2'],
                          'race_date':['2026-11-28']*2,'p_raw':[.4,.5]})
    inputs = frame[['race_id','horse_id','race_date']].assign(candidate_sire_turf_long=[1.,np.nan])
    manifest = {'fold':{'status':'OK','mean':0.,'scale':1.,'coefficient':.1}}
    result,audit = inference.apply(frame,inputs,manifest)
    assert np.isclose(result.p_raw.sum(),frame.p_raw.sum())
    assert result.p_raw.iloc[0] > frame.p_raw.iloc[0]
    assert audit['feature_nonmissing']==1 and not audit['fallback_race_ids']


def test_optional_hook_does_not_change_unapproved_or_fallback_baseline():
    from scripts import jrdb_10am_purchase_live as live
    frame = pd.DataFrame({'race_id':['r'], 'p_raw':[.5]})
    day = dt.date(2026,11,28); cutoff = dt.datetime(2026,11,28,10,tzinfo=dt.timezone(dt.timedelta(hours=9)))
    result,audit=live.adjusted_pedigree_prediction({},frame,{}, {},day,cutoff)
    assert result is frame and audit=={}
    result,audit=live.adjusted_pedigree_prediction({'pedigree41':{}},frame,{'winner_adjustment':{'status':'BASE_CALIBRATION_FALLBACK'}},{},day,cutoff)
    assert result is frame and audit['pedigree41']['status']=='BASE_WINNER_FALLBACK'


def test_release_rejects_candidate_without_complete_adoption_audit(tmp_path, monkeypatch):
    from scripts import jrdb_10am_purchase_live as live
    from scripts import jrdb_pedigree_41_inference as inference
    from scripts import jrdb_dam_phenotype_features as dam, jrdb_maternal_clock_features as maternal
    stage_path=candidate.C.ROOT/'artifacts/sk-10am-pedigree-41-conservative-20261128/manifest.json'
    if not stage_path.exists() or not live.RELEASE.exists(): pytest.skip('local staged release unavailable')
    stage=candidate.C.read(stage_path)
    audit_path=tmp_path/'availability.json'
    candidate.C.write(audit_path,candidate.C.seal({'status':'VERIFIED','stage_sha':stage['manifest_sha']},'audit_sha'))
    release=candidate.C.read(live.RELEASE)
    release['pedigree41']={'candidate_input':live.ref(Path(candidate.__file__)),'inference':live.ref(Path(inference.__file__)),
                           'staging':live.ref(Path(staging.__file__)),'stage':live.ref(stage_path),
                           'identity_dependencies':[live.ref(Path(dam.__file__)),live.ref(Path(maternal.__file__))],
                           'adoption_audit':{'path':str(audit_path)},'year':2026}
    release.pop('release_sha',None); release_path=tmp_path/'release.json'
    candidate.C.write(release_path,candidate.C.seal(release,'release_sha'))
    monkeypatch.setattr(live,'RELEASE',release_path)
    monkeypatch.setattr(live,'verify',lambda ref: Path(ref['path']))
    with pytest.raises(candidate.C.AutomationNotReady,match='PEDIGREE41_ADOPTION_AUDIT_INVALID'):
        live.load_release()
