import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

PATH=Path(__file__).resolve().parents[1]/"roi_explore/style_unification_replay_20261103/run.py"
spec=importlib.util.spec_from_file_location("style_replay_test",PATH)
replay=importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


def fixture():
    ids=["202605010101","202608010101","202608020101","202608020201"]
    races=pd.DataFrame({"race_id":ids,"race_date":pd.to_datetime(["2026-06-20","2026-08-01","2026-08-15","2026-08-16"]),
        "distance":1600,"track_type":"turf","venue_code":"05","race_class":"未勝利"})
    rh=[]; rr=[]
    for rid in ids:
        for n,hid in enumerate(["a","b"],1):
            rh.append(dict(race_id=rid,horse_id=hid,horse_number=n,jockey_id=f"{n:05}",trainer_id=f"{n:05}",
                jockey_weight=55.,entry_status="started",running_style="追込"))
            rr.append(dict(race_id=rid,horse_id=hid,finish_order=float(n),last_3f=35.+n,result_status="finished",
                finish_time=pd.Timedelta(seconds=96+n),finish_time_diff=pd.Timedelta(seconds=n-1),corner_orders=[str(n)]))
    history=replay.full.normalize_frames(replay.style.Frames(races=races,race_horses=pd.DataFrame(rh),race_results=pd.DataFrame(rr)))
    target=pd.DataFrame([dict(race_id=ids[2],horse_id=h,horse_number=n,field_size=2,race_date="2026-08-15",
        distance=1600,track_type="turf",venue_code="05",race_class="未勝利",jockey_id=f"{n:05}",trainer_id=f"{n:05}",
        prev_running_style="追込",odds=3.+n,won=False,payout_yen=430 if n==1 else 0,post_time="2026-08-15T12:00:00+09:00")
        for n,h in enumerate(["a","b"],1)])
    lag=history.race_horses.merge(history.races[["race_id","race_date","track_type"]],on="race_id")
    unified,classification=replay.style.classify_frames(history)
    lag=replay.style.classify_lag_source(lag,classification)
    return history,unified,lag,target


def test_neutral_prev_parity_and_only_fixed_features_change():
    history,unified,lag,target=fixture()
    frames,provenance,report=replay.prepare_frame(history,unified,lag,target)
    pd.testing.assert_frame_equal(frames["original"][target.columns],target,check_exact=True)
    pd.testing.assert_frame_equal(frames["unified"][[c for c in target if c!="prev_running_style"]],
                                  target[[c for c in target if c!="prev_running_style"]],check_exact=True)
    assert frames["unified"].prev_running_style.tolist()==["先行","中団"]
    assert provenance.prev_source_date.eq(pd.Timestamp("2026-08-01")).all()
    assert report["neutral_prev_mismatches"]==0
    untouched=[c for c in replay.style.PACE if c not in replay.style.STYLE_PACE]
    pd.testing.assert_frame_equal(frames["original"][untouched],frames["unified"][untouched],check_exact=True)


def test_neutral_prev_mismatch_fails_before_scoring():
    history,unified,lag,target=fixture()
    target.loc[0,"prev_running_style"]="逃げ"
    with pytest.raises(ValueError,match="saved input A/A"):
        replay.prepare_frame(history,unified,lag,target)


def test_same_day_future_result_and_price_changes_cannot_change_inputs():
    history,unified,lag,target=fixture()
    first,_,_=replay.prepare_frame(history,unified,lag,target)
    changed=history.race_results.copy()
    mask=changed.race_id.isin(["202608020101","202608020201"])
    for i in changed.index[mask]:
        changed.at[i,"corner_orders"]=["1"]
    altered=replay.style.Frames(races=history.races,race_horses=history.race_horses,race_results=changed)
    altered_unified,classification=replay.style.classify_frames(altered)
    other_lag=replay.style.classify_lag_source(lag[replay.KEYS+["race_date","track_type","running_style"]],classification)
    target=target.assign(odds=999.,payout_yen=0,won=True)
    second,_,_=replay.prepare_frame(altered,altered_unified,other_lag,target)
    for label in first:
        pd.testing.assert_frame_equal(first[label][replay.style.PACE+["prev_running_style"]],
                                      second[label][replay.style.PACE+["prev_running_style"]],check_exact=True)


def test_latest_missing_style_remains_missing_without_backtracking():
    _,_,lag,target=fixture()
    lag.loc[lag.race_id.eq("202608010101"),"unified_style"]=None
    out=replay.style.previous_style(lag,target,value="unified_style")
    assert out.prev_running_style.isna().all()
    assert out.prev_source_race_id.eq("202608010101").all()


def test_official_winner_accuracy_one_day_null_and_zero_bets():
    _,_,_,frame=fixture()
    for arm in replay.ARMS:
        frame[arm+"_p"]=[.6,.4]
        frame[arm+"_ev"]=[1.,1.]
    report=replay.evaluate(frame)
    for arm in replay.ARMS:
        assert report["accuracy"][arm]["winner_nll"]==pytest.approx(-np.log(.6))
        assert report["accuracy"][arm]["brier"]==pytest.approx(.32)
        assert report["accuracy"][arm]["top1_accuracy"]==1.
        assert report["accuracy"][arm]["ece"]==pytest.approx(.4)
        assert report["policies"]["flat100"]["arms"][arm]["roi"] is None
    for pair in report["nll_candidate_minus_control"].values():
        assert pair["ci95"] is None and pair["family95_ci"] is None


def test_top1_ties_use_horse_number_then_id():
    _,_,_,frame=fixture()
    frame[replay.ARMS[0]+"_p"]=[.5,.5]
    stats,_=replay.accuracy(frame.iloc[::-1].reset_index(drop=True),replay.ARMS[0])
    assert stats["top1_accuracy"]==1


def test_delta_flat_pool_accepts_japanese_and_english_surfaces_without_rewriting():
    history,_,_,_=fixture()
    history.races.loc[:,"race_date"]=pd.Timestamp("2026-08-01")
    history.races.loc[:,"track_type"]=["芝","ダ","turf","障"]
    out=replay.delta_lag_source(history)
    assert len(out)==6
    assert set(out.track_type)=={"芝","ダ","turf"}
    assert "202608020201" not in set(out.race_id)
