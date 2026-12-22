"""Independent replay of candidate production inference against archived research folds and 90m receipts.

The 90-minute canaries validate calculation and input timing only. They are neither actual
10:00 decisions nor independent evidence of betting or model accuracy.
"""
from pathlib import Path
import datetime as dt
import numpy as np
import pandas as pd
from scripts import jrdb_pedigree_41_inference as I, jrdb_pedigree_41_staging as S
from scripts import jrdb_pedigree_41_candidate_input as L, jrdb_pedigree_300_contexts as R

C=R.C
ROOT=C.ROOT
OUT=ROOT/'artifacts/sk-10am-pedigree-41-independent-replay-20261128'
KEYS=I.KEYS

def starts(frame):
    r=frame.race_id.to_numpy(); return np.r_[0,np.flatnonzero(r[1:]!=r[:-1])+1]

def run():
    OUT.mkdir(parents=True,exist_ok=True,mode=0o700)
    reg=C.sealed(C.read(R.OUT/'registration.json'),'registration_sha')
    trial=C.sealed(C.read(R.OUT/'trials/041.json'),'trial_sha')
    stage=C.sealed(C.read(S.OUT/'manifest.json'),'manifest_sha')
    assert trial['registration_sha']==reg['registration_sha'] and trial['round']==41
    panel=pd.read_parquet(R.prior.winner.verified(reg['panel']))
    feature=pd.read_parquet(R.prior.winner.verified(reg['pedigree']),columns=KEYS+['pp_sire_clock_turf_long'])
    panel=panel.merge(feature,on=KEYS,how='left',validate='one_to_one',sort=False,indicator=True)
    assert panel._merge.eq('both').all()
    panel=panel.sort_values(['race_date','race_id','horse_number'],kind='stable').reset_index(drop=True)
    fold_results=[]
    for fold in trial['folds']:
        assert fold['status']=='OK' and fold['train_last']<f"{fold['year']}-01-01"
        subset=panel.loc[panel.year.eq(fold['year'])].copy().reset_index(drop=True)
        inp=subset[KEYS].assign(p_raw=subset.current.to_numpy(float))
        features=subset[KEYS].assign(candidate_sire_turf_long=subset.pp_sire_clock_turf_long.to_numpy(float))
        actual,audit=I.apply(inp,features,{'fold':fold})
        raw=features.candidate_sire_turf_long.to_numpy(float); z=np.zeros(len(raw)); valid=np.isfinite(raw)
        z[valid]=np.clip((raw[valid]-fold['mean'])/fold['scale'],-4,4)
        expected=R.predict(inp.p_raw.to_numpy(float),z,starts(inp),fold['coefficient'])
        error=float(np.max(np.abs(actual.p_raw.to_numpy()-expected)))
        score=R.metrics(subset,actual.p_raw.to_numpy(float))
        expected_score=fold['candidate']
        errors={k:abs(score[k]-expected_score[k]) for k in ('nll','logloss','brier','ece')}
        assert not audit['fallback_race_ids'] and error<1e-12 and max(errors.values())<1e-12,(fold['year'],audit,error,errors)
        fold_results.append({'year':fold['year'],'races':int(subset.race_id.nunique()),'starters':len(subset),'feature_nonmissing':int(valid.sum()),'max_probability_error':error,'metric_abs_error':errors,'fallback_races':0})
    # Regenerate 2026 target profile using deployable staged totals and horse exclusions.
    year=panel.loc[panel.year.eq(2026)].copy().reset_index(drop=True)
    keys=pd.read_parquet(R.prior.winner.verified(stage['pins']['keys']))[['race_date','horse_id','sire']]
    year=year.merge(keys,on=['race_date','horse_id'],how='left',validate='many_to_one',sort=False)
    totals=pd.read_parquet(R.prior.winner.verified(stage['sire_totals']))
    individuals=pd.read_parquet(R.prior.winner.verified(stage['horse_contributions']))
    from_staged=S.values(year,totals,individuals); original=year.pp_sire_clock_turf_long.to_numpy()
    assert np.allclose(from_staged,original,rtol=1e-6,atol=1e-7,equal_nan=True)
    # Real archived forecasts use 90-minute odds. This is a post-hoc software canary.
    settings=C.read(ROOT/'config/jrdb-morning184-20261128.json'); config=C.read(settings['model_config_path'])
    day=dt.date(2026,11,28); jst=dt.timezone(dt.timedelta(hours=9)); morning=ROOT/'artifacts/jrdb-morning184/runs/2026-11-28/morning/collector/entry-manifest.json'
    cutoff=dt.datetime.combine(day,dt.time(10),jst)
    features,proof=L.build(day,cutoff,morning,config['entry_receipts'][day.isoformat()]); ukc_at=dt.datetime.fromisoformat(proof['observed_at'])
    entry=C.read(config['entry_receipts'][day.isoformat()]['path']); posts={r['race_id']:dt.datetime.fromisoformat(r['post_time']) for r in entry['native_rows']}
    folder=ROOT/'artifacts/source-exclusive180/service/2026-11-28/automatic184'; live=[]
    for path in sorted(folder.glob('prediction-*-90/compute-receipt.json')):
        data=C.sealed(C.read(path),'receipt_sha'); rid=data['race_id']; when=dt.datetime.fromisoformat(data['computed_at'].replace('Z','+00:00'))
        if data['prediction_audit'].get('head')!='winSK204' or not ukc_at<=when<posts[rid]:continue
        frame=pd.DataFrame(data['predictions'])[KEYS+['p_raw']]
        selected=features.loc[features.race_id.eq(rid),KEYS+['candidate_sire_turf_long']]
        if set(frame.horse_id)!=set(selected.horse_id):continue
        actual,audit=I.apply(frame,selected,stage)
        assert abs(actual.p_raw.sum()-frame.p_raw.sum())<1e-12 and not audit['fallback_race_ids']
        live.append({'race_id':rid,'starters':len(frame),'nonmissing':audit['feature_nonmissing'],'computed_at':data['computed_at'],'source_receipt_sha':data['receipt_sha'],'max_probability_change':float(np.max(np.abs(actual.p_raw-frame.p_raw)))})
    assert live, 'NO_VALID_REAL_PREPOST_90M_CANARIES'
    report={'status':'REPLAYED','code':S.reference(Path(__file__).resolve()),'inference':S.reference(Path(I.__file__).resolve()),'training_registration':S.reference(R.OUT/'registration.json'),
        'trial':S.reference(R.OUT/'trials/041.json'),'stage':S.reference(S.OUT/'manifest.json'),'folds':fold_results,
        'staged_2026_replayed_rows':len(year),'staged_2026_nonmissing':int(np.isfinite(original).sum()),
        'live_90m_canaries':live,'live_ukc_proof':proof,
        'limitations':['Historical UKC receipt availability unresolved','2024-2026 used in prior selection','90-minute canaries are retrospective calculations and do not prove 10:00 production output'],
        'production_activated':False}
    C.write(OUT/'report.json',C.seal(report,'report_sha'),immutable=True)
    print('folds',fold_results,flush=True);print('live_90m_canary_races',len(live),'starters',sum(x['starters'] for x in live),'nonmissing',sum(x['nonmissing'] for x in live),flush=True)
    print('report',OUT/'report.json',flush=True)

if __name__=='__main__':
    with C.lock(OUT/'replay.lock'):run()
