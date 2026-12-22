"""Independent frozen-output settlement audit; no DB/HTTP or model fitting."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
OUT = ROOT/'artifacts/highhit-forward-capture-independent-20261107/evaluation-score02'
CAP = ROOT/'artifacts/highhit-forward-capture-20261107/run02'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def stamp(v):
    value = dt.datetime.fromisoformat(v)
    assert value.tzinfo is not None
    return value


def write(p, v):
    with Path(p).open('x') as f:
        json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')


def same(x,y):
    if y is None:
        assert x is None
    elif isinstance(y,(float,np.floating)):
        assert x is not None and np.isclose(x,y,rtol=0,atol=1e-12),(x,y)
    else:
        assert x == y,(x,y)


def run(score):
    summary = read(score/'summary.json')
    evidence = read(score/'raw-outcome-evidence.json')
    forecasts = pd.read_parquet(score/'forecasts-before-outcomes.parquet')
    chosen = pd.read_parquet(score/'selection-before-outcomes.parquet')
    outcomes = pd.read_parquet(score/'outcomes.parquet')
    bets = pd.read_parquet(score/'policy-bets.parquet')
    report = read(CAP/'report.json')
    register = read(ROOT/'artifacts/highhit-forward-evaluation-20261107/protocol.json')
    receipt = read(score/'selection-receipt.json')
    assert receipt['selected_body_sha256'] == sha(score/'selection-before-outcomes.parquet')
    assert receipt['results_values_read'] is receipt['payout_values_read'] is False
    assert stamp(evidence['selection_receipt']['completed_at']) <= stamp(evidence['sql'][0]['at'])
    assert stamp(receipt['selection_frames_durable_at']) <= stamp(evidence['selection_receipt']['completed_at'])
    assert summary['selection_unchanged_after_outcomes'] is True
    assert summary['can_adopt'] is False and summary['new_fits'] == 0
    assert summary['database_writes'] == summary['network_fetches'] == 0
    assert summary['planned_races'] == forecasts.race_id.nunique() == report['candidate_races']
    assert summary['admitted_decisions'] == forecasts.loc[forecasts.admitted,'race_id'].nunique() == report['eligible_races']
    assert len(forecasts) == summary['forecast_rows'] == len(outcomes)
    keys = ['race_id','horse_id']
    assert not forecasts.duplicated(keys).any() and not outcomes.duplicated(keys).any()
    aligned_forecasts = forecasts.sort_values(keys, kind="stable").reset_index(drop=True)
    aligned_outcomes = outcomes.sort_values(keys, kind="stable").reset_index(drop=True)
    for c in forecasts.columns:
        pd.testing.assert_series_equal(aligned_forecasts[c],aligned_outcomes[c],check_exact=True)
    expected_selection=[]
    policies=[]
    for ticket, thresholds in [('win',[.2,.3,.4]),('place',[.5,.6,.7])]:
        for threshold in thresholds:
            for ev in [1.,1.1,1.2]:
                name=f'{ticket}_ge_{round(threshold*100):03d}__ev_ge_{round(ev*100):03d}'
                p=forecasts['p_'+ticket];price=forecasts['saved_win_odds' if ticket=='win' else 'saved_place_low']
                selected=forecasts.loc[forecasts.admitted & (p>=threshold) & (p*price>=ev)]
                expected_selection += [(name,*v) for v in selected[keys].itertuples(index=False,name=None)]
                policies.append((name,ticket))
    actual_selection=[tuple(v) for v in chosen[['policy',*keys]].itertuples(index=False,name=None)]
    assert sorted(expected_selection) == sorted(actual_selection)
    assert chosen[['policy',*keys]].equals(bets[['policy',*keys]])
    for c in chosen.columns:
        pd.testing.assert_series_equal(chosen[c],bets[c],check_exact=True)
    assert chosen.stake_yen.eq(100).all()
    targets={r['race_id']:r for r in receipt['admissions']}
    records={r['race_id']:r for r in evidence['records']}
    raw_states=[]
    for rid,target in targets.items():
        assert stamp(register['registered_at_utc']) < stamp(target['saved_post'])
        assert stamp(target['forecast_ready']) < stamp(target['saved_post'])
        record=records[rid];current=record['current_race']
        if record['post_guard_passed']:
            assert current and current['race_id']==rid
            boundary=max(stamp(current['post_time']),stamp(target['saved_post']))
            assert all(stamp(v)>boundary for v in [evidence['opening']['snapshot_begin'],evidence['opening']['db_wall'],evidence['host_before'],evidence['host_after']])
            assert stamp(register['registered_at_utc']) < stamp(current['post_time'])
        qs=[q for q in evidence['sql'] if q['parameters'].get('rid')==rid]
        for q in qs:
            text=q['statement'].lower()
            if any(t in text for t in ['race_results','official_win_payouts','exotic_odds']):
                assert record['post_guard_passed'] and stamp(q['at'])>max(stamp(current['post_time']),stamp(target['saved_post']))
            if 'official_win_payouts' in text or 'exotic_odds' in text:
                assert target['admitted'] is True
        data=outcomes.loc[outcomes.race_id.eq(rid)]
        if not data.result_state.eq('settled').all():
            assert data[['y_win','y_top2','y_top3','y_place','win_return_yen','place_return_yen']].isna().all().all()
        if not record['post_guard_passed'] or not record['results']:
            assert data.result_state.eq('pending').all()
            assert data[['y_win','y_top2','y_top3','y_place','win_return_yen','place_return_yen']].isna().all().all()
            raw_states.append('pending')
        else:
            # Derive finished labels independently from frozen raw results, never current DB.
            rmap={r['horse_id']:r for r in record['results']}
            complete=all(h in rmap and rmap[h]['result_status'] in {'finished','stopped'} for h in data.horse_id)
            if complete and data.result_state.eq('settled').all():
                ranks={h:(None if rmap[h]['result_status']=='stopped' else rmap[h]['finish_order']) for h in data.horse_id}
                for row in data.itertuples():
                    for head,k in [('win',1),('top2',2),('top3',3),('place',2 if len(data)<=7 else 3)]:
                        assert getattr(row,'y_'+head)==int(ranks[row.horse_id] is not None and ranks[row.horse_id]<=k)
                    for ticket in ['win','place']:
                        official=getattr(row,ticket+'_official_eligible')
                        if official:
                            payments=record[ticket+'_payouts']
                            mapping={int(p['horse_number'] if ticket=='win' else p['selection'][0]):float(p['payout_yen'] if ticket=='win' else float(p['odds'])*100) for p in payments}
                            assert getattr(row,ticket+'_return_yen')==mapping.get(row.horse_number,0.)
                raw_states.append('settled')
            else:
                assert data.result_state.nunique()==1
                raw_states.append(data.result_state.iloc[0])
    assert sorted(summary['result_states'].items())==sorted({s:raw_states.count(s) for s in set(raw_states)}.items())
    for name,ticket in policies:
        actual=next(p for p in summary['policies'] if p['policy']==name)
        attempted=bets.loc[bets.policy.eq(name)]
        settled=attempted.loc[attempted.settlement_state.eq('settled')]
        for c in ['hit','return_yen']:
            assert attempted.loc[~attempted.settlement_state.eq('settled'),c].isna().all()
        n=len(settled);hits=float(settled.hit.sum());returns=float(settled.return_yen.sum())
        values={'n':n,'hits':int(hits),'races':settled.race_id.nunique(),'days':settled.race_date.nunique(),
                'stake_yen':n*100,'return_yen':returns,'profit_yen':returns-n*100,
                'roi':returns/n/100 if n else None,'hit_rate':hits/n if n else None,
                'mean_p':float(settled.p.mean()) if n else None,
                'selected_n':len(attempted),'selected_stake_yen':len(attempted)*100,
                'pending_n':int(attempted.settlement_state.eq('pending').sum()),
                'excluded_n':int(attempted.settlement_state.eq('excluded').sum()),
                'race_coverage':settled.race_id.nunique()/forecasts.race_id.nunique()}
        for key,value in values.items():same(actual[key],value)
        assert actual['intervals'] is None  # This frozen capture has one date only.
    for cohort,mask in [('forecast_only',outcomes.result_state.eq('settled')),
                        ('win_official',outcomes.win_official_eligible),('place_official',outcomes.place_official_eligible),
                        ('both_official',outcomes.win_official_eligible & outcomes.place_official_eligible)]:
        data=outcomes.loc[mask];quality=summary['quality'][cohort]
        assert quality['n']==len(data) and quality['races']==data.race_id.nunique()
        for head in ['win','top2','top3','place']:
            if data.empty:
                assert quality['heads'][head] is None;continue
            p=data['p_'+head].to_numpy(float);y=data['y_'+head].to_numpy(float);q=np.clip(p,1e-15,1-1e-15)
            bins=np.minimum(np.floor(p*20).astype(int),19)
            ece=sum(abs(float((y-p)[bins==b].sum())) for b in range(20))/len(p)
            own={'n':len(p),'hits':int(y.sum()),'mean_p':float(p.mean()),'hit_rate':float(y.mean()),
                 'binary_logloss':float(-np.mean(y*np.log(q)+(1-y)*np.log1p(-q))),
                 'brier':float(np.mean((p-y)**2)),'ece_20_equal_width':ece}
            for key,value in own.items():same(quality['heads'][head][key],value)
    assert all(d['can_adopt'] is False for d in summary['decisions'])
    assert summary['single_day_diagnostic'] is True
    return {'status':'PASS','policies_checked':18,'planned_races':len(targets),'official_admitted_races':report['eligible_races'],
            'result_states':summary['result_states'],'selection_exact':True,'pending_not_losses':True,
            'SQL_post_guards_checked':True,'quality_cohorts_checked':4,'single_day_intervals_absent':True,
            'DB_calls':0,'HTTP_calls':0,'new_fits':0,'files_only':True,'can_adopt':False}


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','audit']);p.add_argument('--score',type=Path,required=True);p.add_argument('--source-protocol',type=Path,required=True);args=p.parse_args()
    score=args.score.resolve();protocol=read(args.source_protocol)
    paths={Path(__file__).resolve(),args.source_protocol.resolve(),*[p.resolve() for p in score.iterdir() if p.is_file()]}
    for name,digest in protocol['inputs_and_source_sha256'].items():
        file=Path(name) if Path(name).is_absolute() else ROOT/name
        assert sha(file)==digest;paths.add(file.resolve())
    paths.update({Path(__file__).with_name('audit_evaluation.py').resolve(), OUT/'protocol.json', OUT/'execution.json', OUT/'execution.log', OUT/'alignment-diagnosis.json', OUT/'alignment-source-proof.json'})
    OUT.mkdir(parents=True,exist_ok=True)
    if args.action=='freeze':
        write(OUT/'protocol-retry01.json',{'inputs_and_source_sha256':{str(f.relative_to(ROOT)):sha(f) for f in sorted(paths)}});return
    own=read(OUT/'protocol-retry01.json')
    for name,digest in own['inputs_and_source_sha256'].items():assert sha(ROOT/name)==digest
    result=run(score)
    for name,digest in own['inputs_and_source_sha256'].items():assert sha(ROOT/name)==digest
    result.update(protocol_sha256=sha(OUT/'protocol-retry01.json'),source_sha256=sha(Path(__file__)),alignment_only_retry=True,original_failed_execution='execution.json',pre_post_bindings_equal=True,bindings=len(own['inputs_and_source_sha256']))
    write(OUT/'audit.json',result);print(json.dumps(result))


if __name__=='__main__':main()
