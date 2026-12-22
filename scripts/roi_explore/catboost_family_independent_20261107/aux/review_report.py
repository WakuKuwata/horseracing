"""Independent final Markdown cell and caveat review; no fitting or scoring."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'artifacts/catboost-family-20261107'
QA=ROOT/'artifacts/catboost-family-independent-20261107'
REPORT=ROOT/'docs/research/catboost-family-20261107.md'
ARMS=('baseline','catboost','hybrid')
NAMES={'baseline':'年次V84','catboost':'CatBoost84','hybrid':'固定50%混合'}
CONTRASTS={'catboost_minus_baseline':'CB−V84','hybrid_minus_baseline':'固定混合−V84'}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def decimal(v):
    return 'UNKNOWN' if v is None else f'{v:.6f}'


def money(v):
    return f'{v:+,.0f}円'


def percentage(v):
    return '—' if v is None else f'{v*100:.2f}%'


def ci(v,scale=1.,digits=6,unit=''):
    return 'UNKNOWN' if v is None else f'[{v[0]*scale:+.{digits}f}, {v[1]*scale:+.{digits}f}]{unit}'


def accuracy_rows(report):
    keys=[('winner_nll','勝者NLL'),('win_ece','勝率ECE'),('win_binary_logloss','勝率binary logloss'),
        ('win_brier','勝率Brier'),('implied_top2_logloss','Top2 logloss'),('implied_top3_logloss','Top3 logloss'),
        ('implied_top2_brier','Top2 Brier'),('implied_top3_brier','Top3 Brier')]
    return [[label,*[decimal(report['accuracy']['arms'][a][k]) for a in ARMS]] for k,label in keys]


def policy_rows(report,policies):
    result=[]
    for policy in policies:
        for arm in ARMS:
            p=report['policies'][policy]['arms'][arm]
            result.append([policy,NAMES[arm],str(p['n_bets']),str(p['n_hits']),f"{p['stake_yen']:,.0f}円",
                f"{p['return_yen']:,.0f}円",money(p['profit_yen']),percentage(p['roi']),f"{p['max_drawdown_yen']:,.0f}円"])
    return result


def comparison_rows(report,policy):
    rows=[]
    for name,label in CONTRASTS.items():
        a=report['accuracy']['contrasts'][name];p=report['policies'][policy]['contrasts'][name]
        rows.append([label,decimal(a['differences']['winner_nll']),ci(a['nll_difference_family95_ci']),
            'UNKNOWN' if p['roi_difference'] is None else f"{p['roi_difference']*100:.2f}",
            ci(p['roi_difference_family95_ci'],100,2,'pt'),money(p['profit_difference_yen']),
            ci(p['profit_difference_per_race_family95_ci'],1,2,'円/race')])
    return rows


def tables(text):
    found=[];current=[]
    for line in text.splitlines()+['']:
        if line.startswith('|'):
            current.append([x.strip() for x in line.strip().strip('|').split('|')])
        elif current:
            assert all(set(x)<=set('-: ') for x in current[1])
            found.append({'headers':current[0],'rows':current[2:]});current=[]
    return found


def main():
    paths=[REPORT,OUT/'report.json',OUT/'replay-report.json',OUT/'decision.json',OUT/'unit-validation.json',
        QA/'full/result.json',QA/'replay-annual-review/result.json',OUT/'input-summary.json',
        OUT/'compatibility/model-audit.json',QA/'compatibility-preparation/result.json',
        QA/'aux/source-restoration.json',OUT/'failed-cache-parity.json',OUT/'protocol.json',
        OUT/'compatibility/compatibility-protocol.json',QA/'full-compat-protocol.json']
    binding={str(p.relative_to(ROOT)):sha(p) for p in paths}
    text=REPORT.read_text();long=read(OUT/'report.json');replay=read(OUT/'replay-report.json')['cohorts'];decision=read(OUT/'decision.json')
    judged,near=replay['judged389'],replay['nearpost21']
    expected=[accuracy_rows(long),policy_rows(long,('budget1000','flat100')),comparison_rows(long,'budget1000'),comparison_rows(long,'flat100')]
    years=[]
    for y in sorted(long['accuracy_by_year']):
        a=long['accuracy_by_year'][y];p=long['policies']['budget1000']['by_year'][y]
        years.append([y,*[decimal(a['contrasts'][n]['differences']['winner_nll']) for n in CONTRASTS],*[percentage(p[arm]['roi']) for arm in ARMS]])
    expected += [years,accuracy_rows(judged),policy_rows(judged,('flat100','budget1000')),comparison_rows(judged,'flat100')]
    turnover=[]
    for name,label in CONTRASTS.items():
        record=judged['policies']['flat100']['turnover'][name]
        turnover.append([label,*[f"{record[k]['n_bets']}/{record[k]['n_hits']}" for k in ('added','removed','common')]])
    expected += [turnover,accuracy_rows(near),policy_rows(near,('flat100','budget1000')),comparison_rows(near,'flat100')]
    gates=[]
    for name,label in CONTRASTS.items():
        d=decision['candidates'][name]
        gates.append([label,*['支持あり' if d[k] else '支持なし' for k in ('accuracy_supported','historical_roi_supported','judged_roi_supported')],
            '通過' if d['followup_eligible'] else '不通過'])
    sensitivity=[[p,NAMES[a],money(long['policies'][p]['arms'][a]['profit_top5_returns_zero_yen'])] for p in ('budget1000','flat100') for a in ARMS]
    expected += [gates,sensitivity]
    actual=tables(text);assert len(actual)==len(expected)==14
    for i,(observed,rows) in enumerate(zip(actual,expected)):
        assert observed['rows']==rows,(i,observed['rows'],rows)
    for name,label in CONTRASTS.items():
        d=decision['candidates'][name];a=long['accuracy']['contrasts'][name];p=long['policies']['budget1000']['contrasts'][name];j=judged['policies']['flat100']['contrasts'][name]
        conclusion=f"{label}: 勝者NLL差 {decimal(a['differences']['winner_nll'])}、長期主回収率差 {p['roi_difference']*100:.2f}pt、長期損益差 {money(p['profit_difference_yen'])}、判断時損益差 {money(j['profit_difference_yen'])}。精度支持={d['accuracy_supported']}、長期ROI支持={d['historical_roi_supported']}、点推定の次段階候補資格={d['followup_eligible']}。"
        assert conclusion in text
        failed=[k for k,v in d['followup_conditions'].items() if not v]
        assert f"{label}の不通過条件: {', '.join(failed)}。" in text
    assert decision['eligible_any']==any(c['followup_eligible'] for c in decision['candidates'].values())
    assert decision['support_any']==any(c['joint_accuracy_roi_supported'] for c in decision['candidates'].values())
    assert not decision['can_adopt'] and not decision['eligible_for_verdict']
    audit=read(QA/'full/result.json');assert audit['status']=='PASS' and audit['native_long']['native_models']==audit['native_long']['saved_raw_models']==48
    assert audit['preflight_native_bodies']['native_models_audited_separately']==3 and audit['replay_native_inferences']==12
    assert audit['purchase_ledgers_verified']==18 and audit['race_and_day_ledgers_verified']==36
    assert audit['metadata_compatibility']['status']=='PASS' and audit['metadata_compatibility']['AST_assertions_changed']==1 and audit['metadata_compatibility']['numerical_functions_changed']==0
    assert read(OUT/'compatibility/model-audit.json')['models_audited']==27
    assert read(QA/'compatibility-preparation/result.json')['models_checked']==27
    assert read(QA/'aux/source-restoration.json')['unused_draft_applied_to_real_pipeline'] is False
    frozen=read(OUT/'protocol.json')['input_and_source_sha256'];core=[]
    for group,names in [('catboost_family_20261107',('materials','prepare','run','metrics','replay','protocol','decide')),
                       ('catboost_family_independent_20261107',('common','features_oracle','selftest','metrics_oracle','preflight','full','annual_review'))]:
        for name in names:
            p=ROOT/f'scripts/roi_explore/{group}/{name}.py';assert sha(p)==frozen[str(p.relative_to(ROOT))];core.append(p)
    p=ROOT/'docs/plan/catboost-family-20261107.md';assert sha(p)==frozen[str(p.relative_to(ROOT))];core.append(p)
    bindings_extra={str(p.relative_to(ROOT)):sha(p) for p in core}
    caveats=['固定50%混合','旧77対照は今回設けない','NUM73＋CAT11','既読開発期間で未使用holdoutではない',
        'ordered CTRの実験とは呼ばない','木構造だけの純粋な因果効果とは分離しない','後から保存した原料',
        'placeholder wonを使わない','専用head/校正を学習していない','発走前の実行利益ではない',
        '0投資反復があればROI CI=null','現行6混合への自動延長0本','新LightGBM fit0/calibrator0',
        'キー集合と他値のexact一致','唯一の限定replay再実行','13ケース版は純粋selftestのみ',
        '実際のQA推論へ適用していない','AA2/smoke1は主48監査と別計上','CB fitは27本のまま増えていない']
    assert all(c in text for c in caveats),[c for c in caveats if c not in text]
    for n,h in binding.items():assert sha(ROOT/n)==h,n
    result={'status':'PASS','report_sha256':sha(REPORT),'tables_verified':len(actual),
        'table_rows_verified':sum(len(x['rows']) for x in actual),'display_cells_verified':sum(sum(len(row) for row in x['rows']) for x in actual),
        'two_candidate_conclusions_and_failed_conditions_verified':True,'caveats_verified':len(caveats),
        'frozen_core14_and_original_plan_unchanged':True,'guard_repair_and_exact_source_restoration_disclosed':True,
        'replay_count_unit':'model/cohort evaluation, not primitive predict() API calls',
        'evidence_sha256':{**binding,**bindings_extra,str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))},
        'new_fits':0,'new_native_predictions':0,'new_bootstrap_runs':0,'gate_changes':0}
    with (QA/'aux/report-review.json').open('x') as f:json.dump(result,f,indent=2)
    print(f"PASS reportreview {len(actual)}tables/{result['table_rows_verified']}rows/{result['display_cells_verified']}cells",flush=True)


if __name__=='__main__':
    main()
