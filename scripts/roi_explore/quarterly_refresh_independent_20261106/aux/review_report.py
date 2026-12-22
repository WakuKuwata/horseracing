"""Independent table-cell and narrative review; no author formatter imports."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'artifacts/quarterly-refresh-20261106';QA=ROOT/'artifacts/quarterly-refresh-independent-20261106'
REPORT=ROOT/'docs/research/quarterly-refresh-20261106.md'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
ARMS=['control','static','variant'];NAMES=['基準77','年次V84','四半期V84']
CON=['variant_minus_static','variant_minus_control'];LABEL=['四半期−年次V84（主）','四半期V84−基準77（副）']
num=lambda x,d=6:'UNKNOWN' if x is None else f'{x:.{d}f}'
yen=lambda x:f'{x:+,.0f}円'
pct=lambda x:'—' if x is None else f'{100*x:.2f}%'
def ci(x,m=1.,s='',d=6):return 'UNKNOWN' if x is None else f'[{x[0]*m:+.{d}f}, {x[1]*m:+.{d}f}]{s}'
lines=REPORT.read_text().splitlines();tables=[];current=[]
for i,line in enumerate(lines,1):
 if line.startswith('| '): current.append((i,[c.strip() for c in line.split('|')[1:-1]]))
 elif current: tables.append(current);current=[]
if current:tables.append(current)
assert len(tables)==15,len(tables)
L=read(OUT/'report.json');R=read(OUT/'replay-report.json');D=read(OUT/'decision.json');I=read(QA/'full/result.json');S=read(OUT/'input-summary.json');J=R['cohorts']['judged389'];N=R['cohorts']['nearpost21']
expected=[]
expected.append([['長期採点',str(S['evaluation']['rows']),str(S['evaluation']['races']),str(S['evaluation']['days'])]]+[[c,str(S['cohorts'][c]['rows']),str(S['cohorts'][c]['races']),str(S['cohorts'][c]['days'])] for c in ['judged389','nearpost21']])
def quality(q):
 keys=['winner_nll','win_ece','win_binary_logloss','win_brier','implied_top2_logloss','implied_top3_logloss','implied_top2_brier','implied_top3_brier']
 names=['勝者NLL','勝率ECE','勝率binary logloss','勝率Brier','Top2 logloss','Top3 logloss','Top2 Brier','Top3 Brier']
 return [[label]+[num(q['accuracy']['arms'][a][key]) for a in ARMS] for key,label in zip(keys,names)]
def policies(q,order):
 rows=[]
 for policy in order:
  for a,label in zip(ARMS,NAMES):
   p=q['policies'][policy]['arms'][a]
   rows.append([policy,label,str(p['n_bets']),str(p['n_hits']),f"{p['stake_yen']:,.0f}円",f"{p['return_yen']:,.0f}円",yen(p['profit_yen']),pct(p['roi']),f"{p['max_drawdown_yen']:,.0f}円"])
 return rows
def comparisons(q,policy):
 rows=[]
 for c,label in zip(CON,LABEL):
  a=q['accuracy']['contrasts'][c];p=q['policies'][policy]['contrasts'][c]
  rows.append([label,num(a['differences']['winner_nll']),ci(a['nll_difference_family95_ci']),num(None if p['roi_difference'] is None else p['roi_difference']*100,2),ci(p['roi_difference_family95_ci'],100,'pt',2),yen(p['profit_difference_yen']),ci(p['profit_difference_per_race_family95_ci'],1,'円/race',2)])
 return rows
expected.extend([quality(L),policies(L,['budget1000','flat100']),comparisons(L,'budget1000'),comparisons(L,'flat100')])
expected.append([[year]+[num(a['contrasts'][c]['differences']['winner_nll']) for c in CON]+[pct(L['policies']['budget1000']['by_year'][year][arm]['roi']) for arm in ARMS] for year,a in L['accuracy_by_year'].items()])
expected.extend([quality(J),policies(J,['flat100','budget1000']),comparisons(J,'flat100')])
expected.append([[label]+[str(J['policies']['flat100']['turnover'][c][k]['n_bets'])+'/'+str(J['policies']['flat100']['turnover'][c][k]['n_hits']) for k in ['added','removed','common']] for c,label in zip(CON,LABEL)])
expected.extend([quality(N),policies(N,['flat100','budget1000']),comparisons(N,'flat100')])
expected.append([[label]+['支持あり' if D['contrasts'][c][k] else '支持なし' for k in ['accuracy_supported','historical_roi_supported','judged_roi_supported']]+['通過' if D['contrasts'][c]['followup_eligible'] else '不通過'] for c,label in zip(CON,LABEL)])
expected.append([[p,label,yen(L['policies'][p]['arms'][a]['profit_top5_returns_zero_yen'])] for p in ['budget1000','flat100'] for a,label in zip(ARMS,NAMES)])
checked=[]
for table,rows in zip(tables,expected):
 assert len(table)-2==len(rows),(table[0],len(rows))
 for (line,actual),want in zip(table[2:],rows):
  assert actual==want,(line,actual,want)
  checked.append({'line':line,'cells':actual})
# Independent full result and author decision numeric agreement were separately audited.
for c in CON:assert I['decision']['contrasts'][c]==D['contrasts'][c]
assert not D['can_adopt'] and not D['eligible_for_verdict'] and not D['untouched_holdout'] and not D['followup_eligible'] and not D['joint_accuracy_roi_supported']
assert I['status']=='PASS' and I['native_unique_bodies']==117 and I['native_long']['native_models']==114 and I['native_long']['saved_raw_models']==90 and I['purchase_ledgers_verified']==18 and I['race_and_day_ledgers_verified']==36
assert D['total_new_booster_fits']==71 and D['main_booster_fits']==66 and D['fixed_replay_booster_fits']==3 and D['extension_fits_executed']==0
assert read(OUT/'unit-validation.json')['test_count']==54 and read(QA/'selftest.json')['synthetic_cases']==18
assert read(QA/'replay-annual-review/result.json')['new_bootstrap_runs']==0
text=REPORT.read_text()
clauses=['月次更新を試した結果とは呼ばない','主比較variant−staticが更新手続きの増分','10月再学習を含む四半期運用の再現ではなく','neutral1','後から保存された原料が当時すべて捕捉されていたことは別','未使用holdoutではない','発走前の実行利益ではない','Harville λ=(1,1)','研究全体の多重探索は解消しない','旧77の24本体は保存rawがない','placeholder wonを使わない','1開催日の診断','無購入ROIはnullで0%としない','2か所だけの限定retry','source-scope.json']
for clause in clauses:assert clause in text,clause
for c,label in zip(CON,LABEL):
 a=L['accuracy']['contrasts'][c]['differences'];p=L['policies']['budget1000']['contrasts'][c];j=J['policies']['flat100']['contrasts'][c];d=D['contrasts'][c]
 sentence=f"{label}: 勝者NLL差 {num(a['winner_nll'])}、長期主回収率差 {num(p['roi_difference']*100,2)}pt、長期損益差 {yen(p['profit_difference_yen'])}、判断時損益差 {yen(j['profit_difference_yen'])}。精度の統計的支持={d['accuracy_supported']}、長期ROIの支持={d['historical_roi_supported']}、点推定の次段階候補資格={d['followup_eligible']}。"
 assert sentence in text
 failures=[k for k,v in d['followup_conditions'].items() if not v]
 assert f"{label}の不通過条件: {', '.join(failures) if failures else 'なし'}。" in text
protocol=read(OUT/'protocol.json');bindings=protocol['input_and_source_sha256'];core=[]
for folder,names in [('quarterly_refresh_20261106',['materials','prepare','run','metrics','replay','protocol','decide']),('quarterly_refresh_independent_20261106',['common','features_oracle','selftest','metrics_oracle','preflight','full','annual_review'])]:
 for name in names:
  p=ROOT/'scripts/roi_explore'/folder/(name+'.py');assert sha(p)==bindings[str(p.relative_to(ROOT))];core.append(p)
plan=ROOT/'docs/plan/quarterly-refresh-20261106.md';assert sha(plan)==bindings[str(plan.relative_to(ROOT))]
paths=[REPORT,plan,OUT/'protocol.json',OUT/'report.json',OUT/'replay-report.json',OUT/'decision.json',OUT/'unit-validation.json',OUT/'annual-reuse-proof.json',QA/'full/result.json',QA/'replay-annual-review/result.json',QA/'selftest.json',*core,Path(__file__)]
result={'status':'PASS','reviewer':'quarterly_qa independent','report_sha256':sha(REPORT),'tables_checked':len(expected),'numeric_and_gate_rows_checked':len(checked),'checked_rows':checked,'narrative_clauses_checked':clauses,'frozen_core_modules_verified':14,'reviewer_conclusion':'主比較はNLL点改善だがCIが0を跨ぎ、長期ROIと判断時利益が悪化。副比較支持だけで更新増分を採用していない。数値・固定判定・全限界・失敗証跡説明をJSONと照合しPASS。','new_fits':0,'new_scores':0,'new_bootstrap_runs':0,'evidence_sha256':{str(p.relative_to(ROOT)):sha(p) for p in paths}}
out=QA/'aux/report-review.json';out.parent.mkdir(exist_ok=True)
with out.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
print(json.dumps({k:result[k] for k in ['status','report_sha256','tables_checked','numeric_and_gate_rows_checked','frozen_core_modules_verified']},ensure_ascii=False))
