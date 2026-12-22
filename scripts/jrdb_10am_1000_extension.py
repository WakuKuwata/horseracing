"""One thousand additional morning structural configurations."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, UTC
from pathlib import Path
from scripts import jrdb_10am_anchored_search as a

C=a.C
OUT=a.OUT.with_name('sk-10am-extension-1000-20261127')
PACKS={
 'own':a.OWN,
 'own_context':(*a.OWN,'age','class_change','dist_change','relative_weight'),
 'front_workout':(*a.OWN,'jrdb197_k_start_index','jrdb197_k_deokure_rate','jrdb179_workout_index','rival_pressure'),
 'pressure_form':(*a.OWN,'rival_pressure','rival_ability_flow','relative_form_spread','jrdb197_s_max5_idm'),
 'market_conflict':(*a.OWN,'rival_market_flow','market_relative_idm','payout_market_gap','odds_gap12'),
 'age_class':(*a.OWN,'is_debut','novice_share','age','class_change','dist_change'),
 'trainer_form':(*a.OWN,'jockey_excess_365','trainer_excess_365','connections_agreement','combo_starts_all'),
 'rest_work':(*a.OWN,'jrdb179_finish_index','jrdb179_workout_index','workout_vs_form','stable_change_risk'),
 'aptitude_pace':(*a.OWN,'jrdb197_k_distance_aptitude','jrdb197_k_omo_aptitude','late_pace_interaction','rival_pressure'),
 'consensus':(*a.OWN,'jrdb197_k_sogo_index','jrdb197_k_info_index','tip_rank_disagreement','current_market_top3_gap'),
}
HISTORY=((0,.025,.4),(0,.05,.65),(0,.10,.9),(4,.04,.55),(4,.12,.85),(2,.06,.5),(3,.11,.75),(5,.04,.9))
STRENGTHS=(.10,.38,.72,1.22,1.82)
BUDGETS=(.60,.68,.78,.88,.96,1.04,1.12,1.25)

def proposals():
 items=[]
 for pack,cols in PACKS.items():
  for schedule,(history,penalty,strength) in enumerate(HISTORY):
   for i in range(5):
    for family in ('roles','mixtures'):
     mode=(a.roles if family=='roles' else a.mixture).MODES[i]
     profile=({'mode':mode,'l2':penalty,'strength':strength,'maxiter':80} if family=='roles' else
       {'mode':mode,'l2':penalty,'tilt_l2':penalty*1.2,'gate_l2':penalty*1.5,'maxiter':100,'gate_columns':[0,1,2,len(a.CORE)+len(cols)-1]})
     obj={'family':family,'mode':mode,'schedule':schedule,'history':history,'profile':profile,'pack':pack,'columns':list(dict.fromkeys([*a.CORE,*cols]))}
     items.append({'round':len(items)+1,'id':C.digest(obj),**obj})
 for strength in STRENGTHS:
  for budget in BUDGETS:
   for mode in a.policy.MODES:
    profile={'mode':mode,'budget_scale':budget,'strength':strength}
    obj={'family':'allocation','mode':mode,'schedule':BUDGETS.index(budget),'history':0,'profile':profile}
    items.append({'round':len(items)+1,'id':C.digest(obj),**obj})
 assert len(items)==len({x['id'] for x in items})==1000
 return items

def run():
 prior=a.register(a.OUT)
 old={x['id'] for x in prior['trials']}
 trials=proposals()
 assert not old.intersection(x['id'] for x in trials)
 registration_path=OUT/'registration.json'
 created_at=C.read(registration_path)['created_at'] if registration_path.exists() else datetime.now(UTC).isoformat()
 doc=C.seal({'created_at':created_at,'trials':trials,'prior':a.winner.ref(a.OUT/'registration.json'),
  'sources':prior['sources'],'rule':prior['rule'],'code':[a.winner.ref(p) for p in (__file__,a.__file__,a.mixture.__file__,a.roles.__file__,a.policy.__file__)],
  'selection':'Development only; existing family-diverse selector, plus matched structural controls.',
  'caveat':'2019–2026 historical 10am proxy; 2024–26 and November used in earlier research; allocation assumes full synchronized morning field.',
  'bootstrap':{'draws':10000,'seed':1000231}},'registration_sha')
 C.write(OUT/'registration.json',doc,immutable=True)
 for p in [*doc['code'],*doc['sources'].values()]:a.winner.verified(p)
 with ProcessPoolExecutor(max_workers=2,initializer=a.init,initargs=(doc['sources']['annual_panel'],doc['rule'])) as pool:
  futures=[pool.submit(a.trial_run,t,'development',OUT,doc['registration_sha']) for t in trials]
  results=[]
  for f in futures:
   results.append(f.result())
   if len(results)%50==0: print('development',len(results),'/1000',flush=True)
  selected,pairs=a.choose(results)
  frozen=C.seal({'registration':doc['registration_sha'],'development':[r['result_sha'] for r in results],
   'finalists':{fam:[v['round'] for v in rs] for fam,rs in selected.items()},'pairs':pairs},'finalists_sha')
  C.write(OUT/'finalists.json',frozen,immutable=True)
  futures=[pool.submit(a.trial_run,t,'confirmation',OUT,doc['registration_sha']) for rs in selected.values() for t in rs]
  final=[]
  for f in futures:
   final.append(f.result()); print('confirmation',len(final),'/',len(futures),flush=True)
 a.init(doc['sources']['annual_panel'],doc['rule'])
 base,arms,pairs=a.historical(final,pairs,doc['bootstrap']['seed'],doc['bootstrap']['draws'])
 latest=a.recent(final,doc)
 latestfile=C.write(OUT/'november-replay.json',C.seal({'registration':doc['registration_sha'],**latest},'replay_sha'),immutable=True)
 report=C.seal({'status':'COMPLETE','registration':doc['registration_sha'],'trials':len(results),'by_family':{f:sum(x['family']==f for x in results) for f in a.FAMILIES},
 'development_fits':sum(len(x['folds']) for x in results),'confirmation_fits':sum(len(x['folds']) for x in final),'baseline':base,'confirmation':arms,'paired_structure':pairs,
 'finalists':a.winner.ref(OUT/'finalists.json'),'november':a.winner.ref(latestfile),'production_changes':0,'caveat':doc['caveat']},'report_sha')
 print(C.write(OUT/'report.json',report,immutable=True),flush=True)

if __name__=='__main__':
 with C.lock(OUT/'run.lock'):
  run()
