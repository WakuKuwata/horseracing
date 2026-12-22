import datetime as dt
from contextlib import contextmanager
from types import SimpleNamespace
from pathlib import Path
import pytest
from scripts import jrdb_morning8_dayview as m

DAY=dt.date(2026,11,29)
def at(h,mn=0):return lambda:dt.datetime(2026,11,29,h,mn,tzinfo=m.JST)

class EarlyBackend:
 def __init__(self,partial=False):self.calls=[];self.partial=partial
 def collect(self,settings,day,target,prior,clock):
  self.calls.append(('collect',str(target),None if prior is None else str(prior)))
  target.mkdir(parents=True,exist_ok=True)
  if self.partial and prior is None:
   data={'status':'PARTIAL','entry_manifest_path':None,'retryable_missing':['BAC'],'terminal_refusal':False,'requests_sent':1}
  else:
   manifest=target/'entry.json';m.C.write(manifest,{'entry':'available'})
   data={'status':'COMPLETE','entry_manifest_path':str(manifest),'entry_manifest_file_sha':m.C.file_sha(manifest),'retryable_missing':[],'capture_path':None,'workout_proof_path':None,'requests_sent':3}
  result=target/'capture-result.json';m.C.write(result,data);return data,result
 def entries(self,settings,day,collection,target,clock):self.calls.append(('entries',str(target)));return {'path':'entry','file_sha':'pin','reused':False}
 def ensure_history(self,settings,day,out,clock):self.calls.append(('history',));return {'status':'READY','requests_sent':0}
 def preflight(self,settings,day,clock):return {}
 def verify(self,settings,day,clock):return {'status':'READY_112'}

@pytest.fixture
def settings(tmp_path):return {'artifact_root':str(tmp_path/'runs'),'max_morning_attempts':4,'request_cutoff':'08:55','b50_enabled':False,'clr_enabled':False}


def test_bootstrap_collects_once_and_persists_pipeline_state(settings):
 backend=EarlyBackend();result=m.bootstrap(settings,DAY,at(7,20),backend)
 assert result['status']=='READY' and result['history_dependency'] is False
 root=Path(settings['artifact_root'])/str(DAY)/'morning';state=m.C.read(root/'pipeline-state.json')
 assert state['attempts']==1 and state['collection_path']==result['collection_path']
 assert state['steps']['entries']['path']=='entry'
 m.bootstrap(settings,DAY,at(7,25),backend)
 assert sum(call[0]=='collect' for call in backend.calls)==1
 result=m.pipeline.run_morning(settings,DAY,clock=at(7,30),backend=backend)
 assert result['status']=='READY_112'
 assert sum(call[0]=='collect' for call in backend.calls)==1


def test_partial_collection_is_resumed_by_normal_pipeline(settings):
 backend=EarlyBackend(partial=True)
 with pytest.raises(m.C.AutomationNotReady,match='MORNING8_ENTRY_RAW_UNAVAILABLE'):
  m.bootstrap(settings,DAY,at(7,20),backend)
 root=Path(settings['artifact_root'])/str(DAY)/'morning';state=m.C.read(root/'pipeline-state.json')
 assert state['attempts']==1 and m.C.read(state['collection_path'])['retryable_missing']==['BAC']
 result=m.pipeline.run_morning(settings,DAY,clock=at(7,30),backend=backend)
 assert result['status']=='READY_112'
 calls=[v for v in backend.calls if v[0]=='collect'];assert len(calls)==2 and calls[1][2]==state['collection_path']
 assert m.C.read(root/'pipeline-state.json')['attempts']==2


def test_early_path_honors_shared_pipeline_lock(settings):
 root=Path(settings['artifact_root'])/str(DAY)/'morning';root.mkdir(parents=True,exist_ok=True)
 backend=EarlyBackend()
 with m.C.lock(root/'pipeline.lock'):
  with pytest.raises(m.C.AutomationNotReady,match='AUTOMATION_ALREADY_ACTIVE'):
   m.bootstrap(settings,DAY,at(7,20),backend)
 assert backend.calls==[]


def test_nonmeeting_does_not_dispatch(monkeypatch,tmp_path):
 settings={'enabled':True,'expires':'2026-12-31'};config={'official_calendar':{'venues_by_day':{}}};policy={'capture_only_dates':[]}
 monkeypatch.setattr(m.C,'load_settings',lambda x:(settings,config,policy))
 assert m.run(send=True,clock=at(7,20))['status']=='NO_APPROVED_MEETING'


def test_prices_only_current_quotes_and_respects_early_prediction(monkeypatch,tmp_path):
 from horseracing_scrape.jra import navigate
 from scripts.source_exclusive180 import official
 day=DAY;now=dt.datetime(2026,11,29,8,1,tzinfo=m.JST)
 races=['202605050101','202605050102','202605050103','202605050104']
 times={rid:now+dt.timedelta(hours=2) for rid in races}
 rows=[{'race_id':rid,'post_time':times[rid].isoformat()} for rid in races]
 entry={'entry':{'native_rows':rows},'entry_sha':'synthetic'}
 horse=SimpleNamespace(horse_id='2022000001',win_odds=3.1,place_low=1.2,place_high=1.7,entry_status='started',weight=None,weight_diff=None,jockey_weight=55.)
 blank=SimpleNamespace(horse_id='2022000001',win_odds=None,place_low=None,place_high=None,entry_status='started',weight=None,weight_diff=None,jockey_weight=55.)
 partial=SimpleNamespace(horse_id='2022000001',win_odds=3.1,place_low=None,place_high=None,entry_status='started',weight=None,weight_diff=None,jockey_weight=55.)
 quotes={races[0]:SimpleNamespace(race_id=races[0],kind='prev_day_final',official_at=None,rows=(horse,)),
         races[1]:SimpleNamespace(race_id=races[1],kind='current',official_at=now,rows=(blank,)),
         races[2]:SimpleNamespace(race_id=races[2],kind='current',official_at=now,rows=(horse,)),
         races[3]:SimpleNamespace(race_id=races[3],kind='current',official_at=now,rows=(partial,))}
 walker_calls=[]
 class FakeWalker:
  def __init__(self,fetcher,*,date):self.fetcher=fetcher
  def day_pages(self,route):self.fetcher.guard();walker_calls.append(route);return [(SimpleNamespace(venue_code='05'),SimpleNamespace(text='links'))]
 class FakeFetcher:
  def __init__(self,guard):self.guard=guard
  def post(self,url,cname,*,kind):self.guard();return SimpleNamespace(fetched_at=now,raw_sha256='a'*64,quote=quotes[cname])
 class FakeCollector:
  def __init__(self,guard):self.fetcher=FakeFetcher(guard)
  def _response(self,response,day):return response
  def _parse(self,route,response,day):return response.quote
 @contextmanager
 def session(settings,clock,*,before_send):yield FakeCollector(before_send)
 monkeypatch.setattr(m,'BASE',tmp_path);monkeypatch.setattr(m.existing,'collector_session',session)
 monkeypatch.setattr(navigate,'Walker',FakeWalker)
 monkeypatch.setattr(navigate,'race_links',lambda _: [SimpleNamespace(url='jra',cname=rid) for rid in races])
 monkeypatch.setattr(navigate,'odds_cname_race_no',lambda cname:int(cname[-2:]))
 monkeypatch.setattr(official,'_field',lambda *args:{args[-1][0]:{1:{'horse_id':'2022000001'}}})
 monkeypatch.setattr(official,'_canonical_rows',lambda values,field:{1:values[0]})
 result=m.prices({},day,lambda:now,entry)
 assert result[races[0]]=={'status':'CURRENT_ODDS_UNAVAILABLE','reason':'PREVIOUS_DAY_FINAL'}
 assert result[races[1]]=={'status':'CURRENT_ODDS_UNAVAILABLE','reason':'NOT_ON_SALE_OR_NO_PRICES'}
 assert result[races[2]]['status']=='CAPTURED'
 assert result[races[3]]['status']=='PARTIAL' and result[races[3]]['coverage']=={'active_horses':1,'win_quoted_horses':1,'place_quoted_horses':0}
 assert not (tmp_path/str(day)/'races'/races[0]/'official-win-place-odds.json').exists()
 snapshot=m.C.sealed(m.C.read(result[races[2]]['path']),'quote_sha')
 assert snapshot['quote_kind']=='current' and snapshot['observed_at']==now.isoformat()
 assert m.prices({},day,lambda:now,entry)[races[3]]['status']=='PARTIAL'
 # A validly sealed but pre-08:00 stored quote must never be reused.
 snapshot.pop('quote_sha');snapshot['observed_at']=(now-dt.timedelta(minutes=2)).isoformat();snapshot['official_at']=snapshot['observed_at']
 m.C.write(result[races[2]]['path'],m.C.seal(snapshot,'quote_sha'))
 with pytest.raises(m.C.AutomationNotReady,match='MORNING8_STORED_QUOTE_DIFFERS'):
  m.prices({},day,lambda:now,entry)
 # An early 09:35 start reserves its 90-minute prediction from 08:00 onward.
 for row in rows:row['post_time']=dt.datetime(2026,11,29,9,35,tzinfo=m.JST).isoformat()
 monkeypatch.setattr(m,'BASE',tmp_path/'early')
 before=len(walker_calls);blocked=m.prices({},day,lambda:now,entry)
 assert all(item['status']=='PRICE_WINDOW_CLOSED_FOR_90M' for item in blocked.values())
 assert len(walker_calls)==before


def test_0800_cohort_is_separate_and_does_not_rewrite_morning(monkeypatch,tmp_path,settings):
 monkeypatch.setattr(m,'BASE',tmp_path/'snapshots');backend=EarlyBackend();m.bootstrap(settings,DAY,at(7,20),backend)
 morning=Path(settings['artifact_root'])/str(DAY)/'morning'/'pipeline-state.json';before=morning.read_bytes()
 (m.BASE/str(DAY)).mkdir(parents=True,exist_ok=True)
 entry={'entry':{'native_rows':[{'post_time':dt.datetime(2026,11,29,10,tzinfo=m.JST).isoformat()}]}}
 status=m.capture_0800(settings,DAY,at(8,0),entry,backend)
 assert status['capture_status']=='COMPLETE' and status['registered_for_prediction'] is False
 assert 'jrdb-0800' in status['collection_path'] and morning.read_bytes()==before
 m.capture_0800(settings,DAY,at(8,1),entry,backend)
 assert sum(c[0]=='collect' for c in backend.calls)==2


def test_0800_cohort_does_not_start_if_first_90min_slot_near(monkeypatch,tmp_path,settings):
 monkeypatch.setattr(m,'BASE',tmp_path);(tmp_path/str(DAY)).mkdir()
 backend=EarlyBackend();entry={'entry':{'native_rows':[{'post_time':dt.datetime(2026,11,29,9,35,tzinfo=m.JST).isoformat()}]}}
 status=m.capture_0800(settings,DAY,at(8,0),entry,backend)
 assert status['capture_status']=='WINDOW_CLOSED_FOR_90M' and backend.calls==[]
 with pytest.raises(m.C.AutomationNotReady,match='MORNING8_REFRESH_BEFORE_0800'):
  m.capture_0800(settings,DAY,at(7,59),entry,backend)


def test_0800_partial_resume_reuses_prior_receipt(monkeypatch,tmp_path,settings):
 monkeypatch.setattr(m,'BASE',tmp_path);(tmp_path/str(DAY)).mkdir()
 backend=EarlyBackend(partial=True);entry={'entry':{'native_rows':[{'post_time':dt.datetime(2026,11,29,10,tzinfo=m.JST).isoformat()}]}}
 first=m.capture_0800(settings,DAY,at(8,0),entry,backend)
 assert first['capture_status']=='PARTIAL' and first['retryable_missing']==['BAC']
 original=Path(first['collection_path']).read_bytes()
 Path(first['collection_path']).write_bytes(b'{}')
 with pytest.raises(m.C.AutomationNotReady,match='MORNING8_REFRESH_COLLECTION_CHANGED'):
  m.capture_0800(settings,DAY,at(8,1),entry,backend)
 Path(first['collection_path']).write_bytes(original)
 second=m.capture_0800(settings,DAY,at(8,1),entry,backend)
 assert second['capture_status']=='COMPLETE' and second['attempt']==2
 assert backend.calls[-1][2]==first['collection_path']


def test_official_context_persists_verified_8am_originals(monkeypatch,tmp_path):
 import hashlib
 now=dt.datetime(2026,11,29,8,1,tzinfo=m.JST);entry={'entry':{'native_rows':[{'post_time':dt.datetime(2026,11,29,10,30,tzinfo=m.JST).isoformat()}]}}
 sent=[]
 class Fetcher:
  def __init__(self,guard):self.guard=guard
  def post(self,url,cname,*,kind):
   self.guard();sent.append(kind);raw=kind.encode();return SimpleNamespace(raw=raw,raw_sha256=hashlib.sha256(raw).hexdigest(),fetched_at=now)
 class Collector:
  def __init__(self,guard):self.fetcher=Fetcher(guard)
  def _response(self,response,day):return response
  def _parse(self,kind,response,day):return []
 @contextmanager
 def session(settings,clock,*,before_send):yield Collector(before_send)
 monkeypatch.setattr(m,'BASE',tmp_path);monkeypatch.setattr(m.existing,'collector_session',session)
 result=m.official_context_0800({},DAY,lambda:now,entry)
 assert set(result)=={'changes','track_weather'} and all(v['status']=='CAPTURED' for v in result.values())
 for v in result.values():
  proof=m.C.sealed(m.C.read(v['receipt']),'receipt_sha');assert m.C.file_sha(proof['blob_path'])==proof['body_sha256']
 m.official_context_0800({},DAY,lambda:now,entry);assert len(sent)==2
