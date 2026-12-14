import datetime as dt
import json
from types import SimpleNamespace
from horseracing_api import morning8_odds as m

DAY=dt.date(2026,11,29)
RID='202605050801'
NOMINAL=dt.datetime(2026,11,29,8,tzinfo=m.JST)
POST=dt.datetime(2026,11,29,10,tzinfo=m.JST)
RACE=SimpleNamespace(race_id=RID,race_date=DAY)

def write(tmp_path,values):
 p=tmp_path/'artifacts/source-exclusive180/morning8'/DAY.isoformat()/'races'/RID/'official-win-place-odds.json'
 p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps({**values,'quote_sha':m.C.digest(values)}))
 return p

def body():
 return {'schema_version':'jra-morning8-win-place-v1','source':'jra_official','race_id':RID,'race_date':str(DAY),
  'nominal_time':NOMINAL.isoformat(),'official_at':(NOMINAL-dt.timedelta(minutes=2)).isoformat(),
  'observed_at':(NOMINAL+dt.timedelta(minutes=1)).isoformat(),'scheduled_post_at':POST.isoformat(),'quote_kind':'current',
  'rows':[{'horse_id':'2023000001','horse_number':1,'entry_status':'started','win_odds':3.1,'place_low':1.2,'place_high':1.5},
          {'horse_id':'2023000002','horse_number':2,'entry_status':'started','win_odds':None,'place_low':None,'place_high':None},
          {'horse_id':'2023000003','horse_number':3,'entry_status':'cancelled','win_odds':None,'place_low':None,'place_high':None}],
  'coverage':{'active_horses':2,'win_quoted_horses':1,'place_quoted_horses':1}}

def test_read_partial_preserves_observation_and_official_time(tmp_path,monkeypatch):
 monkeypatch.setattr(m,'ROOT',tmp_path);v=body();v['rows'][0].update(weight=478,weight_diff=-2,jockey_weight=56.0);write(tmp_path,v)
 value=m.read_snapshot(RACE,now=NOMINAL+dt.timedelta(minutes=3))
 assert value.status=='partial' and value.active_horses==2 and value.win_quoted_horses==1
 assert value.official_at==NOMINAL-dt.timedelta(minutes=2) and value.observed_at==NOMINAL+dt.timedelta(minutes=1)
 assert value.rows[1].win_odds is None and value.rows[2].entry_status=='cancelled'
 assert value.rows[0].weight==478 and value.rows[0].weight_diff==-2 and value.rows[0].jockey_weight==56.0
 assert value.rows[1].weight is None and value.rows[1].weight_diff is None and value.rows[1].jockey_weight is None

def test_invalid_time_or_seal_fails_closed(tmp_path,monkeypatch):
 monkeypatch.setattr(m,'ROOT',tmp_path);v=body();v['observed_at']=(NOMINAL-dt.timedelta(seconds=1)).isoformat();p=write(tmp_path,v)
 assert m.read_snapshot(RACE,now=POST).reason=='invalid_snapshot'
 v=body();p=write(tmp_path,v);obj=json.loads(p.read_text());obj['rows'][0]['win_odds']=99;p.write_text(json.dumps(obj))
 assert m.read_snapshot(RACE,now=POST).reason=='invalid_snapshot'

def test_missing_snapshot_reports_status_without_writing_database(tmp_path,monkeypatch):
 monkeypatch.setattr(m,'ROOT',tmp_path);assert m.read_snapshot(RACE,now=POST).reason=='not_saved'
 p=tmp_path/'artifacts/source-exclusive180/morning8'/str(DAY)/'odds-status.json';p.parent.mkdir(parents=True,exist_ok=True)
 v={'day':str(DAY),'races':{RID:{'status':'CURRENT_ODDS_UNAVAILABLE','reason':'PREVIOUS_DAY_FINAL'}}};p.write_text(json.dumps({**v,'status_sha':m.C.digest(v)}))
 assert m.read_snapshot(RACE,now=POST).reason=='PREVIOUS_DAY_FINAL'

def test_duplicate_horse_or_number_fails_closed(tmp_path,monkeypatch):
 monkeypatch.setattr(m,'ROOT',tmp_path)
 v=body();v['rows'][1]['horse_id']=v['rows'][0]['horse_id'];write(tmp_path,v)
 assert m.read_snapshot(RACE,now=POST).reason=='invalid_snapshot'
 v=body();v['rows'][1]['horse_number']=v['rows'][0]['horse_number'];write(tmp_path,v)
 assert m.read_snapshot(RACE,now=POST).reason=='invalid_snapshot'
