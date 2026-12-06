"""Read the saved 08:00 official single/place snapshot without changing live odds."""
from __future__ import annotations
import datetime as dt
import json
import math
from pathlib import Path
import re
from typing import Literal
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from horseracing_eval import source_exclusive180 as C
from . import queries
from .deps import get_session
from .source_exclusive180 import ROOT

router = APIRouter()
JST = dt.timezone(dt.timedelta(hours=9))
RACE_ID = re.compile(r"[0-9]{12}")
HORSE_ID = re.compile(r"[0-9]{10}")

class Morning8OddsRow(BaseModel):
    horse_id: str
    horse_number: int
    entry_status: Literal['started', 'cancelled', 'excluded']
    win_odds: float | None
    place_low: float | None
    place_high: float | None
    weight: int | None = None
    weight_diff: int | None = None
    jockey_weight: float | None = None

class Morning8Odds(BaseModel):
    race_id: str
    status: Literal['available', 'partial', 'unavailable']
    reason: str | None = None
    official_at: dt.datetime | None = None
    observed_at: dt.datetime | None = None
    scheduled_post_at: dt.datetime | None = None
    active_horses: int = 0
    win_quoted_horses: int = 0
    place_quoted_horses: int = 0
    rows: list[Morning8OddsRow] = []

def _number(value):
    if value is None: return None
    if type(value) not in (int, float) or not math.isfinite(value) or value < 1: return None
    return float(value)

def read_snapshot(race, *, now=None):
    rid,day=race.race_id,race.race_date
    empty=lambda reason:Morning8Odds(race_id=rid,status='unavailable',reason=reason)
    if not isinstance(day,dt.date) or not isinstance(rid,str) or not RACE_ID.fullmatch(rid): return empty('race_identity_unavailable')
    path=ROOT/'artifacts/source-exclusive180/morning8'/day.isoformat()/'races'/rid/'official-win-place-odds.json'
    if not path.exists():
        status_path=path.parents[2]/'odds-status.json'
        try:
            if any(part.is_symlink() for part in (status_path,*status_path.parents)): raise ValueError('symlink')
            data=json.loads(status_path.read_bytes())
            if data['status_sha']!=C.digest({k:v for k,v in data.items() if k!='status_sha'}) or data['day']!=day.isoformat(): raise ValueError('status')
            state=data.get('races',{}).get(rid,{})
            reason=state.get('reason') or state.get('status') or 'not_saved'
            if not isinstance(reason,str) or not re.fullmatch(r'[A-Za-z0-9_]{1,80}',reason): reason='not_saved'
            return empty(reason)
        except (OSError, ValueError, KeyError, TypeError): return empty('not_saved')
    try:
        if any(part.is_symlink() for part in (path,*path.parents)): raise ValueError('symlink')
        data=json.loads(path.read_bytes())
        if data['quote_sha']!=C.digest({k:v for k,v in data.items() if k!='quote_sha'}): raise ValueError('seal')
        if data['schema_version']!='jra-morning8-win-place-v1' or data['source']!='jra_official' or data['race_id']!=rid or data['race_date']!=day.isoformat() or data['quote_kind']!='current': raise ValueError('identity')
        official,observed,post,nominal=(dt.datetime.fromisoformat(data[k]) for k in ('official_at','observed_at','scheduled_post_at','nominal_time'))
        now=now or dt.datetime.now(dt.UTC)
        if any(v.utcoffset() is None for v in (official,observed,post,nominal,now)) or nominal!=dt.datetime.combine(day,dt.time(8),JST) or not nominal<=observed<post or not official<=observed<=now or official.astimezone(JST).date()!=day or post.astimezone(JST).date()!=day: raise ValueError('time')
        items=[]; horses=set();numbers=set()
        for row in data['rows']:
            horse,n,state=row['horse_id'],row['horse_number'],row['entry_status']
            if not isinstance(horse,str) or not HORSE_ID.fullmatch(horse) or type(n) is not int or not 1<=n<=18 or horse in horses or n in numbers or state not in ('started','cancelled','excluded'):raise ValueError('field')
            horses.add(horse);numbers.add(n)
            win=_number(row['win_odds']);lo=_number(row['place_low']);hi=_number(row['place_high'])
            if lo is None or hi is None or lo>hi:lo=hi=None
            weight=row.get('weight');diff=row.get('weight_diff');jockey=row.get('jockey_weight')
            if type(weight) is not int or weight<=0: weight=None
            if type(diff) is not int: diff=None
            if type(jockey) not in (int,float) or not math.isfinite(jockey) or jockey<=0: jockey=None
            items.append(Morning8OddsRow(horse_id=horse,horse_number=n,entry_status=state,win_odds=win,place_low=lo,place_high=hi,
                                         weight=weight,weight_diff=diff,jockey_weight=jockey))
        active=[row for row in items if row.entry_status=='started']
        win_count=sum(row.win_odds is not None for row in active);place_count=sum(row.place_low is not None for row in active)
        expected={'active_horses':len(active),'win_quoted_horses':win_count,'place_quoted_horses':place_count}
        if not active or data['coverage']!=expected:raise ValueError('coverage')
        return Morning8Odds(race_id=rid,status='available' if win_count==place_count==len(active) else 'partial',official_at=official,observed_at=observed,scheduled_post_at=post,**expected,rows=items)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):return empty('invalid_snapshot')

@router.get('/races/{race_id}/morning8-odds',response_model=Morning8Odds,tags=['odds'])
def morning8_odds(race_id:str,session:Session=Depends(get_session)):
    if not RACE_ID.fullmatch(race_id):raise HTTPException(status_code=422,detail='invalid race_id')
    race=queries.get_race(session,race_id)
    if race is None:raise HTTPException(status_code=404,detail='race not found')
    return read_snapshot(race)
