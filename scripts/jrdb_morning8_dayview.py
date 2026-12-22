"""Early race cards and honest 08:00 official quote snapshots.

The existing morning pipeline owns the JRDB collector and registration lock.
This job populates that same resumable state, without requiring history to be ready.
JRA quote pages are never archived: only parsed, time-stamped numeric snapshots.
"""
from __future__ import annotations
import argparse
import datetime as dt
import json
import math
from pathlib import Path
from scripts.jrdb_morning184 import common as C, pipeline
from scripts import jrdb_10am_purchase_live as existing

JST=existing.JST
SETTINGS=existing.SETTINGS
BASE=C.ROOT/'artifacts/source-exclusive180/morning8'

def _now(clock):return clock().astimezone(JST)

def bootstrap(settings,day,clock,backend=None):
    """Collect into the existing pipeline journal, then register cards independently of history."""
    backend=backend or pipeline.NativeBackend()
    root=Path(settings['artifact_root'])/day.isoformat()/'morning';root.mkdir(parents=True,exist_ok=True,mode=0o700)
    path=root/'pipeline-state.json'
    with C.lock(root/'pipeline.lock'):
        state=C.read(path) if path.exists() else {'day':str(day),'attempts':0,'steps':{}}
        if path.exists():
            C.require(state.get('state_sha')==pipeline.identity({k:v for k,v in state.items() if k!='state_sha'}),'MORNING8_STATE_INVALID')
        C.require(state['day']==str(day),'MORNING8_STATE_DAY_DIFFERS')
        state={k:v for k,v in state.items() if k!='state_sha'}
        collection_path=state.get('collection_path')
        if collection_path:
            C.require(C.file_sha(collection_path)==state['collection_file_sha'],'MORNING8_COLLECTION_CHANGED')
            collection=C.read(collection_path)
        else:
            C.require(state.get('attempts',0)==0 and not state.get('pending_collection_out'),'MORNING8_PREVIOUS_COLLECTION_UNCONFIRMED')
            target=root/'collector'; C.require(not target.exists(),'MORNING8_COLLECTOR_EXISTS')
            state.update(attempts=1,pending_collection_out=str(target));pipeline.write_state(path,state)
            collection,collection_path=backend.collect(settings,day,target,None,clock)
            state.update(collection_path=str(collection_path),collection_file_sha=C.file_sha(collection_path));pipeline.write_state(path,state)
            collection=C.read(collection_path)
        C.require(bool(collection.get('entry_manifest_path')),'MORNING8_ENTRY_RAW_UNAVAILABLE')
        entries=backend.entries(settings,day,collection,root/'entries',clock)
        state.setdefault('steps',{})['entries']=entries;state['entry_manifest_path']=collection['entry_manifest_path'];pipeline.write_state(path,state)
        return {'status':'READY','day':str(day),'entry':entries,'collection_path':str(collection_path),
                'collection_file_sha':C.file_sha(collection_path),'capture_status':collection.get('status'),
                'capture_kinds':sorted(x.get('kind') for x in collection.get('member_receipts',[])),
                'missing_kinds':collection.get('missing_kinds',[]),
                'history_dependency':False,'observed_at':clock().isoformat()}

def headers(settings,day,clock,entry):
    """Cache official pages per venue; preserve each successfully parsed header receipt."""
    root=BASE/str(day)/'headers';root.mkdir(parents=True,exist_ok=True,mode=0o700)
    race_ids=sorted({r['race_id'] for r in entry['entry']['native_rows']});out={}
    stop=min(dt.datetime.combine(day,dt.time(8),JST),
             min(dt.datetime.fromisoformat(r['post_time'])-dt.timedelta(minutes=95) for r in entry['entry']['native_rows']))
    def guard():C.require(_now(clock).date()==day and _now(clock)<stop, 'MORNING8_HEADER_WINDOW_ELAPSED')
    with existing.collector_session(settings,clock,before_send=guard) as collector:
        for rid in race_ids:
            path=root/(rid+'.json')
            if path.exists():
                saved=C.sealed(C.read(path),'receipt_sha')
                C.require(saved.get('race_id')==rid and saved.get('race_date')==str(day),'MORNING8_STORED_HEADER_DIFFERS')
                out[rid]={'status':'CAPTURED','path':str(path)};continue
            try:
                receipt=collector.collect_headers(entry_receipt=entry['entry'],expected_entry_receipt_sha=entry['entry_sha'],day=day,race_ids=[rid])[0]
                C.write(path,C.seal(receipt,'receipt_sha'),immutable=True);out[rid]={'status':'CAPTURED','path':str(path)}
            except Exception as exc:out[rid]={'status':'UNAVAILABLE','reason':C.safe_reason(exc)}
    return out


def capture_0800(settings,day,clock,entry,backend=None):
    """Save a separate after-08:00 JRDB cohort; never alter morning seals."""
    backend=backend or pipeline.NativeBackend()
    root=BASE/str(day);statepath=root/'jrdb-0800-status.json'
    first=dt.datetime.combine(day,dt.time(8),JST)
    stop=min(dt.datetime.combine(day,dt.time(8,20),JST),
             min(dt.datetime.fromisoformat(r['post_time'])-dt.timedelta(minutes=95) for r in entry['entry']['native_rows']))
    C.require(_now(clock)>=first,'MORNING8_REFRESH_BEFORE_0800')
    prior=C.sealed(C.read(statepath),'status_sha') if statepath.exists() else None
    if prior:
        C.require(C.file_sha(prior['collection_path'])==prior['collection_file_sha'],'MORNING8_REFRESH_COLLECTION_CHANGED')
    if prior and prior['capture_status']=='COMPLETE':return prior
    if _now(clock)>=stop:return prior or {'capture_status':'WINDOW_CLOSED_FOR_90M','missing_kinds':['BAC','KYI','UKC','CYB','CHA']}
    if prior and (not prior.get('retryable_missing') or prior['attempt']>=2):return prior
    attempt=(prior['attempt']+1) if prior else 1
    out=root/('jrdb-0800' if attempt==1 else f'jrdb-0800-resume-{attempt:04d}')
    C.require(not out.exists(),'MORNING8_REFRESH_INFLIGHT_OR_UNCONFIRMED')
    def guarded_clock():
        now=clock();local=now.astimezone(JST)
        C.require(first<=local<stop and local.date()==day,'MORNING8_REFRESH_WINDOW_ELAPSED')
        return now
    captured,path=backend.collect(settings,day,out,prior['collection_path'] if prior else None,guarded_clock)
    receipts=captured.get('member_receipts',[])
    kinds=[r['kind'] for r in receipts]
    C.require(len(kinds)==len(set(kinds)) and set(kinds)<={'BAC','KYI','UKC','CYB','CHA'},'MORNING8_REFRESH_KIND_INVALID')
    for receipt in receipts:
        fetched=dt.datetime.fromisoformat(receipt['fetched_at']);ready=dt.datetime.fromisoformat(receipt['ready_at'])
        C.require(fetched.tzinfo is not None and ready.tzinfo is not None and first<=fetched<=ready<stop,
                  'MORNING8_REFRESH_RECEIPT_TIME_INVALID')
    result={'capture_status':captured.get('status'),'attempt':attempt,'collection_path':str(path),
            'collection_file_sha':C.file_sha(path),'missing_kinds':captured.get('missing_kinds',[]),
            'retryable_missing':captured.get('retryable_missing',[]),
            'captured_kinds':sorted(kinds),
            'captured_times':{r['kind']:{'fetched_at':r['fetched_at'],'ready_at':r['ready_at']} for r in receipts},
            'started_at':captured.get('started_at'),'completed_at':captured.get('completed_at'),
            'registered_for_prediction':False}
    C.write(statepath,C.seal(result,'status_sha'));return result


def official_context_0800(settings,day,clock,entry):
    """Save permissible official changes and track/weather originals after 08:00."""
    from horseracing_scrape.jra.models import KIND_ACCESS_J,KIND_CHANGES
    from horseracing_scrape.jra.navigate import ACCESS_J_CNAME,ACCESS_J_URL,CHANGES_CNAME,CHANGES_URL
    from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
    root=BASE/str(day)/'official-context';store=ArtifactStore(root)
    first=dt.datetime.combine(day,dt.time(8),JST)
    stop=min(dt.datetime.combine(day,dt.time(8,20),JST),
             min(dt.datetime.fromisoformat(r['post_time'])-dt.timedelta(minutes=95) for r in entry['entry']['native_rows']))
    routes=(('changes',CHANGES_URL,CHANGES_CNAME,KIND_CHANGES),('track_weather',ACCESS_J_URL,ACCESS_J_CNAME,KIND_ACCESS_J))
    def existing_result(name):
        path=root/(name+'.json')
        if not path.exists():return None
        value=C.sealed(C.read(path),'receipt_sha');observed=dt.datetime.fromisoformat(value['observed_at'])
        C.require(value['day']==str(day) and value['kind']==name and first<=observed<stop
                  and C.file_sha(value['blob_path'])==value['body_sha256'],'MORNING8_CONTEXT_CHANGED')
        return {'status':'CAPTURED','receipt':str(path),'observed_at':value['observed_at']}
    if _now(clock)>=stop:
        return {name:existing_result(name) or {'status':'WINDOW_CLOSED_FOR_90M'} for name,_,_,_ in routes}
    def guard():
        local=_now(clock);C.require(local.date()==day and first<=local<stop,'MORNING8_CONTEXT_WINDOW_ELAPSED')
    out={}
    with existing.collector_session(settings,clock,before_send=guard) as collector:
        for name,url,cname,kind in routes:
            prior=existing_result(name)
            if prior:out[name]=prior;continue
            try:
                response=collector._response(collector.fetcher.post(url,cname,kind=kind),day)
                C.require(first<=response.fetched_at<stop,'MORNING8_CONTEXT_TIME_INVALID')
                collector._parse('changes' if name=='changes' else 'baba',response,day)
                sha=store.put_blob(response.raw);C.require(sha==response.raw_sha256,'MORNING8_CONTEXT_BYTES_INVALID')
                path=root/(name+'.json')
                C.write(path,C.seal({'day':str(day),'kind':name,'source':'jra_official','observed_at':response.fetched_at.isoformat(),
                                    'body_sha256':sha,'blob_path':str(root/'blobs/sha256'/sha)},'receipt_sha'),immutable=True)
                out[name]={'status':'CAPTURED','receipt':str(path),'observed_at':response.fetched_at.isoformat()}
            except Exception as error:out[name]={'status':'UNAVAILABLE','reason':C.safe_reason(error)}
    return out

def prices(settings,day,clock,entry):
    """Fetch each race once, after 08:00; record quote and observation timestamps independently."""
    from horseracing_scrape.fetch import FetchRefused
    from horseracing_scrape.jra.models import KIND_ODDS_WIN
    from horseracing_scrape.jra.navigate import Walker,odds_cname_race_no,race_links
    from scripts.source_exclusive180.official import _field,_canonical_rows
    root=BASE/str(day)/'races';root.mkdir(parents=True,exist_ok=True,mode=0o700)
    races={}
    for row in entry['entry']['native_rows']:
        rid=row['race_id']; post=dt.datetime.fromisoformat(row['post_time'])
        C.require(rid not in races or races[rid]==post,'MORNING8_POST_TIME_CONFLICT');races[rid]=post
    # Stop five minutes before the earliest race's 90-minute prediction slot,
    # even if no shared hold has been published yet.
    stop=min(dt.datetime.combine(day,dt.time(8,20),JST),
             min(post-dt.timedelta(minutes=95) for post in races.values()))
    nominal=dt.datetime.combine(day,dt.time(8),JST)
    def saved_result(rid,dest):
        saved=C.sealed(C.read(dest),'quote_sha')
        observed=dt.datetime.fromisoformat(saved['observed_at']);official=dt.datetime.fromisoformat(saved['official_at'])
        C.require(saved['race_id']==rid and saved['race_date']==str(day) and saved['quote_kind']=='current'
                  and nominal<=observed<min(stop,races[rid]) and official<=observed,'MORNING8_STORED_QUOTE_DIFFERS')
        coverage=saved['coverage']
        complete=coverage['active_horses']>0 and coverage['win_quoted_horses']==coverage['place_quoted_horses']==coverage['active_horses']
        return {'status':'CAPTURED' if complete else 'PARTIAL','path':str(dest),'quote_kind':'current',
                'observed_at':saved['observed_at'],'coverage':coverage}
    if _now(clock)>=stop:
        return {rid:(saved_result(rid,root/rid/'official-win-place-odds.json')
                     if (root/rid/'official-win-place-odds.json').is_file()
                     else {'status':'PRICE_WINDOW_CLOSED_FOR_90M'}) for rid in races}
    def guard():
        now=_now(clock);C.require(now.date()==day and dt.time(8)<=now.time() and now<stop,'MORNING8_PRICE_WINDOW_ELAPSED')
    results={}
    with existing.collector_session(settings,clock,before_send=guard) as collector:
        links={};target={(r[4:6],int(r[-2:])):r for r in races}
        for venue,page in Walker(collector.fetcher,date=day).day_pages('odds'):
            collector._response(page,day)
            for link in race_links(page.text):
                rid=target.get((venue.venue_code,odds_cname_race_no(link.cname)))
                if rid is not None:
                    C.require(rid not in links,'MORNING8_ODDS_LINK_DUPLICATE');links[rid]=link
        for rid in sorted(races,key=lambda r:(races[r],r)):
            dest=root/rid/'official-win-place-odds.json'
            if dest.is_file():
                results[rid]=saved_result(rid,dest);continue
            if rid not in links:results[rid]={'status':'ODDS_LINK_UNAVAILABLE'};continue
            if clock()>=races[rid]:results[rid]={'status':'ALREADY_STARTED'};continue
            try:
                link=links[rid];response=collector._response(collector.fetcher.post(link.url,link.cname,kind=KIND_ODDS_WIN),day)
                quote=collector._parse('odds',response,day)
                C.require(quote.race_id==rid,'MORNING8_ODDS_RACE_DIFFERS')
                if quote.kind != 'current':
                    results[rid]={'status':'CURRENT_ODDS_UNAVAILABLE','reason':'PREVIOUS_DAY_FINAL' if quote.kind=='prev_day_final' else 'NOT_CURRENT'}
                    continue
                field=_field(entry['entry'],entry['entry_sha'],day,[rid])[rid];rows=_canonical_rows(quote.rows,field)
                C.require(nominal<=response.fetched_at<min(stop,races[rid]) and quote.official_at is not None
                          and quote.official_at<=response.fetched_at,'MORNING8_ODDS_TIME_INVALID')
                items=[{'horse_id':row.horse_id,'horse_number':n,'win_odds':row.win_odds,'place_low':row.place_low,
                        'place_high':row.place_high,'entry_status':row.entry_status,
                        'weight':row.weight,'weight_diff':row.weight_diff,'jockey_weight':row.jockey_weight} for n,row in sorted(rows.items())]
                if not any(r['win_odds'] is not None or r['place_low'] is not None for r in items):
                    results[rid]={'status':'CURRENT_ODDS_UNAVAILABLE','reason':'NOT_ON_SALE_OR_NO_PRICES'}
                    continue
                active=[r for r in items if r['entry_status']=='started']
                coverage={'active_horses':len(active),
                          'win_quoted_horses':sum(r['win_odds'] is not None and math.isfinite(r['win_odds']) and r['win_odds']>=1 for r in active),
                          'place_quoted_horses':sum(r['place_low'] is not None and r['place_high'] is not None
                                                    and math.isfinite(r['place_low']) and math.isfinite(r['place_high'])
                                                    and 1<=r['place_low']<=r['place_high'] for r in active)}
                C.require(coverage['active_horses']>0,'MORNING8_NO_ACTIVE_HORSES')
                value=C.seal({'schema_version':'jra-morning8-win-place-v1','source':'jra_official','race_id':rid,
                    'race_date':str(day),'nominal_time':dt.datetime.combine(day,dt.time(8),JST).isoformat(),
                    'observed_at':response.fetched_at.isoformat(),'official_at':quote.official_at.isoformat() if quote.official_at else None,
                    'scheduled_post_at':races[rid].isoformat(),'quote_kind':quote.kind,'body_sha256':response.raw_sha256,
                    'entry_receipt_sha':entry['entry_sha'],'rows':items,'coverage':coverage,'raw_odds_retained':False},'quote_sha')
                C.write(dest,value,immutable=True);results[rid]=saved_result(rid,dest)
            except FetchRefused:
                results[rid]={'status':'OFFICIAL_COLLECTION_REFUSED'};break
            except Exception as exc:
                results[rid]={'status':'UNAVAILABLE','reason':C.safe_reason(exc)}
    for rid in races:results.setdefault(rid,{'status':'NOT_CAPTURED'})
    return results

def run(*,send=False,clock=lambda:dt.datetime.now(dt.UTC)):
    from scripts.source_exclusive180 import service
    settings,config,policy=C.load_settings(SETTINGS);now=_now(clock);day=now.date();stamp=str(day)
    enabled=settings['enabled'] and not policy.get('collection_paused') and stamp in policy['capture_only_dates'] and stamp in config['official_calendar']['venues_by_day'] and stamp<=settings['expires']
    if not send:return {'status':'PLAN_ONLY','day':stamp,'enabled':enabled,'entry_start':'07:20','odds_start':'08:00','odds_stop':'08:20'}
    if not enabled:return {'status':'NO_APPROVED_MEETING','day':stamp}
    root=BASE/stamp;root.mkdir(parents=True,exist_ok=True,mode=0o700)
    with C.lock(root/'run.lock'):
        if dt.time(7,20)<=now.time()<dt.time(8):
            prior=root/'early-status.json'
            if prior.is_file():
                last=C.sealed(C.read(prior),'status_sha')
                if last.get('status')=='COMPLETE':return last
            result={'day':stamp,'phase':'EARLY','started_at':clock().isoformat()}
            try:
                result['jrdb']=bootstrap(settings,day,clock)
                entry=service.load_entry_runtime(settings['model_config_path'],day=day)
                result['official_headers']=headers(settings,day,clock,entry)
                result['status']='COMPLETE' if result['jrdb']['capture_status']=='COMPLETE' and not result['jrdb']['missing_kinds'] and set(result['jrdb']['capture_kinds'])=={'BAC','KYI','UKC','CYB','CHA'} and all(x['status']=='CAPTURED' for x in result['official_headers'].values()) else 'PARTIAL'
            except Exception as exc:
                result.update(status='UNAVAILABLE',reason=C.safe_reason(exc))
                statepath=Path(settings['artifact_root'])/stamp/'morning/pipeline-state.json'
                if statepath.is_file():
                    state=C.read(statepath)
                    if state.get('collection_path') and Path(state['collection_path']).is_file():
                        c=C.read(state['collection_path'])
                        result['jrdb']={'capture_status':c.get('status'),'missing_kinds':c.get('missing_kinds',[]),
                                        'capture_kinds':sorted(x['kind'] for x in c.get('member_receipts',[]))}
            result['finished_at']=clock().isoformat();C.write(root/'early-status.json',C.seal(result,'status_sha'));return result
        if dt.time(8)<=now.time()<dt.time(8,20):
            prior=root/'odds-status.json'
            if prior.is_file():
                last=C.sealed(C.read(prior),'status_sha')
                if last.get('status')=='COMPLETE':return last
            result={'day':stamp,'phase':'ODDS','started_at':clock().isoformat()}
            try:
                try:entry=service.load_entry_runtime(settings['model_config_path'],day=day)
                except service.ServiceNotReady as error:
                    if str(error)!='NATIVE_ENTRY_RECEIPT_NOT_REGISTERED':raise
                    result['jrdb_registration']=bootstrap(settings,day,clock)
                    entry=service.load_entry_runtime(settings['model_config_path'],day=day)
                try:result['jrdb_0800']=capture_0800(settings,day,clock,entry)
                except Exception as exc:result['jrdb_0800']={'capture_status':'UNAVAILABLE','reason':C.safe_reason(exc)}
                try:result['official_context']=official_context_0800(settings,day,clock,entry)
                except Exception as exc:result['official_context']={'status':'UNAVAILABLE','reason':C.safe_reason(exc)}
                result['races']=prices(settings,day,clock,entry)
                context=result['official_context']
                result['status']='COMPLETE' if result['jrdb_0800'].get('capture_status')=='COMPLETE' and not result['jrdb_0800'].get('missing_kinds') and set(context)=={'changes','track_weather'} and all(x['status']=='CAPTURED' for x in context.values()) and all(x['status']=='CAPTURED' for x in result['races'].values()) else 'PARTIAL'
            except Exception as exc:result.update(status='UNAVAILABLE',reason=C.safe_reason(exc))
            result['finished_at']=clock().isoformat();C.write(root/'odds-status.json',C.seal(result,'status_sha'));return result
        return {'status':'OUTSIDE_WINDOW','day':stamp}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--send',action='store_true');args=parser.parse_args()
    print(json.dumps(run(send=args.send),ensure_ascii=False,sort_keys=True))
