"""Audit whether exact historical UKC inputs had pre-10am receipt evidence.

A file date, update date, filesystem mtime, or later annual-pack acquisition is
not contemporaneous acquisition evidence. Read-only discovery; no downloads.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import datetime as dt
import json
from pathlib import Path
import sqlite3
import pandas as pd
from scripts import jrdb_10am_anchored_search as prior
from scripts.jrdb_morning184 import common as C

ROOT=C.ROOT
OUT=ROOT/'artifacts/sk-10am-pedigree-41-availability-20261128'
SOURCES=ROOT/'artifacts/sk-10am-pedigree-patterns204-20261126/sources.json'
CATALOG=ROOT/'artifacts/jrdb-archive200/catalog.sqlite3'
JST=dt.timezone(dt.timedelta(hours=9))

def stamp(s):
 try:
  v=dt.datetime.fromisoformat(s); return v if v.tzinfo is not None else None
 except (ValueError,TypeError): return None

def run():
 OUT.mkdir(parents=True,exist_ok=True,mode=0o700)
 source=C.sealed(C.read(SOURCES),'source_sha'); files=source['ukc_audit']['ukc_file_sha']
 panelref=prior.register(prior.OUT)['sources']['annual_panel']
 panel=pd.read_parquet(prior.winner.verified(panelref),columns=['race_id','race_date','year'])
 panel=panel.loc[panel.year.between(2021,2026)]
 assert panel.race_id.nunique()==12996
 race_day=panel.groupby('race_date').race_id.nunique().to_dict()
 ukc={}; errors=Counter()
 for text,sha in files.items():
  path=Path(text); day=path.parent.name
  try:
   parsed=dt.datetime.strptime(day,'%Y%m%d').date().isoformat()
   if path.name.upper() != ('UKC'+day[2:]+'.TXT'): raise ValueError('filename')
   if C.file_sha(path)!=sha: raise ValueError('sha')
   if parsed in ukc: raise ValueError('duplicate date')
   ukc[parsed]={'sha256':sha,'path':str(path)}
  except (OSError,ValueError) as exc: errors['input_'+str(exc)]+=1
 receipts=defaultdict(list); receipt_errors=Counter(); inspected=0
 for path in (ROOT/'artifacts').rglob('member-*.json'):
  try:
   obj=json.loads(path.read_bytes()); inspected+=1
   if obj.get('kind')!='UKC': continue
   if obj.get('member_receipt_id')!=C.digest({k:v for k,v in obj.items() if k!='member_receipt_id'}): raise ValueError('member_seal')
   parent=path.with_name('archive-'+obj['parent_archive_receipt_id']+'.json')
   if not parent.exists(): raise ValueError('parent_missing')
   archive=json.loads(parent.read_bytes())
   if archive.get('receipt_id')!=C.digest({k:v for k,v in archive.items() if k!='receipt_id'}): raise ValueError('archive_seal')
   if archive.get('requested_kind')!='UKC' or archive['archive_sha256']!=obj['archive_sha256']: raise ValueError('archive_binding')
   if archive.get('fetched_at')!=obj.get('fetched_at') or not obj.get('target_match'): raise ValueError('receipt_binding')
   blob=path.parent.parent/'blobs/sha256'/obj['member_sha256']; archive_blob=path.parent.parent/'blobs/sha256'/obj['archive_sha256']
   if not blob.is_file() or C.file_sha(blob)!=obj['member_sha256']: raise ValueError('blob_missing_or_changed')
   if not archive_blob.is_file() or C.file_sha(archive_blob)!=obj['archive_sha256']: raise ValueError('archive_blob_missing_or_changed')
   fetched,ready=stamp(obj.get('fetched_at')),stamp(obj.get('ready_at'))
   if not fetched or not ready or ready<fetched: raise ValueError('timestamps')
   day=obj.get('filename_date'); day0=dt.date.fromisoformat(day)
   before=ready<=dt.datetime.combine(day0,dt.time(10),JST)
   receipts[(day,obj['member_sha256'])].append({'member_receipt_path':str(path),'member_receipt_sha':C.file_sha(path),
    'archive_receipt_path':str(parent),'archive_receipt_sha':C.file_sha(parent),'fetched_at':obj['fetched_at'],
    'ready_at':obj['ready_at'],'before_10am':bool(before),'member_sha256':obj['member_sha256']})
  except (OSError,ValueError,KeyError,TypeError,json.JSONDecodeError) as exc:receipt_errors[str(exc)]+=1
 status=Counter(); byyear=defaultdict(Counter); matched=[]
 for day,source_ref in ukc.items():
  matches=receipts.get((day,source_ref['sha256']),[])
  before=[r for r in matches if r['before_10am']]
  kind='pre10_exact_member_proven' if before else 'same_member_later_only' if matches else 'no_matching_timed_receipt'
  status[kind]+=1; byyear[day[:4]][kind]+=1
  if matches: matched.append({'day':day,**source_ref,'classification':kind,'receipts':matches})
 targets=Counter()
 for day,races in race_day.items():
  source_ref=ukc.get(day)
  if not source_ref: kind='missing_source'
  else:
   matches=receipts.get((day,source_ref['sha256']),[])
   kind='pre10_exact_member_proven' if any(r['before_10am'] for r in matches) else 'same_member_later_only' if matches else 'no_matching_timed_receipt'
  targets[kind+'_days']+=1; targets[kind+'_races']+=int(races)
 with sqlite3.connect(CATALOG.as_uri()+'?mode=ro',uri=True) as conn:
  conn.execute('PRAGMA query_only=ON')
  rows=conn.execute("select variant,count(*),min(day),max(day),min(last_success),max(last_success) from targets where kind='UKC' group by variant order by variant").fetchall()
 catalog=[dict(zip(['variant','targets','min_day','max_day','earliest_recorded_success','latest_recorded_success'],r)) for r in rows]
 verified=[{'day':day,'member_sha256':sha,'receipts':v} for (day,sha),v in receipts.items() if any(x['before_10am'] for x in v)]
 result=C.seal({'source':prior.winner.ref(SOURCES),'panel':panelref,'code':prior.winner.ref(Path(__file__).resolve()),'source_file_count':len(files),'verified_source_files':len(ukc),'source_errors':dict(errors),'receipt_member_files_inspected':inspected,'receipt_errors':dict(receipt_errors),'all_source_results':dict(status),'by_year':dict(byyear),'evaluation_2021_2026':dict(targets),'evaluation_races':sum(race_day.values()),'evaluation_days':len(race_day),'verified_pre10_receipts':verified,'source_matching_receipts':matched,'catalog_snapshot':catalog,
  'interpretation':'Only byte-identical member with sealed archive/member receipts, intact local bytes, and ready_at <= 10:00 proves acquisition for that day. Absence of found receipt is unproven, not proof of unavailability. Snapshot, filesystem mtime and historical filename/update-date do not demonstrate original availability.'},'audit_sha')
 C.write(OUT/'report.json',result,immutable=True)
 print('output',OUT/'report.json');print('eval',dict(targets));print('all',dict(status));print('timed_days',sorted({x['day'] for x in verified}));print('receipt_errors',dict(receipt_errors))

if __name__=='__main__':run()
