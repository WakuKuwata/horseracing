"""Build research-only 41 candidate inputs from a timestamped JRDB morning UKC."""
import datetime as dt
from pathlib import Path
import pandas as pd
from horseracing_scrape.jrdb.errors import JrdbDecodeError
from scripts import jrdb_dam_phenotype_features as P, jrdb_pedigree_41_staging as S
from scripts.jrdb_morning184 import collector as morning

C=S.C

def build(day, cutoff, manifest_path, entry_reference, stage_path=S.OUT/'manifest.json'):
    stage=C.sealed(C.read(stage_path),'manifest_sha')
    C.require(stage['status']=='STAGED_NOT_ACTIVATED' and day.year==2026, 'PEDIGREE_STAGE_INVALID')
    manifest=C.sealed(C.read(manifest_path),'manifest_sha')
    C.require(manifest['day']==day.isoformat() and manifest['decode_profile']=='jrdb_canonical', 'PEDIGREE_MORNING_MANIFEST_INVALID')
    member=manifest['files']['UKC']; archive=manifest['archives']['UKC']
    observed=dt.datetime.fromisoformat(member['observed_at']); end=dt.datetime.combine(day,dt.time(10),dt.timezone(dt.timedelta(hours=9)))
    C.require(observed.tzinfo is not None and observed<=min(cutoff,end) and member['observed_at']==archive['observed_at']
              and member['source']==archive['source']=='jrdb' and member['archive_sha256']==archive['sha256'], 'PEDIGREE_UKC_TIME_INVALID')
    for item in (member,archive): C.require(C.file_sha(item['path'])==item['sha256'], 'PEDIGREE_SOURCE_CHANGED')
    capture=C.read(Path(manifest_path).parent/'capture-result.json')
    archives=[r for r in capture['archive_receipts'] if r['requested_kind']=='UKC']
    members=[r for r in capture['member_receipts'] if r['kind']=='UKC']
    C.require(len(archives)==len(members)==1, 'PEDIGREE_RECEIPT_MISSING')
    receipt, member_receipt=archives[0],members[0]
    times=[dt.datetime.fromisoformat(receipt[k]) for k in ('requested_at','fetched_at','processing_completed_at')]
    C.require(all(t.tzinfo is not None for t in times) and times==sorted(times) and times[-1]<=min(cutoff,end)
              and times[0].astimezone(end.tzinfo).date()==day and times[1]==observed
              and receipt['status']=='CAPTURED' and receipt['requested_date']==day.isoformat()
              and receipt['requested_variant']=='daily' and receipt['source_stage']=='SINGLE_FILE'
              and receipt['archive_sha256']==archive['sha256']
              and receipt['receipt_id']==morning.receipt_digest({k:v for k,v in receipt.items() if k!='receipt_id'})
              and member_receipt['member_receipt_id']==morning.receipt_digest({k:v for k,v in member_receipt.items() if k!='member_receipt_id'})
              and member_receipt['parent_archive_receipt_id']==receipt['receipt_id']
              and member_receipt['member_sha256']==member['sha256']
              and member_receipt['ready_at']==receipt['processing_completed_at'], 'PEDIGREE_RECEIPT_INVALID')
    name,content=morning._unpack(Path(archive['path']).read_bytes(),f'UKC{day:%y%m%d}.zip','UKC',day)
    C.require(name==member_receipt['member_name'] and content==Path(member['path']).read_bytes()
              and member_receipt==morning.make_member_receipt(receipt,name,content,kind='UKC',data_date=day,layout_sha=None),
              'PEDIGREE_MEMBER_INVALID')
    C.require(C.file_sha(entry_reference['path'])==entry_reference['file_sha'],'PEDIGREE_ENTRY_CHANGED')
    entry=C.read(entry_reference['path'])
    entry_observed=dt.datetime.fromisoformat(entry['observed_at'])
    C.require(C.digest(entry)==entry_reference['semantic_sha'] and entry['day']==day.isoformat()
              and entry['status']=='COMMITTED' and entry['decode_profile']=='jrdb_canonical'
              and entry_observed.tzinfo is not None and entry_observed<=cutoff
              and entry['raw_sha256'].get('UKC')==member['sha256'], 'PEDIGREE_ENTRY_INVALID')
    entrants=pd.DataFrame(entry['native_rows'])[['race_id','horse_id','race_date']]
    C.require(not entrants.duplicated(['race_id','horse_id']).any(), 'PEDIGREE_FIELD_DUPLICATED')
    records={}; conflicts=set(); maximum=day.strftime('%Y%m%d')
    for raw in Path(member['path']).read_bytes().splitlines():
        C.require(len(raw)==P.raw197.RECORD['UKC'], 'PEDIGREE_UKC_RECORD_LENGTH_INVALID')
        updated=P.raw197.text(raw,269,8); birth=P.raw197.text(raw,158,8)
        if not (len(updated)==8 and updated.isascii() and updated.isdigit() and '19000101'<=updated<=maximum): continue
        try: horse,birthday=P.horse_identity(P.raw197.text(raw,1,8),birth,day.year)
        except (ValueError,JrdbDecodeError): continue
        sire=P.name_key(P.raw197.text(raw,50,36),P.raw197.text(raw,166,4))
        if birthday>day.isoformat() or sire is None or not sire[-4:]<birth[:4]: continue
        if horse in records and records[horse]!=sire: conflicts.add(horse)
        records[horse]=sire
    lookup=pd.DataFrame([(k,v) for k,v in records.items() if k not in conflicts],columns=['horse_id','sire'])
    field=entrants.merge(lookup,on='horse_id',how='left',validate='many_to_one',sort=False)
    identity_conflicts=0
    if prior:=stage.get('prior_identities'):
        identities=pd.read_parquet(S.E.prior.winner.verified(prior))
        C.require(not identities.horse_id.duplicated().any(), 'PEDIGREE_PRIOR_IDENTITY_DUPLICATED')
        field=field.merge(identities,on='horse_id',how='left',validate='many_to_one',sort=False)
        invalid=field.prior_sire.notna() & (field.ambiguous.fillna(False).astype(bool)
                   | (field.sire.notna() & field.sire.ne(field.prior_sire)))
        identity_conflicts=int(invalid.sum())
        field.loc[invalid,'sire']=None
        field=field.drop(columns=['prior_sire','ambiguous'])
    totals=pd.read_parquet(S.E.prior.winner.verified(stage['sire_totals']))
    own=pd.read_parquet(S.E.prior.winner.verified(stage['horse_contributions']))
    field['candidate_sire_turf_long']=S.values(field,totals,own)
    return field,{'day':day.isoformat(),'cutoff':cutoff.isoformat(),'observed_at':observed.isoformat(),
                  'member_sha':member['sha256'],'archive_receipt_id':receipt['receipt_id'],
                  'member_receipt_id':member_receipt['member_receipt_id'],'ready_at':receipt['processing_completed_at'],
                  'manifest_sha':manifest['manifest_sha'],'stage_sha':stage['manifest_sha'],
                  'entry_observed_at':entry_observed.isoformat(),
                  'rows':len(field),'sire_matched':int(field.sire.notna().sum()),
                  'feature_nonmissing':int(field.candidate_sire_turf_long.notna().sum()),'conflicts':len(conflicts),
                  'historical_identity_conflicts':identity_conflicts,
                  'status':'PREPOST_UKC_VERIFIED',
                  'historical_ukc_earliest_availability_proven':False}

if __name__=='__main__':
    day=dt.date(2026,11,28); settings=C.read('config/jrdb-morning184-20261128.json'); activation=C.read(settings['model_config_path'])
    manifest=C.ROOT/'artifacts/jrdb-morning184/runs/2026-11-28/morning/collector/entry-manifest.json'
    cutoff=dt.datetime(2026,11,28,10,tzinfo=dt.timezone(dt.timedelta(hours=9)))
    frame,proof=build(day,cutoff,manifest,activation['entry_receipts'][day.isoformat()])
    path=S.OUT/'canary-2026-11-28.parquet'; frame.to_parquet(path,index=False)
    proof['feature_file']=S.reference(path)
    C.write(S.OUT/'canary-2026-11-28.json',C.seal(proof,'canary_sha'),immutable=True)
    print(proof)
