"""Audit saved PDF recovery against previously frozen independent image readings only."""
from pathlib import Path
from collections import defaultdict
import datetime,hashlib,json,re,traceback
ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'artifacts/highhit-pdf-payout-recovery-20261107'
OUT=BASE/'extract-independent'
EX=BASE/'extract-retry01'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def require(ok,why):
 if not ok:raise ValueError(why)
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
def save(path,value):
 with path.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def bind_verify(bindings):
 for name,digest in bindings.items():require(sha(ROOT/name)==digest,'Changed binding:'+name)
def groups(rows,tol):
 result=[]
 for r in sorted(rows,key=lambda r:(-r['y'],r['x'],r['index'])):
  at=next((g for g in result if g['baseline']-r['y']<=tol),None)
  if at is None:at={'baseline':r['y'],'records':[]};result.append(at)
  at['records'].append(r)
 for g in result:
  g['records'].sort(key=lambda r:(r['x'],r['index']))
  g['text']=''.join(r['token'] for r in g['records'])
 return result

def audit():
 freeze=read(OUT/'protocol-retry01.json');bind_verify(freeze['bindings'])
 parent_protocol=read(BASE/'protocol-retry01.json')
 require(len(parent_protocol['inputs_and_source_sha256'])==68,'Retry68 bindings')
 bind_verify(parent_protocol['inputs_and_source_sha256'])
 oldproto=read(BASE/'protocol.json');require(len(oldproto['inputs_and_source_sha256'])==35,'Original35 bindings');bind_verify(oldproto['inputs_and_source_sha256'])
 for directory in [EX,BASE/'extract']:
  manifest=read(directory/'files-sha256.json')
  for name,digest in manifest.items():require(sha(directory/name)==digest,'Artifact manifest:'+name)
  require(set(manifest)=={str(p.relative_to(directory)) for p in directory.rglob('*') if p.is_file() and p.name!='files-sha256.json'},'Complete manifest closure')
 gt=read(BASE/'visual-groundtruth-independent-v2.json')
 require(sha(BASE/'visual-groundtruth-independent.json')=='cca4560c754bbdcc21bbfdc491d86934048ea826b3a3f80d120ed7055c63c121','Original independent groundtruth hash')
 require(not gt['candidate_extraction_result_read_before_record'] and not gt['saved_teacher_used_to_populate_this_record'],'Groundtruth prior independence')
 bind_verify(gt['image_bindings'])
 require(gt['recorded_at_utc']<oldproto['created_at_utc'],'Groundtruth predates original extraction freeze')
 summary=read(EX/'summary.json');require(summary['races']==12 and summary['pages']==7 and summary['template_signatures']==15 and summary['numbered_fonts']==12,'Summary cardinality')
 require(summary['source_protocol_sha256']==sha(BASE/'protocol-retry01.json'),'Parent protocol pointer')
 for key in ['formal_training_rows_promoted','ML_fits','ROI_scoring','network_calls','database_calls']:require(summary[key]==0,'Scope:'+key)
 require(summary['wholefield_join_pending'] and summary['all15_original_PDF_visual_check_pending'],'Primary pending status preserved')
 failure=read(BASE/'extract/failure.json');require(failure['stage']=='fixed_layout' and failure['error']=='Payout column without supported header','Original failure retained')
 for name in ['characters.json','raw-content-codes.json','raw-code-parity.json','source-fonts.json','semantic-templates.json','unmapped-characters.json','restored-text.txt']:
  require((EX/name).read_bytes()==(BASE/'extract'/name).read_bytes(),'Unchanged successful prefix:'+name)
 require(read(EX/'unmapped-characters.json')==[],'No unknown target glyph')
 races=read(EX/'races.json');traces=read(EX/'layout-trace.json');pages=read(EX/'characters.json');fonts=read(EX/'source-fonts.json');templates=read(EX/'semantic-templates.json');outline=read(ROOT/'artifacts/highhit-pdf-glyph-20261107/exact-outline-probe.json')
 contact=read(ROOT/'artifacts/highhit-pdf-glyph-20261107/glyph-visual-independent.json')
 cells={c['cell']:c for c in contact['cells']};signature_numbers={c['signature']:cells[c['cell']]['read_number'] for c in outline['contact_sheet_order']}
 require(len(signature_numbers)==15 and set(signature_numbers.values())==set(range(1,16)),'Independent15 semantics')
 for signature,template in templates.items():
  require(hashlib.sha256(canonical(template['payload'])).hexdigest()==signature and template['number']==signature_numbers[signature],'Exact full payload/semantic')
 probe={(r['font_sha256'],r['glyph']):r for r in outline['records']}
 fontmap={};glyph_rows=[]
 for f in fonts:
  require(f['font_sha256'] not in fontmap,'Unique source font bytes in this document')
  fontmap[f['font_sha256']]=f
  require(f['encoding_mode']['ToUnicode_present'] is False,'No ToUnicode mode')
  differences=f['encoding_mode']['Encoding']['/Differences'];code=None;decoded={}
  for x in differences:
   if isinstance(x,int):code=x
   else:decoded[str(code)]=x[1:];code+=1
  require(set(decoded)==set(f['codes']),'Complete Differences code coverage')
  for code,mapping in f['codes'].items():
   r=probe[(f['font_sha256'],mapping['glyph'])]
   require(decoded[code]==mapping['glyph'] and mapping['signature']==r['signature'] and mapping['number']==signature_numbers[r['signature']],'Raw code/font/glyph identity')
   payload={k:r[k] for k in ['fontMatrix','advance','path']}
   require(canonical(payload)==canonical(templates[r['signature']]['payload']),'Source glyph full payload')
   glyph_rows.append({'page0':f['page0'],'font_object':f['object'],'font_sha256':f['font_sha256'],'raw_code':int(code),'number':mapping['number'],'signature':mapping['signature']})
 require(len(fontmap)==12 and len(glyph_rows)==36,'Twelve fonts and36 glyph identities')
 nativefonts=read(EX/'pdfium-font-data.json')
 for f in fonts:require(any(n['page0']==f['page0'] and n['sha256']==f['font_sha256'] and n['bytes']==f['font_bytes'] for n in nativefonts),'PDFium font bytes metadata equality')
 rawseq=defaultdict(list);charseq=defaultdict(list);seen=set()
 for r in read(EX/'raw-content-codes.json'):rawseq[(r['page0'],r['font_sha256'])].append(r['raw_code'])
 for page in pages:
  for r in page['characters']:
   if not r['numbered_font_character']:continue
   require(not r['generated'] and r['font_sha256'] in fontmap,'Target original character identity')
   mapping=fontmap[r['font_sha256']]['codes'][str(r['unicode'])]
   require(r['token']=='[h'+str(mapping['number'])+']','Original code maps exact token')
   m=r['text_object_matrix'];require(m[0]>0 and m[3]>0 and m[1]==0 and m[2]==0,'Target transform not rotated')
   charseq[(page['page0'],r['font_sha256'])].append(r['unicode']);seen.add((r['font_sha256'],r['unicode']))
 require(dict(rawseq)==dict(charseq) and len(rawseq)==12,'All page/font raw/PDFium code sequences')
 require(len(seen)==36,'All36 font/code identities occur on original pages')
 compact=lambda t:re.sub(r'\s+','',t)
 header=re.compile(r'\d{1,2}月\d{1,2}日.*?[（(]20\d{2}年\d{1,2}京都[）)].*?第\d{1,2}日第\d{1,2}競走')
 checked=[]
 require(len(races)==len(traces)==len(gt['races'])==12,'Twelve full records')
 for r,t,g in zip(races,traces,gt['races'],strict=True):
  expected={'race':g['race_number'],'race_date':g['date'],'venue':g['venue'],'venue_code':g['venue_code'],'kai':g['meeting'],'nichime':g['meeting_day'],'race_id':g['race_id_from_visible_header'],'page0':g['page1']-1,'column':0 if g['column']=='left' else 1,'n':g['printed_n'],'field_horse_numbers':g['started_numbers_top_to_bottom'],'program_race_number_annotation':g['program_order_change_note_original_number'],'program_annotation_remapped':False}
  require(all(r[k]==v for k,v in expected.items()),'Independent visual identity/full started field/order:'+r['race_id'])
  require([[p['horse_number'],p['payout_yen']] for p in r['win']]==[g['win_pair']],'Independent visual WIN pair:'+r['race_id'])
  require([[p['horse_number'],p['payout_yen']] for p in r['place']]==g['place_pairs_left_to_right'],'Independent visual PLACE pairs:'+r['race_id'])
  page=pages[r['page0']];rows=[x for x in page['characters'] if not x['generated'] and (x['x']<page['width']/2)==(r['column']==0)]
  headings=[line for line in groups(rows,3) if header.search(compact(line['text']))];require(len(headings)==1,'One geometric headline')
  h=headings[0];require(max(x['y'] for x in h['records'])-min(x['y'] for x in h['records'])<=3,'Header span')
  require(h['text']==r['printed_header'] and h['baseline']==t['header_baseline'],'Header geometry trace')
  base=min(x['x'] for x in h['records']);require(base==t['header_base_x'],'Header base')
  nlines=[line for line in groups(rows,1) if re.fullmatch(r'[（(]\d{1,2}頭[）)]',compact(line['text']))];require(len(nlines)==1 and nlines[0]['baseline']==t['n_baseline'],'Field count unchanged body1pt')
  candidates=[]
  for s in page['vector_lines']:
   a,b=s['start'],s['end'];left,right=sorted([a[0],b[0]]);y=(a[1]+b[1])/2
   inside=0<=left<=right<page['width']/2 if r['column']==0 else page['width']/2<=left<=right<=page['width']
   if abs(a[1]-b[1])<=.01 and right-left>=350 and abs(left-base)<=2 and inside and t['n_baseline']<y<h['baseline']-10:candidates.append({**s,'left':left,'right':right,'actual_segment_y':y})
  require(candidates==t['table_border_candidates'] and max(x['actual_segment_y'] for x in candidates)==t['table_upper_actual_segment_y'],'Actual vector all-candidate trace')
  require(t['number_strip_x']==[base+8,base+18] and t['number_strip_y_exclusive']==[t['n_baseline']+1,t['table_upper_actual_segment_y']-1],'Fixed horse strip bounds')
  strip=[x for x in rows if base+8<=x['x']<=base+18 and t['n_baseline']+1<x['y']<t['table_upper_actual_segment_y']-1]
  require(all(len(x['token'])==1 and x['token'].isascii() and x['token'].isdigit() for x in strip),'No ignored non-digit horse-strip content')
  numbers=[int(x['text']) for x in groups(strip,.1)];require(numbers==r['field_horse_numbers'],'Independent strip reconstruction')
  semantic=sorted({int(x['token'][2:-1]) for x in rows if x['numbered_font_character']})
  require(semantic==sorted(g['observed_circled_numbers_in_payout_block']),'Independent original-image glyph semantic coverage')
  require(all(n not in numbers for n in g['excluded_numbers_printed_after_n_marker']),'Excluded post-n horse remains excluded')
  require(not g['ambiguous_values'],'Unambiguous independent visual readings')
  checked.append({'race_id':r['race_id'],'started_field_order':True,'win_pairs':len(r['win']),'place_pairs':len(r['place']),'original_image_semantic_numbers':semantic,'header_and_vector_geometry':True})
 require(sum(x['win_pairs'] for x in checked)==12 and sum(x['place_pairs'] for x in checked)==35,'All12WIN35PLACE')
 require(not any(x['numbered_font_character'] for x in pages[6]['characters']),'Seventh page auxiliary')
 bind_verify(freeze['bindings']);bind_verify(parent_protocol['inputs_and_source_sha256']);bind_verify(oldproto['inputs_and_source_sha256'])
 return {'status':'PASS','method':'Separate saved-JSON and raw-operand comparison against pre-extraction independent image-only groundtruth. No primary parser import/reexecution.','audit_protocol_sha256':sha(OUT/'protocol-retry01.json'),'parent_protocol_sha256':sha(BASE/'protocol-retry01.json'),'parent_protocol_bindings':68,'original_protocol_bindings':35,'all_input_hashes_before_after_unchanged':True,'independent_groundtruth_sha256':sha(BASE/'visual-groundtruth-independent-v2.json'),'original_groundtruth_sha256':sha(BASE/'visual-groundtruth-independent.json'),'late_transcription_correction':gt['late_visual_transcription_correction'],'initial_audit_failed_and_preserved':True,'initial_blind_record_fully_correct':False,'all12_header_field_win_place_exact':True,'race_count':12,'started_horses':sum(r['n'] for r in races),'win_pairs':12,'place_pairs':35,'original_visual_shapes':15,'original_visual_font_glyph_identities':36,'raw_numbered_code_occurrences':sum(map(len,rawseq.values())),'glyph_identity_checks':glyph_rows,'race_checks':checked,'old_failure_preserved':True,'successful_prefix_files_exactly_unchanged':True,'known_limitations':['One PDF and fixed layout only; no claim of generic extraction across remaining documents.','Saved character operands and source metadata checked independently; no second PDF engine extraction performed by this audit.','Whole-field teacher join remains a separate stage, not completed or promoted by this audit.'],'additional_PDF_extractions':0,'new_ML_fits':0,'new_ROI_scores':0,'new_DB_calls':0,'new_HTTP_calls':0,'formal_training_rows_promoted':0,'completed_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}

if __name__=='__main__':
 try:save(OUT/'audit.json',audit())
 except Exception as exc:
  save(OUT/'failure-retry01.json',{'status':'FAIL_NO_RETRY','type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc(),'source_sha256':sha(Path(__file__))});raise
