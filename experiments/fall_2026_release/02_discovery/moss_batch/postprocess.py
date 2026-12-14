"""Offline only. Freeze caption-only vocabulary, THEN reveal independent human notes.
No network, model loading, API credentials, or acoustic truth assertions.
"""
import argparse,collections,csv,hashlib,json,re,zipfile,time
from pathlib import Path
from batch_core import *
STOP=set('a an the and or of in on with is are be has have this that it its as to from for by at into very more some short excerpt music sound sounds musical audible audio instrumentation timbre production rhythm vocals uncertainty none unknown not no discernible clear features characteristic characteristics likely possibly perhaps artist recording identity identify cannot cannot determine bpm beats per minute tempo meter high fidelity low fi modern quality'.split())

def phrases(parsed):
 """Conservative exact lexical screening, not an LLM or a semantic/acoustic classifier."""
 out={}
 def leaves(v):
  if isinstance(v,str):yield v
  elif isinstance(v,list):
   for x in v:yield from leaves(x)
  elif isinstance(v,dict):
   for x in v.values():yield from leaves(x)
 for field in ('instrumentation','vocals','rhythm','timbre'):
  for obs in leaves((parsed or {}).get(field,[])):
   for sentence in re.split(r'[.;,\n]',obs):
    if re.search(r'\b(no|not|without|uncertain|possibly|perhaps|cannot)\b',sentence,re.I):continue
    tokens=re.findall(r'[a-z]+(?:-[a-z]+)?',sentence.lower())
    for n in (1,2,3):
     for i in range(len(tokens)-n+1):
      ts=tokens[i:i+n]
      if any(t in STOP or len(t)<3 for t in ts):continue
      phrase=' '.join(ts);out.setdefault(phrase,dict(field=field,verbatim=obs))
 return out

def load_captions(private,exports):
 old=Path(private)/'pilot_original.zip';caps={}
 with zipfile.ZipFile(old) as z:
  run=json.loads(z.read('run.json'))
  for n in z.namelist():
   if n=='run.json':continue
   r=json.loads(z.read(n))
   if r['model_id']!=run['model_id'] or r['prompt']!=run['prompt'] or r['settings']!=run['settings']:raise ValueError('Pilot configuration mismatch')
   caps[r['clip_id']]=dict(r,**normalize(r['raw_response']),origin='pilot_original',config_hash=digest({k:run[k] for k in ('model_id','model_files','source_files','prompt','settings','seed','quantization','packages')}))
 sources={str(old):sha(old)}
 for path in exports:
  verify_zip(path,require_complete=False);sources[str(path)]=sha(path)
  with zipfile.ZipFile(path) as z:
   cfg=json.loads(z.read('config.json'))
   for k in ('model_id','prompt','settings','seed','quantization'):
    if cfg[k]!=run[k]:raise ValueError('New run differs from pilot on '+k+'; analyze as separate experiment')
   if cfg['source_files']!=run['source_files']:raise ValueError('MOSS source differs')
   for name,version in run['packages'].items():
    if cfg['runtime_pins'].get(name)!=version:raise ValueError('Pilot core package changed: '+name)
   for k,h in cfg['model_files'].items():
    if run['model_files'].get(k)!=h:raise ValueError('Model bytes differ')
   for n in z.namelist():
    if not n.startswith('raw/') or not n.endswith('.json'):continue
    r=json.loads(z.read(n));r['origin']='batch_v2'
    if r['clip_id'] in caps and (caps[r['clip_id']]['raw_response']!=r['raw_response'] or caps[r['clip_id']]['config_hash']!=r['config_hash']):raise ValueError('Conflicting captions/configuration for '+r['clip_id'])
    caps[r['clip_id']]=r
 return caps,sources

def counts(group,support,caps):
 answer={}
 for side in ('high','low'):
  rows=[r for r in group if r['strength']==side];missing=[r['clip_id'] for r in rows if r['clip_id'] not in caps];unknown=[r['clip_id'] for r in rows if r['clip_id'] in caps and not caps[r['clip_id']]['assessable']];yes=[r['clip_id'] for r in rows if r['clip_id'] in support and r['clip_id'] in caps and caps[r['clip_id']]['assessable']]
  answer[side]=dict(supported=len(yes),total=len(rows),assessable=len(rows)-len(missing)-len(unknown),missing=len(missing),unassessable=len(unknown),not_reported=len(rows)-len(missing)-len(unknown)-len(yes),support_ids=yes,missing_ids=missing,unassessable_ids=unknown,
   not_reported_ids=[r['clip_id'] for r in rows if r['clip_id'] not in set(missing+unknown+yes)])
 pairs=[]
 for pair in sorted({r['pair'] for r in group}):
  rr={r['strength']:r for r in group if r['pair']==pair}
  states={side:('missing' if r['clip_id'] not in caps else 'unassessable' if not caps[r['clip_id']]['assessable'] else 'supported' if r['clip_id'] in support else 'not_reported') for side,r in rr.items()}
  pairs.append(dict(pair=pair,role=rr['high']['role'],**states,positive_contrast=states=={'high':'supported','low':'not_reported'},counterexample=states['low']=='supported',high_id=rr['high']['clip_id'],low_id=rr['low']['clip_id']))
 answer['pairs']=pairs;answer['caption_support_difference_total']=answer['high']['supported']/len([r for r in group if r['strength']=='high'])-answer['low']['supported']/len([r for r in group if r['strength']=='low'])
 answer['positive_pairs']=sum(p['positive_contrast'] for p in pairs)
 return answer

def freeze(a):
 private=Path(a.private);out=Path(a.out)
 if out.exists():raise ValueError('Freeze is immutable; choose a NEW filename for each new caption set')
 mapping=read(private/'reveal.json');caps,sources=load_captions(private,a.exports)
 for r in mapping:
  if r['clip_id'] in caps and caps[r['clip_id']]['sha256']!=r['caption_audio_sha256']:raise ValueError('Private join audio hash mismatch')
 old=read(private/'candidate_labels_frozen_v1.json');features=[]
 for f in sorted({r['feature_code'] for r in mapping}):
  group=[r for r in mapping if r['feature_code']==f];missing=sum(r['clip_id'] not in caps for r in group)
  if missing and not a.allow_partial:raise ValueError('Missing captions; use --allow-partial only for an explicitly incomplete report')
  inventories=[]
  if f in ('C','J'):
   for c in old['candidates']:inventories.append(dict(label=c['candidate'],rule=c['caption_coding_rule'],support=set(c['support_clip_ids']),candidate_id=c['id'],origin='previous_blind_frozen_v1'))
  elif not missing:
   index=collections.defaultdict(set)
   for r in group:
    if caps[r['clip_id']]['assessable']:
     for phrase in phrases(caps[r['clip_id']]['parsed']):index[phrase].add(r['clip_id'])
   for label,support in index.items():
    if len(support)>=2:inventories.append(dict(label=label,rule='Exact phrase in informative instrumentation/vocals/rhythm/timbre; no negated/uncertain sentence. No semantic expansion.',support=support,candidate_id=hashlib.sha256(label.encode()).hexdigest()[:10],origin='caption_only_exact_phrase_screen'))
  all_candidates=[]
  for c in inventories:
   ev=counts(group,c['support'],caps);main=counts([r for r in group if r['pair']!='04'],c['support'],caps)
   record={k:v for k,v in c.items() if k!='support'};record.update(support_ids=sorted(c['support']),evidence=ev,main_three_pairs=main,backup_pair=counts([r for r in group if r['pair']=='04'],c['support'],caps),
    high_counterexamples=ev['high']['not_reported_ids'],low_positive_counterexamples=ev['low']['support_ids'],alternative_explanations=['Repeated track/artist and matched selection confounds','Model caption templates or hallucination','Not reported is not acoustic absence'],acoustic_truth='unverified')
   record['evidence_quotes']={r['clip_id']:caps[r['clip_id']]['raw_response'] for r in group if r['clip_id'] in c['support'] and r['clip_id'] in caps}
   all_candidates.append(record)
  ranked=sorted([c for c in all_candidates if c['evidence']['high']['supported']>=2 and c['evidence']['caption_support_difference_total']>0],key=lambda c:(c['evidence']['caption_support_difference_total'],c['evidence']['positive_pairs'],(1 if c.get('candidate_id')=='G2' else 0),len(c['label'].split())),reverse=True)
  chosen=[]
  for c in ranked:
   if not any(c['label'] in prev['label'] or prev['label'] in c['label'] for prev in chosen):chosen.append(c)
   if len(chosen)==3:break
  promising=not missing and any(c['evidence']['high']['supported']>=3 and c['evidence']['low']['supported']<=1 and c['evidence']['positive_pairs']>=2 and c['evidence']['high']['assessable']>=3 and c['evidence']['low']['assessable']>=3 for c in chosen)
  features.append(dict(feature=f,layer=group[0]['layer'],feature_id=group[0]['feature_id'],slots=8,unique_audio=len({r['clip_sha256'] for r in group}),caption_slots_present=8-missing,missing=missing,unassessable=sum(r['clip_id'] in caps and not caps[r['clip_id']]['assessable'] for r in group),status='pending_captions' if missing else 'provisional_candidates' if chosen else 'uninterpretable_from_caption_screen',candidates=chosen,all_candidate_vocabulary=all_candidates,promising_for_exploratory_steering=promising,confidence='provisional caption support only; acoustic confidence unmeasured',track_ids=sorted({r['track_id'] for r in group}),artist_ids=sorted({r['artist_id'] for r in group}),joined_slots=[dict(feature=f,pair=r['pair'],strength=r['strength'],role=r['role'],clip_id=r['clip_id'],source_sha256=r['clip_sha256'],caption_source=r['caption_source'],caption=caps.get(r['clip_id'])) for r in group]))
 result=dict(version='local-caption-phrase-screen-v1',frozen_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),evidence_boundary='This command never opens human notes. Automated exact-phrase screen, not semantic LLM judgment. Investigator has prior context; do not claim researcher-level blinding. C/J retain original frozen vocabulary.',input_hashes=sources,private_mapping_sha256=sha(private/'reveal.json'),old_vocabulary_sha256=sha(private/'candidate_labels_frozen_v1.json'),partial=any(f['missing'] for f in features),features=features)
 write(out,result);write(str(out)+'.sha256.json',dict(sha256=sha(out)));print('Frozen',out,'partial=',result['partial'])

def compare(a):
 private=Path(a.private);p=Path(a.freeze);frozen=read(p)
 if sha(p)!=read(str(p)+'.sha256.json')['sha256']:raise ValueError('Frozen vocabulary changed')
 if frozen['private_mapping_sha256']!=sha(private/'reveal.json'):raise ValueError('Mapping changed after freeze')
 # First and only place human hypotheses are read.
 notes={};note_sources={};conflicts=[]
 for name in ('human_AJ_original.json','human_KX_original.json'):
  data=read(private/name);note_sources[name]=sha(private/name)
  for key,val in data['notes'].items():
   if isinstance(val,str) and val.strip():
    if key in notes and notes[key]!=val:conflicts.append(dict(key=key,before=notes[key],after=val))
    notes[key]=val
 prior=read(private/'comparison_full_original.json');out=Path(a.out);out.mkdir(parents=True,exist_ok=True);table=[];detail=[]
 for f in frozen['features']:
  human=notes.get(f['feature']+'/label','')
  if not human and notes.get(f['feature']+'/high_sides','').strip():human='Label field blank; high_sides text: '+notes[f['feature']+'/high_sides']
  labels=[c['label'] for c in f['candidates']];note='Pending captions' if f['missing'] else 'Independent human hypothesis shown after freeze; semantic concordance requires review'
  if f['feature'] in ('C','J'):note=next((x for x in prior['summary'] if x.startswith('Feature '+f['feature'])) ,note)
  best=f['candidates'][0] if f['candidates'] else None
  table.append(dict(feature=f['feature'],layer=f['layer'],feature_id=f['feature_id'],caption_slots=f"{f['caption_slots_present']}/8",missing=f['missing'],unassessable=f['unassessable'],AI_candidates='; '.join(labels) or f['status'],human_hypothesis=human,high_support=(str(best['evidence']['high']['supported'])+'/4') if best else '',low_support=(str(best['evidence']['low']['supported'])+'/4') if best else '',positive_pairs=best['evidence']['positive_pairs'] if best else '',high_assessable=best['evidence']['high']['assessable'] if best else '',low_assessable=best['evidence']['low']['assessable'] if best else '',low_counterexamples=';'.join(best['low_positive_counterexamples']) if best else '',high_counterexamples=';'.join(best['high_counterexamples']) if best else '',steering_priority='promising_exploratory' if f['promising_for_exploratory_steering'] else 'pending' if f['missing'] else 'review_or_uninterpretable',confidence=f['confidence'],comparison=note))
  detail.append(dict(f,human_hypothesis=human,human_notes={k:v for k,v in notes.items() if k.startswith(f['feature']+'/')},comparison=note))
 with (out/'features_21.csv').open('w',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
 write(out/'features_21_detailed.json',dict(frozen_sha256=sha(p),human_source_hashes=note_sources,human_merge_conflicts=conflicts,features=detail))
 lines=['# Caption-derived feature screen — preliminary','',f"Coverage: {sum(f['caption_slots_present'] for f in frozen['features'])}/168 slots; {sum(not f['missing'] for f in frozen['features'])}/21 complete features.",'','Counts are MOSS-caption support, not acoustic ground truth. Missing and unassessable stay in total denominators. Not reported is not absent. Main/backup and paired evidence are in the detailed JSON. Exact-phrase screening can miss synonyms or select generic phrases; review before claiming semantic labels.','', '| Feature | Captions | Provisional AI labels | Independent human hypothesis | H / L support | Steering |','|---|---:|---|---|---|---|']
 for r in table:
  esc=lambda s:str(s).replace('|','/').replace('\n',' ')
  lines.append('| '+' | '.join(esc(x) for x in [r['feature'],r['caption_slots'],r['AI_candidates'],r['human_hypothesis'],r['high_support']+' / '+r['low_support'],r['steering_priority']])+' |')
 (out/'summary.md').write_text('\n'.join(lines)+'\n')
 print('Saved 21-feature comparison:',out)
if __name__=='__main__':
 p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
 f=sub.add_parser('freeze');f.add_argument('--private',default=str(Path(__file__).parent/'private'));f.add_argument('--exports',nargs='*',default=[]);f.add_argument('--allow-partial',action='store_true');f.add_argument('--out',required=True)
 c=sub.add_parser('compare');c.add_argument('--private',default=str(Path(__file__).parent/'private'));c.add_argument('--freeze',required=True);c.add_argument('--out',required=True)
 a=p.parse_args();freeze(a) if a.command=='freeze' else compare(a)
