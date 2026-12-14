"""Lightweight blinded batch integrity, resume and quality checks. No model imports."""
import hashlib,json,os,re,subprocess,time,zipfile,collections
from pathlib import Path
FIELDS=('instrumentation','vocals','rhythm','timbre','production','uncertainty')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
 with t.open('w') as f:json.dump(x,f,indent=2,ensure_ascii=False);f.flush();os.fsync(f.fileno())
 os.replace(t,p)
def read(p):return json.loads(Path(p).read_text())
def normalize(raw):
 try:p=json.loads(raw);parse=True
 except (ValueError,TypeError):p=None;parse=False
 normalized={k:(v if isinstance(v,list) else [v]) for k,v in p.items()} if isinstance(p,dict) else {}
 def none_value(v):
  if v is None:return True
  if isinstance(v,str):return v.strip().lower() in ('','none','unknown','n/a','not identifiable')
  if isinstance(v,(dict,list)):return all(none_value(x) for x in (v.values() if isinstance(v,dict) else v))
  return False
 all_none=isinstance(p,dict) and all(none_value(p.get(k)) for k in FIELDS[:-1])
 flags=[]
 if not parse:flags.append('json_parse_failed')
 if all_none:flags.append('uninformative_audio_qc_required_not_silence')
 if re.search(r'\b120\s*(?:bpm|beats)',raw,re.I):flags.append('120_bpm_unverified')
 return dict(parsed=p,normalized=normalized,json_parse_valid=parse,
  schema_valid=isinstance(p,dict) and set(p)==set(FIELDS) and all(isinstance(v,list) for v in p.values()),
  strict_strings_schema_valid=isinstance(p,dict) and set(p)==set(FIELDS) and all(isinstance(v,list) and all(isinstance(x,str) for x in v) for v in p.values()),
  flags=flags,assessable=parse and isinstance(p,dict) and not all_none)
def audio_check(path):
 d=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','a','-show_entries','stream=sample_rate,channels,duration:format=duration','-of','json',str(path)],text=True))
 if len(d['streams'])!=1:raise ValueError('Expected exactly one audio stream')
 s=d['streams'][0];sr=int(s['sample_rate']);ch=int(s['channels']);dur=float(d['format']['duration'])
 if sr not in (16000,22050,24000,32000,44100,48000) or ch not in (1,2) or abs(dur-5)>0.15:raise ValueError(f'Invalid audio: {sr} Hz, {ch} channels, {dur}s')
 subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(path),'-f','null','-'],check=True,capture_output=True,timeout=30)
 return dict(sample_rate=sr,channels=ch,container_duration=dur)
def validate_inputs(root,expected=None,decode=True):
 root=Path(root);rows=read(root/'caption_manifest.json')
 if expected is not None and len(rows)!=expected:raise ValueError(f'Expected {expected} unique clips, found {len(rows)}')
 ids=set();hashes=set();info={}
 for r in rows:
  if set(r)!={'clip_id','audio','sha256','duration_seconds'}:raise ValueError('Manifest must be blinded allowlist only')
  i=r['clip_id']
  if not re.fullmatch('[0-9a-f]{24}',i) or r['audio']!=i+'.mp3':raise ValueError('Unsafe/nonopaque filename')
  if i in ids or r['sha256'] in hashes:raise ValueError('Duplicate ID/audio hash')
  ids.add(i);hashes.add(r['sha256'])
  if r['duration_seconds']!=5 or sha(root/r['audio'])!=r['sha256']:raise ValueError('Audio hash/duration mismatch: '+i)
  if decode:info[i]=audio_check(root/r['audio'])
 allowed={r['audio'] for r in rows}|{'caption_manifest.json','pack.json','SHA256SUMS.json'}
 actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
 if actual!=allowed:raise ValueError('Unexpected/missing pack files: '+str(actual^allowed))
 checks=read(root/'SHA256SUMS.json')
 if set(checks)!=allowed-{'SHA256SUMS.json'}:raise ValueError('Checksum inventory mismatch')
 for n,h in checks.items():
  if sha(root/n)!=h:raise ValueError('Pack checksum mismatch: '+n)
 return rows,info
def valid_record(p,row,config_hash):
 try:
  r=read(p)
  return r['status']=='completed' and r['clip_id']==row['clip_id'] and r['sha256']==row['sha256'] and r['config_hash']==config_hash and isinstance(r['raw_response'],str) and bool(r['raw_response'].strip()) and r['raw_response_sha256']==hashlib.sha256(r['raw_response'].encode()).hexdigest() and r['record_digest']==digest({k:v for k,v in r.items() if k!='record_digest'})
 except (OSError,ValueError,KeyError,TypeError):return False
def classify(e):
 s=str(e).lower()
 if 'out of memory' in s:return 'gpu_oom'
 if any(x in s for x in ['cuda error','device-side assert','illegal memory']):return 'cuda_fatal'
 if isinstance(e,(TimeoutError,ConnectionError)):return 'transient'
 if 'decode' in s or 'audio' in s:return 'audio_decode'
 if isinstance(e,OSError):return 'io'
 return 'inference'
def process(rows,root,out,config,infer,progress=None):
 out=Path(out);ch=digest(config);completed=0;failed=[]
 for row in rows:
  p=out/'raw'/f"{row['clip_id']}.json"
  if valid_record(p,row,ch):completed+=1;continue
  if p.exists():
   dest=out/'quarantine'/f'{p.stem}-{time.time_ns()}.json';dest.parent.mkdir(parents=True,exist_ok=True);os.replace(p,dest)
  for attempt in range(1,3):
   try:
    if sha(Path(root)/row['audio'])!=row['sha256']:raise ValueError('Input hash changed')
    start=time.monotonic();result=infer(Path(root)/row['audio']);raw=result['raw_response']
    if not isinstance(raw,str) or not raw.strip():raise ValueError('Empty model response')
    r=dict(row,status='completed',config_hash=ch,**result,**normalize(raw),seconds=time.monotonic()-start)
    r['raw_response_sha256']=hashlib.sha256(raw.encode()).hexdigest();r['record_digest']=digest(r);write(p,r)
    if not valid_record(p,row,ch):raise ValueError('Output write verification failed')
    completed+=1;break
   except Exception as e:
    kind=classify(e);write(out/'failures'/f"{row['clip_id']}-{time.time_ns()}.json",dict(clip_id=row['clip_id'],attempt=attempt,error_type=kind,error=str(e)))
    if kind in ('gpu_oom','cuda_fatal'):raise
    if kind=='transient' and attempt<2:time.sleep(1);continue
    failed.append(row['clip_id']);break
  write(out/'progress.json',dict(expected=len(rows),completed=completed,failed=failed,remaining=len(rows)-completed-len(failed)))
  if progress:progress(completed,len(rows),failed)
 return dict(expected=len(rows),completed=completed,failed=failed,status='completed' if completed==len(rows) else 'partial')
def package(out,rows,config,dest):
 out=Path(out);ch=digest(config);valid=[r for r in rows if valid_record(out/'raw'/f"{r['clip_id']}.json",r,ch)]
 raw=[read(out/'raw'/f"{r['clip_id']}.json") for r in valid];groups=collections.defaultdict(list)
 for r in raw:groups[r['raw_response']].append(r['clip_id'])
 quality=dict(expected=len(rows),completed=len(valid),missing=[r['clip_id'] for r in rows if r not in valid],complete=len(valid)==len(rows),
  parse_valid=sum(r['json_parse_valid'] for r in raw),strict_schema_valid=sum(r['strict_strings_schema_valid'] for r in raw),
  flagged={r['clip_id']:r['flags'] for r in raw if r['flags']},duplicate_caption_groups=[v for v in groups.values() if len(v)>1],evidence='Caption claims, not independently verified acoustic truth')
 write(out/'data_quality.json',quality);write(out/'manifest.json',rows);write(out/'config.json',config)
 files=[p for p in out.rglob('*') if p.is_file() and p.suffix!='.tmp' and p.name!='SHA256SUMS.json' and 'control' not in p.parts]
 checks={str(p.relative_to(out)):sha(p) for p in files};write(out/'SHA256SUMS.json',checks);files.append(out/'SHA256SUMS.json')
 temp=Path(str(dest)+'.tmp')
 with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,str(p.relative_to(out)))
 os.replace(temp,dest);verify_zip(dest,require_complete=False)
 write(str(dest)+'.sha256.json',{'sha256':sha(dest)});return quality
def verify_zip(path,require_complete=True):
 with zipfile.ZipFile(path) as z:
  names=z.namelist()
  if len(names)!=len(set(names)) or any(Path(n).is_absolute() or '..' in Path(n).parts for n in names):raise ValueError('Unsafe ZIP')
  checks=json.loads(z.read('SHA256SUMS.json'))
  if set(names)!=set(checks)|{'SHA256SUMS.json'}:raise ValueError('ZIP inventory mismatch')
  for n,h in checks.items():
   if hashlib.sha256(z.read(n)).hexdigest()!=h:raise ValueError('ZIP hash mismatch '+n)
  rows=json.loads(z.read('manifest.json'));ch=digest(json.loads(z.read('config.json')));q=json.loads(z.read('data_quality.json'));ids=set();count=0
  for row in rows:
   if row['clip_id'] in ids:raise ValueError('Duplicate manifest ID')
   ids.add(row['clip_id']);n='raw/'+row['clip_id']+'.json'
   if n not in names:continue
   r=json.loads(z.read(n))
   if r['clip_id']!=row['clip_id'] or r['sha256']!=row['sha256'] or r['config_hash']!=ch or r['status']!='completed' or not r['raw_response'].strip() or hashlib.sha256(r['raw_response'].encode()).hexdigest()!=r['raw_response_sha256'] or digest({k:v for k,v in r.items() if k!='record_digest'})!=r['record_digest']:raise ValueError('Invalid record '+n)
   count+=1
  if {n for n in names if n.startswith('raw/')}!={'raw/'+r['clip_id']+'.json' for r in rows if 'raw/'+r['clip_id']+'.json' in names}:raise ValueError('Unexpected raw records')
  if count!=q['completed'] or q['expected']!=len(rows) or q['complete']!=(count==len(rows)):raise ValueError('Incorrect quality counts')
  if require_complete and count!=len(rows):raise ValueError(f'Partial run: {count}/{len(rows)}; inspect failures and resume')
  return q
