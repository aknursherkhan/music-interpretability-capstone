# Paste this ENTIRE file into one new cell in the existing connected Colab notebook.
# No installations, downloads of weights, or modifications of earlier runs.
from pathlib import Path
import hashlib, json, os, shutil, subprocess, zipfile

CONTENT = Path('/content')
SCRATCH_GRID = CONTENT / 'capstone_musicgen_seed42_scratch'
INPUT_GRID = SCRATCH_GRID / '5ea5efdd5986a4b09f29293ec91c96f05eaa6a4770c6afa86cc33d2f9ccab573'
BASELINE_GRID = CONTENT / 'musicgen_seed42_dec07_colab_v1'
CFG1_GRID = CONTENT / 'musicgen_seed42_cfg1_colab_v1'
GRID_ID = 'musicgen_historical_grid_v1'
GRID = CONTENT / GRID_ID
GRID_ZIP = CONTENT / (GRID_ID + '_results.zip')
GRID_CHECKSUM = GRID_ZIP.with_suffix('.sha256.txt')
GRID_PYTHON = SCRATCH_GRID / 'venv/bin/python'

def grid_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def grid_export():
    if GRID_ZIP.exists() or GRID_CHECKSUM.exists():
        raise RuntimeError('Export already exists; download existing files instead of overwriting them.')
    members=sorted(p for p in GRID.rglob('*') if p.is_file() and p.suffix!='.tmp' and p.name!='bundle_manifest.json')
    index={'run_id':GRID_ID,'files':{p.relative_to(GRID).as_posix():{'sha256':grid_sha(p),'bytes':p.stat().st_size} for p in members}}
    idx=GRID/'bundle_manifest.json'
    idx.write_text(json.dumps(index,indent=2)+'\n')
    tmp=GRID_ZIP.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in [*members,idx]: z.write(p,p.relative_to(GRID))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None: raise RuntimeError('ZIP integrity failed')
    tmp.replace(GRID_ZIP)
    GRID_CHECKSUM.write_text(f'{grid_sha(GRID_ZIP)}  {GRID_ZIP.name}\n')
    print('Download from Colab Files:',GRID_ZIP,GRID_CHECKSUM,sep='\n')

WORKER_GRID = r'''
import sys, os, json, random, time, inspect, hashlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from transformers import AutoProcessor, MusicgenForConditionalGeneration

run, inputs, baseline, cfg1 = map(Path, sys.argv[1:])
sys.path.insert(0,str(inputs))
import diagnostic as d

AMBIENT = 'dreamy ambient electronic music with soft pads, distant vocals, and a slow cinematic build'
DANCE = 'upbeat electronic dance music with warm synths and a steady four-on-the-floor beat'
PLAN = [
 ('01_ambient_short_k50', AMBIENT,128,50,42),
 ('02_ambient_short_k250',AMBIENT,128,250,42),
 ('03_simple_short_k50','Simple melody',128,50,42),
 ('04_simple_short_k250','Simple melody',128,250,42),
 ('05_ambient_long_k50_s42',AMBIENT,403,50,42),
 ('06_ambient_long_k50_s123',AMBIENT,403,50,123),
 ('07_dance_long_k50_s42',DANCE,403,50,42),
 ('08_dance_long_k50_s123',DANCE,403,50,123),
]
# Exploratory gross-anomaly flags, not calibrated musical-quality thresholds.
FLAGS = {'below60_pct_gte':50., 'above8k_pct_gte':50., 'frame_locked_pct_gte':20.,
         'above_unity_fraction_gte':0.01, 'rms_lte':1e-5}

def verify_member(root, manifest, relative):
    p=root/relative; r=manifest['files'][relative]
    d.require(p.is_file() and p.stat().st_size==r['bytes'] and d.sha(p)==r['sha256'], f'Bad prior artifact {p}')
    return p

def previous(root, prefix, expected_cfg):
    m=d.read_json(root/'bundle_manifest.json')
    names=['status.json','provenance.json','alignment.json','seed42_native_cuda.wav','generated_tokens.npz']
    p={n:verify_member(root,m,prefix+n) for n in names}
    prov=d.read_json(p['provenance.json']); status=d.read_json(p['status.json'])
    d.require(status['state']=='complete' and status['generation_attempts']==1,'Prior run incomplete')
    d.require(prov['settings']==dict(d.SETTINGS,guidance_scale=expected_cfg) and prov['seed']==42 and prov['prompt']=='Simple melody','Prior settings mismatch')
    with np.load(p['generated_tokens.npz'],allow_pickle=False) as a:
        codes=a['0_undelayed_codec_ids']; align=alignment(a['0_delayed_ids'],a['0_delay_mask'],a['0_masked_ids'],codes,403)
    d.require(align['passed'] and d.read_json(p['alignment.json'])['passed'],'Prior alignment failed')
    return prov, d.load_wav(p['seed42_native_cuda.wav'],256000),codes

def alignment(delayed,mask,applied,codes,steps):
    frames=steps-3; shape=(4,steps+1)
    d.require(delayed.shape==mask.shape==applied.shape==shape,'Unexpected delayed shape')
    d.require(codes.shape==(1,1,4,frames),'Unexpected code shape')
    valid=mask==-1
    expected=(np.arange(steps+1)[None,:]>=np.arange(4)[:,None]+1)&(np.arange(steps+1)[None,:]<np.arange(4)[:,None]+1+frames)
    checks=dict(integer=all(np.issubdtype(x.dtype,np.integer) for x in (delayed,mask,applied,codes)),
        mask_exact=bool(np.array_equal(valid,expected)), pad_exact=bool(np.all(mask[~valid]==2048)),
        applied_exact=bool(np.array_equal(applied,np.where(valid,delayed,mask))),
        ids_valid=bool(np.all((codes>=0)&(codes<2048))),
        active_equals_codes=bool(np.array_equal(applied[valid],codes.ravel())),
        pad_filter_equals_codes=bool(np.array_equal(applied[applied!=2048],codes.ravel())))
    return dict(passed=all(checks.values()),checks=checks,steps=steps,frames=frames,delayed_shape=list(shape),codec_shape=list(codes.shape))

def capture(model,batch,settings,out):
    steps=settings['max_new_tokens']; frames=steps-3
    original_apply=model.decoder.apply_delay_pattern_mask; original_decode=model.audio_encoder.decode
    sig=inspect.signature(original_decode); delayed=[]; codec=[]; calls=[]
    def apply(ids,mask):
        value=original_apply(ids,mask)
        if ids.shape[-1]==steps+1: delayed.append(tuple(d.tensor_cpu(t) for t in (ids,mask,value)))
        return value
    def decode(*args,**kwargs):
        bound=sig.bind(*args,**kwargs); bound.apply_defaults()
        codec.append((d.tensor_cpu(bound.arguments['audio_codes']),[d.tensor_cpu(s) for s in bound.arguments['audio_scales']],d.tensor_cpu(bound.arguments.get('padding_mask'))))
        return original_decode(*args,**kwargs)
    handle=model.decoder.register_forward_hook(lambda m,args,output:calls.append(1))
    try:
        with patch.object(model.decoder,'apply_delay_pattern_mask',apply), patch.object(model.audio_encoder,'decode',decode):
            native=model.generate(**batch,**settings)
    finally:
        handle.remove()
        arrays={}
        for i,triplet in enumerate(delayed):
            for k,t in zip(('delayed_ids','delay_mask','masked_ids'),triplet): arrays[f'{i}_{k}']=t.numpy()
        for i,(codes,scales,mask) in enumerate(codec):
            arrays[f'{i}_undelayed_codec_ids']=codes.numpy()
            for j,s in enumerate(scales):
                if s is not None: arrays[f'{i}_scale_{j}']=s.numpy()
            if mask is not None: arrays[f'{i}_codec_padding_mask']=mask.numpy()
        if arrays: np.savez_compressed(out/'generated_tokens.npz',**arrays)
        d.write_json(out/'generation_observers.json',dict(decoder_calls=len(calls),final_mask_calls=len(delayed),codec_decode_calls=len(codec)))
    d.require(tuple(native.shape)==(1,1,frames*640),'Unexpected waveform shape')
    y=d.tensor_cpu(native.float())[0,0].numpy(); d.write_wav(out/'raw.wav',y)
    d.require(len(calls)==steps and len(delayed)==len(codec)==1,'Unexpected observer counts')
    codes=codec[0][0].numpy(); a=alignment(*(x.numpy() for x in delayed[0]),codes,steps)
    d.write_json(out/'alignment.json',a); d.require(a['passed'],'Alignment failed')
    return y,codes

def metrics(y):
    m,fold=d.measure(y)
    x=y.astype(np.float64); x-=x.mean(); f,p=d.psd(x,32000); total=p.sum()
    m.update(above8k_pct=float(100*p[f>=8000].sum()/total) if total else 0.,
        above10k_pct=float(100*p[f>=10000].sum()/total) if total else 0.,
        frame_locked_pct=float(100*np.mean(fold**2)/np.mean(x**2)) if np.mean(x**2)>0 else 0.)
    flags=[]
    if m['power_below_60_pct'] is not None and m['power_below_60_pct']>=FLAGS['below60_pct_gte']: flags.append('sub60')
    if m['above8k_pct']>=FLAGS['above8k_pct_gte']: flags.append('highband')
    if m['frame_locked_pct']>=FLAGS['frame_locked_pct_gte']: flags.append('frame_locked')
    if m['above_unity_fraction']>=FLAGS['above_unity_fraction_gte']: flags.append('above_unity')
    if m['rms']<=FLAGS['rms_lte']: flags.append('near_silence')
    return dict(**m,gross_flags=';'.join(flags),screen='flagged' if flags else 'no_gross_flag_not_validated')

def add_row(label,prompt,seed,steps,k,cfg,y,codes,wrows,trows):
    meta=dict(condition=label,prompt=prompt,seed=seed,steps=steps,top_k=k,guidance_scale=cfg)
    wrows.append(dict(**meta,view='full',**metrics(y)))
    wrows.append(dict(**meta,view='first_2p5s',**metrics(y[:80000])))
    trows.extend(dict(**meta,view=view,**row) for view,c in [('full',codes),('first_125_frames',codes[:,:,:,:125])] for row in d.token_stats(c,label))

def main():
    manifest=d.read_json(inputs/'input_manifest.json')
    d.require(d.sha(inputs/'input_manifest.json')=='5ea5efdd5986a4b09f29293ec91c96f05eaa6a4770c6afa86cc33d2f9ccab573','Input manifest mismatch')
    for name in ('diagnostic.py','check_spectral_measurement.py'):
        verify_member(inputs,manifest,name)
    old,y3,c3=previous(baseline,'results/',3.0); old1,y1,c1=previous(cfg1,'',1.0)
    env=d.cuda_preflight(torch)
    d.require(old['environment']==old1['environment'],'Prior environments differ')
    # Fresh hosted VM may have a different kernel, driver, GPU count or VRAM.
    host_fields={'platform','nvidia_smi','visible_gpu_count','vram_bytes'}
    old_env=old['environment']
    d.require({k:v for k,v in env.items() if k not in host_fields}=={k:v for k,v in old_env.items() if k not in host_fields},'Pinned runtime or execution settings differ')
    host_changes={k:{'previous':old_env.get(k),'current':env.get(k)} for k in sorted(host_fields) if old_env.get(k)!=env.get(k)}
    d.write_json(run/'host_comparison.json',dict(previous=old_env,current=env,host_changes=host_changes,note='Fresh VM host differences allowed and recorded. Pinned versions, T4 architecture and execution settings required.'))
    d.spectral_self_test()
    root=Path(old['snapshot_path']); hashes=d.check_snapshot(root,old['pinned_hub_metadata'])
    d.require(hashes==old['snapshot_files_sha256']==old1['snapshot_files_sha256'],'Snapshot mismatch')
    model=MusicgenForConditionalGeneration.from_pretrained(str(root),local_files_only=True,use_safetensors=True,torch_dtype=torch.float32,attn_implementation='eager').eval().to(d.DEVICE)
    model.requires_grad_(False); d.loading_checks(model)
    processor=AutoProcessor.from_pretrained(str(root),local_files_only=True)
    defaults=model.generation_config.to_dict()
    d.require(defaults==old['loaded_generation_config']==old1['loaded_generation_config'] and defaults['top_k']==50 and defaults['guidance_scale']==3.0,'Default config mismatch')
    d.require(all(p.dtype==torch.float32 and str(p.device)==d.DEVICE for p in model.parameters()),'Unexpected device/dtype')
    plan=[dict(condition=n,prompt=p,seed=s,settings=dict(d.SETTINGS,max_new_tokens=t,top_k=k)) for n,p,t,k,s in PLAN]
    d.write_json(run/'frozen_plan.json',dict(conditions=plan,screen_flags=FLAGS,screen_note='Exploratory gross anomaly flags only; no flag does not establish music quality. Retain every clip; listening required. All decisions frozen before generation. Historical defaults/revision uncertain.'))
    d.write_json(run/'provenance.json',dict(environment=env,model=d.MODEL,revision=d.REVISION,snapshot_files_sha256=hashes,loaded_generation_config=defaults,checkpoint_generation_config=d.read_json(root/'generation_config.json'),baseline_manifest_sha256=d.sha(baseline/'bundle_manifest.json'),cfg1_manifest_sha256=d.sha(cfg1/'bundle_manifest.json'),input_manifest_sha256=d.sha(inputs/'input_manifest.json'),worker_sha256=d.sha(Path(__file__))))
    wrows=[]; trows=[]
    add_row('previous_cfg3','Simple melody',42,403,250,3.,y3,c3,wrows,trows)
    add_row('previous_cfg1','Simple melody',42,403,250,1.,y1,c1,wrows,trows)
    def save_tables():
        d.write_table(run/'waveform_summary.csv',wrows); d.write_table(run/'token_summary.csv',trows)
    save_tables()
    for condition in plan:
        name=condition['condition']; seed=condition['seed']; settings=condition['settings']; out=run/name; out.mkdir(exist_ok=False)
        batch=processor(text=[condition['prompt']],padding=True,return_tensors='pt').to(d.DEVICE)
        d.write_json(out/'condition.json',dict(**condition,processor_output={k:d.tensor_cpu(v).tolist() for k,v in batch.items()}))
        d.write_json(out/'status.json',dict(state='generating',generation_attempts=1))
        print('Generating',name,flush=True)
        try:
            with torch.inference_mode():
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                torch.cuda.reset_peak_memory_stats(0); start=time.monotonic()
                y,codes=capture(model,batch,settings,out)
                elapsed=time.monotonic()-start
            d.write_json(out/'receipt.json',dict(elapsed_seconds=elapsed,peak_cuda_bytes=torch.cuda.max_memory_allocated(0),wav_sha256=d.sha(out/'raw.wav'),tokens_sha256=d.sha(out/'generated_tokens.npz')))
            add_row(name,condition['prompt'],seed,settings['max_new_tokens'],settings['top_k'],settings['guidance_scale'],y,codes,wrows,trows)
            save_tables(); d.write_json(out/'status.json',dict(state='complete',generation_attempts=1))
            print(name,metrics(y)['screen'],metrics(y)['gross_flags'],flush=True)
        except BaseException as e:
            d.write_json(out/'status.json',dict(state='failed',generation_attempts=1,error=repr(e))); raise
    d.write_json(run/'status.json',dict(state='complete',completed_conditions=len(plan)))

if __name__=='__main__':
    try:
        d.write_json(run/'status.json',dict(state='preflight'))
        main()
    except BaseException as e:
        d.write_json(run/'status.json',dict(state='failed',error=repr(e))); raise

'''

# If a previous attempt exists, do not generate or overwrite it.
if GRID.exists() or GRID_ZIP.exists() or GRID_CHECKSUM.exists():
    print('Existing run detected; no generation will be performed.')
    if GRID.is_dir() and not GRID_ZIP.exists() and not GRID_CHECKSUM.exists():
        grid_export()
    else:
        print('Inspect/download the existing results:', GRID_ZIP, GRID_CHECKSUM)
else:
    checks = {
        INPUT_GRID/'input_manifest.json':'5ea5efdd5986a4b09f29293ec91c96f05eaa6a4770c6afa86cc33d2f9ccab573',
        INPUT_GRID/'diagnostic.py':'8108e1c2c48f0833925f360605df8f3a87f93161a65021351913e19eba2c7c48',
        INPUT_GRID/'check_spectral_measurement.py':'19c0d0139fd40cd6b122d2e3f788ba0e7e4d53b46506b7e5bfb3f394695de691',
        BASELINE_GRID/'bundle_manifest.json':'ca700226f07b7a0ce0755ffe28918be901e08764f694be88a1463a301f669237',
        CFG1_GRID/'bundle_manifest.json':'3c68c3528c111ec0c82359f5169ae621abcbee5d2b78e042e9018d379504a9fb',
    }
    if not GRID_PYTHON.is_file(): raise RuntimeError('Original isolated Python missing. Run the separate recovery cell first.')
    for path, digest in checks.items():
        if not path.is_file() or grid_sha(path)!=digest:
            raise RuntimeError(f'Missing or changed required artifact: {path}. Stop; no generation started.')
    if shutil.disk_usage(CONTENT).free < 256*1024**2: raise RuntimeError('Insufficient free disk space.')
    grid_env=os.environ.copy()
    for name in ('PYTHONPATH','HF_HUB_CACHE','HUGGINGFACE_HUB_CACHE','TRANSFORMERS_CACHE','HF_TOKEN_PATH'):
        grid_env.pop(name,None)
    grid_env.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',HF_HOME=str(SCRATCH_GRID/'hf'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
    libs=SCRATCH_GRID/'venv/lib/python3.10/site-packages'
    grid_env['LD_LIBRARY_PATH']=os.pathsep.join([str(libs/'torch/lib'),*(str(p) for p in sorted((libs/'nvidia').glob('*/lib'))),*([grid_env['LD_LIBRARY_PATH']] if grid_env.get('LD_LIBRARY_PATH') else [])])
    GRID.mkdir(exist_ok=False)
    worker=GRID/'worker.py'
    worker.write_text(WORKER_GRID)
    cmd=[str(GRID_PYTHON),'-B',str(worker),str(GRID),str(INPUT_GRID),str(BASELINE_GRID),str(CFG1_GRID)]
    rc=None
    try:
        with (GRID/'run.log').open('w',encoding='utf-8') as log:
            with subprocess.Popen(cmd,env=grid_env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as proc:
                for line in proc.stdout:
                    print(line,end=''); log.write(line); log.flush()
                rc=proc.wait()
    finally:
        grid_export()
    if rc!=0: raise RuntimeError('Run incomplete. Download partial ZIP and checksum; do not rerun.')
    status=json.loads((GRID/'status.json').read_text())
    if status!={'state':'complete','completed_conditions':8}: raise RuntimeError(f'Unexpected run status: {status}')
    print('All eight conditions complete. Download ZIP and checksum; keep runtime connected.')
