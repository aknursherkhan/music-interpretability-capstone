"""C/J v2: reviewed extension of feature_label_steering_pilot/steering.py.
Uses native Transformers generation/delay masks and frozen raw SAE decoder rows.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, contextlib, csv, hashlib, html, importlib.metadata, json, math
import platform, random, shutil, subprocess, sys, time, traceback, zipfile
from pathlib import Path
import numpy as np
import torch
import soundfile as sf
REVISION='4c8334b02c6ec4e8664a91979669a501ec497792'
MODEL='facebook/musicgen-small'
EXPECTED={6:'18e6a006ca206b5ba691d47f8f42e20a2be5065e6636c0147219f116a55e1dc5',22:'65202b7f670c4801c44e095b25d41f0a0dd342ab6d40058e465a350198f51dda'}

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def write_json(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');t.replace(p)

def load_inputs(root):
    root=Path(root); pack=json.loads((root/'pack_manifest.json').read_text())
    for name,h in pack['files'].items():
        p=root/name
        if not p.is_file() or sha(p)!=h: raise ValueError(f'Input missing/corrupt: {name}. Reattach steering_CJ_v2_inputs.zip.')
    features=json.loads((root/'features.json').read_text());directions={}
    for letter,f in features.items():
        l=f['layer'];d=root/f'l{l}';m=json.loads((d/'artifact.json').read_text())
        expected=dict(architecture='standard',d_in=1024,d_sae=4096,activation_fn='topk',activation_fn_kwargs={'k':32},apply_b_dec_to_input=True,normalize_activations='none',dtype='float32',layer=l)
        if m['config']!=expected or m['semantics']!='raw-recovery': raise ValueError('Wrong SAE architecture/normalization')
        if not sha(d/'weights.pt')==m['weights_sha256']==f['weights_sha256']==EXPECTED[l]:raise ValueError('Wrong frozen SAE')
        w=torch.load(d/'weights.pt',map_location='cpu',weights_only=True)
        shapes={'W_enc':(1024,4096),'W_dec':(4096,1024),'b_enc':(4096,),'b_dec':(1024,)}
        if set(w)!=set(shapes):raise ValueError('Wrong tensor keys')
        for k,s in shapes.items():
            x=w[k]
            if tuple(x.shape)!=s or x.dtype!=torch.float32 or not torch.isfinite(x).all():raise ValueError('Invalid SAE tensor '+k)
            if hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()!=m['tensor_sha256'][k]:raise ValueError('Tensor hash mismatch '+k)
        if f['block_index']!=l-1 or not 0<=f['feature_id']<4096:raise ValueError('Wrong hook/feature')
        row=next(r for r in csv.DictReader((d/'statistics.csv').read_text().splitlines()) if int(r['feature_id'])==f['feature_id'])
        if sha(d/'statistics.csv')!=f['statistics_sha256'] or float(row['max_positive_activation'])!=f['beta'] or not 0<f['beta']<float('inf'):raise ValueError('Invalid calibration')
        directions[letter]=w['W_dec'][f['feature_id']].detach().clone()
        f['direction_norm']=float(directions[letter].norm())
    if {(f['layer'],f['feature_id']) for f in features.values()}!={(6,3411),(22,3298)}:raise ValueError('Unexpected cases')
    return features,directions,sha(root/'pack_manifest.json')

@contextlib.contextmanager
def intervention(block,direction,strength,expected_batch=None):
    if direction.ndim!=1 or not torch.isfinite(direction).all() or not math.isfinite(strength):raise ValueError('Invalid intervention')
    trace=[]
    def hook(module,args,out):
        x=out[0] if isinstance(out,tuple) else out
        if x.ndim!=3 or x.shape[-1]!=len(direction) or not torch.isfinite(x).all():raise ValueError('Invalid residual')
        if expected_batch is not None and x.shape[0]!=expected_batch:raise ValueError('Unexpected CFG batch')
        delta=(strength*direction.to(x)).view(1,1,-1)
        # Preserve identity for both alpha-zero and the zero-vector control.
        y=x if strength==0 or not torch.count_nonzero(delta) else x+delta
        if not torch.isfinite(y).all():raise ValueError('Nonfinite steered residual')
        trace.append(dict(shape=list(x.shape),dtype=str(x.dtype),device=str(x.device),delta_norm=float((y-x).float().norm(dim=-1).mean())))
        return out if y is x else ((y,*out[1:]) if isinstance(out,tuple) else y)
    h=block.register_forward_hook(hook)
    try:yield trace
    finally:h.remove()

@torch.inference_mode()
def verify_mapping(model,layers=(6,22)):
    dec=model.decoder.model.decoder;device=next(model.parameters()).device;capture={}
    hs=[]
    try:
        for l in layers:hs.append(dec.layers[l-1].register_forward_hook(lambda m,a,o,l=l:capture.__setitem__(l,o[0].detach())))
        ids=torch.zeros((model.decoder.config.num_codebooks,3),dtype=torch.long,device=device)
        r=dec(input_ids=ids,output_hidden_states=True,use_cache=False,return_dict=True)
        for l in layers:torch.testing.assert_close(capture[l],r.hidden_states[l],rtol=0,atol=0)
        return {str(l):dict(block_index=l-1,shape=list(capture[l].shape),hidden_state_index=l,exact_match=True) for l in layers}
    finally:
        for h in hs:h.remove()

def audio_quality(y,sr,seconds):
    if y.ndim!=3 or y.shape[:2]!=(1,1) or not torch.isfinite(y).all() or y.numel()==0:raise ValueError('Invalid mono waveform')
    duration=y.shape[-1]/sr
    if abs(duration-seconds)>0.021:raise ValueError(f'Delay-mask/duration mismatch: {duration} vs {seconds}')
    q=dict(duration=duration,sample_rate=sr,frames=y.shape[-1],rms=float(y.square().mean().sqrt()),peak=float(y.abs().max()),clipping_fraction=float((y.abs()>=1).float().mean()),finite=True)
    q['warnings']=(['near silence'] if q['rms']<1e-5 else [])+(['full-scale exceedance; raw FLOAT WAV retained'] if q['peak']>=1 else [])
    return q

def environment(out,require_cuda=True):
    versions={}
    for n in ['torch','transformers','numpy','soundfile','sentencepiece','tokenizers','huggingface-hub','safetensors','audiocraft','encodec']:
        try:versions[n]=importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:versions[n]='not installed (not required for native HF Encodec)'
    info=dict(python=platform.python_version(),platform=platform.platform(),versions=versions,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),cuda_available=torch.cuda.is_available(),disk_free_bytes=shutil.disk_usage(out).free,gpus_used=[0] if require_cuda else [])
    if torch.cuda.is_available():
        info['gpus']=[dict(name=torch.cuda.get_device_name(i),vram=torch.cuda.get_device_properties(i).total_memory,capability=torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())]
        info['driver']=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()
    write_json(Path(out)/'environment.json',info)
    if versions['transformers']!='4.38.1' or not versions['torch'].startswith('2.3.0') or versions['numpy']!='1.26.4':raise RuntimeError('Use the notebook isolated pinned environment; do not install into the kernel.')
    if require_cuda and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. Select Kaggle GPU T4 x2 or P100; only cuda:0 is used.')
    if require_cuda and info['gpus'][0]['vram']<12*1024**3:raise RuntimeError('Need a GPU with at least 12 GiB; target T4/P100 16 GB.')
    return info

def export(out):
    out=Path(out); records=[]
    for p in sorted(out.glob('*.record.json')):
        r=json.loads(p.read_text());w=out/r['wav']
        if sha(w)!=r['audio_sha256']:raise ValueError('Output checksum mismatch '+str(w))
        i=sf.info(w)
        if i.samplerate!=32000 or i.frames!=r['quality']['frames']:raise ValueError('WAV archive verification failed')
        records.append(r)
    rows=[]
    for r in records:
        if r['condition']!='steered':continue
        base=f"baseline_seed_{r['seed']}.wav"
        rows.append(f"<tr><td>{html.escape(r['wav'])}</td><td><audio controls src='{base}'></audio></td><td><audio controls src='{r['wav']}'></audio></td></tr>")
    (out/'listen.html').write_text('<!doctype html><meta charset="utf-8"><title>C/J exploratory steering</title><h1>C/J exploratory steering</h1><p>Waveform changes do not establish the provisional musical labels. Compare timbre, pulse and artifacts at matched playback volume.</p><table><tr><th>Case</th><th>Baseline</th><th>Steered</th></tr>'+''.join(rows)+'</table>')
    write_json(out/'manifest.json',dict(records=records,run=json.loads((out/'run.json').read_text()) if (out/'run.json').exists() else {}))
    target=out.parent/(out.name+'_export.zip');temp=target.with_suffix('.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and not p.name.endswith('.tmp'):z.write(p,p.relative_to(out))
    with zipfile.ZipFile(temp) as z:
        if z.testzip() is not None:raise ValueError('ZIP CRC failure')
        for r in records:
            with z.open(r['wav']) as f:
                i=sf.info(f)
                if i.frames!=r['quality']['frames']:raise ValueError('Archived WAV invalid')
    temp.replace(target);write_json(str(target)+'.sha256.json',dict(sha256=sha(target),bytes=target.stat().st_size))
    print('EXPORT',target,flush=True)

class Runner:
    def __init__(self,root,out,model_path=None):
        from transformers import AutoProcessor,MusicgenForConditionalGeneration
        from huggingface_hub import snapshot_download
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.features,self.directions,packhash=load_inputs(root)
        env=environment(self.out)
        torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        if not model_path:
            model_path=snapshot_download(MODEL,revision=REVISION,allow_patterns=['*.json','*.model','model.safetensors'],token=False)
        model_path=Path(model_path)
        if not (model_path/'model.safetensors').is_file():raise ValueError('Model snapshot missing model.safetensors')
        model_hash=sha(model_path/'model.safetensors')
        if model_hash!='1bdc99d43eb6c775967df24b65b0a9f847c0907e95664698d93b5a1c35f5090d':raise ValueError('MusicGen model weights do not match pinned revision')
        # fp32 reproduces extraction dtype and is small enough in principle for 16 GB; measured by smoke.
        self.model=MusicgenForConditionalGeneration.from_pretrained(model_path,local_files_only=True,use_safetensors=True,torch_dtype=torch.float32,attn_implementation='eager').eval().to('cuda:0')
        self.model.requires_grad_(False)
        self.processor=AutoProcessor.from_pretrained(model_path,local_files_only=True)
        c=self.model.config
        if c.decoder.hidden_size!=1024 or c.decoder.num_hidden_layers!=24 or c.decoder.num_codebooks!=4 or c.audio_encoder.sampling_rate!=32000 or c.decoder.audio_channels!=1:raise ValueError('Not MusicGen-small mono 24-layer/1024/4-codebook/32kHz')
        if type(self.model.audio_encoder).__name__!='EncodecModel':raise ValueError('Unexpected codec')
        self.inputs=self.processor(text=['Simple melody'],padding=True,return_tensors='pt').to('cuda:0')
        self.mapping=verify_mapping(self.model)
        identity=dict(model=MODEL,revision=REVISION,model_sha256=model_hash,pack_sha256=packhash,source_sha256=sha(__file__),source_commit=None,source_version='steering-CJ-v2-2026-12-07 (uncommitted, identified by source SHA256)',features=self.features,prompt='Simple melody',seconds=8,seeds=[42,123],alphas=[0.25,0.5,1.0],dtype='float32',guidance_scale=3.0,top_k=250,temperature=1.0,do_sample=True,use_cache=True,device='cuda:0',versions=env['versions'])
        self.identity=identity;self.fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        p=self.out/'identity.json'
        if p.exists() and json.loads(p.read_text())!=identity:raise RuntimeError('Output belongs to a different configuration. Choose a new RUN_ID; existing WAVs are never overwritten.')
        write_json(p,identity);write_json(self.out/'mapping.json',self.mapping)
        self.settings=dict(do_sample=True,guidance_scale=3.0,max_new_tokens=403,top_k=250,top_p=1.0,temperature=1.0,use_cache=True,num_beams=1,return_dict_in_generate=False)
    @torch.inference_mode()
    def generate(self,seed,letter=None,alpha=0.,zero_vector=False,seconds=8):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(0);settings={**self.settings,'max_new_tokens':int(seconds*50)+3}
        steps=[]
        h=self.model.decoder.register_forward_hook(lambda m,a,o:steps.append(1))
        ctx=contextlib.nullcontext([])
        if letter:
            f=self.features[letter];d=self.directions[letter]
            if zero_vector:d=torch.zeros_like(d)
            ctx=intervention(self.model.decoder.model.decoder.layers[f['block_index']],d,alpha*f['beta'],expected_batch=2)
        try:
            with ctx as trace:y=self.model.generate(**self.inputs,**settings).float().cpu()
        finally:h.remove()
        q=audio_quality(y,32000,seconds)
        if len(steps)!=settings['max_new_tokens']:raise ValueError(f'Unexpected decoder call count {len(steps)}')
        if letter and (len(trace)!=len(steps) or any(t['shape']!=[2,1,1024] for t in trace)):raise ValueError('Hook/cache step coverage failed')
        if letter and alpha and not zero_vector and not all(t['delta_norm']>0 for t in trace):raise ValueError('Intervention did not change hidden state')
        return y,dict(quality=q,trace=trace,decoder_calls=len(steps),settings=settings,peak_cuda_bytes=torch.cuda.max_memory_allocated(0))
    def controls(self,letter):
        # Short controls use identical generation settings within their comparison; no audio is misrepresented as a demo.
        path=self.out/f'controls_{letter}.json'
        if path.exists():
            v=json.loads(path.read_text())
            if v.get('fingerprint')==self.fingerprint and v.get('passed'):return
            raise ValueError('Invalid control receipt; choose a fresh RUN_ID')
        base,_=self.generate(42,seconds=1)
        checks={}
        for name,alpha,zero in [('alpha_zero',0.,False),('zero_vector',1.,True),('positive',0.25,False)]:
            y,info=self.generate(42,letter,alpha,zero,seconds=1)
            equal=torch.equal(base,y)
            if name!='positive' and not equal:raise RuntimeError(name+' is not bit-exact with baseline')
            if name=='positive' and equal:raise RuntimeError('Positive intervention produced identical audio; stop and inspect')
            checks[name]=dict(bit_equal=equal,max_audio_difference=float((base-y).abs().max()),**info)
        if any(p.grad is not None for p in self.model.parameters()):raise RuntimeError('Unexpected gradients')
        write_json(path,dict(fingerprint=self.fingerprint,passed=True,checks=checks))
    def clip(self,seed,letter=None,alpha=0.):
        f=self.features.get(letter,{})
        name=f'feature_{letter}_l{f["layer"]}_{f["feature_id"]}_seed_{seed}_alpha_{alpha:g}' if letter else f'baseline_seed_{seed}'
        wav=self.out/(name+'.wav');rec=self.out/(name+'.record.json')
        if rec.exists():
            r=json.loads(rec.read_text())
            if r['fingerprint']!=self.fingerprint or not wav.exists() or sha(wav)!=r['audio_sha256']:raise ValueError('Resume verification failed '+name)
            y,sr=sf.read(wav,dtype='float32');audio_quality(torch.from_numpy(y)[None,None],sr,8)
            print('REUSE',name,flush=True);return
        if wav.exists():raise ValueError('Orphan raw WAV preserved: '+str(wav)+'. Choose a new RUN_ID.')
        print('GENERATE',name,flush=True);start=time.time();y,info=self.generate(seed,letter,alpha)
        tmp=wav.with_suffix('.wav.tmp');sf.write(tmp,y[0].T.numpy(),32000,format='WAV',subtype='FLOAT');tmp.replace(wav)
        if letter:
            b,sr=sf.read(self.out/f'baseline_seed_{seed}.wav',dtype='float32')
            info['baseline_max_difference']=float(np.max(np.abs(b-y[0,0].numpy())))
            info['waveform_changed']=not np.array_equal(b,y[0,0].numpy())
        r=dict(baseline_wav=f'baseline_seed_{seed}.wav',model=MODEL,model_revision=REVISION,source_sha256=self.identity.get('source_sha256') if hasattr(self,'identity') else 'test-fixture',fingerprint=self.fingerprint,status='complete',condition='steered' if letter else 'baseline',wav=wav.name,seed=seed,alpha=alpha,beta=f.get('beta',0),feature=f,elapsed_seconds=time.time()-start,audio_sha256=sha(wav),**info)
        write_json(rec,r)
    def run(self,mode):
        status=dict(mode=mode,status='running',fingerprint=self.fingerprint,errors=[])
        write_json(self.out/'run.json',status)
        try:
            letters=['C'] if mode=='smoke' else ['C','J']
            for letter in letters:self.controls(letter)
            for seed in ([42] if mode=='smoke' else [42,123]):
                self.clip(seed)
                for letter in letters:
                    for alpha in ([0.25] if mode=='smoke' else [0.25,0.5,1.]):
                        try:self.clip(seed,letter,alpha)
                        except Exception as e:
                            status['errors'].append(dict(seed=seed,feature=letter,alpha=alpha,error=repr(e)));write_json(self.out/'run.json',status)
                            if isinstance(e,RuntimeError):raise
            status['status']='complete' if not status['errors'] else 'partial_failure'
        except Exception:
            status['status']='failed';status['traceback']=traceback.format_exc();raise
        finally:
            write_json(self.out/'run.json',status);export(self.out)
        if status['errors']:raise RuntimeError('Some cases failed. Inspect run.json; successful WAVs preserved.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--model-path');p.add_argument('--mode',choices=['preflight','smoke','full','export'],default='preflight');a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.mode=='export':export(a.out);return
    load_inputs(a.inputs);environment(a.out)
    if a.mode=='preflight':print('INPUT / CUDA PREFLIGHT PASSED');return
    Runner(a.inputs,a.out,a.model_path).run(a.mode)
if __name__=='__main__':main()
