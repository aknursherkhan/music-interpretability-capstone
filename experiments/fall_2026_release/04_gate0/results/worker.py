"""Gate 0 v1. Exploratory functional validation; no free-running steered audio."""
import argparse, csv, hashlib, inspect, json, math, os, random, sys, time, traceback
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import torch
import torch.nn.functional as F

PROMPTS = {
 'ambient':'dreamy ambient electronic music with soft pads, distant vocals, and a slow cinematic build',
 'dance':'upbeat electronic dance music with warm synths and a steady four-on-the-floor beat',
 'guitar':'A clean electric guitar playing a melodic rock riff with a steady drum rhythm',
 'piano':'A soft solo acoustic piano piece with a gentle melodic progression',
}
SEEDS=(42,123,456)
DOSES=(-.15,-.05,.05,.15)
TF_DOSES=(-.15,.05,.15)
TF_CODES=('C','G','R-C','R-G','J','R','R-J','R-R')
LAYERS=(6,22)
PRIMARY=slice(4,400) # input positions, next columns 5..400; all four next tokens valid
RNG_SEED=20261212
N_RANDOM=4
PRIOR_R2={6:.738064,22:.718343}
PRIOR_MSE={6:.002823667975782942,22:.003481632936}
KNOWN = {'ambient_42': ['fdba14b2aa7614b4e9eae9a1a250fe9739072525f71adb9d062f1c7569ab5757', '5f54f6d82cd960e9763f5188e539db9710bfd70129b89d0905364e65f7048bf8'], 'ambient_123': ['e123115d519319c873788c71e116900a348f780618dede2d505c7efde0dc2a7f', '743e757a7846c4e82e54b9ede5f3a32a2cdca11a85bd945ad1a84bdd5ffa5e34'], 'dance_42': ['5c7325df00fa9bbff4b4dfea4023c188a50f61bd21067a47cfa97dc2ef27e0be', '2024f9bae4a11c537daa1632642c1e197aa5a2994b2af7da19e0f223bce19519'], 'dance_123': ['571afefeb7ca80f0eac5c17a691c2cd38289712cf756dbc599072cf1dab228af', '706f947e99a0794b9af74905e9f36ec8e4442fdfae7c13910e6efcb490d238fd']}

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def arrhash(x): return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def require(ok,msg):
 if not ok: raise RuntimeError(msg)
def read(p): return json.loads(Path(p).read_text())
def write(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');t.replace(p)
def csvwrite(p,rows):
 require(bool(rows),f'No rows for {p}');p=Path(p);t=p.with_suffix(p.suffix+'.tmp'); keys=list(dict.fromkeys(k for r in rows for k in r))
 with t.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
 t.replace(p)
def record_dir(p):
 return {q.relative_to(p).as_posix():sha(q) for q in sorted(p.rglob('*')) if q.is_file() and q.name!='complete.json' and not q.name.endswith('.tmp')}
def finish(p): write(p/'complete.json',record_dir(p))
def completed(p):
 if not p.exists():return False
 require((p/'complete.json').is_file(),f'Incomplete stage preserved at {p}. Download partial output; do not overwrite.');require(read(p/'complete.json')==record_dir(p),f'Completed stage changed: {p}');return True

def load_weights(root):
 pack=read(root/'pack_manifest.json')
 for name,digest in pack['files'].items(): require(sha(root/name)==digest,'Steering input hash mismatch '+name)
 expected_hash={6:'18e6a006ca206b5ba691d47f8f42e20a2be5065e6636c0147219f116a55e1dc5',22:'65202b7f670c4801c44e095b25d41f0a0dd342ab6d40058e465a350198f51dda'}
 weights={}; stats={}
 for l in LAYERS:
  path=root/f'l{l}'; a=read(path/'artifact.json'); expected=dict(architecture='standard',d_in=1024,d_sae=4096,activation_fn='topk',activation_fn_kwargs={'k':32},apply_b_dec_to_input=True,normalize_activations='none',dtype='float32',layer=l)
  require(a['config']==expected and a['semantics']=='raw-recovery' and sha(path/'weights.pt')==expected_hash[l]==a['weights_sha256'],'Wrong SAE configuration/weights')
  w=torch.load(path/'weights.pt',map_location='cpu',weights_only=True)
  shapes={'W_enc':(1024,4096),'W_dec':(4096,1024),'b_enc':(4096,),'b_dec':(1024,)}
  require(set(w)==set(shapes),'Unexpected tensor keys')
  for k,s in shapes.items(): require(tuple(w[k].shape)==s and w[k].dtype==torch.float32 and bool(torch.isfinite(w[k]).all()) and arrhash(w[k].contiguous().numpy())==a['tensor_sha256'][k],'Wrong tensor '+k)
  require(float((w['W_dec'].norm(dim=1)-1).abs().max())<1e-5,'Decoder rows not unit norm')
  weights[l]=w;stats[l]={int(r['feature_id']):r for r in csv.DictReader((path/'statistics.csv').open())}
 return weights,stats

def pre(x,w): return (x-w['b_dec'])@w['W_enc']+w['b_enc']
def select(p):
 # SAE Lens standard architecture, TopK activation: select top scores, ReLU the winners.
 v,i=torch.topk(p,32,dim=-1);return torch.zeros_like(p).scatter_(-1,i,v.relu())
def encode(x,w):return select(pre(x,w))
def describe_fidelity(x,w):
 p=pre(x,w);a=select(p);r=a@w['W_dec']+w['b_dec'];err=(r-x).square().sum().item(); n=x.numel()
 centered=(x-x.mean(dim=0)).square().sum().item();glob=(x-x.mean()).square().sum().item(); raw=x.square().sum().item()
 m=dict(positions=len(x),mse=err/n,r2_feature_centered=1-err/centered if centered else None,r2_global_centered=1-err/glob if glob else None,uncentered_retained_energy=1-err/raw if raw else None,cosine=float(F.cosine_similarity(x,r,dim=-1).mean()),mean_residual_norm=float(x.norm(dim=-1).mean()),median_residual_norm=float(x.norm(dim=-1).median()),mean_reconstruction_norm=float(r.norm(dim=-1).mean()),mean_active=float((a>0).sum(-1).float().mean()),mean_positive_pre=float((p>0).sum(-1).float().mean()),positive_survival=float((a>0).sum()/max(1,int((p>0).sum()))),observed_features=int((a>0).any(0).sum()))
 return m,p,a

def activation_rows(p,a,features,stats):
 out=[]
 for f in features:
  j=f['id'];v=a[:,j];pos=v[v>0]; pr=p[:,j];hist=stats[j]
  out.append(dict(feature=f['code'],feature_id=j,group=f['group'],pre_positive_rate=float((pr>0).float().mean()),selected_rate=float((v>0).float().mean()),mean_pre=float(pr.mean()),mean_selected=float(v.mean()),positive_q90=float(torch.quantile(pos,.9)) if len(pos) else None,positive_max=float(v.max()),historical_rate=float(hist['activation_fraction']),historical_max=float(hist['max_positive_activation'])))
 return out

def feature_change(p,a,p2,a2,targets):
 z=a2-a;absz=z.abs(); totals=absz.sum(1); shared_values=torch.stack([totals.mean(),(absz>1e-6).sum(1).float().mean(),((a2>0)&(a==0)).sum(1).float().mean(),((a2==0)&(a>0)).sum(1).float().mean()]).cpu().tolist()
 shared=dict(zip(('mean_total_l1','mean_changed_latents','mean_entered_topk','mean_exited_topk'),shared_values));mean_abs=absz.mean(0);mean_signed=z.mean(0)
 ids=torch.tensor([f['id'] for f in targets],device=p.device);v=a[:,ids];v2=a2[:,ids];dz=z[:,ids];tpre=p[:,ids];tpre2=p2[:,ids];ma=mean_abs[ids];total=totals.sum();share=torch.where(total>0,absz[:,ids].sum(0)/total.clamp_min(1e-30),torch.zeros_like(ma));rank=1+(mean_abs[:,None]>ma[None,:]).sum(0)
 names=('mean_target_pre_before','mean_target_pre_after','target_pre_delta','target_post_before','target_post_after','target_post_delta','target_abs_delta','target_rate_before','target_rate_after','target_increased_rate','target_decreased_rate','target_abs_share','target_rank_abs','mean_offtarget_l1')
 vals=torch.stack([tpre.mean(0),tpre2.mean(0),(tpre2-tpre).mean(0),v.mean(0),v2.mean(0),dz.mean(0),ma,(v>0).float().mean(0),(v2>0).float().mean(0),(dz>1e-6).float().mean(0),(dz< -1e-6).float().mean(0),share,rank.float(),(totals[:,None]-absz[:,ids]).mean(0)]).T.cpu().tolist()
 rows=[dict(target=f['code'],target_id=f['id'],target_group=f['group'],**dict(zip(names,v)),**shared) for f,v in zip(targets,vals)]
 return rows,mean_signed,mean_abs

def unit(v):return v/v.norm()
def delayed_grid(codes):
 require(codes.ndim==2 and codes.shape[0]==4 and np.issubdtype(codes.dtype,np.integer) and bool(((codes>=0)&(codes<2048)).all()),'Invalid fixed code array')
 t=codes.shape[1];grid=np.full((4,t+4),2048,dtype=np.int64)
 for k in range(4):grid[k,k+1:k+1+t]=codes[k]
 require(np.array_equal(grid[grid!=2048].reshape(4,t),codes),'Fixed delay alignment failed');return grid

def randdirs():
 rng=np.random.default_rng(RNG_SEED);return {l:torch.from_numpy(rng.standard_normal((N_RANDOM,1024)).astype(np.float32)) for l in LAYERS}

def local_test(x,w,features,stats,randoms,scale,meta):
 p=pre(x,w);a=select(p);rows=[]; cross=[]
 for kind, name,v,targets in [('sae',f['code'],w['W_dec'][f['id']],[f]) for f in features]+[('random',f'null_{i}',v,features) for i,v in enumerate(randoms)]:
  v=unit(v); proj=v@w['W_enc']; cases=[('relative',q,scale*q) for q in DOSES]
  if name in ('C','J'):
   beta=float(stats[targets[0]['id']]['max_positive_activation']);cases.append(('historical_beta',1.,beta*float(w['W_dec'][targets[0]['id']].norm())))
  for mode,dose,amp in cases:
   p2=p+amp*proj; a2=select(p2); rr,ms,ma=feature_change(p,a,p2,a2,targets)
   h=dict(**meta,direction_kind=kind,direction=name,dose_mode=mode,dose=dose,delta_norm=abs(amp),relative_to_calibration_norm=abs(amp)/scale,median_actual_relative_norm=float((abs(amp)/x.norm(dim=-1).clamp_min(1e-12)).median()))
   rows.extend(dict(**h,**r) for r in rr)
   if kind=='sae':
    inds=[f['id'] for f in features]; values=torch.stack([ms[inds],ma[inds]]).T.cpu().tolist();cross.extend(dict(**h,affected=f['code'],affected_id=f['id'],signed_delta=v[0],abs_delta=v[1]) for f,v in zip(features,values))
 return rows,cross

# Reuse the previously executed grid's observer and quality functions verbatim.
from unittest.mock import patch
FLAGS = {'below60_pct_gte': 50.0, 'above8k_pct_gte': 50.0, 'frame_locked_pct_gte': 20.0, 'above_unity_fraction_gte': 0.01, 'rms_lte': 1e-05}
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

def get_res(o):return o[0] if isinstance(o,tuple) else o

def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)

def capture_one(model,processor,out,name,prompt,seed):
 out.mkdir(exist_ok=False); begin=time.monotonic(); batch=processor(text=[prompt],padding=True,return_tensors='pt').to('cuda:0'); captures={l:[] for l in LAYERS}; context={}; handles=[]
 def make_hook(l):
  def hook(m,args,o):
   x=get_res(o);require(x.ndim==3 and x.shape==(2,1,1024),'Expected CFG branches and single cached token at every hook call');captures[l].append(x.detach().clone())
  return hook
 def prehook(m,args,kwargs):
  h=kwargs.get('encoder_hidden_states');require(h is not None and h.ndim==3 and h.shape[0]==2,'Cannot verify CFG branch order')
  if not context:
   require(bool(h[0].abs().max()>0) and bool(h[1].abs().max()==0),'CFG order/null conditioning mismatch');context['encoder_hidden_states']=h.detach().cpu().numpy();mask=kwargs.get('encoder_attention_mask');
   if mask is not None:context['encoder_attention_mask']=mask.detach().cpu().numpy()
 try:
  for l in LAYERS:handles.append(model.decoder.model.decoder.layers[l-1].register_forward_hook(make_hook(l)))
  handles.append(model.decoder.register_forward_pre_hook(prehook,with_kwargs=True))
  seed_all(seed);y,codes=capture(model,batch,dict(d.SETTINGS,top_k=50),out)
 finally:
  for h in handles:h.remove()
 arrays={f'l{l}':torch.cat(captures[l],dim=1).cpu().numpy() for l in LAYERS}
 require(all(a.shape==(2,403,1024) and np.isfinite(a).all() for a in arrays.values()) and bool(context),'Incomplete activation capture')
 np.savez_compressed(out/'residuals.npz',**arrays,**context)
 m=metrics(y);known=KNOWN.get(name); current=[arrhash(y),arrhash(codes)]; comparison=None if known is None else dict(expected=known,actual=current,wav_samples_equal=current[0]==known[0],tokens_equal=current[1]==known[1]);
 write(out/'receipt.json',dict(condition=name,prompt=prompt,seed=seed,settings=dict(d.SETTINGS,top_k=50),quality=m,token_stats=d.token_stats(codes,name),elapsed_seconds=time.monotonic()-begin,previous_comparison=comparison,branch_order=['conditional','unconditional'],positions='0..402; primary 4..399',processor_output={k:v.cpu().tolist() for k,v in batch.items()}));finish(out)
 print(name,m['screen'], 'historical comparison',comparison is None or all([comparison['wav_samples_equal'],comparison['tokens_equal']]),flush=True)

@contextmanager
def hooked(model,layer=None,delta=None,end=None):
 cap={};handles=[];counts={l:0 for l in LAYERS}
 def make(l):
  def hook(m,args,o):
   x=get_res(o);counts[l]+=1;require(x.ndim==3 and x.shape[0]==1 and x.shape[-1]==1024,'Bad teacher forced residual')
   y=x
   if layer==l and delta is not None:
    y=x.clone();y[:,4:end,:]+=delta.view(1,1,-1)
   cap[l]=y.detach().clone();
   return o if y is x else ((y,*o[1:]) if isinstance(o,tuple) else y)
  return hook
 try:
  for l in LAYERS:handles.append(model.decoder.model.decoder.layers[l-1].register_forward_hook(make(l)))
  yield cap,counts
 finally:
  for h in handles:h.remove()

def teacher_pass(model,codes,layer=None,delta=None,context=None):
 grid=delayed_grid(codes);tf_end=codes.shape[1];dev='cuda:0'; ids=torch.tensor(grid[:,:-1].copy(),device=dev);target=torch.tensor(grid[:,1:].copy(),device=dev)
 # Validate the manually constructed grid against the native delayed-mask API.
 start=torch.full((4,1),2048,dtype=torch.long,device=dev); _,mask=model.decoder.build_delay_pattern_mask(start,pad_token_id=2048,max_length=grid.shape[1]);valid=mask.cpu().numpy()==-1
 require(np.array_equal(valid,grid!=2048),'Native teacher forcing mask mismatch');require(bool((target[:,4:tf_end]<2048).all()),'Bad target slice')
 kwargs={} if context is None else {k:torch.from_numpy(v).to(dev) for k,v in context.items()}
 with hooked(model,layer,delta,tf_end) as (cap,counts):
  o=model.decoder(input_ids=ids,use_cache=False,return_dict=True,output_hidden_states=True,**kwargs)
 require(all(n==1 for n in counts.values()),'Teacher forced hook count mismatch')
 for l in LAYERS:torch.testing.assert_close(cap[l],o.hidden_states[l],rtol=0,atol=0)
 require(o.logits.shape==(4,grid.shape[1]-1,2048),'Unexpected teacher forced logits shape')
 logits=o.logits[:,4:tf_end,:].float();gold=target[:,4:tf_end];require(bool(torch.isfinite(logits).all()),'Nonfinite teacher forced logits');return {l:cap[l][0,4:tf_end].float() for l in LAYERS},logits,gold

def teacher_run(model,weights,features,randoms,scale,contexts,root):
 out=[]; control=[]
 for name,codes,ctx in contexts:
  x,logits,gold=teacher_pass(model,codes,context=ctx);lp=logits.log_softmax(-1); base_nll=float(F.cross_entropy(logits.reshape(-1,2048),gold.reshape(-1))); pre_a={l:(pre(x[l],weights[l]),encode(x[l],weights[l])) for l in LAYERS}
  # Identical zero-delta pass checks hook plumbing, deterministic forward and positions.
  for l in LAYERS:
   zx,zl,zg=teacher_pass(model,codes,l,torch.zeros(1024,device='cuda:0'),ctx);require(torch.equal(zl,logits) and all(torch.equal(zx[k],x[k]) for k in LAYERS) and torch.equal(zg,gold),'Teacher-forced zero intervention not exact')
  control.append(dict(context=name,frames=codes.shape[1],positions=codes.shape[1]-4,baseline_nll=base_nll,zero_checks='exact at both layers',conditioning='explicit saved branch' if ctx is not None else 'decoder without cross-attention input'))
  for l in LAYERS:
   target_features=[f for f in features if f['layer']==l and f['code'] in TF_CODES];w=weights[l];p,a=pre_a[l]
   for kind,direction,v,targets in [('sae',f['code'],w['W_dec'][f['id']],[f]) for f in target_features]+[('random',f'null_{i}',v,target_features) for i,v in enumerate(randoms[l][:2])]:
    for dose in TF_DOSES:
     delta=unit(v)*(scale[l]*dose);xx,ll,gg=teacher_pass(model,codes,l,delta,ctx);require(torch.equal(gg,gold),'Fixed targets changed');p2=pre(xx[l],w);a2=select(p2);rr,_,_=feature_change(p,a,p2,a2,targets);lp2=ll.log_softmax(-1)
     kl=float((lp.exp()*(lp-lp2)).sum(-1).mean());nll=float(F.cross_entropy(ll.reshape(-1,2048),gold.reshape(-1)));top=float((ll.argmax(-1)!=logits.argmax(-1)).float().mean());down={f'relative_l{k}_residual_change':float((xx[k]-x[k]).norm()/x[k].norm().clamp_min(1e-12)) for k in LAYERS}
     # Check local edit at the actual hook, not just analytically computed.
     torch.testing.assert_close(xx[l],x[l]+delta,rtol=0,atol=3e-6)
     out.extend(dict(context=name,layer=l,direction_kind=kind,direction=direction,dose=dose,delta_norm=float(delta.norm()),actual_relative_norm_median=float((delta.norm()/x[l].norm(dim=-1).clamp_min(1e-12)).median()),kl_baseline_to_intervened=kl,nll=nll,delta_nll=nll-base_nll,top1_change_fraction=top,**down,**r) for r in rr)
  csvwrite(root/'teacher_forced.csv',out);write(root/'teacher_controls.json',control);print('Teacher-forced context complete:',name,flush=True)
 return out

def main(args):
 global d
 sys.path.insert(0,str(args.inputs));import diagnostic as d
 from transformers import AutoProcessor, MusicgenForConditionalGeneration
 import steering as steer
 root=args.run;root.mkdir(exist_ok=True); env=d.cuda_preflight(torch);d.spectral_self_test();prior=read(args.prior/'results/provenance.json');snap=Path(prior['snapshot_path']);hashes=d.check_snapshot(snap,prior['pinned_hub_metadata']);require(hashes==prior['snapshot_files_sha256'],'Model files changed');
 weights,stats=load_weights(args.steering);features=read(args.features);require(len(features)==40 and len({(f['layer'],f['id']) for f in features})==40,'Frozen feature count incorrect');require(all(f['id'] in stats[f['layer']] for f in features),'Feature missing from stats');require(sum(f['code'] in TF_CODES for f in features)==8,'Missing teacher-forced features');
 model=MusicgenForConditionalGeneration.from_pretrained(str(snap),local_files_only=True,use_safetensors=True,torch_dtype=torch.float32,attn_implementation='eager').eval().to('cuda:0');model.requires_grad_(False);processor=AutoProcessor.from_pretrained(str(snap),local_files_only=True);d.loading_checks(model);require(model.generation_config.to_dict()==prior['loaded_generation_config'],'Loaded generation config differs');mapping=steer.verify_mapping(model)
 plan=dict(prompts=PROMPTS,seeds=SEEDS,settings=dict(d.SETTINGS,top_k=50),flags=FLAGS,eligibility='3/3 gross-screen passes per prompt; report all clips; not proof of future 90% reliability',features=features,local_doses=DOSES,teacher_doses=TF_DOSES,teacher_features=TF_CODES,random_seed=RNG_SEED,random_per_layer=N_RANDOM,teacher_random_per_layer=2,calibration='fixed median per-token residual L2 norm pooled across both branches and eligible prompts at each layer; identical norm across directions',primary_generation_positions='4..399 inclusive; full 0..402 sensitivity',teacher='one already-exposed real 5s reference, plus one generated fixed-prefix context from each of first two eligible prompts, conditional only; real reference no cross-attention input, not asserted to reproduce historical extraction',prior_r2=PRIOR_R2,prior_mse=PRIOR_MSE,source_hash=sha(Path(__file__)),steering_manifest=sha(args.steering/'pack_manifest.json'),input_manifest=sha(args.inputs/'input_manifest.json'),prior_manifest=sha(args.prior/'bundle_manifest.json'),feature_manifest=sha(args.features),model_hashes=hashes)
 frozen=root/'frozen_plan.json'; normalized=json.loads(json.dumps(plan));
 if frozen.exists():require(read(frozen)==normalized,'Frozen plan changed')
 else:write(frozen,normalized)
 write(root/f'environment_{args.phase}.json',dict(environment=env,hook_mapping=mapping,model_revision=d.REVISION,sae_formula='pre=(x-b_dec)@W_enc+b_enc; TopK32 then ReLU; reconstruct a@W_dec+b_dec',source_model=str(inspect.getsourcefile(type(model))),note='Reconstruction is calculated directly from verified exported tensors; not a new SAE Lens installation.'))
 caproot=root/'captures';caproot.mkdir(exist_ok=True)
 if args.phase=='capture':
  for name,prompt in PROMPTS.items():
   for seed in SEEDS:
    label=f'{name}_{seed}';out=caproot/label
    if completed(out):print('Reuse',label,flush=True);continue
    capture_one(model,processor,out,label,prompt,seed)
  receipts=[read(caproot/f'{name}_{seed}'/'receipt.json') for name in PROMPTS for seed in SEEDS];write(root/'capture_summary.json',receipts)
  csvwrite(root/'baseline_quality.csv',[dict(condition=r['condition'],seed=r['seed'],prompt=r['prompt'],**r['quality'],mean_token_entropy=float(np.mean([v['entropy_bits'] for v in r['token_stats']]))) for r in receipts]);write(root/'status.json',dict(state='capture_complete',completed=12,previous_reproduction_all_exact=all(r['previous_comparison'] is None or (r['previous_comparison']['wav_samples_equal'] and r['previous_comparison']['tokens_equal']) for r in receipts)));return
 require(args.phase=='analysis','Invalid phase');require(read(root/'status.json').get('previous_reproduction_all_exact',False) or read(root/'status.json').get('state') in ('complete','complete_no_eligible_prompt'),'Prior-baseline reproduction did not match exactly. Inspect capture receipts before proceeding. No new generation authorized.');require(all(completed(caproot/f'{name}_{seed}') for name in PROMPTS for seed in SEEDS),'Capture phase incomplete');aroot=root/'analysis';
 if completed(aroot):print('Analysis already complete; reusing',flush=True);return
 aroot.mkdir(exist_ok=False)
 for l in LAYERS:weights[l]={k:v.to('cuda:0') for k,v in weights[l].items()}
 randoms={l:torch.stack([unit(v) for v in vs]).to('cuda:0') for l,vs in randdirs().items()};np.savez(aroot/'random_directions.npz',**{f'l{l}':v.cpu().numpy() for l,v in randoms.items()})
 receipts={f'{name}_{seed}':read(caproot/f'{name}_{seed}'/'receipt.json') for name in PROMPTS for seed in SEEDS};eligible=[n for n in PROMPTS if all(not receipts[f'{n}_{s}']['quality']['gross_flags'] for s in SEEDS)]
 # All clips retained. If fewer than two eligible prompts, continue descriptive internal checks where possible but readiness remains blocked.
 arrays={}
 for n in receipts:
  with np.load(caproot/n/'residuals.npz',allow_pickle=False) as z:arrays[n]={k:z[k] for k in z.files}
 calibration_names=[n for n in receipts if n.rsplit('_',1)[0] in eligible];scale={}
 fidelity=[];activations=[];local=[];cross=[];distribution={}
 for l in LAYERS:
  selected=[f for f in features if f['layer']==l];w=weights[l];pool=[torch.from_numpy(arrays[n][f'l{l}'][:,PRIMARY,:].copy()).reshape(-1,1024) for n in calibration_names];
  if pool:scale[l]=float(torch.cat(pool).norm(dim=-1).median())
  # Check algebraic perturbation against direct encoder and no-op on real captured activations.
  xx=torch.from_numpy(next(iter(arrays.values()))[f'l{l}'][0,PRIMARY,:].copy()).to('cuda:0'); vv=unit(w['W_dec'][selected[0]['id']]);pp=pre(xx,w);torch.testing.assert_close(pre(xx+.2*vv,w),pp+.2*(vv@w['W_enc']),rtol=2e-4,atol=2e-5);require(torch.equal(select(pp),encode(xx,w)),'SAE zero test failed')
  for b,branch in enumerate(('conditional','unconditional')):
   pieces=[]
   for name,a in arrays.items():
    full=torch.from_numpy(a[f'l{l}'][b].copy()).to('cuda:0');x=full[PRIMARY];pieces.append(x.cpu());meta=dict(condition=name,layer=l,branch=branch,baseline_flag=receipts[name]['quality']['gross_flags']);
    for view,viewx in [('primary',x),('all_positions',full)]:
     m,p,z=describe_fidelity(viewx,w);fidelity.append(dict(**meta,view=view,**m));
     if view=='primary':activations.extend(dict(**meta,**r) for r in activation_rows(p,z,selected,stats[l]))
    if l in scale:
     rr,cc=local_test(x,w,selected,stats[l],randoms[l],scale[l],meta);local.extend(rr);cross.extend(cc)
   pooled=torch.cat(pieces).to('cuda:0');m,pp,aa=describe_fidelity(pooled,w);fidelity.append(dict(condition='POOLED_ALL',layer=l,branch=branch,baseline_flag='mixed/all retained',view='primary',**m));distribution[f'l{l}_{branch}_selected_rate']=(aa>0).float().mean(0).cpu().numpy();distribution[f'l{l}_{branch}_positive_pre_rate']=(pp>0).float().mean(0).cpu().numpy();distribution[f'l{l}_{branch}_mean_selected']=aa.mean(0).cpu().numpy();
   del pooled,pp,aa
  csvwrite(aroot/'fidelity.csv',fidelity);csvwrite(aroot/'feature_activation.csv',activations);np.savez_compressed(aroot/'pooled_feature_distributions.npz',**distribution)
  if local:csvwrite(aroot/'local_interventions.csv',local);csvwrite(aroot/'local_cross_feature.csv',cross)
  print('Fidelity and local interventions complete for layer',l,flush=True)
 write(aroot/'calibration.json',dict(eligible_prompts=eligible,calibration_conditions=calibration_names,median_norm=scale,prior_r2=PRIOR_R2,prior_mse=PRIOR_MSE,readiness_note='Fidelity and intervention summaries require scientific review; no automatic semantic/fidelity pass threshold.'))
 if not scale:write(aroot/'teacher_controls.json',dict(skipped='No prompt meets quality gate; no norm calibrated'));finish(aroot);write(root/'status.json',dict(state='complete_no_eligible_prompt',eligible=eligible));return
 realfile=args.prior/'results/real_reference_tokens.npz';prior_manifest=read(args.prior/'bundle_manifest.json');require(sha(realfile)==prior_manifest['files']['results/real_reference_tokens.npz']['sha256'],'Real reference tokens changed')
 with np.load(realfile,allow_pickle=False) as z:real=z['codes'][0,0].copy()
 require(real.shape==(4,250),'Unexpected real tokens shape');contexts=[('exposed_real_reference_no_text',real,None)]
 for name in eligible[:2]:
  n=f'{name}_42';a=arrays[n];ctx={'encoder_hidden_states':a['encoder_hidden_states'][0:1].copy()};
  if 'encoder_attention_mask' in a:ctx['encoder_attention_mask']=a['encoder_attention_mask'][0:1].copy()
  with np.load(caproot/n/'generated_tokens.npz',allow_pickle=False) as z:codes=z['0_undelayed_codec_ids'][0,0].copy()
  contexts.append((f'{n}_fixed_conditional',codes,ctx))
 teacher_run(model,weights,features,randoms,scale,contexts,aroot)
 finish(aroot);write(root/'status.json',dict(state='complete',eligible=eligible,teacher_contexts=[x[0] for x in contexts],teacher_features=list(TF_CODES),note='Exploratory readiness data only; no steered WAVs or semantic validation.'))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--steering',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--features',type=Path,required=True);p.add_argument('--phase',choices=['capture','analysis'],required=True);args=p.parse_args();sys.path.insert(0,str(args.steering));
 try:
  with torch.inference_mode():main(args)
 except BaseException as e:
  write(args.run/'failure.json',dict(phase=args.phase,error=repr(e),traceback=traceback.format_exc()));raise
