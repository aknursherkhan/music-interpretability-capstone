"""Frozen exploratory controlled steering. GPU runtime only; no downloads."""
import argparse, csv, json, os, sys, time, traceback, random, math
from pathlib import Path
import numpy as np
import torch
import soundfile as sf
import torch.nn.functional as F

SCALES={'crest_db':3.,'centroid_hz':500.,'bandwidth95_hz':2000.,'flatness':.05}

def descriptors(y):
    # Fixed new descriptor estimator. Raw amplitude is retained separately.
    y=np.asarray(y,dtype=np.float64)
    rms=float(np.sqrt(np.mean(y*y))); peak=float(np.max(np.abs(y)))
    gain=min(.1/max(rms,1e-30),.99/max(peak,1e-30))
    x=y*gain
    frames=np.lib.stride_tricks.sliding_window_view(y,2048)[::512]
    active=np.sqrt(np.mean(frames**2,axis=1))>=10**(-50/20)
    out=dict(rms_dbfs=20*math.log10(max(rms,1e-30)),peak_abs=peak,normalization_gain=gain,active_frame_fraction=float(active.mean()),crest_db=20*math.log10(max(peak,1e-30)/max(rms,1e-30)),centroid_hz=None,bandwidth95_hz=None,flatness=None)
    if not active.any():return out
    fr=frames[active]*gain; fr=fr-fr.mean(1,keepdims=True)
    p=abs(np.fft.rfft(fr*np.hanning(2048),axis=1))**2
    p[:,0]=0.;p[:,1:-1]*=2
    total=p.sum(1); ok=total>1e-24
    if not ok.any():return out
    p=p[ok]; norm=p/p.sum(1,keepdims=True); f=np.fft.rfftfreq(2048,1/32000)
    cent=norm@f; cdf=np.cumsum(norm,axis=1)
    hi=f[np.argmax(cdf>=.975,axis=1)];lo=f[np.argmax(cdf>=.025,axis=1)]
    pn=norm[:,1:];flat=np.exp(np.log(np.maximum(pn,1e-12)).mean(1))/pn.mean(1)
    out.update(centroid_hz=float(np.median(cent)),bandwidth95_hz=float(np.median(hi-lo)),flatness=float(np.median(flat)))
    return out

def load_audio(p):
    y,sr=sf.read(p,dtype='float32');g.require(sr==32000 and y.shape==(256000,) and np.isfinite(y).all(),'Invalid WAV');return y

def same_baseline(y,codes,base):
    ref=load_audio(base/'raw.wav')
    with np.load(base/'generated_tokens.npz',allow_pickle=False) as z: old=z['0_undelayed_codec_ids']
    return {'wav_samples_equal':bool(np.array_equal(ref,y)),'tokens_equal':bool(np.array_equal(old,codes)),'max_abs_sample_diff':float(np.max(np.abs(ref.astype(float)-y)))}

def run_one(model,processor,weights,features,block,case,vector,scale,out,base):
    if g.completed(out): print('Reuse',out.name,flush=True);return
    out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic(); layer=case['layer'];dose=case['dose']; direction=case['direction'];
    v=g.unit(vector);delta=v*(scale*dose);handles=[];pre_x=[];post_x=[];pos=[];ctx={};counter=[0]
    def hook(m,args,o):
        x=g.get_res(o);g.require(tuple(x.shape)==(2,1,1024),'Unexpected cached CFG residual shape')
        p=counter[0];counter[0]+=1
        if 4<=p<400:
            y=x+delta.view(1,1,-1);pre_x.append(x.detach().clone());post_x.append(y.detach().clone());pos.append(p)
            return (y,*o[1:]) if isinstance(o,tuple) else y
        return o
    def prehook(m,args,kwargs):
        if ctx:return
        h=kwargs.get('encoder_hidden_states');g.require(h is not None and h.ndim==3 and h.shape[0]==2 and bool(h[0].abs().max()>0) and bool(h[1].abs().max()==0),'CFG order not verified')
        ctx['branch_order']=['conditional','unconditional']
    batch=processor(text=[block['prompt']],padding=True,return_tensors='pt').to('cuda:0')
    ref=g.read(base/'receipt.json');g.require({k:x.cpu().tolist() for k,x in batch.items()}==ref['processor_output'],'Prompt token mismatch')
    try:
        handles.append(model.decoder.model.decoder.layers[layer-1].register_forward_hook(hook))
        handles.append(model.decoder.register_forward_pre_hook(prehook,with_kwargs=True))
        g.seed_all(block['seed']);y,codes=g.capture(model,batch,block['settings'],out)
    finally:
        for h in handles:h.remove()
    g.require(counter[0]==403 and pos==list(range(4,400)) and bool(ctx),'Wrong intervention step count')
    x=torch.cat(pre_x,dim=1);xp=torch.cat(post_x,dim=1)
    g.require(x.shape==xp.shape==(2,396,1024) and bool(torch.isfinite(xp).all()),'Invalid intervention residuals')
    rows=[];cross={};normrows=[]
    for i,branch in enumerate(ctx['branch_order']):
        w=weights[layer];p=g.pre(x[i],w);a=g.select(p);p2=g.pre(xp[i],w);a2=g.select(p2)
        rr,ms,ma=g.feature_change(p,a,p2,a2,features)
        rows.extend(dict(branch=branch,**r) for r in rr);cross[branch+'_mean_signed']=ms.cpu().numpy();cross[branch+'_mean_abs']=ma.cpu().numpy()
        nr=(xp[i]-x[i]).norm(dim=-1);rel=nr/x[i].norm(dim=-1).clamp_min(1e-12)
        normrows.append(dict(branch=branch,mean_actual_delta_norm=float(nr.mean()),median_actual_relative_norm=float(rel.median()),p95_actual_relative_norm=float(torch.quantile(rel,.95))))
        g.require(float((nr-abs(scale*dose)).abs().max())<2e-5,'Intervention norm mismatch')
        if dose==0:g.require(torch.equal(x[i],xp[i]) and torch.equal(a,a2),'Zero dose changed residual/SAE')
    g.csvwrite(out/'activation_effects.csv',rows);np.savez_compressed(out/'latent_effects.npz',**cross)
    comparison=same_baseline(y,codes,base)
    if dose==0:g.require(comparison['wav_samples_equal'] and comparison['tokens_equal'],'Zero-dose generation does not reproduce Gate 0')
    bdesc=descriptors(load_audio(base/'raw.wav'));desc=descriptors(y)
    changes={k:None if desc[k] is None or bdesc[k] is None else desc[k]-bdesc[k] for k in ['rms_dbfs',*SCALES]}
    quality=g.metrics(y)
    g.write(out/'receipt.json',dict(block=block['id'],seed=block['seed'],prompt=block['prompt'],case=case,quality=quality,token_stats=g.d.token_stats(codes,out.name),settings=block['settings'],calibration_norm=scale,delta_l2=abs(scale*dose),direction_sha256=g.arrhash(v.cpu().numpy()),hook_calls=counter[0],modified_positions=pos,branch_order=ctx['branch_order'],norms=normrows,baseline_comparison=comparison,baseline_descriptors=bdesc,descriptors=desc,descriptor_delta=changes,elapsed_seconds=time.monotonic()-start))
    g.finish(out);print(out.name,quality['screen'],round(time.monotonic()-start,1),'s',flush=True)

def main(args):
    global g
    sys.path[:0]=[str(args.gate),str(args.inputs),str(args.steering)]
    import worker as g
    import diagnostic as d
    import steering as steer
    from transformers import AutoProcessor, MusicgenForConditionalGeneration
    g.d=d
    plan=g.read(args.root/'plan.json'); block=next(b for b in plan['blocks'] if b['id']==args.block)
    env=d.cuda_preflight(torch);d.spectral_self_test();prior=g.read(args.prior/'results/provenance.json');snap=Path(prior['snapshot_path']);hashes=d.check_snapshot(snap,prior['pinned_hub_metadata']);g.require(hashes==prior['snapshot_files_sha256']==plan['model_hashes'],'Checkpoint mismatch')
    weights,_=g.load_weights(args.steering);weights={l:{k:v.to('cuda:0') for k,v in w.items()} for l,w in weights.items()}
    model=MusicgenForConditionalGeneration.from_pretrained(str(snap),local_files_only=True,use_safetensors=True,torch_dtype=torch.float32,attn_implementation='eager').eval().to('cuda:0');model.requires_grad_(False);processor=AutoProcessor.from_pretrained(str(snap),local_files_only=True);d.loading_checks(model);g.require(model.generation_config.to_dict()==prior['loaded_generation_config'],'Model configuration mismatch');mapping=steer.verify_mapping(model)
    out=args.root/'blocks'/args.block;out.mkdir(parents=True,exist_ok=True);g.write(out/'environment.json',dict(environment=env,hook_mapping=mapping,model_hashes=hashes,plan_hash=g.sha(args.root/'plan.json')))
    with np.load(args.gate/'analysis/random_directions.npz',allow_pickle=False) as z: randoms={l:torch.from_numpy(z[f'l{l}'].copy()).to('cuda:0') for l in (6,22)}
    base=args.gate/'captures'/args.block
    # Verify a full-length zero intervention per layer at first block; before any nonzero generation.
    if args.block==plan['blocks'][0]['id']:
        for l in (6,22):
            c=next(c for c in plan['cases'] if c['layer']==l and c['kind']=='purposive');v=weights[l]['W_dec'][c['id']];fs=[f for f in plan['features'] if f['layer']==l]
            zero=dict(c,dose=0.,direction=f'zero_l{l}',kind='mechanical_zero');run_one(model,processor,weights,fs,block,zero,v,plan['calibration_norm'][str(l)],out/f'zero_l{l}',base)
    for case in plan['cases']:
        l=case['layer'];fs=[f for f in plan['features'] if f['layer']==l]
        v=randoms[l][case['random_index']] if case['kind']=='random_residual' else weights[l]['W_dec'][case['id']]
        run_one(model,processor,weights,fs,block,case,v,plan['calibration_norm'][str(l)],out/case['direction'],base)
    g.write(out/'block_complete.json',dict(block=args.block,plan_sha256=g.sha(args.root/'plan.json'),cases=[c['direction'] for c in plan['cases']]))

if __name__=='__main__':
    p=argparse.ArgumentParser();
    for n in ('root','gate','inputs','steering','prior'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--block',required=True);args=p.parse_args()
    with torch.inference_mode():main(args)
