#!/usr/bin/env python3
"""Read-only ZIP-backed L22 analysis. No training or activation-corpus downloads.
Methods adapted from canonical L6 Steps 1–8A; provenance records exact sources.
"""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/l22-mpl')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse,csv,gzip,hashlib,io,json,platform,zipfile,sys,gc
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr,rankdata
from scipy import sparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--reference',type=Path,required=True);ap.add_argument('--archive',type=Path,required=True);ap.add_argument('--l6-cache',type=Path,required=True);ap.add_argument('--audio-root',type=Path,required=True);args=ap.parse_args()
O=args.output;O.mkdir(parents=True,exist_ok=False)
assert not (O/'summary.json').exists(),'Refuse to overwrite a completed run'
Z=zipfile.ZipFile(args.archive);PREFIX='l22-runs/8595f80382f94bbbaaf09b0a3a598038/';CP=PREFIX+'cache/'
N,P,F,K,D=2504,1497,4096,32,1024;V=N*P
steps=['01_cache_validation','02_temporal_analysis','03_track_genre_analysis','04_artist_aware_genre_analysis','05_feature_coactivation','06_pretopk_competition','07_reconstruction_analysis','08a_blind_listening']
for s in steps:(O/s).mkdir(exist_ok=True)
def clean(x):
 if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [clean(v) for v in x]
 if isinstance(x,np.ndarray):return clean(x.tolist())
 if isinstance(x,np.generic):return clean(x.item())
 if isinstance(x,float) and not np.isfinite(x):return None
 return x
def js(path,x):path.write_text(json.dumps(clean(x),indent=2)+'\n')
def table(step,name,rows):
 path=O/steps[step-1]/name
 opener=gzip.open if name.endswith('.gz') else open
 with opener(path,'wt',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def arr(name):
 with Z.open(CP+name+'.npy') as f:a=np.load(f,allow_pickle=False)
 assert np.isfinite(a).all(),name
 a.flags.writeable=False;return a
def readcsv(b):return list(csv.DictReader(io.StringIO(b.decode())))
def fig(step,name,f):
 f.tight_layout()
 for ext in ['png','pdf','svg']:f.savefig(O/steps[step-1]/(name+'.'+ext),dpi=180,bbox_inches='tight')
 plt.close(f)
def describe(a):return dict(mean=float(np.mean(a)),std=float(np.std(a)),min=float(np.min(a)),max=float(np.max(a)),**{f'q{q:g}':float(np.quantile(a,q/100)) for q in [1,5,25,50,75,95,99]})
def rho(a,b):return float(spearmanr(a,b).statistic)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.hashsalt':'l22-v2'})
BLUE,TEAL,ORANGE,GRAY='#245a8d','#168c8c','#d9822b','#737373'
summary={};checks={}
print('Checking every cache manifest member',flush=True)
manifest=json.loads(Z.read(CP+'SHA256.json'))
for name,h in manifest.items():
 with Z.open(CP+name) as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
 assert actual==h,name
checks['manifest_members_verified']=len(manifest)
final=json.loads(Z.read(PREFIX+'FINAL_SUMMARY.json'));run=json.loads(Z.read(CP+'run.json'))
assert hashlib.sha256(Z.read(CP+'SHA256.json')).hexdigest()==final['cache_manifest_sha256']
assert hashlib.sha256(Z.read(CP+'provenance/weights.pt')).hexdigest()==final['weight_sha256']
assert run['status']=='complete' and run['split']=='validation' and not run['test_accessed']
assert [run['sae'][k] for k in ['layer','d_in','d_sae','top_k']]==[22,D,F,K]
meta=readcsv(Z.read(CP+'track_metadata.csv'));pos=readcsv(Z.read(CP+'position_metadata.csv'))
assert len(meta)==N and len({m['track_id'] for m in meta})==N
assert all(int(m['row'])==i and m['group'].startswith('validation/') for i,m in enumerate(meta))
times=np.array([float(r['earliest_codebook_frame_seconds']) for r in pos]);assert np.allclose(times,(np.arange(P)+3)/50,atol=1e-12,rtol=0)
assert all(int(r['decoder_token_index'])==i+4 for i,r in enumerate(pos))
genres=np.array([m['genre_top'] for m in meta]);artists=np.array([m['artist_id'] for m in meta]);gn=sorted(set(genres))
# Compare directly readable L6 metadata; never force offloaded large arrays.
l6cache=args.l6_cache
p=l6cache/'track_metadata.csv'
try:
 if getattr(p.stat(),'st_flags',0)&0x40000000:raise OSError('L6 track metadata offloaded')
 l6meta=readcsv(p.read_bytes());checks['l6_identical_ordered_metadata']=meta==l6meta;assert meta==l6meta
except OSError as e:checks['l6_metadata_comparison_unavailable']=str(e)
c=arr('track_feature_count');s=arr('track_feature_sum');pc=arr('position_feature_count');ps=arr('position_feature_sum');pre=arr('track_feature_preact_positive_count');pp=arr('position_feature_preact_positive_count')
assert c.shape==(N,F) and pc.shape==(P,F)
tot=c.sum(0,dtype=np.int64);obs=np.flatnonzero(tot);M=len(obs)
assert tot.sum()==V*K and M==432 and np.array_equal(tot,pc.sum(0))
pretotal=pre.sum(0,dtype=np.int64);assert np.array_equal(pretotal,pp.sum(0)) and np.all(c<=pre)
ids=arr('sparse_feature_ids');vals=arr('sparse_feature_values');cut=arr('topk_cutoff')
assert ids.shape==vals.shape==(N,P,K)
repc=np.zeros((P,F),np.uint32);reps=np.zeros((P,F),np.float64)
co=np.zeros((M,M),np.int64);mapping=np.full(F,-1,np.int32);mapping[obs]=np.arange(M)
print('Recomputing sparse QC and pair intersections over every position',flush=True)
for i in range(N):
 z=ids[i].astype(np.int32);v=vals[i]
 assert (z<F).all() and (v>0).all() and (np.diff(np.sort(z,axis=1),axis=1)>0).all()
 assert np.array_equal(np.bincount(z.ravel(),minlength=F),c[i])
 assert np.allclose(np.bincount(z.ravel(),weights=v.ravel(),minlength=F),s[i],rtol=2e-6,atol=1e-7)
 assert np.array_equal(v.min(1),cut[i])
 np.add.at(repc,(np.arange(P)[:,None],z),1);np.add.at(reps,(np.arange(P)[:,None],z),v)
 b=sparse.csr_matrix((np.ones(P*K,np.int32),(np.repeat(np.arange(P),K),mapping[z].ravel())),shape=(P,M))
 co+=(b.T@b).toarray()
 if i%500==0:print('Verified tracks',i,flush=True)
assert np.array_equal(repc,pc) and np.allclose(reps,ps,rtol=3e-6,atol=1e-7)
assert np.array_equal(np.diag(co),tot[obs]);np.fill_diagonal(co,0)
assert np.array_equal(co.sum(1),tot[obs]*(K-1)) and co.sum()==V*K*(K-1)
checks.update(sparse_unique_positive=True,track_counts_exact=True,position_counts_exact=True,selected_sum_tolerance=3e-6,pair_marginals_exact=True,cutoff_exact=True)
del repc,reps
mean=np.divide(s.sum(0,dtype=float),tot,out=np.full(F,np.nan),where=tot>0)
summary['usage']=dict(tracks=N,artists=len(set(artists)),positions=P,vectors=V,selected_events=int(tot.sum()),observed_features=M,inactive_features=F-M,frequency_strength_spearman=rho(tot[obs],mean[obs]))
features=[dict(feature_id=f,selected_events=int(tot[f]),track_prevalence=float((c[:,f]>0).mean()),firing_rate=tot[f]/V,mean_positive_selected_activation=mean[f],positive_events=int(pretotal[f])) for f in range(F)]
table(1,'feature_summary.csv',features)
f,ax=plt.subplots(1,2,figsize=(10,4));ax[0].plot(np.arange(1,M+1),np.sort(tot[obs])[::-1]/V,color=BLUE);ax[0].set(yscale='log',xlabel='Feature frequency rank',ylabel='Per-position firing rate',title=f'L22: {M}/4096 features selected');ax[1].scatter(tot[obs]/V,mean[obs],s=10,color=TEAL,alpha=.7);ax[1].set(xscale='log',xlabel='Per-position firing rate',ylabel='Mean positive selected coefficient',title=f"Spearman ρ = {summary['usage']['frequency_strength_spearman']:.3f}");fig(1,'dictionary_usage',f)
print('Temporal profiles',flush=True)
windows={f'{side}_{w:g}s':(times<w if side=='first' else times>=30-w) for w in [.5,1,2] for side in ['first','last']}
for w in [.5,1,2]:windows[f'boundary_{w:g}s']=windows[f'first_{w:g}s']|windows[f'last_{w:g}s']
prob=np.divide(pc,tot[None,:],out=np.zeros((P,F)),where=tot[None,:]>0)
ent=-np.sum(np.where(prob>0,prob*np.log(np.maximum(prob,1e-300)),0),axis=0)/np.log(P)
temporal=[]
for f in range(F):
 r=dict(feature_id=f,selected_events=int(tot[f]),observed=bool(tot[f]),normalized_entropy=ent[f] if tot[f] else np.nan,peak_position=int(pc[:,f].argmax()) if tot[f] else -1)
 for name,mask in windows.items():r[name+'_fraction']=float(pc[mask,f].sum()/tot[f]) if tot[f] else np.nan
 temporal.append(r)
table(2,'temporal_feature_metrics.csv',temporal)
valid=[r for r in temporal if r['selected_events']>=1000]
boundary=[]
for key in ['first_1s_fraction','last_1s_fraction']:
 for r in sorted(valid,key=lambda r:-r[key])[:3]:
  if r['feature_id'] not in boundary:boundary.append(r['feature_id'])
summary['temporal_candidates']=[temporal[f] for f in boundary]
f,axs=plt.subplots(2,3,figsize=(12,6),sharex=True)
for ax,feature in zip(axs.flat,boundary):
 ax.plot(times,pc[:,feature]/N,color=BLUE,label='Selected');ax.plot(times,pp[:,feature]/N,color=ORANGE,alpha=.7,label='Positive before TopK');ax.set(title=f'Feature {feature}',xlabel='Seconds',ylabel='Fraction of tracks')
axs.flat[0].legend(fontsize=7);fig(2,'selected_vs_positive_profiles',f)
np.savez_compressed(O/steps[1]/'all_feature_position_profiles.npz',selected_count=pc,positive_count=pp,times=times)
del prob
print('Genre and artist controls',flush=True)
rates=c.astype(float)/P;genre_rows=[];artist_rows=[];support=[];bootrows=[];loorows=[]
for gi,g in enumerate(gn):
 mask=genres==g;ain=sorted(set(artists[mask]));aout=sorted(set(artists[~mask])-set(ain));ii=[np.flatnonzero(mask&(artists==a)) for a in ain];oi=[np.flatnonzero((~mask)&(artists==a)) for a in aout]
 vi=np.stack([rates[ix].mean(0) for ix in ii]);vo=np.stack([rates[ix].mean(0) for ix in oi]);td=rates[mask].mean(0)-rates[~mask].mean(0);ad=vi.mean(0)-vo.mean(0)
 supported=mask.sum()>=50 and len(ain)>=5
 support.append(dict(genre=g,tracks=int(mask.sum()),artists=len(ain),largest_artist_tracks=max(map(len,ii)),outside_disjoint_artists=len(aout),excluded_outside_tracks=int(((~mask)&np.isin(artists,ain)).sum()),supported=bool(supported)))
 for feature in range(F):
  positive_in=c[mask,feature]>0;positive_out=c[~mask,feature]>0
  genre_rows.append(dict(feature_id=feature,genre=g,n_in=int(mask.sum()),n_out=int((~mask).sum()),mean_rate_in=rates[mask,feature].mean(),mean_rate_out=rates[~mask,feature].mean(),difference=td[feature],presence_in=positive_in.mean(),presence_out=positive_out.mean(),conditional_activation_in=float((s[mask,feature][positive_in]/c[mask,feature][positive_in]).mean()) if positive_in.any() else np.nan,conditional_activation_out=float((s[~mask,feature][positive_out]/c[~mask,feature][positive_out]).mean()) if positive_out.any() else np.nan,supported=bool(mask.sum()>=50 and tot[feature]>=1000)))
 fs=np.flatnonzero(tot>=1000) if supported else np.array([],int)
 if len(fs):
  rng=np.random.default_rng(np.random.SeedSequence([42,gi]));wi=rng.multinomial(len(ain),np.full(len(ain),1/len(ain)),size=5000)/len(ain);wo=rng.multinomial(len(aout),np.full(len(aout),1/len(aout)),size=5000)/len(aout)
  diffs=wi@vi[:,fs]-wo@vo[:,fs];q=np.quantile(diffs,[.025,.975],axis=0)
  for j,feature in enumerate(fs):
   loo=(vi[:,feature].sum()-vi[:,feature])/(len(ain)-1)-vo[:,feature].mean();stable=np.all(loo*ad[feature]>0);ret=abs(ad[feature]/td[feature]) if td[feature] else np.nan
   robust=bool(ad[feature]*td[feature]>0 and q[0,j]*q[1,j]>0 and stable and ret>=.75)
   r=dict(feature_id=int(feature),genre=g,tracks=int(mask.sum()),artists=len(ain),track_difference=td[feature],artist_difference=ad[feature],ci_lower=q[0,j],ci_upper=q[1,j],loao_min=loo.min(),loao_max=loo.max(),retained_effect_fraction=ret,robust=robust,classical_caution=g=='Classical')
   artist_rows.append(r);bootrows.append(dict(feature_id=int(feature),genre=g,lower=q[0,j],upper=q[1,j],replicates=5000,seed=42))
   for a,v in zip(ain,loo):loorows.append(dict(feature_id=int(feature),genre=g,omitted_artist=a,difference=v))
 print(g,mask.sum(),len(ain),'artists',flush=True)
table(3,'genre_support.csv',support);table(3,'genre_contrasts_all.csv.gz',genre_rows);table(4,'artist_robustness.csv',artist_rows);table(4,'artist_bootstrap.csv',bootrows);table(4,'leave_one_artist_out.csv.gz',loorows)
ranked=sorted([r for r in artist_rows if r['robust'] and r['genre']!='Classical'],key=lambda r:-abs(r['artist_difference']))
summary['genre_support']=support;summary['top_artist_robust_associations']=ranked[:15]
table(3,'top_track_genre_associations.csv',sorted([r for r in genre_rows if r['supported']],key=lambda r:-abs(r['difference']))[:100]);table(4,'ranked_robust_nonclassical.csv',ranked)
f,ax=plt.subplots(figsize=(9,5));rr=ranked[:12];yy=np.arange(len(rr));a=np.array([r['artist_difference'] for r in rr]);ax.errorbar(a,yy,xerr=[a-np.array([r['ci_lower'] for r in rr]),np.array([r['ci_upper'] for r in rr])-a],fmt='o',color=TEAL,label='Equal artist; 95% bootstrap');ax.scatter([r['track_difference'] for r in rr],yy,color=ORANGE,label='Track weighted');ax.set_yticks(yy,[f"{r['feature_id']} · {r['genre']}" for r in rr]);ax.axvline(0,color=GRAY,lw=.6);ax.invert_yaxis();ax.set(xlabel='Firing-rate difference: genre minus outside',title='L22 exploratory genre associations with artist controls');ax.legend(fontsize=8);fig(4,'artist_robust_associations',f)
del genre_rows,loorows
print('Coactivation summaries',flush=True)
trackrho=np.corrcoef(rankdata(rates[:,obs],axis=0),rowvar=False);pearson=np.corrcoef(rates[:,obs],rowvar=False);i,j=np.triu_indices(M,1);expected=tot[obs[i]].astype(float)*tot[obs[j]]/V;overlap=co[i,j];lift=overlap/expected;pmi=np.log(np.maximum(lift,1e-300));pmi[overlap==0]=-np.inf
pairs=[dict(feature_i=int(obs[a]),feature_j=int(obs[b]),overlap=int(overlap[k]),expected_independent=expected[k],lift=lift[k],pmi_natural_log=pmi[k],track_spearman=trackrho[a,b],track_pearson=pearson[a,b],supported=bool(overlap[k]>=500)) for k,(a,b) in enumerate(zip(i,j))]
table(5,'pairs_all.csv.gz',pairs);table(5,'top_supported_pairs.csv',sorted([r for r in pairs if r['supported']],key=lambda r:-r['lift'])[:100])
summary['coactivation']=dict(total_pairs=len(pairs),supported_pairs=int((overlap>=500).sum()),support_threshold=500,top_lift=sorted([r for r in pairs if r['supported']],key=lambda r:-r['lift'])[:5])
np.savez_compressed(O/steps[4]/'pair_matrices.npz',features=obs,overlap=co,track_spearman=trackrho)
f,ax=plt.subplots(1,2,figsize=(10,4));mat=co/(tot[obs,None].astype(float)*tot[None,obs]/V);mat=np.ma.masked_where((co<500)|np.eye(M,dtype=bool),np.log2(np.maximum(mat,1e-12)));im=ax[0].imshow(mat,vmin=-3,vmax=3,cmap='RdBu_r',aspect='auto');f.colorbar(im,ax=ax[0],label='log₂ overlap lift');ax[0].set(title='Same-position association',xlabel='Observed features in ID order',ylabel='Observed features in ID order');mask=overlap>=500;ax[1].scatter(np.log2(lift[mask]),trackrho[i[mask],j[mask]],s=2,alpha=.15,color=BLUE);ax[1].set(xlabel='log₂ same-position lift',ylabel='Across-track Spearman ρ',title='Two distinct association levels');fig(5,'coactivation_levels',f)
print('Exact cached pre-TopK competition',flush=True)
pcnt=arr('positive_preactivation_count');assert pcnt.shape==(N,P) and pcnt.sum()==pretotal.sum();assert (pcnt>=32).all()
survival=np.divide(tot,pretotal,out=np.full(F,np.nan),where=pretotal>0)
summary['competition']=dict(never_positive=int((pretotal==0).sum()),positive_never_selected=int(((pretotal>0)&(tot==0)).sum()),selected=M,positive_candidate_count=describe(pcnt),cutoff=describe(cut),median_survival_selected=float(np.median(survival[obs])),median_survival_all_positive=float(np.median(survival[pretotal>0])),pooled_event_survival=float(tot.sum()/pretotal.sum()),total_positive_events=int(pretotal.sum()))
table(6,'feature_status.csv',[dict(feature_id=f,positive_events=int(pretotal[f]),selected_events=int(tot[f]),positive_event_survival=survival[f],status='selected' if tot[f] else 'positive_never_selected' if pretotal[f] else 'never_positive') for f in range(F)])
bins=np.bincount(pcnt.ravel());table(6,'positive_candidate_distribution.csv',[dict(positive_candidates=i,positions=int(x)) for i,x in enumerate(bins) if x])
f,ax=plt.subplots(1,3,figsize=(12,3.8));ax[0].bar(['Never\npositive','Positive,\nnot selected','Selected'],[summary['competition'][x] for x in ['never_positive','positive_never_selected','selected']],color=[GRAY,ORANGE,BLUE]);ax[0].set(ylabel='Features',title='L22 dictionary partition');ax[1].hist(survival[obs],bins=np.linspace(0,1,11),color=TEAL);ax[1].set(xlabel='Positive-event survival',ylabel=f'Selected features (n={M})');ax[2].hist(pcnt.ravel(),bins=50,color=BLUE);ax[2].axvline(32,color=ORANGE,label='32 slots');ax[2].set(xlabel='Positive candidates per position',ylabel='Positions');ax[2].legend();fig(6,'competition',f)
print('Full validation reconstruction',flush=True)
x2=arr('input_squared_norm').astype(float);h2=arr('reconstruction_squared_norm').astype(float);e2=arr('residual_squared_norm').astype(float);dot=arr('input_reconstruction_dot').astype(float)
rel=np.abs(e2-(x2+h2-2*dot))/e2;assert rel.max()<1e-4
mu=arr('track_input_mean').astype(float);var=arr('track_input_variance');tss=P*(var.sum(dtype=float)+np.square(mu-mu.mean(0)).sum());cos=dot/np.sqrt(x2*h2);mse=e2/D;nre=e2/x2
metrics=dict(coordinate_mse=float(mse.mean()),centered_r2=float(1-e2.sum()/tss),uncentered_energy_preservation=float(1-e2.sum()/x2.sum()),reconstruction_input_energy_ratio=float(h2.sum()/x2.sum()),mean_cosine=float(cos.mean()),mean_position_relative_error=float(nre.mean()),mean_input_coordinate_energy=float(x2.mean()/D),mean_centered_coordinate_variance=float(tss/(V*D)),identity_max_relative_error=float(rel.max()),cutoff_error_spearman=rho(cut.ravel(),mse.ravel()),positive_count_error_spearman=rho(pcnt.ravel(),mse.ravel()))
assert np.isclose(metrics['coordinate_mse'],final['validation']['coordinate_mse'],rtol=1e-12)
summary['reconstruction']=metrics;summary['error_distribution']=describe(mse);summary['cosine_distribution']=describe(cos)
ordered=np.sort(e2.ravel())[::-1];summary['error_concentration']={str(q):float(ordered[:int(np.ceil(V*q))].sum()/ordered.sum()) for q in [.001,.01,.05,.1]}
table(7,'track_reconstruction.csv',[dict(**meta[t],mse=float(mse[t].mean()),cosine=float(cos[t].mean()),mean_relative_error=float(nre[t].mean()),mean_cutoff=float(cut[t].mean())) for t in range(N)])
table(7,'position_reconstruction.csv',[dict(position=p,seconds=times[p],mse=mse[:,p].mean(),cosine=cos[:,p].mean(),cutoff=cut[:,p].mean(),positive_candidates=pcnt[:,p].mean()) for p in range(P)])
edges=np.unique(np.quantile(cut,np.linspace(0,1,21)));bid=np.digitize(cut,edges[1:-1],right=True);br=[]
for b in range(len(edges)-1):
 mask=bid==b;br.append(dict(bin=b+1,lower=edges[b],upper=edges[b+1],positions=int(mask.sum()),mean_mse=mse[mask].mean(),mean_nre=nre[mask].mean()))
table(7,'cutoff_error_twenty_quantile_bins.csv',br)
f,ax=plt.subplots(1,3,figsize=(12,3.7));ax[0].hist(mse.ravel(),bins=100,color=BLUE);ax[0].set(xlabel='Coordinate MSE',ylabel='Positions',yscale='log',title='Full-validation error distribution');ax[1].plot(times,mse.mean(0),color=TEAL);ax[1].set(xlabel='Seconds',ylabel='Mean coordinate MSE');ax[2].plot([(r['lower']+r['upper'])/2 for r in br],[r['mean_nre'] for r in br],'o-',color=ORANGE);ax[2].set(xlabel='TopK cutoff (20 quantile bins)',ylabel='Mean relative squared error');fig(7,'reconstruction',f)
# Encoder recheck on cached identical raw vectors, all 32 sampled positions per track.
print('Frozen encoder verification on raw sample (80,128 vectors)',flush=True)
import torch
torch.set_num_threads(2)
w=torch.load(io.BytesIO(Z.read(CP+'provenance/weights.pt')),map_location='cpu',weights_only=True)
print('Weight keys',list(w),flush=True)
raw=arr('raw_activation_sample');samplepos=arr('raw_sample_positions');maxerr=0.;mismatches=0;near_ties=0
with torch.no_grad():
 for start in range(0,N,8):
  x=torch.from_numpy(raw[start:start+8].copy());preact=(x-w['b_dec'])@w['W_enc']+w['b_enc'];v,z=preact.topk(K,dim=-1);v=v.relu();cached=ids[start:start+8][:,samplepos,:];cachedv=vals[start:start+8][:,samplepos,:]
  mismatches+=int(np.any(np.sort(z.numpy(),axis=-1)!=np.sort(cached,axis=-1),axis=-1).sum());maxerr=max(maxerr,float(np.max(np.abs(np.sort(v.numpy(),axis=-1)-np.sort(cachedv,axis=-1)))))
checks['encoder_sample']=dict(vectors=N*len(samplepos),selected_set_mismatch_positions=mismatches,max_sorted_coefficient_abs_error=maxerr,backend='CPU torch '+torch.__version__,note='CPU/GPU floating-point and near-tie differences may occur; full-cache hashes are authoritative')
del raw,w
print('Preparing interpretation candidates and audio inventory',flush=True)
candidates=[]
for feature in boundary[:3]+[r['feature_id'] for r in ranked]:
 if feature not in candidates:candidates.append(feature)
 if len(candidates)==8:break
candrows=[]
for rank,f in enumerate(candidates,1):
 assoc=next((r for r in ranked if r['feature_id']==f),None)
 candrows.append(dict(rank=rank,feature_id=f,reason='temporal localization' if f in boundary[:3] else 'artist-robust genre association',genre=assoc['genre'] if assoc else '',artist_difference=assoc['artist_difference'] if assoc else np.nan,first_1s_fraction=temporal[f]['first_1s_fraction'],last_1s_fraction=temporal[f]['last_1s_fraction'],selected_events=int(tot[f]),musical_label_validated=False))
table(8,'candidate_ranking.csv',candrows);summary['candidates']=candrows
# Inventory existing source audio without triggering cloud hydration.
audio_root=args.audio_root;audio={p.stem:p for p in audio_root.glob('*.mp3')};available={};audio_rows=[]
for t,m in enumerate(meta):
 p=audio.get(m['track_id']);local=bool(p and not getattr(p.stat(),'st_flags',0)&0x40000000)
 if local:available[t]=p
 audio_rows.append(dict(track_id=m['track_id'],genre=m['genre_top'],source_path=str(p) if p else '',file_present=bool(p),bytes_local=local))
table(8,'audio_inventory.csv',audio_rows)
summary['audio']=dict(validation_paths_present=sum(r['file_present'] for r in audio_rows),validation_bytes_local=len(available),classical_paths_present=sum(r['file_present'] and r['genre']=='Classical' for r in audio_rows),classical_bytes_local=sum(r['bytes_local'] and r['genre']=='Classical' for r in audio_rows))
# Metadata only: reproducible five-second windows, same stride as L6. All validation
# tracks used in discovery => none of these are independent confirmatory holdouts.
starts=list(range(0,1248,25))+[1247];windowrows=[]
for feature in candidates:
 activation=np.where(ids==feature,vals,0).sum(2)
 cs=np.pad(np.cumsum(activation>0,axis=1),((0,0),(1,0)));ss=np.pad(np.cumsum(activation,dtype=float,axis=1),((0,0),(1,0)))
 for t,m in enumerate(meta):
  for p in starts:
   windowrows.append(dict(feature_id=feature,track_row=t,track_id=m['track_id'],artist_id=m['artist_id'],genre=m['genre_top'],start_position=p,start_seconds=float(times[p]),duration_seconds=5,selected_fraction=float((cs[t,p+250]-cs[t,p])/250),mean_activation=float((ss[t,p+250]-ss[t,p])/250),maximum_activation=float(activation[t,p:p+250].max()),audio_local=t in available,split='validation_discovery'))
table(8,'listening_windows_private.csv.gz',windowrows)
# Conservative pairs: distinct artists, same genre, near-identical time, nonoverlap
# globally, high >=90th / low <=10th percentile of available windows per feature.
rng=np.random.default_rng(42);key=[];blind=[];reserved=set();pairid=0
for feature in candidates:
 rows=[r for r in windowrows if r['feature_id']==feature and r['audio_local']];count=0
 if not rows:continue
 lo,hi=np.quantile([r['selected_fraction'] for r in rows],[.1,.9]);strong=sorted([r for r in rows if r['selected_fraction']>=hi],key=lambda r:(-r['selected_fraction'],-r['mean_activation'],-r['maximum_activation'],r['track_id'],r['start_position']))
 for a in strong:
  if a['track_id'] in reserved:continue
  weak=[b for b in rows if b['selected_fraction']<=lo and b['selected_fraction']<a['selected_fraction'] and b['genre']==a['genre'] and b['artist_id']!=a['artist_id'] and abs(b['start_position']-a['start_position'])<=25 and b['track_id'] not in reserved]
  if not weak:continue
  b=min(weak,key=lambda b:(abs(b['start_position']-a['start_position']),b['selected_fraction'],b['mean_activation'],b['track_id']));pairid+=1;count+=1
  ordered=[a,b] if rng.integers(2)==0 else [b,a]
  for label,row in zip(['A','B'],ordered):
   clip=f'pair_{pairid:03d}_{label}.wav';key.append(dict(pair_id=pairid,side=label,clip=clip,strength='high' if row is a else 'low',**row,source_path=str(available[row['track_row']])));blind.append(dict(pair_id=pairid,side=label,clip='clips/'+clip))
  reserved.update([a['track_id'],b['track_id']])
  if count==6:break
if key:table(8,'pair_key_private.csv',key);table(8,'listening_manifest_blinded.csv',blind)
summary['audio']['metadata_pairs']=pairid;summary['audio']['clips_rendered']=0
# All feature IDs private; listener-facing file contains only arbitrary IDs.
js(O/'summary.json',summary);js(O/steps[0]/'verification.json',dict(all_checks_passed=True,checks=checks))
js(O/'provenance.json',dict(archive=str(args.archive),archive_sha256='fb5a6b561766d64f285bb094d6950a5bda6e931591ff8a158a8310836d5d3ce4',manifest_sha256=final['cache_manifest_sha256'],weights_sha256=final['weight_sha256'],checkpoint=final['checkpoint']['generation'],hook='decoder.layers.21 output / hook_layers.21',normalization='none; raw-recovery',reference=str(args.reference),reference_script_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.reference/'analysis/layer6_v2').glob('*.py')},python=platform.python_version(),numpy=np.__version__,matplotlib=matplotlib.__version__,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),command=sys.argv))
print(json.dumps(clean(summary),indent=2),flush=True)
