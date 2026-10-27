#!/usr/bin/env python3
"""Step 6 only: exact cache summaries, no dense scores or ranks inferred.
Run from any directory with NumPy and Matplotlib. --output permits verification.
Input allowlist is validation-only. All arrays are memory-mapped read-only.
"""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/capstone-step6-mpl')
import argparse, csv, hashlib, json, platform
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
ROOT=Path(__file__).resolve().parents[2]
CACHE=ROOT/'data/validation-cache/l6-4x-k32-definitive-validation-cache'
PRIOR=[ROOT/'outputs/layer6_v2'/s for s in ['01_cache_validation','02_temporal_analysis','03_track_genre_analysis','04_artist_aware_genre_analysis','05_feature_coactivation']]
N,T,F,K=2504,1497,4096,32
P=N*T
BOUNDARY=[467,2794,684,1715,3998,2051,2334]
NAMED=BOUNDARY+[3411,2646,3370,1858,4086,3563,442,1751]
BLUE,TEAL,ORANGE,GRAY='#245a8d','#168c8c','#d9822b','#737373'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.hashsalt':'capstone-step6'})
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def snapshot(): return {str(p.relative_to(ROOT)):sha(p) for d in PRIOR for p in sorted(d.rglob('*')) if p.is_file()}
def read(p):
 with open(p,newline='') as f: return list(csv.DictReader(f))
def write(out,name,rows):
 rows=list(rows)
 with open(out/name,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def rank(x):
 order=np.argsort(x,kind='stable'); v=x[order]; start=np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1]; end=np.r_[start[1:],len(v)]
 r=np.empty(len(x),float); r[order]=np.repeat((start+end-1)/2+1,end-start); return r
def rho(x,y): return float(np.corrcoef(rank(np.asarray(x).ravel()),rank(np.asarray(y).ravel()))[0,1])
def stats(x):
 x=np.asarray(x).ravel(); q=np.quantile(x,[0,.01,.05,.25,.5,.75,.95,.99,1])
 return dict(zip(['min','p01','p05','p25','median','p75','p95','p99','max'],map(float,q)),mean=float(np.mean(x,dtype=np.float64)))
def md(rows,cols):
 lines=['| '+' | '.join(cols)+' |','|'+'|'.join(['---']*len(cols))+'|']
 for row in rows:
  lines.append('| '+' | '.join(str(row[c]) for c in cols)+' |')
 return '\n'.join(lines)
def savefig(out,fig,name):
 fig.tight_layout()
 for ext in ['png','pdf','svg']:
  meta={'Date':None} if ext=='svg' else ({'CreationDate':None,'ModDate':None} if ext=='pdf' else {})
  fig.savefig(out/f'{name}.{ext}',dpi=180,bbox_inches='tight',metadata=meta)
 plt.close(fig)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=ROOT/'outputs/layer6_v2/06_pretopk_competition');args=ap.parse_args();out=args.output.resolve()
 assert not any(out==d or out.is_relative_to(d) for d in [CACHE,*PRIOR])
 print('Stage A: read-only input validation and prior-output snapshot',flush=True)
 before=snapshot()
 assert json.loads((PRIOR[0]/'verification.json').read_text())['all_checks_passed']
 for d in PRIOR[3:]: assert json.loads((d/'validation.json').read_text())['status']=='PASSED'
 run=json.loads((CACHE/'run.json').read_text());assert run['split']=='validation' and not run['test_accessed']
 assert run['activation_corpus']['tracks']==N and run['activation_corpus']['positions_per_track']==T and run['activation_corpus']['vectors']==P
 meta=read(CACHE/'track_metadata.csv');assert len(meta)==N and [int(r['row']) for r in meta]==list(range(N))
 assert len({r['track_id'] for r in meta})==N and all(r['group'].startswith('validation/') for r in meta)
 shapes={}
 for s in ['position_feature_preact_positive_count','position_feature_preact_positive_sum','position_feature_preact_max']: shapes[s]=(T,F)
 for s in ['track_feature_count','track_feature_preact_positive_count','track_feature_preact_positive_sum','track_feature_preact_max']: shapes[s]=(N,F)
 for s in ['positive_preactivation_count','preactivation_mean','preactivation_std','preactivation_max','topk_cutoff']: shapes[s]=(N,T)
 for s in ['sparse_feature_ids','sparse_feature_values']: shapes[s]=(N,T,K)
 input_paths=[CACHE/(s+'.npy') for s in shapes]+[CACHE/'track_metadata.csv',CACHE/'run.json',CACHE/'provenance/build_definitive_validation_cache.py',CACHE/'feature_summary_recomputed.csv']
 manifest=json.loads((CACHE/'SHA256.json').read_text())
 input_before={str(p.relative_to(CACHE)):sha(p) for p in input_paths}
 assert all(input_before[k]==manifest[k] for k in input_before),'Input manifest mismatch'
 a={s:np.load(CACHE/(s+'.npy'),mmap_mode='r',allow_pickle=False) for s in shapes}
 for s,x in a.items():
  assert x.shape==shapes[s] and not x.flags.writeable,(s,x.shape)
  assert str(x.dtype)==('uint16' if ('count' in s or s=='sparse_feature_ids') else 'float32'),(s,x.dtype)
  for start in range(0,len(x),64): assert np.isfinite(x[start:start+64]).all(),s
 tc=a['track_feature_count'];pc=a['track_feature_preact_positive_count'];ppc=a['position_feature_preact_positive_count']
 ps=a['track_feature_preact_positive_sum'];pps=a['position_feature_preact_positive_sum']
 tm=a['track_feature_preact_max'];pm=a['position_feature_preact_max'];cnt=a['positive_preactivation_count'];cut=a['topk_cutoff']
 selected=tc.sum(0,dtype=np.int64);positive=pc.sum(0,dtype=np.int64)
 base=read(PRIOR[0]/'feature_regression_baseline.csv')
 assert len(base)==F and [int(r['feature_id']) for r in base]==list(range(F))
 assert np.array_equal(selected,[int(r['activation_count']) for r in base])
 assert P==3748488 and int(selected.sum())==119951616 and np.count_nonzero(selected)==362
 assert np.array_equal(positive,ppc.sum(0,dtype=np.int64))
 cached_summary=read(CACHE/'feature_summary_recomputed.csv')
 assert [int(r['feature_id']) for r in cached_summary]==list(range(F))
 assert np.array_equal(positive,[int(r['preactivation_positive_count']) for r in cached_summary])
 assert np.array_equal(pc.sum(1,dtype=np.int64),cnt.sum(1,dtype=np.int64))
 assert np.array_equal(ppc.sum(1,dtype=np.int64),cnt.sum(0,dtype=np.int64))
 assert np.array_equal(tm.max(0),pm.max(0))
 assert (tc<=pc).all() and (pc<=T).all() and (ppc<=N).all() and (cnt>=K).all() and (cnt<=F).all()
 assert (cut>0).all() and cut.size==P and (a['preactivation_std']>=0).all()
 assert np.array_equal(tm>0,pc>0) and np.array_equal(pm>0,ppc>0)
 assert (ps>=0).all() and (pps>=0).all() and np.array_equal(ps>0,pc>0) and np.array_equal(pps>0,ppc>0)
 sums=ps.sum(0,dtype=np.float64); sums_position=pps.sum(0,dtype=np.float64)
 assert np.allclose(sums,sums_position,rtol=3e-6,atol=1e-6)
 selected_sum=np.zeros(F,float)
 for tr in range(N):
  ids=np.asarray(a['sparse_feature_ids'][tr]);vals=np.asarray(a['sparse_feature_values'][tr])
  assert (ids<F).all() and (vals>0).all()
  assert (np.diff(np.sort(ids.astype(np.int32),axis=1),axis=1)>0).all()
  assert np.array_equal(np.bincount(ids.ravel(),minlength=F),tc[tr])
  assert np.array_equal(vals.min(1),cut[tr]) and np.array_equal(vals.max(1),a['preactivation_max'][tr])
  selected_sum+=np.bincount(ids.ravel(),weights=vals.ravel(),minlength=F)
 print('Stage A PASSED. Computing feature and position competition diagnostics.',flush=True)
 out.mkdir(parents=True,exist_ok=True)
 survival=np.divide(selected,positive,out=np.full(F,np.nan),where=positive>0)
 meanpos=np.divide(sums,positive,out=np.full(F,np.nan),where=positive>0)
 maximum=tm.max(0)
 assert np.isfinite(survival[positive>0]).all() and ((survival[positive>0]>=0)&(survival[positive>0]<=1)).all()
 status=np.where(positive==0,'A_never_positive',np.where(selected==0,'B_positive_never_selected','C_selected'))
 observed=selected>0;losers=(positive>0)&~observed
 classes={s:int(np.sum(status==s)) for s in ['A_never_positive','B_positive_never_selected','C_selected']}
 assert sum(classes.values())==F and int(np.sum(~observed))==3734
 rows=[]
 for f in range(F):
  rows.append(dict(feature_id=f,status=status[f],positive_preactivation_count=int(positive[f]),positive_preactivation_fraction=float(positive[f]/P),selected_count=int(selected[f]),selected_fraction=float(selected[f]/P),selection_survival_fraction=float(survival[f]),preactivation_mean=float('nan'),preactivation_std=float('nan'),signed_feature_mean_std_available=False,preactivation_max=float(maximum[f]),mean_positive_preactivation=float(meanpos[f]),mean_rejected_positive_preactivation=float((sums[f]-selected_sum[f])/(positive[f]-selected[f])) if positive[f]>selected[f] else float('nan'),positive_preactivation_sum=float(sums[f]),ever_positive=bool(positive[f]>0),ever_selected=bool(observed[f]),positive_track_count=int(np.count_nonzero(pc[:,f]))))
 write(out,'feature_pretopk_status.csv',rows)
 write(out,'feature_selection_survival.csv',rows)
 losing=[dict(rows[f]) for f in np.flatnonzero(losers)]
 for metric in ['positive_preactivation_count','preactivation_max','mean_positive_preactivation']:
  ordered=sorted(losing,key=lambda r:(-r[metric],r['feature_id']))
  for i,r in enumerate(ordered,1):r['rank_'+metric]=i
 losing.sort(key=lambda r:(-r['positive_preactivation_count'],r['feature_id']))
 write(out,'unselected_positive_features.csv',losing)
 write(out,'unobserved_feature_status.csv',(r for r in rows if not r['ever_selected']))
 # Provable conservative upper bounds, not inferred event scores or near-miss counts.
 # For a band alpha, a near-cutoff event requires max_in_group >= alpha*min_cutoff_in_group.
 # Number in passing groups cannot exceed their exact positive counts; take the tighter axis bound.
 mintrack=cut.min(1).astype(float);minpos=cut.min(0).astype(float)
 bounds=[]
 for f in np.flatnonzero(losers):
  r={'feature_id':int(f),'positive_count':int(positive[f])}
  for alpha,label in [(.99,'1pct'),(.95,'5pct'),(.90,'10pct')]:
   ut=int(pc[:,f][tm[:,f].astype(float)>=alpha*mintrack].sum(dtype=np.int64))
   up=int(ppc[:,f][pm[:,f].astype(float)>=alpha*minpos].sum(dtype=np.int64))
   upper=min(ut,up);r['near_cutoff_'+label+'_count_upper_bound']=upper;r['certified_farther_than_'+label+'_count_lower_bound']=int(positive[f])-upper
  bounds.append(r)
 write(out,'unselected_positive_cutoff_bounds.csv',bounds)
 bound_summary={label:dict(near_count_upper_bound=sum(r['near_cutoff_'+label+'_count_upper_bound'] for r in bounds),far_count_lower_bound=sum(r['certified_farther_than_'+label+'_count_lower_bound'] for r in bounds),features_with_nonzero_near_upper_bound=sum(r['near_cutoff_'+label+'_count_upper_bound']>0 for r in bounds)) for label in ['1pct','5pct','10pct']}
 named=[]
 for f in NAMED:
  r=dict(rows[f]);r['prior_label']='boundary candidate' if f in BOUNDARY else 'genre/candidate'
  freq='frequent positive response (>=10%)' if positive[f]/P>=.1 else 'less frequent positive response (<10%)'
  surv='high survival (>=80%)' if survival[f]>=.8 else ('intermediate survival (20–80%)' if survival[f]>=.2 else 'low survival (<20%)')
  r['descriptive_profile']=freq+'; '+surv;named.append(r)
 write(out,'named_feature_pretopk_summary.csv',named)
 # All token metrics exactly summarized. No sampled analysis rows.
 pressure=[dict(metric='positive_feature_count',**stats(cnt)),dict(metric='topk_cutoff',**stats(cut)),dict(metric='excess_positive_count',**stats(cnt.astype(np.int32)-K)),dict(metric='competition_ratio',**stats(cnt.astype(float)/K))]
 write(out,'position_competition_summary.csv',pressure)
 hist=np.bincount(cnt.ravel(),minlength=F+1)
 write(out,'position_positive_count_distribution.csv',({'positive_feature_count':i,'position_count':int(h),'position_fraction':float(h/P)} for i,h in enumerate(hist) if h))
 time_rows=[]
 for t in range(T):
  time_rows.append(dict(position=t,mean_positive_feature_count=float(np.mean(cnt[:,t])),median_positive_feature_count=float(np.median(cnt[:,t])),mean_topk_cutoff=float(np.mean(cut[:,t],dtype=np.float64)),fraction_gt32=float(np.mean(cnt[:,t]>K)),mean_excess_positive_count=float(np.mean(cnt[:,t])-K)))
 write(out,'temporal_position_competition_summary.csv',time_rows)
 tracks=[]
 for tr in range(N):
  tracks.append(dict(row=tr,track_id=meta[tr]['track_id'],mean_positive_feature_count=float(np.mean(cnt[tr])),median_positive_feature_count=float(np.median(cnt[tr])),mean_topk_cutoff=float(np.mean(cut[tr],dtype=np.float64)),median_topk_cutoff=float(np.median(cut[tr])),fraction_positions_gt32=float(np.mean(cnt[tr]>K)),mean_excess_positive_count=float(np.mean(cnt[tr])-K),mean_competition_ratio=float(np.mean(cnt[tr])/K)))
 write(out,'track_competition_summary.csv',tracks)
 pertoken=[]
 for s in ['preactivation_mean','preactivation_std','preactivation_max']:
  pertoken.append(dict(metric=s+'_across_features_at_each_token',**stats(a[s])))
 write(out,'per_token_preactivation_summary.csv',pertoken)
 correlations=[]
 for scope,mask in [('ever_positive_features',positive>0),('selected_features',observed)]:
  for metric,x in [('positive_response_frequency',positive/P),('mean_positive_preactivation',meanpos),('maximum_preactivation',maximum)]:
   correlations.append(dict(scope=scope,n=int(mask.sum()),x=metric,y='selection_survival_fraction',spearman_rho=rho(x[mask],survival[mask])))
 correlations.append(dict(scope='all_track_positions',n=P,x='positive_feature_count',y='topk_cutoff',spearman_rho=rho(cnt,cut)))
 correlations.append(dict(scope='tracks',n=N,x='mean_positive_feature_count',y='mean_topk_cutoff',spearman_rho=rho([r['mean_positive_feature_count'] for r in tracks],[r['mean_topk_cutoff'] for r in tracks])))
 assert all(np.isfinite(r['spearman_rho']) for r in correlations)
 write(out,'competition_correlations.csv',correlations)
 summary=dict(near_cutoff_bounds=bound_summary,feature_status=classes,total_positive_events=int(positive.sum()),positive_but_unselected_feature_events=int(positive[losers].sum()),total_rejected_positive_events=int(positive.sum()-selected.sum()),event_weighted_survival=float(selected.sum()/positive.sum()),selected_feature_survival=stats(survival[observed]),positive_count_per_position=stats(cnt),topk_cutoff=stats(cut),fraction_positions_le32=float(np.mean(cnt<=K)),fraction_positions_gt32=float(np.mean(cnt>K)),track_mean_positive_count=stats([r['mean_positive_feature_count'] for r in tracks]),selected_features_below_10pct_survival=int(np.sum(observed&(survival<.1))),selected_features_below_50pct_survival=int(np.sum(observed&(survival<.5))),unselected_positive_frequency=stats(positive[losers]/P),unselected_positive_maximum=stats(maximum[losers]))
 (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
 print(json.dumps(summary,indent=2),flush=True)
 # Four restrained Matplotlib figures, no subsampling/randomness.
 fig,axs=plt.subplots(1,2,figsize=(10.5,4))
 vals=list(classes.values());axs[0].bar(range(3),vals,color=[GRAY,ORANGE,BLUE]);axs[0].set_xticks(range(3),['Never positive','Positive, never\nselected','Selected']);axs[0].set_ylim(0,max(vals)*1.2);axs[0].set_ylabel('Number of SAE features');axs[0].set_title('A. Dictionary status on validation')
 for i,v in enumerate(vals):axs[0].text(i,v+40,f'{v:,}\n{v/F:.1%}',ha='center',fontsize=9)
 axs[1].hist(survival[observed],bins=np.linspace(0,1,11),color=BLUE,edgecolor='white');axs[1].set_xlabel('Positive → selected survival');axs[1].xaxis.set_major_formatter(PercentFormatter(1));axs[1].set_ylabel('Selected features');axs[1].set_title('Survival varies among the 362 selected features');savefig(out,fig,'figure_A_dictionary_status')
 fig,ax=plt.subplots(figsize=(8,4.8));ax.scatter(positive[observed]/P,survival[observed],s=21,c=BLUE,alpha=.7,label='Selected at least once');ax.scatter(positive[losers]/P,survival[losers],s=22,c=ORANGE,marker='x',label='Positive, never selected')
 for f in [467,2794,684,2051,losing[0]['feature_id']]:ax.annotate(str(f),(positive[f]/P,survival[f]),xytext=(5,7),textcoords='offset points',fontsize=9)
 ax.set_xscale('log');ax.set_ylim(-.07,1.08);ax.set_xlabel('Fraction of positions with positive preactivation (log scale)');ax.set_ylabel('Selection survival fraction');ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_title('B. Frequent positive responses do not guarantee selection');ax.legend(loc='upper left',fontsize=8);savefig(out,fig,'figure_B_frequency_vs_survival')
 fig,axs=plt.subplots(1,2,figsize=(10.5,4));support=np.flatnonzero(hist)
 axs[0].bar(support,hist[support]/P,color=TEAL,width=.9);axs[0].axvline(K,color=ORANGE,ls='--',label='TopK = 32');axs[0].set_xlabel('Positive features at a track-position');axs[0].set_ylabel('Fraction of all positions');axs[0].yaxis.set_major_formatter(PercentFormatter(1));axs[0].legend();axs[0].set_title('C. Exact competition pressure')
 axs[1].hist(cut.ravel(),bins=70,color=BLUE,weights=np.full(P,1/P));axs[1].set_xlabel('32nd-largest preactivation (TopK cutoff)');axs[1].set_ylabel('Fraction of all positions');axs[1].yaxis.set_major_formatter(PercentFormatter(1));axs[1].set_title('Selection threshold across all positions');savefig(out,fig,'figure_C_position_pressure')
 fig,axs=plt.subplots(1,2,figsize=(10,5));leaders=losing[:12][::-1];ys=np.arange(len(leaders))
 axs[0].barh(ys,[r['positive_preactivation_fraction'] for r in leaders],color=ORANGE);axs[0].set_yticks(ys,[str(r['feature_id']) for r in leaders]);axs[0].set_xlabel('Fraction of positions positive');axs[0].xaxis.set_major_formatter(PercentFormatter(1, decimals=2));axs[0].set_xticks(np.arange(5)/10000);axs[0].set_ylabel('Feature ID');axs[0].set_title('D. Most frequent unselected positive features')
 axs[1].scatter([r['mean_positive_preactivation'] for r in leaders],ys,c=TEAL,label='Mean positive score');axs[1].scatter([r['preactivation_max'] for r in leaders],ys,c=BLUE,marker='x',label='Maximum score');axs[1].set_yticks(ys,[str(r['feature_id']) for r in leaders]);axs[1].set_xlabel('Preactivation strength');axs[1].set_title('Same features: positive-response strength');axs[1].legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.22),ncol=2);savefig(out,fig,'figure_D_unselected_positive')
 # Readable report with explicit missing information and seven requested answers.
 surv=summary['selected_feature_survival'];cp=summary['positive_count_per_position'];ct=summary['topk_cutoff'];trstat=summary['track_mean_positive_count']
 display=[dict(Feature=r['feature_id'],Positive=f"{r['positive_preactivation_fraction']:.2%}",Selected=f"{r['selected_fraction']:.2%}",Survival=f"{r['selection_survival_fraction']:.2%}",Mean_positive=f"{r['mean_positive_preactivation']:.4f}",Max=f"{r['preactivation_max']:.4f}",Profile=r['descriptive_profile']) for r in named]
 topdisplay=[dict(Feature=r['feature_id'],Positive_count=r['positive_preactivation_count'],Positive_fraction=f"{r['positive_preactivation_fraction']:.4%}",Positive_tracks=r['positive_track_count'],Mean_positive=f"{r['mean_positive_preactivation']:.5f}",Max=f"{r['preactivation_max']:.5f}") for r in losing[:12]]
 corrdisplay=[dict(Scope=r['scope'],Metric=r['x'],Rho=f"{r['spearman_rho']:.4f}") for r in correlations]
 report=f'''# Step 6: Pre-TopK competition and dictionary under-use

## Motivation and scope
Why are only 362/4,096 features selected on validation? Distinguish never-positive encoder responses from positive responses that fail TopK. MusicGen-small Layer 6, 4× expansion, k=32. Validation only; stopped after Step 6. No reconstruction analysis, audio interpretation, steering, cross-layer comparison, new training, genre inference, or test access.

## Input semantics and validation
2,504 tracks × 1,497 positions = 3,748,488 track-positions. Exactly 119,951,616 distinct positive selected events, 32 at every position, and 362 observed feature IDs. Sparse selected counts reproduce Step 1 for every feature and every track. Arrays were opened read-only. Shapes/dtypes and hash records are in provenance.json and validation.json.

The definitive builder `provenance/build_definitive_validation_cache.py` establishes:
- preactivation = (x − b_dec) @ W_enc + b_enc; positivity means strictly >0, not a noise-calibrated threshold. TopK selects signed scores, then ReLU is applied. All cached selected values here are positive.
- `track_feature_preact_*` have shape (2504,4096), aggregating 1,497 positions within each track. Counts count strictly positive responses; sums include positive scores only; maxima retain signed scores.
- `position_feature_preact_*` have shape (1497,4096), pooling all 2,504 tracks separately at each relative position. They are not a flattened position × feature matrix.
- `positive_preactivation_count` and `topk_cutoff` have shape (2504,1497), totaling 3,748,488 entries. They give exact per-token positive-feature counts and the 32nd-largest signed score.
- `preactivation_mean/std/max` also have shape (2504,1497): statistics across the 4,096 features at each token. They are NOT per-feature means/stds. Full signed feature means/stds cannot be recovered; their columns are intentionally NaN with an availability flag. Feature signed maxima are recovered exactly from track/position feature maxima. Positive conditional means use float64 sums of stored track positive sums / exact counts; storage/accumulation has float32 rounding. Rejected-positive conditional means subtract the sum of actual sparse selected values, then divide by positive minus selected counts; these inherit small aggregate rounding errors.
- `sparse_feature_ids/values` are (2504,1497,32); minimum and maximum values match each token cutoff and preactivation maximum exactly.

Stage A stops on the first failed invariant before analysis. Positive counts agree along all available axes, signed maxima agree along feature axes, and positive sums agree within fixed rtol=3e-6/atol=1e-6 (Step 1 documents float32 rounding). No prior output was modified.

## Dictionary status and survival
{md([dict(Status=k,Features=v,Dictionary_fraction=f'{v/F:.4%}') for k,v in classes.items()],['Status','Features','Dictionary_fraction'])}

Survival = selected count / positive preactivation count; undefined for never-positive features. Positive fraction and selected fraction both divide by 3,748,488. All defined survivals lie in [0,1]. Of 3,734 unselected features, {classes['A_never_positive']:,} were never positive and {classes['B_positive_never_selected']:,} were positive but never selected.

Among selected features, survival min / p25 / median / p75 / max = {surv['min']:.2%} / {surv['p25']:.2%} / {surv['median']:.2%} / {surv['p75']:.2%} / {surv['max']:.2%}. {summary['selected_features_below_10pct_survival']} selected features survive <10% of positive responses; {summary['selected_features_below_50pct_survival']} survive <50%. Event-weighted survival across all positive responses is {summary['event_weighted_survival']:.2%}; this differs from the equally weighted feature median. There are {summary['total_positive_events']:,} positive events, of which {summary['total_rejected_positive_events']:,} are not selected; {summary['positive_but_unselected_feature_events']:,} belong to features never selected anywhere.

## Exact position and track pressure
Positive-feature count min / p05 / median / p95 / max = {cp['min']:.0f} / {cp['p05']:.0f} / {cp['median']:.0f} / {cp['p95']:.0f} / {cp['max']:.0f}; mean {cp['mean']:.3f}. Typical competition is {cp['median']/K:.2f}× the 32 available slots, with {cp['median']-K:.0f} excess positive features. Fraction ≤32 = {summary['fraction_positions_le32']:.6%}; fraction >32 = {summary['fraction_positions_gt32']:.6%}.

Cutoff min / p05 / median / p95 / max = {ct['min']:.5f} / {ct['p05']:.5f} / {ct['median']:.5f} / {ct['p95']:.5f} / {ct['max']:.5f}. Track mean positive counts range {trstat['min']:.2f}–{trstat['max']:.2f}, median {trstat['median']:.2f}, IQR {trstat['p25']:.2f}–{trstat['p75']:.2f}: competition varies descriptively across tracks. No artist/genre inference was added.

## Positive but never selected
**Correction to prior notes:** the approximate 3,575 never-positive / 159 unselected-positive counts do not reproduce from this definitive full-validation cache. Recomputed feature counts agree exactly across track aggregates, relative-position aggregates, and `feature_summary_recomputed.csv`; input file hashes match the cache manifest. The observed selected set remains exactly 362. The source of the older numbers is not established here.

All these responses mathematically lose TopK (possibly at a tie); repeated positivity is not equivalent to useful representation or proof of meaningful signal. Ranking uses exact response count first; separate ordinal ranks for maxima and mean-positive strength appear in the full CSV (ties broken by feature ID).

{md(topdisplay,['Feature','Positive_count','Positive_fraction','Positive_tracks','Mean_positive','Max'])}

The median unselected-positive feature responds only {np.median(positive[losers]):.0f} times; {np.sum(positive[losers]<=10)} of {np.sum(losers)} respond at most 10 times. Even the most frequent is positive only {positive[losers].max()/P:.4%} of positions. Across this group, the highest maximum is {maximum[losers].max():.5f} (feature {np.flatnonzero(losers)[np.argmax(maximum[losers])]}). The group contributes only {positive[losers].sum()/positive.sum():.5%} of all positive events. Thus there is direct evidence of positive responses losing TopK, but little evidence here for a frequently responding, strong hidden reserve of never-selected features. Widespread competition primarily affects the already-selected feature set. Strict positivity alone does not distinguish weak signal from noise.

## Cutoff proximity: what is and is not identified
There is no dense feature score for each track-position. The pooled feature maxima cannot be paired with a particular token cutoff. Exact losing margins, their distribution, 1%/5%/10% near-miss counts, rank 33–40 counts, and which selected features displaced particular losers cannot be recovered. Comparing a feature maximum to a typical cutoff would not establish a near miss.

`unselected_positive_cutoff_bounds.csv` instead supplies conservative bounds, **not estimates**. For alpha=0.99/0.95/0.90, a near-cutoff positive event must lie in a track whose feature maximum is ≥alpha times that track's minimum cutoff. Sum exact feature-positive counts in those passing tracks to bound the count above. Repeat by relative-position groups using their feature maxima and minimum cutoff across tracks; take the smaller upper bound. Subtract from total positive count to obtain a certified lower bound on events farther below cutoff. Group maxima and minima can occur at different events, so these bounds can be loose; a nonzero upper bound does not establish that any near misses occurred. No lower bound above zero on near-miss counts is asserted. There is no rank estimation.

Across all {int(positive[losers].sum()):,} positive events belonging to never-selected features, at most {bound_summary['10pct']['near_count_upper_bound']:,} could fall within 10% of the cutoff. Therefore at least {bound_summary['10pct']['far_count_lower_bound']:,} ({bound_summary['10pct']['far_count_lower_bound']/positive[losers].sum():.2%}) are certified more than 10% below their matched cutoff. Only {bound_summary['10pct']['features_with_nonzero_near_upper_bound']} features retain a nonzero possibility under this bound. For the 5% and 1% bands, upper bounds are {bound_summary['5pct']['near_count_upper_bound']:,} and {bound_summary['1pct']['near_count_upper_bound']:,} events, respectively. These are upper bounds on potential near misses, not observed near-miss counts.

## Descriptive associations
Spearman uses exact average ranks with ties, all observations in each scope, and no p-values. Positive-only and selected-only scopes are both shown so zero-survival features do not silently drive the conclusion.

{md(corrdisplay,['Scope','Metric','Rho'])}

These are associations, not predictive validation or independent causal effects; frequency and strength covary. Position observations are temporally dependent, and tracks share artists.

## Named features
Existing boundary/genre-candidate labels are retained only as references. Profiles use explicit descriptive thresholds: frequent positive response ≥10% of positions; high survival ≥80%, intermediate 20–80%, low <20%. These are display labels, not scientific classes or new semantics.

{md(display,['Feature','Positive','Selected','Survival','Mean_positive','Max','Profile'])}

## Seven requested answers
1. **Counts:** {classes['A_never_positive']:,} never positive; {classes['B_positive_never_selected']:,} positive but never selected; {classes['C_selected']:,} selected.
2. **Competitive losers:** positivity without selection directly demonstrates loss under this TopK rule. The strongest frequency example is feature {losing[0]['feature_id']}, positive {losing[0]['positive_preactivation_count']:,} times ({losing[0]['positive_preactivation_fraction']:.4%}) across {losing[0]['positive_track_count']} tracks. This distinguishes repeated responses from isolated numerical blips, but not signal from noise or near misses from weak scores. Their median count is only {np.median(positive[losers]):.0f}, so these are generally rare, weak responders rather than evidence for a large frequently suppressed reserve. Inspect maxima/positive means alongside frequency; no alternative-k performance claim is justified.
3. **Survival variability:** selected-feature median {surv['median']:.2%}, range {surv['min']:.2%}–{surv['max']:.2%}; {summary['selected_features_below_10pct_survival']} selected features lose more than 90% of their positive responses.
4. **Typical competition:** median {cp['median']:.0f} positive features competing for 32 slots ({cp['median']/32:.2f}×), >32 at {summary['fraction_positions_gt32']:.4%} of positions. This is substantial competition among responding features, despite widespread dictionary inactivity.
5. **Strength versus frequency:** among selected features, mean-positive strength has Spearman rho {correlations[4]['spearman_rho']:.4f} with survival, compared with response frequency {correlations[3]['spearman_rho']:.4f} and maximum strength {correlations[5]['spearman_rho']:.4f}. Conditional mean strength is the much stronger descriptive correlate in that scope; a single high maximum is not. Among all ever-positive features the corresponding correlations are {correlations[1]['spearman_rho']:.4f}, {correlations[0]['spearman_rho']:.4f}, and {correlations[2]['spearman_rho']:.4f}, so the separation is less pronounced when the zero-survival tail is included. These are not out-of-sample predictions or independent effects; signed feature mean/std are unavailable.
6. **Named features:** the table above gives every requested feature. Boundary feature 467 survives only {survival[467]:.2%} of positive responses, versus 2794 at {survival[2794]:.2%} and 684 at {survival[684]:.2%}; 2051 survives {survival[2051]:.2%}. Earlier timing labels do not establish why these differences occur.
7. **Overall:** dictionary breadth under-use is primarily never-positive behavior on validation ({classes['A_never_positive']/F:.2%} of all features; {classes['A_never_positive']/3734:.2%} of unselected features), with a smaller positive-but-unselected group ({classes['B_positive_never_selected']/F:.2%}). At the event level TopK competition is widespread and suppresses many positive responses, including responses of selected features. Thus both processes matter at different levels; this is a descriptive decomposition, not causal proof or a training diagnosis.

## Figures
- A: counts identify the kind of dictionary under-use; second panel shows variation in survival among selected features.
- B: each point is one ever-positive feature; log frequency versus survival distinguishes frequent responses from reliable selection. Never-positive features have undefined survival and are omitted.
- C: exact positive-count distribution with k=32 reference, plus exact cutoff histogram. All positions included.
- D: 12 most frequent never-selected positive features; the same IDs' conditional mean and maximum scores. Strength is not matched cutoff proximity.
Each is supplied as PNG/PDF/SVG using Matplotlib and the prior restrained palette.

## Limitations
Strict positivity is not a calibrated meaningful-response threshold. Never positive on this validation corpus does not imply universally dead. Signed feature mean/std, full score distributions, matched losing margins/ranks, and counterfactual behavior at different k cannot be recovered from this cache. Float32 positive sums introduce small rounding errors. Feature maxima are extreme statistics and can reflect rare events. Correlations and profile thresholds are descriptive; no independence, semantic, causal, or generalization claims. Test data were not accessed.

## Reproduction and generated outputs
Run `python analysis/layer6_v2/06_pretopk_competition.py` from the Capstone root; requires NumPy and Matplotlib. `--output` supports a separate verification directory. No randomness or sampling; seed not applicable. Empty/NaN numeric cells are restricted to intentionally unavailable signed feature means/stds and zero-denominator survival/conditional-mean values.

Core tables: feature_pretopk_status.csv, feature_selection_survival.csv, unselected_positive_features.csv, named_feature_pretopk_summary.csv, position_competition_summary.csv, track_competition_summary.csv, competition_correlations.csv.
Additional tables: unobserved_feature_status.csv, unselected_positive_cutoff_bounds.csv, position_positive_count_distribution.csv, temporal_position_competition_summary.csv, per_token_preactivation_summary.csv. summary.json contains headline exact statistics. validation.json and provenance.json record checks, input/output hashes and scope. Four figures in three formats. Stopped after Step 6.
'''
 (out/'README.md').write_text(report)
 after=snapshot();assert before==after,'Prior Steps 1–5 changed'
 inputs=input_paths
 # Hash input allowlist only; never open other split paths or follow metadata references.
 hashes={str(p.relative_to(CACHE)):sha(p) for p in inputs}
 assert hashes==input_before,'Input files changed'
 validation=dict(status='PASSED',tracks=N,positions_per_track=T,positions=P,features=F,selected_events=int(selected.sum()),selected_features=int(observed.sum()),feature_status=classes,positive_events=int(positive.sum()),input_hashes_match_cache_manifest=True,input_files_unchanged=True,all_sparse_track_counts_reproduced=True,cutoff_equals_smallest_selected_value=True,positive_counts_all_axes_agree=True,selected_count_le_positive_count=True,survival_within_unit_interval=True,arrays_read_only=True,prior_files_unchanged=len(before),test_data_accessed=False,exact_near_cutoff_metrics_available=False,signed_feature_mean_std_available=False,positive_sum_axis_max_absolute_difference=float(np.max(np.abs(sums-sums_position))),visual_review='pending',deterministic_rerun='pending',scope='Step 6 only')
 (out/'validation.json').write_text(json.dumps(validation,indent=2,allow_nan=False)+'\n')
 provenance=dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),input_cache_path=str(CACHE),references_to_steps_1_5=[str(p) for p in PRIOR],python_version=platform.python_version(),numpy_version=np.__version__,matplotlib_version=matplotlib.__version__,seed=None,randomness_used=False,script_sha256=sha(Path(__file__)),input_sha256=hashes,prior_output_sha256=before,array_semantics={s:dict(shape=list(x.shape),dtype=str(x.dtype),read_only=not x.flags.writeable) for s,x in a.items()},test_data_accessed=False,output_inventory=sorted({p.name for p in out.iterdir() if p.is_file()}|{'provenance.json'}),output_sha256={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='provenance.json'})
 (out/'provenance.json').write_text(json.dumps(provenance,indent=2,allow_nan=False)+'\n')
 print('Step 6 numerical checks PASSED; figures and repeat-run review pending.',flush=True)
if __name__=='__main__': main()
