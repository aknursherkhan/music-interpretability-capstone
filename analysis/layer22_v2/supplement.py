import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/l22-mpl')
import io,csv,json,zipfile,subprocess,hashlib,shutil
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--archive',type=Path,required=True)
args=parser.parse_args()
O=args.output;z=zipfile.ZipFile(args.archive);p='l22-runs/8595f80382f94bbbaaf09b0a3a598038/cache/'
def a(n):
 with z.open(p+n+'.npy') as f:return np.load(f,allow_pickle=False)
def write(p,rows):
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def js(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
tc=a('track_feature_count');pc=a('track_feature_preact_positive_count');ppc=a('position_feature_preact_positive_count');tm=a('track_feature_preact_max');pm=a('position_feature_preact_max');cut=a('topk_cutoff');ps=a('track_feature_preact_positive_sum');pps=a('position_feature_preact_positive_sum');selected_sum=a('track_feature_sum').sum(0,dtype=float)
assert np.allclose(ps.sum(0,dtype=float),pps.sum(0,dtype=float),rtol=3e-6,atol=1e-6)
assert np.array_equal(tm>0,pc>0) and np.array_equal(pm>0,ppc>0)
tot=tc.sum(0,dtype=np.int64);positive=pc.sum(0,dtype=np.int64);losers=np.flatnonzero((positive>0)&(tot==0));mt=cut.min(1);mp=cut.min(0);bounds=[]
for f in losers:
 r=dict(feature_id=int(f),positive_events=int(positive[f]))
 for alpha,label in [(.99,'1pct'),(.95,'5pct'),(.9,'10pct')]:
  upper=min(int(pc[:,f][tm[:,f].astype(float)>=alpha*mt].sum()),int(ppc[:,f][pm[:,f].astype(float)>=alpha*mp].sum()));r['near_'+label+'_upper_bound']=upper;r['far_'+label+'_lower_bound']=int(positive[f])-upper
 bounds.append(r)
write(O/'06_pretopk_competition/losing_feature_cutoff_bounds.csv',bounds)
boundsummary={label:{'near_upper_bound':sum(r['near_'+label+'_upper_bound'] for r in bounds),'far_lower_bound':sum(r['far_'+label+'_lower_bound'] for r in bounds)} for label in ['1pct','5pct','10pct']}
write(O/'06_pretopk_competition/mean_rejected_positive_response.csv',[dict(feature_id=int(f),rejected_positive_events=int(positive[f]-tot[f]),mean_rejected_positive_response=(ps[:,f].sum(dtype=float)-selected_sum[f])/(positive[f]-tot[f])) for f in np.flatnonzero(positive>tot)])
e=a('residual_squared_norm').astype(float)/1024;rows=[]
for name in ['positive_preactivation_count','topk_cutoff','preactivation_mean','preactivation_std','preactivation_max']:
 x=a(name).ravel();rows.append(dict(metric=name,positions=x.size,error_spearman=float(spearmanr(x,e.ravel()).statistic),error_pearson=float(np.corrcoef(x,e.ravel())[0,1])))
write(O/'07_reconstruction_analysis/competition_error_correlations.csv',rows)
# Broad candidate ranking: fields remain separate to avoid implying validated semantics.
artist=list(csv.DictReader((O/'04_artist_aware_genre_analysis/artist_robustness.csv').open()));temp=list(csv.DictReader((O/'02_temporal_analysis/temporal_feature_metrics.csv').open()));mat=np.load(O/'05_feature_coactivation/pair_matrices.npz');obs=mat['features'];co=mat['overlap'];lift=co/(tot[obs,None].astype(float)*tot[None,obs]/(2504*1497));rank=[]
for index,f in enumerate(obs):
 robust=[r for r in artist if int(r['feature_id'])==f and r['robust']=='True' and r['genre']!='Classical'];best=max(robust,key=lambda r:abs(float(r['artist_difference']))) if robust else None;t=temp[f];neighbors=np.flatnonzero((co[index]>=500)&(lift[index]>=4))
 rank.append(dict(feature_id=int(f),selected_events=int(tot[f]),first_1s_fraction=float(t['first_1s_fraction']),last_1s_fraction=float(t['last_1s_fraction']),temporal_concentration=1-float(t['normalized_entropy']),robust_genre=best['genre'] if best else '',artist_difference=float(best['artist_difference']) if best else 0,ci_lower=float(best['ci_lower']) if best else '',ci_upper=float(best['ci_upper']) if best else '',supported_lift4_neighbors=len(neighbors),musical_label_validated=False))
rank.sort(key=lambda r:(-abs(r['artist_difference']),-r['temporal_concentration'],r['feature_id']));write(O/'08a_blind_listening/all_observed_candidate_evidence.csv',rank)
# Explain exact duration failures by decoding actual sample counts, without padding.
B=O/'08a_blind_listening';key=list(csv.DictReader((B/'pair_key_private.csv').open()));vr=json.loads((B/'render_validation.json').read_text())
for failure in vr['failures']:
 evidence=[]
 for r in key:
  if r['pair_id']!=failure['pair_id']:continue
  proc=subprocess.run(['ffmpeg','-v','error','-nostdin','-ss',r['start_seconds'],'-i',r['source_path'],'-t','5','-ar','44100','-ac','2','-c:a','pcm_s16le','-f','s16le','pipe:1'],capture_output=True,check=True,timeout=30)
  frames=len(proc.stdout)//4;evidence.append(dict(side=r['side'],decoded_frames=frames,required_frames=220500,decoded_seconds=frames/44100))
 failure['error']='At least one decoded excerpt was shorter than 220500 frames (exact five seconds); pair excluded without padding.';failure['evidence']=evidence
js(B/'render_validation.json',vr)
s=json.loads((O/'summary.json').read_text());s['competition']['losing_feature_cutoff_bounds']=boundsummary;s['competition']['positive_but_never_selected_events']=int(positive[losers].sum());s['audio']['render_failures']=vr['failures'];js(O/'summary.json',s)
report=O/'REPORT.md';text=report.read_text();text += '\n## Additional checks and candidate evidence\n\n'
text += 'The all-observed candidate table covers all 432 selected features and keeps temporal concentration, strongest robust non-Classical association, confidence interval, and supported coactivation-neighborhood size separate. The initial eight-feature listening shortlist is a heuristic subset, not the complete candidate ranking. In particular, feature 3078 is a late-boundary candidate and feature 2051 has a strong middle-of-sequence transition; both deserve follow-up alongside feature 865. The 865/2051 timing pattern is consistent with a positional or sequence-processing hypothesis, which remains unvalidated.\n\n'
text += f"Positive-but-never-selected features contribute {int(positive[losers].sum()):,} positive events. Matched L6 conservative cutoff bounds: `{json.dumps(boundsummary)}`. These are provable upper/lower bounds from per-track/per-position maxima and minimum cutoffs, not exact losing-event margins. Positive sums agree across track and position aggregates within rtol=3e-6, atol=1e-6.\n\n"
text += 'Audio failures were traced to decoded excerpts shorter than 220500 stereo frames at 44.1 kHz. No silence padding, independent normalization, or mislabeled five-second clips were introduced. Exact decoded counts are recorded in render_validation.json.\n\n'
text += 'Repository check: remote main was e84a2fb28c6ae0055358deb4873469b6a1b46437 and hf-capstone-v1 was 1bb08746cb1220b98e620c23af4a6ebd9fcb19a8. The local reference commit 0b4e3c392b8fb038ba8a0556685c6fbbdb6dbc8d has identical analysis/ and results/ content to checked remote main; only README differs. No checkout or push was performed.\n'
report.write_text(text)
print('Supplement done',boundsummary)
