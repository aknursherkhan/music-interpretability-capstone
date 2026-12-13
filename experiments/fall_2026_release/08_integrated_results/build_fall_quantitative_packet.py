from pathlib import Path
import argparse, hashlib, json, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,default=Path('/mnt/data'));p.add_argument('--output',type=Path,default=Path('/mnt/data/fall_quantitative_packet'));a=p.parse_args(); root=a.inputs; out=a.output; out.mkdir(parents=True,exist_ok=True)
sha=lambda b:hashlib.sha256(b).hexdigest()
def filehash(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(2**20),b''): h.update(chunk)
 return h.hexdigest()
receipt={}
def archive(name,manifest):
 path=root/name; z=zipfile.ZipFile(path); h=filehash(path); side=path.with_suffix('.sha256.txt');
 if side.exists(): assert h==side.read_text().split()[0],name
 m=json.loads(z.read(manifest)); files=m['files'];
 for n,info in files.items():
  b=z.read(n); assert sha(b)==info['sha256'] and len(b)==info['bytes'],n
 receipt[name]={'sha256':h,'verified_members':len(files)};return z
s=archive('functional_steering_v1_results.zip','bundle_manifest.json'); g=archive('gate0_intermediate_v1_results.zip','bundle_manifest.json'); c=archive('functional_clap_eval_v1_corrected_analysis.zip','correction_receipt.json')
cr=json.loads(c.read('correction_receipt.json')); assert cr['source_steering_zip_sha256']==receipt['functional_steering_v1_results.zip']['sha256']; orig=root/'functional_clap_eval_v1_results.zip'; assert filehash(orig)==cr['original_clap_zip_sha256']; receipt[orig.name]={'sha256':filehash(orig)}
def csv(z,n):return pd.read_csv(z.open(n))
def local(n):
 receipt[n]={'sha256':filehash(root/n)};return pd.read_csv(root/n)
rec=csv(s,'recordings.csv'); ds=csv(s,'direction_summary.csv'); act=csv(s,'all_activation_effects.csv'); f=local('feature_assessment.csv'); prev=local('prevalence_8192_features.csv'); acoustic=local('acoustic_group_summary.csv'); gaps=local('activation_gap_summary.csv'); margins=csv(c,'direction_contrast_summary.csv'); match=csv(c,'matched_control_comparisons.csv'); null=csv(c,'random_direction_comparisons.csv'); prompt=csv(c,'prompt_adherence.csv'); plan=json.loads(c.read('plan.json')); sp=json.loads(s.read('plan.json'))
assert len(rec)==144 and rec.groupby(['block','direction']).size().eq(1).all() and rec.block.nunique()==6 and rec.direction.nunique()==24
rec['flagged']=rec['flags'].fillna('').ne(''); assert rec.flagged.sum()==25
own=act[(act.direction==act.target)&act.kind.isin(['purposive','matched_random'])]; assert len(own)==192 and own.target_post_delta.gt(0).all() and own.target_rank_abs.eq(1).all()
all_d=ds[ds.view=='all'].set_index('direction'); clean=ds[ds.view=='unflagged'].set_index('direction'); cl=margins[(margins.subset=='all')&(margins.variant=='rms_matched')]; clraw=margins[(margins.subset=='all')&(margins.variant=='raw_resampled')]
assert len(cl)==24*12
rows=[]
for contrast, info in plan['contrasts'].items():
 for feat in info['features']:
  x=f.set_index('feature').loc[feat]; y=all_d.loc[feat]; yy=clean.loc[feat]; z=own[own.direction==feat];
  v=cl[(cl.direction==feat)&(cl.contrast==contrast)].iloc[0]; control=cl[(cl.direction=='R-'+feat)&(cl.contrast==contrast)].iloc[0]; raw=clraw[(clraw.direction==feat)&(clraw.contrast==contrast)].iloc[0];
  mm=match[(match.feature==feat)&(match.contrast==contrast)]; m=mm[(mm.subset=='all')&(mm.variant=='rms_matched')].iloc[0]; mr=mm[(mm.subset=='all')&(mm.variant=='raw_resampled')].iloc[0]; mc=mm[(mm.subset=='unflagged')&(mm.variant=='rms_matched')]; mc=mc.iloc[0] if len(mc) else None
  nn=null[(null.feature==feat)&(null.contrast==contrast)&(null.subset=='all')&(null.variant=='rms_matched')];
  rows.append(dict(feature=feat,layer=int(x.layer),feature_id=int(x.feature_id),hypothesis=x.candidate_hypothesis,competing_explanations=x.competing_explanations,observational_status=x.provisional_status,human_moss_agreement=x.evidence_agreement,contrast=contrast,matched_control='R-'+feat,median_target_post_delta=z.target_post_delta.median(),median_target_abs_share=z.target_abs_share.median(),flagged=int(y.n_flagged),n=6,median_rms_change_db=y.median_rms_change,median_centroid_change_hz=y.median_delta_centroid_hz,median_acoustic_cosine_all=y.median_pairwise_cosine,median_acoustic_cosine_unflagged=yy.median_pairwise_cosine,unflagged_n=int(yy.n_used),clap_rms_median=v.median_delta,clap_rms_positive=int(v.positive_count),clap_matched_control_median=control.median_delta,clap_rms_paired_advantage=m.median_paired_target_minus_control,clap_rms_wins=int(m.target_wins),clap_native_median=raw.median_delta,clap_native_paired_advantage=mr.median_paired_target_minus_control,clap_native_wins=int(mr.target_wins),clap_shared_unflagged_n=int(mc.n_shared_blocks) if mc is not None else 0,clap_shared_unflagged_paired_advantage=mc.median_paired_target_minus_control if mc is not None else np.nan,clap_random_directions_positive_paired_median=int(nn.median_paired_target_minus_null.gt(0).sum()),clap_random_direction_count=len(nn),artifact_proxy_median=cl[(cl.direction==feat)&(cl.contrast=='artifact_proxy')].median_delta.iloc[0],listening_status='pending; do not infer perceptual outcome'))
matrix=pd.DataFrame(rows).sort_values(['layer','feature','contrast']);matrix.to_csv(out/'feature_evidence_matrix_PENDING_LISTENING.csv',index=False)
# summary with explicit finite cosine denominator (not generic n_with_results)
summary=ds.groupby(['layer','kind','view'],as_index=False).agg(n_directions=('direction','size'),n_with_cosine=('median_pairwise_cosine','count'),n_completed=('n_completed','sum'),n_flagged=('n_flagged','sum'),median_direction_cosine=('median_pairwise_cosine','median'),median_shape_shift=('median_shape_shift','median'));summary.to_csv(out/'acoustic_group_summary.csv',index=False)
internal=own.groupby(['layer','kind'],as_index=False).agg(n_branch_comparisons=('target_post_delta','size'),median_target_post_delta=('target_post_delta','median'),median_target_abs_share=('target_abs_share','median'),median_changed_latents=('mean_changed_latents','median'));internal.to_csv(out/'internal_activation_summary.csv',index=False)
util=prev.groupby('layer').apply(lambda d:pd.Series({'dictionary_size':len(d),'observed_features':d.full_30s_active_tracks.gt(0).sum(),'unobserved_features':d.full_30s_active_tracks.eq(0).sum(),'median_track_prevalence_observed':d.loc[d.full_30s_active_tracks.gt(0),'full_30s_prevalence'].median()}),include_groups=False).reset_index();util.to_csv(out/'validation_feature_utilization.csv',index=False)
fi=csv(g,'analysis/fidelity.csv'); eligible=fi[fi.condition.isin(json.loads(g.read('analysis/calibration.json'))['calibration_conditions']) & (fi.view=='primary')]; eligible.groupby(['layer','branch'],as_index=False)[['mse','r2_feature_centered','cosine']].median().to_csv(out/'gate0_fidelity_summary.csv',index=False)
acoustic.to_csv(out/'retrospective_acoustic_summary.csv',index=False);gaps.to_csv(out/'retrospective_activation_gap_summary.csv',index=False)
# plot direction-level data instead of treating clips as independent replicates
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160,'savefig.bbox':'tight','svg.fonttype':'none'})
kinds=['purposive','matched_random','random_residual']; labels=['Purposive SAE','Matched random SAE','Random residual']; colors=['#236b83','#8365a5','#7c8791']
def save(fig,n):
 for ext in ['png','svg']:fig.savefig(out/f'{n}.{ext}',dpi=300)
 plt.close(fig)
fig,ax=plt.subplots(figsize=(7,3.8));
ax.bar(['L6','L22'],util.observed_features,color=colors[0],label='Observed on validation');ax.bar(['L6','L22'],util.unobserved_features,bottom=util.observed_features,color='#d1d5db',label='Not observed');ax.set_ylabel('SAE latents (of 4,096)');ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,1.15),ncol=2)
for i,r in util.iterrows():ax.text(i,r.observed_features+80,f'{int(r.observed_features)} observed',ha='center',va='bottom')
fig.tight_layout();save(fig,'figure_validation_utilization')
fig,axs=plt.subplots(1,2,figsize=(10,4.2),sharey=True)
for ax,l in zip(axs,[6,22]):
 for j,k in enumerate(kinds):
  d=ds[(ds.layer==l)&(ds.kind==k)&(ds.view=='all')].sort_values('direction'); xs=j+np.linspace(-.12,.12,len(d));ax.scatter(xs,d.median_pairwise_cosine,c=colors[j],s=45);ax.hlines(d.median_pairwise_cosine.median(),j-.23,j+.23,color=colors[j],lw=3)
  u=ds[(ds.layer==l)&(ds.kind==k)&(ds.view=='unflagged')].median_pairwise_cosine.dropna();ax.scatter(j+.29,u.median(),marker='D',facecolors='none',edgecolors=colors[j],s=44,label='Unflagged median' if j==0 else None)
  ax.text(j,-.95,f'{len(u)}/4',ha='center',fontsize=8)
 ax.axhline(0,color='.65',lw=.8);ax.set_xticks(range(3),labels,rotation=20,ha='right');ax.set_title(f'Layer {l}');ax.set_ylim(-1.05,1.05)
axs[0].set_ylabel('Median pairwise cosine of acoustic changes');fig.text(.5,.015,'Dots: individual directions (all clips); lines: group medians; diamonds: unflagged medians.\nCounts: directions with evaluable unflagged cosine.',ha='center',fontsize=8);fig.tight_layout(rect=(0,.08,1,1));save(fig,'figure_steering_consistency')
fig,ax=plt.subplots(figsize=(7,3.8)); counts=rec.groupby(['layer','kind']).flagged.sum();x=np.arange(3)
for i,l in enumerate([6,22]):
 v=[counts.loc[l,k] for k in kinds]; bars=ax.bar(x+(i-.5)*.34,v,width=.32,label=f'L{l}',color=['#236b83','#9cbcc9'][i]);ax.bar_label(bars,labels=[f'{n}/24' for n in v],padding=3,fontsize=9)
ax.set_xticks(x,labels);ax.set_ylim(0,24);ax.set_ylabel('Recordings exceeding screening thresholds');ax.legend(frameon=False);fig.tight_layout();save(fig,'figure_quality_flags')
order=[d for l in [6,22] for k in kinds for d in sorted(all_d[(all_d.layer==l)&(all_d.kind==k)].index)]; contrasts=list(plan['contrasts']); h=cl.pivot(index='direction',columns='contrast',values='median_delta').loc[order,contrasts];
fig,ax=plt.subplots(figsize=(10,8)); lim=np.nanmax(np.abs(h.values));im=ax.imshow(h,aspect='auto',cmap='RdBu_r',vmin=-lim,vmax=lim);ax.set_xticks(range(len(contrasts)),[x.replace('_',' ') for x in contrasts],rotation=45,ha='right');ax.set_yticks(range(len(order)),[f'L{all_d.loc[d,"layer"]} · {d}' for d in order]);fig.colorbar(im,ax=ax,label='Median CLAP contrast change from baseline');
for i,d in enumerate(order):
 for j,k in enumerate(contrasts):
  if d in plan['contrasts'][k]['features']:ax.scatter(j,i,marker='s',s=82,facecolors='none',edgecolors='black',linewidths=1.3)
for i in range(1,len(order)):
 if all_d.loc[order[i],['layer','kind']].tolist()!=all_d.loc[order[i-1],['layer','kind']].tolist():ax.axhline(i-.5,color='black',lw=.8)
ax.set_title('Exploratory RMS-matched semantic contrasts\nOutlined cells: provisional feature hypotheses');fig.tight_layout();save(fig,'figure_clap_contrast_heatmap')
# verify the inventory, without audio acquisition
kpath=root/'kazakh_music_inventory_v1_1.zip'; kz=zipfile.ZipFile(kpath); kr=json.loads(kz.read('inventory_receipt.json')); receipt[kpath.name]={'sha256':filehash(kpath)}; pilot=local('kazakh_music_pilot_v1_2_proposed.csv'); assert len(pilot)==60
(out/'source_receipt.json').write_text(json.dumps(receipt,indent=2));
(out/'README.md').write_text('''# Fall capstone quantitative evidence packet — pre-listening\n\n**Do not inspect until the condition-masked listening notes are complete.** This is a derived analysis, not new inference or a replacement for source archives.\n\n## Scope\n- Validation representation utilization from cached FMA validation statistics; non-observed is not proof of dead training latents.\n- Retrospective observations are hypothesis-generating, not validation. Read REPORT(2).md, REPORT(3).md and ADDENDUM.md together; reused track 025028 affects the flatness comparison, so do not claim a robust null separation.\n- Gate 0 fidelity table uses eligible six guitar/piano contexts and primary positions only; distinguish generated contexts from historical validation.\n- Steering: two layers, four directions/group/layer, two prompts and three seeds, same baseline within each block, fixed positive dose (5% of calibrated median layer norm). Report 144 nonzero outputs plus six baselines and two zero verification generations separately. No independent clip-level tests or confirmatory p-values.\n- Target activation measures compare the residual immediately before and after the same hook, not independently sampled unsteered runs. Random residual directions do not have a designated SAE target.\n- Consistency is a direction-level median of pairwise acoustic-change cosines; descriptive and dependent. The unflagged analysis is selection-sensitive. The finite-cosine denominator in acoustic_group_summary.csv is explicit (the original group summary n_with_results can count directions with a shape summary but no cosine).\n- Quality flags are heuristic screens, not perceptual labels. The CLAP correction replaces erroneous flag metadata only; original archive preserved. Compare paired differences, not differences of medians. CLAP is exploratory, sensitive to amplitude, not a validated semantic oracle.\n- Listening status is pending. Do not equate any semantic contrast with validated concept control. No listening key or individual anonymous identities included.\n\n## Manuscript figure candidates\n1. Validation utilization (not a training death-rate figure).\n2. Acoustic consistency at the direction level, showing all and unflagged estimates with surviving denominators.\n3. Quality screening counts per layer/group (24 recordings per bar).\n4. CLAP all-direction/all-contrast heatmap, including competing descriptions and controls.\n\nEach plot has editable SVG and 300-dpi PNG. Captions need final review with the listening results.\n\n## Cross-cultural preparation\nThe RTRK inventory has 1,500 metadata rows; 1,399 eligible for review, excluding 100 fairy tales and one short clip. Metadata lacks performer/composer fields. A proposed 60-file engineering pilot uses a size limit and permits generic lullaby title repeats; not the final inferential sample. No audio acquired or cross-cultural inference conducted. Full eligibility, composition/performer deduplication and licensing review remain pending.\n\n## Reproduce\nRun `python build_fall_quantitative_packet.py --inputs PATH_TO_SAVED_ARTIFACTS --output PATH_TO_DERIVED_OUTPUTS` with pandas, numpy and matplotlib. See source_receipt.json for exact input hashes and verified archive member counts. Historical CSVs are hashed as received, not regenerated from historical raw datasets. No changes to the authoritative Mac repository.\n''')
print('matrix',matrix.shape,'summary',summary.to_string(index=False),'util',util.to_string(index=False));print('verified',receipt.keys())
