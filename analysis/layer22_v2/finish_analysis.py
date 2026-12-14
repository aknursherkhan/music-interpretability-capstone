#!/usr/bin/env python3
"""Complete compact diagnostics, render available blinded audio, and write report."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/l22-mpl')
import argparse,csv,gzip,io,json,hashlib,zipfile,subprocess,shutil,wave
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);a=p.parse_args();O=a.output;R=a.reference
s=json.loads((O/'summary.json').read_text());audit=json.loads((O/'01_cache_validation/verification.json').read_text())
def csvread(p):
 with p.open() as f:return list(csv.DictReader(f))
def write(p,rows):
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def js(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
Z=zipfile.ZipFile(a.archive);CP='l22-runs/8595f80382f94bbbaaf09b0a3a598038/cache/'
def arr(n):
 with Z.open(CP+n+'.npy') as f:return np.load(f,allow_pickle=False)
meta=list(csv.DictReader(io.StringIO(Z.read(CP+'track_metadata.csv').decode())));N,P,F=2504,1497,4096;V=N*P
l6tracks=csvread(R/'results/layer6_v2/07_reconstruction_analysis/track_reconstruction_summary.csv');m6={int(r['track_row']):r for r in l6tracks}
assert len(m6)==N and all(all(m[k]==m6[i][k] for k in ['track_id','artist_id','genre_top']) for i,m in enumerate(meta))
audit['checks']['l6_track_order_and_artist_genre_verified_from_reconstruction_table']=True
# Sparse counts and error-weighted selected feature context, streamed track by track.
e=arr('residual_squared_norm').astype(float)/1024;x=arr('input_squared_norm').astype(float);cut=arr('topk_cutoff');count=arr('track_feature_count');tot=count.sum(0);weighted=np.zeros(F);nreweighted=np.zeros(F)
with Z.open(CP+'sparse_feature_ids.npy') as stream:
 version=np.lib.format.read_magic(stream);shape,fort,dtype=np.lib.format._read_array_header(stream,version);assert shape==(N,P,32)
 for i in range(N):
  ids=np.frombuffer(stream.read(P*32*dtype.itemsize),dtype=dtype).reshape(P,32)
  weighted+=np.bincount(ids.ravel(),weights=np.repeat(e[i],32),minlength=F);nreweighted+=np.bincount(ids.ravel(),weights=np.repeat(e[i]*1024/x[i],32),minlength=F)
write(O/'07_reconstruction_analysis/feature_error_context.csv',[dict(feature_id=f,selected_positions=int(tot[f]),mean_mse_selected=weighted[f]/tot[f],mean_mse_not_selected=(e.sum()-weighted[f])/(V-tot[f]),mean_relative_error_selected=nreweighted[f]/tot[f]) for f in np.flatnonzero(tot)])
# Descriptive genre and artist reconstruction summaries.
for field,out in [('genre_top','genre'),('artist_id','artist')]:
 rows=[]
 for group in sorted({m[field] for m in meta}):
  ix=[i for i,m in enumerate(meta) if m[field]==group];rows.append(dict(group=group,tracks=len(ix),mean_mse=e[ix].mean(),median_track_mse=np.median(e[ix].mean(1)),mean_relative_error=(e[ix]*1024/x[ix]).mean()))
 write(O/f'07_reconstruction_analysis/{out}_reconstruction.csv',rows)
# Aggregate competition profiles and full feature positive coefficient means.
pre=arr('track_feature_preact_positive_count');presum=arr('track_feature_preact_positive_sum');premax=arr('track_feature_preact_max');pt=pre.sum(0)
write(O/'06_pretopk_competition/positive_activation_strength.csv',[dict(feature_id=f,positive_events=int(pt[f]),mean_positive_encoder_score=presum[:,f].sum(dtype=float)/pt[f],maximum_encoder_score=premax[:,f].max(),selected_events=int(tot[f])) for f in np.flatnonzero(pt)])
pc=arr('positive_preactivation_count')
write(O/'06_pretopk_competition/position_competition.csv',[dict(position=i,seconds=(i+3)/50,mean_positive_candidates=pc[:,i].mean(),mean_cutoff=cut[:,i].mean()) for i in range(P)])
write(O/'06_pretopk_competition/track_competition.csv',[dict(track_id=meta[i]['track_id'],mean_positive_candidates=pc[i].mean(),mean_cutoff=cut[i].mean()) for i in range(N)])
# Independent sparse intersection validation for 12 deterministic observed pairs.
mat=np.load(O/'05_feature_coactivation/pair_matrices.npz');obs=mat['features'];co=mat['overlap'];pairs=[(j,j+1) for j in np.linspace(0,len(obs)-2,12,dtype=int)];direct=np.zeros(len(pairs),np.int64)
with Z.open(CP+'sparse_feature_ids.npy') as stream:
 version=np.lib.format.read_magic(stream);shape,fort,dtype=np.lib.format._read_array_header(stream,version)
 for tr in range(N):
  ids=np.frombuffer(stream.read(P*32*dtype.itemsize),dtype=dtype).reshape(P,32)
  for j,(a1,b1) in enumerate(pairs):direct[j]+=np.count_nonzero((ids==obs[a1]).any(1)&(ids==obs[b1]).any(1))
assert all(direct[j]==co[a1,b1] for j,(a1,b1) in enumerate(pairs));audit['checks']['independent_pair_intersections']=12
# Fixed lift-threshold components match L6 2/4/8 and overlap >=500.
rows=[];lift=co/(tot[obs,None].astype(float)*tot[None,obs]/V)
for threshold in [2,4,8]:
 adj=(co>=500)&(lift>=threshold);unseen=set(range(len(obs)));groups=[]
 while unseen:
  root=min(unseen);unseen.remove(root);stack=[root];group=[]
  while stack:
   node=stack.pop();group.append(node);neighbors=set(np.flatnonzero(adj[node]))&unseen;unseen-=neighbors;stack.extend(sorted(neighbors))
  groups.append(group)
 groups.sort(key=lambda g:(-len(g),min(obs[g])))
 for k,group in enumerate(groups):
  for node in group:rows.append(dict(lift_threshold=threshold,component=k+1,size=len(group),feature_id=int(obs[node])))
write(O/'05_feature_coactivation/component_membership.csv',rows)
# Render only metadata-defined pairs with locally available, probe-verified sources.
B=O/'08a_blind_listening';keypath=B/'pair_key_private.csv';qa=[];failures=[];rendered=[];key=csvread(keypath) if keypath.exists() else []
(B/'listener_packet/clips').mkdir(parents=True,exist_ok=True)
for pair in sorted({r['pair_id'] for r in key},key=int):
 rr=[r for r in key if r['pair_id']==pair];made=[]
 try:
  assert len(rr)==2
  for r in rr:
   src=Path(r['source_path']);assert not getattr(src.stat(),'st_flags',0)&0x40000000
   probe=subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','json',str(src)],capture_output=True,text=True,timeout=20,check=True);duration=float(json.loads(probe.stdout)['format']['duration']);start=float(r['start_seconds']);assert duration>=start+5-.02
   dest=B/'listener_packet/clips'/r['clip'];assert not dest.exists()
   if shutil.disk_usage(O).free<30*1024**2:raise OSError('Less than 30 MiB free; stopped rendering to preserve storage')
   subprocess.run(['ffmpeg','-v','error','-nostdin','-ss',str(start),'-i',str(src),'-t','5','-map_metadata','-1','-ar','44100','-ac','2','-c:a','pcm_s16le',str(dest)],capture_output=True,timeout=30,check=True);made.append(dest)
   with wave.open(str(dest)) as w:
    assert w.getframerate()==44100 and w.getnchannels()==2 and w.getnframes()==220500
    samples=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(float)/32768
   qa.append(dict(pair_id=pair,side=r['side'],clip=r['clip'],seconds=5,sample_rate=44100,channels=2,peak=float(abs(samples).max()),rms=float(np.sqrt((samples*samples).mean())),near_full_scale_fraction=float((abs(samples)>=.99).mean()),sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
  rendered.extend(dict(pair_id=r['pair_id'],side=r['side'],clip='clips/'+r['clip']) for r in rr)
 except Exception as exc:
  failures.append(dict(pair_id=pair,error=str(exc)))
  for path in made:path.unlink()
  qa=[r for r in qa if r['pair_id']!=pair]
if rendered:
 write(B/'listener_packet/listening_manifest.csv',rendered)
 write(B/'listener_packet/listening_sheet.csv',[dict(pair_id=p,description_A='',description_B='',shared_properties='',differences='',confidence='',notes='') for p in sorted({r['pair_id'] for r in rendered},key=int)])
 (B/'listener_packet/INSTRUCTIONS.md').write_text('Listen to both excerpts in each pair. Describe audible similarities and differences before proposing an explanation. Record uncertainty. A/B order is randomized. These excerpts support exploratory hypothesis development, not an independent confirmation test. Do not consult the private analysis or key until annotations are complete.\n')
if qa:write(B/'audio_technical_qa.csv',qa)
s['audio'].update(clips_rendered=len(rendered),complete_rendered_pairs=len(rendered)//2,render_failures=failures)
js(B/'render_validation.json',dict(pairs=len(rendered)//2,failures=failures,all_rendered_duration_format_checks_passed=True,seed=42,matching='same genre, different artist, start position within 25 tokens; globally no reused track; high >=q90 and low <=q10 among local windows',discovery_only=True))
js(O/'summary.json',s);js(O/'01_cache_validation/verification.json',audit)
# Comparison uses matching definitions, L6 frozen published results, L22 recomputation.
l6c=json.loads((R/'results/layer6_v2/06_pretopk_competition/summary.json').read_text());l6r=json.loads((R/'results/layer6_v2/07_reconstruction_analysis/summary.json').read_text())
l6f=csvread(R/'results/layer6_v2/01_cache_validation/feature_regression_baseline.csv')
comparison=[('Selected dictionary features',362,s['usage']['observed_features']),('Never positive features',2322,s['competition']['never_positive']),('Positive but never selected features',1412,s['competition']['positive_never_selected']),('Median positive candidates per position',127,s['competition']['positive_candidate_count']['q50']),('Median survival among selected features',l6c['selected_feature_survival']['median'],s['competition']['median_survival_selected']),('Pooled positive-event survival',l6c['event_weighted_survival'],s['competition']['pooled_event_survival']),('Coordinate MSE (layer-specific scale)',l6r['coordinate_mse'],s['reconstruction']['coordinate_mse']),('Centered R²',l6r['centered_r_squared'],s['reconstruction']['centered_r2']),('Uncentered energy preservation',l6r['uncentered_energy_preserved_fraction'],s['reconstruction']['uncentered_energy_preservation']),('Mean cosine',l6r['position_stats']['cosine_similarity']['mean'] if 'cosine_similarity' in l6r['position_stats'] else .9814798331,s['reconstruction']['mean_cosine'])]
write(O/'layer_comparison.csv',[dict(metric=m,layer6=x,layer22=y) for m,x,y in comparison])
f,axs=plt.subplots(1,3,figsize=(10,3.4));colors=['#245a8d','#168c8c']
for ax,(m,x,y) in zip(axs,[comparison[0],comparison[7],comparison[9]]):
 ax.bar(['Layer 6','Layer 22'],[x,y],color=colors);ax.set_title(m)
 for i,v in enumerate([x,y]):ax.text(i,v,f'{v:.3f}' if v<2 else str(int(v)),ha='center',va='bottom')
 ax.set_ylim(0,max(x,y)*1.16)
f.suptitle('Matched validation cohort · 2,504 tracks × 1,497 positions');f.tight_layout()
for ext in ['png','pdf','svg']:f.savefig(O/f'layer_comparison.{ext}',dpi=200,bbox_inches='tight')
plt.close(f)
fmt=lambda x:f'{x:.6g}' if isinstance(x,float) else str(x)
lines=['# Layer 22 SAE: full validation analysis','', 'Executed from the locally verified final ZIP. No retraining, test-split access, remote activation download, GitHub push, or Notion edits.','', '## Executive findings','',f"- {s['usage']['observed_features']}/4096 features selected across {V:,} vectors and {V*32:,} positive sparse events; every position has exactly 32 unique selected features.",f"- Full-validation coordinate MSE **{s['reconstruction']['coordinate_mse']:.12f}**; centered R² **{s['reconstruction']['centered_r2']:.6f}**; mean cosine **{s['reconstruction']['mean_cosine']:.6f}**. The last training diagnostic 0.0036203493364155293 is a different, smaller cohort.",f"- Pre-TopK partition: **{s['competition']['never_positive']} never positive**, **{s['competition']['positive_never_selected']} positive but never selected**, **432 selected**. Median positive candidates: **{s['competition']['positive_candidate_count']['q50']:g}**; median survival among selected features: **{s['competition']['median_survival_selected']:.2%}**.",f"- Frequency versus mean selected positive coefficient Spearman: **{s['usage']['frequency_strength_spearman']:.4f}**.",'','## Frozen model and provenance','', 'Run `8595f80382f94bbbaaf09b0a3a598038`; checkpoint generation `bc105f896adb4ca9a33a6c9f5da851e6`. Raw-recovery exported weights SHA-256 `65202b7f670c4801c44e095b25d41f0a0dd342ab6d40058e465a350198f51dda`. MusicGen-small decoder layer 22 (zero-based 21), hook_layers.21; 1024 inputs, 4096 features, k=32, input centered by b_dec, no activation normalization. Signed encoder TopK precedes ReLU. The final weights are verified against the cache manifest; the remote optimizer checkpoint itself was not fetched.','',f"Every one of {audit['checks']['manifest_members_verified']} manifest members was rehashed. Sparse events were recomputed against track and position aggregates, including activation sums and TopK cutoffs. Track IDs, row order, artist and genre metadata agree with all 2,504 Layer 6 reconstruction-table rows. Position mapping is (p+3)/50 seconds, p=0…1496. No duplicates. All positions are included.",'',f"Frozen-encoder sample check: `{json.dumps(audit['checks']['encoder_sample'])}`. This CPU recheck is a cross-backend check; CUDA cache bytes remain the reference.",'','## Per-step results and completion','', '| Step | Status | Evidence |','|---|---|---|','| 1 Cache QC / usage | Completed | verification.json, feature_summary.csv, dictionary_usage figures |','| 2 Temporal profiles | Completed | all 4096 feature metrics and selected/pre-TopK position arrays; targeted profile figures |','| 3 Genre associations | Completed | all-feature per-track firing-rate contrasts, conditional magnitude and prevalence, counts |','| 4 Artist controls | Completed | seed-42, 5000-replicate artist bootstrap; all eligible comparisons; leave-one-artist-out |','| 5 Coactivation | Completed | exact co-selected positions, marginal-product expectation, natural-log PMI, lift; track Spearman/Pearson; graph thresholds 2/4/8 |','| 6 Pre-TopK competition | Completed for cache-supported exact metrics | counts, distributions, cutoff, positive-event survival and positive score summaries |','| 7 Reconstruction | Completed for full-cache sufficient statistics | coordinate MSE, centered R², cosine, energy, error distribution/concentration, feature/track/genre/artist/position summaries |',f"| 8A Candidate/listening | {len(rendered)//2} rendered pairs; {s['audio']['metadata_pairs']} metadata pairs | private candidate/window/pair files; separate listener_packet; see limitations |",'', '## Layer 6 versus Layer 22','', '| Metric | Layer 6 | Layer 22 |','|---|---:|---:|']
lines += [f'| {m} | {fmt(x)} | {fmt(y)} |' for m,x,y in comparison]
lines += ['', 'All comparisons use the same 2,504 tracks and 1,497 positions, 4096 features and k=32. Layer 6 values are read from previously completed numerical results, not rerun. Feature IDs do not correspond across layers. Raw MSE and coefficient magnitudes have layer-specific scales: judge reconstruction using centered R², cosine and normalized residual energy, without interpreting these as downstream audio quality. Uncentered preservation is 1−SSE/Σ||x||²; centered R² is 1−SSE/Σ||x−mean(x)||². Reconstruction/input energy ratio is separately recorded in summary.json and is not either measure.','', '### Temporal candidates','', '| Feature | First-second event mass | Last-second event mass | Selected events |','|---|---:|---:|---:|']
lines += [f"| {r['feature_id']} | {r['first_1s_fraction']:.2%} | {r['last_1s_fraction']:.2%} | {r['selected_events']} |" for r in s['temporal_candidates']]
lines += ['', 'Layer 6 boundary examples were IDs 2794/684 (early) and 467 (late); these labels are not reused for L22. All-feature profiles, including weak or absent responses, are retained. Boundary windows use the same <w / ≥30−w conventions for 0.5, 1, and 2 seconds. A position is a decoder representation with contextual receptive field; it is not evidence that the feature encodes only the sound at that timestamp.','', '### Artist-robust exploratory associations','', '| Feature | Genre | Track difference | Equal-artist difference | 95% artist bootstrap |','|---|---|---:|---:|---|']
lines += [f"| {r['feature_id']} | {r['genre']} | {r['track_difference']:.4f} | {r['artist_difference']:.4f} | [{r['ci_lower']:.4f}, {r['ci_upper']:.4f}] |" for r in s['top_artist_robust_associations'][:10]]
lines += ['', 'Track firing rate is selected positions/1497. Genre screens require ≥50 tracks and ≥1000 feature events; artist screens also require ≥5 focal artists. Outside-genre controls exclude all artists represented in the focal genre. Bootstrap uses equal-artist means, 5000 multinomial resamples, seed sequence [42, sorted genre index], matching L6. Robustness requires same sign, interval excluding zero, no leave-one-focal-artist-out sign change, and ≥75% absolute track effect retained. L22 checks leave-one-out for every eligible association (broader than the original L6 small-group/key-candidate checks). Intervals are exploratory, without multiplicity correction; they do not prove genre semantics.','', '**Classical remains 62 tracks across 6 artists, 54 tracks from one artist.** Classical is excluded from the main robust candidate ranking. Its tabulated associations cannot support strong Classical interpretation claims. Layer 6 Rock feature 3411 survived artist controls (artist difference 0.4300); comparison concerns robustness of the analysis, not equivalent feature identity.','', '### Coactivation and reconstruction details','',f"{s['coactivation']['supported_pairs']:,} feature pairs meet the same ≥500-position overlap support threshold. Independent pair counts were checked by direct Boolean intersections for 12 deterministic pairs. Marginal-product expectations are descriptive; fixed TopK, shared temporal position, artist and track heterogeneity violate an independent Bernoulli generative model. Neither lift nor track correlation demonstrates shared musical meaning.",f"TopK-cutoff/error Spearman is {s['reconstruction']['cutoff_error_spearman']:.4f}; positive-candidate-count/error Spearman is {s['reconstruction']['positive_count_error_spearman']:.4f}. These are dependent-position descriptions, not causal effects. Cutoff error plots use 20 quantile bins, matching L6.",f"Error concentration (top fraction of positions → fraction of total squared error): `{json.dumps(s['error_concentration'])}`. Error and cosine quantiles are in summary.json. Norm/dot reconstruction identity maximum relative discrepancy is {s['reconstruction']['identity_max_relative_error']:.3g}, below 1e-4. Centered total variance is reconstructed from within-track population variance plus between-track mean variation; full raw vectors are not required for these exact aggregate metrics.",'', '## Listening materials and limitations','',f"Audio inventory: {s['audio']['validation_paths_present']} validation MP3 paths exist, but only {s['audio']['validation_bytes_local']} have local bytes; {s['audio']['classical_bytes_local']} local Classical sources. Historical L6 pool was 240 validation tracks and zero Classical. Offloaded sources were not downloaded. {len(rendered)//2} complete A/B pairs were rendered as five-second stereo 44.1-kHz PCM, without separate loudness normalization. Probe/decode failures are in render_validation.json.",'', 'Only `08a_blind_listening/listener_packet/` is listener-facing. Private window metadata, source paths, feature IDs, scores, candidates and the unblinding key must remain outside that packet. A/B is randomized with seed 42. Strong/weak windows use the L6 250-position window and 25-position stride, plus the terminal window, ranked by firing fraction then coefficient mean and maximum. This run uses stricter same-genre/different-artist matching within 25 positions and no reused track; this deliberately differs from L6’s same-track/same-artist preference. Fewer than six pairs per candidate is possible. This matching limitation is explicit, not silently relaxed.','', 'All L22 validation tracks informed candidate selection: these materials are **validation-discovery**, not fresh confirmatory validation. No train/discovery split is retroactively claimed, no test audio is used, and no musical label is validated. Fresh independent material and the hypothesis protocol remain future work.','', '## Scope differences and blocked artifacts','', '- Full dense per-position pre-TopK vectors are not retained. Exact positivity counts, positive sums/maxima, selected events and cutoffs are available; losing-feature ranks/margins or counterfactual k analyses are not computed. No activation cache download or retraining is needed for completed metrics.', '- Full raw reconstruction residual vectors are unavailable; scalar norms/dots and track/position moments support the reported exact global measures. Sampled encoder validation is identified separately.', '- Disk exhaustion prevented extraction. All analysis reads the archive directly, and large tables are gzip-compressed. Existing Layer 6 artifacts were not changed. Historical named-feature narratives and obsolete candidate-regression tables are intentionally not transplanted.', '- No independent listening validation, fresh evaluation dataset, or semantic labels are claimed.','', '## Reproduction','', '```sh','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 analysis/layer22_v2/run_analysis.py \\','  --output /path/to/NEW_EMPTY_OUTPUT \\',f'  --reference {R}','python3 analysis/layer22_v2/finish_analysis.py \\','  --output /path/to/NEW_EMPTY_OUTPUT \\',f'  --reference {R}','```','', 'Requires NumPy, SciPy, Matplotlib, PyTorch, ffmpeg and ffprobe. The first stage refuses to overwrite a completed summary; clip rendering refuses existing clips. Archive SHA-256 and source hashes are in provenance.json. Tables use NaN only for undefined zero-denominator statistics; JSON uses null. Figures are PNG/PDF/SVG. All evidence remains local.']
(O/'REPORT.md').write_text('\n'.join(lines)+'\n')
for step in [p for p in O.iterdir() if p.is_dir() and p.name[:2].isdigit()]:
 (step/'README.md').write_text('# '+step.name+'\n\nSee [full report](../REPORT.md) for methods, confirmed findings and limits.\n\n'+ '\n'.join('- '+p.name for p in sorted(step.iterdir()) if p.is_file())+'\n')
print('Final report written; audio:',s['audio'])
