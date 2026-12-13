"""Correct pandas Series.flags metadata collision without rerunning inference.
Usage: python correct_clap_flags.py STEERING.zip CLAP.zip OUTPUT_DIRECTORY
Requires numpy and pandas. Original archives are never modified.
"""
import sys, hashlib, json, zipfile, io
from pathlib import Path
import pandas as pd
import numpy as np
source, original, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=False)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''): h.update(chunk)
    return h.hexdigest()
with zipfile.ZipFile(original) as z, zipfile.ZipFile(source) as s:
    p=json.loads(z.read('plan.json'))
    assert sha(source)==p['source_sha256']
    manifest=json.loads(z.read('bundle_manifest.json'))['files']
    for name, entry in manifest.items():
        data=z.read(name)
        assert len(data)==entry['bytes'] and hashlib.sha256(data).hexdigest()==entry['sha256']
    rec=pd.read_csv(s.open('recordings.csv'),keep_default_na=False)
    assert len(rec)==144 and not rec.duplicated(['block','direction']).any()
    lookup=rec.set_index(['block','direction'])['flags'].to_dict()
    assert sum(bool(v) for v in lookup.values())==25
    for name in ['recording_index.csv','all_text_scores.csv','all_margin_deltas.csv','embedding_drift.csv','prompt_adherence.csv']:
        frame=pd.read_csv(z.open(name),keep_default_na=False)
        frame['flags']=[('' if d=='baseline' else lookup[(b,d)]) for b,d in zip(frame.block,frame.direction)]
        frame.to_csv(OUT/name,index=False)
    (OUT/'plan.json').write_bytes(z.read('plan.json'))
df=pd.read_csv(OUT/'all_margin_deltas.csv',keep_default_na=False)
variants=['rms_matched','raw_resampled']
direction=[]; matched=[]; group=[]; targets=[]
for subset,sub in [('all',df),('unflagged',df[df['flags']==''])]:
 for keys,g in sub.groupby(['variant','layer','kind','direction','contrast'],sort=True):
  variant,layer,kind,d,contrast=keys; vals=g.delta_margin.to_numpy(); direction.append({'subset':subset,'variant':variant,'layer':layer,'kind':kind,'direction':d,'contrast':contrast,'n_blocks':len(g),'median_delta':np.median(vals),'mean_delta':np.mean(vals),'positive_count':int((vals>0).sum()),'negative_count':int((vals<0).sum()),'min_delta':min(vals),'max_delta':max(vals)})
 for (variant,layer,kind,contrast),g in sub.groupby(['variant','layer','kind','contrast'],sort=True):
  meds=g.groupby('direction').delta_margin.median(); group.append({'subset':subset,'variant':variant,'layer':layer,'kind':kind,'contrast':contrast,'n_directions':len(meds),'n_recordings':len(g),'median_of_direction_medians':meds.median(),'median_abs_direction_median':meds.abs().median()})
 for feature in [c for c in p['cases'] if c['kind']=='purposive']:
  d=feature['direction']; layer=feature['layer']; ctrl=next(c['direction'] for c in p['cases'] if c['kind']=='matched_random' and c['matched_reference']==d)
  for name,c in p['contrasts'].items():
   if d not in c['features']: continue
   for mode in variants:
    v=sub[(sub.variant==mode)&(sub.contrast==name)&(sub.layer==layer)]
    target=v[v.direction==d].set_index('block').delta_margin; control=v[v.direction==ctrl].set_index('block').delta_margin; common=target.index.intersection(control.index); diff=target.loc[common]-control.loc[common]
    matched.append({'subset':subset,'variant':mode,'feature':d,'contrast':name,'matched_control':ctrl,'n_shared_blocks':len(common),'median_paired_target_minus_control':diff.median() if len(diff) else None,'target_wins':int((diff>0).sum())})
    # Compare only common blocks for each null direction. A missing target never becomes zero.
    for nd in v[v.kind=='random_residual'].direction.unique():
     null=v[v.direction==nd].set_index('block').delta_margin; joint=target.index.intersection(null.index); diffn=target.loc[joint]-null.loc[joint]
     targets.append({'subset':subset,'variant':mode,'feature':d,'contrast':name,'random_direction':nd,'n_shared_blocks':len(joint),'median_paired_target_minus_null':diffn.median() if len(diffn) else None,'target_wins':int((diffn>0).sum())})
pd.DataFrame(direction).to_csv(OUT/'direction_contrast_summary.csv',index=False); pd.DataFrame(group).to_csv(OUT/'group_contrast_summary.csv',index=False); pd.DataFrame(matched).to_csv(OUT/'matched_control_comparisons.csv',index=False); pd.DataFrame(targets).to_csv(OUT/'random_direction_comparisons.csv',index=False)

receipt={'original_clap_zip_sha256':sha(original),'source_steering_zip_sha256':sha(source),'correction':'Replace pandas Series.flags metadata with actual source quality flags; recompute summaries using frozen worker logic. No model inference, audio generation, or score changes. Original archives unchanged.','n_flagged':25,'n_unflagged':119,'files':{q.name:{'sha256':sha(q),'bytes':q.stat().st_size} for q in sorted(OUT.iterdir()) if q.is_file()}}
(OUT/'correction_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
