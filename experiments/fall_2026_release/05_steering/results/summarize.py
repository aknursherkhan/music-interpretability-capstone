"""Summarize frozen screen; descriptive statistics, no hypothesis tests."""
import csv,json,sys,itertools
from pathlib import Path
import numpy as np
ROOT=Path(sys.argv[1]);plan=json.loads((ROOT/'plan.json').read_text());scales=plan['descriptor_scales'];features={f['code']:f for f in plan['features']}
def write(p,rows):
 if not rows:return
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def median(x):return float(np.median(x)) if len(x) else None
def cosine(a,b):
 n=np.linalg.norm(a)*np.linalg.norm(b);return float(np.dot(a,b)/n) if n>1e-12 else None
rows=[];activ=[]
for b in plan['blocks']:
 for c in plan['cases']:
  p=ROOT/'blocks'/b['id']/c['direction'];r=p/'receipt.json'
  if not (p/'complete.json').is_file():continue
  q=json.loads(r.read_text());row=dict(block=b['id'],prompt=b['name'],seed=b['seed'],layer=c['layer'],direction=c['direction'],kind=c['kind'],matched_reference=c.get('matched_reference'),dose=c['dose'],flags=q['quality']['gross_flags'],elapsed_seconds=q['elapsed_seconds'],mean_token_entropy=float(np.mean([v['entropy_bits'] for v in q['token_stats']])))
  row.update({'raw_'+k:v for k,v in q['quality'].items() if isinstance(v,(int,float))});row.update({'descriptor_'+k:v for k,v in q['descriptors'].items()});row.update({'baseline_'+k:v for k,v in q['baseline_descriptors'].items()});row.update({'delta_'+k:v for k,v in q['descriptor_delta'].items()});rows.append(row)
  for a in csv.DictReader((p/'activation_effects.csv').open()):activ.append(dict(block=b['id'],direction=c['direction'],kind=c['kind'],layer=c['layer'],flags=row['flags'],**a))
write(ROOT/'recordings.csv',rows);write(ROOT/'all_activation_effects.csv',activ)
summary=[]
for c in plan['cases']:
 for view in ('all','unflagged'):
  group=[r for r in rows if r['direction']==c['direction']]; subset=[r for r in group if view=='all' or not r['flags']];valid=[r for r in subset if all(r.get('delta_'+k) is not None for k in scales) and r['descriptor_active_frame_fraction']>=.1 and r['baseline_active_frame_fraction']>=.1]
  vec=[np.array([r['delta_'+k]/s for k,s in scales.items()]) for r in valid]; pairs=[(cosine(a,b),x['prompt']==y['prompt']) for (a,x),(b,y) in itertools.combinations(zip(vec,valid),2)]
  z=dict(direction=c['direction'],kind=c['kind'],layer=c['layer'],view=view,n_completed=len(group),n_flagged=sum(bool(r['flags']) for r in group),n_used=len(valid),median_shape_shift=median([np.linalg.norm(v) for v in vec]),median_pairwise_cosine=median([v for v,_ in pairs if v is not None]),median_cross_prompt_cosine=median([v for v,same in pairs if v is not None and not same]),median_within_prompt_cosine=median([v for v,same in pairs if v is not None and same]),median_rms_change=median([r['delta_rms_dbfs'] for r in subset]))
  for k in scales:z['median_delta_'+k]=median([r['delta_'+k] for r in valid]);z['sign_agreement_'+k]=None if not valid else max(sum(r['delta_'+k]>0 for r in valid),sum(r['delta_'+k]<0 for r in valid))/len(valid)
  summary.append(z)
write(ROOT/'direction_summary.csv',summary)
groups=[]
for l in (6,22):
 for kind in ('purposive','matched_random','random_residual'):
  for view in ('all','unflagged'):
   x=[r for r in summary if r['layer']==l and r['kind']==kind and r['view']==view];groups.append(dict(layer=l,kind=kind,view=view,n_directions=len(x),n_with_results=sum(r['n_completed']>0 for r in x),n_completed=sum(r['n_completed'] for r in x),n_flagged=sum(r['n_flagged'] for r in x),median_direction_shape_shift=median([r['median_shape_shift'] for r in x if r['median_shape_shift'] is not None]),median_direction_pairwise_cosine=median([r['median_pairwise_cosine'] for r in x if r['median_pairwise_cosine'] is not None]),median_direction_cross_prompt_cosine=median([r['median_cross_prompt_cosine'] for r in x if r['median_cross_prompt_cosine'] is not None])))
write(ROOT/'group_summary.csv',groups)
(ROOT/'summary_status.json').write_text(json.dumps(dict(completed=len(rows),expected=len(plan['blocks'])*len(plan['cases']),complete=len(rows)==len(plan['blocks'])*len(plan['cases']),note='Descriptive; selected prompts/seeds, four directions/group/layer; no confirmatory p-values. Pairwise cosines are dependent. Report all flags and missing descriptors.'),indent=2)+'\n')
