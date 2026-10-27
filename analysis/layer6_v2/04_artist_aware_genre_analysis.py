#!/usr/bin/env python3
"""Step 4 only: equal-artist genre comparisons on the definitive validation cache.

Rules are fixed before ranking: >=50 tracks, >=5 artists; >=1000 events for
main screen. Bootstrap every supported/activity-eligible pair, plus all named
supported candidates. Robust = same sign, interval excludes zero, no small-group
LOAO sign flip, and >=75% absolute track effect retained. Attenuated = those
stability conditions hold but <75% retained. Otherwise unstable; unsupported
pairs are not assessable. No multiplicity-adjusted or causal inference.
"""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/capstone-step4-mpl')
import argparse
import csv
import hashlib
import json
import platform
import warnings
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / 'data/validation-cache/l6-4x-k32-definitive-validation-cache'
PRIOR = [ROOT / 'outputs/layer6_v2' / p for p in
         ['01_cache_validation', '02_temporal_analysis', '03_track_genre_analysis']]
OUT_DEFAULT = ROOT / 'outputs/layer6_v2/04_artist_aware_genre_analysis'
SEED, REPS = 42, 5000
BLUE, TEAL, ORANGE, GRAY = '#245a8d', '#168c8c', '#d9822b', '#737373'
KEYS = [(2646,'Classical'),(3370,'Classical'),(2646,'Old-Time / Historic'),
        (1744,'Old-Time / Historic'),(3411,'Rock'),(1858,'Classical'),
        (4086,'Classical'),(3563,'Classical'),(1751,'Rock'),(1751,'Classical'),
        (442,'Classical'),(442,'Old-Time / Historic'),(4086,'Rock'),(3411,'Electronic')]
DELTA = 'firing_rate_difference_in_minus_out'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.hashsalt':'capstone-step4'})

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576), b''): h.update(b)
    return h.hexdigest()

def read(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))

def write(out,name,rows):
    assert rows, name
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def snapshot():
    return {str(p.relative_to(ROOT)):sha(p) for d in PRIOR for p in sorted(d.rglob('*')) if p.is_file()}

def stats(x):
    n=np.isfinite(x).sum(0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return n,np.nanmean(x,axis=0),np.nanmedian(x,axis=0),np.nanstd(x,axis=0,ddof=1)

def aggregate(x,indices,binary=False):
    if binary: return np.stack([(x[ix]>0).any(0).astype(float) for ix in indices])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.stack([np.nanmean(x[ix],axis=0) for ix in indices])

def savefig(out,fig,stem):
    fig.tight_layout()
    for ext in ['png','pdf','svg']:
        meta={'Date':None} if ext=='svg' else ({'CreationDate':None,'ModDate':None} if ext=='pdf' else {})
        fig.savefig(out/f'{stem}.{ext}',dpi=200,bbox_inches='tight',metadata=meta)
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=OUT_DEFAULT)
    args=parser.parse_args();out=args.output.resolve()
    assert out not in PRIOR and not out.is_relative_to(CACHE)
    out.mkdir(parents=True,exist_ok=True)
    print('Starting validation and prior-output hash snapshot', flush=True)
    before=snapshot()
    # Explicit input allowlist: no dataset discovery or test paths.
    m=read(CACHE/'track_metadata.csv')
    assert len(m)==2504 and [int(r['row']) for r in m]==list(range(2504))
    assert len({r['track_id'] for r in m})==2504
    assert all(r['artist_id'].strip() and r['genre_top'].strip() and r['group'].startswith('validation/') for r in m)
    c,s,x=[np.load(CACHE/f'track_feature_{n}.npy',mmap_mode='r',allow_pickle=False) for n in ['count','sum','max']]
    for a in (c,s,x): assert a.shape==(2504,4096) and not a.flags.writeable and np.isfinite(a).all() and (a>=0).all()
    assert (c<=1497).all() and np.array_equal(c==0,s==0) and np.array_equal(c==0,x==0)
    events=c.sum(axis=0,dtype=np.uint64);assert int(events.sum())==119951616
    audit=json.loads((PRIOR[0]/'verification.json').read_text())
    assert audit['all_checks_passed'] and audit['recorded_postrun']['split']=='validation'
    baseline=read(PRIOR[0]/'feature_regression_baseline.csv')
    assert all(int(float(r['activation_count']))==events[int(r['feature_id'])] for r in baseline)
    # Load every Step 3 CSV/JSON; figures/audio are only hashed for preservation.
    loaded={p.name:read(p) for p in sorted(PRIOR[2].glob('*.csv'))}
    for rows in loaded.values(): assert rows and all(None not in r and all(v is not None for v in r.values()) for r in rows)
    json.loads((PRIOR[2]/'provenance.json').read_text())
    old=loaded['genre_track_metric_statistics_all.csv']
    oldmap={(int(r['feature_id']),r['genre']):r for r in old}
    artists=np.array([r['artist_id'] for r in m]);genres=np.array([r['genre_top'] for r in m]);names=sorted(set(genres))
    assert len(oldmap)==4096*len(names)
    candidates=set(KEYS)|{(int(r['feature_id']),r['genre']) for r in loaded['old_candidate_feature_metric_comparison.csv']}
    metrics={'firing_rate':c.astype(float)/1497,
             'mean_positive_activation':np.divide(s,c,out=np.full(c.shape,np.nan),where=c>0),
             'maximum_activation':np.asarray(x,dtype=float),'total_activation':np.asarray(s,dtype=float)}
    allrows=[];support=[];membership=[];groups={};boot=[];loo=[];loo_details=[]
    for gi,g in enumerate(names):
        mask=genres==g;ain=sorted(set(artists[mask]));rawout=set(artists[~mask]);aout=sorted(rawout-set(ain));overlap=rawout&set(ain)
        ii=[np.flatnonzero(mask & (artists==a)) for a in ain]
        oi=[np.flatnonzero((~mask)&(artists==a)) for a in aout]
        assert set(ain).isdisjoint(aout) and len(ain)+len(aout)==len(set(artists))
        supported=int(mask.sum())>=50 and len(ain)>=5
        sr={'genre':g,'n_tracks':int(mask.sum()),'n_artists_in':len(ain),'n_artists_out':len(aout),
            'n_outside_artists_before_exclusion':len(rawout),'n_overlap_artists_excluded_from_outside':len(overlap),
            'n_outside_tracks_excluded':int(((~mask)&np.isin(artists,list(overlap))).sum()),
            'tracks_per_in_artist_min':min(map(len,ii)),'tracks_per_in_artist_median':float(np.median(list(map(len,ii)))),
            'tracks_per_in_artist_max':max(map(len,ii)),'supported':supported,'small_artist_count_flag':len(ain)<10}
        support.append(sr)
        for a,ix in zip(ain,ii): membership.append({'genre':g,'artist_id':a,'n_tracks':len(ix),'also_has_other_genres':a in overlap})
        assert sum(map(len,ii))==mask.sum()
        previous=next(r for r in loaded['genre_support.csv'] if r['genre']==g)
        assert int(previous['number_of_tracks'])==mask.sum() and int(previous['number_of_unique_artists'])==len(ain)
        ag={k:(aggregate(v,ii),aggregate(v,oi)) for k,v in metrics.items()}
        ag['binary_prevalence']=(aggregate(c,ii,True),aggregate(c,oi,True))
        groups[g]=(ain,aout,ag['firing_rate'][0],ag['firing_rate'][1])
        summaries={k:(stats(v[0]),stats(v[1])) for k,v in ag.items()}
        # Reproduce Step 3 firing-rate means before using them as comparator.
        assert np.allclose(metrics['firing_rate'][mask].mean(0),[float(oldmap[(f,g)]['firing_rate_mean_in']) for f in range(4096)],atol=1e-12)
        assert np.allclose(metrics['firing_rate'][~mask].mean(0),[float(oldmap[(f,g)]['firing_rate_mean_out']) for f in range(4096)],atol=1e-12)
        grows=[]
        for f in range(4096):
            r={'feature_id':f,'genre':g,'n_tracks_in':int(mask.sum()),'n_artists_in':len(ain),'n_artists_out':len(aout),
               'supported':supported,'small_artist_count_flag':len(ain)<10,'global_selected_events':int(events[f]),
               'activity_eligible':bool(events[f]>=1000),'step3_track_difference':float(oldmap[(f,g)][DELTA])}
            for k,(si,so) in summaries.items():
                ni,mi,mdi,sdi=[v[f] for v in si];no,mo,mdo,sdo=[v[f] for v in so]
                with np.errstate(invalid='ignore',divide='ignore'):
                    pooled=((ni-1)*sdi**2+(no-1)*sdo**2)/(ni+no-2)
                    d=(mi-mo)/np.sqrt(pooled) if ni>1 and no>1 and pooled>0 else np.nan
                r.update({f'{k}_n_in_defined':int(ni),f'{k}_n_out_defined':int(no),f'{k}_mean_in':mi,f'{k}_mean_out':mo,
                          f'{k}_median_in':mdi,f'{k}_median_out':mdo,f'{k}_difference_in_minus_out':mi-mo,
                          f'{k}_median_difference_in_minus_out':mdi-mdo,f'{k}_cohens_d':d})
            grows.append(r)
        allrows.extend(grows)
        fs=[f for f in range(4096) if supported and (events[f]>=1000 or (f,g) in candidates)]
        if fs:
            vi,vo=ag['firing_rate'];rng=np.random.default_rng(np.random.SeedSequence([SEED,gi]))
            # Multinomial counts are exactly artist resampling with replacement;
            # same draws across features preserve their within-replicate dependence.
            wi=rng.multinomial(len(ain),np.full(len(ain),1/len(ain)),size=REPS)/len(ain)
            wo=rng.multinomial(len(aout),np.full(len(aout),1/len(aout)),size=REPS)/len(aout)
            diffs=wi@vi[:,fs]-wo@vo[:,fs]
            q=np.quantile(diffs,[.025,.975],axis=0)
            assert np.isfinite(diffs).all() and (q[0]<=q[1]).all() and (q>=-1-1e-12).all() and (q<=1+1e-12).all()
            for j,f in enumerate(fs):
                obs=grows[f][DELTA]
                boot.append({'feature_id':f,'genre':g,'n_artists_in':len(ain),'n_artists_out':len(aout),
                             'observed_difference':obs,'bootstrap_mean_difference':float(diffs[:,j].mean()),
                             'interval_lower':q[0,j],'interval_upper':q[1,j],
                             'fraction_positive':float((diffs[:,j]>0).mean()),'fraction_negative':float((diffs[:,j]<0).mean()),
                             'fraction_observed_direction':float((diffs[:,j]*np.sign(obs)>0).mean()),'seed':SEED,'replicates':REPS})
                if len(ain)<=10 or (f,g) in candidates:
                    vals=(vi[:,f].sum()-vi[:,f])/(len(ain)-1)-vo[:,f].mean()
                    # Independent deletion check, outside stays fixed.
                    assert all(np.isclose(vals[k],np.delete(vi[:,f],k).mean()-vo[:,f].mean(),atol=1e-12) for k in range(len(ain)))
                    k=int(np.argmax(np.abs(vals-obs)))
                    loo.append({'feature_id':f,'genre':g,'n_artists_in':len(ain),'original_difference':obs,
                                'min_leave_one_out_difference':float(vals.min()),'max_leave_one_out_difference':float(vals.max()),
                                'sign_ever_flips':bool(np.any(vals*obs<0)), 'touches_or_crosses_zero':bool(np.any(vals*obs<=0)),
                                'most_influential_omitted_artist_id':ain[k],'difference_after_that_omission':float(vals[k]),
                                'max_absolute_change':float(abs(vals[k]-obs))})
                    if (f,g) in candidates:
                        for a,v in zip(ain,vals):loo_details.append({'feature_id':f,'genre':g,'omitted_artist_id':a,'difference':float(v)})
        print(f'{g}: tracks={mask.sum()}, artists={len(ain)}/{len(aout)}, excluded={len(overlap)}, bootstrapped={len(fs)}',flush=True)
    amap={(r['feature_id'],r['genre']):r for r in allrows};bmap={(r['feature_id'],r['genre']):r for r in boot};lmap={(r['feature_id'],r['genre']):r for r in loo}
    robustness=[]
    for r in allrows:
        key=(r['feature_id'],r['genre'])
        if key not in bmap and key not in candidates:continue
        b=bmap.get(key);l=lmap.get(key);obs=r[DELTA];track=r['step3_track_difference'];ratio=abs(obs/track) if track else np.nan
        stable=b is not None and obs*track>0 and b['interval_lower']*b['interval_upper']>0 and (r['n_artists_in']>10 or (l is not None and not l['touches_or_crosses_zero']))
        status=('not assessable due to insufficient artist support' if not r['supported'] else
                'unstable / artist-driven' if not stable else 'robust to artist aggregation' if ratio>=.75 else 'attenuated but same direction')
        robustness.append({'feature_id':key[0],'genre':key[1],'requested_key_pair':key in KEYS,'previous_candidate':key in candidates,
                           'n_artists_in':r['n_artists_in'],'n_artists_out':r['n_artists_out'],
                           'step3_track_difference':track,'artist_difference':obs,'absolute_effect_retention':ratio,
                           'interval_lower':b['interval_lower'] if b else np.nan,'interval_upper':b['interval_upper'] if b else np.nan,
                           'fraction_observed_direction':b['fraction_observed_direction'] if b else np.nan,
                           'classification':status,'small_artist_count_flag':r['small_artist_count_flag']})
    ranked=sorted([r for r in robustness if amap[(r['feature_id'],r['genre'])]['activity_eligible'] and amap[(r['feature_id'],r['genre'])]['supported']],key=lambda r:(-abs(r['artist_difference']),r['genre'],r['feature_id']))
    for name,rows in [('artist_genre_support.csv',support),('artist_genre_track_counts.csv',membership),
                      ('artist_level_genre_statistics_all.csv',allrows),('artist_level_genre_statistics_supported.csv',[r for r in allrows if r['supported']]),
                      ('artist_cluster_bootstrap_firing_rate.csv',boot),('step3_effects_artist_robustness.csv',robustness),
                      ('key_step3_effects_artist_robustness.csv',[r for r in robustness if r['previous_candidate']]),
                      ('leave_one_artist_out_sensitivity.csv',loo),('leave_one_artist_out_details.csv',loo_details),
                      ('top_artist_firing_rate_effects.csv',ranked[:30])]:write(out,name,rows)
    # A: every supported activity-eligible pair, with only a few explicit labels.
    fig,ax=plt.subplots(figsize=(8,7))
    ax.scatter([r['step3_track_difference'] for r in ranked],[r['artist_difference'] for r in ranked],s=9,alpha=.35,color=BLUE,rasterized=True)
    lim=max(max(abs(r[k]) for r in ranked) for k in ['step3_track_difference','artist_difference'])*1.12
    ax.plot([-lim,lim],[-lim,lim],ls='--',color=GRAY,lw=1,label='Equal track and artist differences')
    ax.axhline(0,color=GRAY,lw=.5);ax.axvline(0,color=GRAY,lw=.5)
    labels=[next(r for r in ranked if (r['feature_id'],r['genre'])==k) for k in [(2646,'Classical'),(3411,'Rock'),(442,'Classical')]]
    changed=max(ranked,key=lambda r:abs(r['artist_difference']-r['step3_track_difference']))
    if changed not in labels:labels.append(changed)
    for r,offset in zip(labels,[(9,8),(9,-22),(9,-18),(-125,12)]):
        ax.annotate(f"{r['feature_id']} · {r['genre']}",(r['step3_track_difference'],r['artist_difference']),xytext=offset,textcoords='offset points',fontsize=8,arrowprops={'arrowstyle':'-','color':GRAY,'lw':.6})
    ax.set(xlabel='Step 3: mean track firing-rate difference (in − outside)',ylabel='Step 4: mean artist firing-rate difference (in − outside)',title=f'Artist aggregation and disjoint controls: {len(ranked):,} eligible pairs',xlim=(-lim,lim),ylim=(-lim,lim));ax.set_aspect('equal');ax.legend(loc='lower right',fontsize=8)
    savefig(out,fig,'figure_A_track_vs_artist_effects')
    # B: three requested pairs plus largest absolute attenuation among |track gap|>=.05.
    plotkeys=[(2646,'Classical'),(3411,'Rock'),(442,'Classical')]
    atten=sorted([r for r in ranked if abs(r['step3_track_difference'])>=.05],key=lambda r:abs(r['step3_track_difference'])-abs(r['artist_difference']),reverse=True)
    extra=next(r for r in atten if (r['feature_id'],r['genre']) not in plotkeys)
    plotkeys.append((extra['feature_id'],extra['genre']))
    fig,axes=plt.subplots(1,4,figsize=(14,4.7),sharey=True);rng=np.random.default_rng(SEED)
    for ax,(f,g) in zip(axes,plotkeys):
        ai,ao,vi,vo=groups[g]
        for pos,v,col in [(0,vi[:,f],ORANGE),(1,vo[:,f],TEAL)]:
            ax.scatter(pos+rng.uniform(-.15,.15,len(v)),v,s=12,alpha=.5,color=col)
            ax.plot([pos-.2,pos+.2],[v.mean()]*2,color='black',lw=2)
        r=amap[(f,g)]
        ax.set(xticks=[0,1],xticklabels=[f'In genre\n{len(ai)} artists',f'Outside\n{len(ao)} artists'],ylim=(-.03,1.03),title=f'{f} · {g}\nTrack Δ={r["step3_track_difference"]:+.3f}; artist Δ={r[DELTA]:+.3f}')
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Artist mean track firing rate');fig.suptitle('One point per artist; black bars show equal-artist means',y=1.02)
    savefig(out,fig,'figure_B_artist_distributions')
    fig,axes=plt.subplots(1,3,figsize=(12,4.3),sharey=True)
    for ax,f in zip(axes,[2646,3370,1858]):
        rows=[r for r in loo_details if r['feature_id']==f and r['genre']=='Classical']
        ax.scatter([r['difference'] for r in rows],range(len(rows)),color=BLUE,s=35)
        ax.axvline(amap[(f,'Classical')][DELTA],color=ORANGE,lw=1.5,label='All 6 artists')
        ax.set(yticks=range(len(rows)),yticklabels=[r['omitted_artist_id'] for r in rows],xlabel='Firing-rate difference after omission',title=f'Feature {f} · Classical')
        ax.grid(axis='x',alpha=.2);ax.legend(fontsize=8)
    axes[0].set_ylabel('Omitted in-genre artist ID');fig.suptitle('Classical leave-one-artist-out sensitivity; outside artists held fixed',y=1.02)
    savefig(out,fig,'figure_C_classical_leave_one_artist_out')
    assert before==snapshot(), 'Steps 1–3 changed'
    report=['# Step 4: Artist-aware genre analysis','',
      '## Motivation','Repeated tracks do not provide independent artist evidence. This analysis checks the Step 3 genre-associated firing-rate differences after collapsing repeated tracks and excluding overlapping artists from controls. Validation only; no later-stage analyses.',
      '## Artist handling and support',
      'For each focal genre, each artist contributes one equally weighted mean of their tracks in that genre. Outside artists are those with no focal-genre tracks; each contributes one mean across all their outside tracks, even if those tracks span several other genres. Multi-genre artists remain in the focal group but all of their outside tracks are excluded. Artists can appear in different genre analyses, so those comparisons are dependent. No artist is an independent unit on both sides of one contrast.',
      'Main support: at least 50 tracks and 5 in-genre artists. Groups with fewer than 10 artists are explicitly flagged as fragile. All 16 genres and all 4,096 features are retained in the full table. Main firing-rate screen and Figure A additionally require at least 1,000 global selected events. The per-artist track-count table records every artist-within-genre membership.',
      '## Metrics',
      'Firing rate: average of track selected count / 1,497. Conditional positive activation: average of defined per-track sum/count, retaining NaN when an artist has no defined tracks. Maximum and total activation: averages of per-track maximum and sum, respectively. Binary prevalence (reference only): artist fires at least once in any included track, then prevalence across artists; this can still depend on tracks per artist. Each metric reports defined artist sample sizes, means, medians, differences and descriptive pooled-sample Cohen’s d; zero/undefined pooled variance yields NaN. Conditional metrics can have fewer defined artists than group support.',
      '## Bootstrap and prespecified classifications',
      f'{REPS:,} artist-cluster bootstrap replicates, master seed {SEED}. Separate in/out multinomial draws resample artists with replacement; artist means stay fixed. Streams use SeedSequence([42, alphabetical genre index]); the same draws are used for all features within a genre. Every supported/activity-eligible pair and every supported named candidate is bootstrapped. Percentile 2.5–97.5% intervals are exploratory artist-cluster robustness intervals, not causal intervals or multiplicity-adjusted inference. Direction fractions are not p-values.',
      'Rules fixed in the script before ranking: unsupported → not assessable; otherwise same sign as Step 3, interval strictly excluding zero, and no zero crossing in leave-one-in-artist-out for groups with ≤10 artists are required for stability. Stable effects retaining ≥75% of the absolute Step 3 difference are robust to artist aggregation; stable smaller effects are attenuated but same direction. Others are unstable / artist-driven (a diagnostic label, not proof of artist causation). All eligible pairs are classified without filtering on the result. LOAO is computed for all eligible pairs with ≤10 artists and all named supported candidates; only in-genre artists are removed and the original outside group stays fixed.',
      '## Artist support','| Genre | Tracks | In artists | Outside artists | Overlap artists removed from outside |','|---|---:|---:|---:|---:|']
    report += [f"| {r['genre']} | {r['n_tracks']} | {r['n_artists_in']} | {r['n_artists_out']} | {r['n_overlap_artists_excluded_from_outside']} |" for r in support]
    report+=['','## Strongest artist-aware effects','| Feature / genre | Track Δ | Artist Δ | Bootstrap interval | Classification |','|---|---:|---:|---|---|']
    for r in ranked[:12]: report.append(f"| {r['feature_id']} / {r['genre']} | {r['step3_track_difference']:+.4f} | {r['artist_difference']:+.4f} | [{r['interval_lower']:+.4f}, {r['interval_upper']:+.4f}] | {r['classification']} |")
    report+=['','## All requested Step 3 pairs and prior candidates','| Feature / genre | Track Δ | Artist Δ | Retention | Classification |','|---|---:|---:|---:|---|']
    for r in robustness:
        if r['previous_candidate']:report.append(f"| {r['feature_id']} / {r['genre']} | {r['step3_track_difference']:+.4f} | {r['artist_difference']:+.4f} | {r['absolute_effect_retention']:.1%} | {r['classification']} |")
    report+=['','## Largest attenuations','Selected objectively by largest decrease in absolute effect among eligible pairs with |Step 3 Δ|≥0.05.','| Feature / genre | Track Δ | Artist Δ | Classification |','|---|---:|---:|---|']
    for r in atten[:8]:report.append(f"| {r['feature_id']} / {r['genre']} | {r['step3_track_difference']:+.4f} | {r['artist_difference']:+.4f} | {r['classification']} |")
    report+=['','## Classical leave-one-artist-out','| Feature | Original Δ | Omission min / max | Sign flips | Most influential omitted artist |','|---|---:|---|---|---|']
    for r in loo:
        if r['genre']=='Classical' and (r['feature_id'],'Classical') in candidates:report.append(f"| {r['feature_id']} | {r['original_difference']:+.4f} | {r['min_leave_one_out_difference']:+.4f} / {r['max_leave_one_out_difference']:+.4f} | {r['sign_ever_flips']} | {r['most_influential_omitted_artist_id']} |")
    report+=['','## Overall interpretation',
      'The strongest Old-Time / Historic and Rock differences survive artist aggregation, while the Classical story weakens: 2646 and 3370 retain roughly 52% and 68% of their Step 3 differences, respectively. Classical feature 442 is unstable under the prespecified bootstrap rule. One artist (7079) supplies 54 of the 62 Classical tracks. Equal artist weighting therefore materially changes the descriptive picture. This strengthens the robustness evidence for selected associations but does not support a general genre-detector interpretation.',
      '', '## Limitations',
      'Only six Classical artists are represented: a large, stable difference within this sample remains fragile for population generalization. Aggregation changes both track weights and (where there is overlap) the control population; it does not isolate a causal artist adjustment. Genre labels and artist identities may proxy instrumentation, production, recording conditions, era and other covariates. Bootstrap intervals cannot add unseen artists or remove selection bias. Thousands of comparisons and Step 3 candidate selection mean interval exclusion is descriptive, not a discovery significance claim. No feature is established as a genre detector. Artist means are treated as fixed, with no within-artist resampling; conditional activation averages depend on which tracks are active.',
      '## Validation and generated files',
      'Input assertions: 2,504 aligned unique tracks; three (2504,4096) arrays; 119,951,616 events; feature totals match Step 1; all metadata groups validation-only; Step 3 CSVs/JSON load and firing-rate means reproduce. Artist support matches Step 3 and metadata; groups are disjoint. Bootstrap bounds are finite, ordered and in [-1,1]. LOAO estimates match explicit artist deletion. SHA256 snapshots protect all Step 1–3 files. See validation.json for independent regeneration and visual-review results.',
      'Full tables: artist_level_genre_statistics_all.csv and artist_level_genre_statistics_supported.csv. Concise results: top_artist_firing_rate_effects.csv and key_step3_effects_artist_robustness.csv. Full eligible-pair classifications: step3_effects_artist_robustness.csv. Support: artist_genre_support.csv and artist_genre_track_counts.csv. Bootstrap: artist_cluster_bootstrap_firing_rate.csv. Sensitivity: leave_one_artist_out_sensitivity.csv and candidate-level leave_one_artist_out_details.csv. Three Matplotlib figures are supplied as PNG/PDF/SVG. provenance.json records input hashes, environment, parameters and inventory. No test split accessed; stopped after Step 4.','']
    (out/'README.md').write_text('\n'.join(report))
    inputs=[CACHE/f'track_feature_{n}.npy' for n in ['count','sum','max']]+[CACHE/'track_metadata.csv']
    prov={'timestamp_utc':datetime.now(timezone.utc).isoformat(),'input_cache_path':str(CACHE),
          'references_to_steps_1_2_3':[str(p) for p in PRIOR],'python_version':platform.python_version(),
          'numpy_version':np.__version__,'matplotlib_version':matplotlib.__version__,'bootstrap_seed':SEED,'bootstrap_replicates':REPS,
          'script_sha256':sha(Path(__file__)),'input_sha256':{str(p):sha(p) for p in inputs},
          'prior_output_sha256':before,'test_data_accessed':False,
          'output_inventory':sorted([p.name for p in out.iterdir() if p.is_file()]+(['provenance.json'] if not (out/'provenance.json').exists() else []))}
    (out/'provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
    print('PASSED computational checks; output:',out,flush=True)
if __name__=='__main__': main()
