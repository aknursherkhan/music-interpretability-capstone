#!/usr/bin/env python3
"""Step 5 only. Descriptive selected-feature coactivation; validation allowlist only.
Prespecified: support >=500; component lift thresholds 2,4,8; primary=4.
No randomness, semantic labeling, inference, or later-stage analysis.
"""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/capstone-step5-mpl')
import argparse, csv, hashlib, json, platform
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
ROOT=Path(__file__).resolve().parents[2]
CACHE=ROOT/'data/validation-cache/l6-4x-k32-definitive-validation-cache'
PRIOR=[ROOT/'outputs/layer6_v2'/s for s in ['01_cache_validation','02_temporal_analysis','03_track_genre_analysis','04_artist_aware_genre_analysis']]
SUPPORT=500
THRESHOLDS=(2,4,8)
N,T,K,F=2504,1497,32,4096
P=N*T
BOUNDARY=[467,2794,684,1715,3998,2051,2334]
CLASSICAL=[2646,3370,1858,4086,3563]
GENRE=[3411,*CLASSICAL,442,1751,1744,970,2375,835,860,2747,1472,4074,2097,2612,2410,1547,2058]
NAMED=sorted(set(BOUNDARY+GENRE))
BLUE,TEAL,ORANGE,GRAY='#245a8d','#168c8c','#d9822b','#737373'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.hashsalt':'capstone-step5'})
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):
    with open(p,newline='') as f:return list(csv.DictReader(f))
def write(out,name,rows):
    with open(out/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def snapshot():return {str(p.relative_to(ROOT)):sha(p) for d in PRIOR for p in sorted(d.rglob('*')) if p.is_file()}
def ranks(x):
    # Exact average ranks for ties, independently per feature; no scipy dependency.
    r=np.empty(x.shape,float)
    for j in range(x.shape[1]):
        order=np.argsort(x[:,j],kind='stable');v=x[order,j]
        start=np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1];end=np.r_[start[1:],len(v)]
        r[order,j]=np.repeat((start+end-1)/2+1,end-start)
    return r
def savefig(out,fig,name):
    fig.tight_layout()
    for ext in ('png','pdf','svg'):
        meta={'Date':None} if ext=='svg' else ({'CreationDate':None,'ModDate':None} if ext=='pdf' else {})
        fig.savefig(out/f'{name}.{ext}',dpi=180,bbox_inches='tight',metadata=meta)
    plt.close(fig)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=ROOT/'outputs/layer6_v2/05_feature_coactivation');a=ap.parse_args();out=a.output.resolve()
    assert not any(out==p or out.is_relative_to(p) for p in [CACHE,*PRIOR])
    print('Snapshot and Stage A validation',flush=True);before=snapshot()
    inputs=['sparse_feature_ids.npy','sparse_feature_values.npy','track_feature_count.npy','track_metadata.csv']
    input_hash={f:sha(CACHE/f) for f in inputs}
    v=json.loads((PRIOR[0]/'verification.json').read_text());assert v['all_checks_passed']
    assert json.loads((PRIOR[3]/'validation.json').read_text())['status']=='PASSED'
    meta=read(CACHE/'track_metadata.csv');assert len(meta)==N
    assert [int(r['row']) for r in meta]==list(range(N)) and len({r['track_id'] for r in meta})==N
    assert all(r['group'].startswith('validation/') for r in meta)
    ids,values,c=[np.load(CACHE/f,mmap_mode='r',allow_pickle=False) for f in inputs[:3]]
    assert ids.shape==values.shape==(N,T,K) and c.shape==(N,F)
    assert all(not x.flags.writeable for x in (ids,values,c))
    assert np.issubdtype(ids.dtype,np.integer) and np.issubdtype(c.dtype,np.integer)
    assert P==3748488 and ids.size==119951616 and (c<=T).all()
    totals=np.asarray(c.sum(0,dtype=np.int64));assert totals.sum()==119951616
    base=read(PRIOR[0]/'feature_regression_baseline.csv')
    assert np.array_equal(totals,[int(r['activation_count']) for r in base])
    observed=np.flatnonzero(totals);M=len(observed);assert M==362
    temporal=read(PRIOR[1]/'temporal_feature_metrics.csv')
    assert np.array_equal(observed,[int(r['feature_id']) for r in temporal if r['observed_selected']=='True'])
    assert np.array_equal(totals,[int(r['total_selected_count']) for r in temporal])
    # Complete validation pass before computing any associations.
    for tr in range(N):
        z=np.asarray(ids[tr]);vals=np.asarray(values[tr])
        assert (z<F).all() and np.isfinite(vals).all() and (vals>0).all()
        assert (np.diff(np.sort(z.astype(np.int32),axis=1),axis=1)>0).all()
        assert np.array_equal(np.bincount(z.ravel(),minlength=F),c[tr])
    print('All input invariants passed; counting pairs',flush=True)
    out.mkdir(parents=True,exist_ok=True)
    mapping=np.full(F,-1,dtype=np.int32);mapping[observed]=np.arange(M)
    counts=np.zeros((M,M),np.int64);u,v=np.triu_indices(K,1)
    for start in range(0,N,8):
        z=mapping[ids[start:start+8]].reshape(-1,K)
        left=z[:,u];right=z[:,v]
        keys=(np.minimum(left,right)*M+np.maximum(left,right)).ravel()
        counts+=np.bincount(keys,minlength=M*M).reshape(M,M)
        if start%400==0:print(f'Pair counts: {start}/{N} tracks',flush=True)
    counts+=counts.T
    marginal=totals[observed]
    assert np.array_equal(counts,counts.T) and not np.diag(counts).any()
    assert (counts<=marginal[:,None]).all() and (counts<=marginal[None,:]).all()
    assert counts.sum()//2==P*496 and np.array_equal(counts.sum(1),marginal*31)
    rates=np.asarray(c[:,observed],float)/T
    ranked=ranks(rates);assert (ranked.std(0)>0).all()
    rho=np.corrcoef(ranked,rowvar=False);pearson=np.corrcoef(rates,rowvar=False)
    assert np.isfinite(rho).all() and np.allclose(rho,rho.T,atol=1e-14) and np.allclose(np.diag(rho),1)
    ii,jj=np.triu_indices(M,1);co=counts[ii,jj];expected=marginal[ii].astype(float)*marginal[jj]/P
    assert (expected>0).all()
    lift=co/expected;pmi=np.full(len(co),-np.inf);nonzero=co>0;pmi[nonzero]=np.log(lift[nonzero])
    npmi=np.full(len(co),-1.);npmi[nonzero]=pmi[nonzero]/-np.log(co[nonzero]/P)
    jac=co/(marginal[ii]+marginal[jj]-co)
    support=co>=SUPPORT
    assert all(np.isfinite(x[support]).all() for x in (lift,pmi,npmi,jac,expected))
    # Independent direct Boolean intersection checks, including every named pair.
    pairs_to_check={(i,j) for i,j in zip(ii[::1000],jj[::1000])}
    pairs_to_check|={(int(mapping[f]),int(mapping[g])) for f in NAMED for g in NAMED if f<g}
    check_features=sorted({x for pair in pairs_to_check for x in pair})
    direct={q:0 for q in pairs_to_check}
    for start in range(0,N,32):
        z=np.asarray(ids[start:start+32]).reshape(-1,K)
        present={i:(z==observed[i]).any(1) for i in check_features}
        for q in direct:direct[q]+=int(np.count_nonzero(present[q[0]]&present[q[1]]))
    assert all(counts[q]==n for q,n in direct.items())
    rows=[];track=[]
    for q,(i,j) in enumerate(zip(ii,jj)):
        r={'feature_i':int(observed[i]),'feature_j':int(observed[j]),'count_i':int(marginal[i]),'count_j':int(marginal[j]),'coactivation_count':int(co[q]),'p_i':float(marginal[i]/P),'p_j':float(marginal[j]/P),'p_ij':float(co[q]/P),'expected_count_under_independence':float(expected[q]),'lift':float(lift[q]),'pmi':float(pmi[q]),'normalized_pmi':float(npmi[q]),'jaccard':float(jac[q]),'supported':bool(support[q])}
        rows.append(r)
        track.append({'feature_i':r['feature_i'],'feature_j':r['feature_j'],'spearman_rho':float(rho[i,j]),'pearson_r':float(pearson[i,j]),'n_tracks':N,'mean_firing_rate_i':float(rates[:,i].mean()),'mean_firing_rate_j':float(rates[:,j].mean())})
    combined=[dict(r,**{k:v for k,v in t.items() if k not in r},sign_quadrant=('positive token' if r['pmi']>0 else 'nonpositive token')+' / '+('positive track' if t['spearman_rho']>0 else 'nonpositive track')) for r,t in zip(rows,track)]
    ranked_token=sorted([r for r in combined if r['supported']],key=lambda r:(-r['pmi'],-r['coactivation_count'],r['feature_i'],r['feature_j']))
    ranked_track=sorted(combined,key=lambda r:(-r['spearman_rho'],r['feature_i'],r['feature_j']))
    write(out,'observed_feature_index.csv',[{'observed_index':i,'feature_id':int(f),'global_selected_count':int(totals[f]),'global_firing_fraction':float(totals[f]/P)} for i,f in enumerate(observed)])
    write(out,'token_pair_coactivation_all.csv',rows);write(out,'token_pair_coactivation_supported.csv',[{k:r[k] for k in rows[0]} for r in ranked_token])
    write(out,'track_pair_spearman_all.csv',sorted(track,key=lambda r:(-r['spearman_rho'],r['feature_i'],r['feature_j'])))
    write(out,'token_vs_track_pair_association.csv',combined)
    np.save(out/'token_coactivation_counts.npy',counts);np.save(out/'track_spearman.npy',rho)
    components=[];edges=[];groupings={};component_maps={}
    for threshold in THRESHOLDS:
        edge=[r for r in ranked_token if r['lift']>=threshold];adj={int(f):set() for f in observed}
        for r in edge:adj[r['feature_i']].add(r['feature_j']);adj[r['feature_j']].add(r['feature_i'])
        unseen=set(adj);groups=[]
        while unseen:
            stack=[min(unseen)];group=[];unseen.remove(stack[0])
            while stack:
                f=stack.pop();group.append(f)
                for g in sorted(adj[f]&unseen):unseen.remove(g);stack.append(g)
            groups.append(sorted(group))
        groups.sort(key=lambda g:(-len(g),g[0]));groupings[threshold]=groups
        cmap={f:idx+1 for idx,g in enumerate(groups) for f in g};component_maps[threshold]=cmap
        for idx,g in enumerate(groups,1):
            internal=[r for r in edge if cmap[r['feature_i']]==idx]
            components.append({'lift_threshold':threshold,'minimum_coactivation_count':SUPPORT,'component_id':idx,'size':len(g),'feature_ids':' '.join(map(str,g)),'edge_count':len(internal),'density':2*len(internal)/(len(g)*(len(g)-1)) if len(g)>1 else 0,'mean_global_firing_fraction':float(np.mean(totals[g]/P)),'median_global_firing_fraction':float(np.median(totals[g]/P)),'boundary_feature_ids':' '.join(map(str,sorted(set(g)&set(BOUNDARY)))),'genre_associated_feature_ids':' '.join(map(str,sorted(set(g)&set(GENRE)))),'strongest_internal_edges':'; '.join(f"{r['feature_i']}-{r['feature_j']} lift={r['lift']:.4f} count={r['coactivation_count']}" for r in internal[:5])})
        edges.extend(dict(lift_threshold=threshold,component_id=cmap[r['feature_i']],**r) for r in edge)
    write(out,'feature_components.csv',components);write(out,'feature_component_edges.csv',edges)
    named=[]
    for f in NAMED:
        local=sorted([r for r in combined if f in (r['feature_i'],r['feature_j'])],key=lambda r:(-r['pmi'],-r['coactivation_count'],r['feature_i'],r['feature_j']))
        token_rank={ (r['feature_i'],r['feature_j']):q+1 for q,r in enumerate([r for r in local if r['supported']])}
        track_rank={(r['feature_i'],r['feature_j']):q+1 for q,r in enumerate(sorted(local,key=lambda r:(-r['spearman_rho'],r['feature_i'],r['feature_j'])))}
        for r in local:
            pair=(r['feature_i'],r['feature_j']);partner=r['feature_j'] if r['feature_i']==f else r['feature_i']
            named.append(dict(focal_feature=f,partner_feature=partner,supported_token_rank=token_rank.get(pair,''),track_rank=track_rank[pair],same_primary_component=component_maps[4][f]==component_maps[4][partner],**r))
    write(out,'named_feature_coactivation_summary.csv',named)
    # Figure A: all observed features, component order then original feature ID.
    order=np.array([mapping[f] for g in groupings[4] for f in g]);heat=np.full((M,M),np.nan)
    heat[ii[support],jj[support]]=npmi[support];heat[jj[support],ii[support]]=npmi[support]
    cmap=LinearSegmentedColormap.from_list('restrained',[ORANGE,'#ffffff',BLUE]);cmap.set_bad('#e4e4e4')
    fig,ax=plt.subplots(figsize=(8.2,7));im=ax.imshow(heat[np.ix_(order,order)],vmin=-1,vmax=1,cmap=cmap,interpolation='nearest')
    boundaries=np.cumsum([len(g) for g in groupings[4]])
    for b in boundaries[:-1]:
        if b<sum(len(g) for g in groupings[4] if len(g)>1):ax.axhline(b-.5,color=GRAY,lw=.35);ax.axvline(b-.5,color=GRAY,lw=.35)
    ax.set(xlabel='Observed-feature order (component, then SAE ID)',ylabel='Same observed-feature order',title='A  |  Same-position association across all 362 observed features')
    fig.colorbar(im,ax=ax,label='Normalized PMI (supported pairs only)',shrink=.8)
    fig.text(.1,.012,'Order: count ≥500, lift ≥4 components. Gray: unsupported pairs / omitted diagonal.',fontsize=8)
    savefig(out,fig,'figure_A_token_association_matrix')
    fig,ax=plt.subplots(figsize=(8.2,5.8));ax.scatter(pmi[support],rho[ii[support],jj[support]],s=4,alpha=.16,color=BLUE,rasterized=True)
    ax.axvline(0,c=GRAY,lw=.8);ax.axhline(0,c=GRAY,lw=.8)
    lookup={(r['feature_i'],r['feature_j']):r for r in combined}
    def pair(f,g):return lookup[tuple(sorted((f,g)))]
    annotation=[pair(684,2794),pair(2646,3370),ranked_token[0],ranked_track[0]]
    for q,r in enumerate(annotation):
        if r['supported']:
            ax.scatter(r['pmi'],r['spearman_rho'],s=24,c=ORANGE)
            ax.annotate(f"{r['feature_i']}–{r['feature_j']}",(r['pmi'],r['spearman_rho']),xytext=(-7 if r['pmi']>2.5 else 7,8 if q%2 else -16),ha='right' if r['pmi']>2.5 else 'left',textcoords='offset points',fontsize=8)
    ax.set(xlabel='Token PMI = natural log lift',ylabel='Track firing-rate Spearman ρ',title=f'B  |  Local versus track-wide association ({support.sum():,} supported pairs)')
    savefig(out,fig,'figure_B_token_vs_track')
    fig,axes=plt.subplots(1,3,figsize=(13,5.5),sharex=False)
    for ax,th in zip(axes,THRESHOLDS):
        groups=[g for g in groupings[th] if len(g)>1][:8]
        labs=[f"C{i+1}: "+', '.join(map(str,g[:3]))+('…' if len(g)>3 else '') for i,g in enumerate(groups)]
        ax.barh(np.arange(len(groups)),[len(g) for g in groups],color=TEAL);ax.invert_yaxis();ax.set_yticks(range(len(groups)),labs,fontsize=8)
        for i,g in enumerate(groups):ax.text(len(g)+.5,i,str(len(g)),va='center',fontsize=8)
        ax.set_xlim(0,max(map(len,groups))*1.18);ax.set_xlabel('Features in connected component')
        ax.set_title(f"Lift ≥{th}; {len(groupings[th])} components\n{sum(len(g)==1 for g in groupings[th])} isolated features")
    fig.suptitle('C  |  Component sensitivity at fixed pair support ≥500',y=1.02)
    savefig(out,fig,'figure_C_component_sizes')
    def table(rs):
        lines=['| Pair | Count | Lift | PMI | Track ρ |','|---|---:|---:|---:|---:|']
        lines += [f"| {r['feature_i']}–{r['feature_j']} | {r['coactivation_count']:,} | {r['lift']:.4g} | {r['pmi']:.3f} | {r['spearman_rho']:.3f} |" for r in rs]
        return '\n'.join(lines)
    def describe(r):return f"{r['feature_i']}–{r['feature_j']}: count {r['coactivation_count']:,}, lift {r['lift']:.3f}, PMI {r['pmi']:.3f}, track rho {r['spearman_rho']:.3f}"
    classical_pairs=[pair(f,g) for i,f in enumerate(CLASSICAL) for g in CLASSICAL[i+1:]]
    f442=[pair(442,g) for g in CLASSICAL]
    complementary=sorted([r for r in combined if r['pmi']<=0],key=lambda r:(-r['spearman_rho'],r['feature_i'],r['feature_j']))
    local3411=[r for r in ranked_token if 3411 in (r['feature_i'],r['feature_j'])]
    track3411=[r for r in ranked_track if 3411 in (r['feature_i'],r['feature_j'])]
    neighbor442=[r for r in ranked_token if 442 in (r['feature_i'],r['feature_j'])]
    global_agreement=float(np.corrcoef(ranks(np.column_stack([pmi[support],rho[ii[support],jj[support]]])),rowvar=False)[0,1])
    primary=[r for r in components if r['lift_threshold']==4]
    text=f'''# Step 5: Feature coactivation analysis

## Motivation and scope
Explore whether selected SAE features recur together locally and across tracks, and form candidate families for later investigation. Validation only; MusicGen-small Layer 6, 4× SAE, TopK 32. No semantic labels or later-stage analyses.

## Inputs and validation
Exactly {N:,} tracks × {T:,} positions = {P:,} positions; 119,951,616 positive selected events; {M} observed features. Every position has exactly 32 distinct IDs. Sparse counts reproduce every track-feature count and Step 1 totals; observed IDs and totals match Step 2. Metadata rows align and are validation-only. Inputs are an explicit allowlist, opened read-only. All Step 1–4 files are hashed before/after.

## Definitions and prespecified filters
For distinct i,j: c_i is selected count; c_ij is same-position intersection. P(i)=c_i/N_positions; P(i,j)=c_ij/N_positions. Analytical expected count=c_i*c_j/N_positions; lift=observed/expected; PMI=ln(lift); normalized PMI=PMI/-ln(P(i,j)); Jaccard=c_ij/(c_i+c_j-c_ij).
All 65,341 pairs remain in the complete table. All observed marginals are positive, so even tiny expected counts remain exact and positive; no pseudocount or denominator clipping. Zero coactivation gives lift=0, PMI=-inf and normalized PMI=-1 (limiting convention). Supported metrics are finite. Main support fixed before ranking: c_ij≥500 (0.0133% of positions), avoiding rankings driven by a few coincidences. Rare features remain in the index, complete tables and graph as possible isolates. Support is not an independent sample-size guarantee.

Track firing rate=count/1497; Spearman rho is Pearson correlation of exact average ranks with ties across 2,504 tracks. Pearson on raw rates is secondary. No constant observed columns occurred. Pair tables omit self-pairs. Saved count matrix diagonal=0; saved rho matrix diagonal=1. Count row sums equal 31 times marginals and unordered pair total is {P*496:,}. {len(direct)} pairs were independently checked by direct Boolean intersections.

## Analytical baseline and TopK caveat
The analytical marginal-product expectation is the requested descriptive baseline; it uses the actual fixed-32 observations and marginals but is NOT a fixed-cardinality randomization model. TopK creates competition and dependence, so independent Bernoulli assumptions do not hold. As a reference, uniformly choosing 32 of 362 features would yield pair lift (31/32)*(362/361)={31/32*362/361:.6f} relative to the marginal-product baseline; this does not correct heterogeneous marginals. No shuffle or p-values are reported. Temporal autocorrelation, shared position effects and track heterogeneity can all create associations.

## Strongest supported token pairs (PMI order)
{table(ranked_token[:10])}

## Strongest positive track correlations (all pairs)
{table(ranked_track[:10])}
Rare/tied track profiles can inflate rank associations; the table retains marginal counts. Main token support includes {int(support.sum()):,} pairs; {int((~support).sum()):,} excluded only from supported ranking.

## Components / candidate families
Undirected edges require count≥500 and lift≥2, ≥4, or ≥8; primary threshold=4, fixed before results. Components use deterministic depth-first traversal, ordered by descending size then minimum SAE ID; nodes retain original IDs and isolates. No community package or randomness. Connected membership means a chain of qualifying edges, not all-to-all coherence. Density and strongest internal edges are reported.
'''
    for th in THRESHOLDS:
        gs=groupings[th];text+=f"\n- Lift ≥{th}: {len(gs)} components; {sum(len(g)>1 for g in gs)} non-singleton; {sum(len(g)==1 for g in gs)} isolates; largest sizes {', '.join(map(str,[len(g) for g in gs[:8]]))}."
    text+=f'''\n
## Five specific questions
1. **Boundary features 467/2794/684:**
{table([pair(467,2794),pair(467,684),pair(2794,684)])}
467 shares only one position with 2794 and none with 684: it is locally distinct from both early features, consistent with Step 2's ending-versus-start pattern. The early pair coactivates strongly (lift 24.37) despite negative track rho (-0.163). Common boundary timing can produce this local association without positive track-wide covariation or shared semantics.

2. **3411:** strongest supported local partner: {describe(local3411[0])}. Strongest track partner: {describe(track3411[0])}. These are separate descriptive rankings. Its strongest local lift is only about 2.03; 3411 has no direct edge at the primary lift≥4 threshold and is an isolate there. Its track relation with 1751 is stronger than its local enrichment.
{table(local3411[:5])}

3. **Five positive Classical-associated features:**
{table(classical_pairs)}
{sum(r['lift']>=4 and r['supported'] for r in classical_pairs)} of 10 direct pairs meet the primary edge rule; {sum(r['spearman_rho']>0 for r in classical_pairs)} of 10 have positive track rho. Their primary component IDs are {', '.join(f'{f}: C{component_maps[4][f]}' for f in CLASSICAL)}. All ten pairs have positive local enrichment (lift 1.82–3.49) and positive track covariation (rho 0.444–0.977): their associations are not descriptively independent. The 1858/3563/4086 trio is particularly coherent across tracks (rho 0.898–0.977); 2646 has weaker links to the others. They form a plausible candidate family at this level, but no direct pair reaches the stricter primary lift≥4 rule. This is not evidence against their coherence: high-frequency features have a lower attainable lift. For example, 4086 cannot exceed lift 1/P(4086), about 3.08. Shared genre labels or connected membership do not establish semantics.

4. **442:** local neighborhood leaders:
{table(neighbor442[:5])}
Comparisons with the five positive Classical-associated features:
{table(f442)}
442 has lift below 1 and negative track rho with every one of the five positive Classical-associated features. Its strongest supported local partner is 3332 (lift 2.35), while its strongest track partner is 2090 (rho 0.922). Thus its neighborhood is distinct in these descriptive comparisons; this does not rehabilitate its unstable genre contrast or establish a causal or semantic explanation.

5. **Track covariation with weak local association:** the following are the highest track-rho pairs among all pairs with PMI≤0 (prespecified sign diagnostic, no high-rho cutoff):
{table(complementary[:10])}
Positive track rho with lift≤1 is consistent with complementary timing, but does not prove alternation or temporal roles. Support and absolute rho must be read alongside the ranking.

## Agreement between views
Across supported pairs, the Spearman correlation between token PMI and track rho is {global_agreement:.4f}. Figure B uses zero-line sign quadrants, not hard high/low categories: positive/positive indicates agreement in direction; nonpositive token/positive track suggests same-track use without excess local overlap; positive token/nonpositive track suggests local association without positive track covariation; both nonpositive indicates weak/negative association. Positive is not synonymous with strong. PMI=-inf pairs are retained in tables and excluded from the supported scatter by construction.

## Limitations
Descriptive structure discovery only. Tracks share artists; no independence inference or artist adjustment is claimed here. Classical has six artists and one supplies 54 of 62 tracks (Step 4), so related structure may reflect artist composition. Fixed TopK, shared boundary timing, within-track dependence, skew, ties, rare features, marginal sensitivity of PMI and chosen thresholds all matter. Connected components may merge distinct neighborhoods via bridges; threshold sensitivity is provided and isolates are retained. Lift cannot exceed 1/max(P(i),P(j)), so fixed high-lift graphs favor less frequent features and can isolate strongly correlated frequent ones. The primary graph contains a 135-node component, so it does not yield a clean partition into compact families; smaller components and direct-edge neighborhoods are more focused candidates. Coactivation does not prove shared semantics, genre identity or causality. Only 362 of 4096 features were observed; results do not characterize unobserved features. No test split was accessed.

## Reproduce and outputs
Run `python analysis/layer6_v2/05_feature_coactivation.py` from the Capstone root (NumPy and Matplotlib). `--output` supports a separate verification directory. No random operations; seed not applicable. All CSVs, README and figures are deterministic; provenance timestamps vary.

- observed_feature_index.csv
- token_pair_coactivation_all.csv / token_pair_coactivation_supported.csv
- track_pair_spearman_all.csv
- token_vs_track_pair_association.csv
- feature_components.csv / feature_component_edges.csv (all three thresholds)
- named_feature_coactivation_summary.csv (all partners for each named feature, rankings included)
- token_coactivation_counts.npy / track_spearman.npy (observed-index order)
- Figures A–C, each PNG/PDF/SVG. A uses all 362 features, component ordering, no unreadable ID labels; gray cells are unsupported or diagonal, not zero association.
- validation.json / provenance.json

Stopped after Step 5.
'''
    (out/'README.md').write_text(text)
    assert snapshot()==before
    assert {f:sha(CACHE/f) for f in inputs}==input_hash
    validation={'status':'PASSED','tracks':N,'positions_per_track':T,'positions':P,'selected_events':int(totals.sum()),'observed_features':M,'unordered_pairs':len(rows),'supported_pairs':int(support.sum()),'unordered_pair_events':int(counts.sum()//2),'all_sparse_track_counts_match':True,'each_position_32_distinct_positive_events':True,'pair_matrix_symmetric_zero_diagonal':True,'pair_row_sums_equal_31_marginals':True,'pair_counts_within_marginals':True,'rho_symmetric_diagonal_one':True,'supported_metrics_finite':True,'independent_boolean_pair_checks':len(direct),'prior_files_unchanged':len(before),'input_files_unchanged':True,'test_data_accessed':False,'visual_review':'pending external review','deterministic_rerun':'pending external verification'}
    (out/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    provenance={'timestamp_utc':datetime.now(timezone.utc).isoformat(),'input_cache_path':str(CACHE),'references_to_steps_1_4':[str(p) for p in PRIOR],'python_version':platform.python_version(),'numpy_version':np.__version__,'matplotlib_version':matplotlib.__version__,'graph_method':'deterministic connected components, custom DFS; no package','minimum_pair_count':SUPPORT,'lift_thresholds':THRESHOLDS,'primary_lift_threshold':4,'seed':None,'randomness_used':False,'script_sha256':sha(Path(__file__)),'input_sha256':input_hash,'prior_output_sha256':before,'test_data_accessed':False,'output_inventory':sorted(set([p.name for p in out.iterdir() if p.is_file()]+['provenance.json']))}
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps(validation,indent=2),flush=True)
if __name__=='__main__':main()
