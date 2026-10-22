from pathlib import Path
import os, json, hashlib, platform, argparse, tempfile
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'layer6-mpl'))
import numpy as np
import pandas as pd
import scipy
from scipy.stats import fisher_exact, spearmanr
from scipy.cluster.hierarchy import linkage, leaves_list
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
import sklearn
parser=argparse.ArgumentParser(description='EDA of frozen Layer-6 full-validation summaries')
parser.add_argument('--input', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args=parser.parse_args()
SRC=args.input
ROOT=args.output
ROOT.mkdir(parents=True, exist_ok=False)
F=ROOT/'figures'; T=ROOT/'tables'
F.mkdir(exist_ok=True); T.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42,'savefig.dpi':300})
figcaps={}
def save(fig,name,caption):
    fig.tight_layout()
    for ext in ['png','pdf','svg']: fig.savefig(F/f'{name}.{ext}',bbox_inches='tight')
    figcaps[name]=caption
    plt.close(fig)
def table(df,name): df.to_csv(T/f'{name}.csv',index=False)
def wilson(x,n):
    p=x/n; z=1.95996398454; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return c-h,c+h
r=json.loads((SRC/'run.json').read_text()); N=r['tracks']; V=r['vectors']
s=pd.read_csv(SRC/'feature_summary.csv'); g=pd.read_csv(SRC/'genre_selectivity.csv'); e=pd.read_csv(SRC/'top_examples.csv',dtype={'track_id':str,'artist_id':str}); c=pd.read_csv(SRC/'coverage.csv'); tr=pd.read_csv(SRC/'activation_traces.csv',dtype={'track_id':str})
hashes=json.loads((SRC/'SHA256.json').read_text()); checks={f:hashlib.sha256((SRC/f).read_bytes()).hexdigest()==h for f,h in hashes.items()}; assert all(checks.values())
assert s.feature_id.is_unique and len(s)==4096 and len(c)==N
assert np.allclose(s.activation_fraction,s.activation_count/V)
assert s.activation_count.sum()==32*V
assert (g.groupby('feature_id').active_tracks_in_genre.sum().sort_index().values==s.sort_values('feature_id').active_tracks.values).all()
assert e.groupby('feature_id').size().eq(20).all() and not e.duplicated(['feature_id','track_id','position']).any()
s['track_prevalence']=s.active_tracks/N
s['positive_positions_per_active_track']=s.activation_count/s.active_tracks.replace(0,np.nan)
s['activation_mass']=s.activation_count*s.mean_positive_activation.fillna(0)
a=s[s.activation_count>0].copy(); table(s,'feature_metrics')
fig,axs=plt.subplots(1,3,figsize=(10,3))
axs[0].bar(['Observed','Unobserved'],[len(a),len(s)-len(a)],color=['.25','.75']); axs[0].set_ylabel('Number of dictionary features')
axs[1].hist(100*a.activation_fraction,bins=30,color='.35'); axs[1].set_xlabel('Positive positions (%)'); axs[1].set_ylabel('Observed features')
axs[2].hist(a.mean_positive_activation,bins=30,color='.35'); axs[2].set_xlabel('Mean positive activation'); axs[2].set_ylabel('Observed features')
save(fig,'01_activity_distributions','Zeros are shown separately; frequency and conditional magnitude histograms include only 362 observed features. Magnitudes are SAE coefficients, not reconstruction contributions.')
fig,axs=plt.subplots(1,3,figsize=(10,3))
for ax,y,label in zip(axs,['mean_positive_activation','max_positive_activation','track_prevalence'],['Mean positive activation','Maximum positive activation','Active-track prevalence']):
    ax.scatter(100*a.activation_fraction,a[y],s=10,c='.25',alpha=.6,lw=0); ax.set_xscale('log'); ax.set_xlabel('Positive positions (%)'); ax.set_ylabel(label); ax.set_title(f'Spearman ρ = {spearmanr(a.activation_fraction,a[y]).statistic:.3f}')
save(fig,'02_frequency_relationships','Each point is an observed feature. Correlations describe features of this one fitted dictionary, not independent experimental replications.')
cols=['activation_fraction','mean_positive_activation','max_positive_activation','track_prevalence','positive_positions_per_active_track']
corr=a[cols].corr(method='spearman'); corr.to_csv(T/'spearman_correlations.csv')
fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r'); labs=['Frequency','Mean positive','Maximum','Track prevalence','Positions/active track']; ax.set_xticks(range(5),labs,rotation=40,ha='right'); ax.set_yticks(range(5),labs)
for i in range(5):
    for j in range(5): ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',color='white' if abs(corr.iloc[i,j])>.65 else 'black')
fig.colorbar(im,ax=ax,label='Spearman correlation'); save(fig,'03_correlation_matrix','Observed features only. Positions per active track is algebraically derived from frequency and prevalence; its correlations are partly mechanical.')
fig,axs=plt.subplots(1,2,figsize=(8,3)); axs[0].hist(100*a.track_prevalence,bins=30,color='.35'); axs[0].set_xlabel('Tracks with ≥1 positive position (%)'); axs[0].set_ylabel('Observed features'); axs[1].scatter(100*a.track_prevalence,a.positive_positions_per_active_track,s=10,c='.3',alpha=.6); axs[1].set_yscale('log'); axs[1].set_xlabel('Active-track prevalence (%)'); axs[1].set_ylabel('Positive positions per active track')
save(fig,'04_track_prevalence','A feature can occur in almost every track but only at a few positions. Track presence loses temporal and intensity information.')
con={}; fig,axs=plt.subplots(1,2,figsize=(8,3))
for col,label,style in [('activation_count','Positive events','-'),('activation_mass','Coefficient mass','--')]:
    v=np.sort(a[col].values)[::-1]; q=np.cumsum(v)/v.sum(); p=v/v.sum(); con[col]={'n50':int(np.searchsorted(q,.5)+1),'n90':int(np.searchsorted(q,.9)+1),'effective_features':float(1/(p*p).sum()),'gini_observed':float((2*np.arange(1,len(v)+1)-len(v)-1)@np.sort(v)/(len(v)*v.sum()))}; axs[0].plot(np.arange(1,len(v)+1),100*q,style,c='.25',label=label)
axs[0].set(xlabel='Features ranked by respective quantity',ylabel='Cumulative share (%)'); axs[0].legend(frameon=False)
axs[1].plot(c.tracks,c.features_observed,c='.2'); axs[1].set_xscale('log'); axs[1].set(xlabel='Tracks scanned (manifest order)',ylabel='Cumulative observed features',ylim=(340,365))
save(fig,'05_usage_and_coverage','Coefficient mass = count × mean positive coefficient; it is not explained variance. Coverage is order-dependent, with a truncated y-axis to show early discovery. All 4,096 features are represented in Figure 1.')
rows=[]
for fid,d in e.groupby('feature_id'):
    ac=d.artist_id.value_counts(normalize=True); tc=d.track_id.value_counts(normalize=True); times=d.timestamp_seconds
    dedup=d.drop_duplicates('track_id').artist_id.value_counts(normalize=True)
    row={'feature_id':fid,'n_examples':len(d),'unique_tracks':d.track_id.nunique(),'unique_artists':d.artist_id.nunique(),'max_artist_share':ac.max(),'artist_hhi':(ac*ac).sum(),'effective_artists':np.exp(-(ac*np.log(ac)).sum()),'track_weighted_effective_artists':np.exp(-(dedup*np.log(dedup)).sum()),'max_track_share':tc.max(),'median_time':times.median()}
    for w in [.5,1,2]:
        row[f'start_{w:g}s']=np.mean(times<w); row[f'end_{w:g}s']=np.mean(times>=30-w); row[f'boundary_{w:g}s']=np.mean((times<w)|(times>=30-w))
    rows.append(row)
b=pd.DataFrame(rows); table(b,'top20_metrics')
fig,axs=plt.subplots(1,2,figsize=(8,3)); axs[0].hist(e.timestamp_seconds,bins=np.linspace(0,30,61),color='.35'); axs[0].set(xlabel='Top-example timestamp (s)',ylabel='Top-example events'); axs[1].scatter(b.start_1s*100,b.end_1s*100,s=14,c='.25',alpha=.5); axs[1].set(xlabel='Top 20 in first second (%)',ylabel='Top 20 in final second (%)',xlim=(-3,103),ylim=(-3,103))
save(fig,'06_top20_temporal_concentration','Top-20 selected extrema only: this is not the position distribution of all positive activations. Boundary windows use the known 30-second clip duration, not the largest observed timestamp.')
ids=b.sort_values(['boundary_1s','unique_artists'],ascending=False).head(12).feature_id.tolist(); ids+=b.sort_values(['boundary_1s','unique_artists'],ascending=[True,False]).head(4).feature_id.tolist()
fig,ax=plt.subplots(figsize=(8,5))
for j,fid in enumerate(ids):
    d=e[e.feature_id==fid]; ax.scatter(d.timestamp_seconds,j+np.linspace(-.16,.16,len(d)),s=10,c='.25',lw=0)
ax.set_yticks(range(len(ids)),ids); ax.invert_yaxis(); ax.set(xlabel='Top-example timestamp (s)',ylabel='Feature ID',xlim=(0,30)); ax.axvspan(0,1,color='.9'); ax.axvspan(29,30,color='.9')
save(fig,'07_top20_timestamp_rug','Twelve highest boundary fractions (ties: artist diversity), plus four low-boundary artist-diverse comparisons. Vertical offsets separate overlapping events and have no measurement meaning.')
fig,axs=plt.subplots(1,3,figsize=(10,3)); axs[0].hist(b.unique_artists,bins=np.arange(.5,21.5),color='.35'); axs[0].set(xlabel='Distinct artists in top 20',ylabel='Observed features'); axs[1].scatter(b.unique_tracks,b.unique_artists,s=12,c='.3',alpha=.6); axs[1].plot([0,20],[0,20],'--',c='.65'); axs[1].set(xlabel='Distinct tracks in top 20',ylabel='Distinct artists in top 20'); axs[2].scatter(b.max_artist_share,b.boundary_1s,s=12,c='.3',alpha=.6); axs[2].set(xlabel='Largest artist share of top 20',ylabel='Top-20 boundary fraction')
save(fig,'08_top20_artist_diversity','Counts, entropy-effective artists and HHI are exported. These quantify diversity of selected extrema, not corpus-wide artist selectivity. Repeated positions are not independent tracks.')
# Track-level 2x2 associations. All dictionary × genre tests retained in BH family.
g=g.merge(s[['feature_id','active_tracks','track_prevalence']],on='feature_id',validate='many_to_one')
x=g.active_tracks_in_genre.to_numpy(); n=g.genre_tracks.to_numpy(); z=g.active_tracks.to_numpy()-x; m=N-n
p=x/n; q=z/m; lo,hi=wilson(x,n); lq,hq=wilson(z,m)
g['p_active_outside_genre']=q; g['risk_difference']=p-q
g['rd_ci_low']=p-q-np.sqrt((p-lo)**2+(hq-q)**2); g['rd_ci_high']=p-q+np.sqrt((hi-p)**2+(q-lq)**2)
g['p_fisher_track_independence']=[fisher_exact([[int(xx),int(nn-xx)],[int(zz),int(mm-zz)]]).pvalue if 0<aa<N else 1. for xx,nn,zz,mm,aa in zip(x,n,z,m,g.active_tracks)]
pv=g.p_fisher_track_independence.to_numpy(); order=np.argsort(pv); bh=np.minimum.accumulate((pv[order]*len(pv)/np.arange(1,len(pv)+1))[::-1])[::-1]; out=np.empty(len(pv));out[order]=np.minimum(bh,1);g['q_bh_track_independence']=out
g['support_screen']=(n>=50)&(m>=50)&(g.active_tracks>=50)&((N-g.active_tracks)>=50)
g['conservative_abs_rd']=np.where(g.rd_ci_low>0,g.rd_ci_low,np.where(g.rd_ci_high<0,-g.rd_ci_high,0))
table(g,'genre_statistics_all'); gs=g[g.support_screen].copy();table(gs.sort_values('conservative_abs_rd',ascending=False),'genre_statistics_supported')
support=g[['genre_top','genre_tracks']].drop_duplicates().sort_values('genre_tracks'); table(support,'genre_support')
fig,ax=plt.subplots(figsize=(7,4));ax.barh(support.genre_top,support.genre_tracks,color='.4');ax.axvline(50,ls='--',c='.2',lw=.8);ax.set_xlabel('Validation tracks');save(fig,'09_genre_support','Dashed line: prespecified descriptive screen of 50 genre tracks. Small-support genres remain in the complete results but are excluded from the main heatmaps and ranking.')
sel=pd.concat([gs.nlargest(10,'risk_difference'),gs.nsmallest(10,'risk_difference')]).sort_values('risk_difference')
fig,ax=plt.subplots(figsize=(8,6)); ax.errorbar(sel.risk_difference*100,np.arange(len(sel)),xerr=np.array([sel.risk_difference-sel.rd_ci_low,sel.rd_ci_high-sel.risk_difference])*100,fmt='o',ms=3,color='.2',lw=.8);ax.set_yticks(range(len(sel)),[f'{int(v.feature_id)} · {v.genre_top} ({int(v.active_tracks_in_genre)}/{int(v.genre_tracks)})' for _,v in sel.iterrows()]);ax.axvline(0,c='.6',lw=.7);ax.set_xlabel('Active-track prevalence: genre − outside genre (pp)');save(fig,'10_genre_enrichment_depletion','Ten largest positive and negative supported differences. Bars are unadjusted 95% Newcombe–Wilson intervals under track independence; artist dependence and selection invalidate confirmatory interpretation. Counts show active/total in genre.')
genres=support[support.genre_tracks>=50].sort_values('genre_tracks',ascending=False).genre_top.tolist()
mat=g[g.feature_id.isin(a.feature_id)&g.genre_top.isin(genres)].pivot(index='feature_id',columns='genre_top',values='risk_difference')[genres]
ranking=gs.sort_values(['conservative_abs_rd','feature_id'],ascending=[False,True]).drop_duplicates('feature_id')
selected=ranking.head(24).feature_id.tolist()
fig,ax=plt.subplots(figsize=(8,7));im=ax.imshow(mat.loc[selected]*100,cmap='RdBu_r',vmin=-60,vmax=60,aspect='auto');ax.set_yticks(range(len(selected)),selected);ax.set_xticks(range(len(genres)),[f'{v}\n(n={int(support.set_index("genre_top").loc[v,"genre_tracks"])})' for v in genres],rotation=55,ha='right');ax.set_ylabel('Feature ID');fig.colorbar(im,ax=ax,label='Genre − outside-genre prevalence (pp)',extend='both');save(fig,'11_selected_genre_heatmap','24 features ranked by largest confidence-bound absolute difference among supported genres. Colors clip at ±60 pp. Selection is exploratory and favors detectable contrasts, not semantic purity.')
order=leaves_list(linkage(mat.values,method='ward'));fig,ax=plt.subplots(figsize=(8,7)); im=ax.imshow(mat.iloc[order]*100,cmap='RdBu_r',vmin=-60,vmax=60,aspect='auto');ax.set_xticks(range(len(genres)),genres,rotation=55,ha='right');ax.set_yticks([]);ax.set_ylabel('362 observed features (Ward order)');fig.colorbar(im,ax=ax,label='Genre − outside-genre prevalence (pp)',extend='both');save(fig,'12_all_feature_genre_heatmap','All observed features, ordered by Euclidean Ward clustering of supported-genre risk differences. Ordering is a display aid, not evidence of discrete feature classes. No coactivation matrix is used.')
# Ranking: transparent evidence priorities, not semantic scores.
cand=a.merge(b,on='feature_id').merge(ranking[['feature_id','genre_top','risk_difference','conservative_abs_rd','q_bh_track_independence']],on='feature_id',how='left')
cand['association_strength']=cand.conservative_abs_rd.fillna(0)
cand['listening_score']=cand.association_strength*(cand.effective_artists/20)*(1-cand.boundary_1s)
cand['boundary_score']=cand.boundary_1s*(cand.effective_artists/20)
cand['listening_rank']=cand.listening_score.rank(method='min',ascending=False).astype(int);cand['boundary_rank']=cand.boundary_score.rank(method='min',ascending=False).astype(int)
table(cand.sort_values(['listening_score','feature_id'],ascending=[False,True]),'candidate_ranking');table(cand.sort_values('boundary_score',ascending=False),'boundary_candidate_ranking')
# PCA and t-SNE only on feature-level genre profiles, not activations.
X=mat.values;pca=PCA().fit(X); pc=pca.transform(X);table(pd.DataFrame(pca.components_.T,index=genres,columns=[f'PC{i+1}' for i in range(len(genres))]).reset_index(names='genre'),'pca_loadings');table(pd.DataFrame({'component':np.arange(1,len(genres)+1),'variance_ratio':pca.explained_variance_ratio_}),'pca_variance')
coords=pd.DataFrame({'feature_id':mat.index,'PC1':pc[:,0],'PC2':pc[:,1]});table(coords,'pca_coordinates')
fig,axs=plt.subplots(1,2,figsize=(8,3.3));axs[0].scatter(pc[:,0],pc[:,1],s=12,c='.3',alpha=.65);axs[0].set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})');axs[1].plot(np.arange(1,len(genres)+1),np.cumsum(pca.explained_variance_ratio_)*100,'o-',c='.3',ms=3);axs[1].set(xlabel='Principal components',ylabel='Cumulative variance (%)',ylim=(0,102));save(fig,'13_genre_profile_pca','PCA of unstandardized, centered feature × genre risk differences for genres with ≥50 tracks. Each dimension has the same probability-difference units; no rare-genre noise amplification by variance standardization. Geometry describes metadata profiles only.')
fig,axs=plt.subplots(1,3,figsize=(10,3)); embstats=[]
for ax,(perp,seed) in zip(axs,[(15,42),(30,42),(30,7)]):
    emb=TSNE(n_components=2,perplexity=perp,random_state=seed,init='random',learning_rate='auto').fit_transform(X);tw=trustworthiness(X,emb,n_neighbors=10);embstats.append({'perplexity':perp,'seed':seed,'trustworthiness_k10':tw});table(pd.DataFrame({'feature_id':mat.index,'x':emb[:,0],'y':emb[:,1]}),f'tsne_p{perp}_seed{seed}');ax.scatter(emb[:,0],emb[:,1],s=9,c='.3',alpha=.65);ax.set_title(f'Perplexity {perp}, seed {seed}\nTrustworthiness = {tw:.3f}');ax.set(xlabel='t-SNE 1',ylabel='t-SNE 2');ax.set_xticks([]);ax.set_yticks([])
save(fig,'14_genre_profile_tsne_sensitivity','Exploratory t-SNE of exactly the PCA input matrix. Compare neighborhood stability across settings; axes, island spacing and apparent cluster sizes have no direct scientific meaning. This is not a music embedding or SAE decoder geometry. Trustworthiness is in-sample, not biological/semantic validation.')
fig,axs=plt.subplots(1,2,figsize=(8,3),sharey=True)
for ax,(tid,d) in zip(axs,tr.groupby('track_id')):
    for fid,dd in d.groupby('feature_id'):ax.plot(dd.timestamp_seconds,dd.activation,lw=.7,color=['.2','.5','.65','.8'][int(fid)],label=str(fid))
    ax.set_title(f'Track {tid}');ax.set_xlabel('Time (s)')
axs[0].set_ylabel('Activation');axs[1].legend(title='Feature',frameon=False);save(fig,'15_saved_trace_scope','Only the two saved diagnostic tracks and features 0–3; features 1–3 overlap at zero. These traces cannot validate the ranked candidates or substitute for a full positional scan.')
metrics={'tracks':N,'vectors':V,'observed':len(a),'unobserved':len(s)-len(a),'frequency_magnitude_spearman':float(spearmanr(a.activation_fraction,a.mean_positive_activation).statistic),'concentration':con,'median_track_prevalence':float(a.track_prevalence.median()),'median_top20_artists':float(b.unique_artists.median()),'boundary_all20':int((b.boundary_1s==1).sum()),'nominal_bh_supported_pairs':int((gs.q_bh_track_independence<.05).sum()),'pca_first2':float(pca.explained_variance_ratio_[:2].sum()),'tsne':embstats}
(ROOT/'metrics.json').write_text(json.dumps(metrics,indent=2))
(ROOT/'provenance.json').write_text(json.dumps({'source':'full-validation summary package','source_hash_checks':checks,'input_sha256':{f:hashlib.sha256((SRC/f).read_bytes()).hexdigest() for f in hashes},'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__,'sklearn':sklearn.__version__}},indent=2))
(ROOT/'captions.md').write_text('# Figure captions\n\n'+'\n\n'.join(f'## {k}\n\n{v}' for k,v in figcaps.items()))
print(json.dumps(metrics,indent=2));print(cand.sort_values('listening_score',ascending=False)[['feature_id','genre_top','listening_score','unique_artists','boundary_1s']].head(10).to_string(index=False))
