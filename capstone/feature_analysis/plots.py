"""Descriptive plots with scope labels carried into every figure."""
import csv
import json
from pathlib import Path
import numpy as np

def read(path):
    with Path(path).open() as f: return list(csv.DictReader(f))

def plot(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root); run=json.loads((root/'run.json').read_text())
    scope='SYNTHETIC TEST — not trained-model results' if run['scope'].startswith('synthetic') else (
        'DEVELOPMENT SUBSET — no scientific conclusions' if run['scope'].startswith('development') else 'Full validation — descriptive analysis')
    summary=read(root/'feature_summary.csv'); coverage=read(root/'coverage.csv')
    freq=np.array([float(r['activation_fraction']) for r in summary])
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].hist(freq,bins=40,color='#286b9b'); axes[0].set(xlabel='Fraction of vectors with positive activation',ylabel='Features')
    axes[1].plot(np.arange(len(freq)),np.sort(freq)[::-1],color='#286b9b')
    axes[1].set(xlabel='Feature rank by frequency',ylabel='Positive activation fraction')
    fig.suptitle(scope+'\nFiring frequency'); fig.tight_layout(); fig.savefig(root/'firing_frequency.png',dpi=140); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    ax.plot([int(r['tracks']) for r in coverage],[int(r['features_observed']) for r in coverage],'o-',color='#286b9b')
    ax.set(xlabel='Validation tracks processed (manifest order)',ylabel='Features observed at least once',ylim=(0,len(freq)))
    fig.suptitle(scope+'\nCumulative feature coverage'); fig.tight_layout(); fig.savefig(root/'coverage.png',dpi=140); plt.close(fig)
    rows=read(root/'genre_selectivity.csv'); genres=sorted({r['genre_top'] for r in rows})
    lift=np.full((len(freq),len(genres)),np.nan)
    for r in rows:
        if r['lift']: lift[int(r['feature_id']),genres.index(r['genre_top'])]=float(r['lift'])
    n=min(run['config']['heatmap_features'],len(freq))
    # Frequency selection is deterministic; no inferred semantic labels.
    chosen=np.lexsort((np.arange(len(freq)),-freq))[:n]
    fig,ax=plt.subplots(figsize=(max(7,len(genres)*0.7),max(4,n*0.23)))
    im=ax.imshow(lift[chosen],aspect='auto',vmin=0,cmap='viridis')
    ax.set_xticks(range(len(genres)),genres,rotation=35,ha='right'); ax.set_yticks(range(n),chosen)
    ax.set(xlabel='FMA top-level genre (Unknown retained)',ylabel='Most frequently active feature IDs')
    fig.colorbar(im,ax=ax,label='Track-level genre lift (1 = base rate)')
    fig.suptitle(scope+'\nFeature × genre selectivity'); fig.tight_layout(); fig.savefig(root/'genre_selectivity.png',dpi=140); plt.close(fig)
    traces=read(root/'activation_traces.csv')
    tids=sorted({r['track_id'] for r in traces},key=int)
    for tid in tids:
        subset=[r for r in traces if r['track_id']==tid]; features=sorted({int(r['feature_id']) for r in subset})
        fig,axes=plt.subplots(len(features),1,figsize=(9,max(3,len(features)*1.5)),sharex=True,squeeze=False)
        for ax,feature in zip(axes[:,0],features):
            rs=[r for r in subset if int(r['feature_id'])==feature]
            ax.plot([float(r['timestamp_seconds']) for r in rs],[float(r['activation']) for r in rs],lw=0.8)
            ax.set_ylabel(f'Feature {feature}')
        axes[-1,0].set_xlabel('Seconds, codebook-0 frame reference')
        fig.suptitle(scope+f'\nTrack {tid}: positive feature activations'); fig.tight_layout()
        fig.savefig(root/f'activation_time_{tid}.png',dpi=140); plt.close(fig)
