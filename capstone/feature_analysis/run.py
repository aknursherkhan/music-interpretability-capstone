"""Same bounded validation analysis entry point on CPU, MPS and CUDA."""
import argparse
import csv
import json
import platform
from contextlib import closing
from pathlib import Path
import numpy as np
import torch
from .common import sha, write_json, runtime, source_hashes
from .data import Validation
from .model import load
from .stats import Statistics

def csv_write(path, rows, fields=None):
    it=iter(rows); first=next(it,None)
    with Path(path).open('w',newline='') as f:
        if first is None and not fields: return
        w=csv.DictWriter(f,fieldnames=fields or list(first)); w.writeheader()
        if first is not None: w.writerow(first)
        w.writerows(it)

def analyze(model, source, output, config, device, limit, scope, artifact_meta):
    output=Path(output)
    if output.exists(): raise ValueError('Fresh output directory required')
    batch=config['batch_size']; selected=config['selected_features']; trace_limit=config['trace_tracks']
    if not 1<=batch<=8192 or not 1<=config['top_n']<=100 or not 1<=trace_limit<=10 or not 1<=len(selected)<=32 or len(set(selected))!=len(selected) or any(not 0<=f<4096 for f in selected):
        raise ValueError('Invalid bounded analysis config')
    if not 1<=config['heatmap_features']<=64: raise ValueError('Invalid heatmap size')
    output.mkdir(parents=True)
    stats=Statistics(top_n=config['top_n']); trace_fields=['track_id','feature_id','position','timestamp_seconds','activation']
    with (output/'activation_traces.csv').open('w',newline='') as trace_file:
        writer=csv.DictWriter(trace_file,fieldnames=trace_fields); writer.writeheader()
        with closing(source.tracks(limit)) as tracks:
            for meta,values in tracks:
                stats.begin(meta)
                for start in range(0,len(values),batch):
                    x=np.array(values[start:start+batch],copy=True)
                    if not np.isfinite(x).all(): raise ValueError('Nonfinite validation activation')
                    ids,z=model.sparse(torch.from_numpy(x))
                    ids,z=ids.cpu().numpy(),z.cpu().numpy()
                    stats.update(ids,z,start)
                    if stats.tracks<trace_limit:
                        for feature in selected:
                            v=np.where(ids==feature,z,0).sum(axis=1)
                            for j,value in enumerate(v):
                                writer.writerow(dict(track_id=meta['track_id'],feature_id=feature,position=start+j,
                                    timestamp_seconds=(meta['token_indices'][start+j]-1)/50,activation=float(value)))
                stats.end()
                print(f"Processed {stats.tracks} validation tracks",flush=True)
    if not stats.vectors: raise ValueError('Empty validation subset')
    if limit is None and stats.tracks!=2504: raise ValueError('Full validation incomplete')
    csv_write(output/'feature_summary.csv',stats.summaries())
    csv_write(output/'top_examples.csv',stats.examples(),['feature_id','rank','track_id','position',
        'decoder_token_index','timestamp_seconds','earliest_codebook_frame_seconds','activation','genre_top','artist_id','group'])
    csv_write(output/'coverage.csv',stats.coverage)
    csv_write(output/'genre_selectivity.csv',stats.genres())
    write_json(output/'run.json',dict(schema=1,status='complete',scope=scope,device=device,
        config=config,tracks=stats.tracks,vectors=stats.vectors,split='validation',layer=6,
        metadata_run_id=source.loader.run_id,artifact=artifact_meta,
        runtime=runtime(),metadata_sha256=source.metadata_sha256,
        track_order=list(stats.metadata),receipts=source.receipts,
        timestamp_convention='(decoder token index - 1)/50 seconds: codebook-0 frame reference; other codebooks lag by 0.02/0.04/0.06 seconds; not a causal localization claim',
        coverage_order='official manifest order; order-dependent, not randomized',
        selectivity='Track-level lift P(genre_top | feature active anywhere in track) / P(genre_top); missing genre is Unknown; descriptive only',
        source_sha256=source_hashes()))
    from .plots import plot
    plot(output)
    write_json(output/'SHA256.json',{p.name:sha(p) for p in sorted(output.iterdir()) if p.is_file()})
    return stats

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifact',required=True); p.add_argument('--audit',required=True); p.add_argument('--output',required=True)
    p.add_argument('--config',default=str(Path(__file__).parent/'configs/analysis.json'))
    p.add_argument('--device',choices=['cpu','mps','cuda'],required=True)
    p.add_argument('--auth',choices=['cli','environment'],default='cli')
    p.add_argument('--limit-tracks',type=int,default=2); p.add_argument('--full-validation',action='store_true')
    p.add_argument('--local-blobs'); p.add_argument('--cache')
    a=p.parse_args()
    if not 1<=a.limit_tracks<=50: p.error('Local smoke limit must be 1–50 tracks')
    if a.full_validation and a.device!='cuda': p.error('Full run reserved for CUDA')
    if a.device=='cuda' and not torch.cuda.is_available(): p.error('CUDA unavailable; no fallback')
    if a.device=='mps' and not torch.backends.mps.is_available(): p.error('MPS unavailable; use explicit CPU')
    torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    model,meta=load(a.artifact,a.device)
    source=Validation(a.audit,a.auth,a.cache,a.local_blobs)
    analyze(model,source,a.output,json.loads(Path(a.config).read_text()),a.device,
            None if a.full_validation else a.limit_tracks,
            'full-validation-cuda' if a.full_validation else 'development-only-no-scientific-conclusions',meta)
if __name__=='__main__': main()
