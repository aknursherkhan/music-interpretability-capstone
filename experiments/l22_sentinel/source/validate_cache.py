#!/usr/bin/env python3
"""Read-only definitive-cache validation; no inference, test data, or figures.

Requires Python >=3.10 and NumPy. Paths default relative to this script's repo.
Integer regressions are exact. Float tolerances are stated in each comparison;
all nonzero differences are recorded even when within tolerance.
"""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import platform
import os
import tempfile
import traceback
import numpy as np

N, P, F, D, K = 2504, 1497, 4096, 1024, 32
V, EVENTS = N * P, N * P * K


def read_csv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def ranks(values):
    """Average ranks for ties, as required by Spearman correlation."""
    order = np.argsort(values, kind='stable')
    sorted_values = values[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_values)) + 1]
    ends = np.r_[starts[1:], len(values)]
    result = np.empty(len(values), dtype=float)
    for start, end in zip(starts, ends):
        result[order[start:end]] = (start + end - 1) / 2 + 1
    return result


class Audit:
    def __init__(self):
        self.checks = []

    def check(self, name, passed, **details):
        self.checks.append(dict(name=name, passed=bool(passed), **details))

    def compare(self, name, actual, expected, rtol=0, atol=0):
        actual, expected = np.asarray(actual), np.asarray(expected)
        close = np.isclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True)
        finite = np.isfinite(actual) & np.isfinite(expected)
        delta = np.abs(actual[finite].astype(float) - expected[finite].astype(float))
        self.check(name, close.all(), rtol=rtol, atol=atol,
                   max_absolute_difference=float(delta.max(initial=0)),
                   nonzero_difference_count=int(np.count_nonzero(delta)),
                   max_relative_difference=float(np.max(delta / np.maximum(np.abs(expected[finite].astype(float)), 1e-300), initial=0)),
                   mismatches=np.argwhere(~close).tolist())


def validate(args, audit, result):
    cache = args.cache.resolve()
    result.update(cache=str(cache), arrays={}, hashes={})
    # macOS SF_DATALESS means the bytes are offloaded, despite an apparent file size.
    offloaded = [str(path.relative_to(cache)) for path in cache.rglob('*')
                 if path.is_file() and getattr(path.stat(), 'st_flags', 0) & 0x40000000]
    result['offloaded_cache_files'] = offloaded
    audit.check('cache_fully_local',not offloaded,offloaded_count=len(offloaded))
    run = json.loads((cache / 'run.json').read_text())
    manifest = json.loads((cache / 'SHA256.json').read_text())
    audit.check('manifest_core_coverage', all(name in manifest for name in ('run.json','track_metadata.csv','position_metadata.csv','provenance/artifact.json','provenance/weights.pt','provenance/gate.json')))
    audit.check('no_incomplete_marker', not (cache/'INCOMPLETE.json').exists())
    artifact=json.loads((cache/'provenance/artifact.json').read_text())
    gate=json.loads((cache/'provenance/gate.json').read_text())
    audit.check('artifact_identity',artifact==run['sae']['artifact'] and artifact['config']['layer']==22 and artifact['semantics']=='raw-recovery')
    audit.check('gate_identity',gate['status']=='passed' and gate['artifact']==artifact)
    audit.check('weights_identity',sha256(cache/'provenance/weights.pt')==artifact['weights_sha256']==run['sae']['weights_sha256'])
    result['manifest_sha256'] = sha256(cache / 'SHA256.json')
    for name, record in [('run', run)]:
        audit.check(name + '_validation_only', record['split'] == 'validation' and record['test_accessed'] is False)
    audit.check('run_complete', run['status'] == 'complete')
    for name, expected in [('tracks', N), ('positions_per_track', P), ('vectors', V)]:
        audit.check('run_' + name, run['activation_corpus'][name] == expected)
    audit.check('sae_dimensions', all(run['sae'][key] == val for key,val in [('layer',22),('d_in',D),('d_sae',F),('top_k',K)]))
    if offloaded:
        raise OSError(f'{len(offloaded)} cache files are offloaded to iCloud; download the cache folder in place and rerun')
    print('Verifying manifest hashes...', flush=True)
    for name, expected in manifest.items():
        path = (cache / name).resolve()
        if not path.is_relative_to(cache):
            audit.check('manifest_path:' + name, False)
            continue
        try:
            actual = sha256(path)
            result['hashes'][name] = actual == expected
        except OSError as exc:
            result['hashes'][name] = str(exc)
        audit.check('sha256:' + name, result['hashes'][name] is True)
    schema = {}
    for axis, size in [('track',N),('position',P)]:
        for suffix in ['count','sum','max','preact_positive_count','preact_positive_sum','preact_max']:
            schema[f'{axis}_feature_{suffix}'] = ((size,F), 'uint16' if suffix.endswith('count') else 'float32')
        for suffix in ['input_mean','input_variance','residual_mean']:
            schema[f'{axis}_{suffix}'] = ((size,D),'float32')
    for name in ['input_squared_norm','reconstruction_squared_norm','residual_squared_norm','input_reconstruction_dot','topk_cutoff','preactivation_mean','preactivation_std','preactivation_max','positive_preactivation_count']:
        schema[name] = ((N,P),'uint16' if name == 'positive_preactivation_count' else 'float32')
    schema.update(sparse_feature_ids=((N,P,K),'uint16'), sparse_feature_values=((N,P,K),'float32'), raw_activation_sample=((N,32,D),'float32'),raw_sample_positions=((32,),'int32'))
    arrays = {}
    for name, (shape, dtype) in schema.items():
        a = np.load(cache / (name + '.npy'), mmap_mode='r', allow_pickle=False)
        arrays[name] = a
        result['arrays'][name] = dict(shape=list(a.shape),dtype=str(a.dtype),read_only=not a.flags.writeable)
        audit.check('schema:' + name,a.shape == shape and str(a.dtype) == dtype and not a.flags.writeable)
        audit.check('manifest_coverage:' + name,name + '.npy' in manifest)
        audit.check('finite:' + name,all(np.isfinite(a[i:i+32]).all() for i in range(0,len(a),32)))
    if any(not c['passed'] for c in audit.checks if c['name'].startswith('schema:')):
        raise ValueError('Unexpected array schema; refusing dependent calculations')
    tracks = read_csv(cache / 'track_metadata.csv')
    positions = read_csv(cache / 'position_metadata.csv')
    audit.check('track_metadata',len(tracks)==N and [int(x['row']) for x in tracks]==list(range(N)) and len({x['track_id'] for x in tracks})==N and all(x['artist_id'] and x['genre_top'] and x['group'].startswith('validation/') for x in tracks))
    audit.check('position_metadata',len(positions)==P and all(int(x['position'])==i and int(x['decoder_token_index'])==i+4 and abs(float(x['earliest_codebook_frame_seconds'])-(i+3)/50)<1e-12 for i,x in enumerate(positions)))
    audit.compare('sample_positions',arrays['raw_sample_positions'],run['raw_sample']['positions'])
    audit.check('raw_sample_record',run['raw_sample']['shape']==[N,32,D] and run['raw_sample']['positions_per_track']==32)
    print('Checking sparse events against track and position summaries...',flush=True)
    pc = np.zeros((P,F),dtype=np.uint64)
    ps = np.zeros((P,F),dtype=np.float64)
    pm = np.zeros((P,F),dtype=np.float32)
    counts = np.zeros(F,dtype=np.uint64)
    sums = np.zeros(F,dtype=np.float64)
    maxima = np.zeros(F,dtype=np.float64)
    active = np.zeros(F,dtype=np.uint64)
    track_sums = np.zeros((N,F), dtype=np.float64)
    bad_tracks = []
    sparse_valid = True
    cutoff_valid = True
    for i in range(N):
        ids = np.asarray(arrays['sparse_feature_ids'][i],dtype=np.int64)
        values = np.asarray(arrays['sparse_feature_values'][i])
        valid = (ids < F).all() and (values >= 0).all() and (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
        sparse_valid &= bool(valid)
        if not valid:
            raise ValueError(f'Invalid sparse events at track {i}')
        cutoff_valid &= bool(np.array_equal(values.min(axis=1), np.maximum(arrays['topk_cutoff'][i],0)))
        audit.check('per_token_positive_cardinality:'+str(i),np.array_equal((values>0).sum(axis=1),np.minimum(arrays['positive_preactivation_count'][i],K)))
        audit.check('per_token_maximum:'+str(i),np.array_equal(values.max(axis=1),np.maximum(arrays['preactivation_max'][i],0)))
        c = np.bincount(ids[values>0],minlength=F).astype(np.uint64)
        s = np.bincount(ids.ravel(),weights=values.ravel(),minlength=F)
        m = np.zeros(F); np.maximum.at(m,ids.ravel(),values.ravel())
        if not (np.array_equal(c, arrays['track_feature_count'][i]) and np.allclose(s,arrays['track_feature_sum'][i],rtol=2e-6,atol=1e-7) and np.array_equal(m,arrays['track_feature_max'][i])):
            bad_tracks.append(i)
        track_sums[i] = s
        counts += c; sums += s; maxima = np.maximum(maxima,m); active += c>0
        rows = np.arange(P)[:,None]
        np.add.at(pc,(rows,ids),values>0); np.add.at(ps,(rows,ids),values); np.maximum.at(pm,(rows,ids),values)
    audit.check('sparse_valid_unique_positive',sparse_valid)
    audit.check('sparse_track_summaries',not bad_tracks,failed_track_rows=bad_tracks, sum_rtol=2e-6,sum_atol=1e-7)
    audit.compare('sparse_track_sum',track_sums,arrays['track_feature_sum'],rtol=2e-6,atol=1e-7)
    audit.check('topk_cutoff_exact',cutoff_valid)
    audit.compare('sparse_position_count',pc,arrays['position_feature_count'])
    audit.compare('sparse_position_sum',ps,arrays['position_feature_sum'],rtol=1e-5,atol=1e-7)
    audit.compare('sparse_position_max',pm,arrays['position_feature_max'])
    expected_events=int(np.minimum(arrays['positive_preactivation_count'],K).sum(dtype=np.uint64))
    audit.check('selected_events',int(counts.sum())==expected_events==run['checks']['selected_positive_events']==run['checks']['expected_selected_positive_events'],actual=int(counts.sum()))
    observed = counts>0
    audit.check('observed_features',int(observed.sum())==run['checks']['observed_selected_features'],actual=int(observed.sum()))
    for axis, limit in [('track',P),('position',N)]:
        c=arrays[axis+'_feature_preact_positive_count']; s=arrays[axis+'_feature_preact_positive_sum']; m=arrays[axis+'_feature_preact_max']
        audit.check(axis+'_preactivation_bounds',(c<=limit).all() and (c>=arrays[axis+'_feature_count']).all() and (s>=0).all() and np.array_equal(c>0,m>0) and (s[c==0]==0).all())
        audit.check(axis+'_variance_nonnegative',(arrays[axis+'_input_variance']>=0).all())
    audit.compare('preactivation_count_axis_totals',arrays['track_feature_preact_positive_count'].sum(axis=0,dtype=np.uint64),arrays['position_feature_preact_positive_count'].sum(axis=0,dtype=np.uint64))
    audit.compare('preactivation_sum_axis_totals',arrays['track_feature_preact_positive_sum'].sum(axis=0,dtype=np.float64),arrays['position_feature_preact_positive_sum'].sum(axis=0,dtype=np.float64),rtol=1e-5,atol=1e-7)
    audit.compare('preactivation_max_axis_totals',arrays['track_feature_preact_max'].max(axis=0),arrays['position_feature_preact_max'].max(axis=0))
    pre=arrays['positive_preactivation_count']
    audit.check('per_vector_preactivation_bounds',((pre>=0)&(pre<=F)).all())
    audit.compare('preactivation_track_totals',pre.sum(axis=1,dtype=np.uint64),arrays['track_feature_preact_positive_count'].sum(axis=1,dtype=np.uint64))
    audit.compare('preactivation_position_totals',pre.sum(axis=0,dtype=np.uint64),arrays['position_feature_preact_positive_count'].sum(axis=1,dtype=np.uint64))
    x,y,r,dot=[arrays[n].astype(np.float64) for n in ['input_squared_norm','reconstruction_squared_norm','residual_squared_norm','input_reconstruction_dot']]
    audit.check('norms_nonnegative',(x>=0).all() and (y>=0).all() and (r>=0).all())
    identity_error=float(np.max(np.abs(x+y-2*dot-r)/np.maximum(r,1e-12)))
    audit.check('reconstruction_identity',identity_error<1e-4,max_relative_error=identity_error,tolerance=1e-4)
    mse=float(r.mean()/D)
    result['baseline']=dict(tracks=N,positions=P,vectors=V,selected_events=int(counts.sum()),
        sparse_slots=EVENTS,observed_features=int(observed.sum()),inactive_features=int((~observed).sum()),coordinate_mse=mse)
    expected_ids=[]
    for group in sorted((args.audit/'validation').glob('group-*')):
        m=json.loads((group/'committed.json').read_text())
        expected_ids += [str(t['track_id']) for t in m['tracks']]
    audit.check('manifest_track_order', [t['track_id'] for t in tracks]==expected_ids)


def write_report(path, text):
    """Atomically update a report, even when its previous version is offloaded."""
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--audit',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    assert not args.output.resolve().is_relative_to(args.cache.resolve())
    args.output.mkdir(parents=True,exist_ok=True)
    audit=Audit();result=dict(script_sha256=sha256(Path(__file__)))
    try: validate(args,audit,result)
    except Exception as exc: audit.check('execution_completed',False,error=str(exc))
    failures=[c for c in audit.checks if not c['passed']]
    result.update(status='FAIL' if failures else 'PASS',checks=audit.checks,failed_check_count=len(failures))
    write_report(args.output/'verification.json',json.dumps(result,indent=2,allow_nan=False)+'\n')
    write_report(args.output/'README.md',f"Layer 22 independent cache validation: {result['status']}\n{len(audit.checks)} checks; {len(failures)} failures.\n")
    print(json.dumps(dict(status=result['status'],baseline=result.get('baseline'),failures=failures),indent=2))
    return int(bool(failures))
if __name__=='__main__': raise SystemExit(main())
