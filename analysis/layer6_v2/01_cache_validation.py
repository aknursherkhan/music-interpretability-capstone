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
    cache, old = args.cache.resolve(), args.v1.resolve()
    result.update(cache=str(cache), v1=str(old), arrays={}, hashes={})
    # macOS SF_DATALESS means the bytes are offloaded, despite an apparent file size.
    offloaded = [str(path.relative_to(cache)) for path in cache.rglob('*')
                 if path.is_file() and getattr(path.stat(), 'st_flags', 0) & 0x40000000]
    result['offloaded_cache_files'] = offloaded
    audit.check('cache_fully_local',not offloaded,offloaded_count=len(offloaded))
    run = json.loads((cache / 'run.json').read_text())
    post = json.loads((cache / 'POSTRUN_VERIFY.json').read_text())
    manifest = json.loads((cache / 'SHA256.json').read_text())
    result['recorded_postrun'] = post
    result['manifest_sha256'] = sha256(cache / 'SHA256.json')
    for name, record in [('run', run), ('postrun', post)]:
        audit.check(name + '_validation_only', record['split'] == 'validation' and record['test_accessed'] is False)
    audit.check('run_complete', run['status'] == 'complete')
    audit.check('postrun_passed', post['status'] == 'passed')
    for name, expected in [('tracks', N), ('positions_per_track', P), ('vectors', V)]:
        audit.check('run_' + name, run['activation_corpus'][name] == expected)
        audit.check('postrun_' + name, post[name] == expected)
    audit.check('run_events', run['checks']['selected_positive_events'] == EVENTS == run['checks']['expected_selected_positive_events'])
    audit.check('recorded_observed', run['checks']['observed_selected_features'] == post['observed_selected_features'] == 362)
    audit.check('postrun_events', post['selected_events'] == EVENTS)
    audit.check('sae_dimensions', all(run['sae'][key] == val for key,val in [('layer',6),('d_in',D),('d_sae',F),('top_k',K)]))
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
        valid = (ids < F).all() and (values > 0).all() and (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
        sparse_valid &= bool(valid)
        if not valid:
            raise ValueError(f'Invalid sparse events at track {i}')
        cutoff_valid &= bool(np.array_equal(values.min(axis=1), arrays['topk_cutoff'][i]))
        c = np.bincount(ids.ravel(),minlength=F).astype(np.uint64)
        s = np.bincount(ids.ravel(),weights=values.ravel(),minlength=F)
        m = np.zeros(F); np.maximum.at(m,ids.ravel(),values.ravel())
        if not (np.array_equal(c, arrays['track_feature_count'][i]) and np.allclose(s,arrays['track_feature_sum'][i],rtol=2e-6,atol=1e-7) and np.array_equal(m,arrays['track_feature_max'][i])):
            bad_tracks.append(i)
        track_sums[i] = s
        counts += c; sums += s; maxima = np.maximum(maxima,m); active += c>0
        rows = np.arange(P)[:,None]
        np.add.at(pc,(rows,ids),1); np.add.at(ps,(rows,ids),values); np.maximum.at(pm,(rows,ids),values)
    audit.check('sparse_valid_unique_positive',sparse_valid)
    audit.check('sparse_track_summaries',not bad_tracks,failed_track_rows=bad_tracks, sum_rtol=2e-6,sum_atol=1e-7)
    audit.compare('sparse_track_sum',track_sums,arrays['track_feature_sum'],rtol=2e-6,atol=1e-7)
    audit.check('topk_cutoff_exact',cutoff_valid)
    audit.compare('sparse_position_count',pc,arrays['position_feature_count'])
    audit.compare('sparse_position_sum',ps,arrays['position_feature_sum'],rtol=1e-5,atol=1e-7)
    audit.compare('sparse_position_max',pm,arrays['position_feature_max'])
    audit.check('selected_events',int(counts.sum())==EVENTS,actual=int(counts.sum()))
    observed = counts>0
    audit.check('observed_features',int(observed.sum())==362,actual=int(observed.sum()))
    for axis, limit in [('track',P),('position',N)]:
        c=arrays[axis+'_feature_preact_positive_count']; s=arrays[axis+'_feature_preact_positive_sum']; m=arrays[axis+'_feature_preact_max']
        audit.check(axis+'_preactivation_bounds',(c<=limit).all() and (c>=arrays[axis+'_feature_count']).all() and (s>=0).all() and np.array_equal(c>0,m>0) and (s[c==0]==0).all())
        audit.check(axis+'_variance_nonnegative',(arrays[axis+'_input_variance']>=0).all())
    audit.compare('preactivation_count_axis_totals',arrays['track_feature_preact_positive_count'].sum(axis=0,dtype=np.uint64),arrays['position_feature_preact_positive_count'].sum(axis=0,dtype=np.uint64))
    audit.compare('preactivation_sum_axis_totals',arrays['track_feature_preact_positive_sum'].sum(axis=0,dtype=np.float64),arrays['position_feature_preact_positive_sum'].sum(axis=0,dtype=np.float64),rtol=1e-5,atol=1e-7)
    audit.compare('preactivation_max_axis_totals',arrays['track_feature_preact_max'].max(axis=0),arrays['position_feature_preact_max'].max(axis=0))
    pre=arrays['positive_preactivation_count']
    audit.check('per_vector_preactivation_bounds',((pre>=K)&(pre<=F)).all())
    audit.compare('preactivation_track_totals',pre.sum(axis=1,dtype=np.uint64),arrays['track_feature_preact_positive_count'].sum(axis=1,dtype=np.uint64))
    audit.compare('preactivation_position_totals',pre.sum(axis=0,dtype=np.uint64),arrays['position_feature_preact_positive_count'].sum(axis=1,dtype=np.uint64))
    x,y,r,dot=[arrays[n].astype(np.float64) for n in ['input_squared_norm','reconstruction_squared_norm','residual_squared_norm','input_reconstruction_dot']]
    audit.check('norms_nonnegative',(x>=0).all() and (y>=0).all() and (r>=0).all())
    identity_error=float(np.max(np.abs(x+y-2*dot-r)/np.maximum(r,1e-12)))
    audit.check('reconstruction_identity',identity_error<1e-4,max_relative_error=identity_error,tolerance=1e-4)
    mse=float(r.mean()/D)
    audit.compare('postrun_mse',mse,post['full_validation_coordinate_mse'],rtol=1e-12)
    fraction=counts/V
    mean=np.divide(sums,counts,out=np.full(F,np.nan),where=observed)
    maximum=np.where(observed,maxima,np.nan)
    prevalence=active/N
    rho=float(np.corrcoef(ranks(fraction[observed]),ranks(mean[observed]))[0,1])
    cumulative=np.cumsum(np.sort(counts)[::-1],dtype=np.uint64)
    concentration={str(percent):int(np.searchsorted(cumulative,EVENTS*percent/100)+1) for percent in [50,90]}
    audit.check('concentration_50',concentration['50']==89,actual=concentration['50'])
    audit.check('concentration_90',concentration['90']==245,actual=concentration['90'])
    audit.compare('spearman_approx',rho,-0.720,atol=0.0005)
    metrics=dict(activation_count=counts,activation_fraction=fraction,active_tracks=active,track_prevalence=prevalence,mean_positive_activation=mean,max_positive_activation=maximum,activation_mass=sums)
    result['baseline'] = dict(tracks=N,positions=P,vectors=V,selected_events=int(counts.sum()),observed_features=int(observed.sum()),spearman=rho,concentration=concentration,coordinate_mse=mse,
        known_features={str(i):{name:float(value[i]) for name,value in metrics.items()} for i in [467,3998,2334,2051]})
    unavailable = [name for name in ['tables/feature_metrics.csv','tables/spearman_correlations.csv','REPORT.md'] if (old/name).stat().st_flags & 0x40000000]
    if unavailable:
        raise OSError('EDA v1 reference files still offloaded: ' + ', '.join(unavailable))
    print('Comparing cache-derived metrics with EDA v1...', flush=True)
    baseline=read_csv(old/'tables/feature_metrics.csv')
    audit.check('v1_feature_ids',len(baseline)==F and sorted(int(row['feature_id']) for row in baseline)==list(range(F)))
    baseline=sorted(baseline,key=lambda row:int(row['feature_id']))
    for feature_id in [467,3998,2334,2051]:
        audit.compare(f'v1:known_feature_{feature_id}_firing_fraction',fraction[feature_id],float(baseline[feature_id]['activation_fraction']),rtol=1e-12,atol=1e-15)
    for name,actual in metrics.items():
        expected=np.array([float(row[name]) if row[name] else np.nan for row in baseline])
        rtol,atol=(0,0) if name in ['activation_count','active_tracks'] else ((2e-6,1e-7) if name in ['mean_positive_activation','activation_mass'] else (1e-12,1e-15))
        audit.compare('v1:'+name,actual,expected,rtol=rtol,atol=atol)
    correlation=read_csv(old/'tables/spearman_correlations.csv')
    old_rho=float(next(row['mean_positive_activation'] for row in correlation if row['']=='activation_fraction'))
    audit.compare('v1:spearman',rho,old_rho,atol=1e-12)
    result['v1_input_hashes']={name:sha256(old/name) for name in ['tables/feature_metrics.csv','tables/spearman_correlations.csv','REPORT.md']}
    with (args.output/'feature_regression_baseline.csv').open('w',newline='') as handle:
        writer=csv.writer(handle);writer.writerow(['feature_id',*metrics])
        for i in range(F):
            writer.writerow([i,*[value[i] if np.isfinite(value[i]) else '' for value in metrics.values()]])


def write_report(path, text):
    """Atomically update a report, even when its previous version is offloaded."""
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def main():
    root=Path(__file__).resolve().parents[2]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=root/'data/validation-cache/l6-4x-k32-definitive-validation-cache')
    parser.add_argument('--v1',type=Path,default=root/'outputs/layer6_eda')
    parser.add_argument('--output',type=Path,default=root/'outputs/layer6_v2/01_cache_validation')
    args=parser.parse_args()
    if args.output.resolve().is_relative_to(args.cache.resolve()) or args.output.resolve().is_relative_to(args.v1.resolve()):
        parser.error('Output must not be inside the cache or v1 outputs')
    args.output.mkdir(parents=True,exist_ok=True)
    audit=Audit()
    result=dict(created_utc=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),numpy=np.__version__,script_sha256=sha256(Path(__file__)),scope='Step 1 only; cache read-only; no test split opened',notes=[
        'Preactivation maxima use *_feature_preact_max.npy and include signed preactivations; positive-only maxima can be obtained by clamping at zero.',
        'Split isolation is supported by hashed run/postrun declarations and validation-only metadata. This audit cannot retrospectively prove every historical file access.',
        'Metrics are reconstructed from every sparse selected event, independently of summary CSVs. Float32 aggregate rounding is reported; tolerance does not erase differences.'])
    try:
        validate(args,audit,result)
    except Exception as exc:
        audit.check('execution_completed',False,error=f'{type(exc).__name__}: {exc}')
        result['exception']=traceback.format_exc()
    failures=[c for c in audit.checks if not c['passed']]
    result.update(checks=audit.checks,all_checks_passed=not failures,eda_v2_can_proceed=not failures,failed_check_count=len(failures))
    differences=[c for c in audit.checks if c.get('nonzero_difference_count',0)>0]
    for check in differences:
        name = check['name']
        if name in ['sparse_track_sum', 'sparse_position_sum', 'preactivation_sum_axis_totals']:
            interpretation = 'Float32 storage/accumulation rounding; exact sparse counts and maxima agree.'
        elif name == 'spearman_approx':
            interpretation = 'Expected difference from the three-decimal reference -0.720.'
        else:
            interpretation = 'Tiny decimal CSV/binary floating-point round-trip or calculation difference.'
        check['interpretation'] = interpretation if check['passed'] else 'Substantive or unresolved: exceeds the stated tolerance.'
    result['discrepancy_summary'] = {
        'failed_checks': len(failures),
        'nonexact_comparisons_within_tolerance': sum(c['passed'] for c in differences),
        'interpretation': 'No substantive discrepancies.' if not failures else 'Resolve failed or unavailable checks before proceeding.'}
    write_report(args.output/'verification.json', json.dumps(result,indent=2,allow_nan=False)+'\n')
    lines = ['# Layer-6 cache validation : Step 1', '',
             'Result: **PASSED : EDA v2 is cleared to proceed.**' if not failures else 'Result: **BLOCKED/FAIL : EDA v2 is not cleared.**', '',
             f"{len(audit.checks)} checks; {len(failures)} failures. Manifest entries checked: {len(result.get('hashes',{}))}. Arrays checked: {len(result.get('arrays',{}))}.", '',
             'The cache was opened read-only with memory mapping. The test split was not opened. No figures, candidate rankings, commits or pushes were made.', '']
    baseline = result.get('baseline')
    if baseline:
        lines += ['## Baseline', '',
                  f"- {baseline['tracks']:,} validation tracks × {baseline['positions']:,} positions = {baseline['vectors']:,} vectors.",
                  f"- {baseline['selected_events']:,} positive selected events; {baseline['observed_features']} observed features.",
                  f"- Spearman correlation: {baseline['spearman']:.16f}.",
                  f"- Event concentration: {baseline['concentration']['50']} features for 50%; {baseline['concentration']['90']} for 90%.", '',
                  '| Feature | Selected events | Firing fraction |', '|---|---:|---:|']
        for feature, metrics in baseline['known_features'].items():
            lines.append(f"| {feature} | {int(metrics['activation_count']):,} | {metrics['activation_fraction']:.16g} |")
        lines += ['', 'All-feature counts, firing fractions, active-track counts/prevalence, positive means/maxima and activation masses are compared with the unchanged v1 feature table. Cache-derived values are in feature_regression_baseline.csv after a completed run.', '']
    lines += ['## Numerical differences', '', 'All nonexact comparisons are listed below. Tolerances were not widened.', '',
              '| Comparison | Nonexact values | Max absolute difference | Max relative difference | Interpretation |', '|---|---:|---:|---:|---|']
    for check in differences:
        lines.append(f"| {check['name']} | {check['nonzero_difference_count']:,} | {check['max_absolute_difference']:.12g} | {check['max_relative_difference']:.12g} | {check['interpretation']} |")
    identity = next((c for c in audit.checks if c['name']=='reconstruction_identity'), None)
    if identity:
        lines += ['', f"Reconstruction identity maximum relative error: {identity['max_relative_error']:.12g}, below the fixed 1e-4 tolerance. This is consistent with float32 norm/dot-product rounding."]
    lines += ['', '## Failed checks', '', *([f"- {c['name']}: {json.dumps(c)}" for c in failures] or ['None.']), '', '## Scope and reproduction', '', *result['notes'], '',
              'Requires Python 3.10+ and NumPy. From the Capstone root:', '', '```sh', 'python3 analysis/layer6_v2/01_cache_validation.py', '```', '',
              'The successful run used the bundled Python 3.12 runtime because the system Python lacks NumPy. Full shapes/dtypes, tolerances, provenance hashes and check results are in verification.json. The baseline CSV is ordered by feature ID, not candidate rank.']
    write_report(args.output/'README.md', '\n'.join(lines)+'\n')
    print(json.dumps(dict(all_checks_passed=not failures,failures=failures,baseline=result.get('baseline'),output=str(args.output)),indent=2),flush=True)
    return int(bool(failures))


if __name__=='__main__':
    raise SystemExit(main())
