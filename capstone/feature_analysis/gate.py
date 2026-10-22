"""CUDA-only, read-only equivalence and saved-cohort gate; never constructs a trainer."""
import argparse
import hashlib
import importlib.metadata
import inspect
import json
import tempfile
import sys
from pathlib import Path
import numpy as np
import torch
from .common import Reader, sha, write_json, runtime, source_hashes
from .data import Validation
from .model import load
from .export import tensor_hashes


def cohort(source, plan):
    selection=plan['validation']; arrays=[]
    shards={s.group:s for s in source.loader.shards(6)}
    for item in selection['selection']:
        shard=shards[item['group']]; receipt=shard.metadata['receipt']
        if receipt!=item['receipt']: raise ValueError('Cohort receipt mismatch')
        with tempfile.TemporaryDirectory(prefix='sae-gate-') as tmp:
            path=Path(tmp)/'shard.npy'
            source.reader.download(shard.metadata['blob'],path,receipt['etag'])
            if path.stat().st_size!=receipt['bytes'] or sha(path)!=receipt['sha256']:
                raise ValueError('Cohort shard checksum mismatch')
            values=np.load(path,allow_pickle=False,mmap_mode='r')
            try:
                if list(values.shape)!=shard.metadata['shape'] or values.dtype!=np.float32:
                    raise ValueError('Cohort layout mismatch')
                arrays.append(np.array(values[item['rows']],copy=True))
            finally: values._mmap.close()
            source.receipts.append(dict(blob=shard.metadata['blob'],**receipt))
    x=np.concatenate(arrays)
    if x.shape!=(4096,1024) or len(x)!=selection['rows'] or not np.isfinite(x).all():
        raise ValueError('Invalid diagnostic cohort')
    if hashlib.sha256(x.tobytes()).hexdigest()!=selection['tensor_sha256']:
        raise ValueError('Diagnostic tensor hash mismatch')
    return torch.from_numpy(x)


def metrics(x,z,w_dec,b_dec):
    return dict(validation_l0=float(z.gt(0).sum(-1).float().mean()),
        validation_inactive_fraction=float(z.gt(0).any(0).logical_not().float().mean()),
        validation_mse_per_coordinate=float(((z@w_dec+b_dec)-x).square().mean()))


def compare_metrics(actual, saved):
    for key in ('validation_l0','validation_inactive_fraction'):
        if actual[key]!=saved[key]: raise ValueError('Sentinel metric mismatch: '+key)
    if not np.isclose(actual['validation_mse_per_coordinate'],saved['validation_mse_per_coordinate'],rtol=1e-5,atol=1e-8):
        raise ValueError('Sentinel reconstruction MSE mismatch')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-root',required=True)
    p.add_argument('--expected-plan',required=True)
    p.add_argument('--exports',required=True); p.add_argument('--audit',required=True)
    p.add_argument('--output',required=True); p.add_argument('--auth',choices=['cli','environment'],default='environment')
    a=p.parse_args(); output=Path(a.output)
    if output.exists(): raise ValueError('Fresh gate output required')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required; no fallback')
    reference_root=Path(a.reference_root)
    inventory=reference_root/'SHA256SUMS'
    if sha(inventory)!='137a772f41ccb829aae47c0abc8627b166a8c8fe2c79fa78238029601670450a':
        raise ValueError('Unaudited sentinel reference inventory')
    for line in inventory.read_text().splitlines():
        digest,name=line.split('  ',1)
        if sha(reference_root/name)!=digest: raise ValueError('Changed reference source: '+name)
    sys.path.insert(0,str(reference_root/'reference/sae-lens-5.3.2'))
    if torch.__version__.split('+')[0]!='2.3.0' or importlib.metadata.version('sae-lens')!='5.3.2':
        raise RuntimeError('Use pinned sentinel environment: torch 2.3.0 / SAE Lens 5.3.2')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    from sae_lens.training.training_sae import TrainingSAE, TrainingSAEConfig
    root=Path(a.exports)
    raw,meta=load(root/'raw-recovery','cuda')
    normalized,nmeta=load(root/'authors-final-normalized','cuda')
    if meta['semantics']!='raw-recovery' or nmeta['semantics']!='authors-final-normalized':
        raise ValueError('Wrong artifact semantics')
    prov=meta['provenance']
    if nmeta['provenance']!=prov: raise ValueError('Derivative provenance mismatch')
    plan=json.loads((root/'sentinel-plan.json').read_text())
    # Compare semantic plan with external frozen anchor (JSON formatting may differ).
    if plan!=json.loads(Path(a.expected_plan).read_text()):
        raise ValueError('Frozen plan mismatch')
    with tempfile.TemporaryDirectory(prefix='sae-gate-checkpoint-') as tmp:
        path=Path(tmp)/'state.pt'
        Reader('sae-production-v2',a.auth).download(prov['run_prefix']+'/generations/'+prov['generation']+'/state.pt',path)
        if sha(path)!=prov['checkpoint_sha256']: raise ValueError('Raw checkpoint hash mismatch')
        state=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        if tensor_hashes(state['model'])!=meta['tensor_sha256']:
            raise ValueError('Raw export differs from checkpoint')
        # TrainingSAEConfig fields come from the same saved scientific configuration.
        cfg={**prov['training']['scientific_config'],'device':'cuda',
             'activation_fn_str':prov['training']['scientific_config']['activation_fn'],
             'finetuning_scaling_factor':False}
        reference=TrainingSAE(TrainingSAEConfig.from_dict(cfg))
        reference.load_state_dict(state['model'],strict=True); reference.eval()
        saved=state['evaluations']['_sentinel']['rows'][-1]
        if saved!=meta['sentinel_final']: raise ValueError('Saved diagnostic mismatch')
        source=Validation(a.audit,a.auth)
        x=cohort(source,plan).to('cuda')
        with torch.inference_mode():
            z=raw.encode(x); expected=reference.encode(x)
            torch.testing.assert_close(z,expected,rtol=1e-5,atol=1e-6)
            if not torch.equal(z.gt(0),expected.gt(0)): raise ValueError('Positive TopK support differs')
            torch.testing.assert_close(z,normalized.encode(x),rtol=0,atol=0)
            observed=metrics(x,z,raw.W_dec,raw.b_dec)
            reference_metrics=metrics(x,expected,reference.W_dec,reference.b_dec)
            compare_metrics(observed,saved); compare_metrics(reference_metrics,saved)
        write_json(output,dict(status='passed',scope='4096-row saved diagnostic cohort only',
            metrics=observed,reference_metrics=reference_metrics,saved=saved,
            encode_max_absolute_error=float((z-expected).abs().max()),
            tolerance=dict(encode_rtol=1e-5,encode_atol=1e-6,positive_support='exact',
                raw_vs_normalized='bit-exact',mse_rtol=1e-5,mse_atol=1e-8,l0_and_inactive='exact'),
            runtime=runtime(),artifact=meta,normalized_artifact=nmeta,
            source_sha256=source_hashes(),metadata_sha256=source.metadata_sha256,
            reference_source_sha256={str(Path(inspect.getfile(c))):sha(inspect.getfile(c))
                for c in (TrainingSAE,TrainingSAE.__bases__[0])},receipts=source.receipts))
    print('PASS: saved diagnostic cohort and encoder equivalence; full validation not launched')

if __name__=='__main__': main()
