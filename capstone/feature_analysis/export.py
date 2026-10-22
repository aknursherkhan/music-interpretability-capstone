"""Verify and extract completed checkpoint model tensors on CPU; never restore a trainer."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
import torch
from .common import Reader, PREFIX, REQUESTED, ACTUAL, STEPS, sha, canonical, write_json
from .model import validate_weights, load

def tensor_hashes(weights):
    return {k:hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for k,v in weights.items()}

def normalize_decoder(weights):
    """Released authors save_checkpoint semantics; never rescale the encoder."""
    result={k:v.clone() for k,v in weights.items()}
    result['W_dec'] /= torch.norm(result['W_dec'], dim=1, keepdim=True).clamp(min=1e-8)
    return result

def write_artifacts(output, weights, config, provenance, final, plan):
    from .common import runtime, source_hashes
    output=Path(output)
    output.mkdir(parents=True)
    pre=torch.norm(weights['W_dec'],dim=1).tolist()
    raw_hashes=tensor_hashes(weights)
    for name, w in [('raw-recovery',weights),('authors-final-normalized',normalize_decoder(weights))]:
        root=output/name; root.mkdir()
        torch.save(w,root/'weights.pt')
        write_json(root/'artifact.json',dict(schema=1,config={**config,'layer':6},
            semantics=name,
            counter=dict(requested_vectors=REQUESTED,actual_vectors=ACTUAL,optimizer_steps=STEPS),
            weights_sha256=sha(root/'weights.pt'),tensor_sha256=tensor_hashes(w),
            provenance=provenance,
            transformation=dict(operation='identity' if name=='raw-recovery' else
                'W_dec /= torch.norm(W_dec, dim=1, keepdim=True).clamp(min=1e-8)',
                normalize_sae_decoder=True,min_norm=1e-8,device='cpu',dtype='float32',
                source_tensor_sha256=raw_hashes,encoder_unchanged=True,
                decoder_row_norms_before=pre,decoder_row_norms_after=torch.norm(w['W_dec'],dim=1).tolist(),
                note='Authors formula on CPU; CUDA normalization may differ in rounding. Reconstruction can change; feature activations cannot.'),
            sentinel_final=final,export=dict(runtime=runtime(),source_sha256=source_hashes(),inference_only=True)))
        load(root,'cpu')
    write_json(output/'sentinel-plan.json',plan)

def export(reader, output, expected_plan):
    output=Path(output)
    if not PREFIX:
        raise ValueError('Set CAPSTONE_SENTINEL_PREFIX for the frozen checkpoint')
    if output.exists(): raise ValueError('Use a fresh output path; existing exports are immutable')
    anchor=json.loads(Path(expected_plan).read_text())
    with tempfile.TemporaryDirectory(prefix='sae-export-') as tmp:
        tmp=Path(tmp)
        reader.download(PREFIX+'/sentinel-plan.json',tmp/'plan.json')
        plan=json.loads((tmp/'plan.json').read_text())
        if plan != anchor or plan['horizon'] != REQUESTED or plan['run_prefix'] != PREFIX:
            raise ValueError('Frozen plan mismatch')
        reader.download(PREFIX+'/LATEST.json',tmp/'pointer.json')
        pointer=json.loads((tmp/'pointer.json').read_text()); prov=pointer['provenance']
        cfg=prov['scientific_config']; corpus=prov['corpus']
        expected={'architecture':'standard','d_in':1024,'d_sae':4096,'activation_fn':'topk',
                  'activation_fn_kwargs':{'k':32},'apply_b_dec_to_input':True,
                  'normalize_activations':'none','dtype':'float32'}
        for k,v in {**expected,'hook_layer':5,'training_tokens':REQUESTED,
                    'train_batch_size_tokens':32,'seed':42,'finetuning_tokens':0,'normalize_sae_decoder':True}.items():
            if cfg.get(k) != v: raise ValueError('Unexpected scientific config: '+k)
        if (pointer['schema'] != 1 or corpus.get('sentinel_plan_sha256') != sha(tmp/'plan.json')
            or corpus.get('layer') != 6 or corpus.get('split') != 'training'
            or corpus.get('vectors_per_layer') != REQUESTED or corpus.get('retained_tracks') != 19901
            or prov.get('sae_lens') != '5.3.2'
            or prov.get('upstream_commit') != 'a378cbb264f409c5b79413e78e7f2f10f19a45dc'):
            raise ValueError('Checkpoint provenance mismatch')
        # Fail closed on latest: never silently export an earlier incomplete generation.
        entry=pointer['generations'][0]; generation=entry['generation']
        if len(generation)!=32 or any(c not in '0123456789abcdef' for c in generation):
            raise ValueError('Invalid generation')
        base=PREFIX+'/generations/'+generation+'/'
        reader.download(base+'manifest.json',tmp/'manifest.json')
        if sha(tmp/'manifest.json') != entry['manifest_sha256']: raise ValueError('Manifest digest mismatch')
        m=json.loads((tmp/'manifest.json').read_text())
        if m['schema'] != 1 or m['generation'] != generation or m['provenance'] != prov:
            raise ValueError('Manifest identity mismatch')
        reader.download(base+'state.pt',tmp/'state.pt')
        if (tmp/'state.pt').stat().st_size != m['size'] or sha(tmp/'state.pt') != m['sha256']:
            raise ValueError('Checkpoint checksum/size mismatch')
        # Own authenticated, hash-verified recovery snapshot contains Python/NumPy state.
        # CPU map avoids CUDA allocation; no RNG/optimizer/store state is applied.
        state=torch.load(tmp/'state.pt',map_location='cpu',weights_only=False,mmap=True)
        t=state['trainer']; observer=state['evaluations']['_sentinel']
        if (t['n_training_tokens'] != ACTUAL or t['n_training_steps'] != STEPS
                or observer['status'] != 'complete'):
            raise ValueError('Checkpoint is not completed at the frozen horizon')
        final=observer['rows'][-1]
        if any(final[k] != v for k,v in dict(requested_vectors=REQUESTED,
                   actual_vectors=ACTUAL,optimizer_steps=STEPS).items()):
            raise ValueError('Final milestone mismatch')
        weights={k:v.detach().cpu().contiguous().clone() for k,v in state['model'].items()}
        validate_weights(weights)
        provenance=dict(run_prefix=PREFIX,generation=generation,checkpoint_sha256=m['sha256'],
            manifest_sha256=sha(tmp/'manifest.json'),pointer_sha256=sha(tmp/'pointer.json'),
            plan_sha256=sha(tmp/'plan.json'),training=prov)
        write_artifacts(output, weights, expected, provenance, final, plan)
    return output

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True); p.add_argument('--auth',choices=['cli','environment'],default='cli')
    p.add_argument('--expected-plan',required=True)
    a=p.parse_args(); print(export(Reader('sae-production-v2',a.auth),a.output,a.expected_plan))
if __name__=='__main__': main()
