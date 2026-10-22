import json
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from capstone.feature_analysis.common import REQUESTED, ACTUAL, STEPS, canonical, sha, write_json
from capstone.feature_analysis.export import export
from capstone.feature_analysis.model import SAE, SHAPES, load
from capstone.feature_analysis.stats import Statistics
from capstone.feature_analysis.run import analyze

@pytest.fixture(autouse=True)
def synthetic_prefix(monkeypatch):
    import importlib
    for name in ['common', 'export']:
        monkeypatch.setattr(importlib.import_module('capstone.feature_analysis.'+name), 'PREFIX', 'sentinel/l6-4x-k32/synthetic-test')

@pytest.fixture(scope='module')
def weights():
    g=torch.Generator().manual_seed(72)
    return {k:torch.randn(shape,generator=g)*0.02 for k,shape in SHAPES.items()}

def test_encoder_matches_audited_source(weights):
    # Execute the actual audited TopK class, independent of our sparse implementation.
    import ast
    source=Path(__file__).with_name('reference_topk.py').read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='TopK')
    from typing import Callable
    ns={'torch':torch,'nn':torch.nn,'Callable':Callable}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<audited TopK>','exec'),ns)
    x=torch.randn((19,1024),generator=torch.Generator().manual_seed(8))
    pre=(x-weights['b_dec'])@weights['W_enc']+weights['b_enc']
    expected=ns['TopK'](32)(pre)
    torch.testing.assert_close(SAE(weights).encode(x),expected,rtol=0,atol=0)

@pytest.mark.parametrize('batch',[1,3,9])
def test_statistics_dense_oracle(batch):
    # Includes inactive features, zero/negative preactivations, ties and repeated track peaks.
    dense=np.array([[1,0,3,0,0],[2,0,3,0,0],[2,1,0,0,0],[0,0,0,0,0],
                    [4,1,0,0,0],[0,2,3,0,0],[1,0,3,0,0]],dtype=np.float32)
    s=Statistics(features=5,top_n=2)
    offset=0
    for tid,n,g in [(10,4,'Rock'),(20,3,'Unknown')]:
        s.begin(dict(track_id=tid,genre_top=g,artist_id=1,group='validation/group-00000'))
        for start in range(0,n,batch):
            z=dense[offset+start:offset+min(start+batch,n)]
            s.update(np.tile(np.arange(5),(len(z),1)),z,start)
        s.end(); offset+=n
    np.testing.assert_array_equal(s.count,(dense>0).sum(0))
    np.testing.assert_allclose(s.total,dense.sum(0))
    np.testing.assert_array_equal(s.active_tracks,(dense[:4]>0).any(0).astype(int)+(dense[4:]>0).any(0))
    assert s.vectors==7 and s.tracks==2
    expected=[]
    for f in range(5):
        candidates=[]
        for r in range(7):
            tid,pos=(10,r) if r<4 else (20,r-4)
            if dense[r,f]>0: candidates.append((float(dense[r,f]),-tid,-pos,str(tid)))
        expected.append(sorted(candidates,reverse=True)[:2])
    assert [sorted(h,reverse=True) for h in s.heaps]==expected
    rows=list(s.genres()); r=next(r for r in rows if r['feature_id']==1 and r['genre_top']=='Rock')
    assert r['lift']==1.0
    assert list(s.summaries())[4]['mean_positive_activation'] is None
    assert list(s.examples())[0]['timestamp_seconds']==0.06

class LocalReader:
    def __init__(self, root): self.root=root
    def download(self,key,path,etag=None): Path(path).write_bytes((self.root/key).read_bytes())

def fixture_checkpoint(root,weights,incomplete=False):
    from capstone.feature_analysis.common import PREFIX
    base=root/PREFIX; base.mkdir(parents=True)
    plan=json.loads(Path(Path(__file__).with_name('synthetic-plan.json')).read_text())
    (base/'sentinel-plan.json').write_bytes(canonical(plan))
    cfg=dict(architecture='standard',d_in=1024,d_sae=4096,activation_fn='topk',activation_fn_kwargs={'k':32},
             apply_b_dec_to_input=True,normalize_activations='none',dtype='float32',hook_layer=5,
             training_tokens=REQUESTED,train_batch_size_tokens=32,seed=42,finetuning_tokens=0,normalize_sae_decoder=True)
    prov=dict(scientific_config=cfg,corpus=dict(layer=6,split='training',retained_tracks=19901,
        vectors_per_layer=REQUESTED,sentinel_plan_sha256=sha(base/'sentinel-plan.json')),
        sae_lens='5.3.2',upstream_commit='a378cbb264f409c5b79413e78e7f2f10f19a45dc')
    generation='a'*32; gd=base/'generations'/generation; gd.mkdir(parents=True)
    state=dict(model=weights,trainer=dict(n_training_tokens=32 if incomplete else ACTUAL,n_training_steps=STEPS),
               evaluations={'_sentinel':dict(status='complete',rows=[dict(requested_vectors=REQUESTED,actual_vectors=ACTUAL,optimizer_steps=STEPS)])},
               optimizer={'must_not_export':torch.zeros(3)},rng={'must_not_restore':torch.get_rng_state()})
    torch.save(state,gd/'state.pt')
    write_json(gd/'manifest.json',dict(schema=1,generation=generation,provenance=prov,size=(gd/'state.pt').stat().st_size,sha256=sha(gd/'state.pt')))
    write_json(base/'LATEST.json',dict(schema=1,provenance=prov,generations=[dict(generation=generation,manifest_sha256=sha(gd/'manifest.json'))]))
    return base

def test_export_portable_and_immutable(tmp_path,weights):
    fixture_checkpoint(tmp_path/'remote',weights)
    before=torch.get_rng_state().clone()
    out=export(LocalReader(tmp_path/'remote'),tmp_path/'artifact',Path(__file__).with_name('synthetic-plan.json'))
    assert torch.equal(before,torch.get_rng_state())
    out=out/'raw-recovery'
    assert set(torch.load(out/'weights.pt',weights_only=True))==set(SHAPES)
    sae,meta=load(out)
    assert set(p.name for p in out.iterdir())=={'weights.pt','artifact.json'}
    for k,v in weights.items(): assert torch.equal(getattr(sae,k),v)
    with pytest.raises(ValueError,match='fresh'): export(LocalReader(tmp_path/'remote'),out.parent,Path(__file__).with_name('synthetic-plan.json'))
    with (out/'weights.pt').open('ab') as f: f.write(b'corrupt')
    with pytest.raises(ValueError,match='checksum'): load(out)

def test_incomplete_export_rejected(tmp_path,weights):
    fixture_checkpoint(tmp_path/'remote',weights,True)
    with pytest.raises(ValueError,match='not completed'):
        export(LocalReader(tmp_path/'remote'),tmp_path/'artifact',Path(__file__).with_name('synthetic-plan.json'))
    assert not (tmp_path/'artifact').exists()

def test_checkpoint_corruption_rejected(tmp_path,weights):
    base=fixture_checkpoint(tmp_path/'remote',weights)
    with (base/'generations'/('a'*32)/'state.pt').open('ab') as f: f.write(b'x')
    with pytest.raises(ValueError,match='checksum'):
        export(LocalReader(tmp_path/'remote'),tmp_path/'artifact',Path(__file__).with_name('synthetic-plan.json'))

class SyntheticSource:
    def __init__(self): self.loader=SimpleNamespace(run_id='synthetic-only'); self.receipts=[]; self.metadata_sha256={}
    def tracks(self,limit):
        for tid,genre in [(1,'Synthetic A'),(2,'Synthetic B')]:
            x=np.random.default_rng(tid).normal(size=(1497,1024)).astype(np.float32)
            yield dict(track_id=tid,genre_top=genre,artist_id=tid,group='synthetic',token_indices=list(range(4,1501))),x

def synthetic_smoke(output,device='cpu'):
    g=torch.Generator().manual_seed(72)
    weights={k:torch.randn(shape,generator=g)*0.02 for k,shape in SHAPES.items()}
    model=SAE(weights,device)
    config=json.loads(Path('capstone/feature_analysis/configs/analysis.json').read_text())
    return analyze(model,SyntheticSource(),output,config,device,2,'synthetic-development-only',{'synthetic':True})

def test_zero_padded_ids_export_csv(tmp_path):
    import csv
    from capstone.feature_analysis.run import csv_write
    actual=json.loads((Path(__file__).parent/'synthetic-track.json').read_text())
    assert actual['track_id']=='000148'
    s=Statistics(features=2,top_n=2)
    for tid in ['000150','000148']:
        # Synthetic metadata with the same zero-padded ID and token-index schema.
        meta=dict(track_id=tid,genre_top='Rock',artist_id=actual['artist_id'],
                  group='validation/group-00000',token_indices=actual['extraction']['retained_token_indices'])
        s.begin(meta); s.update(np.array([[0,1]]),np.array([[2.,0.]]),0); s.end()
    rows=list(s.examples())
    assert [r['track_id'] for r in rows]==['000148','000150']
    assert all(r['artist_id']==actual['artist_id'] and r['genre_top']=='Rock' for r in rows)
    csv_write(tmp_path/'examples.csv',rows)
    with (tmp_path/'examples.csv').open() as f:
        assert [r['track_id'] for r in csv.DictReader(f)]==['000148','000150']


def test_normalization_is_authors_formula_and_preserves_encoding(weights):
    from capstone.feature_analysis.export import normalize_decoder
    w={k:v.clone() for k,v in weights.items()}
    w['W_dec'][0].zero_(); w['W_dec'][1].fill_(1e-12)
    before={k:v.clone() for k,v in w.items()}
    normalized=normalize_decoder(w)
    expected=w['W_dec']/torch.norm(w['W_dec'],dim=1,keepdim=True).clamp(min=1e-8)
    assert torch.equal(normalized['W_dec'],expected)
    for k in w:
        assert torch.equal(w[k],before[k])
        if k!='W_dec': assert torch.equal(normalized[k],w[k])
    x=torch.randn(7,1024)
    assert torch.equal(SAE(w).encode(x),SAE(normalized).encode(x))


def test_both_artifacts_provenance(tmp_path,weights):
    fixture_checkpoint(tmp_path/'remote',weights)
    out=export(LocalReader(tmp_path/'remote'),tmp_path/'exports',Path(__file__).with_name('synthetic-plan.json'))
    raw,rm=load(out/'raw-recovery'); norm,nm=load(out/'authors-final-normalized')
    assert rm['provenance']==nm['provenance']
    assert rm['semantics']=='raw-recovery' and nm['semantics']=='authors-final-normalized'
    assert len(nm['transformation']['decoder_row_norms_after'])==4096
    assert rm['tensor_sha256']['W_dec']!=nm['tensor_sha256']['W_dec']
    for k in ('W_enc','b_enc','b_dec'): assert rm['tensor_sha256'][k]==nm['tensor_sha256'][k]
    assert 'vendor/capstone_io/activation_loader.py' in rm['export']['source_sha256']
    assert 'CUBLAS_WORKSPACE_CONFIG' in rm['export']['runtime']
    x=torch.randn(5,1024)
    assert torch.equal(raw.encode(x),norm.encode(x))


def test_gate_metrics_use_raw_decoder_and_fail_closed(weights):
    from capstone.feature_analysis.gate import metrics,compare_metrics
    from capstone.feature_analysis.export import normalize_decoder
    x=torch.randn(5,1024); z=SAE(weights).encode(x)
    raw=metrics(x,z,weights['W_dec'],weights['b_dec'])
    normalized=metrics(x,z,normalize_decoder(weights)['W_dec'],weights['b_dec'])
    compare_metrics(raw,raw)
    assert raw['validation_mse_per_coordinate']!=normalized['validation_mse_per_coordinate']
    with pytest.raises(ValueError): compare_metrics(normalized,raw)
    with pytest.raises(ValueError): compare_metrics({**raw,'validation_inactive_fraction':0},raw)


def test_saved_cohort_hash_and_receipts(tmp_path):
    import hashlib
    from capstone.feature_analysis.gate import cohort
    x=np.random.default_rng(12).normal(size=(4096,1024)).astype(np.float32)
    path=tmp_path/'shard.npy'; np.save(path,x)
    receipt=dict(bytes=path.stat().st_size,sha256=sha(path),etag='test')
    shard=SimpleNamespace(group='validation/group-00000',metadata=dict(
        blob='shard.npy',receipt=receipt,shape=list(x.shape)))
    source=SimpleNamespace(loader=SimpleNamespace(shards=lambda layer:[shard]),
        reader=LocalReader(tmp_path),receipts=[])
    plan={'validation':dict(rows=4096,tensor_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
        selection=[dict(group=shard.group,rows=list(range(4096)),receipt=receipt)])}
    assert torch.equal(cohort(source,plan),torch.from_numpy(x))
    plan['validation']['tensor_sha256']='0'*64
    with pytest.raises(ValueError,match='tensor hash'): cohort(source,plan)
    plan['validation']['selection'][0]['receipt']={**receipt,'etag':'wrong'}
    with pytest.raises(ValueError,match='receipt'): cohort(source,plan)


def test_validation_metadata_provenance():
    from capstone.feature_analysis.data import Validation
    root=Path(os.environ.get('CAPSTONE_AUDIT_DIR', 'inputs/metadata/audit'))
    if not root.exists(): pytest.skip('Bundled audit metadata unavailable')
    source=Validation(root,local_blobs='inputs/unused-no-downloads')
    assert len(source.metadata_sha256)==2+2*len(source.loader.groups)
    assert source.metadata_sha256['run.json']==sha(root/'run.json')
    assert 'validation/group-00000/committed.json' in source.metadata_sha256
