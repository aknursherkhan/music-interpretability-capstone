"""Linear Layer 22 orchestration. Scientific training remains the frozen upstream code."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'sentinel'))
import sentinel
import boot
import numpy as np
import torch
from recipe import config, configure_runtime
from recovery import IndexedShardSource
from provenance import verify_v2
from durable import encode, digest
from fma_smoke import output_transport
from capstone.feature_analysis.common import sha, runtime, Reader

REQUESTED, ACTUAL, UPDATES = 29791797, 29791808, 930994
AUDIT=BASE/'cuda_migration_v2/metadata/audit'
ALLOWED_DIFF={'hook_layer':(5,21),'hook_name':('hook_layers.5','hook_layers.21')}

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False,default=str)+'\n')
    tmp.replace(path)

def verify_package():
    inventory=json.loads((BASE/'INVENTORY.json').read_text())
    for name,expected in inventory.items():
        p=BASE/name
        assert p.resolve().is_relative_to(BASE) and not p.is_symlink()
        assert sha(p)==expected, 'Package changed: '+name
    verify_v2()
    return sha(BASE/'INVENTORY.json')

def frozen_config(root):
    cfg=config('cuda',vectors=REQUESTED,layer=22,checkpoint_path=root/'unused-upstream-exports')
    current=cfg.to_dict()
    for key in ('checkpoint_path','wandb_id','run_name'):current.pop(key,None)
    current=json.loads(json.dumps(current,default=str))
    original=json.loads((BASE/'anchors/layer6_config.json').read_text())
    diffs={k:{'layer6':original.get(k),'layer22':current.get(k)} for k in original.keys()|current.keys() if original.get(k)!=current.get(k)}
    unexpected={k:v for k,v in diffs.items() if k not in ALLOWED_DIFF or (v['layer6'],v['layer22'])!=ALLOWED_DIFF[k]}
    report=dict(status='FAIL' if unexpected else 'PASS',differences=diffs,unexpected=unexpected,
                baseline_sha256=sha(BASE/'anchors/layer6_config.json'),layer22_config=current,
                implicit_upstream_settings=dict(adam_eps=1e-8,adam_weight_decay=0,gradient_clip=1.0,
                    mse='coordinate sum then token mean',scientific_checkpoint='completed fixed horizon',
                    actual_vectors=ACTUAL,updates=UPDATES),
                operational_changes=['Layer 22 activation and output paths','Fixed sentinel horizon; no budget-search benchmark',
                                     'Single validation cache pass with dynamic measured feature totals'])
    write(root/'layer22_vs_layer6_config_diff.json',report)
    write(root/'layer22_config.json',current)
    if unexpected:raise ValueError('Scientific recipe differs: '+str(unexpected))
    print(json.dumps(current,indent=2));print('Recipe comparison PASS: only hook_layer and hook_name differ')
    return cfg

def environment(root):
    verify_package();configure_runtime('cuda')
    import platform, importlib.metadata
    import azure.identity, azure.storage.blob, sae_lens, omegaconf
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot
    from sae_lens.training.training_sae import TrainingSAE, TrainingSAEConfig
    assert platform.python_version()=='3.10.21'
    assert torch.__version__=='2.3.0+cu121' and torch.version.cuda=='12.1'
    assert sae_lens.__version__=='5.3.2' and importlib.metadata.version('sae-lens')=='5.3.2'
    assert 'T4' in torch.cuda.get_device_name(0), 'Select a T4 to match the sentinel hardware'
    assert shutil.disk_usage(root).free >= 12*1024**3, 'Need at least 12 GiB free after environment setup'
    info=runtime();info['package_inventory_sha256']=sha(BASE/'INVENTORY.json')
    write(root/'environment.json',info)
    freeze=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
    (root/'requirements-freeze.txt').write_text(freeze)
    print(json.dumps(info,indent=2))
    frozen_config(root)

def loader(split,root):
    assert split in ('training','validation')
    return sentinel.make_loader(split,root)

def datasets(root,remote=True):
    result={}; ids={}
    for split,n,v in [('training',19901,REQUESTED),('validation',2504,3748488)]:
        obj=loader(split,root)
        shards=obj.shards(22)
        assert obj.run_id=='701b7fd280b321aefa307f7d5043b00e0f78688512c51602e0923214ffdea79b'
        protocol=json.loads((AUDIT/'run.json').read_text())['protocol']
        assert dict(zip(protocol['layers'],protocol['block_indices']))[22]==21
        ids[split]=[t['track_id'] for s in shards for t in s.metadata['tracks']]
        assert len(ids[split])==len(set(ids[split]))==n
        assert sum(s.rows for s in shards)==v
        assert len(shards)==(1246 if split=='training' else 157)
        assert len({s.group for s in shards})==len(shards)
        for s in shards:
            assert s.layer==22 and s.metadata['blob'].endswith('/layer-22.npy')
            assert '/'+split+'/' in s.metadata['blob']
            assert s.metadata['dtype']=='float32' and s.metadata['shape'][1]==1024
        # Properties only for all authoritative shards; no bulk activation download.
        if remote:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(lambda s:obj.store.check(s.metadata['blob'],s.metadata['receipt']),shards))
        result[split]=dict(tracks=n,vectors=v,shards=len(shards),prefix=obj.prefix+'/'+split,
            layer=22,dtype='float32',width=1024,metadata_order_sha256=digest(encode([s.metadata for s in shards])))
    assert set(ids['training']).isdisjoint(ids['validation'])
    src=IndexedShardSource(loader('training',root),layer=22)
    again=IndexedShardSource(loader('training',root),layer=22)
    expected={(i,j) for i,s in enumerate(src.shards) for j in range(len(s.metadata['tracks']))}
    assert src.order==again.order and len(src.order)==len(set(src.order)) and set(src.order)==expected
    result['loader']=dict(seed=42,order_sha256=digest(encode(src.order)),track_visits_per_cycle=len(src.order),
        max_shard_bytes=128*1024**2,policy='original seeded shard/track order plus upstream buffer shuffle/recycling',
        unique_pass_claim=False,normalization='none')
    write(root/'dataset_preflight.json',result)
    print(json.dumps(result,indent=2))
    return result

def smoke(root):
    """Two optimizer steps on 64 copied rows; no production object or loader cursor."""
    from sae_lens.training.training_sae import TrainingSAE,TrainingSAEConfig
    cfg=frozen_config(root)
    data=loader('training',root);s=next(s for s in data.shards(22) if s.rows>=64)
    with data.open_shard(s) as a: rows=np.array(a[:64],copy=True)
    configure_runtime('cuda')
    model=TrainingSAE(TrainingSAEConfig.from_dict(cfg.get_training_sae_cfg_dict()))
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg.lr,betas=(cfg.adam_beta1,cfg.adam_beta2))
    assert optimizer.defaults['eps']==1e-8 and optimizer.defaults['weight_decay']==0
    losses=[]
    for batch in np.split(rows,2):
        x=torch.from_numpy(batch).to('cuda'); model.set_decoder_norm_to_unit_norm()
        out=model.training_forward_pass(x,current_l1_coefficient=cfg.l1_coefficient,dead_neuron_mask=None)
        z=out.feature_acts
        assert z.shape==(32,4096) and out.sae_out.shape==(32,1024)
        pre=(x-model.b_dec)@model.W_enc+model.b_enc
        expected=torch.minimum((pre>0).sum(-1),torch.tensor(32,device='cuda'))
        assert torch.equal((z>0).sum(-1),expected)
        top=pre.topk(32,dim=-1)
        manual=torch.zeros_like(z).scatter_(-1,top.indices,top.values.relu())
        torch.testing.assert_close(z,manual,rtol=1e-5,atol=1e-6)
        assert torch.equal(z>0,manual>0) and torch.isfinite(out.loss)
        out.loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        torch.nn.utils.clip_grad_norm_(model.parameters(),1)
        optimizer.step();optimizer.zero_grad(set_to_none=True)
        assert all(torch.isfinite(p).all() for p in model.parameters())
        losses.append(float(out.loss))
    write(root/'smoke.json',dict(status='PASS',steps=2,rows=64,losses=losses,receipt=data.verified,
        production_model_touched=False,initialization='disposable model; full geometric median only in production runner'))
    del model,optimizer;torch.cuda.empty_cache()
    configure_runtime('cuda')

_validation=sentinel.validation
def cached_cohort(root):
    path=root/'diagnostic-cohort.npy';meta_path=root/'validation-cohort.json'
    if path.exists() and meta_path.exists():
        x=np.load(path,allow_pickle=False);meta=json.loads(meta_path.read_text())
        assert x.shape==(4096,1024) and x.dtype==np.float32 and np.isfinite(x).all()
        assert digest(x.tobytes())==meta['tensor_sha256']
        return torch.from_numpy(x),meta
    x,meta=_validation(root)
    np.save(path,x.numpy(),allow_pickle=False);write(meta_path,meta)
    return x,meta
sentinel.validation=cached_cohort

def prepare(a,transport):
    environment(a.root)
    for name in ('AZURE_TENANT_ID','AZURE_CLIENT_ID','AZURE_CLIENT_SECRET'):
        assert os.environ.get(name), 'Missing Kaggle secret '+name
    datasets(a.root)
    marker=a.run_prefix+'/connectivity.json';body=encode({'purpose':'Layer 22 output permission preflight'})
    existing,_=transport.read(marker)
    if existing is None:transport.write(marker,body)
    assert transport.read(marker)[0]==body
    smoke(a.root)
    _,cohort=cached_cohort(a.root)
    old,_=transport.read(sentinel.plan_key(a.run_prefix))
    if old is not None:
        assert a.resume,'Existing plan: set RESUME=True; do not create a second run'
        plan=json.loads(old)
        assert plan['horizon']==REQUESTED and plan['source_identity']==sentinel.source_identity()
        assert plan['validation']==cohort and plan['run_prefix']==a.run_prefix
    else:
        assert not a.resume,'No existing plan for requested resume prefix'
        assert a.available_hours>=22, 'Allow at least 22 remaining GPU hours; no automatic reduction of the frozen horizon'
        plan=dict(schema=1,run_prefix=a.run_prefix,horizon=REQUESTED,milestones=sentinel.milestones(REQUESTED),
            validation=cohort,source_identity=sentinel.source_identity(),recovery_cadence_seconds=sentinel.CADENCE,
            decision=dict(status='GO',horizon=REQUESTED,reason='Exact frozen completed Layer 6 exposure; no horizon search',
                          available_gpu_hours=a.available_hours,quota_estimate_is_not_guarantee=True))
        raw=encode(plan);transport.write(sentinel.plan_key(a.run_prefix),raw)
        assert transport.read(sentinel.plan_key(a.run_prefix))[0]==raw
    write(a.root/'sentinel-plan.json',plan)
    write(a.root/'preflight.json',dict(status='PASS',run_prefix=a.run_prefix,package_sha=verify_package(),
        environment=runtime(),config_sha=sha(a.root/'layer22_config.json'),cohort_sha=cohort['tensor_sha256']))
    print('PASS: frozen plan durably verified; training is ready')

def persist_directory(a,transport,folder,label):
    """Known-key immutable upload, byte-hash readback, manifest committed last."""
    files={str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob('*')) if p.is_file()}
    from azure.core.exceptions import ResourceNotFoundError
    for rel,h in files.items():
        key=a.run_prefix+'/artifacts/'+label+'/'+rel
        client=transport.client.get_blob_client(key)
        try:props=client.get_blob_properties()
        except ResourceNotFoundError: props=None
        if props is None:
            with (folder/rel).open('rb') as f:client.upload_blob(f,overwrite=False,metadata={'sha256':h},max_concurrency=1)
        digest_remote=hashlib.sha256();size=0
        for chunk in client.download_blob(max_concurrency=1).chunks():digest_remote.update(chunk);size+=len(chunk)
        assert digest_remote.hexdigest()==h and size==(folder/rel).stat().st_size,'Upload verification failed: '+rel
    index=encode(files);key=a.run_prefix+'/artifacts/'+label+'/INDEX.json'
    prior,_=transport.read(key)
    if prior is None:transport.write(key,index)
    else:assert prior==index,'Immutable artifact index changed'
    assert transport.read(key)[0]==index
    write(a.root/('upload-'+label+'.json'),dict(status='PASS',files=len(files),prefix=a.run_prefix+'/artifacts/'+label,
        index_sha256=digest(index),verified='downloaded bytes and SHA256 for every artifact'))

def restore_directory(a,transport,folder,label):
    raw,_=transport.read(a.run_prefix+'/artifacts/'+label+'/INDEX.json')
    if raw is None:return False
    for rel,h in json.loads(raw).items():
        path=folder/rel
        assert path.resolve().is_relative_to(folder.resolve())
        if path.exists() and sha(path)==h:continue
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(path.suffix+'.download')
        with tmp.open('wb') as f:transport.client.download_blob(a.run_prefix+'/artifacts/'+label+'/'+rel).readinto(f)
        assert sha(tmp)==h
        tmp.replace(path)
    return True

def run_command(args,root,name):
    # Stream progress to notebook and keep a durable local log without secret values.
    with (root/(name+'.log')).open('a') as log:
        p=subprocess.Popen([sys.executable,*map(str,args)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in p.stdout:log.write(line);log.flush();print(line,end='',flush=True)
        if p.wait():raise RuntimeError(name+' failed; inspect '+str(root/(name+'.log')))

def export(a,transport):
    folder=a.root/'exports'
    if not restore_directory(a,transport,folder,'exports'):
        if not folder.exists():
            pending=a.root/'exports.pending'
            if pending.exists():
                import uuid
                pending.rename(a.root/('exports.interrupted-'+uuid.uuid4().hex))
            run_command(['-m','capstone.feature_analysis.export','--auth','environment','--output',pending,
                         '--expected-plan',a.root/'sentinel-plan.json'],a.root,'export')
            pending.rename(folder)
        from capstone.feature_analysis.model import load
        model,meta=load(folder/'raw-recovery','cpu')
        normalized,nmeta=load(folder/'authors-final-normalized','cpu')
        assert nmeta['provenance']==meta['provenance']
        for key in ('W_enc','b_enc','b_dec'):assert torch.equal(getattr(model,key),getattr(normalized,key))
        assert meta['provenance']['run_prefix']==a.run_prefix
        assert json.loads((folder/'sentinel-plan.json').read_text())==json.loads((a.root/'sentinel-plan.json').read_text())
        persist_directory(a,transport,folder,'exports')
    frozen_config(a.root)

def gate(a,transport):
    folder=a.root/'gate';folder.mkdir(exist_ok=True)
    if not restore_directory(a,transport,folder,'gate'):
        path=folder/'gate.json'
        if not path.exists():
            run_command(['-m','capstone.feature_analysis.gate','--reference-root',BASE/'cuda_migration_v2',
                '--exports',a.root/'exports','--audit',AUDIT,'--expected-plan',a.root/'sentinel-plan.json','--output',path],a.root,'gate')
        g=json.loads(path.read_text());assert g['status']=='passed'
        assert g['artifact']==json.loads((a.root/'exports/raw-recovery/artifact.json').read_text())
        persist_directory(a,transport,folder,'gate')

def cache(a,transport):
    folder=a.root/'cache'
    if restore_directory(a,transport,folder,'cache'):print('Restored complete cache: no inference rerun');return
    if folder.exists():
        assert not (folder/'INCOMPLETE.json').exists(),'Partial cache retained. Preserve it and use a fresh cache output folder after inspecting failure.'
        assert (folder/'SHA256.json').exists(),'Incomplete cache: do not overwrite'
        for rel,h in json.loads((folder/'SHA256.json').read_text()).items():assert sha(folder/rel)==h
    else:
        assert shutil.disk_usage(a.root).free>=6*1024**3
        run_command([BASE/'build_cache.py','--root',BASE,'--artifact',a.root/'exports/raw-recovery',
            '--audit',AUDIT,'--output',folder,'--gate',a.root/'gate/gate.json'],a.root,'build-cache')
    persist_directory(a,transport,folder,'cache')

def validate(a,transport):
    folder=a.root/'cache-validation'
    if not restore_directory(a,transport,folder,'cache-validation'):
        run_command([BASE/'validate_cache.py','--cache',a.root/'cache','--audit',AUDIT,'--output',folder],a.root,'cache-validation')
        assert json.loads((folder/'verification.json').read_text())['status']=='PASS'
        persist_directory(a,transport,folder,'cache-validation')

def finalize(a,transport):
    if restore_directory(a,transport,a.root/'evidence','evidence'):
        summary=json.loads((a.root/'evidence/FINAL_SUMMARY.json').read_text())
        assert summary['status']=='PASS' and summary['checkpoint']['run_prefix']==a.run_prefix
        write(a.root/'FINAL_SUMMARY.json',summary)
        print(json.dumps(summary,indent=2));return
    diff=json.loads((a.root/'layer22_vs_layer6_config_diff.json').read_text())
    g=json.loads((a.root/'gate/gate.json').read_text())
    report=json.loads((a.root/'cache-validation/verification.json').read_text())
    meta=json.loads((a.root/'exports/raw-recovery/artifact.json').read_text())
    assert diff['status']==report['status']=='PASS' and g['status']=='passed'
    summary=dict(status='PASS',layer=22,expansion=4,k=32,environment=runtime(),
        train_tracks=19901,validation_tracks=2504,requested_vectors=REQUESTED,actual_vectors=ACTUAL,updates=UPDATES,
        final_diagnostic=meta['sentinel_final'],validation=report['baseline'],weight_sha256=meta['weights_sha256'],
        durable_root='sae-production-v2/'+a.run_prefix,checkpoint=meta['provenance'],
        cache_manifest_sha256=sha(a.root/'cache/SHA256.json'),gate='PASS',cache_validation='PASS',
        recipe_differences=diff['differences'],test_accessed=False)
    evidence=a.root/'evidence';evidence.mkdir(exist_ok=True)
    write(evidence/'FINAL_SUMMARY.json',summary)
    for p in a.root.iterdir():
        if p.is_file() and p.suffix in ('.json','.csv','.log','.txt'):shutil.copy2(p,evidence/p.name)
    shutil.copy2(BASE/'INVENTORY.json',evidence/'CODE_INVENTORY.json')
    persist_directory(a,transport,evidence,'evidence')
    write(a.root/'FINAL_SUMMARY.json',summary)
    print(json.dumps(summary,indent=2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['environment','config','prepare','train','export','gate','cache','validate','finalize'])
    p.add_argument('--root',type=Path,required=True);p.add_argument('--run-prefix',required=True)
    p.add_argument('--resume',action='store_true');p.add_argument('--available-hours',type=float,default=30)
    p.add_argument('--session-hours',type=float,default=8)
    a=p.parse_args()
    import re
    assert re.fullmatch(r'sentinel/l22-4x-k32/[a-zA-Z0-9_-]{8,80}',a.run_prefix)
    assert 0<a.session_hours<=8,'Leave time for recovery upload before session expiry'
    a.root.mkdir(parents=True,exist_ok=True)
    os.environ['L22_RUN_PREFIX']=a.run_prefix
    os.environ['PYTHONPATH']=str(BASE)
    os.chdir(BASE)
    verify_package();configure_runtime('cuda')
    if a.action=='environment':environment(a.root);return
    if a.action=='config':frozen_config(a.root);return
    transport=output_transport(True)
    if a.action=='prepare':prepare(a,transport);return
    preflight=json.loads((a.root/'preflight.json').read_text())
    assert preflight['status']=='PASS' and preflight['run_prefix']==a.run_prefix
    assert preflight['package_sha']==verify_package() and preflight['environment']==runtime()
    if a.action=='train':
        import fcntl
        lock=(a.root/'training.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen_config(a.root)
        assert preflight['config_sha']==sha(a.root/'layer22_config.json')
        if restore_directory(a,transport,a.root/'exports','exports'):
            print('Final export already durable; skipping training entirely');return
        # If only a recovery checkpoint exists the audited trainer enforces explicit
        # resume, exact environment identity, RNG/state restore, and completion guard.
        # Config inspection / Azure calls may use Python RNG. Match original entry
        # exactly: fresh seed immediately before the production config/init path.
        configure_runtime('cuda')
        sentinel.train(a,transport)
        result=json.loads((a.root/'sentinel-results.json').read_text())
        if result['status']!='complete':
            print('PAUSED: use the same prefix and RESUME=True in the next session')
            raise SystemExit(3)
    else:globals()[a.action](a,transport)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        failure=dict(status='FAIL',stage=sys.argv[1] if len(sys.argv)>1 else 'startup',
                     layer=22,expansion=4,k=32,error_type=type(exc).__name__,
                     instruction='Stop; inspect this stage log. Never bypass a failed gate.',test_accessed=False)
        if '--root' in sys.argv:
            write(Path(sys.argv[sys.argv.index('--root')+1])/'FAILURE_SUMMARY.json',failure)
        print(json.dumps(failure,indent=2),flush=True)
        raise
