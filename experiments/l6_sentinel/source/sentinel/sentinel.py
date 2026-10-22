"""Thin research observer around unchanged rngfix trainer, evaluator and repository."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'cuda_recovery_rngfix'))
import boot
import argparse
import csv
import json
import math
import re
import time
import numpy as np
import torch
from policy import SHORT, LONG, CADENCE, milestones, select_budget
from recipe import config, configure_runtime
from validate import build
from recovery import IndexedShardSource, Paused, rng_state, set_rng
from provenance import identity, verify_v2
from durable import Repository, digest, encode
from fma_smoke import output_transport
from smoke import azure_store
from capstone_io.activation_loader import ActivationLoader


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def source_identity():
    return {p.name:digest(p.read_bytes()) for p in sorted(HERE.glob('*.py'))}


def make_loader(split, root):
    if split not in ('training', 'validation'):
        raise ValueError('Only training and validation are permitted')
    return ActivationLoader(boot.V2/'metadata/audit', split=split,
                            store=azure_store(), cache_dir=str(root))


def validation(root):
    """Fixed 4096-row diagnostic cohort across eight seeded validation shards."""
    saved = rng_state()
    try:
        loader = make_loader('validation', root)
        shards = [s for s in loader.shards(6, seed=20261018) if s.rows >= 512][:8]
        if len(shards) != 8:
            raise ValueError('Expected eight nonempty validation shards')
        rng = np.random.default_rng(20261018)
        arrays, selection = [], []
        for shard in shards:
            rows = np.sort(rng.choice(shard.rows, 512, replace=False))
            with loader.open_shard(shard) as values:
                arrays.append(np.array(values[rows], copy=True))
            selection.append(dict(group=shard.group, rows=rows.tolist(),
                                  receipt=shard.metadata['receipt']))
        x = np.concatenate(arrays)
        return torch.from_numpy(x), dict(protocol='8 seeded validation shards, 512 rows each, fixed seed 20261018',
            rows=len(x), tensor_sha256=digest(x.tobytes()), selection=selection)
    finally:
        set_rng(saved)


def make_training(horizon, root, resume=False):
    cfg = config('cuda', vectors=horizon, checkpoint_path=root/'unused-upstream-exports')
    loader = make_loader('training', root)
    source = IndexedShardSource(loader)
    if len(source) != 19901 or sum(s.rows for s in source.shards) != SHORT:
        raise ValueError('Authoritative training corpus mismatch')
    run, trainer = build(cfg, source, resume=resume)
    # All scientific fields and fit logic remain unchanged. Suppress only redundant
    # upstream artifact exports; durable saves happen at completed-step boundaries.
    trainer.save_checkpoint = lambda **kwargs: None
    return cfg, trainer, source


def finite_metrics(trainer):
    m = trainer.metrics[-1]
    if not all(math.isfinite(v) for v in (m['loss'], *m['losses'].values(), m['l0'])):
        raise ValueError('Non-finite training metric; stopped')
    return m


def benchmark(root, minutes=20):
    started = time.monotonic()
    x, cohort = validation(root)
    cfg, t, source = make_training(LONG, root)
    torch.cuda.synchronize()
    setup = time.monotonic()-started
    train_start = time.monotonic()
    initial_refills = t.activations_store.refills
    result = {}
    def boundary(trainer):
        finite_metrics(trainer)
        elapsed = time.monotonic()-train_start
        refills = trainer.activations_store.refills-initial_refills
        enough = refills >= 4 and trainer.n_training_steps >= 5000
        if enough or elapsed >= minutes*60 or trainer.n_training_steps >= 12000:
            torch.cuda.synchronize()
            result.update(vectors=trainer.n_training_tokens, optimizer_steps=trainer.n_training_steps,
                          refills=refills, training_seconds=time.monotonic()-train_start,
                          setup_seconds=setup, covered_multiple_refills=enough,
                          downloaded_bytes=source.loader.downloaded_bytes,
                          gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated())
            raise Paused()
    t.on_boundary = boundary
    try:
        try: t.fit()
        except Paused: pass
        began = time.monotonic()
        probe = t.evaluate('preflight', x)
        torch.cuda.synchronize()
        result.update(evaluation_seconds=time.monotonic()-began, validation_probe=probe)
        if not all(math.isfinite(v) for v in probe.values()):
            raise ValueError('Non-finite validation probe')
    finally:
        source.close()
    result['total_seconds'] = time.monotonic()-started
    write_json(root/'benchmark.json', result)
    write_json(root/'validation-cohort.json', cohort)
    return result, cohort


def plan_key(prefix): return prefix+'/sentinel-plan.json'


def prepare(a, transport):
    old, _ = transport.read(plan_key(a.run_prefix))
    if a.resume:
        if old is None: raise ValueError('No remote plan at this prefix')
        plan = json.loads(old)
        if plan['source_identity'] != source_identity(): raise ValueError('Sentinel source mismatch')
        write_json(a.root/'sentinel-plan.json', plan)
        print('GO: existing frozen horizon', plan['horizon'], '; resume without re-benchmarking', flush=True)
        return
    if old is not None: raise ValueError('Prefix already planned: use resume, not a new horizon')
    result, cohort = benchmark(a.root)
    if not result['covered_multiple_refills']:
        print('NO-GO: bounded benchmark did not cover four refills and 5000 steps', flush=True)
        raise SystemExit(2)
    decision = select_budget(result, a.available_hours)
    write_json(a.root/'preflight.json', decision)
    print(json.dumps(decision, indent=2), flush=True)
    if decision['status'] != 'GO': raise SystemExit(2)
    plan = dict(schema=1, run_prefix=a.run_prefix, horizon=decision['horizon'],
                milestones=milestones(decision['horizon']), decision=decision, benchmark=result,
                validation=cohort, source_identity=source_identity(), recovery_cadence_seconds=CADENCE)
    # Immutable plan is committed before any production optimization; no extension.
    body = encode(plan)
    transport.write(plan_key(a.run_prefix), body)
    if transport.read(plan_key(a.run_prefix))[0] != body: raise ValueError('Plan verification failed')
    write_json(a.root/'sentinel-plan.json', plan)
    print('GO: frozen horizon', plan['horizon'], '— plan durably verified; ready for Cell 6', flush=True)


def export(root, plan, state):
    write_json(root/'sentinel-results.json', dict(plan=plan, **state))
    rows = state['rows']
    if rows:
        with (root/'sentinel-metrics.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        x = [r['requested_vectors'] for r in rows]
        fig, ax = plt.subplots()
        ax.plot(x, [r['validation_mse_per_coordinate'] for r in rows], 'o-')
        ax.set(xlabel='Requested training vectors (milestone)', ylabel='Validation coordinate-wise MSE')
        fig.tight_layout(); fig.savefig(root/'validation-mse.png'); plt.close(fig)
        fig, axes = plt.subplots(2, 1, sharex=True)
        axes[0].plot(x, [r['validation_l0'] for r in rows], 'o-'); axes[0].set_ylabel('Mean active features (L0)')
        axes[1].plot(x, [r['validation_inactive_fraction'] for r in rows], 'o-')
        axes[1].set(xlabel='Requested training vectors (milestone)', ylabel='Inactive fraction')
        fig.tight_layout(); fig.savefig(root/'feature-health.png'); plt.close(fig)


def train(a, transport):
    raw, _ = transport.read(plan_key(a.run_prefix))
    if raw is None: raise ValueError('Run preflight first')
    plan = json.loads(raw)
    if plan['source_identity'] != source_identity() or plan['run_prefix'] != a.run_prefix:
        raise ValueError('Plan/source identity mismatch')
    if plan['milestones'] != milestones(plan['horizon']): raise ValueError('Milestone policy mismatch')
    session_start = time.monotonic()
    x, cohort = validation(a.root)
    if cohort != plan['validation']: raise ValueError('Validation cohort changed')
    pointer, _ = transport.read(a.run_prefix+'/LATEST.json')
    if pointer is not None and not a.resume: raise ValueError('Checkpoint exists: explicitly resume')
    cfg, t, source = make_training(plan['horizon'], a.root, resume=pointer is not None)
    corpus = dict(kind='FMA-medium-authoritative', split='training', layer=6,
                  retained_tracks=19901, vectors_per_layer=SHORT, sentinel_plan_sha256=digest(raw))
    repo = Repository(transport, a.run_prefix, identity(cfg, corpus))
    if pointer is not None:
        before = time.monotonic(); checkpoint, receipt = repo.load(); t.restore(checkpoint)
        write_json(a.root/'load-receipt.json', dict(**receipt, seconds=time.monotonic()-before))
        del checkpoint
    state = t.evaluations.setdefault('_sentinel', dict(rows=[], training_wall_seconds=0., evaluation_seconds=0.,
        completed_save_seconds=0., completed_saves=0, refills=0, status='running'))
    write_json(a.root/'sentinel-plan.json', plan)
    if t.n_training_tokens >= plan['horizon']:
        export(a.root, plan, state); source.close()
        print('COMPLETE: restored final checkpoint; results exported'); return
    state['status'] = 'running'
    # Timer deliberately excludes evaluation and recovery callback costs.
    tick = time.monotonic(); last_save = tick
    def save():
        nonlocal last_save
        before = time.monotonic()
        receipt = repo.save(t.snapshot())
        state['completed_save_seconds'] += time.monotonic()-before
        state['completed_saves'] += 1
        write_json(a.root/'latest-save-receipt.json', dict(**receipt, actual_vectors=t.n_training_tokens))
        last_save = time.monotonic()
        print('DURABLE:', t.n_training_tokens, 'vectors;', receipt['generation'], flush=True)
    def boundary(trainer):
        nonlocal tick
        state['training_wall_seconds'] += time.monotonic()-tick
        m = finite_metrics(trainer)
        state['refills'] = trainer.activations_store.refills
        done = {row['requested_vectors'] for row in state['rows']}
        for requested in plan['milestones']:
            if requested <= trainer.n_training_tokens and requested not in done:
                if not 0 <= trainer.n_training_tokens-requested < 32:
                    raise ValueError('Missed milestone boundary')
                before = time.monotonic(); probe = trainer.evaluate(str(requested), x)
                if not all(math.isfinite(v) for v in probe.values()): raise ValueError('Non-finite validation')
                state['evaluation_seconds'] += time.monotonic()-before
                row = dict(requested_vectors=requested, actual_vectors=trainer.n_training_tokens,
                    optimizer_steps=trainer.n_training_steps, training_total_loss=m['loss'],
                    training_reconstruction_loss=m['losses']['mse_loss'],
                    training_loss_components_json=json.dumps(m['losses'], sort_keys=True),
                    training_l0=m['l0'], validation_mse_per_coordinate=probe['mse'],
                    validation_l0=probe['l0'], validation_inactive_fraction=probe['inactive_fraction'],
                    lr_used=m['lr'], l1_coefficient_used=m['l1'],
                    training_wall_seconds=state['training_wall_seconds'],
                    evaluation_seconds=state['evaluation_seconds'],
                    completed_save_seconds=state['completed_save_seconds'], refills=state['refills'],
                    session_downloaded_bytes=source.loader.downloaded_bytes,
                    gpu_allocated_bytes=torch.cuda.memory_allocated(),
                    gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated())
                state['rows'].append(row)
                # Compact local results; callbacks must not perturb training RNGs.
                saved_rng = rng_state()
                try: export(a.root, plan, state)
                finally: set_rng(saved_rng)
                print('MILESTONE:', json.dumps(row), flush=True)
        complete = trainer.n_training_tokens >= plan['horizon']
        session_end = time.monotonic()-session_start >= a.session_hours*3600
        if complete or session_end or time.monotonic()-last_save >= CADENCE:
            state['status'] = 'complete' if complete else 'paused' if session_end else 'running'
            save()
        if complete or session_end:
            raise Paused()
        tick = time.monotonic()
    t.on_boundary = boundary
    try:
        try: t.fit()
        except Paused: pass
        export(a.root, plan, state)
        print('COMPLETE' if state['status']=='complete' else 'PAUSED: resume this prefix in next session', flush=True)
    finally:
        source.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare','train'])
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--run-prefix', required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--allow-output-write', action='store_true')
    p.add_argument('--allow-activation-downloads', action='store_true')
    p.add_argument('--available-hours', type=float, default=30)
    p.add_argument('--session-hours', type=float, default=9)
    a = p.parse_args()
    if not re.fullmatch(r'sentinel/l6-4x-k32/[a-zA-Z0-9_-]{8,80}', a.run_prefix):
        p.error('Use a new sentinel/l6-4x-k32/<unique-id> prefix')
    if not a.allow_output_write or not a.allow_activation_downloads:
        p.error('Explicit activation-read and output-write opt-ins required')
    if not 0 < a.session_hours <= 9: p.error('Session window must be >0 and <=9 hours')
    a.root.mkdir(parents=True, exist_ok=True)
    configure_runtime('cuda'); verify_v2()
    transport = output_transport(True)
    if a.action=='prepare': prepare(a, transport)
    else: train(a, transport)

if __name__=='__main__': main()
