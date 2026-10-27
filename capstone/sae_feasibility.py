"""Bounded raw layer-12 SAE feasibility; never a production trainer.

Run `python -m capstone.sae_feasibility --help`. Artifacts live outside Git.
Each batch trial is isolated, atomic results resume only with matching identities.
"""
import argparse
import json
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from capstone.smoke import REPO, REVISION, audio_path, load_manifest, sha256


def atomic_json(path, data):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sync(device):
    if device == 'mps':
        torch.mps.synchronize()


def memory(device):
    # macOS ru_maxrss is bytes; Linux is KiB. RSS high-water includes startup.
    result = {'process_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
              (1 if sys.platform == 'darwin' else 1024)}
    try:
        import psutil
        result['process_rss_bytes'] = psutil.Process().memory_info().rss
        result['system_available_bytes'] = psutil.virtual_memory().available
    except ImportError:
        result['process_rss_bytes'] = None
    if device == 'mps':
        for name in ('current_allocated_memory', 'driver_allocated_memory', 'recommended_max_memory'):
            fn = getattr(torch.mps, name, None)
            result[name + '_bytes'] = fn() if fn else None
    return result


class TopKSAE(nn.Module):
    """Independent reference-shaped Kaiming weights; unit decoder atoms."""
    def __init__(self, width, features, k, bias):
        super().__init__()
        if not 0 < k <= features:
            raise ValueError('k must be within dictionary size')
        self.k = k
        self.encoder = nn.Parameter(nn.init.kaiming_uniform_(torch.empty(width, features)))
        self.decoder = nn.Parameter(nn.init.kaiming_uniform_(torch.empty(features, width)))
        self.encoder_bias = nn.Parameter(torch.zeros(features))
        self.decoder_bias = nn.Parameter(bias.detach().clone())
        self.normalize_decoder()

    @torch.no_grad()
    def normalize_decoder(self):
        self.decoder.div_(self.decoder.norm(dim=1, keepdim=True).clamp_min(1e-8))

    def forward(self, x):
        h = (x - self.decoder_bias) @ self.encoder + self.encoder_bias
        values, indices = torch.topk(h, self.k, dim=-1)
        z = torch.zeros_like(h).scatter(-1, indices, values.relu())
        return z @ self.decoder + self.decoder_bias


def optimizer(model):
    return torch.optim.Adam(model.parameters(), lr=3e-4, betas=(0.0, 0.999), foreach=False)


@torch.no_grad()
def geometric_median(x, maxiter=100, ftol=1e-20):
    """Weiszfeld, matching installed SAE Lens defaults; not an exact solver."""
    m = x.mean(0)
    objective = (x - m).norm(dim=1).sum()
    converged = False
    for iteration in range(maxiter):
        weights = (x - m).norm(dim=1).clamp_min(1e-6).reciprocal()
        m = (x * (weights / weights.sum())[:, None]).sum(0)
        next_objective = (x - m).norm(dim=1).sum()
        converged = bool(abs(next_objective - objective) <= ftol * next_objective)
        objective = next_objective
        if converged:
            break
    return m, {'iterations': iteration + 1, 'converged': converged,
               'objective_sum_distances': float(objective), 'maxiter': maxiter, 'ftol': ftol,
               'eps': 1e-6, 'method': 'Weiszfeld float32, full ten-track sample'}


def validate_array(a):
    if a.shape != (1497, 1024) or a.dtype != np.float32 or not np.isfinite(a).all():
        raise ValueError('Expected all 1497 real-token positions, width 1024, finite float32')


def extract(run, audio_root):
    from capstone.hf_benchmark import benchmark_waveform, validate_model, LAYERS, PROTOCOL
    from capstone.smoke import load_model
    from experiments.hf_sae_verified.extraction_core import encode, hidden
    manifest = REPO / 'configs/smoke_tracks.json'
    rows = load_manifest(manifest)
    if len(rows) != 10:
        raise ValueError('Only the fixed ten-track cohort is authorized')
    paths = [audio_path(audio_root, row['track_id']) for row in rows]
    for row, path in zip(rows, paths):
        if sha256(path) != row['source_audio_sha256']:
            raise ValueError('Source checksum mismatch')
    sources = ['capstone/hf_benchmark.py', 'capstone/smoke.py',
               'experiments/hf_sae_verified/extraction_core.py']
    identity = {'manifest_sha256': sha256(manifest), 'revision': REVISION,
                'protocol': PROTOCOL, 'sources': {p: sha256(REPO / p) for p in sources}}
    meta_path = run / 'cohort.json'
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else dict(identity, tracks=[])
    if any(meta.get(k) != v for k, v in identity.items()):
        raise ValueError('Cache identity changed; use a new run directory')
    completed = {r['track_id']: r for r in meta['tracks']}
    for tid, row in completed.items():
        path = run / (tid + '.npy')
        validate_array(np.load(path, allow_pickle=False))
        if sha256(path) != row['activation_sha256']:
            raise ValueError('Cache checksum mismatch')
    if len(completed) != 10:
        started = time.perf_counter()
        model = load_model('mps')
        validate_model(model)
        sync('mps')
        meta['model_load_s'] = time.perf_counter() - started
        started = time.perf_counter()
        y, _, _ = benchmark_waveform(paths[0])
        pattern, keep = encode(model, y)
        checks = {}
        hidden(model, pattern, keep, 'mps', LAYERS, checks)
        sync('mps')
        meta['mapping_checks'] = checks
        meta['mapping_warmup_s'] = time.perf_counter() - started
        for row, path in zip(rows, paths):
            if row['track_id'] in completed:
                continue
            started = time.perf_counter()
            y, rms, preprocessing = benchmark_waveform(path)
            pattern, keep = encode(model, y)
            a = hidden(model, pattern, keep, 'mps', (12,))['layer12']
            validate_array(a)
            dest = run / (row['track_id'] + '.npy')
            with dest.with_suffix('.partial').open('wb') as f:
                np.save(f, a, allow_pickle=False)
            dest.with_suffix('.partial').replace(dest)
            meta['tracks'].append(dict(row, **preprocessing, rms=rms,
                decoder_length=int(pattern.shape[-1]), retained_positions=int(keep.sum()),
                shape=list(a.shape), dtype=str(a.dtype), activation_sha256=sha256(dest),
                extraction_and_save_s=time.perf_counter() - started))
            atomic_json(meta_path, meta)
            print('cached', row['track_id'], flush=True)
    return meta


def load_data(run):
    meta = json.loads((run / 'cohort.json').read_text())
    if len(meta['tracks']) != 10:
        raise ValueError('Incomplete cohort')
    arrays = []
    for row in meta['tracks']:
        path = run / (row['track_id'] + '.npy')
        if sha256(path) != row['activation_sha256']:
            raise ValueError('Cache checksum mismatch')
        a = np.load(path, allow_pickle=False)
        validate_array(a)
        arrays.append(a)
    return torch.from_numpy(np.concatenate(arrays))


def trial(args):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    result = {'device': args.device, 'expansion': args.expansion, 'features': 1024 * args.expansion,
              'k': args.k, 'batch': args.batch, 'warmup_updates': args.warmup,
              'measured_updates': args.steps, 'seed': 42, 'status': 'running'}
    started = time.perf_counter()
    try:
        x = load_data(args.run)
        bias = torch.from_numpy(np.load(args.run / 'bias.npy', allow_pickle=False))
        result['load_s'] = time.perf_counter() - started
        started = time.perf_counter()
        model = TopKSAE(1024, 1024 * args.expansion, args.k, bias).to(args.device)
        opt = optimizer(model)
        sync(args.device)
        result['model_optimizer_init_s'] = time.perf_counter() - started
        result['parameter_count'] = sum(p.numel() for p in model.parameters())
        result['memory_before_steps'] = memory(args.device)
        generator = torch.Generator().manual_seed(20260929)
        order = torch.randperm(len(x), generator=generator)
        cursor = 0
        def update():
            nonlocal order, cursor
            # Carry the short tail across permutations, never discard retained positions.
            if cursor + args.batch > len(order):
                order = torch.cat((order[cursor:], torch.randperm(len(x), generator=generator)))
                cursor = 0
            batch = x[order[cursor:cursor + args.batch]].to(args.device)
            cursor += args.batch
            opt.zero_grad(set_to_none=True)
            model.normalize_decoder()
            loss = (model(batch) - batch).square().mean()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
            opt.step()
            # Reference trainer projects after the step, so it does not affect Adam.
            # Omitted that ineffective projection; normalized atoms before every forward.
            sync(args.device)
            value, grad_norm = float(loss.detach()), float(norm)
            if not np.isfinite(value) or not np.isfinite(grad_norm):
                raise FloatingPointError('Nonfinite loss/gradient norm')
            return value
        start = time.perf_counter()
        warm_losses = [update() for _ in range(args.warmup)]
        result['warmup_s'] = time.perf_counter() - start
        times, losses, samples = [], [], []
        for _ in range(args.steps):
            start = time.perf_counter()
            losses.append(update())
            times.append(time.perf_counter() - start)
            samples.append(memory(args.device))
        if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
            raise FloatingPointError('Nonfinite final weights')
        result.update(status='passed', update_times_s=times, losses=losses, warmup_losses=warm_losses,
            mean_update_s=statistics.mean(times), median_update_s=statistics.median(times),
            tokens_per_s=args.batch * len(times) / sum(times),
            sampled_memory_max={key: max(s[key] for s in samples if s.get(key) is not None)
                if any(s.get(key) is not None for s in samples) else None for key in samples[0]})
    except (RuntimeError, MemoryError, FloatingPointError) as error:
        result.update(status='oom' if 'out of memory' in str(error).lower() or isinstance(error, MemoryError)
                      else 'failed', error=str(error))
    result['total_worker_s'] = time.perf_counter() - started
    atomic_json(args.result, result)
    print(json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--audio-root', type=Path)
    p.add_argument('--stage', choices=['extract', 'prepare', 'sweep', 'trial'], required=True)
    p.add_argument('--device', choices=['cpu', 'mps'], default='cpu')
    p.add_argument('--expansion', type=int, choices=[4, 32], default=4)
    p.add_argument('--k', type=int, choices=[32, 100], default=32)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--max-batch', type=int, default=512)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--result', type=Path)
    args = p.parse_args()
    if min(args.batch, args.max_batch, args.warmup, args.steps) < 1 or args.max_batch > 4096:
        p.error('Positive bounded settings required; max batch <=4096')
    args.run = args.run.expanduser().resolve()
    from capstone.smoke import safe_output
    safe_output(args.run, [args.audio_root] if args.audio_root else [])
    args.run.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.stage == 'extract':
        if args.audio_root is None:
            p.error('--audio-root required for extraction')
        extract(args.run, args.audio_root)
    elif args.stage == 'prepare':
        x = load_data(args.run)
        started = time.perf_counter()
        bias, info = geometric_median(x)
        info.update(seconds=time.perf_counter() - started, shape=list(x.shape),
                    baseline_mse=float((x - bias).square().mean()), memory=memory('cpu'))
        np.save(args.run / 'bias.npy', bias.numpy(), allow_pickle=False)
        atomic_json(args.run / 'initialization.json', info)
    elif args.stage == 'trial':
        trial(args)
    else:
        identity = {'source_sha256': sha256(Path(__file__)), 'cohort_sha256': sha256(args.run / 'cohort.json'),
                    'bias_sha256': sha256(args.run / 'bias.npy'), 'torch': torch.__version__,
                    'numpy': np.__version__, 'python': platform.python_version(), 'platform': platform.platform(),
                    'warmup': args.warmup, 'steps': args.steps, 'threads': 4,
                    'lr': 3e-4, 'betas': [0.0, 0.999], 'mse_reduction': 'mean over tokens and coordinates',
                    'max_batch': args.max_batch}
        identity_path = args.run / 'sweep.json'
        if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
            raise ValueError('Sweep identity changed; use a new run directory')
        atomic_json(identity_path, identity)
        sources = ['capstone/sae_feasibility.py', 'capstone/hf_benchmark.py',
                   'capstone/smoke.py', 'experiments/hf_sae_verified/extraction_core.py',
                   'conf/saeconfig/musicgen-main.yaml', 'sae_components/musicgen_saeconfig.py',
                   'train_sae_on_musicgen.py', 'sae_components/musicgen_sae_training_runner.py',
                   'configs/smoke_tracks.json', 'docs/HF_EXPERIMENT_V1_PROTOCOL.md']
        for source in sources:
            destination = args.run / 'source' / source
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((REPO / source).read_bytes())
        atomic_json(args.run / 'provenance.json', {
            'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
            'git_status': subprocess.check_output(['git', 'status', '--short'], cwd=REPO, text=True),
            'sources': {source: sha256(REPO / source) for source in sources},
            'runtime_modules': {m.__name__: m.__file__ for m in (np, torch)},
            'mps_fallback_env': __import__('os').environ.get('PYTORCH_ENABLE_MPS_FALLBACK'),
        })
        for device in ('mps', 'cpu'):
            for expansion in (4, 32):
                for k in (32, 100):
                    batch = 32
                    while batch <= args.max_batch:
                        dest = args.run / f'{device}-x{expansion}-k{k}-b{batch}.json'
                        if not dest.exists():
                            command = [sys.executable, '-m', 'capstone.sae_feasibility', '--stage', 'trial',
                                '--run', str(args.run), '--device', device, '--expansion', str(expansion),
                                '--k', str(k), '--batch', str(batch), '--warmup', str(args.warmup),
                                '--steps', str(args.steps), '--result', str(dest)]
                            try:
                                with dest.with_suffix('.log').open('w') as log:
                                    outcome = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=300)
                                if not dest.exists():
                                    atomic_json(dest, {'status': 'worker_exit', 'returncode': outcome.returncode})
                            except subprocess.TimeoutExpired:
                                atomic_json(dest, {'status': 'timeout', 'limit_s': 300})
                        result = json.loads(dest.read_text())
                        print(dest.name, result['status'], result.get('tokens_per_s'), flush=True)
                        if result['status'] != 'passed':
                            break
                        mem = result['sampled_memory_max']
                        # Conservative measured process/device guard; no forced OOM on unified 8 GB RAM.
                        if max(mem.get('driver_allocated_memory_bytes') or 0,
                               mem['process_peak_rss_bytes']) > 3 * 2**30:
                            print('memory guard: stop increasing', flush=True)
                            break
                        batch *= 2


if __name__ == '__main__':
    main()
