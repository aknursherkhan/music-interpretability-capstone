"""External state capture; optimizer, scheduler, loss and fit stay upstream."""
import boot
from rng_guard import preserve_python_rng
import copy
import hashlib
import json
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from adapter import FixedActivationStore
from sae_lens.training.sae_trainer import SAETrainer


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def set_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'].cpu())
    if state['cuda']: torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


class TensorSource:
    def __init__(self, values): self.values = values
    def __len__(self): return len(self.values)
    def get(self, index): return self.values[index]


class IndexedShardSource:
    """v2's exact shard/track permutation, now explicitly seekable without replay I/O."""
    def __init__(self, loader, layer=6, seed=42):
        if loader.split != 'training': raise ValueError('Training split required')
        self.loader = loader
        self.shards = loader.shards(layer)
        rng = np.random.default_rng(seed)
        self.order = [(int(i), int(j)) for i in rng.permutation(len(self.shards))
                      for j in rng.permutation(len(self.shards[i].metadata['tracks']))]
        self.active = None; self.values = None; self.context = None
    def __len__(self): return len(self.order)
    def get(self, index):
        i, j = self.order[index]
        if self.active != i:
            self.close()
            with preserve_python_rng():
                self.context = self.loader.open_shard(self.shards[i])
                self.values = self.context.__enter__(); self.active = i
        t = self.shards[i].metadata['tracks'][j]
        return np.array(self.values[t['offset']:t['offset']+t['count']], copy=True)
    def close(self):
        if self.context is not None: self.context.__exit__(None, None, None)
        self.active = self.values = self.context = None


class Cursor:
    def __init__(self, store): self.store = store
    def __iter__(self): return self
    def __next__(self):
        s = self.store
        if s.source_cursor == len(s.source): raise StopIteration
        value = torch.as_tensor(s.source.get(s.source_cursor), dtype=s.dtype, device=s.device)
        if value.shape != (s.context_size, s.d_in) or not torch.isfinite(value).all():
            raise ValueError('Invalid fixed activation track')
        s.source_cursor += 1; s.n_dataset_processed += 1
        return value
    def close(self): pass


class CountingIterator:
    def __init__(self, iterator, owner): self.iterator, self.owner = iterator, owner
    def __iter__(self): return self
    def __next__(self):
        result = next(self.iterator)
        self.owner.loader_cursor += 1
        return result


class RecoveryStore(FixedActivationStore):
    def __init__(self, cfg, source):
        self.source = source; self.epoch = -1; self.source_cursor = 0
        self.loader_cursor = 0; self.loader_dataset = None; self.loader_rng = None
        self.refills = 0
        super().__init__(cfg, None)
    def _iterate_tokenized_sequences(self):
        self.epoch += 1; self.source_cursor = 0
        return Cursor(self)
    def get_data_loader(self):
        iterator = super().get_data_loader()  # all buffer mixing stays upstream
        if iterator._num_workers != 0: raise ValueError('Only synchronous upstream loader supported')
        self.loader_dataset = iterator._dataset
        self.loader_rng = rng_state()  # after base-seed draw, before lazy sampler seed draw
        self.loader_cursor = 0; self.refills += 1
        return CountingIterator(iterator, self)
    def recovery_state(self):
        return dict(storage=self._storage_buffer, dataset=self.loader_dataset,
                    loader_rng=self.loader_rng, loader_cursor=self.loader_cursor,
                    source_cursor=self.source_cursor, epoch=self.epoch,
                    n_dataset_processed=self.n_dataset_processed,
                    estimated_norm_scaling_factor=self.estimated_norm_scaling_factor,
                    refills=self.refills, source_order=getattr(self.source, 'order', None))
    def restore(self, state):
        if state['source_order'] != getattr(self.source, 'order', None): raise ValueError('Source order mismatch')
        self._storage_buffer = state['storage']
        self.loader_dataset = state['dataset']; self.loader_rng = state['loader_rng']
        self.loader_cursor = state['loader_cursor']; self.source_cursor = state['source_cursor']
        self.epoch = state['epoch']; self.n_dataset_processed = state['n_dataset_processed']
        self.estimated_norm_scaling_factor = state['estimated_norm_scaling_factor']
        self.refills = state['refills']; self.iterable_sequences = Cursor(self)
        self._dataloader = None
        if self.loader_dataset is not None:
            saved = rng_state()
            try:
                iterator = iter(DataLoader(self.loader_dataset, batch_size=self.train_batch_size_tokens, shuffle=True))
                set_rng(self.loader_rng)  # discard the reconstruction-only base-seed draw
                for _ in range(self.loader_cursor): next(iterator)
                self._dataloader = CountingIterator(iterator, self)
            finally: set_rng(saved)
    def close(self):
        super().close()
        if hasattr(self.source, 'close'): self.source.close()


FIELDS = ('n_training_steps', 'n_training_tokens', 'started_fine_tuning',
          'checkpoint_thresholds', 'act_freq_scores', 'n_forward_passes_since_fired',
          'n_frac_active_tokens')


class Paused(Exception): pass


class RecoveryTrainer(SAETrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        c = self.cfg
        if c.autocast or c.log_to_wandb or c.finetuning_method or c.normalize_activations != 'none':
            raise ValueError('Recovery only supports audited non-AMP/non-W&B/non-finetuning path')
        self.metrics = []; self.metric_count = 0; self.metric_digest = ""
        self.evaluations = {}; self.boundary = False
        self.on_boundary = None
    def _train_step(self, sae, sae_in):
        self.boundary = False
        lr = self.optimizer.param_groups[0]['lr']; l1 = self.current_l1_coefficient
        out = super()._train_step(sae, sae_in)
        self.metrics.append(dict(step=self.n_training_steps, vectors=self.n_training_tokens,
                                 loss=float(out.loss), losses={k:float(v) for k,v in out.losses.items()},
                                 lr=lr, l1=l1, l0=float(out.feature_acts.gt(0).sum(-1).float().mean())))
        self.metric_count += 1
        self.metric_digest = hashlib.sha256((self.metric_digest + json.dumps(self.metrics[-1], sort_keys=True, allow_nan=False)).encode()).hexdigest()
        self.metrics = self.metrics[-256:]  # bounded observer state for long runs
        return out
    def _begin_finetuning_if_needed(self):
        super()._begin_finetuning_if_needed()
        self.boundary = True
        if self.on_boundary: self.on_boundary(self)
    def snapshot(self):
        if not self.boundary: raise ValueError('Snapshot requires completed upstream fit step')
        if any(p.grad is not None for p in self.sae.parameters()): raise ValueError('Pending gradients')
        if self.sae.device.type == 'cuda': torch.cuda.synchronize()
        return copy.deepcopy(dict(model=self.sae.state_dict(), optimizer=self.optimizer.state_dict(),
            lr=self.lr_scheduler.state_dict(), l1=self.l1_scheduler.state_dict(), scaler=self.scaler.state_dict(),
            trainer={k:getattr(self,k) for k in FIELDS}, store=self.activations_store.recovery_state(),
            rng=rng_state(), metrics=self.metrics, metric_count=self.metric_count, metric_digest=self.metric_digest, evaluations=self.evaluations,
            requires_grad={k:p.requires_grad for k,p in self.sae.named_parameters()},
            module_modes={k:m.training for k,m in self.sae.named_modules()}))
    def restore(self, state):
        self.sae.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.lr_scheduler.load_state_dict(state['lr']); self.l1_scheduler.load_state_dict(state['l1'])
        self.scaler.load_state_dict(state['scaler'])
        for k,v in state['trainer'].items(): setattr(self,k,v)
        for k,p in self.sae.named_parameters(): p.requires_grad_(state['requires_grad'][k])
        for k,m in self.sae.named_modules(): m.training = state['module_modes'][k]
        self.activations_store.restore(state['store'])
        self.metrics = state['metrics']; self.metric_count = state['metric_count']; self.metric_digest = state['metric_digest']
        self.evaluations = state['evaluations']
        self.boundary = True
        set_rng(state['rng'])  # MUST be last, after reconstruction
    def evaluate(self, name, fixed_validation):
        """Prepared diagnostic only: caller supplies separate fixed validation tensors."""
        saved = rng_state(); modes = {k:m.training for k,m in self.sae.named_modules()}
        try:
            self.sae.eval()
            with torch.no_grad():
                x = fixed_validation.to(self.sae.device)
                z = self.sae.encode(x); y = self.sae.decode(z)
                result = dict(mse=float((y-x).square().mean()),
                              inactive_fraction=float(z.gt(0).any(0).logical_not().float().mean()),
                              l0=float(z.gt(0).sum(-1).float().mean()))
            self.evaluations[name] = result
            return result
        finally:
            for k,m in self.sae.named_modules(): m.training = modes[k]
            set_rng(saved)


class Cadence:
    """Synchronous commits; failed commits stop the run instead of training undurably."""
    def __init__(self, save, seconds=900, steps=None):
        if seconds is None and steps is None: raise ValueError('A cadence is required')
        if seconds is not None and seconds <= 0 or steps is not None and steps <= 0: raise ValueError('Positive cadence required')
        self.save = save; self.seconds = seconds; self.steps = steps
        self.last_time = time.monotonic(); self.last_step = 0
    def __call__(self, trainer):
        now = time.monotonic()
        if ((self.seconds is not None and now-self.last_time >= self.seconds) or
            (self.steps is not None and trainer.n_training_steps-self.last_step >= self.steps)):
            self.save(trainer.snapshot())
            self.last_step = trainer.n_training_steps; self.last_time = time.monotonic()
