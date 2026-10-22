"""Fixed-array input adapter. All buffer/mixing/DataLoader code is upstream."""
import bootstrap
from types import SimpleNamespace
import numpy as np
import torch
from sae_components.musicgen_activationsstore import MusicGenActivationsStore


class FixedActivationStore(MusicGenActivationsStore):
    def __init__(self, cfg, track_factory):
        # Bypass only audio/dataset/extraction initialization.
        self.track_factory = track_factory
        self.model = SimpleNamespace(cfg=SimpleNamespace(device=torch.device(cfg.device)))
        self.context_size = cfg.context_size
        self.seqpos_slice = tuple(cfg.seqpos_slice)
        self.d_in = cfg.d_in
        self.n_batches_in_buffer = cfg.n_batches_in_buffer
        self.half_buffer_size = cfg.n_batches_in_buffer // 2
        self.total_training_tokens = cfg.training_tokens
        self.store_batch_size_prompts = cfg.store_batch_size_prompts
        self.train_batch_size_tokens = cfg.train_batch_size_tokens
        self.prepend_bos = cfg.prepend_bos
        self.normalize_activations = cfg.normalize_activations
        self.device = torch.device(cfg.act_store_device)
        self.dtype = torch.float32
        self.cached_activations_path = None
        self.cached_activation_dataset = None
        self.autocast_lm = False
        self.model_kwargs = {}
        self.estimated_norm_scaling_factor = None
        self.n_dataset_processed = 0
        self._storage_buffer = None; self._dataloader = None
        self.iterable_sequences = self._iterate_tokenized_sequences()

    def _iterate_tokenized_sequences(self):
        for track in self.track_factory():
            tensor = torch.as_tensor(track, dtype=self.dtype, device=self.device)
            if tensor.shape != (self.context_size, self.d_in):
                raise ValueError('Fixed activation track shape mismatch')
            if not torch.isfinite(tensor).all():
                raise ValueError('Non-finite fixed activations')
            self.n_dataset_processed += 1
            yield tensor

    def get_activations(self, batch_tokens):
        # get_buffer supplies [32 tracks, 1497 rows, width]; preserve every row.
        return batch_tokens.unsqueeze(2)

    def close(self):
        self.iterable_sequences.close()
        self._storage_buffer = None; self._dataloader = None


class ShardTrackSource:
    """Bounded I/O extension: fixed seeded shard and within-shard track permutations.

    This is explicitly NOT upstream's globally shuffled HF track ordering. Each
    epoch repeats the same ordering, as upstream's shuffled dataset does. Buffer
    carryover, epoch discard, randperm and shuffled DataLoader remain upstream.
    """
    def __init__(self, loader, layer=6, seed=42):
        if loader.split != 'training':
            raise ValueError('Only official training split may feed the optimizer')
        self.loader, self.layer, self.seed = loader, layer, seed

    def __call__(self):
        rng = np.random.default_rng(self.seed)
        shards = self.loader.shards(self.layer)
        for i in rng.permutation(len(shards)):
            shard = shards[i]
            with self.loader.open_shard(shard) as values:
                tracks = shard.metadata['tracks']
                for j in rng.permutation(len(tracks)):
                    t = tracks[j]
                    yield np.array(values[t['offset']:t['offset']+t['count']], copy=True)
