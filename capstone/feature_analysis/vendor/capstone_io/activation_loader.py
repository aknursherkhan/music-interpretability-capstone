"""Read-only production activations: ETag-conditioned downloads, SHA-256 before load.

The extraction audit directory is a trusted local metadata snapshot. No writes are
made there. Each context owns at most one temporary shard, removed on every exit.
Arrays are unnormalized float32. Copy anything that must outlive ``open_shard``.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import tempfile

import numpy as np
from .activation_store import AzureStore, canonical, digest, read_json


class ActivationIntegrityError(ValueError):
    """A manifest or downloaded activation violates the production contract."""


@dataclass(frozen=True)
class Shard:
    group: str
    layer: int
    metadata: dict

    @property
    def rows(self):
        return self.metadata['shape'][0]

    def provenance(self, indices):
        """Return track IDs and within-track row offsets for shard row indices."""
        indices = np.asarray(indices, dtype=np.int64)
        if np.any(indices < 0) or np.any(indices >= self.rows):
            raise IndexError('Row outside shard')
        tracks = self.metadata['tracks']
        starts = np.array([t['offset'] for t in tracks])
        positions = np.searchsorted(starts, indices, side='right') - 1
        return np.array([t['track_id'] for t in tracks])[positions], indices - starts[positions]


class ActivationLoader:
    """Enumerate a complete audited split and download one verified shard at a time.

    ``store`` allows an injected read transport for offline tests. Production uses
    the existing AzureCliCredential helper. Cache bound includes the whole .npy.
    Instances reject overlapping open contexts, making the disk bound explicit.
    """
    def __init__(self, audit_dir, split='training', *, store=None,
                 cache_dir=None, max_cache_bytes=128 * 1024**2):
        if split not in ('training', 'validation', 'test'):
            raise ValueError('Unknown split')
        self.root = Path(audit_dir)
        self.split = split
        self.store = store
        self.cache_dir = cache_dir
        self.max_cache_bytes = max_cache_bytes
        self.downloaded_bytes = 0
        self.verified = []
        self._active = False
        run = read_json(self.root / 'run.json')
        self.run_id = hashlib.sha256(canonical(run)).hexdigest()
        state = read_json(self.root / 'state.json')
        if state.get('run_id') != self.run_id or state.get('status') != 'complete':
            raise ActivationIntegrityError('Audit run identity/completion mismatch')
        self.layers = tuple(run['protocol']['layers'])
        self.prefix = f"{run['schema']}/{self.run_id}"
        self.groups = []
        population = [r for r in run['population'] if r['official_split'] == split]
        width = run['protocol']['group_tracks']
        for i, start in enumerate(range(0, len(population), width)):
            group = f'{split}/group-{i:05d}'
            try:
                m = read_json(self.root / group / 'committed.json')
                uploads = read_json(self.root / group / 'uploads.json')
                selected = population[start:start+width]
                if (m['run_id'] != self.run_id or m['group'] != group
                        or m['schema'] != run['schema'] or m['status'] != 'committed'
                        or m['selected_track_ids'] != [r['track_id'] for r in selected]
                        or uploads != m['shards']
                        or set(m['shards']) != {str(l) for l in self.layers}):
                    raise ActivationIntegrityError(f'Manifest identity mismatch: {group}')
                included = m['tracks']
                ids = [r['track_id'] for r in included]
                all_ids = ids + [r['track_id'] for r in m['excluded_tracks']]
                if len(set(all_ids)) != len(all_ids) or set(all_ids) != set(m['selected_track_ids']):
                    raise ActivationIntegrityError(f'Track accounting mismatch: {group}')
                expected = {r['track_id']: r for r in selected}
                for track in included:
                    if (track['official_split'] != split or track['status'] != 'included'
                            or track['artist_id'] != expected[track['track_id']]['artist_id']):
                        raise ActivationIntegrityError(f'Track identity mismatch: {group}')
                offsets = [{'track_id': t, 'offset': j*1497, 'count': 1497}
                           for j, t in enumerate(ids)]
                for layer in self.layers:
                    s = m['shards'][str(layer)]
                    r = s['receipt']
                    if (s['blob'] != f'{self.prefix}/{group}/layer-{layer:02d}.npy'
                            or s['layer'] != layer or s['dtype'] != 'float32'
                            or s['shape'] != [len(ids)*1497, 1024] or s['tracks'] != offsets
                            or not re.fullmatch('[0-9a-f]{64}', r['sha256'])
                            or not r['etag'] or not isinstance(r['bytes'], int)
                            or r['bytes'] < len(ids)*1497*1024*4
                            or r['content_type'] != 'application/octet-stream'):
                        raise ActivationIntegrityError(f'Shard metadata mismatch: {group}/{layer}')
                # Retain compact metadata, not repeated extraction token arrays.
                self.groups.append({'group': group, 'shards': m['shards'],
                                    'tracks': [{k: t[k] for k in ('track_id', 'artist_id', 'genre_top')}
                                               for t in included]})
            except (KeyError, FileNotFoundError, TypeError) as e:
                raise ActivationIntegrityError(f'Missing/invalid metadata: {group}') from e

    def shards(self, layer, *, seed=None):
        if layer not in self.layers:
            raise ValueError(f'Layer must be one of {self.layers}')
        result = [Shard(g['group'], layer, g['shards'][str(layer)]) for g in self.groups]
        if seed is not None:
            order = np.random.default_rng(seed).permutation(len(result))
            result = [result[i] for i in order]
        return result

    @contextmanager
    def open_shard(self, shard):
        """Verify full file before mmap; scan ALL rows for finite float32 values."""
        if self._active:
            raise RuntimeError('Only one shard context may be open per loader')
        expected = next((s for s in self.shards(shard.layer) if s.group == shard.group), None)
        if expected != shard:
            raise ActivationIntegrityError('Shard does not belong to this loader')
        r = shard.metadata['receipt']
        if r['bytes'] > self.max_cache_bytes:
            raise ValueError('Shard exceeds configured cache bound')
        self._active = True
        array = None
        try:
            with tempfile.TemporaryDirectory(prefix='activation-shard-', dir=self.cache_dir) as tmp:
                path = Path(tmp) / 'shard.npy'
                store = self.store
                if store is None:
                    self.store = store = AzureStore()
                store.check(shard.metadata['blob'], r)
                from azure.core import MatchConditions
                download = store.container.get_blob_client(shard.metadata['blob']).download_blob(
                    etag=r['etag'], match_condition=MatchConditions.IfNotModified,
                    max_concurrency=1)
                size = 0
                with path.open('wb') as stream:
                    for chunk in download.chunks():
                        self.downloaded_bytes += len(chunk)
                        size += len(chunk)
                        if size > r['bytes']:
                            raise ActivationIntegrityError('Downloaded byte length exceeds receipt')
                        stream.write(chunk)
                if size != r['bytes'] or digest(path) != r['sha256']:
                    raise ActivationIntegrityError('Downloaded byte length/SHA-256 mismatch')
                try:
                    array = np.load(path, allow_pickle=False, mmap_mode='r')
                except Exception as e:
                    raise ActivationIntegrityError('Corrupt or unsafe npy') from e
                try:
                    if array.dtype != np.dtype('float32'):
                        raise ActivationIntegrityError('Downloaded dtype mismatch; require float32')
                    if list(array.shape) != shard.metadata['shape'] or array.ndim != 2 or array.shape[1] != 1024:
                        raise ActivationIntegrityError('Downloaded shape mismatch; require width 1024')
                    if array.offset + array.nbytes != size:
                        raise ActivationIntegrityError('Unexpected trailing/missing npy bytes')
                    for start in range(0, len(array), 2048):
                        if not np.isfinite(array[start:start+2048]).all():
                            raise ActivationIntegrityError('Non-finite activation in downloaded shard')
                    self.verified.append({'blob': shard.metadata['blob'], **r,
                                          'rows': shard.rows, 'checks': 'sha256/bytes/etag/shape/dtype/finite'})
                    yield array
                finally:
                    if isinstance(array, np.memmap):
                        array._mmap.close()
        finally:
            self._active = False

    def batches(self, layer, batch_size=1024, *, seed=42, shuffle_shards=False, shuffle_rows=False):
        """Yield copied bounded batches plus group, row, track and within-track offsets.

        Batches do not cross shard boundaries. Close the generator on early exit
        (e.g. contextlib.closing) to promptly remove its active temporary shard.
        """
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        rng = np.random.default_rng(seed)
        for shard in self.shards(layer, seed=seed if shuffle_shards else None):
            with self.open_shard(shard) as array:
                indices = rng.permutation(shard.rows) if shuffle_rows else np.arange(shard.rows)
                for start in range(0, shard.rows, batch_size):
                    rows = indices[start:start+batch_size]
                    tracks, offsets = shard.provenance(rows)
                    yield array[rows].copy(), {'group': shard.group, 'layer': layer,
                        'rows': rows.copy(), 'track_ids': tracks, 'track_rows': offsets}
