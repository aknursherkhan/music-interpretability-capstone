"""CPU-only failure injection. No model checkpoint, network or Azure account required."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from capstone.activation_store import AzureStore, canonical, digest, read_json, run_lock
from capstone.fma_audio import RangeReader, OfficialAudio, LocalAudio, URL, MAX_RANGE
from capstone import extract_activations as production


class HTTPResponse(io.BytesIO):
    def __init__(self, data, status, headers):
        super().__init__(data)
        self.status, self.headers = status, headers
    def geturl(self):
        return URL


class RangeServer:
    def __init__(self, data):
        self.data, self.calls = data, []
        self.bad = None
    def __call__(self, request, timeout):
        headers = {'Content-Length': str(len(self.data)), 'ETag': '"stable"'}
        if request.get_method() == 'HEAD':
            return HTTPResponse(b'', 200, headers)
        start, end = map(int, request.get_header('Range').removeprefix('bytes=').split('-'))
        assert request.get_header('If-match') == '"stable"'
        self.calls.append((start, end))
        data = self.data[start:end+1]
        headers.update({'Content-Length': str(len(data)),
                        'Content-Range': f'bytes {start}-{end}/{len(self.data)}'})
        status = 206
        if self.bad == 'ignored':
            status = 200
        elif self.bad == 'etag':
            headers['ETag'] = '"changed"'
        elif self.bad == 'offset':
            headers['Content-Range'] = f'bytes 0-{end}/{len(self.data)}'
        elif self.bad == 'truncated':
            data = data[:-1]
        return HTTPResponse(data, status, headers)


class AudioTests(unittest.TestCase):
    def test_range_bounds_and_fail_closed(self):
        server = RangeServer(b'0123456789')
        reader = RangeReader(server)
        reader.seek(-4, 2)
        self.assertEqual(reader.read(3), b'678')
        self.assertEqual(reader.tell(), 9)
        for failure in ('ignored', 'etag', 'offset', 'truncated'):
            server.bad = failure
            reader.seek(5)
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                reader.read(2)
        reader.size = MAX_RANGE+1
        reader.seek(0)
        with self.assertRaises(ValueError):
            reader.read()

    def test_bzip2_zip64_member_and_population(self):
        stream = io.BytesIO()
        name = 'fma_medium/000/000002.mp3'
        with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_BZIP2) as z:
            with z.open(name, 'w', force_zip64=True) as f:
                f.write(b'bounded audio' * 1000)
        server = RangeServer(stream.getvalue())
        row = {'archive_member': name}
        audio = OfficialAudio([row], server)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'audio.mp3'
            meta = audio.fetch(row, path)
            self.assertEqual(path.read_bytes(), b'bounded audio' * 1000)
            self.assertEqual(meta['audio_bytes'], path.stat().st_size)
        audio.close()
        with self.assertRaisesRegex(ValueError, 'population'):
            OfficialAudio([], server)

    def test_corrupt_zip_crc_is_rejected(self):
        name = 'fma_medium/000/000002.mp3'
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_STORED) as z:
            z.writestr(name, b'unique audio payload')
        bad = stream.getvalue().replace(b'unique audio payload', b'broken audio payload')
        audio = OfficialAudio([{'archive_member': name}], RangeServer(bad))
        with tempfile.TemporaryDirectory() as d, self.assertRaises(zipfile.BadZipFile):
            audio.fetch({'archive_member': name}, Path(d) / 'audio.mp3')
        audio.close()

    def test_local_source_never_deleted(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / '000002.mp3'
            source.write_bytes(b'original')
            audio = LocalAudio(root)
            copy = root / 'copy.mp3'
            audio.fetch({'track_id': '000002'}, copy)
            self.assertEqual(copy.read_bytes(), source.read_bytes())
            copy.unlink()
            self.assertEqual(source.read_bytes(), b'original')


class HTTPError(Exception):
    def __init__(self, status):
        self.status_code = status


class FakeBlob:
    def __init__(self):
        self.data = None
        self.metadata = {}
        self.etag = 'etag-1'
        self.uploads = 0
        self.corrupt = False
        self.content_type = None
        self.downloads = 0
    def get_blob_properties(self):
        if self.data is None:
            raise HTTPError(404)
        return SimpleNamespace(size=len(self.data), metadata=dict(self.metadata), etag=self.etag,
            content_settings=SimpleNamespace(content_type=self.content_type))
    def upload_blob(self, data, *, length, overwrite, metadata, max_concurrency, validate_content, content_settings):
        assert overwrite is False and max_concurrency == 1 and validate_content is True
        self.content_type = content_settings.content_type
        if self.data is not None:
            raise HTTPError(409)
        self.data = data.read()
        assert len(self.data) == length
        self.metadata = metadata
        self.uploads += 1
        return {"etag": self.etag}
    def download_blob(self, *, etag, match_condition, max_concurrency):
        self.downloads += 1
        assert etag == self.etag and max_concurrency == 1
        data = self.data if not self.corrupt else bytes(b ^ 1 for b in self.data)
        return SimpleNamespace(chunks=lambda: (data[i:i+3] for i in range(0, len(data), 3)),
                               readall=lambda: data)


class Container:
    def __init__(self):
        self.blobs = {}
    def get_blob_client(self, name):
        return self.blobs.setdefault(name, FakeBlob())


class AzureTests(unittest.TestCase):
    def test_upload_retry_conflict_without_readback(self):
        c = Container()
        store = AzureStore(c)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'x'
            path.write_bytes(b'float32 shard')
            receipt = store.put_verified('name', path)
            self.assertEqual(receipt['sha256'], digest(path))
            self.assertEqual(store.put_verified('name', path), receipt)
            self.assertEqual(c.blobs['name'].uploads, 1)
            store.check('name', receipt)
            self.assertEqual(c.blobs['name'].downloads, 0)
            self.assertEqual(read_json(path.with_name('x.upload.json'))['sha256'], digest(path))
            path.write_bytes(b'different')
            with self.assertRaisesRegex(ValueError, 'conflict'):
                store.put_verified('name', path)
            self.assertEqual(c.blobs['name'].data, b'float32 shard')
            c.blobs['name'].etag = 'changed'
            with self.assertRaises(ValueError):
                store.check('name', receipt)

    def test_property_conflicts_and_create_race(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'x'
            path.write_bytes(b'payload')
            for field, value in [('metadata', {}), ('data', b'bad'),
                                 ('content_type', 'text/plain'), ('etag', '')]:
                c = Container()
                store = AzureStore(c)
                store.put_verified('x', path)
                setattr(c.blobs['x'], field, value)
                with self.subTest(field=field), self.assertRaises(ValueError):
                    store.put_verified('x', path)
                self.assertEqual(c.blobs['x'].downloads, 0)
            for identical in (True, False):
                c = Container()
                blob = c.get_blob_client('x')
                original = blob.upload_blob
                def race(data, **kwargs):
                    original(data, **kwargs)
                    if not identical:
                        blob.metadata = {}
                    raise HTTPError(409)
                blob.upload_blob = race
                if identical:
                    AzureStore(c).put_verified('x', path)
                else:
                    with self.assertRaises(ValueError):
                        AzureStore(c).put_verified('x', path)
                self.assertEqual(blob.downloads, 0)

    def test_manifest_readback_and_missing(self):
        store = AzureStore(Container())
        self.assertIsNone(store.get_json('absent'))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'x.json'
            path.write_bytes(canonical({'test': 'value'}))
            store.put_verified('x', path)
            self.assertEqual(store.container.blobs['x'].downloads, 0)
            self.assertEqual(store.get_json('x'), {'test': 'value'})
            store.container.blobs['x'].corrupt = True
            with self.assertRaises(ValueError):
                store.get_json('x')

    def test_expected_digest_precedes_upload_and_etag_must_match(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'x.npy'
            path.write_bytes(b'payload')
            c = Container()
            blob = c.get_blob_client('x')
            original = blob.upload_blob
            def upload(data, **kwargs):
                expected = read_json(path.with_name('x.npy.upload.json'))
                self.assertEqual(expected['sha256'], digest(path))
                original(data, **kwargs)
                return {'etag': 'different-version'}
            blob.upload_blob = upload
            with self.assertRaisesRegex(ValueError, 'conflict'):
                AzureStore(c).put_verified('x', path)
            self.assertEqual(blob.downloads, 0)


class MemoryStore:
    def __init__(self):
        self.data, self.receipts = {}, {}
        self.fail_suffix = None
        self.after_manifest = False
    def get_json(self, name):
        return json.loads(self.data[name]) if name in self.data else None
    def check(self, name, receipt):
        if self.receipts.get(name) != receipt or hashlib.sha256(self.data[name]).hexdigest() != receipt['sha256']:
            raise ValueError('Remote corruption')
    def put_verified(self, name, path):
        if self.fail_suffix and name.endswith(self.fail_suffix):
            raise OSError('injected outage')
        data = Path(path).read_bytes()
        if name in self.data and self.data[name] != data:
            raise ValueError('Immutable conflict')
        self.data[name] = data
        self.receipts[name] = {'sha256': hashlib.sha256(data).hexdigest(),
            'bytes': len(data), 'etag': 'immutable', 'verification': 'transactional-md5-and-properties'}
        if self.after_manifest and name.endswith('/manifest.json'):
            self.after_manifest = False
            raise OSError('lost acknowledgement after commit')
        return self.receipts[name]


def row(tid, split='training'):
    track_id = f'{tid:06d}'
    return {'track_id': track_id, 'artist_id': tid, 'official_split': split,
            'archive_member': f'fma_medium/{track_id[:3]}/{track_id}.mp3',
            'source_archive': 'https://example.invalid/fma_medium.zip'}


class FakeAudio:
    def __init__(self):
        self.calls = 0
    def fetch(self, row, path):
        self.calls += 1
        path.write_bytes(row['track_id'].encode())
        return {'archive_member': row['archive_member'], 'source_archive': row['source_archive'],
                'archive_crc32': '85fd361a', 'audio_bytes': 6}


class FakeExtractor:
    def __init__(self):
        self.calls = 0
        self.fail = None
        self.quality_fail = set()
    def __call__(self, path):
        self.calls += 1
        if path.read_text() in self.quality_fail:
            raise production.AudioQualityError(
                'SoundFile and ffmpeg could not decode source audio',
                [{'decoder': 'soundfile', 'status': 'failed', 'reason': 'invalid MP3'},
                 {'decoder': 'ffmpeg', 'status': 'failed', 'reason': 'Invalid data'}])
        if self.calls == self.fail:
            raise ValueError('failed track')
        arrays = {f'layer{l}': np.full((production.TOKENS, production.WIDTH), l, np.float32)
                  for l in production.LAYERS}
        return arrays, {'model_revision': production.REVISION, 'retained_token_count': production.TOKENS}


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'state'
        self.store, self.extractor = MemoryStore(), FakeExtractor()
        self.audio = FakeAudio()
        self.patches = [patch.object(production, 'TOKENS', 3), patch.object(production, 'WIDTH', 4)]
        for p in self.patches:
            p.start()
        self.rows = [row(2), row(3)]
    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()
    def pipeline(self, root=None, run=None):
        return production.Pipeline(root or self.root, run or {'mode': 'test'}, self.store,
                                   self.audio, self.extractor, guard=lambda p: None)
    def test_shapes_offsets_splits_and_fresh_local_recovery(self):
        rows = self.rows + [row(4, 'validation'), row(5, 'test')]
        pipeline = self.pipeline()
        pipeline.run_all(rows)
        self.assertEqual(self.extractor.calls, 4)
        manifest = self.store.get_json(f'{pipeline.prefix}/training/group-00000/manifest.json')
        shard = manifest['shards']['2']
        array = np.load(io.BytesIO(self.store.data[shard['blob']]), allow_pickle=False)
        self.assertEqual(array.shape, (6, 4))
        self.assertEqual(array.dtype, np.float32)
        self.assertEqual(shard['tracks'][1]['offset'], 3)
        self.assertFalse(list(self.root.rglob('*.npy')))
        self.assertEqual(read_json(self.root / 'state.json')['status'], 'complete')
        self.pipeline().run_all(rows)
        self.pipeline(Path(self.tmp.name) / 'restored').run_all(rows)
        self.assertEqual(self.extractor.calls, 4)
        self.assertEqual(sum(n.endswith('/manifest.json') for n in self.store.data), 3)
    def test_upload_failure_preserves_staging_and_resumes_without_inference(self):
        self.store.fail_suffix = 'layer-06.npy'
        with self.assertRaises(OSError):
            self.pipeline().run_all(self.rows)
        self.assertTrue(list(self.root.rglob('*.npy')))
        failure = read_json(self.root / 'state.json')
        self.assertEqual(failure['stage'], 'assemble_and_upload')
        self.assertEqual(self.extractor.calls, 2)
        self.store.fail_suffix = None
        self.pipeline().run_all(self.rows)
        self.assertEqual(self.extractor.calls, 2)
        self.assertFalse(list(self.root.rglob('*.npy')))
    def test_lost_commit_ack_recovered_before_cleanup(self):
        self.store.after_manifest = True
        with self.assertRaises(OSError):
            self.pipeline().run_all(self.rows)
        self.assertTrue(list(self.root.rglob('*.npy')))
        self.pipeline().run_all(self.rows)
        self.assertEqual(self.extractor.calls, 2)
        self.assertFalse(list(self.root.rglob('*.npy')))
    def test_track_failure_is_retried_without_substitution(self):
        self.extractor.fail = 2
        with self.assertRaises(ValueError):
            self.pipeline().run_all(self.rows)
        self.assertEqual(read_json(self.root / 'state.json')['track_id'], '000003')
        self.assertFalse(any(n.endswith('/manifest.json') for n in self.store.data))
        self.extractor.fail = None
        self.pipeline().run_all(self.rows)
        self.assertEqual(self.extractor.calls, 3)
    def test_corrupt_staging_is_not_uploaded_or_cleaned(self):
        self.store.fail_suffix = 'layer-06.npy'
        with self.assertRaises(OSError):
            self.pipeline().run_all(self.rows)
        staged = self.root / 'training/group-00000/work/000002-layer-02.npy'
        staged.write_bytes(b'corrupt')
        self.store.fail_suffix = None
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.pipeline().run_all(self.rows)
        self.assertTrue(staged.exists())
    def test_remote_conflict_never_deletes_local_data(self):
        self.store.fail_suffix = 'layer-06.npy'
        pipeline = self.pipeline()
        with self.assertRaises(OSError):
            pipeline.run_all(self.rows)
        self.store.data[f'{pipeline.prefix}/training/group-00000/layer-02.npy'] = b'wrong'
        self.store.fail_suffix = None
        with self.assertRaisesRegex(ValueError, 'conflict'):
            self.pipeline().run_all(self.rows)
        self.assertTrue(list(self.root.rglob('*.npy')))
    def test_changed_identity_and_concurrent_process_rejected(self):
        self.pipeline().run_all(self.rows)
        with self.assertRaisesRegex(ValueError, 'identity'):
            self.pipeline(run={'mode': 'different'}).run_all(self.rows)
        with run_lock(self.root), self.assertRaisesRegex(RuntimeError, 'owns'):
            self.pipeline().run_all(self.rows)
    def test_disk_failure_stops_before_extracting(self):
        pipeline = self.pipeline()
        pipeline.guard = lambda p: (_ for _ in ()).throw(OSError('disk full'))
        with self.assertRaises(OSError):
            pipeline.run_all(self.rows)
        self.assertEqual(self.extractor.calls, 0)
    def test_initial_upload_and_completion_failure_are_durable(self):
        self.store.fail_suffix = '/run.json'
        with self.assertRaises(OSError):
            self.pipeline().run_all(self.rows)
        self.assertEqual(read_json(self.root / 'state.json')['stage'], 'startup')
        self.store.fail_suffix = '/complete.json'
        with self.assertRaises(OSError):
            self.pipeline().run_all(self.rows)
        self.assertEqual(read_json(self.root / 'state.json')['stage'], 'publish_completion')
        self.store.fail_suffix = None
        self.pipeline().run_all(self.rows)
        self.assertEqual(self.extractor.calls, 2)
    def test_partial_initial_identity_is_recoverable(self):
        self.root.mkdir()
        (self.root / 'run.json.partial').write_bytes(b'incomplete')
        self.pipeline().run_all(self.rows)
        self.assertEqual(read_json(self.root / 'state.json')['status'], 'complete')
    def test_track_validation_reason_is_retained(self):
        pipeline = self.pipeline()
        pipeline.extractor = lambda path: (_ for _ in ()).throw(
            production.TrackValidationError('requires 1601 padding samples; limit is 1600'))
        with self.assertRaises(production.TrackValidationError):
            pipeline.run_all(self.rows)
        self.assertIn('1601', read_json(self.root / 'state.json')['reason'])
    def test_changed_remote_commit_does_not_clean_staging(self):
        self.store.after_manifest = True
        pipeline = self.pipeline()
        with self.assertRaises(OSError):
            pipeline.run_all(self.rows)
        name = f'{pipeline.prefix}/training/group-00000/layer-02.npy'
        self.store.data[name] = b'changed bytes'
        with self.assertRaises(ValueError):
            self.pipeline().run_all(self.rows)
        self.assertTrue(list(self.root.rglob('*.npy')))
    def test_cleanup_rejects_unexpected_staging_content(self):
        work = self.root / 'work'
        work.mkdir(parents=True)
        (work / 'unrelated.txt').write_text('keep')
        with self.assertRaises(ValueError):
            production.cleanup_work(work)
        self.assertEqual((work / 'unrelated.txt').read_text(), 'keep')
    def test_source_exclusion_commits_without_fake_rows_and_accounts_population(self):
        rows = [row(i) for i in range(1, 17)]
        self.extractor.quality_fail.add('000008')
        pipeline = self.pipeline()
        pipeline.run_all(rows)
        manifest = self.store.get_json(
            f'{pipeline.prefix}/training/group-00000/manifest.json')
        self.assertEqual(manifest['selected_track_ids'], [r['track_id'] for r in rows])
        self.assertEqual(len(manifest['tracks']), 15)
        self.assertEqual(len(manifest['excluded_tracks']), 1)
        excluded = manifest['excluded_tracks'][0]
        self.assertEqual(excluded['track_id'], '000008')
        self.assertEqual(excluded['official_split'], 'training')
        self.assertEqual(excluded['archive_member'], 'fma_medium/000/000008.mp3')
        self.assertEqual(excluded['archive_crc32'], '85fd361a')
        self.assertEqual(excluded['observed_sha256'], hashlib.sha256(b'000008').hexdigest())
        self.assertEqual(excluded['audio_bytes'], 6)
        self.assertEqual(excluded['exclusion_status'], 'excluded_source_audio')
        self.assertTrue(excluded['no_substitution'])
        self.assertTrue(excluded['run_id'])
        self.assertEqual(excluded['group_cursor'], 0)
        self.assertEqual(excluded['track_group_cursor'], 7)
        self.assertEqual(excluded['decoder_attempts'][-1]['reason'], 'Invalid data')
        shard = manifest['shards']['2']
        self.assertEqual(shard['shape'], [15 * 3, 4])
        self.assertEqual(shard['tracks'][7]['track_id'], '000009')
        self.assertEqual(shard['tracks'][7]['offset'], 7 * 3)
        self.assertEqual([track['offset'] for track in shard['tracks']],
                         [i * 3 for i in range(15)])
        state = read_json(self.root / 'state.json')
        self.assertEqual(state['accounting'], {
            'selected_tracks': 16, 'included_tracks': 15,
            'excluded_source_audio_tracks': 1, 'pending_tracks': 0,
            'unexpected_failure_tracks': 0,
        })
        self.assertEqual(state['status'], 'complete')
        self.assertTrue((self.root / 'failures' / f'{excluded["event_id"]}.json').is_file())

    def test_resume_reuses_durable_exclusion_and_included_track(self):
        self.extractor.quality_fail.add('000002')
        self.store.fail_suffix = 'layer-06.npy'
        with self.assertRaises(OSError):
            self.pipeline().run_all(self.rows)
        self.assertEqual(self.extractor.calls, 2)
        self.assertEqual(self.audio.calls, 2)
        exclusion_path = self.root / 'training/group-00000/work/000002.json'
        event_id = read_json(exclusion_path)['event_id']
        self.store.fail_suffix = None
        self.pipeline().run_all(self.rows)
        self.assertEqual(self.extractor.calls, 2)
        self.assertEqual(self.audio.calls, 2)
        manifest = self.store.get_json(
            f'{self.pipeline().prefix}/training/group-00000/manifest.json')
        self.assertEqual(manifest['excluded_tracks'][0]['event_id'], event_id)
        self.assertEqual(len(manifest['tracks']), 1)

    def test_track_001486_style_invalid_mp3_is_excluded_without_model_load(self):
        self.rows = [dict(row(1486), archive_member='fma_medium/001/001486.mp3')]
        pipeline = self.pipeline()
        pipeline.extractor = production.MusicGenExtractor()
        with patch('soundfile.read', side_effect=__import__('soundfile').LibsndfileError(
                'Failed to find two consecutive MPEG audio frames')), \
             patch('capstone.hf_benchmark._ffmpeg_decode',
                   return_value=(None, 'ffmpeg exited 1: Invalid data found')) as ffmpeg, \
             patch('capstone.smoke.load_model', side_effect=AssertionError('model must not load')):
            pipeline.run_all(self.rows)
        ffmpeg.assert_called_once()
        manifest = self.store.get_json(
            f'{pipeline.prefix}/training/group-00000/manifest.json')
        self.assertEqual(manifest['excluded_tracks'][0]['track_id'], '001486')
        self.assertEqual(manifest['excluded_tracks'][0]['archive_member'],
                         'fma_medium/001/001486.mp3')
        self.assertEqual(len(manifest['tracks']), 0)


class ProtocolTests(unittest.TestCase):
    def test_float16_nonfinite_and_short_sequences_rejected(self):
        arrays = {f'layer{l}': np.zeros((1497, 1024), np.float32) for l in production.LAYERS}
        production.validate_arrays(arrays)
        for bad in (np.zeros((1497, 1024), np.float16), np.zeros((1496, 1024), np.float32),
                    np.full((1497, 1024), np.nan, np.float32)):
            arrays['layer2'] = bad
            with self.assertRaises(ValueError):
                production.validate_arrays(arrays)
    def test_groups_are_stable_and_split_specific(self):
        rows = [row(i) for i in range(1, 34)] + [row(34, 'validation'), row(35, 'test')]
        got = list(production.groups(list(reversed(rows))))
        self.assertEqual([len(r) for _, r in got], [16, 16, 1, 1, 1])
        self.assertEqual(got[0][1][0]['track_id'], '000001')
        self.assertEqual(got[3][0], 'validation/group-00000')
        for _, cohort in got:
            self.assertEqual(len({r['official_split'] for r in cohort}), 1)
    def test_dry_run_never_constructs_network_or_model(self):
        manifest = {'metadata': {'sha256': production.REVIEWED_METADATA_SHA256},
                    'tracks': [row(2)], 'split_counts': {'training': 1}}
        with patch.object(production, 'build_manifest', return_value=manifest), \
             patch.object(production, 'AzureStore', side_effect=AssertionError('network')), \
             patch.object(production, 'MusicGenExtractor', side_effect=AssertionError('model')):
            self.assertEqual(production.main(['--metadata', 'unused.csv']), 0)
    def test_smoke_bounded_and_training_only(self):
        manifest = {'tracks': [row(1, 'test')] + [row(i) for i in range(2, 20)]}
        rows = production.selected_population(manifest, 'smoke', 2)
        self.assertEqual([r['track_id'] for r in rows], ['000002', '000003'])
        with self.assertRaises(ValueError):
            production.selected_population(manifest, 'smoke', 17)


if __name__ == '__main__':
    unittest.main()
