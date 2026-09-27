import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from capstone.smoke import load_manifest, safe_output, REPO, waveform, validate_cache


class SafetyTests(unittest.TestCase):
    def test_manifest_rejects_growth_and_test_tracks(self):
        original = json.loads((REPO / 'configs/smoke_tracks.json').read_text())
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'tracks.json'
            for mutate in ('too_many', 'test', 'traversal'):
                obj = json.loads(json.dumps(original))
                if mutate == 'too_many':
                    obj['tracks'].append(obj['tracks'][0])
                elif mutate == 'test':
                    obj['tracks'][0]['split'] = 'test'
                else:
                    obj['tracks'][0]['track_id'] = '../bad'
                p.write_text(json.dumps(obj))
                with self.assertRaises(ValueError):
                    load_manifest(p)

    def test_protected_output_and_symlink(self):
        with self.assertRaises(ValueError):
            safe_output(REPO / 'outputs/new', [])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            audio = root / 'audio'
            audio.mkdir()
            alias = root / 'alias'
            alias.symlink_to(REPO / 'outputs')
            for dest in (audio, audio / 'runs', root, alias / 'new'):
                with self.assertRaises(ValueError):
                    safe_output(dest, [audio])
            self.assertEqual(safe_output(root / 'runs', [audio]), (root / 'runs').resolve())

    def test_audio_window_and_bad_cache(self):
        import numpy as np
        import soundfile as sf
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            # Silence before second 5 proves the excerpt offset is respected.
            y = np.zeros((16000 * 15, 2), dtype=np.float32)
            y[16000 * 5:, :] = 0.25
            sf.write(p / 'audio.wav', y, 16000, subtype='FLOAT')
            got, rms = waveform(p / 'audio.wav')
            self.assertEqual(got.shape, (320000,))
            self.assertAlmostEqual(rms, .25, places=3)
            sf.write(p / 'short.wav', y[:16000], 16000)
            with self.assertRaises(ValueError):
                waveform(p / 'short.wav')
            np.savez(p / 'bad.npz', layer6=np.zeros((2, 2), dtype=np.float16))
            with self.assertRaises(ValueError):
                validate_cache(p / 'bad.npz')

    def test_staged_guard(self):
        spec = importlib.util.spec_from_file_location('guard', REPO / 'scripts/check_staged.py')
        guard = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(guard)
        for path, size in [('outputs/report.json', 10), ('model.pt', 10), ('.env.local', 10), ('large.csv', 11000000)]:
            self.assertTrue(guard.blocked(path, size))
        self.assertFalse(guard.blocked('configs/smoke_tracks.json', 1000))


if __name__ == '__main__':
    unittest.main()
