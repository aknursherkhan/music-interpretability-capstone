import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from capstone.hf_benchmark import (
    AudioQualityError, LAYERS, PROTOCOL, benchmark_waveform, activation_metadata,
    select_device, storage_estimates, validate_model,
)


class BenchmarkTests(unittest.TestCase):
    def test_full_window_mono_resampling(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'audio.wav'
            # Different stereo channels and a marker at t=0 catch channel/offset errors.
            y = np.full((31 * 16000, 2), (.2, .6), dtype=np.float32)
            y[:16000] = (.6, 1.)
            y[30 * 16000:] = -1
            sf.write(path, y, 16000, subtype='FLOAT')
            with patch('capstone.hf_benchmark.subprocess.run') as ffmpeg:
                got, _, provenance = benchmark_waveform(path)
            ffmpeg.assert_not_called()
            self.assertEqual(provenance['decoder'], 'soundfile')
            self.assertEqual(got.shape, (960000,))
            self.assertEqual(got.dtype, np.float32)
            self.assertEqual(provenance['original_decoded_samples'], 31 * 16000)
            self.assertEqual(provenance['original_resampled_samples'], 31 * 32000)
            self.assertEqual(provenance['trim_samples'], 32000)
            self.assertEqual(provenance['pad_samples'], 0)
            np.testing.assert_allclose(got[100:31000], .8, atol=.002)
            np.testing.assert_allclose(got[33000:-100], .4, atol=.002)
            for bad in (y[:29 * 16000], np.zeros_like(y), np.full_like(y, np.nan)):
                sf.write(path, bad, 16000, subtype='FLOAT')
                with self.assertRaises(ValueError):
                    benchmark_waveform(path)

    def test_padding_boundary_and_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'audio.wav'
            for shortfall in (0, 1, 749, 1600, 1601):
                with self.subTest(shortfall=shortfall):
                    y = np.full(960000 - shortfall, .25, np.float32)
                    sf.write(path, y, 32000, subtype='FLOAT')
                    if shortfall > 1600:
                        with self.assertRaisesRegex(ValueError, 'limit is 1600'):
                            benchmark_waveform(path)
                        continue
                    got, _, meta = benchmark_waveform(path)
                    self.assertEqual(len(got), 960000)
                    self.assertEqual(meta['original_decoded_samples'], len(y))
                    self.assertEqual(meta['pad_samples'], shortfall)
                    self.assertEqual(meta['pad_duration_ms'], shortfall / 32)
                    np.testing.assert_array_equal(got[:len(y)], y)
                    np.testing.assert_array_equal(got[len(y):], np.zeros(shortfall))
            # Tolerance is assessed AFTER resampling, not in native sample units.
            sf.write(path, np.full((1321967, 2), .25, np.float32), 44100, subtype='FLOAT')
            got, _, meta = benchmark_waveform(path)
            self.assertEqual(meta['original_decoded_samples'], 1321967)
            self.assertEqual(meta['original_sample_rate'], 44100)
            self.assertEqual(meta['original_resampled_samples'], 959251)
            self.assertEqual(meta['pad_samples'], 749)
            self.assertEqual(meta['pad_duration_ms'], 23.40625)
            np.testing.assert_array_equal(got[-749:], np.zeros(749))

    def test_ffmpeg_fallback_uses_target_rate_and_records_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'audio.mp3'
            path.write_bytes(b'not used by mocked decoder')
            samples = np.full(960000 - 749, .25, dtype='<f4')
            completed = SimpleNamespace(returncode=0, stdout=samples.tobytes(), stderr=b'')
            with patch('soundfile.read', side_effect=sf.LibsndfileError('format not recognised')), \
                 patch('capstone.hf_benchmark.shutil.which', return_value='/usr/bin/ffmpeg'), \
                 patch('capstone.hf_benchmark.subprocess.run', return_value=completed) as ffmpeg:
                got, _, provenance = benchmark_waveform(path)
            ffmpeg.assert_called_once()
            self.assertEqual(provenance['decoder'], 'ffmpeg_fallback')
            self.assertEqual(provenance['decoder_attempts'][0]['decoder'], 'soundfile')
            self.assertEqual(provenance['decoder_attempts'][1],
                             {'decoder': 'ffmpeg', 'status': 'succeeded'})
            self.assertIsNone(provenance['original_sample_rate'])
            self.assertEqual(provenance['decoder_output_sample_rate'], 32000)
            self.assertEqual(provenance['pad_samples'], 749)
            np.testing.assert_array_equal(got[:-749], samples)
            np.testing.assert_array_equal(got[-749:], np.zeros(749, np.float32))
            longer = np.full(960011, .5, dtype='<f4')
            completed.stdout = longer.tobytes()
            with patch('soundfile.read', side_effect=sf.LibsndfileError(1)), \
                 patch('capstone.hf_benchmark.shutil.which', return_value='/usr/bin/ffmpeg'), \
                 patch('capstone.hf_benchmark.subprocess.run', return_value=completed):
                trimmed, _, trim_provenance = benchmark_waveform(path)
            self.assertEqual(trim_provenance['trim_samples'], 11)
            self.assertEqual(trim_provenance['pad_samples'], 0)
            np.testing.assert_array_equal(trimmed, longer[:960000])

    def test_both_decoders_failing_raises_source_quality_error(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'invalid.mp3'
            path.write_bytes(b'not an mp3')
            failed = SimpleNamespace(returncode=1, stdout=b'', stderr=b'Invalid data')
            with patch('soundfile.read', side_effect=sf.LibsndfileError('format not recognised')), \
                 patch('capstone.hf_benchmark.shutil.which', return_value='/usr/bin/ffmpeg'), \
                 patch('capstone.hf_benchmark.subprocess.run', return_value=failed):
                with self.assertRaises(AudioQualityError) as caught:
                    benchmark_waveform(path)
            self.assertEqual([a['status'] for a in caught.exception.decoder_attempts],
                             ['failed', 'failed'])
            self.assertIn('Invalid data', caught.exception.decoder_attempts[1]['reason'])

    def test_protocol_and_full_decoder_guard(self):
        self.assertEqual(PROTOCOL['block_indices'], [1, 5, 11, 17, 21])
        self.assertEqual((PROTOCOL['seconds'], PROTOCOL['batch_size']), (30, 1))
        cfg = SimpleNamespace(num_hidden_layers=24, hidden_size=1024, num_codebooks=4)
        decoder = SimpleNamespace(layers=list(range(24)))
        model = SimpleNamespace(config=SimpleNamespace(decoder=cfg),
                                decoder=SimpleNamespace(model=SimpleNamespace(decoder=decoder)))
        validate_model(model)
        decoder.layers = decoder.layers[:12]
        with self.assertRaises(ValueError):
            validate_model(model)

    def test_actual_shapes_and_storage(self):
        arrays = {f'layer{l}': np.ones((17, 1024), np.float32) for l in LAYERS}
        metadata = activation_metadata(arrays)
        estimates = storage_estimates([{'activations': metadata}])
        for name, count in [('FMA-medium', 25000), ('FMA-large', 106574)]:
            self.assertEqual(estimates[name]['per_layer']['layer2']['bytes'], 17 * 1024 * 2 * count)
            self.assertEqual(estimates[name]['all_five_layers']['bytes'], 17 * 1024 * 2 * count * 5)
        arrays['layer2'] = np.ones((18, 1024), np.float32)
        with self.assertRaises(ValueError):
            activation_metadata(arrays)
        arrays['layer2'] = np.full((17, 1024), np.nan, np.float32)
        with self.assertRaises(ValueError):
            activation_metadata(arrays)

    def test_device_selection(self):
        with patch('torch.backends.mps.is_available', return_value=False):
            self.assertEqual(select_device('auto'), 'cpu')
            with self.assertRaises(ValueError):
                select_device('mps')
        with patch('torch.backends.mps.is_available', return_value=True):
            self.assertEqual(select_device('auto'), 'mps')
            self.assertEqual(select_device('cpu'), 'cpu')

    def test_hf_mapping_on_tiny_random_cpu_decoder(self):
        import torch
        from transformers import MusicgenDecoderConfig, MusicgenForCausalLM
        from experiments.hf_sae_verified.extraction_core import hidden
        torch.set_num_threads(1)
        cfg = MusicgenDecoderConfig(hidden_size=16, num_hidden_layers=24,
                                    num_attention_heads=2, ffn_dim=32, vocab_size=32,
                                    num_codebooks=4, pad_token_id=32, bos_token_id=32)
        causal = MusicgenForCausalLM(cfg).eval()
        model = SimpleNamespace(config=SimpleNamespace(decoder=cfg), decoder=causal)
        pattern = torch.randint(0, 32, (4, 9))
        keep = torch.tensor([False, True, True, True, True, True, False, False, False])
        checks = {}
        arrays = hidden(model, pattern, keep, 'cpu', LAYERS, checks)
        self.assertEqual([checks[str(l)]['block_index'] for l in LAYERS], [1, 5, 11, 17, 21])
        self.assertTrue(all(c['max_absolute_error'] == 0 for c in checks.values()))
        self.assertTrue(all(a.shape == (5, 16) for a in arrays.values()))
        self.assertTrue(all(not block._forward_hooks for block in causal.model.decoder.layers))
        with self.assertRaises(ValueError):
            hidden(model, pattern, keep, 'cpu', (24,), {})
        # A failed decoder pass must remove every hook as well.
        with patch.object(causal.model.decoder, 'forward', side_effect=RuntimeError('test')):
            with self.assertRaises(RuntimeError):
                hidden(model, pattern, keep, 'cpu', LAYERS)
        self.assertTrue(all(not block._forward_hooks for block in causal.model.decoder.layers))


if __name__ == '__main__':
    unittest.main()
