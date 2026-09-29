"""CPU-only checks; no downloads or MusicGen checkpoint needed."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from capstone.sae_feasibility import (
    TopKSAE, atomic_json, geometric_median, load_data, optimizer, trial, validate_array,
)


class SAEFeasibilityTests(unittest.TestCase):
    def test_raw_bias_baseline_and_topk(self):
        model = TopKSAE(3, 8, 2, torch.tensor([2., 3., 4.]))
        with torch.no_grad():
            model.encoder.zero_()
            model.encoder_bias.copy_(torch.arange(8.))
        x = torch.tensor([[20., -30., 40.]])
        expected = 6 * model.decoder[6] + 7 * model.decoder[7] + model.decoder_bias
        torch.testing.assert_close(model(x)[0], expected)
        with torch.no_grad():
            model.encoder_bias.zero_()
        torch.testing.assert_close(model(x)[0], model.decoder_bias)

    def test_independent_encoder_and_decoder_units(self):
        torch.manual_seed(42)
        model = TopKSAE(4, 16, 3, torch.zeros(4))
        self.assertFalse(torch.allclose(model.encoder, model.decoder.T))
        torch.testing.assert_close(model.decoder.norm(dim=1), torch.ones(16))

    def test_adam_settings_and_finite_update(self):
        model = TopKSAE(4, 16, 3, torch.zeros(4))
        opt = optimizer(model)
        self.assertEqual(opt.defaults['betas'], (0., .999))
        self.assertEqual(opt.defaults['lr'], 3e-4)
        before = model.encoder.detach().clone()
        x = torch.randn(8, 4) * 12 + 5
        (model(x) - x).square().mean().backward()
        opt.step()
        self.assertTrue(torch.isfinite(model.encoder).all())
        self.assertFalse(torch.equal(before, model.encoder))

    def test_geometric_median_not_mean_substitution(self):
        x = torch.tensor([[0., 0.], [0., 0.], [10., 0.]])
        median, info = geometric_median(x)
        self.assertLess(float(median.norm()), 1e-4)
        self.assertFalse(torch.allclose(median, x.mean(0)))
        self.assertGreater(info['iterations'], 1)

    def test_cache_rejects_subsampling_precision_and_nonfinite(self):
        validate_array(np.zeros((1497, 1024), dtype=np.float32))
        for a in (np.zeros((300, 1024), dtype=np.float32),
                  np.zeros((1497, 1024), dtype=np.float16),
                  np.full((1497, 1024), np.nan, dtype=np.float32)):
            with self.assertRaises(ValueError):
                validate_array(a)

    def test_incomplete_cohort_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            atomic_json(run / 'cohort.json', {'tracks': []})
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                load_data(run)

    def test_checksum_mismatch_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / 'x.npy').write_bytes(b'corrupt')
            atomic_json(run / 'cohort.json', {'tracks': [
                {'track_id': 'x', 'activation_sha256': 'wrong'}] * 10})
            with self.assertRaisesRegex(ValueError, 'checksum'):
                load_data(run)

    def test_oom_is_recorded_atomically(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            args = SimpleNamespace(device='cpu', expansion=4, k=32, batch=32,
                                   warmup=1, steps=1, run=run, result=run / 'trial.json')
            with patch('capstone.sae_feasibility.load_data', return_value=torch.zeros(8, 4)), \
                 patch('capstone.sae_feasibility.np.load', return_value=np.zeros(4, dtype=np.float32)), \
                 patch('capstone.sae_feasibility.TopKSAE', side_effect=RuntimeError('out of memory')), \
                 patch('builtins.print'):
                trial(args)
            self.assertEqual(json.loads(args.result.read_text())['status'], 'oom')
            self.assertFalse(args.result.with_suffix('.partial').exists())

    def test_nonfinite_trial_is_not_reported_as_success(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            args = SimpleNamespace(device='cpu', expansion=4, k=32, batch=4,
                                   warmup=1, steps=1, run=run, result=run / 'trial.json')
            tiny = TopKSAE(4, 16, 3, torch.zeros(4))
            with patch('capstone.sae_feasibility.load_data', return_value=torch.full((8, 4), float('nan'))), \
                 patch('capstone.sae_feasibility.np.load', return_value=np.zeros(4, dtype=np.float32)), \
                 patch('capstone.sae_feasibility.TopKSAE', return_value=tiny), \
                 patch('builtins.print'):
                trial(args)
            result = json.loads(args.result.read_text())
            self.assertEqual(result['status'], 'failed')
            self.assertIn('Nonfinite', result['error'])

    def test_atomic_result_and_invalid_k(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'result.json'
            atomic_json(path, {'status': 'passed'})
            self.assertEqual(json.loads(path.read_text())['status'], 'passed')
            self.assertFalse(path.with_suffix('.partial').exists())
        with self.assertRaises(ValueError):
            TopKSAE(4, 8, 9, torch.zeros(4))


if __name__ == '__main__':
    unittest.main()
