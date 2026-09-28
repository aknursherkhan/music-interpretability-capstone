"""CPU-only tests for Experiment V1 extraction persistence and resume logic."""

import hashlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

from capstone.activation_extractor import (
    EXPECTED_ARRAY_SHAPE,
    EXPECTED_LAYERS,
    ExperimentConfig,
    ExtractionLedger,
    activation_path,
    atomic_write_activations,
    is_resumable,
    new_track_record,
    preprocess_audio,
    validate_activation_file,
)


def valid_arrays():
    return {
        f"layer{paper_layer}": np.zeros(EXPECTED_ARRAY_SHAPE, dtype=np.float16)
        for paper_layer, _ in EXPECTED_LAYERS
    }


def complete_record(path, file_hash, source_hash):
    return {
        "status": "COMPLETE",
        "protocol_config_identifier": "v1-config",
        "model_name": "facebook/musicgen-small",
        "source_audio_sha256": source_hash,
        "activation_file_path": str(path),
        "activation_file_sha256": file_hash,
        "observed_hook_dtype": "float32",
        "persistent_storage_dtype": "float16",
        "per_layer_shapes": {
            f"layer{layer}": list(EXPECTED_ARRAY_SHAPE)
            for layer, _ in EXPECTED_LAYERS
        },
        "layer_hook_mapping": {
            f"layer{layer}": hook for layer, hook in EXPECTED_LAYERS
        },
    }


class ActivationExtractorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.activation = self.root / "training" / "000" / "000123.npz"
        self.source_hash = hashlib.sha256(b"source").hexdigest()
        self.provenance = {
            "protocol_config_identifier": "v1-config",
            "model_name": "facebook/musicgen-small",
        }
        self.config = ExperimentConfig(
            model_name="facebook/musicgen-small",
            upstream_commit="upstream",
            compute_mode="authors_cuda_autocast_mixed_precision",
            sample_rate_hz=32000, duration_seconds=30.0, expected_samples=960000,
            hook_dtype="float32", storage_dtype="float16",
            config_sha256="config", protocol_sha256="protocol", identifier="v1",
        )

    def test_deterministic_split_and_track_sharding(self):
        first = activation_path(self.root, "training", "000123")
        repeated = activation_path(self.root, "training", "000123")
        self.assertEqual(first, repeated)
        self.assertEqual(first.relative_to(self.root).as_posix(),
                         "training/000/000123.npz")
        self.assertEqual(
            activation_path(self.root, "validation", "000123").parent.parent.name,
            "validation",
        )
        with self.assertRaises(ValueError):
            activation_path(self.root, "train", "000123")

    def test_atomic_write_and_complete_cache_validation(self):
        file_hash = atomic_write_activations(self.activation, valid_arrays())
        actual_hash, shapes = validate_activation_file(self.activation, file_hash)
        self.assertEqual(actual_hash, file_hash)
        self.assertEqual(
            shapes,
            {f"layer{layer}": list(EXPECTED_ARRAY_SHAPE) for layer, _ in EXPECTED_LAYERS},
        )
        self.assertEqual(list(self.activation.parent.iterdir()), [self.activation])

    def test_failed_atomic_replace_preserves_previous_file_and_cleans_temp(self):
        previous_hash = atomic_write_activations(self.activation, valid_arrays())
        with patch("capstone.activation_extractor.os.replace", side_effect=OSError("stop")):
            with self.assertRaisesRegex(OSError, "stop"):
                atomic_write_activations(self.activation, valid_arrays())
        self.assertEqual(validate_activation_file(self.activation)[0], previous_hash)
        self.assertEqual(list(self.activation.parent.iterdir()), [self.activation])

    def test_wrong_shape_rejected(self):
        self.activation.parent.mkdir(parents=True)
        arrays = {key: np.zeros((1, 1), dtype=np.float16) for key in valid_arrays()}
        np.savez(self.activation, **arrays)
        with self.assertRaisesRegex(ValueError, "activation_shape_mismatch"):
            validate_activation_file(self.activation)

    def test_wrong_dtype_rejected(self):
        self.activation.parent.mkdir(parents=True)
        arrays = {key: np.zeros((1, 1), dtype=np.float32) for key in valid_arrays()}
        np.savez(self.activation, **arrays)
        with self.assertRaisesRegex(ValueError, "activation_shape_mismatch"):
            validate_activation_file(self.activation)
        arrays["layer12"] = np.zeros(EXPECTED_ARRAY_SHAPE, dtype=np.float32)
        np.savez(self.activation, **arrays)
        with self.assertRaisesRegex(ValueError, "activation_dtype_mismatch"):
            validate_activation_file(self.activation)

    def test_corruption_and_hash_mismatch_rejected(self):
        original_hash = atomic_write_activations(self.activation, valid_arrays())
        self.activation.write_bytes(b"corrupted archive")
        with self.assertRaisesRegex(ValueError, "sha256_mismatch"):
            validate_activation_file(self.activation, original_hash)
        with self.assertRaisesRegex(ValueError, "archive_corrupt"):
            validate_activation_file(self.activation)

    def test_resume_requires_complete_compatible_record_and_valid_file(self):
        file_hash = atomic_write_activations(self.activation, valid_arrays())
        record = complete_record(self.activation, file_hash, self.source_hash)
        self.assertEqual(
            is_resumable(record, self.provenance, self.activation, self.source_hash),
            (True, None),
        )
        record["status"] = "IN_PROGRESS"
        self.assertFalse(
            is_resumable(record, self.provenance, self.activation, self.source_hash)[0]
        )
        record["status"] = "COMPLETE"
        self.assertFalse(
            is_resumable(
                record, {"protocol_config_identifier": "changed"},
                self.activation, self.source_hash,
            )[0]
        )
        self.assertFalse(
            is_resumable(record, self.provenance, self.activation, "changed-source")[0]
        )

    def test_failure_history_is_retained(self):
        database = self.root / "ledger.sqlite3"
        failed = {
            "track_id": "000123", "official_split": "training", "status": "FAILED",
            "timestamp": "first", "failure_stage": "inference",
            "failure_reason": "RuntimeError: simulated",
        }
        complete = dict(failed, status="COMPLETE", timestamp="second",
                        failure_stage=None, failure_reason=None)
        with ExtractionLedger(database) as ledger:
            ledger.append(failed)
            ledger.append(complete)
            self.assertEqual(ledger.latest("000123"), complete)
            self.assertEqual(ledger.count_status("FAILED"), 1)
            self.assertEqual(ledger.count_status("COMPLETE"), 1)

    def test_official_split_and_track_id_are_preserved(self):
        row = {"track_id": "000123", "official_split": "validation"}
        record = new_track_record(
            row, self.root / "000" / "000123.mp3", self.activation,
            config=self.config, manifest_sha256="manifest", capstone_commit="capstone",
            extraction_source_sha256="extractor", model_checkpoint_identity="weights",
            wrapper_source_sha256="wrapper",
        )
        self.assertEqual(record["track_id"], row["track_id"])
        self.assertEqual(record["official_split"], row["official_split"])

    def test_interrupted_attempt_with_file_is_retried_and_can_recover(self):
        file_hash = atomic_write_activations(self.activation, valid_arrays())
        record = complete_record(self.activation, file_hash, self.source_hash)
        record["status"] = "IN_PROGRESS"
        self.assertFalse(
            is_resumable(record, self.provenance, self.activation, self.source_hash)[0]
        )
        record["status"] = "COMPLETE"
        self.assertTrue(
            is_resumable(record, self.provenance, self.activation, self.source_hash)[0]
        )

    def test_preprocess_converts_mono_resamples_crops_and_zero_pads(self):
        import soundfile as sf

        short_path = self.root / "short.wav"
        short_audio = np.full((16000, 2), 0.25, dtype=np.float32)
        sf.write(short_path, short_audio, 16000, subtype="FLOAT")
        scipy_module = types.ModuleType("scipy")
        scipy_module.__path__ = []
        signal_module = types.ModuleType("scipy.signal")
        resample_call = {}

        def repeat_for_test(audio, up, down):
            resample_call["factors"] = (up, down)
            return np.repeat(audio, up) if down == 1 else audio

        signal_module.resample_poly = repeat_for_test
        scipy_module.signal = signal_module
        with patch.dict(
            sys.modules, {"scipy": scipy_module, "scipy.signal": signal_module}
        ):
            short = preprocess_audio(short_path, self.config)
        self.assertEqual(resample_call["factors"], (2, 1))
        self.assertEqual(short.shape, (960000,))
        self.assertAlmostEqual(float(short[1000]), 0.25, places=3)
        self.assertTrue(np.equal(short[40000:], 0).all())

        long_path = self.root / "long.wav"
        long_audio = np.concatenate((
            np.full(960000, 0.25, dtype=np.float32),
            np.full(3200, 0.75, dtype=np.float32),
        ))
        sf.write(long_path, long_audio, 32000, subtype="FLOAT")
        long = preprocess_audio(long_path, self.config)
        self.assertEqual(long.shape, (960000,))
        self.assertAlmostEqual(float(long[900000]), 0.25, places=5)


if __name__ == "__main__":
    unittest.main()
