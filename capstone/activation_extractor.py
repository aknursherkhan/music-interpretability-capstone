"""Restart-safe Experiment V1 activation extraction."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import time
from typing import Any, Mapping, Sequence
import zipfile

import numpy as np

from capstone import fma_manifest

REPO = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = REPO / "docs" / "EXPERIMENT_V1_PROTOCOL.md"
EXPECTED_SPLITS = {"training": 6400, "validation": 800, "test": 800}
EXPECTED_LAYERS = (
    (2, "hook_layers.1"),
    (6, "hook_layers.5"),
    (12, "hook_layers.11"),
    (18, "hook_layers.17"),
    (22, "hook_layers.21"),
)
EXPECTED_ARRAY_SHAPE = (1501, 1024)
EXPECTED_HOOK_SHAPE = (1, *EXPECTED_ARRAY_SHAPE)
EXPECTED_AUDIO_SAMPLES = 960_000
LEDGER_NAME = "extraction_ledger.sqlite3"


class ArtifactValidationError(ValueError):
    """Raised when an activation file does not satisfy the V1 storage contract."""


@dataclass(frozen=True)
class ExperimentConfig:
    model_name: str
    upstream_commit: str
    compute_mode: str
    sample_rate_hz: int
    duration_seconds: float
    expected_samples: int
    hook_dtype: str
    storage_dtype: str
    config_sha256: str
    protocol_sha256: str
    identifier: str

    @property
    def layer_mapping(self) -> dict[str, str]:
        return {f"layer{paper_layer}": hook for paper_layer, hook in EXPECTED_LAYERS}

    @property
    def preprocessing(self) -> dict[str, Any]:
        return {
            "start_seconds": 0.0,
            "duration_seconds": self.duration_seconds,
            "channels": "mono",
            "sample_rate_hz": self.sample_rate_hz,
            "expected_samples": self.expected_samples,
            "short_track_policy": "zero_pad",
            "long_track_policy": "crop_from_start",
        }

    @property
    def provenance(self) -> dict[str, Any]:
        return {
            "protocol_config_identifier": self.identifier,
            "config_sha256": self.config_sha256,
            "protocol_sha256": self.protocol_sha256,
            "model_name": self.model_name,
            "upstream_musicdiscovery_commit": self.upstream_commit,
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_experiment_config(path: Path, protocol_path: Path = PROTOCOL_PATH) -> ExperimentConfig:
    import yaml

    path = path.expanduser().resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        experiment = raw["experiment"]
        audio = raw["audio"]
        model = raw["model"]
        wrapper = model["hooked_wrapper"]
        activations = raw["activations"]
        layers = tuple(
            (item["paper_layer"], item["hook_name"])
            for item in activations["layers"]
        )
        storage = raw["storage"]
        validation = raw["validation"]
    except (TypeError, KeyError) as error:
        raise ValueError("Experiment V1 config is missing required settings") from error

    expected = (
        experiment.get("name") == "experiment_v1",
        raw.get("dataset", {}).get("name") == "fma-small",
        raw.get("dataset", {}).get("expected_metadata_tracks") == 8000,
        audio.get("duration_seconds") == 30.0,
        audio.get("start_seconds") == 0.0,
        audio.get("channels") == "mono",
        audio.get("sample_rate_hz") == 32000,
        audio.get("expected_samples") == EXPECTED_AUDIO_SAMPLES,
        audio.get("short_track_policy", {}).get("action") == "zero_pad",
        audio.get("short_track_policy", {}).get("target_duration_seconds") == 30.0,
        audio.get("long_track_policy", {}).get("action") == "crop",
        audio.get("long_track_policy", {}).get("start_seconds") == 0.0,
        audio.get("long_track_policy", {}).get("target_duration_seconds") == 30.0,
        model.get("implementation") == "audiocraft",
        model.get("model_name") == "facebook/musicgen-small",
        wrapper.get("class_name") == "HookedMusicGen",
        wrapper.get("source_repository") == "PapayaResearch/musicdiscovery",
        model.get("conditioning") == "unconditional",
        layers == EXPECTED_LAYERS,
        activations.get("hidden_width") == EXPECTED_ARRAY_SHAPE[1],
        activations.get("expected_sequence_length") == EXPECTED_ARRAY_SHAPE[0],
        activations.get("compute_mode") == "authors_cuda_autocast_mixed_precision",
        activations.get("observed_hook_output_dtype") == "float32",
        activations.get("storage_dtype") == "float16",
        storage.get("format") == "npz",
        storage.get("compressed") is False,
        storage.get("atomic_writes") is True,
        storage.get("resume", {}).get("skip_only_complete_valid_tracks") is True,
        storage.get("resume", {}).get("validate_existing_artifacts") is True,
        storage.get("resume", {}).get("require_matching_protocol_and_provenance") is True,
        validation.get("require_finite_audio") is True,
        validation.get("require_audio_shape") is True,
        validation.get("expected_activation_shape_per_layer") == list(EXPECTED_ARRAY_SHAPE),
        validation.get("require_activation_shape") is True,
        validation.get("require_all_requested_layers") is True,
        validation.get("require_finite_activations") is True,
        validation.get("require_finite_stored_activations") is True,
        validation.get("require_storage_dtype") is True,
        raw.get("failures", {}).get("record_failures") is True,
        raw.get("failures", {}).get("preserve_original_split_assignments") is True,
    )
    if not all(expected):
        raise ValueError("Config does not match the frozen Experiment V1 extraction contract")

    config_hash = sha256_file(path)
    protocol_hash = sha256_file(protocol_path)
    identifier = hashlib.sha256(
        f"{config_hash}:{protocol_hash}".encode("ascii")
    ).hexdigest()
    return ExperimentConfig(
        model_name=model["model_name"],
        upstream_commit=wrapper["upstream_commit"],
        compute_mode=activations["compute_mode"],
        sample_rate_hz=audio["sample_rate_hz"],
        duration_seconds=audio["duration_seconds"],
        expected_samples=audio["expected_samples"],
        hook_dtype=activations["observed_hook_output_dtype"],
        storage_dtype=activations["storage_dtype"],
        config_sha256=config_hash,
        protocol_sha256=protocol_hash,
        identifier=identifier,
    )


def load_canonical_manifest(path: Path) -> tuple[dict[str, Any], str]:
    path = path.expanduser().resolve()
    manifest_hash = sha256_file(path)
    expected_name = f"fma-small-{manifest_hash}.json"
    if path.name != expected_name:
        raise ValueError("Manifest is not a content-addressed FMA-small snapshot")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    canonical_bytes = (
        json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    if canonical_bytes != path.read_bytes():
        raise ValueError("FMA manifest snapshot is not in canonical serialized form")
    if manifest.get("schema_version") != 1 or manifest.get("dataset") != "fma-small":
        raise ValueError("Unsupported FMA manifest snapshot")
    tracks = manifest.get("tracks")
    if not isinstance(tracks, list):
        raise ValueError("Manifest snapshot has no track rows")
    fma_manifest.validate_rows(tracks)
    counts: dict[str, int] = {}
    for row in tracks:
        split = row["official_split"]
        counts[split] = counts.get(split, 0) + 1
    if counts != EXPECTED_SPLITS:
        raise ValueError("Canonical manifest must contain the complete FMA-small population")
    return manifest, manifest_hash


def activation_path(output_root: Path, official_split: str, track_id: str) -> Path:
    if official_split not in EXPECTED_SPLITS:
        raise ValueError(f"Invalid official split: {official_split!r}")
    if (len(track_id) != 6 or not track_id.isascii() or not track_id.isdigit()
            or int(track_id) == 0):
        raise ValueError(f"Invalid canonical track ID: {track_id!r}")
    return output_root / official_split / track_id[:3] / f"{track_id}.npz"


def validate_activation_file(
    path: Path,
    expected_hash: str | None = None,
) -> tuple[str, dict[str, list[int]]]:
    if not path.is_file():
        raise ArtifactValidationError("activation_file_missing")
    try:
        actual_hash = sha256_file(path)
    except OSError as error:
        raise ArtifactValidationError("activation_file_unreadable") from error
    if expected_hash is not None and actual_hash != expected_hash:
        raise ArtifactValidationError("activation_sha256_mismatch")
    expected_keys = {f"layer{paper_layer}" for paper_layer, _ in EXPECTED_LAYERS}
    try:
        with np.load(path, allow_pickle=False) as arrays:
            if set(arrays.files) != expected_keys:
                raise ArtifactValidationError("activation_layer_set_mismatch")
            shapes: dict[str, list[int]] = {}
            for key in sorted(expected_keys):
                array = arrays[key]
                if array.shape != EXPECTED_ARRAY_SHAPE:
                    raise ArtifactValidationError(f"{key}:activation_shape_mismatch")
                if array.dtype != np.dtype(np.float16):
                    raise ArtifactValidationError(f"{key}:activation_dtype_mismatch")
                if not np.isfinite(array).all():
                    raise ArtifactValidationError(f"{key}:non_finite_activation")
                shapes[key] = list(array.shape)
    except ArtifactValidationError:
        raise
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as error:
        raise ArtifactValidationError("activation_archive_corrupt") from error
    return actual_hash, shapes


def atomic_write_activations(path: Path, arrays: Mapping[str, np.ndarray]) -> str:
    expected_keys = {f"layer{paper_layer}" for paper_layer, _ in EXPECTED_LAYERS}
    if set(arrays) != expected_keys:
        raise ArtifactValidationError("activation_layer_set_mismatch")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b", prefix=f".{path.stem}-", suffix=".npz",
            dir=path.parent, delete=False,
        ) as stream:
            temp_path = Path(stream.name)
            np.savez(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        temp_hash, _ = validate_activation_file(temp_path)
        os.replace(temp_path, path)
        temp_path = None
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        final_hash, _ = validate_activation_file(path, temp_hash)
        return final_hash
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def is_resumable(
    record: Mapping[str, Any] | None,
    expected_provenance: Mapping[str, Any],
    activation_file: Path,
    source_audio_sha256: str,
) -> tuple[bool, str | None]:
    if record is None or record.get("status") != "COMPLETE":
        return False, "no_complete_ledger_record"
    for key, expected in expected_provenance.items():
        if record.get(key) != expected:
            return False, f"provenance_mismatch:{key}"
    if record.get("source_audio_sha256") != source_audio_sha256:
        return False, "provenance_mismatch:source_audio_sha256"
    if record.get("activation_file_path") != str(activation_file):
        return False, "provenance_mismatch:activation_file_path"
    expected_layers = {f"layer{paper_layer}" for paper_layer, _ in EXPECTED_LAYERS}
    expected_shapes = {key: list(EXPECTED_ARRAY_SHAPE) for key in expected_layers}
    if record.get("observed_hook_dtype") != "float32":
        return False, "provenance_mismatch:observed_hook_dtype"
    if record.get("persistent_storage_dtype") != "float16":
        return False, "provenance_mismatch:persistent_storage_dtype"
    if record.get("per_layer_shapes") != expected_shapes:
        return False, "provenance_mismatch:per_layer_shapes"
    if record.get("layer_hook_mapping") != {
        f"layer{paper_layer}": hook for paper_layer, hook in EXPECTED_LAYERS
    }:
        return False, "provenance_mismatch:layer_hook_mapping"
    expected_hash = record.get("activation_file_sha256")
    try:
        validate_activation_file(activation_file, expected_hash)
    except ArtifactValidationError as error:
        return False, str(error)
    return True, None


def new_track_record(
    track: Mapping[str, Any],
    audio_path: Path,
    output_path: Path,
    *,
    config: ExperimentConfig,
    manifest_sha256: str,
    capstone_commit: str | None,
    extraction_source_sha256: str,
    model_checkpoint_identity: str | None,
    wrapper_source_sha256: str,
) -> dict[str, Any]:
    return {
        "track_id": track["track_id"],
        "official_split": track["official_split"],
        "source_audio_path": str(audio_path),
        "source_audio_sha256": None,
        "preprocessing_parameters": config.preprocessing,
        "model_name": config.model_name,
        "model_checkpoint_identity": model_checkpoint_identity,
        "wrapper_source_sha256": wrapper_source_sha256,
        "upstream_musicdiscovery_commit": config.upstream_commit,
        "capstone_git_commit": capstone_commit,
        "compute_mode": config.compute_mode,
        "layer_hook_mapping": config.layer_mapping,
        "observed_hook_dtype": None,
        "persistent_storage_dtype": config.storage_dtype,
        "activation_file_path": str(output_path),
        "per_layer_shapes": {},
        "activation_file_sha256": None,
        "timing": {},
        "status": "IN_PROGRESS",
        "failure_stage": None,
        "failure_reason": None,
        "timestamp": utc_timestamp(),
        "protocol_config_identifier": config.identifier,
        "config_sha256": config.config_sha256,
        "protocol_sha256": config.protocol_sha256,
        "manifest_sha256": manifest_sha256,
        "extraction_source_sha256": extraction_source_sha256,
    }


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


class ExtractionLedger:
    """Transactional append-only per-track attempt history."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, timeout=60)
        self.connection.execute("PRAGMA synchronous = FULL")
        self.connection.execute("PRAGMA journal_mode = DELETE")
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS extraction_attempts (
                attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                track_id TEXT NOT NULL,
                status TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                record_json TEXT NOT NULL
            )"""
        )
        self.connection.execute(
            "CREATE INDEX IF NOT EXISTS attempts_by_track ON extraction_attempts(track_id, attempt_id)"
        )
        self.connection.commit()

    def latest(self, track_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            """SELECT record_json FROM extraction_attempts
               WHERE track_id = ? ORDER BY attempt_id DESC LIMIT 1""",
            (track_id,),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def append(self, record: Mapping[str, Any]) -> None:
        payload = json.dumps(record, sort_keys=True, allow_nan=False)
        with self.connection:
            self.connection.execute(
                """INSERT INTO extraction_attempts(track_id, status, timestamp, record_json)
                   VALUES (?, ?, ?, ?)""",
                (record["track_id"], record["status"], record["timestamp"], payload),
            )

    def count_status(self, status: str) -> int:
        row = self.connection.execute(
            "SELECT COUNT(*) FROM extraction_attempts WHERE status = ?", (status,)
        ).fetchone()
        return int(row[0])

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> ExtractionLedger:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def safe_output_root(output_root: Path, inputs: Sequence[Path]) -> Path:
    root = output_root.expanduser().resolve()
    if root == REPO or REPO in root.parents:
        raise ValueError("Activation outputs must be outside the source repository")
    for input_path in inputs:
        source = input_path.expanduser().resolve()
        if root == source or source in root.parents or root in source.parents:
            raise ValueError("Output root must not overlap manifest, config, protocol, or audio inputs")
    return root


def current_git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def file_signature(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return (
        stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
    )


def loaded_model_fingerprint(model: Any, torch: Any) -> str:
    """Hash the exact loaded model parameters and buffers without a full model copy."""
    digest = hashlib.sha256()
    state = model.model.state_dict()
    for name in sorted(state):
        tensor = state[name].detach().contiguous()
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(str(tensor.dtype).encode("ascii") + b"\0")
        digest.update(json.dumps(list(tensor.shape)).encode("ascii") + b"\0")
        raw = tensor.reshape(-1).view(torch.uint8).cpu().numpy()
        digest.update(memoryview(raw))
    return "state_dict_sha256:" + digest.hexdigest()


def decode_audio_excerpt(
    path: Path, config: ExperimentConfig
) -> tuple[np.ndarray, int]:
    import soundfile as sf

    with sf.SoundFile(path) as source:
        original_rate = source.samplerate
        source_frames = min(
            len(source), math.ceil((config.duration_seconds + 1.0) * original_rate)
        )
        audio = source.read(source_frames, dtype="float32", always_2d=True)
    if audio.size == 0:
        raise ValueError("empty_audio")
    return audio, original_rate


def preprocess_waveform(
    audio: np.ndarray, original_rate: int, config: ExperimentConfig
) -> np.ndarray:
    if not np.isfinite(audio).all():
        raise ValueError("non_finite_audio")
    mono = audio.mean(axis=1, dtype=np.float32)
    if original_rate == config.sample_rate_hz:
        resampled = mono
    else:
        from scipy.signal import resample_poly

        divisor = math.gcd(original_rate, config.sample_rate_hz)
        resampled = resample_poly(
            mono, config.sample_rate_hz // divisor, original_rate // divisor
        ).astype(np.float32, copy=False)
    if resampled.size > config.expected_samples:
        resampled = resampled[:config.expected_samples]
    elif resampled.size < config.expected_samples:
        resampled = np.pad(
            resampled, (0, config.expected_samples - resampled.size), mode="constant"
        )
    if resampled.shape != (config.expected_samples,) or not np.isfinite(resampled).all():
        raise ValueError("invalid_preprocessed_audio")
    return np.ascontiguousarray(resampled, dtype=np.float32)


def preprocess_audio(path: Path, config: ExperimentConfig) -> np.ndarray:
    audio, original_rate = decode_audio_excerpt(path, config)
    return preprocess_waveform(audio, original_rate, config)


class HookCapture:
    """Registers one hook per requested layer and collects one forward pass."""

    def __init__(self, model: Any, torch: Any):
        self.model = model
        self.torch = torch
        self.arrays: dict[str, np.ndarray] = {}
        self.observed_dtypes: set[str] = set()
        for paper_layer, hook_name in EXPECTED_LAYERS:
            if hook_name not in model.hook_dict:
                raise ValueError(f"Required hook is missing: {hook_name}")
            key = f"layer{paper_layer}"

            def capture(
                activation: Any,
                hook: Any,
                *,
                array_key: str = key,
                expected_hook_name: str = hook_name,
            ) -> None:
                if hook.name != expected_hook_name:
                    raise ValueError(f"Activation arrived from the wrong hook: {hook.name}")
                if array_key in self.arrays:
                    raise ValueError(f"Hook fired more than once: {array_key}")
                if tuple(activation.shape) != EXPECTED_HOOK_SHAPE:
                    raise ValueError(
                        f"{array_key}: expected hook shape {EXPECTED_HOOK_SHAPE}, "
                        f"received {tuple(activation.shape)}"
                    )
                dtype = str(activation.dtype).removeprefix("torch.")
                self.observed_dtypes.add(dtype)
                if dtype != "float32":
                    raise ValueError(f"{array_key}: expected float32 hook output, received {dtype}")
                if not bool(self.torch.isfinite(activation).all().item()):
                    raise ValueError(f"{array_key}: non-finite hook activation")
                array = activation.detach()[0].to(device="cpu").numpy()
                stored = array.astype(np.float16)
                if not np.isfinite(stored).all():
                    raise ValueError(f"{array_key}: non-finite float16 activation")
                self.arrays[array_key] = stored

            model.hook_dict[hook_name].add_hook(capture, dir="fwd")

    def run(self, waveform: np.ndarray) -> dict[str, np.ndarray]:
        self.arrays.clear()
        self.observed_dtypes.clear()
        tensor = self.torch.from_numpy(waveform).reshape(1, -1).to("cuda")
        with self.torch.inference_mode():
            self.model(tensor)
        expected_keys = {f"layer{paper_layer}" for paper_layer, _ in EXPECTED_LAYERS}
        if set(self.arrays) != expected_keys:
            raise ValueError("Forward pass did not capture every requested layer")
        if self.observed_dtypes != {"float32"}:
            raise ValueError("Observed hook dtype set does not match the validated V1 setup")
        return dict(self.arrays)


def _record_failure(
    record: dict[str, Any],
    ledger: ExtractionLedger,
    stage: str,
    error: Exception,
    started: float,
) -> None:
    record["status"] = "FAILED"
    record["failure_stage"] = stage
    record["failure_reason"] = f"{type(error).__name__}: {error}"
    record["timing"]["total_seconds"] = time.monotonic() - started
    record["timestamp"] = utc_timestamp()
    ledger.append(record)


def extract_tracks(
    manifest: Mapping[str, Any],
    manifest_sha256: str,
    audio_root: Path,
    output_root: Path,
    config: ExperimentConfig,
) -> dict[str, dict[str, int]]:
    import torch
    from sae_components.musicgen_hooked import HookedMusicGen

    if not torch.cuda.is_available():
        raise RuntimeError("Experiment V1 extraction requires CUDA; no fallback is permitted")
    audio_root = audio_root.expanduser().resolve()
    if not audio_root.is_dir():
        raise ValueError("Audio root must be an existing directory")
    output_root = safe_output_root(
        output_root, [audio_root, Path(manifest["_snapshot_path"]), REPO]
    )
    output_root.mkdir(parents=True, exist_ok=True)

    model = HookedMusicGen(model_name=config.model_name, device="cuda")
    model.eval()
    checkpoint_identity = loaded_model_fingerprint(model, torch)
    capture = HookCapture(model, torch)
    capstone_commit = current_git_commit()
    extractor_sha256 = sha256_file(Path(__file__).resolve())
    wrapper_sha256 = sha256_file(REPO / "sae_components" / "musicgen_hooked.py")
    compatible_provenance = {
        **config.provenance,
        "model_checkpoint_identity": checkpoint_identity,
        "wrapper_source_sha256": wrapper_sha256,
        "extraction_source_sha256": extractor_sha256,
    }
    if capstone_commit is not None:
        compatible_provenance["capstone_git_commit"] = capstone_commit
    totals: dict[str, dict[str, int]] = {
        split: {
            "requested": 0, "processed": 0, "completed": 0, "failed": 0, "resumed": 0
        }
        for split in EXPECTED_SPLITS
    }
    database = output_root / LEDGER_NAME

    with ExtractionLedger(database) as ledger:
        for track in manifest["tracks"]:
            track_id = track["track_id"]
            official_split = track["official_split"]
            split_totals = totals[official_split]
            split_totals["requested"] += 1
            source = audio_root / track_id[:3] / f"{track_id}.mp3"
            destination = activation_path(output_root, official_split, track_id)
            record = new_track_record(
                track, source, destination, config=config,
                manifest_sha256=manifest_sha256,
                capstone_commit=capstone_commit,
                extraction_source_sha256=extractor_sha256,
                model_checkpoint_identity=checkpoint_identity,
                wrapper_source_sha256=wrapper_sha256,
            )
            started = time.monotonic()
            try:
                source_signature = file_signature(source)
                record["source_audio_sha256"] = sha256_file(source)
                if file_signature(source) != source_signature:
                    raise OSError("Source audio changed during hashing")
                manifest_audio_hash = track.get("audio_sha256")
                if (manifest_audio_hash is not None
                        and manifest_audio_hash != record["source_audio_sha256"]):
                    raise ValueError("source_audio_sha256_mismatch_with_manifest")
            except Exception as error:
                record["timing"]["audio_hash_seconds"] = time.monotonic() - started
                _record_failure(record, ledger, "audio_hash", error, started)
                split_totals["processed"] += 1
                split_totals["failed"] += 1
                print(
                    f"FAILED {track_id} ({official_split}) at audio_hash: "
                    f"{type(error).__name__}: {error}",
                    flush=True,
                )
                continue
            record["timing"]["audio_hash_seconds"] = time.monotonic() - started

            latest = ledger.latest(track_id)
            resumable, reason = is_resumable(
                latest, compatible_provenance, destination, record["source_audio_sha256"]
            )
            if resumable:
                split_totals["completed"] += 1
                split_totals["resumed"] += 1
                continue
            if latest is not None and latest.get("status") == "COMPLETE":
                invalid = dict(latest)
                invalid["status"] = "FAILED"
                invalid["failure_stage"] = "resume_validation"
                invalid["failure_reason"] = reason
                invalid["detected_source_audio_sha256"] = record["source_audio_sha256"]
                invalid["timestamp"] = utc_timestamp()
                ledger.append(invalid)
                print(
                    f"RETRY {track_id} ({official_split}): invalid cached artifact "
                    f"or provenance ({reason})",
                    flush=True,
                )

            record["timestamp"] = utc_timestamp()
            ledger.append(record)
            split_totals["processed"] += 1
            stage = "decode"
            try:
                stage_started = time.monotonic()
                decoded_audio, original_rate = decode_audio_excerpt(source, config)
                record["timing"]["decode_seconds"] = time.monotonic() - stage_started
                if file_signature(source) != source_signature:
                    raise OSError("Source audio changed during decoding")

                stage = "preprocess"
                stage_started = time.monotonic()
                waveform = preprocess_waveform(decoded_audio, original_rate, config)
                record["timing"]["preprocess_seconds"] = time.monotonic() - stage_started
                stage = "inference"
                stage_started = time.monotonic()
                arrays = capture.run(waveform)
                record["timing"]["inference_seconds"] = time.monotonic() - stage_started
                record["observed_hook_dtype"] = "float32"
                record["per_layer_shapes"] = {
                    key: list(value.shape) for key, value in arrays.items()
                }

                stage = "save"
                stage_started = time.monotonic()
                try:
                    file_hash = atomic_write_activations(destination, arrays)
                except ArtifactValidationError:
                    stage = "validation"
                    raise
                record["timing"]["save_seconds"] = time.monotonic() - stage_started

                stage = "validation"
                validated_hash, shapes = validate_activation_file(destination, file_hash)
                if validated_hash != file_hash or shapes != record["per_layer_shapes"]:
                    raise ArtifactValidationError("post_write_validation_mismatch")

                record["activation_file_sha256"] = file_hash
                record["per_layer_shapes"] = shapes
                record["status"] = "COMPLETE"
                record["failure_stage"] = None
                record["failure_reason"] = None
                record["timing"]["total_seconds"] = time.monotonic() - started
                record["timestamp"] = utc_timestamp()
                ledger.append(record)
                split_totals["completed"] += 1
            except Exception as error:
                _record_failure(record, ledger, stage, error, started)
                split_totals["failed"] += 1
                print(
                    f"FAILED {track_id} ({official_split}) at {stage}: "
                    f"{type(error).__name__}: {error}",
                    flush=True,
                )
    return totals


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Canonical fma-small-*.json snapshot")
    parser.add_argument("--audio-root", type=Path, required=True, help="Official FMA layout root containing NNN/NNNNNN.mp3")
    parser.add_argument("--output-root", type=Path, required=True, help="Activation and extraction-ledger root")
    parser.add_argument("--config", type=Path, required=True, help="Frozen Experiment V1 YAML config")
    args = parser.parse_args(argv)

    manifest_path = args.manifest.expanduser().resolve()
    config_path = args.config.expanduser().resolve()
    manifest, manifest_hash = load_canonical_manifest(manifest_path)
    manifest["_snapshot_path"] = str(manifest_path)
    config = load_experiment_config(config_path)
    root = safe_output_root(
        args.output_root,
        [manifest_path, args.audio_root, config_path, PROTOCOL_PATH],
    )
    result = extract_tracks(
        manifest, manifest_hash, args.audio_root, root, config
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
