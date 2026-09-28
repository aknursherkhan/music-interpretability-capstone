"""Build an official FMA subset inventory without downloading or filtering tracks."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

REPO = Path(__file__).resolve().parents[1]
SOURCE = "https://os.unil.cloud.switch.ch/fma/"
# These are release invariants, never a source of track membership or new splits.
SPLITS = {"training": 6400, "validation": 800, "test": 800}
SUBSET_SPLITS = {
    "small": SPLITS,
    "medium": {"training": 19922, "validation": 2505, "test": 2573},
}
SUBSET_LABELS = {"small": {"small"}, "medium": {"small", "medium"}}
REVIEWED_METADATA_SHA256 = "f73260fd112b8cd42bcd4f7c8918fc66b19d9d4c7b97f4faedce524b59e95d6b"
OBSERVATION_DEFAULTS = dict(
    local_audio_path=None, download_status="not_checked", decode_status="not_attempted",
    original_duration_seconds=None, sample_rate_hz=None, channels=None,
    validation_status="not_checked", failure_reason=None, audio_sha256=None,
)
FIELDS = {
    "track_id", "official_split", "artist_id", "genre_top", "metadata_duration_seconds",
    "source_archive", "archive_member", "local_audio_path", "download_status",
    "decode_status", "original_duration_seconds", "sample_rate_hz", "channels",
    "validation_status", "failure_reason", "audio_sha256",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_population(path, *, subset="small"):
    """Parse the official two-level CSV header; never infer membership from audio."""
    if subset not in SUBSET_LABELS:
        raise ValueError(f"Unsupported FMA subset: {subset}")
    required = [("set", "subset"), ("set", "split"), ("artist", "id"),
                ("track", "genre_top"), ("track", "duration")]
    rows, seen = [], set()
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        try:
            top, bottom, index = next(reader), next(reader), next(reader)
        except StopIteration as error:
            raise ValueError("Missing official FMA CSV headers") from error
        columns = list(zip(top, bottom))
        if (len(top) != len(bottom) or len(set(columns)) != len(columns)
                or not index or index[0] != "track_id"
                or any(column not in columns for column in required)):
            raise ValueError("Invalid official FMA CSV headers")
        for line, values in enumerate(reader, 4):
            if len(values) != len(columns):
                raise ValueError(f"Malformed metadata row {line}")
            record = dict(zip(columns, values))
            label = record[("set", "subset")]
            if label not in {"small", "medium", "large"}:
                raise ValueError(f"Invalid subset label at row {line}: {label!r}")
            if label not in SUBSET_LABELS[subset]:
                continue
            raw_id = values[0]
            if not re.fullmatch(r"[0-9]{1,6}", raw_id) or int(raw_id) <= 0:
                raise ValueError(f"Invalid track ID at row {line}")
            tid = f"{int(raw_id):06d}"
            if tid in seen:
                raise ValueError(f"Duplicate track ID: {tid}")
            seen.add(tid)
            artist = record[("artist", "id")]
            if not artist.isascii() or not artist.isdigit() or int(artist) <= 0:
                raise ValueError(f"Missing/invalid artist ID: {tid}")
            duration = record[("track", "duration")]
            duration = float(duration) if duration else None
            if duration is not None and (not math.isfinite(duration) or duration < 0):
                raise ValueError(f"Invalid metadata duration: {tid}")
            rows.append(dict(
                track_id=tid, official_split=record[("set", "split")],
                artist_id=int(artist), genre_top=record[("track", "genre_top")],
                metadata_duration_seconds=duration,
                source_archive=SOURCE + f"fma_{subset}.zip",
                archive_member=f"fma_{subset}/{tid[:3]}/{tid}.mp3",
                **OBSERVATION_DEFAULTS,
            ))
    rows.sort(key=lambda row: row["track_id"])
    validate_rows(rows, subset=subset)
    return rows


def validate_rows(rows, *, subset="small", require_population=True):
    """Validate schema, status consistency, uniqueness, order and official boundaries."""
    if subset not in SUBSET_SPLITS:
        raise ValueError(f"Unsupported FMA subset: {subset}")
    ids, artists = [], {}
    for row in rows:
        if set(row) != FIELDS:
            raise ValueError("Manifest row schema mismatch")
        tid = row["track_id"]
        if not isinstance(tid, str) or not re.fullmatch(r"[0-9]{6}", tid) or int(tid) == 0:
            raise ValueError("Invalid track_id")
        ids.append(tid)
        split, artist = row["official_split"], row["artist_id"]
        if split not in SPLITS or type(artist) is not int or artist <= 0:
            raise ValueError(f"Invalid split/artist: {tid}")
        if artist in artists and artists[artist] != split:
            raise ValueError(f"Artist overlaps official splits: {artist}")
        artists[artist] = split
        if not isinstance(row["genre_top"], str) or not row["genre_top"].strip():
            raise ValueError(f"Missing genre_top: {tid}")
        if (row["source_archive"] != SOURCE + f"fma_{subset}.zip"
                or row["archive_member"] != f"fma_{subset}/{tid[:3]}/{tid}.mp3"):
            raise ValueError("Invalid source identity")
        for key in ("metadata_duration_seconds", "original_duration_seconds"):
            value = row[key]
            if value is not None and (type(value) not in (int, float)
                                      or not math.isfinite(value) or value < 0):
                raise ValueError(f"Invalid {key}")
        for key in ("sample_rate_hz", "channels"):
            value = row[key]
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"Invalid {key}")
        audio_hash = row["audio_sha256"]
        if audio_hash is not None and (not isinstance(audio_hash, str)
                                      or not re.fullmatch(r"[0-9a-f]{64}", audio_hash)):
            raise ValueError("Invalid audio_sha256")
        path = row["local_audio_path"]
        if path is not None and (not isinstance(path, str) or not Path(path).is_absolute()):
            raise ValueError("Invalid local_audio_path")
        state = (row["download_status"], row["decode_status"], row["validation_status"])
        allowed = {
            ("not_checked", "not_attempted", "not_checked"),
            ("missing", "not_attempted", "failed"),
            ("read_error", "not_attempted", "failed"),
            ("present", "not_attempted", "not_checked"),
            ("present", "failed", "failed"),
            ("present", "passed", "passed"),
        }
        if state not in allowed:
            raise ValueError("Inconsistent status fields")
        reason = row["failure_reason"]
        if row["validation_status"] == "failed":
            if not isinstance(reason, str) or not reason:
                raise ValueError("Failure requires a reason")
        elif reason is not None:
            raise ValueError("Non-failure has a failure reason")
        if row["download_status"] == "present" and (path is None or audio_hash is None):
            raise ValueError("Present audio requires path and hash")
        if row["download_status"] != "present" and audio_hash is not None:
            raise ValueError("Unavailable audio cannot have a current hash")
        if row["download_status"] in {"missing", "not_checked"} and path is not None:
            raise ValueError("Unobserved audio cannot have a local path")
        properties = ("original_duration_seconds", "sample_rate_hz", "channels")
        if row["decode_status"] != "passed" and any(row[k] is not None for k in properties):
            raise ValueError("Undecoded audio cannot have measured properties")
        if row["decode_status"] == "passed" and row["original_duration_seconds"] == 0:
            raise ValueError("Decoded audio cannot be empty")
        if row["decode_status"] == "passed" and any(
            row[k] is None for k in ("original_duration_seconds", "sample_rate_hz", "channels")
        ):
            raise ValueError("Decoded audio requires measured properties")
    if ids != sorted(set(ids)):
        raise ValueError("Track IDs must be unique and sorted")
    if require_population and Counter(row["official_split"] for row in rows) != SUBSET_SPLITS[subset]:
        raise ValueError(f"Expected official FMA-{subset} counts: {SUBSET_SPLITS[subset]}")


def decode_audio(path):
    """Read every frame in bounded blocks; report native properties, no preprocessing."""
    import numpy as np
    import soundfile as sf

    with sf.SoundFile(path) as audio:
        rate, channels, declared = audio.samplerate, audio.channels, len(audio)
        frames = 0
        for block in audio.blocks(blocksize=65536, dtype="float32", always_2d=True):
            if not np.isfinite(block).all():
                raise ValueError("non_finite_audio")
            frames += len(block)
        if frames == 0 or frames != declared:
            raise ValueError("empty_or_incomplete_decode")
    return dict(original_duration_seconds=frames / rate, sample_rate_hz=rate, channels=channels)


def inspect_audio(rows, audio_root=None, *, decode=False, layout="official"):
    """Return all rows, including failures; refresh observations on every run."""
    if decode and audio_root is None:
        raise ValueError("Decoding requires an audio root")
    if layout not in {"official", "flat"}:
        raise ValueError("Unsupported audio layout")
    root = Path(audio_root).expanduser().resolve() if audio_root is not None else None
    if root is not None and not root.is_dir():
        raise ValueError("Audio root must be an existing directory")
    result = []
    for original in rows:
        row = dict(original, **OBSERVATION_DEFAULTS)
        result.append(row)
        if root is None:
            continue
        tid = row["track_id"]
        path = root / tid[:3] / f"{tid}.mp3" if layout == "official" else root / f"{tid}.mp3"
        try:
            if not path.is_file():
                row.update(download_status="missing", validation_status="failed",
                           failure_reason="audio_missing")
                continue
            row["local_audio_path"] = str(path)
            before = path.stat()
            row["audio_sha256"] = sha256(path)
            row["download_status"] = "present"
        except OSError:
            row.update(download_status="read_error", validation_status="failed",
                       failure_reason="audio_read_error", audio_sha256=None)
            continue
        if decode:
            try:
                row.update(decode_audio(path))
                row.update(decode_status="passed", validation_status="passed")
            except (OSError, RuntimeError, ValueError) as error:
                row.update(decode_status="failed", validation_status="failed",
                           failure_reason=(str(error) if str(error) in {"non_finite_audio",
                           "empty_or_incomplete_decode"} else f"decode_error:{type(error).__name__}"))
        try:
            after = path.stat()
            if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns,
                before.st_ctime_ns) != (after.st_dev, after.st_ino, after.st_size,
                                      after.st_mtime_ns, after.st_ctime_ns):
                raise OSError("Audio changed during inspection")
        except OSError:
            row.update(download_status="read_error", decode_status="not_attempted",
                       validation_status="failed", failure_reason="audio_changed_during_inspection",
                       audio_sha256=None, original_duration_seconds=None,
                       sample_rate_hz=None, channels=None)
    return result


def build_manifest(metadata, audio_root=None, *, subset="small", decode=False, layout="official"):
    metadata = Path(metadata).expanduser().resolve()
    before = sha256(metadata)
    # Reconcile the whole population before touching audio.
    rows = load_population(metadata, subset=subset)
    if sha256(metadata) != before:
        raise ValueError("Metadata changed while reading")
    decoder = None
    if decode:
        import numpy as np
        import soundfile as sf
        decoder = {"soundfile": sf.__version__, "libsndfile": sf.__libsndfile_version__,
                   "numpy": np.__version__}
    rows = inspect_audio(rows, audio_root, decode=decode, layout=layout)
    validate_rows(rows, subset=subset)
    return {"schema_version": 1, "dataset": f"fma-{subset}",
            "builder_sha256": sha256(Path(__file__)),
            "metadata": {"path": str(metadata), "sha256": before,
                         "source_archive": SOURCE + "fma_metadata.zip",
                         "archive_member": "fma_metadata/tracks.csv",
                         "matches_reviewed_copy": before == REVIEWED_METADATA_SHA256},
            "inspection": {"audio_root": str(Path(audio_root).expanduser().resolve())
                           if audio_root is not None else None,
                           "layout": layout, "decoder": decoder},
            "split_counts": dict(sorted(Counter(r["official_split"] for r in rows).items())),
            "tracks": rows}


def write_snapshot(manifest, output_dir):
    """Publish a content-addressed JSON snapshot; prior observations remain intact."""
    datasets = {f"fma-{subset}": subset for subset in SUBSET_LABELS}
    if manifest["dataset"] not in datasets:
        raise ValueError("Unsupported manifest dataset")
    validate_rows(manifest["tracks"], subset=datasets[manifest["dataset"]])
    if manifest["split_counts"] != dict(Counter(r["official_split"] for r in manifest["tracks"])):
        raise ValueError("Manifest split counts do not match tracks")
    output_dir = Path(output_dir).expanduser().resolve()
    inputs = [Path(manifest["metadata"]["path"]).resolve()]
    if manifest["inspection"]["audio_root"]:
        inputs.append(Path(manifest["inspection"]["audio_root"]).resolve())
    if output_dir == REPO or REPO in output_dir.parents:
        raise ValueError("Store manifests outside the source repository")
    if any(output_dir == p or p in output_dir.parents or output_dir in p.parents for p in inputs):
        raise ValueError("Store manifests separately from metadata and audio inputs")
    payload = (json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / (manifest["dataset"] + "-" + hashlib.sha256(payload).hexdigest() + ".json")
    with tempfile.NamedTemporaryFile(dir=output_dir, prefix=".manifest-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        # Atomic creation without overwriting another completed observation.
        try:
            os.link(temporary, destination)
        except FileExistsError:
            if destination.read_bytes() != payload:
                raise ValueError("Existing snapshot has invalid content")
        directory_fd = os.open(output_dir, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", choices=tuple(SUBSET_LABELS), default="small",
                        help="Official nested subset (default: small)")
    parser.add_argument("--metadata", type=Path, required=True, help="Official tracks.csv")
    parser.add_argument("--audio-root", type=Path, help="Directory containing NNN/NNNNNN.mp3")
    parser.add_argument("--layout", choices=("official", "flat"), default="official")
    parser.add_argument("--decode", action="store_true", help="Decode all available source frames")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.decode and args.audio_root is None:
        parser.error("--decode requires --audio-root")
    manifest = build_manifest(args.metadata, args.audio_root, subset=args.subset,
                              decode=args.decode, layout=args.layout)
    print(write_snapshot(manifest, args.output_dir))
    print(json.dumps({"splits": manifest["split_counts"], "validation": dict(Counter(
        r["validation_status"] for r in manifest["tracks"]))}, sort_keys=True))


if __name__ == "__main__":
    main()
