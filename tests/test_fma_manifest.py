"""Offline regression tests; official metadata integration runs when available."""
import copy
import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from capstone import fma_manifest as fma

HEADERS = [("", ""), ("set", "subset"), ("set", "split"), ("artist", "id"),
           ("track", "genre_top"), ("track", "duration")]


def fixture(path, rows=None):
    if rows is None:
        rows = []
        tid = 1
        for split, count in fma.SPLITS.items():
            for _ in range(count):
                rows.append([tid, "small", split, tid, "Rock", 123])
                tid += 1
        rows.reverse()  # Input order must have no effect on output order.
        rows.append([9000, "medium", "training", 9000, "Jazz", 456])
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([h[0] for h in HEADERS])
        writer.writerow([h[1] for h in HEADERS])
        writer.writerow(["track_id"] + [""] * (len(HEADERS) - 1))
        writer.writerows(rows)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.metadata = self.root / "input" / "tracks.csv"
        self.metadata.parent.mkdir()
        fixture(self.metadata)
        self.audio = self.root / "audio"
        self.audio.mkdir()
        self.rows = fma.load_population(self.metadata)

    def test_population_order_and_official_names(self):
        self.assertEqual(len(self.rows), 8000)
        self.assertEqual(self.rows[0]["track_id"], "000001")
        self.assertEqual(self.rows[-1]["track_id"], "008000")
        self.assertEqual(self.rows[0]["official_split"], "training")
        self.assertEqual(self.rows[0]["metadata_duration_seconds"], 123)
        self.assertIsNone(self.rows[0]["original_duration_seconds"])
        self.assertEqual(self.rows, fma.load_population(self.metadata))

    def test_invalid_metadata(self):
        cases = [
            [[1, "small", "train", 1, "Rock", 3]],
            [[1, "small", "training", "", "Rock", 3]],
            [[1, "small", "training", 1, "", 3]],
            [[1, "small", "training", 1, "Rock", "nan"]],
            [["../x", "small", "training", 1, "Rock", 3]],
            [[1, "small", "training", 1, "Rock", 3]] * 2,
            [[1, "small", "training", 1, "Rock", 3],
             [2, "small", "test", 1, "Rock", 3]],
            [[1, "small", "training", 1, "Rock", 3]],  # Incomplete population.
        ]
        for rows in cases:
            with self.subTest(rows=rows):
                fixture(self.metadata, rows)
                with self.assertRaises(ValueError):
                    fma.load_population(self.metadata)
        self.metadata.write_text("not,official\n")
        with self.assertRaises(ValueError):
            fma.load_population(self.metadata)

    def test_preserves_missing_and_corrupt_rows(self):
        directory = self.audio / "000"
        directory.mkdir()
        bad = directory / "000001.mp3"
        bad.write_bytes(b"not an audio file")
        result = fma.inspect_audio(self.rows, self.audio, decode=True)
        fma.validate_rows(result)
        self.assertEqual(len(result), 8000)
        self.assertEqual(result[0]["decode_status"], "failed")
        self.assertEqual(result[0]["audio_sha256"], fma.sha256(bad))
        self.assertEqual(result[1]["failure_reason"], "audio_missing")
        self.assertEqual([r["official_split"] for r in result],
                         [r["official_split"] for r in self.rows])
        self.assertEqual(self.rows[0]["download_status"], "not_checked")

    def test_full_native_decode_including_short_and_silent_audio(self):
        import numpy as np
        import soundfile as sf
        path = self.audio / "000001.mp3"
        # A WAV container at the expected path exercises the decoder without MP3 encoding.
        sf.write(path, np.zeros((4000, 2)), 8000, format="WAV")
        result = fma.inspect_audio(self.rows, self.audio, decode=True, layout="flat")
        fma.validate_rows(result)
        self.assertEqual(result[0]["validation_status"], "passed")
        self.assertEqual(result[0]["original_duration_seconds"], 0.5)
        self.assertEqual(result[0]["sample_rate_hz"], 8000)
        self.assertEqual(result[0]["channels"], 2)
        sf.write(path, np.full((20, 1), np.nan), 8000, format="WAV", subtype="FLOAT")
        self.assertEqual(fma.inspect_audio(self.rows, self.audio, decode=True,
                                          layout="flat")[0]["decode_status"], "failed")

    def test_reinspection_clears_old_observations(self):
        failed = fma.inspect_audio(self.rows, self.audio)
        fresh = fma.inspect_audio(failed)
        self.assertEqual(fresh, self.rows)

    def test_read_error_and_mutation_are_preserved(self):
        path = self.audio / "000001.mp3"
        path.write_bytes(b"test")
        with patch.object(fma, "sha256", side_effect=PermissionError):
            rows = fma.inspect_audio(self.rows, self.audio, layout="flat")
        self.assertEqual(rows[0]["download_status"], "read_error")
        def change_file(path):
            path.write_bytes(b"changed file")
            return dict(original_duration_seconds=1, sample_rate_hz=8000, channels=1)
        with patch.object(fma, "decode_audio", side_effect=change_file):
            rows = fma.inspect_audio(self.rows, self.audio, decode=True, layout="flat")
        self.assertEqual(rows[0]["failure_reason"], "audio_changed_during_inspection")
        self.assertIsNone(rows[0]["audio_sha256"])
        fma.validate_rows(rows)

    def test_schema_validation(self):
        for key, value in [("official_split", "train"), ("track_id", "1"),
                           ("artist_id", None), ("audio_sha256", "bad"),
                           ("sample_rate_hz", -1), ("channels", True),
                           ("validation_status", "passed"), ("genre_top", ""),
                           ("original_duration_seconds", float("nan")),
                           ("archive_member", "../other.mp3"),
                           ("local_audio_path", "relative.mp3")]:
            with self.subTest(key=key):
                row = dict(self.rows[0], **{key: value})
                with self.assertRaises(ValueError):
                    fma.validate_rows([row], require_population=False)
        row = dict(self.rows[0], unexpected=1)
        with self.assertRaises(ValueError):
            fma.validate_rows([row], require_population=False)
        with self.assertRaises(ValueError):
            fma.validate_rows(list(reversed(self.rows)))
        with self.assertRaises(ValueError):
            fma.validate_rows([self.rows[0], self.rows[0]], require_population=False)

    def test_deterministic_snapshot_and_failure_history(self):
        manifest = fma.build_manifest(self.metadata, self.audio)
        output = self.root / "manifests"
        first = fma.write_snapshot(manifest, output)
        self.assertEqual(first, fma.write_snapshot(fma.build_manifest(self.metadata, self.audio), output))
        self.assertEqual(json.loads(first.read_text()), manifest)
        (self.audio / "000").mkdir()
        (self.audio / "000/000001.mp3").write_bytes(b"present but not decoded")
        second = fma.write_snapshot(fma.build_manifest(self.metadata, self.audio), output)
        self.assertNotEqual(first, second)
        self.assertEqual(json.loads(first.read_text())["tracks"][0]["download_status"], "missing")
        self.assertEqual(len(list(output.glob("*.json"))), 2)
        self.assertFalse(list(output.glob(".manifest-*")))

    def test_interrupted_publication_preserves_completed_snapshot(self):
        manifest = fma.build_manifest(self.metadata)
        output = self.root / "manifests"
        existing = fma.write_snapshot(manifest, output)
        changed = copy.deepcopy(manifest)
        changed["inspection"]["layout"] = "flat"
        with patch.object(fma.os, "link", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                fma.write_snapshot(changed, output)
        self.assertEqual(json.loads(existing.read_text()), manifest)
        self.assertEqual(list(output.iterdir()), [existing])
        existing.write_text("corrupt")
        with self.assertRaises(ValueError):
            fma.write_snapshot(manifest, output)

    def test_output_and_configuration_guards(self):
        manifest = fma.build_manifest(self.metadata, self.audio)
        for output in (fma.REPO / "outputs", self.metadata.parent, self.audio / "manifests"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                fma.write_snapshot(manifest, output)
        with self.assertRaises(ValueError):
            fma.inspect_audio(self.rows, decode=True)
        with self.assertRaises(ValueError):
            fma.inspect_audio(self.rows, self.root / "nonexistent")
        with patch.object(fma, "sha256", side_effect=["a", "b"]):
            with self.assertRaises(ValueError):
                fma.build_manifest(self.metadata)


class MediumManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.metadata = self.root / "input" / "tracks.csv"
        self.metadata.parent.mkdir()
        self.audio = self.root / "audio"
        self.audio.mkdir()
        self.records = []
        tid = 1
        # Independent expected release counts; small is nested inside medium.
        for label, counts in [("small", (6400, 800, 800)),
                              ("medium", (13522, 1705, 1773))]:
            for split, count in zip(("training", "validation", "test"), counts):
                for _ in range(count):
                    self.records.append([tid, label, split, tid, "Rock", 123])
                    tid += 1
        self.records.append([99999, "large", "training", 99999, "", 456])
        fixture(self.metadata, list(reversed(self.records)))

    def test_nested_membership_splits_and_archive_identity(self):
        small = fma.load_population(self.metadata)
        self.assertEqual(small, fma.load_population(self.metadata, subset="small"))
        medium = fma.load_population(self.metadata, subset="medium")
        self.assertEqual(len(small), 8000)
        self.assertEqual(len(medium), 25000)
        expected = {f"{r[0]:06d}": (r[2], r[3]) for r in self.records if r[1] != "large"}
        self.assertEqual({r["track_id"]: (r["official_split"], r["artist_id"])
                          for r in medium}, expected)
        self.assertEqual({r["track_id"] for r in small},
                         {r["track_id"] for r in medium[:8000]})
        self.assertEqual(fma.Counter(r["official_split"] for r in medium),
                         {"training": 19922, "validation": 2505, "test": 2573})
        for row in medium:
            tid = row["track_id"]
            self.assertEqual(row["source_archive"], fma.SOURCE + "fma_medium.zip")
            self.assertEqual(row["archive_member"], f"fma_medium/{tid[:3]}/{tid}.mp3")
            self.assertEqual(row["download_status"], "not_checked")
            self.assertEqual(row["decode_status"], "not_attempted")
            self.assertIsNone(row["audio_sha256"])

    def test_population_guards(self):
        cases = []
        for index, column, value in [(8000, 1, "unknown"), (8000, 2, "train"),
                                      (8000, 2, "test"), (8000, 0, 1),
                                      (24999, 3, 1)]:
            records = copy.deepcopy(self.records)
            records[index][column] = value
            cases.append(records)
        cases.append(self.records[:-2])  # A missing track is not silently accepted.
        for records in cases:
            with self.subTest(changed=records[8000]):
                fixture(self.metadata, records)
                with self.assertRaises(ValueError):
                    fma.load_population(self.metadata, subset="medium")
        for subset in ("large", "full", "Medium", ""):
            with self.subTest(subset=subset), self.assertRaises(ValueError):
                fma.load_population(self.metadata, subset=subset)
            with self.assertRaises(ValueError):
                fma.validate_rows([], subset=subset)

    def test_deterministic_metadata_snapshot_and_envelope_guards(self):
        manifest = fma.build_manifest(self.metadata, subset="medium")
        output = self.root / "manifests"
        first = fma.write_snapshot(manifest, output)
        second = fma.write_snapshot(fma.build_manifest(self.metadata, subset="medium"), output)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(first.read_text()), manifest)
        self.assertEqual(first.name, "fma-medium-" + fma.sha256(first) + ".json")
        self.assertEqual(manifest["metadata"]["sha256"], fma.sha256(self.metadata))
        self.assertEqual(manifest["builder_sha256"], fma.sha256(fma.__file__))
        self.assertIsNone(manifest["inspection"]["audio_root"])
        self.assertIsNone(manifest["inspection"]["decoder"])
        fixture(self.metadata, self.records)  # Row order changes input hash, not population.
        reordered = fma.build_manifest(self.metadata, subset="medium")
        self.assertEqual(manifest["tracks"], reordered["tracks"])
        self.assertNotEqual(manifest["metadata"]["sha256"], reordered["metadata"]["sha256"])
        for field, value in [("dataset", "fma-small"), ("dataset", "fma-large"),
                             ("split_counts", {"training": 25000})]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                fma.write_snapshot(dict(manifest, **{field: value}), output)

    def test_failure_retention_and_history(self):
        bad = self.audio / "008001.mp3"  # A medium-only track.
        bad.write_bytes(b"corrupt audio")
        manifest = fma.build_manifest(self.metadata, self.audio, subset="medium",
                                      decode=True, layout="flat")
        rows = manifest["tracks"]
        self.assertEqual(len(rows), 25000)
        self.assertEqual(rows[8000]["decode_status"], "failed")
        self.assertEqual(rows[8000]["audio_sha256"], fma.sha256(bad))
        self.assertEqual(rows[8001]["failure_reason"], "audio_missing")
        expected = fma.load_population(self.metadata, subset="medium")
        self.assertEqual([(r["track_id"], r["official_split"]) for r in rows],
                         [(r["track_id"], r["official_split"]) for r in expected])
        output = self.root / "manifests"
        first = fma.write_snapshot(manifest, output)
        bad.unlink()
        second = fma.write_snapshot(fma.build_manifest(self.metadata, self.audio,
            subset="medium", decode=True, layout="flat"), output)
        self.assertNotEqual(first, second)
        self.assertEqual(json.loads(first.read_text())["tracks"][8000]["decode_status"], "failed")

    def test_cli_subset_and_default(self):
        for flags, expected in [([], "small"), (["--subset", "medium"], "medium")]:
            with patch.object(fma, "build_manifest", return_value={"split_counts": {}, "tracks": []}) as build, \
                    patch.object(fma, "write_snapshot"), patch("sys.stdout", new_callable=io.StringIO):
                fma.main(["--metadata", str(self.metadata), "--output-dir", str(self.root / "out")] + flags)
            self.assertEqual(build.call_args.kwargs["subset"], expected)
        with patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
            fma.main(["--metadata", str(self.metadata), "--output-dir", str(self.root), "--subset", "large"])


class OfficialMetadataTests(unittest.TestCase):
    def test_local_official_populations(self):
        path = Path(os.environ.get("FMA_TRACKS_CSV", str(
            fma.REPO / "experiments/hf_sae_verified/tracks.csv")))
        if not path.is_file():
            if "FMA_TRACKS_CSV" in os.environ:
                self.fail("FMA_TRACKS_CSV was set but the file is missing")
            self.skipTest("Official tracks.csv is local ignored data; set FMA_TRACKS_CSV")
        self.assertEqual(fma.sha256(path), fma.REVIEWED_METADATA_SHA256)
        # Independently compare every selected ID/split/artist/genre with the CSV.
        expected = {"small": {}, "medium": {}}
        with path.open(newline="") as stream:
            reader = csv.reader(stream)
            header = list(zip(next(reader), next(reader)))
            next(reader)
            subset, split, artist, genre = [header.index(k) for k in
                [("set", "subset"), ("set", "split"), ("artist", "id"), ("track", "genre_top")]]
            for r in reader:
                for name, labels in [("small", {"small"}), ("medium", {"small", "medium"})]:
                    if r[subset] in labels:
                        expected[name][f"{int(r[0]):06d}"] = (r[split], int(r[artist]), r[genre])
        populations = {}
        for name, counts in [("small", {"training": 6400, "validation": 800, "test": 800}),
                             ("medium", {"training": 19922, "validation": 2505, "test": 2573})]:
            with self.subTest(subset=name):
                rows = fma.load_population(path, subset=name)
                populations[name] = {r["track_id"] for r in rows}
                self.assertEqual(len(rows), sum(counts.values()))
                self.assertEqual(fma.Counter(r["official_split"] for r in rows), counts)
                self.assertEqual({r["track_id"]: (r["official_split"], r["artist_id"], r["genre_top"])
                                  for r in rows}, expected[name])
                artists = {s: {r["artist_id"] for r in rows if r["official_split"] == s} for s in counts}
                for a, b in [("training", "validation"), ("training", "test"), ("validation", "test")]:
                    self.assertFalse(artists[a] & artists[b])
                if name == "small":
                    self.assertEqual(sorted(fma.Counter(r["genre_top"] for r in rows).values()), [1000] * 8)
                else:
                    self.assertEqual({s: len(a) for s, a in artists.items()},
                                     {"training": 4499, "validation": 531, "test": 515})
        self.assertLess(populations["small"], populations["medium"])


if __name__ == "__main__":
    unittest.main()
