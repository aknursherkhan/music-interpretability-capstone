"""Balanced sample directly from the original FMA-small ZIP using HTTP ranges.

Download only selected files; verify ZIP CRC32 and SHA256, preserve official splits.
"""

import io, json, struct, time, zipfile, zlib, hashlib, bz2
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
URL = "https://os.unil.cloud.switch.ch/fma/fma_small.zip"
OUT = ROOT / "run"
OUT.mkdir(exist_ok=True)
(OUT / "audio").mkdir(exist_ok=True)


class RemoteZip(io.RawIOBase):
    def __init__(self, url=URL):
        self.url = url
        self.size = int(requests.head(url, timeout=30).headers["Content-Length"])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (
            offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        )
        return self.pos

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.pos + size, self.size)
        if end <= self.pos:
            return b""
        r = requests.get(self.url, headers={"Range": f"bytes={self.pos}-{end-1}"}, timeout=60)
        r.raise_for_status()
        assert r.status_code == 206 and len(r.content) == end - self.pos
        self.pos = end
        return r.content


if not (ROOT / "tracks.csv").exists():
    with zipfile.ZipFile(
        RemoteZip("https://os.unil.cloud.switch.ch/fma/fma_metadata.zip")
    ) as archive:
        for name in ["tracks.csv", "genres.csv", "README.txt"]:
            match = next(x for x in archive.namelist() if x.endswith("/" + name))
            (ROOT / name).write_bytes(archive.read(match))
tracks = pd.read_csv(ROOT / "tracks.csv", header=[0, 1], index_col=0, low_memory=False)
small = tracks[tracks[("set", "subset")] == "small"]
old = json.loads(
    Path(
        "/Users/aknurserhan/Documents/Capstone/musicdiscovery/outputs/hf_sae_pilot/20260923_core/tracks.json"
    ).read_text()
)
old_tracks = {int(r["track_id"]) for r in old}
rng = np.random.default_rng(20260923)
selected = []
for genre in sorted(small[("track", "genre_top")].unique()):
    for original, split, target in [
        ("training", "train", 140),
        ("validation", "validation", 30),
        ("test", "test", 30),
    ]:
        eligible = small[
            (small[("track", "genre_top")] == genre)
            & (small[("set", "split")] == original)
            & (~small.index.isin(old_tracks))
        ]
        # Round-robin across randomly ordered artists to reduce album concentration.
        pools = {
            int(a): list(rng.permutation(g.index)) for a, g in eligible.groupby(("artist", "id"))
        }
        order = list(rng.permutation(list(pools)))
        chosen = []
        while len(chosen) < target:
            progressed = False
            for a in order:
                if pools[a] and len(chosen) < target:
                    chosen.append(pools[a].pop())
                    progressed = True
            if not progressed:
                raise ValueError(f"Insufficient eligible tracks: {genre} {split}")
        for tid in chosen:
            r = small.loc[tid]
            selected.append(
                dict(
                    track_id=f"{tid:06d}",
                    artist_id=int(r[("artist", "id")]),
                    artist=str(r[("artist", "name")]),
                    title=str(r[("track", "title")]),
                    genre_top=genre,
                    split=split,
                    original_split=original,
                    source_url=f"{URL}#fma_small/{tid//1000:03d}/{tid:06d}.mp3",
                    license=str(r[("track", "license")]),
                    original_genre_ids=str(r[("track", "genres")]),
                    excerpt_start_s=5,
                    excerpt_duration_s=10,
                )
            )
for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
    assert not (
        {r["artist_id"] for r in selected if r["split"] == a}
        & {r["artist_id"] for r in selected if r["split"] == b}
    )
rng.shuffle(selected)
(OUT / "planned_tracks.json").write_text(json.dumps(selected, indent=2))
with zipfile.ZipFile(RemoteZip()) as z:
    entries = {Path(x.filename).stem: x for x in z.infolist() if x.filename.endswith(".mp3")}
assert len(entries) == 8000


def download(row):
    tid = row["track_id"]
    dest = OUT / "audio" / f"{tid}.mp3"
    info = entries[tid]
    if not dest.exists():
        for attempt in range(4):
            try:
                start = info.header_offset
                r = requests.get(
                    URL,
                    headers={"Range": f"bytes={start}-{start+4096+info.compress_size-1}"},
                    timeout=90,
                )
                r.raise_for_status()
                assert r.status_code == 206
                header = r.content[:30]
                assert header[:4] == b"PK\x03\x04"
                name_len, extra_len = struct.unpack_from("<HH", header, 26)
                offset = 30 + name_len + extra_len
                assert offset <= 4096
                comp = r.content[offset : offset + info.compress_size]
                if info.compress_type == 8:
                    data = zlib.decompress(comp, -15)
                elif info.compress_type == 12:
                    data = bz2.decompress(comp)
                elif info.compress_type == 0:
                    data = comp
                else:
                    raise ValueError(f"Unsupported ZIP compression {info.compress_type}")
                assert len(data) == info.file_size and zlib.crc32(data) == info.CRC
                temporary = dest.with_suffix(".mp3.partial")
                temporary.write_bytes(data)
                temporary.replace(dest)
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    data = dest.read_bytes()
    assert len(data) == info.file_size and zlib.crc32(data) == info.CRC
    return dict(
        **row,
        source_audio_sha256=hashlib.sha256(data).hexdigest(),
        source_zip_crc32=info.CRC,
        audio_bytes=len(data),
    )


start = time.perf_counter()
done = []
failures = []
with ThreadPoolExecutor(max_workers=6) as pool:
    futures = {pool.submit(download, r): r for r in selected}
    for future in as_completed(futures):
        try:
            done.append(future.result())
        except Exception as e:
            failures.append(dict(track=futures[future]["track_id"], error=repr(e)))
            print("Download failure", failures[-1], flush=True)
        if (len(done) + len(failures)) % 50 == 0:
            print(
                len(done),
                "downloaded",
                len(failures),
                "failed",
                round(time.perf_counter() - start, 1),
                "seconds",
                flush=True,
            )
lookup = {r["track_id"]: r for r in done}
done = [lookup[r["track_id"]] for r in selected if r["track_id"] in lookup]
(OUT / "downloaded_tracks.json").write_text(json.dumps(done, indent=2))
(OUT / "data_provenance.json").write_text(
    json.dumps(
        dict(
            source=URL,
            metadata="https://os.unil.cloud.switch.ch/fma/fma_metadata.zip",
            dataset_tracks=8000,
            planned=len(selected),
            downloaded=len(done),
            failures=failures,
            runtime_s=time.perf_counter() - start,
            sampling="Seed 20260923; eight official genre_top classes; official artist-disjoint splits; artist round-robin within genre/split; all 75 pilot tracks excluded; train fresh models",
            genres=pd.Series([r["genre_top"] for r in done]).value_counts().to_dict(),
            splits=pd.Series([r["split"] for r in done]).value_counts().to_dict(),
            artists_by_split={
                s: len({r["artist_id"] for r in done if r["split"] == s})
                for s in ["train", "validation", "test"]
            },
        ),
        indent=2,
    )
)
print((OUT / "data_provenance.json").read_text(), flush=True)
