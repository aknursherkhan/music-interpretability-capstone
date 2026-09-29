"""Bounded official FMA ZIP64 member reads; no whole-archive fallback."""
import io
from pathlib import Path
import urllib.request
import zipfile

URL = 'https://os.unil.cloud.switch.ch/fma/fma_medium.zip'
MAX_RANGE = 8 * 1024**2
MAX_AUDIO = 16 * 1024**2


class RangeReader(io.RawIOBase):
    """Seekable HTTP object. Reject ignored ranges before reading any body."""
    def __init__(self, opener=urllib.request.urlopen):
        self.opener = opener
        self.pos = 0
        with opener(urllib.request.Request(URL, method='HEAD',
                    headers={'Accept-Encoding': 'identity'}), timeout=30) as r:
            self.size = int(r.headers['Content-Length'])
            self.etag = r.headers.get('ETag', '')
            if (r.status != 200 or r.geturl() != URL or self.size <= 0
                    or not self.etag.startswith('"') or not self.etag.endswith('"')
                    or r.headers.get('Content-Encoding', 'identity') != 'identity'):
                raise ValueError('Official archive identity unavailable')
        self.identity = {'url': URL, 'bytes': self.size, 'etag': self.etag}

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError('Invalid seek')
        pos = offset + (0 if whence == 0 else self.pos if whence == 1 else self.size)
        if not 0 <= pos <= self.size:
            raise ValueError('Seek outside archive')
        self.pos = pos
        return pos

    def read(self, size=-1):
        size = min(self.size - self.pos, size if size >= 0 else self.size - self.pos)
        if size == 0:
            return b''
        if not 0 < size <= MAX_RANGE:
            raise ValueError('Range exceeds bounded request limit')
        end = self.pos + size - 1
        request = urllib.request.Request(URL, headers={
            'Range': f'bytes={self.pos}-{end}', 'If-Match': self.etag,
            'Accept-Encoding': 'identity',
        })
        with self.opener(request, timeout=30) as r:
            if (r.status != 206 or r.geturl() != URL
                    or r.headers.get('Content-Range') != f'bytes {self.pos}-{end}/{self.size}'
                    or r.headers.get('ETag') != self.etag
                    or r.headers.get('Content-Encoding', 'identity') != 'identity'
                    or int(r.headers.get('Content-Length', '-1')) != size):
                raise ValueError('Official host did not honor exact immutable byte range')
            data = r.read(size + 1)
        if len(data) != size:
            raise ValueError('Truncated or oversized archive range')
        self.pos += size
        return data


class OfficialAudio:
    def __init__(self, rows, opener=urllib.request.urlopen):
        self.reader = RangeReader(opener)
        self.archive = zipfile.ZipFile(self.reader)
        infos = self.archive.infolist()
        names = [i.filename for i in infos]
        if len(names) != len(set(names)):
            raise ValueError('Duplicate archive members')
        expected = {r['archive_member'] for r in rows}
        actual = {n for n in names if n.endswith('.mp3')}
        if actual != expected:
            raise ValueError('Official archive population differs from metadata')
        self.identity = dict(self.reader.identity, transport='verified-http-ranges',
                             member_integrity='ZIP CRC32 plus observed SHA256')

    def fetch(self, row, destination):
        info = self.archive.getinfo(row['archive_member'])
        if (not 0 < info.file_size <= MAX_AUDIO or not 0 < info.compress_size <= MAX_AUDIO
                or info.flag_bits & 1 or info.compress_type not in
                (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2)):
            raise ValueError('Unsupported or oversized audio member')
        # Chunked reads bound each HTTP request and ZIP decompression output.
        with self.archive.open(info) as source, Path(destination).open('xb') as target:
            total = 0
            while block := source.read(1024**2):
                total += len(block)
                if total > MAX_AUDIO:
                    raise ValueError('Audio exceeds cache limit')
                target.write(block)
        if total != info.file_size:
            raise ValueError('Audio member length mismatch')
        return {'archive_member': info.filename, 'archive_crc32': f'{info.CRC:08x}',
                'compressed_bytes': info.compress_size, 'audio_bytes': total}

    def close(self):
        self.archive.close()
        self.reader.close()


class LocalAudio:
    """Existing audio is read-only. Only an owned one-track copy is discarded."""
    def __init__(self, root):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise ValueError('Audio root must exist')
        self.identity = {'transport': 'local', 'root': str(self.root)}

    def fetch(self, row, destination):
        tid = row['track_id']
        path = self.root / tid[:3] / f'{tid}.mp3'
        if not path.is_file():
            path = self.root / f'{tid}.mp3'
        if not 0 < path.stat().st_size <= MAX_AUDIO:
            raise ValueError('Audio exceeds cache limit')
        with path.open('rb') as source, Path(destination).open('xb') as target:
            total = 0
            while block := source.read(1024**2):
                total += len(block)
                if total > MAX_AUDIO:
                    raise ValueError('Audio grew beyond cache limit')
                target.write(block)
        return {'local_source': str(path), 'audio_bytes': total}

    def close(self):
        pass
