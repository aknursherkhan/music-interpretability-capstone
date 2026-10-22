"""Durable local records and immutable Azure objects. No credential serialization."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path

ACCOUNT = os.environ.get('CAPSTONE_AZURE_ACCOUNT', '')
CONTAINER = 'fma-activations-v1'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def canonical(data):
    return (json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def durable_file(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    # This function is used only inside a process-locked, owned run directory.
    with temporary.open('wb') as stream:
        yield stream
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    sync_dir(path.parent)


def write_json(path, value):
    with durable_file(path) as stream:
        stream.write(canonical(value))


def read_json(path):
    return json.loads(Path(path).read_bytes())


@contextmanager
def run_lock(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Another extractor owns this local run') from error
        yield


class AzureStore:
    def __init__(self, container=None):
        if container is None:
            from azure.identity import AzureCliCredential
            from azure.storage.blob import BlobServiceClient
            service = BlobServiceClient(
                f'https://{ACCOUNT}.blob.core.windows.net',
                credential=AzureCliCredential(), logging_enable=False,
                max_single_get_size=4*1024**2, max_chunk_get_size=4*1024**2,
                max_single_put_size=4*1024**2, max_block_size=4*1024**2,
            )
            container = service.get_container_client(CONTAINER)
        self.container = container

    @staticmethod
    def _missing(error):
        return getattr(error, 'status_code', None) == 404

    def get_json(self, name):
        blob = self.container.get_blob_client(name)
        try:
            props = blob.get_blob_properties()
        except Exception as error:
            if self._missing(error):
                return None
            raise
        if props.size > 16 * 1024**2:
            raise ValueError('Remote manifest exceeds size bound')
        from azure.core import MatchConditions
        data = blob.download_blob(etag=props.etag,
            match_condition=MatchConditions.IfNotModified, max_concurrency=1).readall()
        if (len(data) != props.size or hashlib.sha256(data).hexdigest()
                != props.metadata.get('sha256')):
            raise ValueError('Remote manifest checksum mismatch')
        return json.loads(data)

    def check(self, name, receipt):
        """Check an immutable upload receipt against current properties."""
        props = self.container.get_blob_client(name).get_blob_properties()
        if (props.size != receipt['bytes'] or props.etag != receipt['etag']
                or props.metadata.get('sha256') != receipt['sha256']
                or not props.etag
                or props.content_settings.content_type != receipt['content_type']):
            raise ValueError('Committed remote object changed')

    def put_verified(self, name, path):
        """Create with transactional MD5 and verify properties without readback.

        SHA-256 metadata is an expected digest, not a server-computed hash.
        Consumers must hash the eventual training download before using it.
        """
        from azure.storage.blob import ContentSettings
        path = Path(path)
        sha, size = digest(path), path.stat().st_size
        content_type = 'application/json' if path.suffix == '.json' else 'application/octet-stream'
        expected = {'sha256': sha, 'bytes': size, 'content_type': content_type}
        # Durable expected digest precedes network writes and survives lost replies.
        write_json(path.with_name(path.name + '.upload.json'), dict(blob=name, **expected))
        blob = self.container.get_blob_client(name)
        uploaded_etag = None
        try:
            props = blob.get_blob_properties()
        except Exception as error:
            if not self._missing(error):
                raise
            try:
                with path.open('rb') as stream:
                    result = blob.upload_blob(
                        stream, length=size, overwrite=False, validate_content=True,
                        metadata={'sha256': sha}, max_concurrency=1,
                        content_settings=ContentSettings(content_type=content_type))
                uploaded_etag = result['etag']
                if not uploaded_etag:
                    raise ValueError('Missing upload ETag')
            except Exception as error:
                if getattr(error, 'status_code', None) != 409:
                    raise
            props = blob.get_blob_properties()
        if (props.size != size or props.metadata.get('sha256') != sha
                or not props.etag
                or props.content_settings.content_type != content_type
                or (uploaded_etag is not None and props.etag != uploaded_etag)):
            raise ValueError('Immutable blob conflict')
        # Inherit the account access tier; this pipeline has no tier requirement.
        return dict(expected, etag=props.etag,
                    verification='transactional-md5-and-properties')
