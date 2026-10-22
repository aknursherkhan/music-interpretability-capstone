import hashlib
import json
import os
import subprocess
from pathlib import Path

ACCOUNT = os.environ.get('CAPSTONE_AZURE_ACCOUNT', '')
PREFIX = os.environ.get('CAPSTONE_SENTINEL_PREFIX', '')
REQUESTED, ACTUAL, STEPS = 29791797, 29791808, 930994

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024**2), b''): h.update(b)
    return h.hexdigest()

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()

def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')

class Reader:
    """Read/download only: no upload, delete, trainer, or recovery API."""
    def __init__(self, container, auth='cli'):
        if container not in ('sae-production-v2', 'fma-activations-v1'):
            raise ValueError('Unexpected container')
        if not ACCOUNT:
            raise ValueError('Set CAPSTONE_AZURE_ACCOUNT for cloud reads')
        self.container, self.auth = container, auth
        if auth == 'environment':
            from azure.identity import EnvironmentCredential
            from azure.storage.blob import BlobServiceClient
            self.client = BlobServiceClient(f'https://{ACCOUNT}.blob.core.windows.net',
                credential=EnvironmentCredential(), logging_enable=False,
                max_single_get_size=4*1024**2, max_chunk_get_size=4*1024**2).get_container_client(container)
    def download(self, key, path, etag=None):
        if key.startswith('/') or '..' in key.split('/'):
            raise ValueError('Invalid blob path')
        if self.auth == 'cli':
            args = ['az','storage','blob','download','--account-name',ACCOUNT,
                    '--container-name',self.container,'--name',key,'--file',str(path),
                    '--auth-mode','login','--no-progress','--only-show-errors','-o','none']
            if etag: args += ['--if-match',etag]
            subprocess.run(args, check=True, stdout=subprocess.DEVNULL)
        else:
            from azure.core import MatchConditions
            kwargs = dict(etag=etag, match_condition=MatchConditions.IfNotModified) if etag else {}
            with Path(path).open('xb') as f:
                self.client.download_blob(key, max_concurrency=1, **kwargs).readinto(f)


def source_hashes():
    root=Path(__file__).parent
    return {str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*.py'))}

def runtime():
    import platform
    import torch
    import numpy as np
    driver=None
    if torch.cuda.is_available():
        try:
            driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version',
                '--format=csv,noheader'],text=True,timeout=10).strip().splitlines()
        except (OSError,subprocess.SubprocessError): driver='unavailable'
    return dict(torch=torch.__version__,numpy=np.__version__,python=platform.python_version(),
        cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),driver=driver,
        gpus=[dict(name=torch.cuda.get_device_name(i),capability=list(torch.cuda.get_device_capability(i)))
              for i in range(torch.cuda.device_count())],
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic,cudnn_benchmark=torch.backends.cudnn.benchmark,
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        CUBLAS_WORKSPACE_CONFIG=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
