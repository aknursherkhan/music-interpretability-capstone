"""Check staged Git blobs, not working files. Never reads or prints secret contents."""
import hashlib
import pathlib
import subprocess
import sys


REVIEWED_LARGE_FILES = {
    'experiments/fall_2026_release/04_gate0/results/analysis/local_cross_feature.csv': (
        10554074,
        'b2f09417757b4853b5aa90171a9da29848487b998cacad12f1cdb469bb02e031',
    ),
}


def blocked(name, size):
    p = pathlib.PurePosixPath(name)
    binary = {'.mp3', '.wav', '.flac', '.ogg', '.m4a', '.pt', '.pth', '.ckpt', '.bin', '.safetensors', '.npy', '.npz', '.parquet', '.zip', '.tar', '.gz'}
    secret = p.name.startswith('.env') or p.name == 'capstone.local.sh' or p.suffix in {'.pem', '.key'}
    data = any(x in {'outputs', 'data', 'datasets', 'activations', 'checkpoints', '.venv', '.venv-capstone'} for x in p.parts)
    if size > 10 * 1024 * 1024:
        reviewed = REVIEWED_LARGE_FILES.get(name)
        if reviewed is None or size != reviewed[0]:
            return True
        blob = subprocess.check_output(['git', 'cat-file', 'blob', ':' + name])
        if hashlib.sha256(blob).hexdigest() != reviewed[1]:
            return True
    return p.suffix.lower() in binary or secret or data


def main():
    entries = subprocess.check_output(['git', 'diff', '--cached', '--name-only', '--diff-filter=ACMR', '-z']).split(b'\0')
    failures = []
    for raw in entries:
        if not raw:
            continue
        name = raw.decode('utf-8', errors='surrogateescape')
        size = int(subprocess.check_output(['git', 'cat-file', '-s', ':' + name]))
        if blocked(name, size):
            failures.append(name)
    if failures:
        print('Commit blocked: large data, model files, or local settings are staged:', file=sys.stderr)
        for name in failures:
            print('  ' + name, file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
