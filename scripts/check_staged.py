"""Check staged Git blobs, not working files. Never reads or prints secret contents."""
import pathlib
import subprocess
import sys


def blocked(name, size):
    p = pathlib.PurePosixPath(name)
    binary = {'.mp3', '.wav', '.flac', '.ogg', '.m4a', '.pt', '.pth', '.ckpt', '.bin', '.safetensors', '.npy', '.npz', '.parquet', '.zip', '.tar', '.gz'}
    secret = p.name.startswith('.env') or p.name == 'capstone.local.sh' or p.suffix in {'.pem', '.key'}
    data = any(x in {'outputs', 'data', 'datasets', 'activations', 'checkpoints', '.venv', '.venv-capstone'} for x in p.parts)
    return size > 10 * 1024 * 1024 or p.suffix.lower() in binary or secret or data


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
