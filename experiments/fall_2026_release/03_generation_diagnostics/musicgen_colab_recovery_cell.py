RUN_ID = "musicgen_runtime_recovery_v1"
INPUT_ZIP_PATH = ""  # Optional runtime path to the exact original input ZIP.
MODEL_PATH = ""  # Optional complete pinned Hugging Face snapshot in the runtime.
ALLOW_COLAB_MODEL_DOWNLOAD = True  # False requires a verified runtime snapshot or cache.

EXPECTED_MANIFEST_SHA = "5ea5efdd5986a4b09f29293ec91c96f05eaa6a4770c6afa86cc33d2f9ccab573"
EXPECTED_ZIP_SHA = "7a7f6a863af349c1409d556ac3452632f6afc487750a06ce4bcfbd528b045d10"
PACKAGE = "musicgen_seed42_diagnostic_inputs.zip"

from pathlib import Path
from google.colab import files as colab_files
import hashlib, json, os, platform, re, shutil, subprocess, sys, zipfile

WORK = Path("/content")
if not (WORK.is_dir() and platform.system() == "Linux" and platform.machine() == "x86_64"):
    raise RuntimeError("Use a hosted Google Colab Linux x86_64 T4 runtime.")
if not re.fullmatch(r"[a-zA-Z0-9_-]+", RUN_ID):
    raise ValueError("Use a simple RUN_ID.")
gpu_query = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
    text=True, capture_output=True, check=False) if shutil.which("nvidia-smi") else None
gpu_info = [] if gpu_query is None or gpu_query.returncode else [
    row.split(",", 1) for row in gpu_query.stdout.strip().splitlines()]
if not gpu_info or not all(len(row) == 2 for row in gpu_info) or "T4" not in gpu_info[0][0]:
    raise RuntimeError("A T4 must be visible as GPU 0. Select a hosted Colab T4 runtime.")
gpu_info = [{"name": name.strip(), "driver": driver.strip()} for name, driver in gpu_info]
print("Visible NVIDIA GPUs:", gpu_info)

SCRATCH = WORK / "capstone_musicgen_seed42_scratch"
SCRATCH.mkdir(exist_ok=True)
ROOT = WORK / RUN_ID
ROOT.mkdir(exist_ok=True)
OUT = ROOT / "results"
BUNDLE = WORK / f"{RUN_ID}_results.zip"

def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

archive = Path(INPUT_ZIP_PATH).expanduser() if INPUT_ZIP_PATH else WORK / PACKAGE
if not archive.is_file():
    if INPUT_ZIP_PATH:
        raise FileNotFoundError(f"Requested input ZIP not found: {archive}")
    print(f"Upload the original {PACKAGE}")
    uploaded = colab_files.upload(target_dir=str(SCRATCH / "uploads"))
    matches = [data for data in uploaded.values() if hashlib.sha256(data).hexdigest() == EXPECTED_ZIP_SHA]
    if len(uploaded) != 1 or len(matches) != 1:
        raise ValueError("Upload exactly one copy of the original input ZIP. SHA-256 did not verify.")
    archive.write_bytes(matches[0])
if sha(archive) != EXPECTED_ZIP_SHA:
    raise ValueError(f"Incorrect input ZIP SHA-256 for {archive}. Use the original private ZIP.")

INPUTS = SCRATCH / EXPECTED_MANIFEST_SHA
INPUTS.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:
    payload = z.read("input_manifest.json")
    if hashlib.sha256(payload).hexdigest() != EXPECTED_MANIFEST_SHA:
        raise ValueError("Incorrect input manifest in ZIP.")
    manifest = json.loads(payload)["files"]
    members = ["input_manifest.json", *manifest]
    if sorted(z.namelist()) != sorted(members) or any(Path(name).name != name for name in members):
        raise ValueError("Unexpected ZIP members.")
    for name, receipt in manifest.items():
        data = z.read(name)
        if len(data) != receipt["bytes"] or hashlib.sha256(data).hexdigest() != receipt["sha256"]:
            raise ValueError(f"Input verification failed for {name}.")
        (INPUTS / name).write_bytes(data)
    (INPUTS / "input_manifest.json").write_bytes(payload)

for name in ("input_manifest.json", "december_seed42.record.json",
             "december_environment.json", "reference_provenance.json"):
    shutil.copyfile(INPUTS / name, ROOT / name)
historical = json.loads((ROOT / "december_environment.json").read_text())
colab_profile = {
    "platform": "Google Colab hosted VM",
    "colab_host": {"platform": platform.platform(), "kernel": platform.release(),
                   "libc": list(platform.libc_ver()), "os": platform.freedesktop_os_release(),
                   "notebook_python": platform.python_version(), "visible_gpus": gpu_info},
    "december_host": {"platform": historical["platform"], "visible_gpus": historical["gpus"],
                      "driver": historical["driver"].splitlines()},
    "host_comparison": {"platform_string_matches": platform.platform() == historical["platform"],
                        "primary_gpu_driver_matches": gpu_info[0]["driver"] == historical["driver"].splitlines()[0],
                        "visible_gpu_count_matches": len(gpu_info) == len(historical["gpus"])},
    "runtime_policy": "Original T4 and strict pinned dependency checks enforced by the unchanged runner.",
    "colab_snapshot_cache": str(SCRATCH / "hf"),
    "input_zip_sha256": EXPECTED_ZIP_SHA,
    "diagnostic_sha256": manifest["diagnostic.py"]["sha256"],
    "note": "The shared runner may use Kaggle wording for its CLI or download receipt. Execution and cache are on Colab."
}
(ROOT / "colab_runtime.json").write_text(json.dumps(colab_profile, indent=2) + "\n")
print("Verified original ZIP and all input members.")
print(f"{WORK}: {shutil.disk_usage(WORK).free / 2**30:.1f} GiB free")

def export_results():
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and p.suffix != ".tmp"
                   and p != ROOT / "bundle_manifest.json")
    manifest = {"run_id": RUN_ID, "input_manifest_sha256": EXPECTED_MANIFEST_SHA,
                "files": {p.relative_to(ROOT).as_posix(): {"sha256": sha(p), "bytes": p.stat().st_size}
                          for p in files}}
    index = ROOT / "bundle_manifest.json"
    index.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp = BUNDLE.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in [*files, index]:
            z.write(path, path.relative_to(ROOT))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError("Invalid result ZIP.")
    tmp.replace(BUNDLE)
    BUNDLE.with_suffix(".sha256.txt").write_text(f"{sha(BUNDLE)}  {BUNDLE.name}\n")
    print(BUNDLE)
    print("If the browser download is blocked, download the ZIP from Colab's Files pane.")
    try:
        colab_files.download(str(BUNDLE))
    except Exception as exc:
        print(f"Browser download unavailable: {exc}")

# Original isolated December setup, without the historical steering preflight or smoke cells.
lock = INPUTS / "requirements-linux.lock"
lock_sha = sha(lock)
ENV = os.environ.copy()
ENV.pop("PYTHONPATH", None)
ENV.pop("HF_HUB_OFFLINE", None)
ENV.pop("TRANSFORMERS_OFFLINE", None)
ENV.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", HF_HOME=str(SCRATCH / "hf"),
           HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
           UV_CACHE_DIR=str(SCRATCH / "uv-cache"), UV_PYTHON_INSTALL_DIR=str(SCRATCH / "python"),
           PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "HF_TOKEN_PATH"):
    ENV.pop(name, None)
uv_root = SCRATCH / "uv-tool"
uv = uv_root / "bin/uv"
venv = SCRATCH / "venv"
python = venv / "bin/python"
stamp = SCRATCH / "installed-lock.sha256"

def logged(args, path):
    with path.open("a", encoding="utf-8") as file:
        with subprocess.Popen([str(x) for x in args], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1, env=ENV) as proc:
            for line in proc.stdout:
                print(line, end="")
                file.write(line)
                file.flush()
            return proc.wait()

def setup(args):
    if logged(args, ROOT / "setup.log"):
        export_results()
        raise RuntimeError(f"Pinned environment setup failed. Inspect {ROOT / 'setup.log'}")

if not python.is_file() or not stamp.is_file() or stamp.read_text() != lock_sha:
    if not uv.is_file():
        setup([sys.executable, "-m", "pip", "install", "--no-cache-dir",
               "--target", uv_root, "uv==0.9.18"])
    if not python.is_file():
        setup([uv, "venv", "--python", "3.10.19", "--managed-python", venv])
    setup([uv, "pip", "sync", "--python", python, "--no-cache", "--index-strategy",
           "unsafe-best-match", "--extra-index-url", "https://download.pytorch.org/whl/cu121", lock])
    stamp.write_text(lock_sha)
libs = venv / "lib/python3.10/site-packages"
ENV["LD_LIBRARY_PATH"] = os.pathsep.join(
    [str(libs / "torch/lib"), *(str(p) for p in sorted((libs / "nvidia").glob("*/lib"))),
     *([ENV["LD_LIBRARY_PATH"]] if ENV.get("LD_LIBRARY_PATH") else [])])
print("Pinned runtime prepared.")


# Restore the completed results from verified exports, not by regenerating them.
PRIOR_EXPORTS = {
    'musicgen_seed42_dec07_colab_v1': '2e5011b68740cbc77f759d379b975a57bd2d522a12cfc2753effea1decf87926',
    'musicgen_seed42_cfg1_colab_v1': 'd95ba86bf5b5bfacfb6b0a614ab7d699186391c2cbc13130e9ad98456b603bc3',
}
missing = [name for name in PRIOR_EXPORTS if not (WORK / (name+'_results.zip')).is_file()]
if missing:
    print('Upload both saved result ZIPs if missing (not their checksum text files):', missing)
    uploaded = colab_files.upload(target_dir=str(SCRATCH / 'recovery_uploads'))
    for name in missing:
        match = [b for b in uploaded.values() if hashlib.sha256(b).hexdigest()==PRIOR_EXPORTS[name]]
        if len(match)!=1: raise RuntimeError(f'Missing exact saved export for {name}')
        (WORK / (name+'_results.zip')).write_bytes(match[0])
for name, digest in PRIOR_EXPORTS.items():
    archive_path=WORK/(name+'_results.zip')
    if sha(archive_path)!=digest: raise RuntimeError(f'Unexpected ZIP hash: {archive_path}')
    dest=WORK/name
    with zipfile.ZipFile(archive_path) as z:
        payload=z.read('bundle_manifest.json'); records=json.loads(payload)['files']
        if sorted(z.namelist())!=sorted([*records,'bundle_manifest.json']): raise RuntimeError('Unexpected archive members')
        for rel, rec in records.items():
            target=Path(rel)
            if target.is_absolute() or '..' in target.parts: raise RuntimeError('Unsafe archive path')
            data=z.read(rel)
            if len(data)!=rec['bytes'] or hashlib.sha256(data).hexdigest()!=rec['sha256']: raise RuntimeError(f'Invalid archive member {rel}')
        # Never overwrite existing files; verify them first.
        for rel in [*records,'bundle_manifest.json']:
            target=dest/rel; data=z.read(rel)
            if target.exists() and target.read_bytes()!=data: raise RuntimeError(f'Existing result differs: {target}')
        for rel in [*records,'bundle_manifest.json']:
            target=dest/rel
            if not target.exists():
                target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(z.read(rel))
    print('Restored and verified:', dest)
# Recover the exact pinned checkpoint on the hosted VM only. No inference.
prior=json.loads((WORK/'musicgen_seed42_dec07_colab_v1/results/provenance.json').read_text())
receipt=SCRATCH/'verified_model_metadata.json'
metadata=dict(repo=prior['model'],revision=prior['revision'],files=prior['pinned_hub_metadata'])
if receipt.exists() and json.loads(receipt.read_text())!=metadata: raise RuntimeError('Existing metadata differs from verified prior receipt')
if not receipt.exists(): receipt.write_text(json.dumps(metadata,indent=2)+'\n')
recover_worker = """
import sys, json
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import diagnostic as d
from huggingface_hub import snapshot_download
prior=json.loads(Path(sys.argv[2]).read_text())
root=Path(snapshot_download(d.MODEL,revision=d.REVISION,allow_patterns=list(d.FILES),token=False))
assert root==Path(prior['snapshot_path']), (root,prior['snapshot_path'])
hashes=d.check_snapshot(root,prior['pinned_hub_metadata'])
assert hashes==prior['snapshot_files_sha256']
print('Verified exact checkpoint:',root,flush=True)
"""
ENV.pop('HF_HUB_OFFLINE',None); ENV.pop('TRANSFORMERS_OFFLINE',None)
if logged([python,'-B','-c',recover_worker,INPUTS,WORK/'musicgen_seed42_dec07_colab_v1/results/provenance.json'],ROOT/'checkpoint_recovery.log'):
    raise RuntimeError('Checkpoint recovery failed; inspect log. No generation performed.')
print('RECOVERY COMPLETE. No audio generation performed. Run the updated grid cell next.')
