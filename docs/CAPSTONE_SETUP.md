# Your Capstone workspace

## Daily workflow

**Edit on the Mac → save a version to your GitHub repository → run that version in Colab → keep large files on Drive.**

Your code stays in `/Users/aknurserhan/Documents/Capstone/musicdiscovery`.
The existing pilot and verified outputs stay where they are. This setup does not relocate, delete, or regenerate them.

### Run the small local check

From the repository folder:

```sh
sh scripts/setup_capstone.sh   # first time only; installs the locked small environment
sh scripts/smoke_capstone.sh   # ten tracks; no model download or training
```

The installed `capstone.local.sh` points to existing verified audio and activation caches, and writes new reports under `../musicdiscovery-storage/runs`. Each invocation creates a unique folder. In VS Code, select `.venv-capstone/bin/python` as the interpreter for this new workflow.

A pass means: ten original audio hashes match, each 5–15 second window decodes and resamples to 320,000 finite mono samples, and the optional existing L6/L12 caches have the expected finite float16 shape `(497, 1024)`. It does not prove that new model extraction matches the old caches or that the research design is ready.

## What lives where

| Content | Location |
|---|---|
| Source, configs, lockfile, tests, runner notebook, documentation | Mac repository and your GitHub copy |
| Historical pilot/verified audio, caches, models and reports | Existing `outputs/`; preserved in place and ignored by Git |
| New local reports | `../musicdiscovery-storage/runs/` |
| Colab smoke input | `MyDrive/Capstone/smoke/audio/` |
| Colab reports and future durable experiment outputs | `MyDrive/Capstone/runs/` |
| Python environments and model download caches | Machine-local, never Git |

`MUSIC_AUDIO_ROOT`, optional `MUSIC_CACHE_ROOT`, and `MUSIC_RUN_ROOT` select storage without editing source. Command-line arguments override environment variables. `capstone.local.example.sh` explains the settings; the real `capstone.local.sh` is ignored. Audio can be stored flat (`000002.mp3`) or in official FMA folders (`000/000002.mp3`). The runner rejects output paths inside the repository or overlapping input paths, including symlink aliases.

Drive preparation is intentionally small: copy only the ten MP3 filenames in `configs/smoke_tracks.json` into the Drive smoke folder. They total roughly ten MB; use the actual file sizes for transfer planning. Do not upload the whole `outputs/` directory as the first step. This task has not uploaded anything to Drive.

## GitHub setup and safe saving

The current `origin` is the paper authors' `PapayaResearch/musicdiscovery`. Your personal destination is configured as `capstone`: `https://github.com/aknursherkhan/music-interpretability-capstone.git`. No commit or push is performed by this setup.

Repository-local settings:

- `push.default=nothing`: a bare `git push` cannot guess a destination.
- `pull.ff=only`: pulling stops when histories diverge instead of creating a surprise merge.
- `fetch.prune=true`: removes obsolete remote-tracking references on fetch.
- `core.hooksPath=.githooks`: uses the supplied checks in this checkout.

The pre-push hook blocks the authors' repository. The pre-commit hook rejects staged audio, arrays, model weights, local settings, data/output paths and files over 10 MiB. It checks the actual staged blobs. Ignore rules prevent common data, cache, environment and secret files from appearing as new source files. These are practical guardrails, not a full secret scanner; inspect the staged diff before committing. Hooks are local Git configuration and must be enabled in a future development clone with `git config --local core.hooksPath .githooks`.

The `capstone` remote is ready; `origin` remains the upstream reference. Commit the reviewed source and setup files, then explicitly push to `capstone`. Paste that new commit SHA into the notebook before running it. Do not use a blanket add of all untracked files: the older experimental source also needs deliberate inclusion and provenance review. The existing code has no committed record of its historical execution; a new commit must not be presented as that missing historical snapshot.

## Colab: five small cells

Open `notebooks/colab_runner.ipynb` in Colab after the setup code is committed and pushed to your repository.

1. Your repository URL is filled in; enter the full 40-character commit SHA after committing and pushing these setup changes.
2. Mount Drive and clone exactly that commit into temporary Colab storage.
3. Install uv 0.12.15 and sync the locked Python 3.10.21 environment.
4. Run the ten-track audio check, writing its report to Drive.
5. Stop. No training or model extraction is in the notebook's default path.

For a private repository, set `PRIVATE_REPO=True` and provide a read-only `GITHUB_TOKEN` through Colab Secrets. The token is supplied to Git through a temporary askpass helper; it is not stored in the notebook, remote URL or report. Do not share notebook outputs containing credentials. The runner refuses placeholder URLs/SHAs and modified checkouts; use a fresh runtime for another commit.

Colab's own notebook Python can differ from the experiment Python. The runner invokes a separate locked Python 3.10.21 executable, so it does not replace the notebook kernel or rely on its preinstalled scientific packages. Colab runtimes are temporary; Drive stores the report. GPU availability and runtime limits vary ([Colab FAQ](https://research.google.com/colaboratory/faq.html)). This notebook has been checked locally but has not been executed in a live Colab session.

## Environment choices

`pyproject.toml` defines a small default environment: NumPy 1.26.4, SciPy 1.15.3 and SoundFile 0.13.1. `uv.lock` records transitive versions and package hashes for Apple Silicon macOS and Linux x86-64. `.python-version` pins Python 3.10.21. Commands use `--locked` to fail on stale dependency declarations rather than silently resolve new versions ([uv locking documentation](https://docs.astral.sh/uv/concepts/projects/sync/)).

The historical Conda environment remains unchanged. The old `.venv` is not reused: the audit found a Python 3.12 alpha environment that was not the recorded experiment runtime. The new `.venv-capstone` isolates the setup. NumPy 1.26.4 is a deliberate compatibility baseline for the optional older PyTorch 2.3.0 wheels; the saved experiment reported NumPy 2.2.6. Consequently this environment is a new, versioned setup, not a claim of bitwise replication of the old environment.

The optional `model` dependency group pins PyTorch 2.3.0, Transformers 4.38.1, Hugging Face Hub 0.36.2, tokenizers 0.15.2 and safetensors 0.4.5. It is locked but is not installed by the default setup. No AudioCraft, xFormers, training, plotting or probe dependencies are needed for the default smoke check. The old requirements files belong to the old workflows and are unchanged.

## Optional ten-track MusicGen check — not run by setup

After reviewing storage and hardware, the bounded extraction command is available:

```sh
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-capstone"
uv sync --locked --python 3.10.21 --extra model
sh scripts/smoke_capstone.sh --mode extract --device mps
```

Use `cpu`, `mps` or `cuda` explicitly. The model must already be cached at revision `4c8334b02c6ec4e8664a91979669a501ec497792` of `facebook/musicgen-small`; `local_files_only=True` prevents accidental downloads. Set `HF_HOME` to the appropriate existing model cache before this command. A missing model fails with an error instead of downloading it. This optional installation can use substantial disk space, especially CUDA dependencies; it was not done on this low-space Mac.

Extraction uses CPU EnCodec and the selected decoder device, zero text states/mask, the verified four-codebook delay convention and L6/L12 outputs. It retains the full decoder for this small correctness path rather than modifying old extraction code. It only accepts ten distinct training tracks and has no training command or full-dataset switch. New caches go into a unique run directory, with shape/finiteness/float16 precision checks. This path still needs device-specific numerical validation before research use. A ten-track cap bounds dataset size, not guaranteed wall time on arbitrary hardware.

## Audit findings and scope

Reviewed the September 26 `CODEBASE_AUDIT.md`, `EXPERIMENT_DECISIONS.md`, `PAPER_VS_CURRENT_IMPLEMENTATION.md`, `FULL_FMA_PLAN.md`, saved environment and current extraction code. The five audit documents remain in the Capstone task's `forensic_audit_20260926` reference directory. The inventory informed preservation scope.

The old verified pipeline has import-time work, an expired cutoff, hardcoded paths, marker-only resume and a loader that does not scale safely to all FMA tracks on an 8 GB Mac. None of those scripts is imported by the new runner. The 1,599-track study and 75-track pilot remain historical evidence. This setup does not fix the entire research pipeline or approve an experiment design.

Before a full experiment: freeze the scientific protocol, implement streaming training and proper checkpoints, validate model/device equivalence, establish full-data decode exclusions, and plan storage. Those are separate work; do not launch the old pipeline unchanged.

## Every added or edited item

| File | Why it exists |
|---|---|
| `pyproject.toml`, `uv.lock`, `.python-version` | Small reproducible environment plus optional model dependencies |
| `capstone/__init__.py` | Safe package import with no work at import time |
| `capstone/smoke.py` | Bounded audio/cache checks and optional ten-track extraction; explicit storage and provenance |
| `configs/smoke_tracks.json` | Fixed ten previously used training IDs and original audio hashes |
| `scripts/setup_capstone.sh` | Creates the isolated environment without replacing the historical environments |
| `scripts/smoke_capstone.sh` | Loads local paths and runs the same Python entry point used by Colab |
| `capstone.local.example.sh` | Portable storage settings template |
| `capstone.local.sh` (ignored) | This Mac's actual storage paths |
| `notebooks/colab_runner.ipynb` | Thin exact-commit runner; no research logic in cells |
| `.gitignore` (appended) | Keeps environments, private settings, metadata downloads and large artifacts out of new commits |
| `.githooks/pre-commit`, `scripts/check_staged.py` | Rejects large/data/private files accidentally staged |
| `.githooks/pre-push` | Blocks accidental pushes to the paper authors |
| `.git/config` (local only) | Enables guards and conservative push/pull behavior |
| `tests/test_capstone_smoke.py` | Checks cohort limits, path safety, preprocessing and staged-file rules |
| `docs/CAPSTONE_SETUP.md` | This guide and change rationale |
| `docs/SETUP_VALIDATION.md` | Actual tests and remaining unverified steps |
| `README.md` (intro link) | Makes this workflow easy to find while retaining the upstream README |

Each new report includes the manifest, source/config snapshots, Git state, dependency versions and per-track checks. A failed run records failure rather than a completion marker. There is no automatic resume or reuse of old caches as newly extracted results.
