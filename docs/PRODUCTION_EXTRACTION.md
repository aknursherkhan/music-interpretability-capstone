# Production FMA-medium activation extraction

This implements the [final V1 protocol](HF_EXPERIMENT_V1_PROTOCOL.md). It does not
train SAEs or alter archived AudioCraft/HF experiments. Default execution is a
read-only dry run; real inference is MPS only. The pinned model must already exist
in the local Hugging Face cache. No automatic model or full audio archive download.

## Commands

Use a dedicated local environment outside cloud-synced/offloaded Documents.
The original `.venv-capstone` contains cloud placeholders and is unsuitable for
production. Do not use the temporary validation environment for a multi-day run.
The lockfile pins all dependencies, including azure-identity 1.25.0,
azure-storage-blob 12.26.0 and azure-core 1.41.0, and the validated model packages.

```sh
cd /Users/aknurserhan/Documents/Capstone/musicdiscovery
UV_PROJECT_ENVIRONMENT="$HOME/.venvs/musicdiscovery-capstone-prod" \
  uv sync --locked --extra model --extra production \
  --python /opt/anaconda3/envs/musicdiscovery/bin/python
"$HOME/.venvs/musicdiscovery-capstone-prod/bin/python" -c \
  'import torch, transformers, numpy, scipy, soundfile, azure.identity, azure.storage.blob; assert torch.backends.mps.is_available(); print("Imports and MPS available")'
```

The existing local base interpreter is CPython 3.10.21; the environment is isolated
(no system site packages). Keep this interpreter and environment locally available.
Always set `UV_PROJECT_ENVIRONMENT` as above; unqualified `uv sync` targets `.venv`.

The existing reviewed official metadata is used below. Its SHA-256 must equal
`f73260fd112b8cd42bcd4f7c8918fc66b19d9d4c7b97f4faedce524b59e95d6b`.
A different metadata file stops execution and needs investigation.

Read-only plan (no network, credentials, model loading, or output writes):

```sh
"$HOME/.venvs/musicdiscovery-capstone-prod/bin/python" -m capstone.extract_activations \
  --metadata experiments/hf_sae_verified/tracks.csv --mode dry-run
```

Tiny **one-track** training-split smoke run (real MPS inference, about 31 MB of
activation uploads with property verification; separate identity from production):

```sh
"$HOME/.venvs/musicdiscovery-capstone-prod/bin/python" -m capstone.extract_activations \
  --metadata experiments/hf_sae_verified/tracks.csv \
  --mode smoke --smoke-tracks 1 --audio-source official-range \
  --state-dir "$HOME/MusicCapstone/activation-smoke-v1"
```

Use the already authenticated Azure CLI session. If it has expired, run `az login`
and select the existing Azure for Students subscription. No storage credentials
are accepted as pipeline arguments or configuration. The uploader explicitly uses
`AzureCliCredential`, which avoids environment-key fallbacks.

**Later, only when ready to start the full run**, the exact command is:

```sh
cd /Users/aknurserhan/Documents/Capstone/musicdiscovery

$HOME/.venvs/musicdiscovery-capstone-prod/bin/python \
  -m capstone.extract_activations \
  --metadata experiments/hf_sae_verified/tracks.csv \
  --mode full \
  --audio-source official-range \
  --state-dir "$HOME/MusicCapstone/activation-production-v2"
```

This processes the official 19,922 training, 2,505 validation and 2,573 test tracks,
in separate groups. There is no reshuffle, substitution, normalization or temporal
subsampling. Run the **same command** to resume. Do not reuse a smoke state directory
for production. State should live on local disk outside cloud-synced Documents.

For a read-only local audio source, replace `--audio-source official-range` with
`--audio-source local --audio-root /absolute/path/to/fma_medium`. The root can
contain `NNN/NNNNNN.mp3` or flat track filenames. Only the current track is copied
to owned staging; source files are never deleted. Switching source mode changes
run identity and requires a different state directory.

## Data layout and integrity

Within account `aknurmusicgencapstone`, private container `fma-activations-v1`:

```text
hf-fma-medium-f32-v1/<full-run-identity-sha256>/
  run.json
  training/group-00000/layer-02.npy
  training/group-00000/layer-06.npy
  training/group-00000/layer-12.npy
  training/group-00000/layer-18.npy
  training/group-00000/layer-22.npy
  training/group-00000/manifest.json
  validation/group-00000/...
  test/group-00000/...
  failures/<event-id>.json
  complete.json
```

The run identity includes mode (smoke/full), exact selected population, official
metadata SHA-256, protocol, source-code hashes, package versions, model revision,
platform and audio source identity. Thus smoke and production use different prefixes.
Never modify code/dependencies midway through a run: resume rejects changed identity.

Each `.npy` is a plain, uncompressed, non-pickle float32 matrix, shape
`(included_tracks_in_group * 1497, 1024)`. The group manifest records nominal
selected track IDs, included tracks and their row offset/count, and explicit
`excluded_source_audio` records. Exclusions retain the exact track/split, source
archive/member, ZIP CRC where available, observed audio SHA-256, byte count,
decoder attempts, normalized ffmpeg diagnostic, run/group cursor and event ID.
No activation rows are created for excluded tracks and no replacement is selected.
The run identity and population retain all nominal official tracks; completion
reports selected, included, excluded, pending and unexpected-failure counts and
requires selected = included + excluded with no pending or unexpected failures.
The final usable cohort can be slightly smaller only through these documented
source-data-quality exclusions, not model-based filtering.

Included track records retain artist, split, source archive/member, observed audio
SHA-256 and ZIP CRC when
available, preprocessing/padding/trimming, exact retained token indices and range,
hook mapping checks, model revision, tensor dtype/shape and local tensor checksums.
Shard receipts include SHA-256, bytes and ETag. `run.json` holds the complete official
selected population, including tracks not yet attempted. This distinguishes failures
and pending tracks from a silently reduced cohort.

The runtime computes the real-token mask and checks the validated 1497-retained /
1504-decoder-position invariant; a discrepancy fails rather than truncating tokens.
On each process start, the first new track verifies all five hooks against HF hidden
states in that same forward pass. EnCodec remains on CPU; full decoder is MPS float32.

### Commit and recovery sequence

1. Take an OS process lock on the local state directory; bind it to `run.json`.
2. Look for a remote group manifest. If present, verify its identity and shard
   ETag/size/checksum metadata against the immutable upload receipts. Only the small JSON manifest is downloaded
   (ETag-conditioned, size-bounded to 16 MiB, and SHA-256 checked).
   Recover local commit records and clean remaining staging without re-extraction.
3. Otherwise stage each track as five durable, checksummed `.npy` files. Publish its
   local JSON only after all files are flushed and synced. Resume reuses only complete
   track records whose file hashes match. Incomplete tracks are recomputed.
4. Assemble layer shards one at a time. Compute local SHA-256 and durably persist
   expected digest/length/content type in an `.upload.json` sidecar before upload.
   Create Azure objects with `overwrite=False`, HTTPS and `validate_content=True`.
   The SDK sends transactional MD5 for service-side transport checks (4 MiB blocks).
   Store SHA-256 in blob metadata. HEAD/Get Properties must match byte length,
   checksum metadata and content type, with a nonempty ETag matching the upload
   response when available. Existing objects and create-only races are accepted
   only if these properties match; conflicts stop without overwriting. The account
   access tier is inherited; no specific tier is required or changed.
5. Persist upload receipts locally. Publish the immutable group manifest only after
   all five layers pass property verification. Verify the manifest upload with the
   same transport/property checks, without reading its body back.
6. Persist the local committed manifest, then remove only owned staging. A crash
   before/after remote manifest publication is recoverable. The cursor is an aid;
   verified manifests are authoritative. Publish `complete.json` only after every
   nominal group commits and the selected/included/excluded accounting reconciles.

Re-uploading after an interrupted upload recognizes matching size/checksum metadata/content type;
uncommitted Azure blocks are handled by the service. If acknowledgement is lost after
commit, resume finds the remote manifest. If local state is lost after a **partial**
group upload, recomputation can conflict if numerical bytes differ: the pipeline
stops. Recover the original staging instead of overwriting or silently branching.
A new local directory with the **same identity** can recover fully committed groups.

There is **no post-upload full-object readback**, for shards or manifests, and no
activation range spot-check. SHA-256 metadata is a client-provided expected hash,
not an independent Azure calculation of stored SHA-256. Transport checks plus
immutable writes/property receipts replace immediate end-to-end readback. ETag is
an object version identifier, not a content hash. Resume still downloads complete,
bounded JSON group manifests when needed to reconstruct state; it never downloads
activation arrays. Property checks detect changes to committed ETags.

**Required training downloader contract:** download to a temporary local file,
condition the request on the manifest receipt ETag, recompute SHA-256 over the
entire downloaded file, and require both exact byte length and equality with the
extraction manifest digest before loading any array or publishing it to a cache.
On mismatch, fail and quarantine/reject the file; never train from it. Then validate
float32 shape and split/offset metadata, with `allow_pickle=False`. No production
training downloader is implemented by this extraction-only change.

Do not run multiple hosts against one run at once. The local OS lock covers one host;
remote create-only writes prevent overwrite but are not a distributed inference lock.
Azure account-level retention/immutability policies are not changed by this code.

Unexpected failures stop at the affected track/group and write durable local
`state.json` plus an immutable failure event (best-effort mirrored to Azure). The
event records stage, track, group cursor and exception type. Arbitrary SDK exception
messages are omitted to avoid recording request or credential details. SoundFile
decode failure instead triggers a deterministic ffmpeg fallback (`-xerror`, mono
32 kHz float32 PCM); its output goes through the same full-window trim/pad/silence
checks. If both decoders fail, or decoded audio is empty, nonfinite, silent, or
requires more than 50 ms padding, the exact official track is durably recorded as
`excluded_source_audio` in the staged record and group manifest. This does not
substitute, skip silently, or create activation rows. A bounded failure diagnostic
and decoder attempts are retained. All other failures remain visible and block
completion. Ctrl-C or process termination leaves durable staging for resume.
A durable exclusion is reused on resume; included staged tensors are checksum-checked
and reused without re-running MusicGen.
A checksum conflict requires investigation/restoration, not deletion of production
objects. Keep local metadata/receipts until the extraction has been audited.

## Bounded audio acquisition: verified official host

[Official FMA documentation](https://github.com/mdeff/fma) distributes ZIP archives;
there is no documented stable URL scheme for individual excerpt files. The official
medium archive is `https://os.unil.cloud.switch.ch/fma/fma_medium.zip`.

A bounded probe on 2026-09-29 verified the actual host, not just `Accept-Ranges`:

- HEAD: 23,825,005,356 bytes; ETag `"5f09d48481a7c6d4c8035156c5bc5b2e-4545"`.
- Exact 206 responses with matching `Content-Range`, ETag and length for ZIP64 end
  records and the 2,046,045-byte central directory at byte 23,822,959,213.
- 25,002 archive entries, including audio plus archive documentation.
- Complete `fma_medium/000/000002.mp3`, BZIP2 ZIP method 12, 958,545 compressed bytes,
  960,738 decoded file bytes, ZIP CRC32 `3edded66`, observed SHA-256
  `879d4ecdd0911c20db8fbd5c6bde2d3647131211d6a190f7232534d52beb9e02`.
- Total probe payload was about 3 MB. The whole archive was not downloaded.

The implementation uses Python's standard ZIP/ZIP64/BZIP2 reader with a strict
bounded seekable HTTP adapter. Every request uses `If-Match`; identity, status,
exact byte range, length and content encoding are checked before consuming the body.
HTTP 200 in response to a range is rejected without downloading the archive.
Requests are at most 8 MiB, compressed/uncompressed members at most 16 MiB, and member
CRC is checked on complete read. At startup the MP3 member set must exactly equal
the official metadata population. There is one owned audio file at a time.
Observed SHA-256 plus ZIP CRC is member integrity evidence, **not** independent proof
of the publisher's full-archive SHA-1; the archive ETag is not a cryptographic hash.

If host range support changes or the source is unavailable, execution stops. The
fallback is an already available local/external-disk audio tree with one-track copying,
or later explicitly authorized preparation on a larger storage host. There is no
safe way to promise arbitrary individual ZIP members from a sequential-only host
without transferring preceding archive bytes. This implementation never silently
falls back to a 22 GiB download, unofficial mirror or replacement track.

## Storage and execution limits

- Per track: 6,131,712 bytes/layer; five layers = 30,658,560 bytes (29.24 MiB).
- 16-track staging group: 490,536,960 bytes (467.81 MiB), plus headers/JSON.
- Recovery tensors plus all assembled shards: 981,073,920 bytes (935.62 MiB).
- One audio member: at most 16 MiB. HTTP buffers are memory, not retained downloads.
- Local manifests grow over the run; budget **1.5 GiB total incremental state and
  staging**, excluding existing metadata/model cache and OS swap. Execution checks
  that state stays within this bound and conservatively requires 3.5 GiB free before
  each track/shard (1.5 GiB allowance plus 2 GiB reserve).
- Full remote activation payload: **766.464 GB**, before metadata and array headers.
  Extraction downloads **zero activation payload bytes from Azure**. Only HTTP
  response metadata and bounded JSON manifests on resume contribute egress;
  the former additional 766.464 GB verification download is removed.
  No pricing or Azure student-credit sufficiency has been assumed or checked.
- Existing model downloads are not part of the staging budget. The loader is local-only.

## SAE choices remain open

Both 4×/32× expansions and k=32/100 remain core conditions. No SAE trainer was added
and no broad feasibility study is needed for this implementation.

The authors' public [requirements](https://github.com/PapayaResearch/musicdiscovery/blob/main/requirements.txt)
pin `sae-lens==5.3.2`. Their [runner](https://github.com/PapayaResearch/musicdiscovery/blob/main/sae_components/musicgen_sae_training_runner.py)
delegates optimization to SAE Lens. The [released configuration](https://github.com/PapayaResearch/musicdiscovery/blob/main/conf/saeconfig/musicgen-main.yaml)
uses `mse_loss_normalization: null` and `normalize_activations: none`. These were
checked against the local reference files on 2026-09-29. Installed SAE Lens 5.3.2
`training/training_sae.py` uses `per_item_mse_loss.sum(dim=-1).mean()` with unreduced
coordinate squared error. The feasibility module uses a mean over both dimensions.
At width 1024 this differs by a factor of 1024. This is stronger implementation
confirmation than the earlier installed-library-only evidence, but not proof of the
exact environment used for every published checkpoint.

**Approval is still required before production SAE training** for loss reduction,
decoder-gradient projection timing, optimizer settings, batch sizes/device, seeds,
training token/update budgets and training shuffle/buffering. Extraction float32
storage does not decide these. Full extraction is a separate user-started operation.

## Tests

```sh
"$HOME/.venvs/musicdiscovery-capstone-prod/bin/python" -m unittest discover -s tests -v
git diff --check
```

New CPU tests cover exact HTTP ranges, ZIP64/BZIP2 reads and CRC failures, population
checks, float32/shape/finiteness, deterministic split grouping, tensor offsets,
checksums, Azure create-only/transport/property behavior, interruptions, lost commit replies,
local corruption, remote conflicts, source preservation, cleanup, process locks,
changed identity, bounded smoke selection, and dry-run side-effect boundaries.

### Verification performed on 2026-09-29

Updated validation results are recorded below after the bounded smoke completes.
The previous implementation's one-track readback tests are historical evidence;
they do not validate this revised integrity path.

Environment setup correction: an initial command omitted `UV_PROJECT_ENVIRONMENT`
and recreated the repository `.venv` with the locked production/model packages.
This was unintended; its prior contents could not be restored from known evidence.
`.venv-capstone` and the Anaconda base environment were not modified. The final
production environment is `$HOME/.venvs/musicdiscovery-capstone-prod`.

The full run still requires **at least 3.5 GiB free while inference is active**.
Space after process exit does not prove headroom under model/OS memory pressure.
The disk guard remains unchanged and preserves staging when it stops the run.
