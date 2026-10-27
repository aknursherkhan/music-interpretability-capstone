# Hugging Face Experiment V1 protocol

Historical protocol or engineering report. Current completion status and subsequent decisions are documented in [RESEARCH_STATUS.md](RESEARCH_STATUS.md).

Status: extraction protocol finalized on 2026-09-29 for `hf-capstone-v1`.
Production implementation and bounded validation are authorized. A full extraction
run is a separate explicit action; none is launched by this task. SAE training
choices listed below still require approval. This is not a completed dataset run.

## Scope and evidence

V1 studies sparse representations of real FMA audio in Hugging Face MusicGen.
It is an adaptation of the AudioCraft/MusicSet reference study, not an exact
replication. The following local materials are the evidence base:

- [HF benchmark](HF_BENCHMARK.md), especially the completed ten-track MPS run
  `hf-30s-20260928T161410Z-02beafe1`, and its
  [implementation](../capstone/hf_benchmark.py).
- [Official FMA-small manifest audit](FMA_MANIFEST.md): provenance, split and
  failure-handling principles. Its measured small-subset counts do not establish
  medium-subset counts or audio availability.
- Earlier experiment report, retained externally at `experiments/hf_sae_verified/run/EXPERIMENT_REPORT.md`,
  especially extraction, SAE design and paper comparison, and the
  [process record](../experiments/hf_sae_verified/PROCESS_LOG.md).
- Released reference [MusicSet configuration](../conf/dataset/musicset.yaml),
  [SAE configuration](../conf/saeconfig/musicgen-main.yaml), and
  [training](../train_sae_on_musicgen.py) and
  [caching](../cache_activations_with_musicgen.py) entry points.

The earlier report describes a different experiment. Its 5–15 s crop, two-layer
selection, normalization, every-fifth-token training, batch size, seed count and
training deadline are not inherited by V1. Released reference defaults are
implementation evidence, not proof of the exact settings of every published
checkpoint; this protocol makes no stronger paper claim.

## Frozen methodology and rationale

### 1. Dataset and held-out partitions

**FMA-medium is the primary dataset.** It expands the real-audio population
beyond the earlier small studies while keeping the initial scale below
FMA-large. Preserve the official `training`, `validation` and `test` assignments;
do not shuffle tracks into new splits, rebalance into a convenience cohort, or
silently exclude earlier pilot tracks.

Establish medium membership, exact split counts, artist overlap, archive paths,
source hashes and missing/corrupt audio from official metadata and the actual
files before production extraction. The existing manifest builder supports the official nested small+medium subset:
25,000 tracks, with 19,922 training, 2,505 validation and 2,573 test tracks.
Validate these counts and artist separation against the official metadata before
extraction; membership does not establish audio availability or successful decoding.

Fit SAEs only on the training split. Preserve validation for model selection and
reserve test data for evaluation after choices are fixed. Use all retained
positions for validation/test evaluation as well as the training population.
Keep track identities and split labels with every activation artifact; validate
artist separation rather than assuming the small-subset audit transfers. This
protects evaluation from training leakage. Temporal positions within a track
are correlated and must not be represented as independent musical examples.

**FMA-large is a later scale extension**, not the primary dataset or an automatic
fallback. Its additional storage and compute require a separate decision.

### 2. Audio preprocessing

Use the **full 30.0 s from t=0** of each distributed clip, with **mono, 32 kHz,
float32** waveform input. Average channels to mono and resample before assessing
length. Keep the first 960,000 samples if longer. If shorter by **at most 1,600
samples (50 ms, inclusive)** after resampling, right-pad with zeros to 960,000
samples. Larger shortfalls remain invalid; they are recorded as source-audio
quality exclusions rather than padded beyond the limit. SoundFile is the primary
decoder. If SoundFile cannot decode a file, run deterministic ffmpeg decoding
with error-exit-on-decode-error enabled, producing mono 32 kHz PCM, then apply
the same trim, padding, finite-value and silence checks. Record which decoder was
used and its attempts. If both decoders fail, or the decoded source is empty,
nonfinite, silent or too short for the 50 ms allowance, durably exclude that
official source track with its identity and diagnostic provenance. **Never
substitute another track.**

The common duration and start avoid an arbitrary interior crop and expose the
model to the whole distributed excerpt. Mono/32 kHz matches the validated input
path. The narrow padding allowance handles observed decoding/resampling
shortfalls without replacing identities or accepting materially shorter clips:
seven benchmark tracks required 749 samples (23.40625 ms) each. Record native
sample rate/channels/frame count when available, decoder output rate and length,
pre-padding resampled length, trimming, padding samples and padding duration.
The nominal run population remains the official 25,000 tracks. The final usable
cohort may be slightly smaller only by explicitly documented irrecoverable
source-audio exclusions; these are source-data-quality decisions, not model-based
filtering. Group manifests separate included tracks from excluded tracks, retain
official split provenance, and create no activation rows for exclusions. Completion
must account for every selected track as included or excluded, with no pending or
unexpected failures. Retain every exclusion and unexpected failure in provenance.

### 3. Model, conditioning and inference

Use **`facebook/musicgen-small` through Hugging Face Transformers**, with the
validated pinned checkpoint revision
`4c8334b02c6ec4e8664a91979669a501ec497792`. Record the actual model revision,
package versions and source/configuration identities for each run. This preserves
the locally validated model path and makes later comparisons auditable.

Use **MPS float32 decoder inference** in evaluation/inference mode. The validated
benchmark uses CPU EnCodec, a full 24-block decoder and one track per inference
batch. Float32 retains the precision used for mapping validation. CPU-only
checks can validate a code path but do not satisfy or benchmark primary MPS
inference; do not silently relabel a CPU fallback as the primary run. SAE
training device remains a separate TBD.

Use **unconditional/zero-text conditioning**: zero text states and a zero text
attention mask, as in the validated HF path. This avoids introducing descriptive
text as an additional source of feature associations. It does not remove the
context supplied by the audio tokens. HF zero-text behavior is not evidence of
numerical equivalence to AudioCraft conditioning.

### 4. Activation sites and token retention

Collect residual block outputs before the final decoder layer normalization:

| Reported layer (one-based) | HF decoder block index (zero-based) |
| --- | --- |
| 2 | 1 |
| 6 | 5 |
| 12 | 11 |
| 18 | 17 |
| 22 | 21 |

These fixed sites span early through late decoder depth for layer comparisons.
The completed benchmark empirically validated every selected hook against the
corresponding Hugging Face `hidden_states` entry in the same forward pass,
with zero absolute error at all five sites. Repeat the mapping check on the
real checkpoint at extraction startup; layer names alone are not validation.

Apply the validated HF delayed-codebook construction and retain only positions
containing real audio tokens in **all four codebooks**, excluding special-token
boundaries. For all ten full-length benchmark inputs, the observed decoder
sequence length was **1504**, and each selected layer retained **1497 × 1024**
float32 values. Derive the real-token mask and sequence dimensions at runtime,
validate codebook alignment and per-layer shape/dtype/finiteness, and record
actual lengths. Treat those observed lengths as consistency evidence; investigate
discrepancies rather than blindly slicing to 1497 or assuming 1504 universally.
Zero waveform padding allowed above is distinct from special-token boundaries.

**Use all retained positions for primary SAE training, with no temporal
subsampling.** Neither a 128-position cap nor the earlier `[::5]` shortcut is a
primary V1 design. Keeping all eligible positions avoids discarding short-lived
activation patterns and an arbitrary temporal sampling choice. It does not make
neighboring positions independent or guarantee better learned features.

The released MusicSet configuration specifies 126,093 samples, 10 s and context
size 501; the entry points set `training_tokens = n_samples × context_size`, and
the SAE configuration has unrestricted `seqpos_slice: [null]`. That supports a
full-context intent and a configured budget of 63,172,593 tokens, not a claim
that the paper explicitly reports that many cached vectors in every run.
At the observed HF length, 25,000 × 1497 = 37,425,000 vectors per layer across
**all splits**. Only the verified training split supplies SAE training vectors;
this population arithmetic does not freeze optimizer updates, epochs or total
tokens processed. Storage pressure should inform buffering/sharding, not silently
change the scientific choice to retain every eligible position.

### 5. SAE objective and activation scale

Use a **Top-K SAE with reconstruction mean squared error (MSE)** and evaluate
both **k=32 and k=100**. These choices preserve the reference method's sparse
reconstruction framework and its two sparsity settings, allowing comparison of
reconstruction at different active-feature budgets. Both **4× and 32× expansions** crossed with **k=32 and k=100** are core
experiment conditions, at every selected layer. Training budgets remain open; the earlier experiment's optimizer and
initialization settings are not automatically frozen by this document.

**Do not normalize activations before SAE training or evaluation.** Feed residual
vectors in their original activation coordinates: no fitted mean subtraction,
RMS standardization, whitening or per-vector norm rescaling. This agrees with
the released reference setting `normalize_activations: none` and the current
HF benchmark, and removes the earlier project's preprocessing deviation.

Centering/scaling changes the input distribution, reconstruction target and
numerical loss/gradient scale. Per-vector normalization additionally removes
magnitude variation; per-coordinate scaling changes relative error weighting.
Keeping raw activations preserves their magnitude information and avoids adding
an unsupported preprocessing choice. It is not a claim that normalization is
always harmful. Raw scales may differ across layers, so raw MSE alone does not
rank their semantic quality, and optimization must be benchmarked at those scales.
A learned SAE decoder bias and normalization of decoder dictionary weights are
separate model choices, not preprocessing normalization of input activations.
Production activation storage is **float32**, with no quantization or activation
normalization. Earlier float16 estimates and archived experiments remain historical
evidence and do not define this cache.

## Production extraction and storage

Use Apple Silicon MPS float32 decoder inference and CPU EnCodec. Extract all five
layers together, preserving every valid delayed-codebook position. Revalidate hook
mapping on the first extracted track after each process start. Record actual token
indices, count, shape and preprocessing; unexpected full-context lengths stop the
run for investigation instead of silently changing the retention policy.

Use deterministic groups of **16 tracks within each official split**, sorted by
track ID. Shards are layer-specific, immutable float32 arrays with per-track offsets.
Never combine training, validation and test in one shard. Store a versioned run
identity, official population, source metadata hashes, runtime/source provenance,
track audio hashes, preprocessing, mapping checks, token indices/ranges, shard
checksums, upload receipts, failures and resume state. Smoke artifacts have a separate
namespace from production. Checkpoint locally using durable atomic writes, and
publish immutable group manifests to Azure after all five layer shards verify.
A group is committed only after its remote manifest verifies. Resume pending uploads
before extracting more tracks. Existing objects are recognized by exact size, SHA-256 metadata and content type;
committed receipts additionally pin ETags. Any mismatch is a conflict; never overwrite.

Azure destination: private container `fma-activations-v1` in storage account
`aknurmusicgencapstone`, Belgium Central, Azure for Students. Authenticate with
Azure Identity `AzureCliCredential` using the existing `az login` session. No keys,
connection strings, SAS tokens or credential material in source, configuration,
logs or Git. Persist local SHA-256 before create-only uploads, enable SDK
transactional MD5 transport validation, and verify HEAD properties (exact size,
SHA-256 metadata, content type, and ETag) before removing local staging. Inherit the
account tier. No full-object post-upload verification download is performed.
SHA-256 metadata is the expected client hash, not a server-computed SHA-256.
Resume reads bounded JSON manifests and checks shard properties, never shard bodies.
The future training downloader must verify full local SHA-256 and byte length
against the extraction manifest, using its ETag, before any array is used.

Use the isolated persistent local environment
`$HOME/.venvs/musicdiscovery-capstone-prod`, created with the exact lockfile and
model/production extras. Setup and import/MPS verification commands are in
[the production guide](PRODUCTION_EXTRACTION.md). Do not use cloud-placeholder
`.venv-capstone` or an OS-temporary environment for multi-day extraction.

At the observed 1497×1024 shape, float32 storage is 6,131,712 bytes/track/layer:
153.293 GB/layer, **766.464 GB total** (713.825 GiB), before overhead. A 16-track
five-layer group is about **468 MiB**. Bounded audio fetching and one-at-a-time
shard assembly uses about **936 MiB** at peak; including durable manifests,
budget **1.5 GiB** incremental local state. Reserve at least
2 GiB of free disk beyond the staging allowance. Existing model caches, metadata,
OS swap and other applications are separate. Never accumulate the full archive or
full activation population locally.

Official FMA distributes ZIP archives, not a documented individual-track API.
Use remote member access only after validating actual host byte-range responses,
archive identity and ZIP member checksums; fail closed if support changes. Keep
network requests, member sizes and local cache bounded. Also support existing
local audio, copying only the current track to owned staging; do not delete inputs.
The implementation guide records host probe evidence and the fallback limitations.
No full-archive download or automatic mirror/substitute is authorized.

## SAE methodology decisions still requiring approval

The completed [SAE feasibility report](SAE_FEASIBILITY_2026-09-29.md) provides bounded
engineering evidence; do not rerun broad feasibility studies. Keep both 4× and 32×,
k=32/100. MPS batches 4096 (4×) and 1024 (32×) are measured candidates, not approved
production training settings. Batch size, device, seeds, update/token budgets,
optimizer details and streaming/shuffling policy still need a training specification.
These training decisions do not block implementing the settled extraction cache.

**MSE scaling is unresolved.** `capstone/sae_feasibility.py` averages squared error
over tokens and coordinates. The released `musicgen_sae_training_runner.py` delegates
to SAE Lens; its config has `mse_loss_normalization: null`. The inspected installed
SAE Lens 5.3.2 sums coordinates and averages tokens, giving a factor of 1024 at this
width. Neither activation normalization nor storage precision resolves this.
The authors' public requirements also pin SAE Lens 5.3.2 (verified 2026-09-29);
their runner delegates to it. See [implementation evidence and run instructions](PRODUCTION_EXTRACTION.md).
Approve the loss reduction and associated optimizer settings before production SAE training. Also resolve the
reported decoder-gradient projection timing difference. Do not silently adopt the
feasibility objective or claim exact reproduction of published checkpoints.

## Known deviations from the reference paper

- **Corpus and context:** official FMA-medium partitions and full 30 s excerpts
  replace MusicSet and the released 10 s MusicSet configuration. Distribution,
  clip duration and token populations differ.
- **Implementation and hardware:** HF Transformers, its delayed-codebook boundary
  handling, zero-text path and MPS float32 decoder execution replace the
  AudioCraft reference path. Hook equality within HF does not establish
  cross-framework activation equivalence.
- **Training configuration:** both expansions are retained; budget, seeds, device,
  loss reduction and training buffering remain unresolved. Shared Top-K/MSE and k values do not imply identical optimization
  or reproduction of the paper's checkpoints.
- **Evidence scope:** SAE reconstruction and held-out evaluation do not reproduce
  the reference study's automated semantic labeling, CLAP evaluation, human
  validation or generation steering. Good reconstruction or genre association
  alone does not establish interpretable concepts or causal control.

## Execution boundaries

This task authorizes production extraction code, focused CPU-safe tests, dry-run
planning and bounded verification. **Do not launch the 25,000-track extraction,
download the full FMA-medium archive, train production SAEs, commit or push.**
Use the explicit full-run command in the implementation guide only when the user
chooses to start it. Failures remain visible and block declaring the dataset complete;
there is no substitution, implicit cohort reduction or reshuffle.
