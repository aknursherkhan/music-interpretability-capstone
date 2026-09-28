# Hugging Face Experiment V1 protocol

Status: scientific choices frozen; production extraction and SAE training gated
on the feasibility decisions below. Recorded 2026-09-29 for `hf-capstone-v1`.
This document specifies the next experiment; it does not report a completed
FMA-medium run or change the existing implementation.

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
- [Earlier experiment report](../experiments/hf_sae_verified/run/EXPERIMENT_REPORT.md),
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
files before production extraction. The current manifest audit covers
FMA-small only. The benchmark's 25,000-track medium estimate is a planning basis,
not verification that all those files are present and usable.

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
samples. Larger shortfalls fail. Empty, nonfinite or silent inputs also fail
under the validated benchmark checks. **Never substitute another track.**

The common duration and start avoid an arbitrary interior crop and expose the
model to the whole distributed excerpt. Mono/32 kHz matches the validated input
path. The narrow padding allowance handles observed decoding/resampling
shortfalls without replacing identities or accepting materially shorter clips:
seven benchmark tracks required 749 samples (23.40625 ms) each. Record native
sample rate/channels/frame count, pre-padding resampled length, trimming,
padding samples and padding duration. Retain failures in provenance and resolve
them explicitly; do not silently redefine the cohort.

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
reconstruction at different active-feature budgets. Dictionary expansion and
training budgets remain open; the earlier experiment's optimizer and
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
Likewise, storage quantization is separate: benchmark float16 storage estimates
and error checks do not by themselves freeze the production cache format.

## TBD: dedicated SAE feasibility benchmark

Benchmark representative raw activations from this 30 s HF path before freezing
any of the following. A layer-12 trial can assess feasibility, but does not prove
convergence or justify layer-wide scientific conclusions.

| Unresolved choice | Evidence needed before freezing |
| --- | --- |
| Primary dictionary expansion: **4× vs 32×** | Compare 4,096 vs 32,768 features at width 1,024; measure memory, throughput and numerical stability for both k settings. |
| **SAE batch size** | Measure viable batches with training/optimizer memory and realistic activation delivery. |
| **Exact training/update/token budget** | Use measured throughput and declared coverage/repetition; specify updates and processed training tokens explicitly. |
| **Number of seeds** | Set a feasible repeated-run budget before outcome-based selection. |
| **SAE device: MPS vs CPU** | Compare actual optimization workloads; decoder inference speed does not settle SAE training speed. |
| **Activation buffering/sharding strategy** | Measure disk/memory/I/O needs and decide storage precision, shard layout and loading/shuffling while preserving splits and all positions. |

The HF benchmark estimates 76.646 GB per layer and 383.232 GB for all five layers
at medium scale in raw float16, excluding overhead. It discarded activations
and trained no SAE. Those estimates motivate the feasibility work; they do not
establish that the full pipeline fits. Record benchmark settings/results and
freeze remaining implementation details explicitly rather than inheriting pilot
defaults or treating released defaults as a complete paper run specification.

## Known deviations from the reference paper

- **Corpus and context:** official FMA-medium partitions and full 30 s excerpts
  replace MusicSet and the released 10 s MusicSet configuration. Distribution,
  clip duration and token populations differ.
- **Implementation and hardware:** HF Transformers, its delayed-codebook boundary
  handling, zero-text path and MPS float32 decoder execution replace the
  AudioCraft reference path. Hook equality within HF does not establish
  cross-framework activation equivalence.
- **Training configuration:** expansion, budget, seeds, device and buffering are
  unresolved. Shared Top-K/MSE and k values do not imply identical optimization
  or reproduction of the paper's checkpoints.
- **Evidence scope:** SAE reconstruction and held-out evaluation do not reproduce
  the reference study's automated semantic labeling, CLAP evaluation, human
  validation or generation steering. Good reconstruction or genre association
  alone does not establish interpretable concepts or causal control.

## Not yet authorized

**Do not start full FMA-medium activation extraction/caching or production SAE
training until the dedicated SAE feasibility benchmark has resolved and frozen
all six TBDs above.** A successful ten-track decoder benchmark is not this gate.
Medium manifest/provenance and failure checks must also be established before
production use. Record the frozen decisions and obtain authorization to proceed;
this protocol alone is not authorization for a full run.

The current task authorizes this document only: no code changes, dataset
extraction, training, FMA-large expansion or commit. Future bounded feasibility
work is a prerequisite, not an activity performed or authorized by this edit.
