# Upstream workflow (historical reference)

The text below was inherited from the upstream musicdiscovery project. Its paper results, checkpoints, acknowledgments and concept-discovery claims belong to the upstream authors, not this capstone. Use the root README for current capstone results. Paths in the commands are relative to the repository root.

# Discovering and Steering Interpretable Concepts in Large Generative Music Models

![Python version](https://img.shields.io/badge/python-3.10-blue)
![Package version](https://img.shields.io/badge/version-0.1.0-green)
![GitHub license](https://img.shields.io/github/license/PapayaResearch/musicdiscovery)

> [!NOTE]
> Code for the **ICLR 2026** paper **[Discovering and Steering Interpretable Concepts in Large Generative Music Models](https://arxiv.org/abs/2505.18186)**. You can find examples in our interactive dashboard [here](https://musicdiscovery.media.mit.edu/dashboard).

We introduce a method to discover musical concepts by training sparse autoencoders (SAEs) on the residual stream activations of a transformer-based music generation model (MusicGen), and then to automatically label such concepts.

## Installation

### Requirements

Create the environment as shown below (we recommend using `uv`):

```bash
conda create -n musicdiscovery python=3.10
conda activate musicdiscovery
conda install -c conda-forge ffmpeg
pip install uv
uv pip sync requirements.txt
```

If you plan to run Essentia labeling, download required TensorFlow models once:

```bash
./scripts/dl_essentia.sh
```

## Data

This codebase will currently support the following datasets:
- **MusicSet**: 10-second audio clips (MusicSet corpus) configured in `conf/dataset/musicset.yaml`. This is the dataset we use in the paper's results, but it has since unfortunately been taken down.
- **FMA**: Clips from the Free Music Archive (small/large) configured in `conf/dataset/fma-small.yaml` and `conf/dataset/fma-large.yaml`

Override the default cache location for these with `general.cache_dir` in the configuration if needed.

## Configuration

> [!IMPORTANT]
> We use [Hydra](https://hydra.cc/) to configure everything. The configuration can be found in `conf/config.yaml`, with specific sub-configs in sub-directories of `conf/`.

The default config has `model=musicgen-small` and `dataset=fma-small`.

### Caching Activations

This step is optional but recommended for faster subsequent training runs. It caches the activations of a MusicGen model's layer for the specified dataset.

```bash
python3 cache_activations_with_musicgen.py \
  model=musicgen-small \
  dataset=fma-small \
  saeconfig=musicgen-main \
  cacheconfig=musicgen-main \
  saeconfig.hook_layer=21
```

### Training the Sparse Autoencoder (SAE)

This step trains a sparse autoencoder, either by obtaining activations as needed, or from the cached activations from the previous step.

```bash
python3 train_sae_on_musicgen.py \
  model=musicgen-small \
  dataset=fma-small \
  saeconfig=musicgen-main \
  saeconfig.use_cached_activations=true \
  saeconfig.cached_activations_path="$(pwd)/outputs/<path-to-cached-activations>" \
  saeconfig.hook_layer=21
```

### Extracting SAE-Encoded Concept Features

This will apply the trained SAE to the validation set of the given dataset, and write the encoded features to disk. The config's `evaluation.checkpoints_dir` should point to the directory where the SAE model checkpoints are saved.

```bash
python3 extract_concepts.py \
  dataset=fma-small \
  evaluation.checkpoints_dir="$(pwd)/outputs/<path-to-checkpoints-dir>"
```

This writes `validation-features.pt` (by default) under each discovered checkpoint subdirectory.

### Labeling Concepts

Labeling the concepts requires a few extra steps.

1) collect max-activating example candidates:

```bash
python3 scripts/collect_samples.py \
  --features-dir "$(pwd)/outputs/<path-to-checkpoints-dir>" \
  --features-file validation-features.pt
```

Note the `--dataset` argument (you may need to set this).

2) label the concepts using Essentia (you may need to first run `./scripts/dl_essentia.sh`):

```bash
python3 scripts/label_concepts-essentia.py \
  --input_dir concepts_validation-features \
  --set validation-features_pct-selective \
  --output_file data/labels_essentia.jsonl \
  --n_workers 16
```

3) label the concepts using Gemini.

Set up credentials for `google.genai` (for example via `GEMINI_API_KEY` or equivalent Google AI auth config), then:

```bash
python3 scripts/label_concepts-gemini.py \
  --features_path concepts_validation-features \
  --output_file data/concepts_gemini.jsonl \
  --model gemini-3-flash-preview \
  --jobs 32
```

### Concept Embeddings, Additional Metrics

Compute CLAP-based embeddings and coherence:

```bash
python3 scripts/concept_embeddings.py \
  --input_dir concepts_validation-features \
  --num_workers 16

python3 scripts/concept_coherence.py \
  --input_dir concepts_validation-features \
  --num_workers 16

# Download the CLAP checkpoint
wget https://huggingface.co/lukewys/laion_clap/resolve/main/music_audioset_epoch_15_esc_90.14.pt -O data/music_audioset_epoch_15_esc_90.14.pt

python3 scripts/compute_clapscore.py \
  --input_dir concepts_validation-features \
  --essentia_file data/labels_essentia.jsonl \
  --gemini_file data/concepts_gemini.jsonl \
  --outfile data/scores_clap.json
```

If you switch input directories between runs, remove the old cached file lists so scripts rescan from the right source:

```bash
rm -f feature_dirs.json feature_dirs_cache.json
```

### Compressing Audio for Dashboard

If you want to quickly compress the audio files for deployment (e.g. in an interactive dashboard, like ours):

```bash
python3 scripts/compress_tree_of_audio.py \
  --input_dir concepts_validation-features \
  --output_dir dashboard_audio \
  --num_workers 16
```

### Auxiliary Scripts

Additional helper scripts in `scripts/` include checkpoint gathering and more:
- `scripts/gather_checkpoints.py`

## Steering

### Generating Steered Audio

First, run a bootstrap pass to steer all available features and identify the most steerable ones. Omit `--features` to steer all features. Note that `PLACEHOLDER` is a literal token in the checkpoint path — the script replaces it with each SAE name automatically:

```bash
python3 steering_concepts.py \
  --checkpoint /path/to/PLACEHOLDER/facebook/musicgen-large/cfg.json \
  --dataset concepts_validation-features \
  --output results/bootstrap
```

### Evaluating Bootstrap Results

Evaluate the bootstrap audio to identify the most steerable features:

```bash
python3 evaluate_steering.py \
  --results results/bootstrap/musicgen-large \
  --dataset concepts_validation-features \
  --output results/bootstrap/musicgen-large/evaluation_results.json
```

### Analyzing Bootstrap Results

Rank features by steering improvement and export `top_steerable_features.json`:

```bash
python3 scripts/analyze_steering_results.py \
  --results results/bootstrap/musicgen-large/evaluation_results.json \
  --strength 1.0 \
  --baseline 3
```

This writes `top_steerable_features.json` and `steering_improvement_distributions.png` alongside the results file.

### Targeted Steering

Run a targeted pass on the top features using `--features`, optionally sweeping multiple strengths:

```bash
python3 steering_concepts.py \
  --checkpoint /path/to/PLACEHOLDER/facebook/musicgen-large/cfg.json \
  --dataset concepts_validation-features \
  --output results/steered \
  --features results/bootstrap/musicgen-large/top_steerable_features.json \
  --strengths 0.5 1.0 2.0
```

### Evaluating Steered Audio

Evaluate the generated audio against feature examples using CLAP embeddings:

```bash
python3 evaluate_steering.py \
  --results results/steered/musicgen-large \
  --dataset concepts_validation-features \
  --output results/steered/musicgen-large/evaluation_results.json
```

### Analyzing Results

Compute steering improvement metrics, rank features, and export a LaTeX table:

```bash
python3 scripts/analyze_steering_results.py \
  --results results/steered/musicgen-large/evaluation_results.json \
  --strength 1.0 \
  --baseline 3
```

This writes `top_steerable_features.json` and `steering_improvement_distributions.png` alongside the results file.

### Collecting Audio Samples

Collect the top-activating feature example audios for the top steerable features:

```bash
python3 scripts/collect_concept_samples.py \
  --json results/steered/musicgen-large/top_steerable_features.json \
  --data-dir concepts_validation-features \
  --output-dir collected_features
```

Collect the corresponding baseline and steered audio files into a flat directory:

```bash
python3 scripts/collect_steered_samples.py \
  --features results/steered/musicgen-large/top_steerable_features.json \
  --results results/steered/musicgen-large \
  --output collected_steered \
  --strength 1.0
```

## Analysis Notebooks

Jupyter notebooks under `analysis/` run the visualizations and other analyses described in the paper. They include:
- `analysis/plot_feature_layer_analysis.ipynb`: Analyzes feature counts and layer activations.
- `analysis/plot_clap_scores_analysis.ipynb`: Analyzes CLAP scores across model variants and layers.
- `analysis/utils.py`: Supporting functions for the analysis notebooks.

## Checkpoints

We currently host SAE checkpoints on AWS S3 (cfg = config, w = weights, sp = sparsity).

### MusicGen-Small

| exp |   k | L2                                                                                                                                                                                                                                                                                                                                                                                                          | L6                                                                                                                                                                                                                                                                                                                                                                                                          | L12                                                                                                                                                                                                                                                                                                                                                                                                            | L18                                                                                                                                                                                                                                                                                                                                                                                                            | L22                                                                                                                                                                                                                                                                                                                                                                                                            |
| --: | --: | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|   4 |  32 | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_1/facebook/musicgen-small/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_1/facebook/musicgen-small/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_1/facebook/musicgen-small/sparsity.safetensors)       | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_5/facebook/musicgen-small/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_5/facebook/musicgen-small/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_5/facebook/musicgen-small/sparsity.safetensors)       | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_11/facebook/musicgen-small/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_11/facebook/musicgen-small/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_11/facebook/musicgen-small/sparsity.safetensors)       | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_17/facebook/musicgen-small/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_17/facebook/musicgen-small/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_17/facebook/musicgen-small/sparsity.safetensors)       | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_21/facebook/musicgen-small/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_21/facebook/musicgen-small/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_21/facebook/musicgen-small/sparsity.safetensors)       |
|   4 | 100 | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_1/facebook/musicgen-small/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_1/facebook/musicgen-small/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_1/facebook/musicgen-small/sparsity.safetensors)    | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_5/facebook/musicgen-small/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_5/facebook/musicgen-small/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_5/facebook/musicgen-small/sparsity.safetensors)    | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_11/facebook/musicgen-small/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_11/facebook/musicgen-small/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_11/facebook/musicgen-small/sparsity.safetensors)    | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_17/facebook/musicgen-small/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_17/facebook/musicgen-small/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_17/facebook/musicgen-small/sparsity.safetensors)    | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_21/facebook/musicgen-small/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_21/facebook/musicgen-small/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_21/facebook/musicgen-small/sparsity.safetensors)    |
|  32 |  32 | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_1/facebook/musicgen-small/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_1/facebook/musicgen-small/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_1/facebook/musicgen-small/sparsity.safetensors)    | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_5/facebook/musicgen-small/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_5/facebook/musicgen-small/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_5/facebook/musicgen-small/sparsity.safetensors)    | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_11/facebook/musicgen-small/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_11/facebook/musicgen-small/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_11/facebook/musicgen-small/sparsity.safetensors)    | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_17/facebook/musicgen-small/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_17/facebook/musicgen-small/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_17/facebook/musicgen-small/sparsity.safetensors)    | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_21/facebook/musicgen-small/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_21/facebook/musicgen-small/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_21/facebook/musicgen-small/sparsity.safetensors)    |
|  32 | 100 | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_1/facebook/musicgen-small/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_1/facebook/musicgen-small/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_1/facebook/musicgen-small/sparsity.safetensors) | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_5/facebook/musicgen-small/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_5/facebook/musicgen-small/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_5/facebook/musicgen-small/sparsity.safetensors) | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_11/facebook/musicgen-small/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_11/facebook/musicgen-small/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_11/facebook/musicgen-small/sparsity.safetensors) | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_17/facebook/musicgen-small/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_17/facebook/musicgen-small/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_17/facebook/musicgen-small/sparsity.safetensors) | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_21/facebook/musicgen-small/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_21/facebook/musicgen-small/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_21/facebook/musicgen-small/sparsity.safetensors) |

### MusicGen-Large

| exp |   k | L2                                                                                                                                                                                                                                                                                                                                                                                                          | L12                                                                                                                                                                                                                                                                                                                                                                                                            | L24                                                                                                                                                                                                                                                                                                                                                                                                            | L36                                                                                                                                                                                                                                                                                                                                                                                                            | L46                                                                                                                                                                                                                                                                                                                                                                                                            |
| --: | --: | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|   4 |  32 | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_1/facebook/musicgen-large/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_1/facebook/musicgen-large/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_1/facebook/musicgen-large/sparsity.safetensors)       | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_11/facebook/musicgen-large/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_11/facebook/musicgen-large/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_11/facebook/musicgen-large/sparsity.safetensors)       | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_23/facebook/musicgen-large/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_23/facebook/musicgen-large/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_23/facebook/musicgen-large/sparsity.safetensors)       | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_35/facebook/musicgen-large/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_35/facebook/musicgen-large/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_35/facebook/musicgen-large/sparsity.safetensors)       | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_45/facebook/musicgen-large/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_45/facebook/musicgen-large/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_32_45/facebook/musicgen-large/sparsity.safetensors)       |
|   4 | 100 | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_1/facebook/musicgen-large/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_1/facebook/musicgen-large/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_1/facebook/musicgen-large/sparsity.safetensors)    | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_11/facebook/musicgen-large/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_11/facebook/musicgen-large/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_11/facebook/musicgen-large/sparsity.safetensors)    | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_23/facebook/musicgen-large/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_23/facebook/musicgen-large/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_23/facebook/musicgen-large/sparsity.safetensors)    | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_35/facebook/musicgen-large/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_35/facebook/musicgen-large/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_35/facebook/musicgen-large/sparsity.safetensors)    | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_45/facebook/musicgen-large/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_45/facebook/musicgen-large/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-4_k_100_45/facebook/musicgen-large/sparsity.safetensors)    |
|  32 |  32 | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_1/facebook/musicgen-large/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_1/facebook/musicgen-large/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_1/facebook/musicgen-large/sparsity.safetensors)    | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_11/facebook/musicgen-large/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_11/facebook/musicgen-large/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_11/facebook/musicgen-large/sparsity.safetensors)    | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_23/facebook/musicgen-large/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_23/facebook/musicgen-large/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_23/facebook/musicgen-large/sparsity.safetensors)    | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_35/facebook/musicgen-large/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_35/facebook/musicgen-large/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_35/facebook/musicgen-large/sparsity.safetensors)    | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_45/facebook/musicgen-large/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_45/facebook/musicgen-large/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_32_45/facebook/musicgen-large/sparsity.safetensors)    |
|  32 | 100 | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_1/facebook/musicgen-large/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_1/facebook/musicgen-large/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_1/facebook/musicgen-large/sparsity.safetensors) | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_11/facebook/musicgen-large/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_11/facebook/musicgen-large/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_11/facebook/musicgen-large/sparsity.safetensors) | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_23/facebook/musicgen-large/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_23/facebook/musicgen-large/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_23/facebook/musicgen-large/sparsity.safetensors) | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_35/facebook/musicgen-large/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_35/facebook/musicgen-large/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_35/facebook/musicgen-large/sparsity.safetensors) | [cfg](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_45/facebook/musicgen-large/cfg.json) [w](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_45/facebook/musicgen-large/sae_weights.safetensors) [sp](https://music-discovery-sae-checkpoints.s3.amazonaws.com/sae-32_k_100_45/facebook/musicgen-large/sparsity.safetensors) |

To download them all:

```bash
BASE="https://music-discovery-sae-checkpoints.s3.amazonaws.com"

download_bundle() {
  for exp in 4 32; do
    for k in 32 100; do
      for layer in "$@"; do
        prefix="sae-${exp}_k_${k}_${layer}/facebook/${MODEL}"
        outdir="sae-${exp}_k_${k}_layer_$((layer + 1))/${MODEL}"
        mkdir -p "$outdir"
        echo "Downloading ${prefix}"
        curl -fL -o "${outdir}/cfg.json" "${BASE}/${prefix}/cfg.json"
        curl -fL -o "${outdir}/sae_weights.safetensors" "${BASE}/${prefix}/sae_weights.safetensors"
        curl -fL -o "${outdir}/sparsity.safetensors" "${BASE}/${prefix}/sparsity.safetensors"
      done
    done
  done
}

MODEL="musicgen-small"; download_bundle 1 5 11 17 21
MODEL="musicgen-large"; download_bundle 1 11 23 35 45
```

## Citing & Acknowledgements

If this work was useful, please cite the following paper:
```bibtex
@article{singh2026discovering,
 title={Discovering and Steering Interpretable Concepts in Large Generative Music Models},
 author={Singh, Nikhil and Cherep, Manuel and Maes, Pattie},
 booktitle={The Fourteenth International Conference on Learning Representations},
 year={2026},
 url={https://arxiv.org/abs/2505.18186},
}
```

We gratefully acknowledge AWS for providing computational resources through the AWS Research and Engineering Studio (RES) pilot program. We thank Brian McCarthy and Jared Novotny for their valuable support, and Peter Fisher (MIT ORCD) for making this collaboration happen. The authors acknowledge the MIT Office of Research Computing and Data for providing high performance computing resources that have contributed to the research results reported within this paper. MC is supported by a fellowship from “la Caixa” Foundation (ID 100010434) with code LCF/BQ/EU23/12010079. We also thank Michael Casey, Anna Huang, and the HAI-Res lab for supportive comments.
