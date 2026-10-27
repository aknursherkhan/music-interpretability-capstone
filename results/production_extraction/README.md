# Production activation extraction and accounting

The completed v2 run retained 24,976 FMA-medium tracks from the official 25,000-track population. Twenty-four source tracks were excluded under the decode-failure policy; pending tracks and unexpected failures are both zero. [state.json](state.json) preserves the final local completion receipt. [accounting.json](accounting.json) records the protocol and independently aggregates all local group commit metadata.

| Split | Retained tracks | Positions per layer | Groups | Five-layer shards |
| --- | ---: | ---: | ---: | ---: |
| Training | 19,901 | 29,791,797 | 1,246 | 6,230 |
| Validation | 2,504 | 3,748,488 | 157 | 785 |
| Held-out test | 2,571 | 3,848,787 | 161 | 805 |

MusicGen-small block outputs were recorded for layers 2, 6, 12, 18 and 22, corresponding to zero-based blocks 1, 5, 11, 17 and 21. Each excerpt contributes 1,497 positions with 1,024 float32 coordinates. Inputs use 30 seconds of mono 32-kHz audio, zero text states and zero attention mask; retained positions contain real tokens in all four delayed codebooks. The protocol includes no activation normalization or temporal subsampling.

The extraction run identifier is `701b7fd280b321aefa307f7d5043b00e0f78688512c51602e0923214ffdea79b`. It equals the SHA-256 of the original `run.json`. Its Azure activation prefix is `fma-activations-v1/hf-fma-medium-f32-v1/<run_id>/`. Remote storage availability was not rechecked during this documentation audit. Local group metadata establish the accounting summarized here.

## Code and reproduction

[extract_activations.py](../../capstone/extract_activations.py), [fma_audio.py](../../capstone/fma_audio.py), [activation_store.py](../../capstone/activation_store.py) and [production tests](../../tests/test_production_extraction.py) were preserved on `hf-capstone-v1` through commit `1bb0874` and integrated into `main` in this update. The [production protocol](../../docs/PRODUCTION_EXTRACTION.md) supplies commands, storage requirements, exclusion rules and restart behavior.

Original local metadata reside under `~/MusicCapstone/activation-production-v2/`. Reproducing extraction requires official FMA audio, metadata, the pinned MusicGen revision and authorized external storage. The current audit reads accounting metadata only. Downstream analysis keeps held-out test audio and activations outside training and validation evaluation.
