# Layer 6 / 4× / TopK-32 sentinel

This directory records the training logic used by the completed sentinel. The six files listed in `source_sha256.json` are byte-identical excerpts from the executed `capstone-sentinel-l6-4x-k32` package; `source_sha256.json` identifies them. They cover the budget policy, training observer, released recipe adapter, recovery state and Python RNG isolation.

Training replay requires the original complete deployment package, its pinned runtime, audited extraction metadata and authorized activation-store access. The scripts import sibling deployment modules and verify their inventories. The repository retains selected source for inspection; full deployment bundles, checkpoint state and dependency trees remain external.

## Compute transition

Local production training encountered storage and memory pressure on the Mac. Compute moved to Kaggle CUDA while Azure retained the activation corpus and durable checkpoint generations. The exact day of the local failure is unresolved in the retrospective [research log](https://app.notion.com/p/406623f498498136bdc6c34f70078237). The transition preserved the intended corpus and frozen scientific recipe. Recovery retains model, optimizer, sampler/buffer and random-number state. The final RNG guard isolates storage operations from training randomness.

## Executed condition

| Setting | Value |
| --- | --- |
| Base model | facebook/musicgen-small |
| Layer / zero-based block | 6 / 5 |
| Input / SAE dimensions | 1,024 / 4,096 |
| Activation | TopK-32 then ReLU |
| Precision / seed / batch | float32 / 42 / 32 |
| Requested / completed vectors | 29,791,797 / 29,791,808 |
| Completed optimizer steps | 930,994 |
| Validation probe | 4,096 fixed rows from eight seeded shards |
| Runtime | Python 3.10.21; PyTorch 2.3.0, CUDA 12.1; SAE Lens 5.3.2 |

The recipe preserves the released optimization, sparsity-loss term, buffer mixing, 5% L1 warmup and final-20% LR decay. Global RNGs are explicitly seeded. The policy selected the shorter horizon before production training; the larger option in the code was not run. Benchmark weights were discarded. The horizon was not extended during resume.

The original package uses sibling directories `sentinel`, `cuda_recovery_rngfix` and `cuda_migration_v2`. Its sentinel entry point takes `prepare` or `train`, a local root, a unique run prefix, available GPU hours/session duration and explicit storage-read/write opt-ins. Resume uses the existing frozen plan and verified checkpoint. The public copy is for review and provenance; use the original deployment instructions and inventory when executing it.

The source hashes permit comparison with that package without publishing it. The completed counters and probe milestones are recorded in [`results/layer6_validation/sentinel_probe.csv`](../../results/layer6_validation/sentinel_probe.csv). Exact replay additionally depends on the original input order, metadata, environment and checkpoint/RNG state; the source excerpts alone cannot establish it.


## Definitive cache

The completed cache supersedes the October 22 in-progress status. [build_definitive_validation_cache.py](source/build_definitive_validation_cache.py) is the builder preserved with the cache. It records sparse events, preactivation aggregates, cutoff values and reconstruction sufficient statistics. [Step 1](../../results/layer6_v2/01_cache_validation/README.md) verifies this cache; [Steps 2–8A](../../README.md) document its subsequent use. The [artifact register](../../docs/ARTIFACTS.md) identifies the full external package and manifest.
