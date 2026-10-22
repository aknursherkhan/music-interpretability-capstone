# Layer 6 / 4× / TopK-32 sentinel

This directory records the training logic used by the completed sentinel. The files under `source/` are byte-identical excerpts from the executed `capstone-sentinel-l6-4x-k32` package; `source_sha256.json` identifies them. They cover the budget policy, training observer, released recipe adapter, recovery state and Python RNG isolation.

This is **not a standalone training package**. The scripts import the original audited runtime and verify its inventory. To replay training, use the original complete package and pinned environment with the audited extraction metadata and authorized activation-store access. This public source record deliberately excludes the deployment bundle, cloud metadata, checkpoints, notebooks and duplicated upstream dependency trees. It does not bypass integrity checks to make an incomplete checkout appear runnable.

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
