# SAE feasibility benchmark : 2026-09-29

Historical protocol or engineering report. Current completion status and subsequent decisions are documented in [RESEARCH_STATUS.md](RESEARCH_STATUS.md).

Status: bounded engineering evidence; protocol TBDs remain unfrozen. All repository changes are uncommitted. No FMA-medium audio download, full extraction, production SAE training, or archived-output modification occurred.

**Measured outcome:** all 62 adaptive-search trials and 8 confirmations passed finite loss/weight checks. MPS confirms about 14.4k tokens/s for 4× at batch 4,096, and 1.43–1.63k tokens/s for 32× at batch 1,024. Recommend 4×/MPS as the first production-validation candidate, subject to learning curves and a real streaming check. Full production remains gated by storage and unresolved scientific budgets.

## Reproducibility and scope

- Artifact directory: `/Users/aknurserhan/.codex/.chatgpt-projects/g-p-6aa552d866a481919b6d26a533f0ee85/sae-feasibility-20260929`. Each trial has JSON timings/losses/memory plus a log; `cohort.json` records audio and activation SHA-256 identities and preprocessing; `source/`, `sweep.json`, `confirmation_plan.json`, and `provenance*.json` record source/configuration/runtime identities.
- Hardware: Apple M1, 8 CPU cores, 8 GiB unified RAM; macOS 15.6.1; PyTorch 2.3.0, NumPy 1.26.4; four PyTorch CPU threads; float32 optimization. MPS fallback was unset. MusicGen exits before SAE workers start.
- Source cohort: the fixed ten previously exposed official training tracks from `configs/smoke_tracks.json`: 000005, 000141, 000197, 000368, 000667, 000695, 000716, 001082, 001083, 001102. Their artist IDs and train labels remain in the cache provenance. This is an engineering convenience cohort, not a representative or held-out research sample.
- Existing caches were from the older ten-second path; the completed validated 30-second benchmark had discarded its activations. Only these ten tracks were regenerated using `benchmark_waveform`, pinned HF MusicGen-small revision `4c8334b02c6ec4e8664a91979669a501ec497792`, CPU EnCodec, MPS float32 full decoder, zero text states/mask, and runtime-derived real-token mask. All five startup hook checks had zero absolute error against HF hidden states.
- Each track: decoder length 1,504; layer-12 retained shape **1,497 × 1,024 float32**. Total **14,970 × 1,024**, **61,317,120 raw bytes**. No normalization or temporal subsampling. Seven tracks were padded by 749 samples; three were trimmed by 87 samples, preserving the validated 30-second rule.
- Extraction startup: model load 17.772 s; mapping/warm-up 12.222 s; per-track extraction/save sum 53.754 s. These regeneration costs are separate from every SAE timing.
- The first search overlapped CPU test execution briefly. A later worker stalled in local file reads while macOS offloaded files in Documents. Its controller/worker were stopped; completed results were preserved and the same source resumed outside Documents. NumPy 1.26.4 came from the existing local wheel cache. A temporary copy of the benchmark module was byte-identical; only the temporary `smoke.REPO` path was fixed to the original repository. Longer confirmations ran after tests and after relocation. An interrupted attempt has no completed timing and is not an OOM.

## Model and reference audit

Inspected the frozen protocol, validated HF benchmark/extraction core, archived preliminary SAE/trainer, released `conf/saeconfig/musicgen-main.yaml`, `musicgen_saeconfig.py`, `train_sae_on_musicgen.py`, its training runner, and installed SAE Lens 5.3.2 implementation. The released runner delegates optimization to SAE Lens; installed-library behavior is implementation evidence, not proof of the exact published checkpoint environment.

The new benchmark uses independent reference-shaped Kaiming encoder/decoder weights, zero encoder bias, nonnegative Top-K (select preactivations then ReLU), dense reconstruction, learned decoder bias subtracted before encoding and added after decoding, and unit dictionary atoms before every forward (stored as rows in the right-multiplied decoder matrix, equivalent to dictionary columns). Adam is explicitly `lr=3e-4`, `betas=(0.0,0.999)`, constant LR, default epsilon 1e-8, no weight decay, `foreach=False`; global gradient norm is clipped at 1.0. Encoder initialization is never the decoder transpose. No L1, auxiliary dead-feature loss, resampling, mixed precision, or convergence/early-stopping rule is included.

MSE is averaged over tokens **and coordinates**. Installed SAE Lens sums squared error across coordinates then averages tokens, so this benchmark loss has a 1/1,024 scale difference. This is explicit, not activation normalization. The installed trainer calls its decoder-gradient projection after the optimizer step, immediately before clearing gradients; that ineffective projection is omitted here. Decoder normalization is preserved before each forward. A production implementation must settle these details explicitly; this compact workload is not a claim of exact reference-training reproduction.

Geometric-median decoder bias uses Weiszfeld iterations over **all 14,970 raw vectors**, matching the installed routine’s epsilon 1e-6, maximum 100 iterations and relative objective tolerance 1e-20. It took **0.105 s**, stopping after **5 iterations** when the float32 objective ceased changing. This is numerical convergence at float32 precision, not a mathematically exact median. Bias-only coordinate MSE: **0.01439269**. No mean-bias substitute was used; the mean is only the iterative solver’s starting point. Each SAE copies the same measured bias; this one-time cost is excluded from update timings.

## Timing, adaptive search and memory definitions

Search: start at batch 32, double after a successful isolated trial, initially through 512; continue through 1,024/2,048/4,096 where the previous trial’s measured process high-water RSS and MPS driver allocation remain below 3 GiB. Stop on failure or the guard. The 4,096 ceiling is a bounded exploration limit, not a discovered hardware maximum. Every search trial has 3 warm-up and 20 measured updates. Confirm the fastest successful configuration below the guard with 10 warm-up and 30–200 measured updates, targeting about 30 seconds from the search rate. This selection is based only on throughput. No result-based scientific condition or seed selection occurs.

Each worker starts with fresh seed-42 weights and Adam state. Host activations are shuffled without replacement, carrying the final partial batch into a new permutation so no tail positions disappear. The sample is repeated as needed. Timed updates include host indexing, host-to-device delivery, decoder normalization, forward/backward, clipping, Adam, explicit MPS synchronization and finite loss/gradient checks. Per-update memory queries and Python interpreter/import startup are outside the timer. Data loading, model/optimizer construction and warm-up (including first Adam allocations) are reported separately. Final parameter finiteness is also checked.

RSS is process resident memory; high-water RSS includes startup. MPS current allocation measures tensors at step boundaries; driver allocation includes allocator/cache/Metal overhead. These share unified RAM and **must not be added** to RSS. Samples can miss transient device peaks. PyTorch 2.3 on this Mac exposes no reliable CUDA-style reserved/peak-device metric or `recommended_max_memory`; these are unavailable, not zero. The 3-GiB guard is conservative and checks completed trials, not a guarantee against an OS-level kill. Workers catch OOM/numerical errors; a 300-second process watchdog records timeout/abnormal exits.

### Longer confirmation results

| Device | Expansion | k | Batch | Init s | Warm-up s | Mean ms | Median ms | Tokens/s | Peak RSS GiB | MPS driver GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cpu | 4× | 32 | 4096 | 0.611 | 4.257 | 431.32 | 430.16 | 9,496 | 0.752 | N/A |
| cpu | 4× | 100 | 4096 | 0.706 | 4.621 | 476.12 | 473.63 | 8,603 | 0.720 | N/A |
| cpu | 32× | 32 | 4096 | 1.173 | 39.540 | 3704.42 | 3739.52 | 1,106 | 2.172 | N/A |
| cpu | 32× | 100 | 4096 | 1.049 | 37.437 | 3669.42 | 3590.03 | 1,116 | 2.216 | N/A |
| mps | 4× | 32 | 4096 | 1.054 | 3.378 | 284.21 | 281.22 | 14,412 | 0.341 | 1.307 |
| mps | 4× | 100 | 4096 | 1.062 | 2.755 | 282.79 | 268.03 | 14,484 | 0.332 | 1.307 |
| mps | 32× | 32 | 1024 | 1.544 | 6.585 | 629.75 | 630.52 | 1,626 | 0.540 | 2.528 |
| mps | 32× | 100 | 1024 | 1.181 | 6.005 | 714.97 | 703.42 | 1,432 | 0.646 | 2.528 |

Confirmation lengths are reported below; each has 30–200 timed updates. “Init” is model/optimizer construction only; the shared geometric median adds 0.105 s on this sample. Detailed load costs and memory are below/in JSON.

| Device | Expansion | k | Timed updates | Largest passed batch | Load s | Timed total s | Sampled RSS GiB | MPS tensors GiB | First/last 10-update MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cpu | 4 | 32 | 70 | 4096 | 0.051 | 30.19 | 0.752 | N/A | 0.011431 → 0.007929 |
| cpu | 4 | 100 | 63 | 4096 | 0.067 | 30.00 | 0.653 | N/A | 0.011417 → 0.007306 |
| cpu | 32 | 32 | 30 | 4096 | 0.075 | 111.13 | 1.608 | N/A | 0.010350 → 0.008716 |
| cpu | 32 | 100 | 30 | 4096 | 0.066 | 110.08 | 1.631 | N/A | 0.008987 → 0.007316 |
| mps | 4 | 32 | 101 | 4096 | 0.084 | 28.71 | 0.181 | 0.127 | 0.011431 → 0.007049 |
| mps | 4 | 100 | 116 | 4096 | 0.085 | 32.80 | 0.183 | 0.125 | 0.011417 → 0.005506 |
| mps | 32 | 32 | 42 | 2048 | 0.073 | 26.45 | 0.108 | 1.001 | 0.010632 → 0.008740 |
| mps | 32 | 100 | 50 | 2048 | 0.085 | 35.75 | 0.161 | 1.002 | 0.009585 → 0.007168 |

MPS 32× batch 2,048 passed but exceeded the 3-GiB guard: driver allocations reached 4.030 GiB for k=32 and 3.030 GiB for k=100. The k=32 run slowed to 255 tokens/s. No 32× MPS batch 4,096 was attempted; both confirmations therefore used batch 1,024. Other searches reached the explicit 4,096 ceiling without discovering an allocation maximum.

Largest passed batch is a tested lower bound on capacity, not a maximum feasible batch. MSE trends are training-only numerical sanity signals on repeated correlated positions; they establish neither generalization, convergence nor feature quality.

### All adaptive-search measurements

| Trial (device, expansion, k, batch) | Status | Init s | Warm s | Mean ms | Median ms | Tokens/s | Peak RSS GiB | MPS tensors GiB | MPS driver GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cpu-x4-k32-b32.json | passed | 0.862 | 0.164 | 30.78 | 29.98 | 1,039 | 0.520 | N/A | N/A |
| cpu-x4-k32-b64.json | passed | 0.852 | 0.139 | 37.53 | 36.12 | 1,705 | 0.528 | N/A | N/A |
| cpu-x4-k32-b128.json | passed | 0.697 | 0.144 | 54.83 | 49.33 | 2,334 | 0.522 | N/A | N/A |
| cpu-x4-k32-b256.json | passed | 0.730 | 0.177 | 50.11 | 49.47 | 5,108 | 0.514 | N/A | N/A |
| cpu-x4-k32-b512.json | passed | 0.664 | 0.286 | 105.90 | 96.59 | 4,835 | 0.564 | N/A | N/A |
| cpu-x4-k32-b1024.json | passed | 0.997 | 0.412 | 132.53 | 132.60 | 7,726 | 0.569 | N/A | N/A |
| cpu-x4-k32-b2048.json | passed | 0.634 | 0.678 | 230.53 | 230.25 | 8,884 | 0.782 | N/A | N/A |
| cpu-x4-k32-b4096.json | passed | 0.612 | 1.262 | 433.26 | 432.54 | 9,454 | 0.760 | N/A | N/A |
| cpu-x4-k100-b32.json | passed | 0.645 | 0.129 | 32.31 | 30.67 | 990 | 0.398 | N/A | N/A |
| cpu-x4-k100-b64.json | passed | 0.613 | 0.147 | 34.58 | 33.60 | 1,851 | 0.452 | N/A | N/A |
| cpu-x4-k100-b128.json | passed | 0.690 | 0.202 | 43.63 | 40.93 | 2,934 | 0.432 | N/A | N/A |
| cpu-x4-k100-b256.json | passed | 0.767 | 0.204 | 67.45 | 65.31 | 3,795 | 0.443 | N/A | N/A |
| cpu-x4-k100-b512.json | passed | 0.703 | 0.321 | 85.90 | 83.96 | 5,960 | 0.512 | N/A | N/A |
| cpu-x4-k100-b1024.json | passed | 0.760 | 0.364 | 124.95 | 124.57 | 8,195 | 0.569 | N/A | N/A |
| cpu-x4-k100-b2048.json | passed | 0.606 | 0.714 | 244.60 | 243.63 | 8,373 | 0.792 | N/A | N/A |
| cpu-x4-k100-b4096.json | passed | 0.599 | 1.375 | 479.63 | 470.84 | 8,540 | 0.771 | N/A | N/A |
| cpu-x32-k32-b32.json | passed | 0.873 | 2.543 | 633.43 | 628.54 | 51 | 1.429 | N/A | N/A |
| cpu-x32-k32-b64.json | passed | 0.936 | 1.584 | 578.68 | 537.50 | 111 | 1.470 | N/A | N/A |
| cpu-x32-k32-b128.json | passed | 0.908 | 1.499 | 452.40 | 387.13 | 283 | 1.506 | N/A | N/A |
| cpu-x32-k32-b256.json | passed | 1.029 | 2.176 | 757.02 | 765.21 | 338 | 1.560 | N/A | N/A |
| cpu-x32-k32-b512.json | passed | 0.952 | 3.367 | 821.06 | 781.36 | 624 | 1.627 | N/A | N/A |
| cpu-x32-k32-b1024.json | passed | 0.955 | 3.284 | 1111.11 | 1090.73 | 922 | 1.510 | N/A | N/A |
| cpu-x32-k32-b2048.json | passed | 0.921 | 5.758 | 2107.38 | 2078.79 | 972 | 1.786 | N/A | N/A |
| cpu-x32-k32-b4096.json | passed | 1.104 | 11.573 | 3917.27 | 3885.30 | 1,046 | 2.090 | N/A | N/A |
| cpu-x32-k100-b32.json | passed | 0.913 | 1.220 | 316.81 | 263.99 | 101 | 1.554 | N/A | N/A |
| cpu-x32-k100-b64.json | passed | 1.004 | 2.870 | 503.52 | 340.01 | 127 | 1.492 | N/A | N/A |
| cpu-x32-k100-b128.json | passed | 1.252 | 5.627 | 682.85 | 603.83 | 187 | 1.446 | N/A | N/A |
| cpu-x32-k100-b256.json | passed | 1.068 | 3.098 | 983.35 | 959.79 | 260 | 1.460 | N/A | N/A |
| cpu-x32-k100-b512.json | passed | 1.209 | 3.354 | 1103.63 | 1068.55 | 464 | 1.596 | N/A | N/A |
| cpu-x32-k100-b1024.json | passed | 1.019 | 3.396 | 1122.79 | 1037.20 | 912 | 1.621 | N/A | N/A |
| cpu-x32-k100-b2048.json | passed | 0.964 | 6.832 | 2150.45 | 2137.51 | 952 | 1.710 | N/A | N/A |
| cpu-x32-k100-b4096.json | passed | 1.166 | 12.017 | 3840.32 | 3625.15 | 1,067 | 2.228 | N/A | N/A |
| mps-x4-k32-b32.json | passed | 1.337 | 1.311 | 21.10 | 21.07 | 1,516 | 0.315 | 0.126 | 1.028 |
| mps-x4-k32-b64.json | passed | 1.098 | 0.633 | 31.54 | 27.40 | 2,029 | 0.319 | 0.126 | 1.030 |
| mps-x4-k32-b128.json | passed | 0.958 | 0.475 | 24.90 | 24.68 | 5,140 | 0.320 | 0.127 | 1.034 |
| mps-x4-k32-b256.json | passed | 0.821 | 0.436 | 31.41 | 30.45 | 8,151 | 0.318 | 0.127 | 1.049 |
| mps-x4-k32-b512.json | passed | 0.892 | 0.430 | 46.52 | 45.34 | 11,006 | 0.326 | 0.125 | 1.057 |
| mps-x4-k32-b1024.json | passed | 1.491 | 2.495 | 113.56 | 103.56 | 9,017 | 0.317 | 0.126 | 1.089 |
| mps-x4-k32-b2048.json | passed | 1.396 | 1.150 | 203.73 | 184.18 | 10,052 | 0.327 | 0.157 | 1.151 |
| mps-x4-k32-b4096.json | passed | 1.156 | 1.447 | 299.59 | 295.89 | 13,672 | 0.322 | 0.127 | 1.307 |
| mps-x4-k100-b32.json | passed | 0.865 | 0.375 | 21.20 | 20.62 | 1,509 | 0.322 | 0.126 | 1.028 |
| mps-x4-k100-b64.json | passed | 0.756 | 0.300 | 22.96 | 22.57 | 2,788 | 0.357 | 0.126 | 1.030 |
| mps-x4-k100-b128.json | passed | 11.503 | 0.981 | 37.66 | 36.73 | 3,399 | 0.168 | 0.126 | 1.034 |
| mps-x4-k100-b256.json | passed | 1.528 | 0.493 | 33.67 | 32.40 | 7,603 | 0.314 | 0.127 | 1.049 |
| mps-x4-k100-b512.json | passed | 1.139 | 0.395 | 51.69 | 50.51 | 9,906 | 0.288 | 0.126 | 1.057 |
| mps-x4-k100-b1024.json | passed | 1.293 | 0.579 | 74.70 | 72.43 | 13,708 | 0.340 | 0.127 | 1.089 |
| mps-x4-k100-b2048.json | passed | 1.246 | 0.722 | 141.17 | 138.79 | 14,507 | 0.324 | 0.173 | 1.151 |
| mps-x4-k100-b4096.json | passed | 1.274 | 1.037 | 258.79 | 247.32 | 15,827 | 0.321 | 0.125 | 1.276 |
| mps-x32-k32-b32.json | passed | 1.237 | 3.254 | 160.39 | 159.57 | 200 | 0.533 | 1.001 | 2.042 |
| mps-x32-k32-b64.json | passed | 1.023 | 1.246 | 159.40 | 158.87 | 402 | 0.615 | 1.001 | 2.057 |
| mps-x32-k32-b128.json | passed | 0.956 | 0.821 | 179.91 | 178.87 | 711 | 0.645 | 1.002 | 2.089 |
| mps-x32-k32-b256.json | passed | 0.926 | 1.009 | 230.09 | 225.95 | 1,113 | 0.649 | 1.004 | 2.159 |
| mps-x32-k32-b512.json | passed | 0.981 | 2.131 | 408.27 | 417.89 | 1,254 | 0.626 | 1.001 | 2.276 |
| mps-x32-k32-b1024.json | passed | 2.460 | 2.486 | 723.09 | 718.40 | 1,416 | 0.524 | 1.001 | 2.528 |
| mps-x32-k32-b2048.json | passed | 1.836 | 15.505 | 8035.22 | 4098.34 | 255 | 0.542 | 1.001 | 4.030 |
| mps-x32-k100-b32.json | passed | 1.171 | 1.263 | 179.79 | 180.13 | 178 | 0.538 | 1.001 | 2.042 |
| mps-x32-k100-b64.json | passed | 1.029 | 1.049 | 178.42 | 167.64 | 359 | 0.632 | 1.001 | 2.059 |
| mps-x32-k100-b128.json | passed | 0.988 | 1.021 | 192.77 | 192.15 | 664 | 0.642 | 1.002 | 2.089 |
| mps-x32-k100-b256.json | passed | 1.012 | 0.966 | 270.60 | 263.53 | 946 | 0.648 | 1.004 | 2.159 |
| mps-x32-k100-b512.json | passed | 1.049 | 1.456 | 395.56 | 387.68 | 1,294 | 0.610 | 1.001 | 2.307 |
| mps-x32-k100-b1024.json | passed | 1.441 | 2.126 | 608.96 | 605.80 | 1,682 | 0.540 | 1.002 | 2.528 |
| mps-x32-k100-b2048.json | passed | 1.274 | 3.440 | 1125.82 | 1125.54 | 1,819 | 0.612 | 1.002 | 3.030 |

Completed search trials: 62; longer confirmations: 8. Recorded unsuccessful trials: 0. No recorded OOM or numerical failures.

## Parameter and checkpoint estimates

| Expansion | Features | Parameters | Model FP32 MB | Model + Adam moments MB | + gradients MB |
| --- | --- | --- | --- | --- | --- |
| 4 | 4096 | 8,393,728 | 33.575 | 100.725 | 134.300 |
| 32 | 32768 | 67,142,656 | 268.571 | 805.712 | 1074.282 |

Raw tensor estimates exclude serialization metadata, activations, temporary tensors, runtime and allocator overhead. Adam step scalars are negligible. A resumable checkpoint also needs configuration, RNG/shuffle position, scheduler/training counters and data identities. No production model/checkpoint was saved.

## Production budget projections, not commitments

Training population: **19,922 × 1,497 = 29,823,234 vectors/layer**. One nominal coverage pass processes 29,823,234 tokens; 2 and 5 passes process 59,646,468 and 149,116,170. These are coverage scenarios, not measured convergence targets. Updates are `ceil(processed_tokens / batch)` with a shortened final batch if exact accounting is required; do not silently drop the tail.

| Device | Expansion | k | Batch | Updates / pass | 1-pass measured-rate range h | 2 passes h | 5 passes h | 1-pass planning envelope h |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cpu | 4 | 32 | 4096 | 7,282 | 0.87–0.87 | 1.74 | 4.36 | 0.87–1.74 |
| cpu | 4 | 100 | 4096 | 7,282 | 0.96–0.96 | 1.93 | 4.81 | 0.96–1.93 |
| cpu | 32 | 32 | 4096 | 7,282 | 7.49–7.56 | 14.98 | 37.46 | 7.49–14.98 |
| cpu | 32 | 100 | 4096 | 7,282 | 7.26–7.42 | 14.84 | 37.11 | 7.42–14.84 |
| mps | 4 | 32 | 4096 | 7,282 | 0.57–0.57 | 1.15 | 2.87 | 0.57–1.15 |
| mps | 4 | 100 | 4096 | 7,282 | 0.54–0.57 | 1.14 | 2.86 | 0.57–1.14 |
| mps | 32 | 32 | 1024 | 29,125 | 5.09–5.10 | 10.19 | 25.47 | 5.09–10.19 |
| mps | 32 | 100 | 1024 | 29,125 | 5.69–5.78 | 11.57 | 28.92 | 5.78–11.57 |

The measured-rate range uses mean versus median update time; it is not a confidence interval. The planning envelope is explicitly a 1×–2× overhead sensitivity, not a measured sustained-run slowdown. Add model/bias initialization, real shard I/O, validation, checkpointing and any pauses; thermal throttling and contention over hours remain unmeasured. The confirmation run is an engineering throughput test, not a way to determine a sufficient number of optimization updates.

| Device | Expansion | Candidate seeds | 10 conditions × 1 pass, h | × 2 passes, h | × 5 passes, h |
| --- | --- | --- | --- | --- | --- |
| mps | 4 | 1 | 5.7 | 11.5 | 28.7 |
| mps | 4 | 3 | 17.2 | 34.4 | 86.0 |
| mps | 4 | 5 | 28.7 | 57.3 | 143.3 |
| mps | 32 | 1 | 54.4 | 108.8 | 272.0 |
| mps | 32 | 3 | 163.2 | 326.4 | 815.9 |
| mps | 32 | 5 | 272.0 | 543.9 | 1359.9 |
| cpu | 4 | 1 | 9.2 | 18.4 | 45.9 |
| cpu | 4 | 3 | 27.5 | 55.1 | 137.6 |
| cpu | 4 | 5 | 45.9 | 91.8 | 229.4 |
| cpu | 32 | 1 | 74.6 | 149.1 | 372.8 |
| cpu | 32 | 3 | 223.7 | 447.4 | 1118.5 |
| cpu | 32 | 5 | 372.8 | 745.7 | 1864.2 |

Ten main conditions means 5 layers × 2 k values for **one** selected expansion. If both expansions are run scientifically, add their separate costs. All layer timings here are extrapolated from layer 12; raw activation scales and sparsity can differ. Candidate seed counts 1/3/5 illustrate linear cost; one seed cannot characterize seed variation, and three or five are not statistically justified by this benchmark alone. Set a time budget and preregister repeated-run counts after a bounded validation learning-curve pilot, before selecting scientific outcomes.

**Activation extraction is separate:** the earlier 8.056-s/track benchmark gives approximately **56 h nominal for 25,000 tracks**. Extract each chosen layer’s activations once and reuse/stream them across k settings and seeds. Do not multiply these 56 h by ten SAE conditions or by seed count. If storage cannot retain the cache, repeated extraction changes that cost and must be planned explicitly.

## Activation buffering, shards and disk

| Population | Tracks | Storage | One layer GB | One layer GiB | Five layers GB | Five layers GiB |
| --- | --- | --- | --- | --- | --- | --- |
| Training | 19,922 | float32 | 122.156 | 113.767 | 610.780 | 568.833 |
| Training | 19,922 | float16 | 61.078 | 56.883 | 305.390 | 284.417 |
| All splits | 25,000 | float32 | 153.293 | 142.765 | 766.464 | 713.825 |
| All splits | 25,000 | float16 | 76.646 | 71.383 | 383.232 | 356.913 |

Raw estimates exclude headers, manifests/checksums, temporary staging, indexes and audio. Internal-disk free space was only 10.92 GiB at the I/O check; even one full training layer cannot be cached there. Provision a local, non-cloud-offloaded external SSD or another suitable storage/compute host before production. Budget capacity for the chosen layers and precision plus substantial staging/headroom; a nominal 1-TB drive can accommodate the raw five-layer float32 all-split estimate but needs a concrete free-space audit including audio and overhead.

| Format | File MB | Write + fsync s | Warm read/convert/copy s | Warm MB/s | Shuffle delivery s | Relative RMSE | Max abs error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| float32 | 61.317 | 0.0536 | 0.0280 | 2187 | 0.0141 | 0.0000000 | 0.0000000 |
| float16 | 30.659 | 0.0213 | 0.0348 | 882 | 0.0095 | 0.0002061 | 0.0004882 |

This is a **61-MB float32 / 31-MB float16 sample**, with OS-cached reads, on the benchmark filesystem. It does not establish cold or sustained external-SSD bandwidth. Float16 round-trip error is measured only at layer 12; storage quantization is not normalization, and its effect on learned features needs validation before freezing cache precision. All SAE trials used original float32 values.

Recommended design: immutable **split- and layer-specific shards**, about 64 tracks per shard (95,808 vectors: 392.43 MB float32 or 196.21 MB float16), with a manifest mapping track ID, artist, official split, source hash, retained position range, shape/dtype, model/source identity and shard checksum. Training has 312 such shards, with a shorter final shard. Failures remain explicit manifest records rather than silently changing membership.

Stream sequential slices from memory-mapped shards into a bounded **65,536-vector float32 host buffer (256 MiB)**; a second prefetched buffer adds another 256 MiB. Convert float16 on CPU only if that storage choice is validated. Avoid loading whole dictionaries of tracks or full layers into RAM. Shuffle shard order per pass using a saved seed, mix slices from several shuffled shards to reduce temporal clustering, then permute buffer rows and emit batches without replacement. Carry all tails forward; every retained position is covered exactly once per coverage pass. Save shard order, per-shard cursor and shuffle/RNG state for restart. This is blockwise approximate global shuffling, not a uniform permutation over 29.82M vectors; measure whether mixing is sufficient. Keep validation/test in separate deterministic streams, never in training buffers.

Budget 512 MiB for double buffers plus index arrays, batches and conversion temporaries, in addition to measured SAE/runtime memory. Start with one buffer for 32× on 8 GiB and profile under real system pressure before enabling prefetch. Required sustained input bandwidth is tokens/sec × 4,096 bytes (float32) or × 2,048 (float16): approximately **59 MB/s float32 or 30 MB/s float16** at the confirmed 4× MPS rate, and **5.9–6.7 MB/s float32** for 32× MPS. Verify these rates on the actual target storage. Reuse the same immutable shards across all k/seed runs; no full-layer concatenation is necessary.

## Recommendations for the six TBDs

1. **Expansion:** use 4× as the first local validation candidate because its measured memory/throughput cost is lower. 32× is mechanically feasible in this bounded workload, but its slower dense Adam workload and larger memory footprint need a clear scientific benefit or a stronger training host. Feasibility alone cannot choose dictionary quality.
2. **Batch:** use **MPS batch 4,096 for 4× and 1,024 for 32×** as engineering candidates; CPU batch 4,096 also passed. Keep headroom for the proposed streaming buffer. Largest passed batches are lower bounds on capacity. Confirm performance and optimization behavior with real shard delivery before freezing a production batch; large-batch throughput does not imply equal learning efficiency.
3. **Device:** prefer **MPS**, which was faster in all four expansion/k comparisons: 4× gives ~14.4k vs CPU 8.6–9.5k tokens/s; 32× gives 1.43–1.63k vs CPU ~1.11k. Keep CPU as a measured fallback and check memory headroom with real buffering; do not infer SAE device choice from decoder inference speed.
4. **Training tokens/updates:** budget explicitly in full-population coverage passes (29.823M tokens/pass), then use validation reconstruction, feature activity/deadness and stability learning curves to decide whether 1, 2, 5 or more passes are needed. This benchmark cannot freeze convergence or an exact production token/update budget.
5. **Seeds:** one seed is appropriate only for engineering iteration; the report shows costs for 3 and 5 independent seeds. Choose and preregister a feasible repeated-run count after setting the total compute allowance and inspecting pilot variability; no seed count is scientifically resolved by one ten-track timing run.
6. **Buffering/sharding:** retain all positions, store immutable separate split/layer shards, stream and mix with a bounded host buffer, and provision sufficient non-offloaded storage. Float16 is a storage candidate with measured bounded-sample quantization error, not yet a frozen scientific choice. Full float32 caches do not fit on the current internal disk.

## Limitations and validation

The cohort has ten previously exposed training tracks and strongly correlated adjacent positions; it cannot establish medium-scale musical diversity, cross-layer raw-scale behavior, convergence, generalization, interpretability, dead-feature recovery or seed variance. Repeating 14,970 vectors in the confirmation is deliberate throughput measurement. Dense Top-K reconstruction/Adam could be accelerated with a different implementation, but no such speedup is assumed. Shared-system load, compression/offloading and thermal behavior affect timings. Device memory peaks and sustained external-storage performance remain unmeasured.

Verification: **36 tests passed**, including **10 new CPU-safe SAE tests** covering bias/Top-K behavior, independent initialization/unit decoder atoms, optimizer settings and finite updates, non-mean geometric median, full raw cache shape/precision/finiteness, incomplete/tampered cache rejection, atomic result publication, and simulated OOM/nonfinite-trial recording. Existing HF and manifest checks passed. Whitespace/diff and unchanged protocol/archive checks are recorded in the task summary.

## Re-run

Use the existing Python environment with NumPy 1.26.4 and a local pinned HF checkpoint. No installation or network is required. Choose a new external run directory; extraction resumes only with matching provenance/checksums. Avoid cloud-offloaded directories. From the repository:

```sh
python -m capstone.sae_feasibility --stage extract --run /local/sae-run --audio-root /existing/ten-track/audio
python -m capstone.sae_feasibility --stage prepare --run /local/sae-run
python -m capstone.sae_feasibility --stage sweep --run /local/sae-run --max-batch 512 --warmup 3 --steps 20
# For a successful candidate, e.g. one selected by the search:
python -m capstone.sae_feasibility --stage trial --run /local/sae-run --device mps --expansion 4 --k 32 --batch 512 --warmup 10 --steps 200 --result /local/sae-run/confirm.json
```

The saved `sae_confirm.py` and `sae_io.py` in the artifact directory reproduce the bounded adaptive extensions/confirmations and I/O microbenchmark. Search resume rejects changed source/cache identity. Trial JSON/logs and source snapshots remain outside Git. The frozen protocol is unchanged.
