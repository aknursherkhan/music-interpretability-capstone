
import csv
import hashlib
import json
import os
import shutil
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import torch


# ============================================================
# PATHS
# ============================================================

import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, required=True)
parser.add_argument('--artifact', type=Path, required=True)
parser.add_argument('--audit', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--gate', type=Path, required=True)
args = parser.parse_args()
ROOT, ARTIFACT, AUDIT, OUT = args.root, args.artifact, args.audit, args.output
gate = json.loads(args.gate.read_text())
assert gate['status']=='passed'
assert gate['artifact']['config']['layer']==22
assert gate['artifact']==json.loads((ARTIFACT/'artifact.json').read_text())
PROV = OUT / "provenance"

sys.path.insert(0, str(ROOT))

from capstone.feature_analysis.model import load
from capstone.feature_analysis.data import Validation


# ============================================================
# FROZEN CONSTANTS
# ============================================================

N_TRACKS = 2504
N_POS = 1497
D_IN = 1024
N_FEATURES = 4096
TOP_K = 32
BATCH = 256

N_RAW_SAMPLE_POSITIONS = 32

EXPECTED_VECTORS = N_TRACKS * N_POS

EXPECTED_POSITIVE_EVENTS = (
    EXPECTED_VECTORS * TOP_K
)

EXPECTED_RUN_ID = (
    "701b7fd280b321aefa307f7d5043b00e0f78688512c51602e0923214ffdea79b"
)

EXPECTED_WEIGHT_SHA = gate['artifact']['weights_sha256']

EXPECTED_TOKEN_INDICES = list(
    range(4, 1501)
)

RAW_SAMPLE_POSITIONS = np.linspace(
    0,
    N_POS - 1,
    N_RAW_SAMPLE_POSITIONS,
    dtype=np.int32,
)

assert len(np.unique(RAW_SAMPLE_POSITIONS)) == N_RAW_SAMPLE_POSITIONS


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as fh:
        for block in iter(
            lambda: fh.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


# ============================================================
# FAIL CLOSED
# ============================================================

if OUT.exists():
    raise RuntimeError(
        f"{OUT} already exists.\n"
        "Refusing to overwrite a scientific result."
    )

for name in [
    "AZURE_TENANT_ID",
    "AZURE_CLIENT_ID",
    "AZURE_CLIENT_SECRET",
]:
    if not os.environ.get(name):
        raise RuntimeError(
            f"Missing environment variable: {name}"
        )

actual_weight_sha = sha256(
    ARTIFACT / "weights.pt"
)

if actual_weight_sha != EXPECTED_WEIGHT_SHA:
    raise RuntimeError(
        "Frozen SAE weights SHA mismatch"
    )


# ============================================================
# DETERMINISTIC CUDA
# ============================================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable")

torch.set_num_threads(1)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

print(
    "CUDA:",
    torch.cuda.get_device_name(0),
    flush=True,
)


# ============================================================
# LOAD FROZEN SAE + VALIDATION CORPUS
# ============================================================

model, artifact_meta = load(
    ARTIFACT,
    "cuda",
)

source = Validation(
    AUDIT,
    auth="environment",
    cache="/kaggle/working",
)

if source.loader.run_id != EXPECTED_RUN_ID:
    raise RuntimeError(
        "Wrong activation corpus"
    )

print(
    "Activation corpus:",
    source.loader.run_id,
    flush=True,
)


# ============================================================
# OUTPUT
# ============================================================

OUT.mkdir(parents=True)
PROV.mkdir(parents=True)

status_file = OUT / "INCOMPLETE.json"

status_file.write_text(
    json.dumps(
        {
            "status": "running",
            "expected_tracks": N_TRACKS,
            "split": "validation",
            "test_accessed": False,
        },
        indent=2,
    )
)


# ============================================================
# FINAL SPARSE SAE ACTIVATIONS
# ============================================================

sparse_ids = np.lib.format.open_memmap(
    OUT / "sparse_feature_ids.npy",
    mode="w+",
    dtype=np.uint16,
    shape=(
        N_TRACKS,
        N_POS,
        TOP_K,
    ),
)

sparse_values = np.lib.format.open_memmap(
    OUT / "sparse_feature_values.npy",
    mode="w+",
    dtype=np.float32,
    shape=(
        N_TRACKS,
        N_POS,
        TOP_K,
    ),
)


# ============================================================
# TRACK × FEATURE : SELECTED FEATURES
# ============================================================

track_count = np.zeros(
    (N_TRACKS, N_FEATURES),
    dtype=np.uint16,
)

track_sum = np.zeros(
    (N_TRACKS, N_FEATURES),
    dtype=np.float32,
)

track_max = np.zeros(
    (N_TRACKS, N_FEATURES),
    dtype=np.float32,
)


# ============================================================
# POSITION × FEATURE : SELECTED FEATURES
# ============================================================

position_count = np.zeros(
    (N_POS, N_FEATURES),
    dtype=np.uint16,
)

position_sum = np.zeros(
    (N_POS, N_FEATURES),
    dtype=np.float32,
)

position_max = np.zeros(
    (N_POS, N_FEATURES),
    dtype=np.float32,
)


# ============================================================
# PRE-TOPK TRACK × FEATURE
#
# Important:
# max is initialized at -inf, NOT zero,
# because globally suppressed features may have negative maxima.
# ============================================================

track_preact_positive_count = np.zeros(
    (N_TRACKS, N_FEATURES),
    dtype=np.uint16,
)

track_preact_positive_sum = np.zeros(
    (N_TRACKS, N_FEATURES),
    dtype=np.float32,
)

track_preact_max = np.full(
    (N_TRACKS, N_FEATURES),
    -np.inf,
    dtype=np.float32,
)


# ============================================================
# PRE-TOPK POSITION × FEATURE
# ============================================================

position_preact_positive_count = np.zeros(
    (N_POS, N_FEATURES),
    dtype=np.uint16,
)

position_preact_positive_sum = np.zeros(
    (N_POS, N_FEATURES),
    dtype=np.float32,
)

position_preact_max = np.full(
    (N_POS, N_FEATURES),
    -np.inf,
    dtype=np.float32,
)


# ============================================================
# PER-TOKEN TOPK / PREACTIVATION DIAGNOSTICS
# ============================================================

topk_cutoff = np.lib.format.open_memmap(
    OUT / "topk_cutoff.npy",
    mode="w+",
    dtype=np.float32,
    shape=(N_TRACKS, N_POS),
)

positive_preact_count = np.lib.format.open_memmap(
    OUT / "positive_preactivation_count.npy",
    mode="w+",
    dtype=np.uint16,
    shape=(N_TRACKS, N_POS),
)

preact_mean = np.lib.format.open_memmap(
    OUT / "preactivation_mean.npy",
    mode="w+",
    dtype=np.float32,
    shape=(N_TRACKS, N_POS),
)

preact_std = np.lib.format.open_memmap(
    OUT / "preactivation_std.npy",
    mode="w+",
    dtype=np.float32,
    shape=(N_TRACKS, N_POS),
)

preact_max_per_token = np.lib.format.open_memmap(
    OUT / "preactivation_max.npy",
    mode="w+",
    dtype=np.float32,
    shape=(N_TRACKS, N_POS),
)


# ============================================================
# PER-TOKEN RECONSTRUCTION SUFFICIENT STATISTICS
#
# From these later we can derive:
# - coordinate MSE
# - relative reconstruction error
# - cosine similarity
# - normalized reconstruction metrics
# ============================================================

input_sqnorm = np.lib.format.open_memmap(
    OUT / "input_squared_norm.npy",
    mode="w+",
    dtype=np.float32,
    shape=(N_TRACKS, N_POS),
)

reconstruction_sqnorm = np.lib.format.open_memmap(
    OUT / "reconstruction_squared_norm.npy",
    mode="w+",
    dtype=np.float32,
    shape=(N_TRACKS, N_POS),
)

residual_sqnorm = np.lib.format.open_memmap(
    OUT / "residual_squared_norm.npy",
    mode="w+",
    dtype=np.float32,
    shape=(N_TRACKS, N_POS),
)

input_reconstruction_dot = np.lib.format.open_memmap(
    OUT / "input_reconstruction_dot.npy",
    mode="w+",
    dtype=np.float32,
    shape=(N_TRACKS, N_POS),
)


# ============================================================
# RAW MUSICGEN TRACK REPRESENTATIONS
# ============================================================

track_input_mean = np.zeros(
    (N_TRACKS, D_IN),
    dtype=np.float32,
)

track_input_variance = np.zeros(
    (N_TRACKS, D_IN),
    dtype=np.float32,
)

track_residual_mean = np.zeros(
    (N_TRACKS, D_IN),
    dtype=np.float32,
)


# ============================================================
# RAW MUSICGEN POSITION AGGREGATES
#
# Accumulate in float64 for numerical stability,
# save final products as float32.
# ============================================================

position_input_sum = np.zeros(
    (N_POS, D_IN),
    dtype=np.float64,
)

position_input_sumsq = np.zeros(
    (N_POS, D_IN),
    dtype=np.float64,
)

position_residual_sum = np.zeros(
    (N_POS, D_IN),
    dtype=np.float64,
)


# ============================================================
# DETERMINISTIC RAW ACTIVATION SAMPLE
#
# 32 evenly spaced positions from every validation track.
# ============================================================

raw_sample = np.lib.format.open_memmap(
    OUT / "raw_activation_sample.npy",
    mode="w+",
    dtype=np.float32,
    shape=(
        N_TRACKS,
        N_RAW_SAMPLE_POSITIONS,
        D_IN,
    ),
)

np.save(
    OUT / "raw_sample_positions.npy",
    RAW_SAMPLE_POSITIONS,
    allow_pickle=False,
)


# ============================================================
# METADATA
# ============================================================

metadata = []


# ============================================================
# VALIDATION PASS
# ============================================================

with closing(source.tracks(None)) as tracks:

    for track_i, (meta, values) in enumerate(tracks):

        if track_i >= N_TRACKS:
            raise RuntimeError(
                "More validation tracks than expected"
            )

        if len(values) != N_POS:
            raise RuntimeError(
                f"Track {meta['track_id']} has "
                f"{len(values)} positions"
            )

        if meta["token_indices"] != EXPECTED_TOKEN_INDICES:
            raise RuntimeError(
                f"Unexpected token mapping for "
                f"{meta['track_id']}"
            )


        # ----------------------------------------------------
        # Local per-track storage
        # ----------------------------------------------------

        ids_all = np.empty(
            (N_POS, TOP_K),
            dtype=np.uint16,
        )

        values_all = np.empty(
            (N_POS, TOP_K),
            dtype=np.float32,
        )

        pre_count_track = np.zeros(
            N_FEATURES,
            dtype=np.uint16,
        )

        pre_sum_track = np.zeros(
            N_FEATURES,
            dtype=np.float32,
        )

        pre_max_track = np.full(
            N_FEATURES,
            -np.inf,
            dtype=np.float32,
        )

        input_sum_track = np.zeros(
            D_IN,
            dtype=np.float64,
        )

        input_sumsq_track = np.zeros(
            D_IN,
            dtype=np.float64,
        )

        residual_sum_track = np.zeros(
            D_IN,
            dtype=np.float64,
        )


        # ----------------------------------------------------
        # BATCHES
        # ----------------------------------------------------

        with torch.inference_mode():

            for start in range(
                0,
                N_POS,
                BATCH,
            ):

                end = min(
                    start + BATCH,
                    N_POS,
                )

                x_np = np.array(
                    values[start:end],
                    dtype=np.float32,
                    copy=True,
                )

                expected_shape = (
                    end - start,
                    D_IN,
                )

                if x_np.shape != expected_shape:
                    raise RuntimeError(
                        f"Unexpected activation shape "
                        f"{x_np.shape}"
                    )

                if not np.isfinite(x_np).all():
                    raise RuntimeError(
                        f"Non-finite raw activation in "
                        f"{meta['track_id']}"
                    )

                x = torch.from_numpy(
                    x_np
                ).to(
                    device=model.W_enc.device,
                    dtype=torch.float32,
                )


                # ============================================
                # PRE-TOPK ENCODER ACTIVATIONS
                #
                # Exact same math as model.sparse():
                #
                # pre = (x - b_dec) @ W_enc + b_enc
                # ============================================

                pre = (
                    (x - model.b_dec)
                    @ model.W_enc
                    + model.b_enc
                )

                if not torch.isfinite(pre).all():
                    raise RuntimeError(
                        "Non-finite preactivations"
                    )


                # ============================================
                # TOPK + RELU
                # ============================================

                top = torch.topk(
                    pre,
                    k=TOP_K,
                    dim=-1,
                )

                ids = top.indices

                z = top.values.relu()


                # ============================================
                # VERIFY AGAINST EXPORTED MODEL IMPLEMENTATION
                # ON FIRST BATCH OF FIRST TRACK
                # ============================================

                if track_i == 0 and start == 0:

                    ref_ids, ref_z = model.sparse(
                        torch.from_numpy(x_np)
                    )

                    if not torch.equal(
                        ids,
                        ref_ids,
                    ):
                        raise RuntimeError(
                            "Manual TopK IDs differ from model.sparse"
                        )

                    if not torch.equal(
                        z,
                        ref_z,
                    ):
                        raise RuntimeError(
                            "Manual TopK values differ from model.sparse"
                        )

                    print(
                        "✅ manual encoder/TopK math "
                        "matches model.sparse bit-exactly",
                        flush=True,
                    )


                # ============================================
                # COPY FINAL SPARSE OUTPUT TO CPU
                # ============================================

                ids_np = (
                    ids.detach()
                    .cpu()
                    .numpy()
                )

                z_np = (
                    z.detach()
                    .cpu()
                    .numpy()
                    .astype(
                        np.float32,
                        copy=False,
                    )
                )

                pre_np = (
                    pre.detach()
                    .cpu()
                    .numpy()
                    .astype(
                        np.float32,
                        copy=False,
                    )
                )

                if ids_np.min() < 0:
                    raise RuntimeError(
                        "Negative feature ID"
                    )

                if ids_np.max() >= N_FEATURES:
                    raise RuntimeError(
                        "Feature ID outside dictionary"
                    )

                ids_all[start:end] = (
                    ids_np.astype(
                        np.uint16,
                        copy=False,
                    )
                )

                values_all[start:end] = z_np


                # ============================================
                # PRE-TOPK TOKEN DIAGNOSTICS
                # ============================================

                positive_pre = pre_np > 0

                positive_preact_count[
                    track_i,
                    start:end,
                ] = positive_pre.sum(
                    axis=1
                ).astype(np.uint16)

                topk_cutoff[
                    track_i,
                    start:end,
                ] = (
                    top.values[:, -1]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )

                preact_mean[
                    track_i,
                    start:end,
                ] = pre_np.mean(
                    axis=1,
                    dtype=np.float64,
                ).astype(np.float32)

                preact_std[
                    track_i,
                    start:end,
                ] = pre_np.std(
                    axis=1,
                    dtype=np.float64,
                ).astype(np.float32)

                preact_max_per_token[
                    track_i,
                    start:end,
                ] = pre_np.max(
                    axis=1
                )


                # ============================================
                # TRACK × FEATURE PRE-TOPK
                # ============================================

                pre_count_track += (
                    positive_pre.sum(
                        axis=0
                    ).astype(np.uint16)
                )

                positive_values = np.where(
                    positive_pre,
                    pre_np,
                    0.0,
                )

                pre_sum_track += (
                    positive_values.sum(
                        axis=0,
                        dtype=np.float64,
                    ).astype(np.float32)
                )

                pre_max_track = np.maximum(
                    pre_max_track,
                    pre_np.max(axis=0),
                )


                # ============================================
                # POSITION × FEATURE PRE-TOPK
                # ============================================

                position_preact_positive_count[
                    start:end
                ] += positive_pre.astype(
                    np.uint16
                )

                position_preact_positive_sum[
                    start:end
                ] += positive_values.astype(
                    np.float32,
                    copy=False,
                )

                position_preact_max[
                    start:end
                ] = np.maximum(
                    position_preact_max[
                        start:end
                    ],
                    pre_np,
                )


                # ============================================
                # RECONSTRUCTION
                #
                # x_hat =
                # sum_j z_j W_dec[feature_j] + b_dec
                # ============================================

                selected_decoders = (
                    model.W_dec[ids]
                )

                reconstruction = (
                    (
                        selected_decoders
                        * z.unsqueeze(-1)
                    )
                    .sum(dim=1)
                    + model.b_dec
                )

                residual = (
                    x - reconstruction
                )


                # ============================================
                # PER-TOKEN RECONSTRUCTION STATS
                # ============================================

                input_sqnorm[
                    track_i,
                    start:end,
                ] = (
                    (x * x)
                    .sum(dim=-1)
                    .detach()
                    .cpu()
                    .numpy()
                )

                reconstruction_sqnorm[
                    track_i,
                    start:end,
                ] = (
                    (
                        reconstruction
                        * reconstruction
                    )
                    .sum(dim=-1)
                    .detach()
                    .cpu()
                    .numpy()
                )

                residual_sqnorm[
                    track_i,
                    start:end,
                ] = (
                    (
                        residual
                        * residual
                    )
                    .sum(dim=-1)
                    .detach()
                    .cpu()
                    .numpy()
                )

                input_reconstruction_dot[
                    track_i,
                    start:end,
                ] = (
                    (
                        x
                        * reconstruction
                    )
                    .sum(dim=-1)
                    .detach()
                    .cpu()
                    .numpy()
                )


                residual_np = (
                    residual.detach()
                    .cpu()
                    .numpy()
                    .astype(
                        np.float32,
                        copy=False,
                    )
                )


                # ============================================
                # RAW MUSICGEN TRACK/POSITION SUMMARIES
                # ============================================

                x64 = x_np.astype(
                    np.float64
                )

                residual64 = residual_np.astype(
                    np.float64
                )

                input_sum_track += (
                    x64.sum(axis=0)
                )

                input_sumsq_track += (
                    (x64 * x64)
                    .sum(axis=0)
                )

                residual_sum_track += (
                    residual64.sum(
                        axis=0
                    )
                )

                position_input_sum[
                    start:end
                ] += x64

                position_input_sumsq[
                    start:end
                ] += x64 * x64

                position_residual_sum[
                    start:end
                ] += residual64


                # ============================================
                # DETERMINISTIC RAW SAMPLE
                # ============================================

                sample_mask = (
                    (RAW_SAMPLE_POSITIONS >= start)
                    & (RAW_SAMPLE_POSITIONS < end)
                )

                if sample_mask.any():

                    sample_slots = np.flatnonzero(
                        sample_mask
                    )

                    local_positions = (
                        RAW_SAMPLE_POSITIONS[
                            sample_mask
                        ]
                        - start
                    )

                    raw_sample[
                        track_i,
                        sample_slots,
                    ] = x_np[
                        local_positions
                    ]


        # ====================================================
        # SAVE EXACT SPARSE OUTPUT FOR TRACK
        # ====================================================

        sparse_ids[
            track_i
        ] = ids_all

        sparse_values[
            track_i
        ] = values_all


        # ====================================================
        # SELECTED FEATURE COUNTS / SUMS / MAX
        # ====================================================

        feature_flat = (
            ids_all
            .reshape(-1)
            .astype(
                np.int32,
                copy=False,
            )
        )

        value_flat = (
            values_all.reshape(-1)
        )

        positive = (
            value_flat > 0
        )

        positive_this_track = int(
            positive.sum()
        )

        expected_this_track = (
            int(np.minimum(positive_preact_count[track_i], TOP_K).sum())
        )

        if (
            positive_this_track
            != expected_this_track
        ):
            raise RuntimeError(
                f"{meta['track_id']} has "
                f"{positive_this_track} positive "
                f"TopK events, expected "
                f"{expected_this_track}"
            )

        f = feature_flat[positive]
        v = value_flat[positive]

        counts = np.bincount(
            f,
            minlength=N_FEATURES,
        )

        sums = np.bincount(
            f,
            weights=v,
            minlength=N_FEATURES,
        )

        track_count[
            track_i
        ] = counts.astype(
            np.uint16
        )

        track_sum[
            track_i
        ] = sums.astype(
            np.float32
        )

        selected_max = np.zeros(
            N_FEATURES,
            dtype=np.float32,
        )

        np.maximum.at(
            selected_max,
            f,
            v,
        )

        track_max[
            track_i
        ] = selected_max


        # ====================================================
        # POSITION × FEATURE SELECTED STATS
        # ====================================================

        positions = np.repeat(
            np.arange(
                N_POS,
                dtype=np.int32,
            ),
            TOP_K,
        )[positive]

        np.add.at(
            position_count,
            (positions, f),
            1,
        )

        np.add.at(
            position_sum,
            (positions, f),
            v,
        )

        np.maximum.at(
            position_max,
            (positions, f),
            v,
        )


        # ====================================================
        # STORE TRACK PRE-TOPK
        # ====================================================

        track_preact_positive_count[
            track_i
        ] = pre_count_track

        track_preact_positive_sum[
            track_i
        ] = pre_sum_track

        track_preact_max[
            track_i
        ] = pre_max_track


        # ====================================================
        # TRACK RAW REPRESENTATION
        # ====================================================

        mean = (
            input_sum_track
            / N_POS
        )

        variance = (
            input_sumsq_track
            / N_POS
            - mean * mean
        )

        variance = np.maximum(
            variance,
            0.0,
        )

        track_input_mean[
            track_i
        ] = mean.astype(
            np.float32
        )

        track_input_variance[
            track_i
        ] = variance.astype(
            np.float32
        )

        track_residual_mean[
            track_i
        ] = (
            residual_sum_track
            / N_POS
        ).astype(
            np.float32
        )


        # ====================================================
        # METADATA
        # ====================================================

        metadata.append(
            {
                "row": track_i,
                "track_id": meta[
                    "track_id"
                ],
                "genre_top": meta[
                    "genre_top"
                ],
                "artist_id": meta[
                    "artist_id"
                ],
                "group": meta[
                    "group"
                ],
            }
        )


        # ====================================================
        # PROGRESS
        # ====================================================

        done = track_i + 1

        if (
            done == 1
            or done % 25 == 0
            or done == N_TRACKS
        ):

            sparse_ids.flush()
            sparse_values.flush()
            raw_sample.flush()

            topk_cutoff.flush()
            positive_preact_count.flush()
            preact_mean.flush()
            preact_std.flush()
            preact_max_per_token.flush()

            input_sqnorm.flush()
            reconstruction_sqnorm.flush()
            residual_sqnorm.flush()
            input_reconstruction_dot.flush()

            print(
                f"Processed "
                f"{done}/{N_TRACKS} "
                f"validation tracks",
                flush=True,
            )


# ============================================================
# GLOBAL CHECKS
# ============================================================

if len(metadata) != N_TRACKS:
    raise RuntimeError(
        f"Expected {N_TRACKS} tracks; "
        f"got {len(metadata)}"
    )

track_ids = [
    x["track_id"]
    for x in metadata
]

if len(set(track_ids)) != N_TRACKS:
    raise RuntimeError(
        "Duplicate validation track IDs"
    )


track_total = int(
    track_count.sum(
        dtype=np.uint64
    )
)

position_total = int(
    position_count.sum(
        dtype=np.uint64
    )
)

print(
    "Selected positive events:",
    track_total,
    flush=True,
)

print(
    "Expected:",
    EXPECTED_POSITIVE_EVENTS,
    flush=True,
)

EXPECTED_POSITIVE_EVENTS = int(np.minimum(positive_preact_count, TOP_K).sum(dtype=np.uint64))

if (
    track_total
    != EXPECTED_POSITIVE_EVENTS
):
    raise RuntimeError(
        "Selected event total mismatch"
    )

if (
    position_total
    != EXPECTED_POSITIVE_EVENTS
):
    raise RuntimeError(
        "Position event total mismatch"
    )


per_feature_track = (
    track_count.sum(
        axis=0,
        dtype=np.uint64,
    )
)

per_feature_position = (
    position_count.sum(
        axis=0,
        dtype=np.uint64,
    )
)

if not np.array_equal(
    per_feature_track,
    per_feature_position,
):
    raise RuntimeError(
        "Track/position feature totals disagree"
    )


active_features = int(
    np.count_nonzero(
        per_feature_track
    )
)

print(
    "Observed selected features:",
    active_features,
    flush=True,
)

# ============================================================
# POSITION RAW REPRESENTATIONS
# ============================================================

position_input_mean = (
    position_input_sum
    / N_TRACKS
)

position_input_variance = (
    position_input_sumsq
    / N_TRACKS
    - position_input_mean
    * position_input_mean
)

position_input_variance = (
    np.maximum(
        position_input_variance,
        0.0,
    )
)

position_residual_mean = (
    position_residual_sum
    / N_TRACKS
)


# ============================================================
# SAVE DENSE ARRAYS
# ============================================================

arrays_to_save = {
    "track_feature_count.npy":
        track_count,

    "track_feature_sum.npy":
        track_sum,

    "track_feature_max.npy":
        track_max,

    "position_feature_count.npy":
        position_count,

    "position_feature_sum.npy":
        position_sum,

    "position_feature_max.npy":
        position_max,

    "track_feature_preact_positive_count.npy":
        track_preact_positive_count,

    "track_feature_preact_positive_sum.npy":
        track_preact_positive_sum,

    "track_feature_preact_max.npy":
        track_preact_max,

    "position_feature_preact_positive_count.npy":
        position_preact_positive_count,

    "position_feature_preact_positive_sum.npy":
        position_preact_positive_sum,

    "position_feature_preact_max.npy":
        position_preact_max,

    "track_input_mean.npy":
        track_input_mean,

    "track_input_variance.npy":
        track_input_variance,

    "track_residual_mean.npy":
        track_residual_mean,

    "position_input_mean.npy":
        position_input_mean.astype(
            np.float32
        ),

    "position_input_variance.npy":
        position_input_variance.astype(
            np.float32
        ),

    "position_residual_mean.npy":
        position_residual_mean.astype(
            np.float32
        ),
}

for filename, array in (
    arrays_to_save.items()
):

    print(
        "Saving:",
        filename,
        flush=True,
    )

    np.save(
        OUT / filename,
        array,
        allow_pickle=False,
    )


# ============================================================
# METADATA CSV
# ============================================================

with (
    OUT / "track_metadata.csv"
).open(
    "w",
    newline="",
) as fh:

    writer = csv.DictWriter(
        fh,
        fieldnames=[
            "row",
            "track_id",
            "genre_top",
            "artist_id",
            "group",
        ],
    )

    writer.writeheader()
    writer.writerows(metadata)


with (
    OUT / "position_metadata.csv"
).open(
    "w",
    newline="",
) as fh:

    writer = csv.writer(fh)

    writer.writerow(
        [
            "position",
            "decoder_token_index",
            "earliest_codebook_frame_seconds",
        ]
    )

    for p in range(N_POS):

        writer.writerow(
            [
                p,
                p + 4,
                (p + 3) / 50.0,
            ]
        )


# ============================================================
# RECOMPUTE FEATURE SUMMARY
# ============================================================

feature_total_sum = (
    track_sum.sum(
        axis=0,
        dtype=np.float64,
    )
)

feature_maximum = (
    track_max.max(
        axis=0
    )
)

active_tracks = (
    (track_count > 0)
    .sum(
        axis=0,
        dtype=np.uint64,
    )
)


with (
    OUT
    / "feature_summary_recomputed.csv"
).open(
    "w",
    newline="",
) as fh:

    writer = csv.writer(fh)

    writer.writerow(
        [
            "feature_id",
            "activation_count",
            "activation_fraction",
            "active_tracks",
            "mean_positive_activation",
            "max_positive_activation",
            "preactivation_positive_count",
            "preactivation_positive_fraction",
            "preactivation_max",
        ]
    )

    global_pre_count = (
        track_preact_positive_count
        .sum(
            axis=0,
            dtype=np.uint64,
        )
    )

    global_pre_max = (
        track_preact_max
        .max(axis=0)
    )

    for feature_id in range(
        N_FEATURES
    ):

        count = int(
            per_feature_track[
                feature_id
            ]
        )

        pre_count = int(
            global_pre_count[
                feature_id
            ]
        )

        mean_positive = (
            float(
                feature_total_sum[
                    feature_id
                ]
                / count
            )
            if count > 0
            else 0.0
        )

        writer.writerow(
            [
                feature_id,
                count,
                count
                / EXPECTED_VECTORS,

                int(
                    active_tracks[
                        feature_id
                    ]
                ),

                mean_positive,

                float(
                    feature_maximum[
                        feature_id
                    ]
                ),

                pre_count,

                pre_count
                / EXPECTED_VECTORS,

                float(
                    global_pre_max[
                        feature_id
                    ]
                ),
            ]
        )


# ============================================================
# CLOSE MEMMAPS
# ============================================================

for mm in [
    sparse_ids,
    sparse_values,
    raw_sample,
    topk_cutoff,
    positive_preact_count,
    preact_mean,
    preact_std,
    preact_max_per_token,
    input_sqnorm,
    reconstruction_sqnorm,
    residual_sqnorm,
    input_reconstruction_dot,
]:
    mm.flush()

del sparse_ids
del sparse_values
del raw_sample

del topk_cutoff
del positive_preact_count
del preact_mean
del preact_std
del preact_max_per_token

del input_sqnorm
del reconstruction_sqnorm
del residual_sqnorm
del input_reconstruction_dot


# ============================================================
# SELF-CONTAINED PROVENANCE
# ============================================================

shutil.copy2(
    ARTIFACT / "weights.pt",
    PROV / "weights.pt",
)

shutil.copy2(
    ARTIFACT / "artifact.json",
    PROV / "artifact.json",
)

shutil.copy2(args.gate, PROV/'gate.json')
shutil.copy2(Path(__file__), PROV/'build_definitive_validation_cache.py')

# Copy exact inference/data source used.
source_dst = (
    PROV / "feature_analysis_source"
)

shutil.copytree(
    ROOT
    / "capstone"
    / "feature_analysis",
    source_dst,
)


# Copy frozen validation audit metadata.
audit_dst = PROV / "audit"

audit_dst.mkdir()
for name in ('run.json', 'state.json'):
    shutil.copy2(AUDIT/name, audit_dst/name)
shutil.copytree(AUDIT/'validation', audit_dst/'validation')


# ============================================================
# RUN MANIFEST
# ============================================================

from capstone.feature_analysis.common import runtime
import subprocess
(PROV/'runtime.json').write_text(json.dumps(runtime(),indent=2))
(PROV/'requirements-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
(PROV/'source_receipts.json').write_text(json.dumps(source.receipts,indent=2))

run = {
    "schema": 2,

    "status": "complete",

    "purpose": (
        "definitive reusable validation "
        "analysis cache for MusicGen-small "
        "Layer 22 4x TopK-32 SAE"
    ),

    "split": "validation",

    "test_accessed": False,

    "base_model": (
        "facebook/musicgen-small"
    ),

    "sae": {
        "layer": 22,
        "d_in": D_IN,
        "d_sae": N_FEATURES,
        "expansion": 4,
        "top_k": TOP_K,
        "dtype": "float32",
        "semantics": "raw-recovery",
        "weights_sha256":
            EXPECTED_WEIGHT_SHA,
        "artifact":
            artifact_meta,
    },

    "activation_corpus": {
        "run_id":
            EXPECTED_RUN_ID,

        "tracks":
            N_TRACKS,

        "positions_per_track":
            N_POS,

        "vectors":
            EXPECTED_VECTORS,
    },

    "raw_sample": {
        "positions":
            RAW_SAMPLE_POSITIONS.tolist(),

        "positions_per_track":
            N_RAW_SAMPLE_POSITIONS,

        "shape": [
            N_TRACKS,
            N_RAW_SAMPLE_POSITIONS,
            D_IN,
        ],
    },

    "checks": {
        "selected_positive_events":
            track_total,

        "expected_selected_positive_events":
            EXPECTED_POSITIVE_EVENTS,

        "observed_selected_features":
            active_features,
    },

    "timestamp_mapping": {
        "decoder_token_index":
            "position + 4",

        "earliest_codebook_frame_seconds":
            "(position + 3) / 50",
    },

    "notes": {
        "track_firing_fraction":
            "track_feature_count / 1497",

        "track_mean_positive_activation":
            "track_feature_sum / "
            "track_feature_count where count > 0",

        "position_activation_probability":
            "position_feature_count / 2504",

        "coordinate_mse":
            "residual_squared_norm / 1024",

        "relative_squared_error":
            "residual_squared_norm / "
            "input_squared_norm",

        "cosine_similarity":
            "input_reconstruction_dot / "
            "sqrt(input_squared_norm * "
            "reconstruction_squared_norm)",
    },
}

(
    OUT / "run.json"
).write_text(
    json.dumps(
        run,
        indent=2,
        allow_nan=False,
    )
)


# ============================================================
# RECURSIVE SHA256 MANIFEST
# ============================================================

hashes = {}

files = sorted(
    p
    for p in OUT.rglob("*")
    if (
        p.is_file()
        and p.name
        not in {
            "SHA256.json",
            "INCOMPLETE.json",
        }
    )
)

for path in files:

    relative = str(
        path.relative_to(OUT)
    )

    print(
        "Hashing:",
        relative,
        flush=True,
    )

    hashes[
        relative
    ] = sha256(path)

(
    OUT / "SHA256.json"
).write_text(
    json.dumps(
        hashes,
        indent=2,
    )
)


status_file.unlink()


# ============================================================
# FINAL REPORT
# ============================================================

print()
print(
    "✅ DEFINITIVE VALIDATION CACHE COMPLETE",
    flush=True,
)

print(
    "Output:",
    OUT,
    flush=True,
)

print()
print(
    "Scientific checks:",
    flush=True,
)

print(
    "  tracks:",
    N_TRACKS,
    flush=True,
)

print(
    "  vectors:",
    EXPECTED_VECTORS,
    flush=True,
)

print(
    "  selected events:",
    track_total,
    flush=True,
)

print(
    "  selected features:",
    active_features,
    flush=True,
)

print()
print(
    "Top-level files:",
    flush=True,
)

for path in sorted(
    OUT.iterdir()
):

    if path.is_file():

        print(
            f"  {path.name:44s} "
            f"{path.stat().st_size / 1024**2:10.2f} MB",
            flush=True,
        )
