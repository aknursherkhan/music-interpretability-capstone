"""Track-disjoint SAE training, checkpoint selection and quantitative evaluation."""

from __future__ import annotations
import argparse, json, logging, time, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sae import TopKSAE


@torch.inference_mode()
def evaluate(model, x, batch=512):
    model.eval()
    sse = 0.0
    l0 = []
    counts = torch.zeros(model.d_latent)
    per_vector = []
    for chunk in x.split(batch):
        pred, z = model(chunk)
        errors = (pred - chunk).square().mean(dim=1)
        per_vector.append(errors)
        sse += float(errors.sum())
        l0.append((z > 0).sum(1))
        counts += (z > 0).sum(0)
    return (
        {
            "mse": sse / len(x),
            "average_l0": float(torch.cat(l0).float().mean()),
            "dead_feature_fraction": float((counts == 0).float().mean()),
        },
        torch.cat(per_vector),
        counts,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs/hf_sae_pilot/20260923_core"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--budget-seconds", type=float, default=2400)
    a = ap.parse_args()
    out = a.out
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(out / "training.log")],
    )
    log = logging.getLogger(__name__)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    started = time.perf_counter()
    cache = np.load(out / "activations.npz")
    raw = torch.from_numpy(cache["layer6"].copy())
    bounds = cache["boundaries"]
    tracks = json.loads((out / "tracks.json").read_text())
    n = len(tracks)
    perm = rng.permutation(n)
    nval = max(3, round(n * 0.2))
    val_tracks = np.sort(perm[:nval])
    train_tracks = np.sort(perm[nval:])
    assert set(train_tracks).isdisjoint(val_tracks)

    def ids(which):
        return np.concatenate([np.arange(*bounds[i]) for i in which])

    ti = ids(train_tracks)
    vi = ids(val_tracks)
    mean = raw[ti].mean(0)
    scale = (raw[ti] - mean).square().mean().sqrt()
    assert scale > 0
    x = (raw - mean) / scale
    train = x[ti]
    val = x[vi]
    assert torch.isfinite(x).all()
    split = {
        "seed": 42,
        "train_track_ids": [tracks[i]["track_id"] for i in train_tracks],
        "validation_track_ids": [tracks[i]["track_id"] for i in val_tracks],
        "train_track_indices": train_tracks.tolist(),
        "validation_track_indices": val_tracks.tolist(),
        "train_vectors": len(train),
        "validation_vectors": len(val),
        "shared_artist_names": sorted(
            set(tracks[i]["artist"] for i in train_tracks)
            & set(tracks[i]["artist"] for i in val_tracks)
        ),
    }
    (out / "split.json").write_text(json.dumps(split, indent=2))
    np.savez(out / "normalization.npz", mean=mean.numpy(), scale=scale.numpy())
    config = {
        "seed": 42,
        "d_in": raw.shape[1],
        "expansion": 4,
        "d_latent": raw.shape[1] * 4,
        "k": 32,
        "activation": "ReLU then per-vector TopK",
        "loss": "mean squared error over tokens and dimensions",
        "normalization": "training-only per-dimension mean and single global RMS scale; no per-token normalization",
        "decoder_atoms": "unit L2 norm; gradients projected tangent to unit sphere; renormalized each update",
        "optimizer": "Adam",
        "learning_rate": 0.0003,
        "betas": [0.9, 0.999],
        "batch_size": 256,
        "max_epochs": a.epochs,
        "patience": 8,
        "budget_seconds": a.budget_seconds,
        "device": "cpu",
        "torch": torch.__version__,
        "python": sys.version,
        "platform": platform.platform(),
        "checkpoint_selection": "lowest validation MSE; validation is not an untouched test set",
    }
    (out / "sae_config.json").write_text(json.dumps(config, indent=2))
    model = TopKSAE(raw.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    history = []
    best = float("inf")
    best_epoch = 0
    for epoch in range(a.epochs + 1):
        tick = time.perf_counter()
        model.train()
        online_sse = 0.0
        count = 0
        if epoch:
            permutation = torch.randperm(len(train))
            for batch in permutation.split(config["batch_size"]):
                xb = train[batch]
                pred, z = model(xb)
                loss = (pred - xb).square().mean()
                assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                model.project_decoder_gradient()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                model.normalize_decoder()
                online_sse += float(loss.detach()) * len(batch)
                count += len(batch)
        tm, _, _ = evaluate(model, train)
        vm, _, _ = evaluate(model, val)
        record = {
            "epoch": epoch,
            "train_mse": tm["mse"],
            "validation_mse": vm["mse"],
            "train_mse_raw": tm["mse"] * float(scale**2),
            "validation_mse_raw": vm["mse"] * float(scale**2),
            "online_train_mse": online_sse / count if count else None,
            "validation_l0": vm["average_l0"],
            "validation_dead_fraction": vm["dead_feature_fraction"],
            "epoch_s": time.perf_counter() - tick,
            "elapsed_s": time.perf_counter() - started,
        }
        history.append(record)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        if vm["mse"] < best:
            best = vm["mse"]
            best_epoch = epoch
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": config,
                    "normalization_mean": mean,
                    "normalization_scale": scale,
                    "epoch": epoch,
                    "validation_mse": best,
                    "split": split,
                },
                out / "sae_best.pt",
            )
        log.info(
            "Epoch %d train %.6f validation %.6f L0 %.2f dead %.3f elapsed %.1fs",
            epoch,
            tm["mse"],
            vm["mse"],
            vm["average_l0"],
            vm["dead_feature_fraction"],
            record["elapsed_s"],
        )
        if epoch and (
            epoch - best_epoch >= config["patience"]
            or time.perf_counter() - started > a.budget_seconds
        ):
            break
    checkpoint = torch.load(out / "sae_best.pt", map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"])
    tm, te, tc = evaluate(model, train)
    vm, ve, vc = evaluate(model, val)
    for result, data in [(tm, train), (vm, val)]:
        result["mse_raw"] = result["mse"] * float(scale**2)
        result["r2_centered_on_evaluated_split"] = 1 - result["mse"] / float(
            (data - data.mean(0)).square().mean()
        )
        result["fraction_variance_unexplained_vs_train_mean"] = result["mse"] / float(
            data.square().mean()
        )
        result["train_mean_baseline_mse"] = float(data.square().mean())
    all_errors = torch.empty(len(raw))
    all_errors[ti] = te
    all_errors[vi] = ve
    per_track = []
    for i, m in enumerate(tracks):
        s, e = bounds[i]
        per_track.append(
            {
                "track_id": m["track_id"],
                "split": "validation" if i in val_tracks else "train",
                "mse_normalized": float(all_errors[s:e].mean()),
                "mse_raw": float(all_errors[s:e].mean() * scale**2),
            }
        )
    pd.DataFrame(per_track).to_csv(out / "per_track_metrics.csv", index=False)
    val_mses = np.array([v["mse_normalized"] for v in per_track if v["split"] == "validation"])
    boot = rng.choice(val_mses, (2000, len(val_mses)), replace=True).mean(axis=1)
    metrics = {
        "train": tm,
        "validation": vm,
        "best_epoch": checkpoint["epoch"],
        "epochs_completed": history[-1]["epoch"],
        "train_tracks": len(train_tracks),
        "validation_tracks": len(val_tracks),
        "tracks": n,
        "activation_vectors": len(raw),
        "train_vectors": len(train),
        "validation_vectors": len(val),
        "dead_feature_fraction_all": float(((tc + vc) == 0).float().mean()),
        "validation_track_bootstrap_mse_95ci": np.quantile(boot, [0.025, 0.975]).tolist(),
        "bootstrap_note": "2000 fixed-seed resamples of validation tracks; conditional on fitted model, excludes selection/training uncertainty",
        "runtime_s": time.perf_counter() - started,
        "global_rms_scale": float(scale),
        "best_checkpoint": "sae_best.pt",
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.json_normalize(metrics).to_csv(out / "metrics.csv", index=False)
    log.info("COMPLETE %s", json.dumps(metrics))


if __name__ == "__main__":
    main()
