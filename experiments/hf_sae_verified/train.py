"""Predeclared SAE comparisons; selection on validation, final test only downstream."""

import json, time, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "run"
from sae import TopKSAE

torch.set_num_threads(4)
EXPERIMENTS = [(6, 32, 42), (6, 32, 43), (6, 32, 44), (6, 100, 42), (12, 32, 42)]


@torch.inference_mode()
def val_mse(model, x):
    return sum(float((model(b)[0] - b).square().sum()) for b in x.split(512)) / x.numel()


def main():
    rows = json.loads((OUT / "tracks.json").read_text())
    assert json.loads((OUT / "extraction_config.json").read_text())["finished"]
    assert len(rows) >= 500
    (OUT / "models").mkdir(exist_ok=True)
    design = dict(
        experiments=[dict(layer=l, k=k, seed=s) for l, k, s in EXPERIMENTS],
        primary="layer6_k32_seed42",
        expansion=4,
        epochs=30,
        patience=6,
        per_run_budget_s=1000,
        training_token_stride=5,
        validation_selection_token_stride=5,
        final_evaluation_token_stride=1,
        optimizer="Adam",
        learning_rate=3e-4,
        betas=[0.9, 0.999],
        batch_size=512,
        normalization="Per-layer training-token mean and single global RMS scale; train sampled tokens only",
        selection="Lowest validation MSE; test not used for normalization, early stopping, or choice of comparisons",
        device="cpu",
        reason="12-step benchmark: CPU 0.080s vs MPS 0.308s per 512-token training batch",
        seeds_note="Three independent initializations for primary SAE; feature IDs are not aligned across seeds",
    )
    (OUT / "study_design.json").write_text(json.dumps(design, indent=2))
    masks = {s: np.array([r["split"] == s for r in rows]) for s in ["train", "validation", "test"]}
    for layer in [6, 12]:
        raw = np.stack(
            [
                np.load(OUT / "per_track" / f'{r["track_id"]}.npz')[f"layer{layer}"][::5].astype(
                    "float32"
                )
                for r in rows
            ]
        )
        train = torch.from_numpy(raw[masks["train"]].reshape(-1, 1024))
        val = torch.from_numpy(raw[masks["validation"]].reshape(-1, 1024))
        del raw
        mean = train.mean(0)
        scale = (train - mean).square().mean().sqrt()
        train.sub_(mean).div_(scale)
        val.sub_(mean).div_(scale)
        for l, k, seed in [x for x in EXPERIMENTS if x[0] == layer]:
            name = f"layer{l}_k{k}_seed{seed}"
            dest = OUT / "models" / name
            dest.mkdir(exist_ok=True)
            if (dest / "complete.json").exists():
                continue
            torch.manual_seed(seed)
            model = TopKSAE(k=k)
            optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
            history = []
            best = float("inf")
            best_epoch = 0
            started = time.perf_counter()
            config = dict(
                **design,
                layer=layer,
                k=k,
                seed=seed,
                train_tokens=len(train),
                validation_tokens=len(val),
            )
            for epoch in range(31):
                tick = time.perf_counter()
                total = 0.0
                if epoch:
                    model.train()
                    for idx in torch.randperm(len(train)).split(512):
                        x = train[idx]
                        prediction, _ = model(x)
                        loss = (prediction - x).square().mean()
                        assert torch.isfinite(loss)
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        model.project_decoder_gradient()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        model.normalize_decoder()
                        total += float(loss.detach()) * len(idx)
                model.eval()
                vm = val_mse(model, val)
                history.append(
                    dict(
                        epoch=epoch,
                        online_train_mse=total / len(train) if epoch else None,
                        validation_mse=vm,
                        epoch_s=time.perf_counter() - tick,
                        elapsed_s=time.perf_counter() - started,
                    )
                )
                if vm < best:
                    best = vm
                    best_epoch = epoch
                    torch.save(
                        dict(
                            state_dict=model.state_dict(),
                            mean=mean,
                            scale=scale,
                            config=config,
                            epoch=epoch,
                            validation_mse=vm,
                        ),
                        dest / "best.pt",
                    )
                pd.DataFrame(history).to_csv(dest / "history.csv", index=False)
                print(
                    name,
                    "epoch",
                    epoch,
                    "validation",
                    round(vm, 6),
                    "seconds",
                    round(time.perf_counter() - started, 1),
                    flush=True,
                )
                if epoch - best_epoch >= 6 or time.perf_counter() - started > 1000:
                    break
            (dest / "complete.json").write_text(
                json.dumps(
                    dict(
                        best_epoch=best_epoch,
                        validation_selection_mse=best,
                        epochs_completed=epoch,
                        runtime_s=time.perf_counter() - started,
                    ),
                    indent=2,
                )
            )
            del model, optimizer
        del train, val
    (OUT / "training_complete.json").write_text(
        json.dumps(dict(status="complete", experiments=EXPERIMENTS))
    )


if __name__ == "__main__":
    main()
