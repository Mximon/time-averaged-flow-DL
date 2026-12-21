import argparse
import copy
import json
import os
import time
from datetime import datetime

import torch
from torch.nn import MSELoss
from utils import H1Loss, openFOAMFNODataset

from FNO import FNO2d

"""
Train model, save best best epoch, dump train losses in json
"""


def load_to_gpu(dataset, device):
    """Extract all samples from the dataset and store them directly in GPU VRAM."""
    xs, ys = zip(*(dataset[i] for i in range(len(dataset))))
    return torch.stack(xs).to(device), torch.stack(ys).to(device)


def train(model_name):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = openFOAMFNODataset(
        os.path.join("..", "..", "Datasets", "dataset", "train_dataset.pt"),
        num_frequencies=2,
    )
    val_dataset = openFOAMFNODataset(
        os.path.join("..", "..", "Datasets", "dataset", "val_dataset.pt"),
        num_frequencies=2,
    )

    # Preload entire dataset into RTX 2060 VRAM (~90 MB total)
    x_train, y_train = load_to_gpu(train_dataset, device)
    x_val, y_val = load_to_gpu(val_dataset, device)

    num_train = x_train.size(0)
    num_val = x_val.size(0)
    batch_size = 4

    model_config = dict(  # noqa: C408
        modes1=24,
        modes2=48,
        hidden_channels=64,
        in_channels=11,
        out_channels=3,
        num_layers=4,
        domain_padding=0.125,
    )
    model = FNO2d(**model_config).to(device)

    lr = 1e-3
    epochs = 500
    warmup_epochs = 25

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=5e-4,
    )

    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs],
    )

    l2loss = MSELoss()
    spatial_weights = train_dataset.get_spatial_weights(alpha=20.0, delta=0.01).to(
        device
    )

    history = {
        "epoch": [],
        "train_h1_loss": [],
        "train_h1_u_loss": [],
        "train_h1_v_loss": [],
        "train_h1_p_loss": [],
        "val_h1_loss": [],
        "val_h1_u_loss": [],
        "val_h1_v_loss": [],
        "val_h1_p_loss": [],
        "val_l2_loss": [],
        "lr": [],
    }

    best_val_loss = float("inf")
    best_model = None
    optimizer_state = None
    scheduler_state = None
    best_epoch = 0

    print("\n" + "=" * 72)
    print(
        f" Training {model_name} on [{device.type.upper()}] ({len(train_dataset)} train / {len(val_dataset)} val samples)"
    )
    print("=" * 72)
    print(
        f"{'Epoch':^7} | {'Train H1':^14} | {'Val H1':^14} | {'Val L2':^14} | {'LR':^9} | {'Status'}"
    )
    print("-" * 72)

    time_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_train_total_loss = torch.zeros(1, device=device)
        running_train_channel_loss = torch.zeros(3, device=device)

        # Shuffle indices directly on GPU
        perm = torch.randperm(num_train, device=device)

        for i in range(0, num_train, batch_size):
            idx = perm[i : i + batch_size]
            x_batch = x_train[idx]
            y_batch = y_train[idx]

            optimizer.zero_grad(set_to_none=True)

            predictions = model(x_batch)
            total_loss, uvp_error = H1Loss(
                predictions, y_batch, spatial_weights, lambda_grad=5
            )

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bs = x_batch.size(0)
            running_train_total_loss += total_loss.detach() * bs
            running_train_channel_loss += uvp_error.detach() * bs

        train_loss = (running_train_total_loss / num_train).item()
        train_channel_losses = (running_train_channel_loss / num_train).cpu()

        model.eval()
        running_val_total_loss = torch.zeros(1, device=device)
        running_val_channel_loss = torch.zeros(3, device=device)
        running_val_l2_loss = torch.zeros(1, device=device)

        with torch.inference_mode():
            for i in range(0, num_val, batch_size):
                x_batch = x_val[i : i + batch_size]
                y_batch = y_val[i : i + batch_size]

                predictions = model(x_batch)
                total_loss, uvp_error = H1Loss(
                    predictions, y_batch, spatial_weights, lambda_grad=5
                )
                val_l2_loss = l2loss(predictions, y_batch)

                bs = x_batch.size(0)
                running_val_total_loss += total_loss * bs
                running_val_channel_loss += uvp_error * bs
                running_val_l2_loss += val_l2_loss * bs

        val_loss = (running_val_total_loss / num_val).item()
        val_channel_losses = (running_val_channel_loss / num_val).cpu()
        val_l2_loss = (running_val_l2_loss / num_val).item()

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        # Record history
        history["epoch"].append(epoch)
        history["train_h1_loss"].append(float(train_loss))
        history["train_h1_u_loss"].append(float(train_channel_losses[0]))
        history["train_h1_v_loss"].append(float(train_channel_losses[1]))
        history["train_h1_p_loss"].append(float(train_channel_losses[2]))
        history["val_h1_loss"].append(float(val_loss))
        history["val_h1_u_loss"].append(float(val_channel_losses[0]))
        history["val_h1_v_loss"].append(float(val_channel_losses[1]))
        history["val_h1_p_loss"].append(float(val_channel_losses[2]))
        history["val_l2_loss"].append(float(val_l2_loss))
        history["lr"].append(float(current_lr))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            raw_model = getattr(model, "_orig_mod", model)
            best_model = {k: v.cpu().clone() for k, v in raw_model.state_dict().items()}
            optimizer_state = copy.deepcopy(optimizer.state_dict())
            scheduler_state = copy.deepcopy(scheduler.state_dict())
            best_epoch = epoch
            status = "SAVED (Best)"
        else:
            status = ""

        print(
            f"{epoch:^7d} | {train_loss:^14.5f} | {val_loss:^14.5f} | {val_l2_loss:^14.5f} | {current_lr:^9.2e} | {status}"
        )
        time_end = time.time()

    torch.save(
        {
            "history": history,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "model_state_dict": best_model,
            "optimizer_state_dict": optimizer_state,
            "scheduler_state_dict": scheduler_state,
            "architecture": "FNO with tucker factorised spectral convolution, MLP for channel mixing, hermitian symmetry. Modes = (24,48), C = 64, layers=4",
            "model_config": model_config,
            "hyperparameters": {
                "lr": lr,
                "batch_size": batch_size,
                "max_epochs": epochs,
                "optimizer": "AdamW",
                "scheduler": "CosineAnnealingLR + 25 Linear warmup",
                "loss": "Train on H1, Eval on H1 & L2. Spatially weighted with alpha=19.0, delta=0.01. Individual losses for u, v, p available",
            },
            "training_data_info": "",
            "normalized_data": True,
            "timestamp": str(datetime.now()),
            "training_time": time_end - time_start,
        },
        f"{model_name}.pt",
    )

    print("-" * 72)

    with open(f"training_history_{model_name}.json", "w") as f:
        json.dump(history, f, indent=4)

    print("Results successfully saved:")
    print(f"  ├── {model_name}.pt (Best Val Loss: {best_val_loss:.5f})")
    print(
        f"  └── training_history_{model_name}.json  (Loss metrics across all epochs)\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
    )
    args = parser.parse_args()
    train(args.model_name)
