"""Train a small CNN on cleaned CIFAKE images (validation only)."""

import argparse
import csv
from datetime import datetime
import importlib.metadata
import platform
import random
import sys
import time
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from common import RESULTS, ROOT, SEED, save_json
from cnn_baseline import BaselineCNN, prepare_batch
from training_data import load_clean_training_data


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """Train for one epoch, or validate if no optimizer is provided."""
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.int64, device=device)
    total_images = 0

    with torch.set_grad_enabled(is_training):
        for images, labels in loader:
            images, labels = prepare_batch(images, labels, device)
            if is_training:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = loss_fn(outputs, labels)

            if is_training:
                loss.backward()
                optimizer.step()

            total_loss += loss.detach() * len(labels)
            correct += (outputs.detach().argmax(dim=1) == labels).sum()
            total_images += len(labels)

    average_loss = total_loss.item() / total_images
    accuracy = correct.item() / total_images
    if not np.isfinite(average_loss):
        raise ValueError("Loss is not finite")
    return average_loss, accuracy


def save_plots(history, matrix, output_dir, best_epoch):
    # Plot training and validation performance over time.
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ("loss", "accuracy")):
        for split in ("train", "validation"):
            values = [row[f"{split}_{metric}"] for row in history]
            ax.plot(epochs, values, label=split)
        ax.axvline(best_epoch, color="gray", linestyle="--", label="selected epoch")
        ax.set(xlabel="Epoch", ylabel=metric.title(), title=f"CNN {metric}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["FAKE", "REAL"],
           yticklabels=["FAKE", "REAL"], xlabel="Predicted", ylabel="Actual",
           title="Best CNN — validation only")
    for i in range(2):
        for j in range(2):
            color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color)
    fig.tight_layout()
    fig.savefig(output_dir / "validation_confusion_matrix.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.patience) < 1 or args.learning_rate <= 0:
        parser.error("Training settings must be positive")

    # Use the Mac GPU when available, otherwise train on the CPU.
    if args.device == "auto":
        device_name = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device_name = args.device
    if device_name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available")
    device = torch.device(device_name)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True, warn_only=True)
    generator = torch.Generator().manual_seed(SEED)

    start_date = datetime.now(ZoneInfo("Asia/Seoul"))
    output_dir = RESULTS / "cnn" / start_date.strftime("%Y%m%d_%H%M%S_%f")
    output_dir.mkdir(parents=True, exist_ok=False)
    print("Saving results to:", output_dir)
    print("Training device:", device)

    train_data, val_data, data_info = load_clean_training_data()
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              generator=generator, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = BaselineCNN().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    # Save settings to make it easy to reproduce this experiment.
    config = {
        **vars(args), "device": str(device), "seed": SEED,
        "started_at": start_date.isoformat(), "architecture": str(model),
        "parameters": sum(p.numel() for p in model.parameters()),
        "preprocessing": "RGB 32x32 uint8 -> float32 /127.5 -1; no augmentation",
        "optimizer": {"name": "Adam", "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0},
        "criterion": "CrossEntropyLoss, unweighted, mean reduction",
        "early_stopping": {"monitor": "validation_loss", "patience": args.patience, "min_delta": 0},
        "checkpoint_selection": "strictly lowest validation loss; no test evaluation",
        "dataloader": {"num_workers": 0, "train_shuffle": True, "validation_shuffle": False,
                       "drop_last": False, "pin_memory": False},
        "determinism": "seed 42; deterministic algorithms warn_only; cross-device bitwise equality not guaranteed",
        "python": sys.version, "platform": platform.platform(),
        "versions": {name: importlib.metadata.version(name)
                     for name in ("torch", "torchvision", "numpy", "datasets", "scikit-learn")},
        **data_info,
    }
    save_json(output_dir / "config.json", config)
    for filename in ("07_train_cnn.py", "cnn_baseline.py", "training_data.py", "common.py"):
        (output_dir / filename).write_bytes((ROOT / "src" / filename).read_bytes())

    history = []
    best_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    training_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        train_loss, train_acc = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, loss_fn, device)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "validation_loss": val_loss,
            "validation_accuracy": val_acc,
            "seconds": time.perf_counter() - epoch_start,
        }
        history.append(row)
        with (output_dir / "history.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)

        # Save weights whenever validation loss becomes smaller.
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            weights = {name: value.detach().cpu().clone()
                       for name, value in model.state_dict().items()}
            torch.save({"model_state_dict": weights, "epoch": epoch,
                        "validation_loss": val_loss, "config": config}, output_dir / "best.pt")
        else:
            epochs_without_improvement += 1

        print(f"Epoch {epoch:02d}/{args.epochs}: train loss={train_loss:.4f}, accuracy={train_acc:.2%}; "
              f"validation loss={val_loss:.4f}, accuracy={val_acc:.2%}; {row['seconds']:.1f}s", flush=True)
        save_json(output_dir / "progress.json", {
            "status": "training", "last_epoch": epoch,
            "best_epoch": best_epoch, "best_validation_loss": best_loss,
        })
        if epochs_without_improvement >= args.patience:
            print("Early stopping: validation loss did not improve.")
            break

    # Reload the checkpoint selected using VALIDATION loss, never test accuracy.
    checkpoint = torch.load(output_dir / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    predicted_labels = []
    actual_labels = []
    with torch.inference_mode():
        for images, labels in val_loader:
            images, _ = prepare_batch(images, labels, device)
            predicted_labels.append(model(images).argmax(dim=1).cpu().numpy())
            actual_labels.append(labels.numpy())

    predicted = np.concatenate(predicted_labels)
    actual = np.concatenate(actual_labels)
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    report = classification_report(actual, predicted, labels=[0, 1],
                                   target_names=["FAKE", "REAL"], output_dict=True, zero_division=0)
    metrics = {
        "partition": "validation", "best_epoch": best_epoch,
        "best_validation_loss": best_loss, "accuracy": accuracy_score(actual, predicted),
        "classification_report": report, "confusion_matrix": matrix.tolist(),
        "confusion_matrix_order": ["FAKE", "REAL"], "epochs_completed": len(history),
        "early_stopped": epochs_without_improvement >= args.patience,
        "training_and_validation_seconds": time.perf_counter() - training_start,
        "test_evaluated": False,
    }
    save_json(output_dir / "validation_metrics.json", metrics)
    save_plots(history, matrix, output_dir, best_epoch)
    save_json(output_dir / "progress.json", {
        "status": "complete", "best_epoch": best_epoch,
        "best_validation_loss": best_loss, "epochs_completed": len(history),
    })

    summary = (
        "# CNN baseline — validation results\n\n"
        f"Device: {device}. Seed: {SEED}. Training rows: {len(train_data):,}; "
        f"validation rows: {len(val_data):,}.\n\n"
        f"Completed {len(history)} of at most {args.epochs} epochs; "
        f"selected epoch {best_epoch} by lowest validation loss.\n\n"
        f"- Validation loss: {best_loss:.4f}\n"
        f"- Validation accuracy: {metrics['accuracy']:.2%}\n"
        f"- Validation macro F1: {report['macro avg']['f1-score']:.4f}\n\n"
        "These are validation results, not final test performance. "
        "The test partition was not loaded or evaluated. No JPEG or blur was applied.\n\n"
        "Settings and source/split identity: `config.json`. Best weights: `best.pt`. "
        "Epoch history: `history.csv`. Per-class metrics: `validation_metrics.json`.\n\n"
        "Exact duplicates across splits were removed; near-duplicates and mirror provenance "
        "are not verified. Fixed seeds do not guarantee identical results across devices.\n"
    )
    (output_dir / "REPORT.md").write_text(summary)
    save_json(RESULTS / "cnn" / "latest_run.json", {
        "run_directory": str(output_dir), "best_epoch": best_epoch,
    })
    print(summary)


if __name__ == "__main__":
    main()
