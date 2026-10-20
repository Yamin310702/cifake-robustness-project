"""Train a frozen-feature MobileNetV3-Small head, then compare validation only."""
import argparse
import csv
from datetime import datetime
from hashlib import sha256
import importlib.metadata
import json
import platform
from pathlib import Path
import random
import sys
import time
from zoneinfo import ZoneInfo

from common import ROOT, RESULTS, SEED, save_json
from training_data import load_clean_training_data
from mobilenet_transfer import WEIGHTS, build_model, extract_batch
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def epoch_pass(head, loader, device, optimizer=None):
    head.train(optimizer is not None)
    loss_sum, correct, total = torch.zeros((), device=device), torch.zeros((), device=device), 0
    with torch.set_grad_enabled(optimizer is not None):
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = head(features)
            loss = nn.functional.cross_entropy(logits, labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            loss_sum += loss.detach() * len(labels)
            correct += (logits.detach().argmax(1) == labels).sum()
            total += len(labels)
    result = loss_sum.item() / total, correct.item() / total
    if not np.isfinite(result[0]):
        raise ValueError("Non-finite loss")
    return result


def extract_features(model, datasets, device, batch_size, output):
    start = time.perf_counter()
    result = []
    model.eval()  # Frozen BatchNorm statistics must never update.
    with torch.inference_mode():
        for name, dataset in datasets:
            features = torch.empty((len(dataset), 576), dtype=torch.float32)
            labels = torch.empty(len(dataset), dtype=torch.int64)
            offset = 0
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
            for batch, (images, targets) in enumerate(loader, 1):
                values = extract_batch(model, images, device).cpu()
                features[offset:offset + len(targets)] = values
                labels[offset:offset + len(targets)] = targets
                offset += len(targets)
                if batch % 50 == 0 or offset == len(dataset):
                    print(f"Frozen features — {name}: {offset:,}/{len(dataset):,}", flush=True)
                    save_json(output / "progress.json", {"status": "extracting_features", "split": name,
                                                         "rows_completed": offset, "rows_total": len(dataset)})
            if offset != len(dataset) or not torch.isfinite(features).all():
                raise ValueError("Incomplete or non-finite extracted features")
            result.append(TensorDataset(features, labels))
    # Materialize ordinary tensors outside inference_mode for classifier autograd.
    result = [TensorDataset(*(tensor.clone() for tensor in part.tensors)) for part in result]
    return result, time.perf_counter() - start


def save_figures(history, matrix, output, best_epoch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ("loss", "accuracy")):
        for name in ("train", "validation"):
            ax.plot([r["epoch"] for r in history], [r[f"{name}_{metric}"] for r in history], label=name)
        ax.axvline(best_epoch, color="gray", linestyle="--", label="selected epoch")
        ax.set(xlabel="Epoch", ylabel=metric.title(), title=f"MobileNetV3-Small {metric}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "training_curves.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["FAKE", "REAL"], yticklabels=["FAKE", "REAL"],
           xlabel="Predicted", ylabel="Actual", title="MobileNet — validation only")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(output / "validation_confusion_matrix.png", dpi=160)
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
        parser.error("Settings must be positive")
    device = torch.device(("mps" if torch.backends.mps.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True, warn_only=True)
    started = datetime.now(ZoneInfo("Asia/Seoul"))
    output = RESULTS / "mobilenet" / started.strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    print("Saving results to:", output, "Device:", device, flush=True)
    baseline_dir = json.loads((RESULTS / "cnn/latest_run.json").read_text())["run_directory"]
    baseline = Path(baseline_dir)
    baseline_config = json.loads((baseline / "config.json").read_text())
    baseline_checksum = sha256((baseline / "best.pt").read_bytes()).hexdigest()
    train, validation, info = load_clean_training_data()
    if (info["clean_indices_sha256"] != baseline_config["clean_indices_sha256"]
            or info["source"] != baseline_config["source"]):
        raise ValueError("CNN and MobileNet source/split identity differs")
    model = build_model().to(device)
    feature_state = {key: value.detach().cpu().clone() for key, value in model.features.state_dict().items()}
    config = {**vars(args), **info, "device": str(device), "seed": SEED, "started_at": started.isoformat(),
              "experiment": "MobileNetV3-Small frozen-feature transfer learning",
              "pretrained_weights": str(WEIGHTS), "weights_url": WEIGHTS.url,
              "preprocessing": str(WEIGHTS.transforms()), "augmentation": "none; no JPEG or blur",
              "architecture": str(model), "parameters": sum(p.numel() for p in model.parameters()),
              "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "frozen_backbone": True, "batchnorm": "frozen feature extractor in eval mode",
              "training": "one-time deterministic feature extraction; train entire classifier on cached features",
              "optimizer": {"name": "Adam", "lr": args.learning_rate, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0},
              "criterion": "unweighted mean CrossEntropyLoss", "checkpoint_selection": "lowest validation loss",
              "early_stopping": {"patience": args.patience, "min_delta": 0},
              "dataloader": {"num_workers": 0, "drop_last": False, "train_shuffle": True, "validation_shuffle": False},
              "determinism": "seed 42, deterministic algorithms warn_only; no bitwise guarantee across devices",
              "baseline_run": str(baseline), "baseline_checkpoint_sha256_before": baseline_checksum,
              "python": sys.version, "platform": platform.platform(),
              "versions": {p: importlib.metadata.version(p) for p in ("torch", "torchvision", "numpy", "datasets", "scikit-learn")}}
    save_json(output / "config.json", config)
    for name in ("08_train_mobilenet.py", "mobilenet_transfer.py", "training_data.py", "common.py"):
        (output / name).write_bytes((ROOT / "src" / name).read_bytes())
    (train_features, validation_features), extraction_seconds = extract_features(
        model, (("train", train), ("validation", validation)), device, args.batch_size, output)
    del train, validation
    # Features are kept in RAM for this run only; every future run re-extracts them.
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_features, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(validation_features, batch_size=args.batch_size, shuffle=False)
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=args.learning_rate)
    history, best_loss, best_epoch, stale = [], float("inf"), 0, 0
    training_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        begin = time.perf_counter()
        loss, acc = epoch_pass(model.classifier, train_loader, device, optimizer)
        val_loss, val_acc = epoch_pass(model.classifier, val_loader, device)
        row = {"epoch": epoch, "train_loss": loss, "train_accuracy": acc,
               "validation_loss": val_loss, "validation_accuracy": val_acc, "seconds": time.perf_counter() - begin}
        history.append(row)
        with (output / "history.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            torch.save({"model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "epoch": epoch, "validation_loss": val_loss, "config": config}, output / "best.pt")
        else:
            stale += 1
        print(f"Epoch {epoch:02d}/{args.epochs}: train loss={loss:.4f}, accuracy={acc:.2%}; "
              f"validation loss={val_loss:.4f}, accuracy={val_acc:.2%}; {row['seconds']:.1f}s", flush=True)
        save_json(output / "progress.json", {"status": "training", "last_epoch": epoch,
                                             "best_epoch": best_epoch, "best_validation_loss": best_loss})
        if stale >= args.patience:
            print("Early stopping: validation loss did not improve.", flush=True)
            break
    checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    predicted, actual = [], []
    with torch.inference_mode():
        for features, labels in val_loader:
            predicted.append(model.classifier(features.to(device)).argmax(1).cpu().numpy())
            actual.append(labels.numpy())
    actual, predicted = np.concatenate(actual), np.concatenate(predicted)
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    report = classification_report(actual, predicted, labels=[0, 1], target_names=["FAKE", "REAL"], output_dict=True, zero_division=0)
    metrics = {"partition": "validation", "accuracy": accuracy_score(actual, predicted), "classification_report": report,
               "confusion_matrix": matrix.tolist(), "confusion_matrix_order": ["FAKE", "REAL"],
               "best_epoch": best_epoch, "best_validation_loss": best_loss, "epochs_completed": len(history),
               "early_stopped": stale >= args.patience, "feature_extraction_seconds": extraction_seconds,
               "head_training_and_validation_seconds": time.perf_counter() - training_start, "test_evaluated": False}
    save_json(output / "validation_metrics.json", metrics)
    save_figures(history, matrix, output, best_epoch)
    unchanged_features = all(torch.equal(value.detach().cpu(), feature_state[key])
                             for key, value in model.features.state_dict().items())
    baseline_unchanged = sha256((baseline / "best.pt").read_bytes()).hexdigest() == baseline_checksum
    if not unchanged_features or not baseline_unchanged:
        raise ValueError("Frozen features or CNN checkpoint changed")
    save_json(output / "verification.json", {"frozen_features_and_batchnorm_unchanged": unchanged_features,
              "cnn_checkpoint_unchanged": baseline_unchanged, "same_clean_split_as_cnn": True, "test_evaluated": False})
    baseline_metrics = json.loads((baseline / "validation_metrics.json").read_text())
    summary = (f"# MobileNetV3-Small — frozen-feature transfer learning\n\n"
               f"ImageNet-pretrained backbone frozen; entire classifier trained. Device: {device}. Seed: {SEED}.\n\n"
               f"Same cleaned split as CNN: 88,936 training and 9,766 validation images.\n\n"
               f"Completed {len(history)} epochs; selected epoch {best_epoch} by lowest validation loss.\n\n"
               f"| Validation metric | CNN baseline | MobileNetV3-Small |\n| --- | ---: | ---: |\n"
               f"| Accuracy | {baseline_metrics['accuracy']:.2%} | {metrics['accuracy']:.2%} |\n"
               f"| Macro F1 | {baseline_metrics['classification_report']['macro avg']['f1-score']:.4f} | {report['macro avg']['f1-score']:.4f} |\n"
               f"| Loss | {baseline_metrics['best_validation_loss']:.4f} | {best_loss:.4f} |\n\n"
               "MobileNet uses pretrained weights with resize to 256, center crop to 224, and ImageNet normalization; "
               "CNN uses 32x32 inputs scaled to [-1,1]. This compares complete pipelines, not architecture alone. "
               "Same sample identities, seed, optimizer defaults, batch size, epoch limit, and stopping rule. "
               "The baseline checkpoint and frozen MobileNet features/BatchNorm were verified unchanged.\n\n"
               "Validation results are used for model selection, not final test performance. No test images were loaded or evaluated. "
               "JPEG and blur robustness remain untested. A single seed does not establish statistical significance. "
               "Near-duplicates and mirror correspondence with the original release remain unverified.\n")
    (output / "REPORT.md").write_text(summary)
    save_json(output / "progress.json", {"status": "complete", "best_epoch": best_epoch, "epochs_completed": len(history)})
    save_json(RESULTS / "mobilenet/latest_run.json", {"run_directory": str(output), "best_epoch": best_epoch})
    print(summary, flush=True)


if __name__ == "__main__":
    main()
