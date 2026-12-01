"""Exploratory CIFAKE-only architecture comparison; train/validation only."""
import argparse
import csv
from datetime import datetime
from hashlib import sha256
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import random
import sys
import time
from zoneinfo import ZoneInfo

from common import ROOT, RESULTS, DATA, save_json
from training_data import load_clean_training_data
from extended_models import FrozenTransferModel, WEIGHTS
from test_statistics import write_csv
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def evaluate_predictions(labels, predicted):
    report = classification_report(labels, predicted, labels=[0, 1], target_names=["FAKE", "REAL"],
                                   output_dict=True, zero_division=0)
    return {"accuracy": accuracy_score(labels, predicted), "macro_f1": report["macro avg"]["f1-score"],
            "fake_recall": report["FAKE"]["recall"], "real_recall": report["REAL"]["recall"],
            "predicted_real_fraction": float(np.mean(predicted == 1)),
            "confusion_matrix": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
            "classification_report": report}


def feature_dataset(model, dataset, device, batch_size, output, stage, degradation=None):
    # Buffers are ordinary tensors, allocated before inference_mode for later autograd.
    features = torch.empty((len(dataset), model.feature_dim), dtype=torch.float32)
    targets = torch.empty(len(dataset), dtype=torch.int64)
    offset = 0
    model.eval()
    with torch.inference_mode():
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        for batch, (images, labels) in enumerate(loader, 1):
            if degradation is not None:
                altered = np.stack([np.asarray(degradation(Image.fromarray(image.numpy().transpose(1, 2, 0))))
                                    for image in images])
                images = torch.from_numpy(altered.transpose(0, 3, 1, 2).copy())
            values = model.extract(images, device).cpu()
            features[offset:offset + len(labels)] = values
            targets[offset:offset + len(labels)] = labels
            offset += len(labels)
            if batch % 50 == 0 or offset == len(dataset):
                print(f"{model.name} {stage}: {offset:,}/{len(dataset):,}", flush=True)
                save_json(output / "progress.json", {"status": "extracting_features", "model": model.name,
                            "stage": stage, "rows_completed": offset, "rows_total": len(dataset)})
    if offset != len(dataset) or not torch.isfinite(features).all() or features.is_inference():
        raise ValueError("Invalid extracted features")
    return TensorDataset(features, targets)


def epoch_pass(head, loader, device, optimizer=None):
    head.train(optimizer is not None)
    losses = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    total = 0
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
            losses += loss.detach() * len(labels)
            correct += (logits.detach().argmax(1) == labels).sum()
            total += len(labels)
    loss = losses.item() / total
    if not np.isfinite(loss):
        raise ValueError("Non-finite training loss")
    return loss, correct.item() / total


def predict_head(head, dataset, device, batch_size):
    head.eval()
    with torch.inference_mode():
        return np.concatenate([head(features.to(device)).argmax(1).cpu().numpy()
                               for features, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False)])


def train_seed(model, training, validation, seed, args, config, output, device):
    random.seed(seed)
    np.random.seed(seed)
    model.reset_head(seed)
    loader = DataLoader(training, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    val_loader = DataLoader(validation, batch_size=args.batch_size, shuffle=False, num_workers=0)
    optimizer = torch.optim.Adam(model.head.parameters(), lr=args.learning_rate)
    history, best_loss, best_epoch, stale = [], float("inf"), 0, 0
    for epoch in range(1, args.epochs + 1):
        begin = time.perf_counter()
        loss, accuracy = epoch_pass(model.head, loader, device, optimizer)
        val_loss, val_accuracy = epoch_pass(model.head, val_loader, device)
        row = {"epoch": epoch, "train_loss": loss, "train_accuracy": accuracy,
               "validation_loss": val_loss, "validation_accuracy": val_accuracy,
               "seconds": time.perf_counter() - begin}
        history.append(row)
        write_csv(output / "history.csv", history)
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            torch.save({"model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "model_name": model.name, "seed": seed, "epoch": epoch,
                        "validation_loss": val_loss, "config": config}, output / "best.pt")
        else:
            stale += 1
        print(f"{model.name} seed {seed} epoch {epoch:02d}: val loss={val_loss:.4f}, accuracy={val_accuracy:.2%}", flush=True)
        if stale >= args.patience:
            break
    saved = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.eval()
    predictions = predict_head(model.head, validation, device, args.batch_size)
    metrics = evaluate_predictions(validation.tensors[1].numpy(), predictions)
    metrics.update({"best_epoch": best_epoch, "epochs_completed": len(history), "best_validation_loss": best_loss,
                    "seed": seed, "partition": "validation", "test_evaluated": False})
    save_json(output / "validation_metrics.json", metrics)
    head_state = {key: value.detach().cpu().clone() for key, value in model.head.state_dict().items()}
    return metrics, predictions, head_state


def plot_comparison(rows, conditions, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"cnn": "#245D8C", "mobilenet": "#D27929", "resnet18": "#3F8C5A", "efficientnet_b0": "#8057A1"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for col, family in enumerate(("jpeg", "blur")):
        selected = [c for c in conditions if c["family"] in ("original", family)]
        for model, color in colors.items():
            chosen = [next(r for r in rows if r["model"] == model and r["seed"] == 42 and r["condition"] == c["name"])
                      for c in selected]
            for row, field in enumerate(("accuracy", "macro_f1")):
                ax = axes[row, col]
                ax.plot(range(len(chosen)), [100 * r[field] for r in chosen], marker="o", label=model, color=color)
                ax.set_xticks(range(len(chosen)), ["Original"] + [str(c["strength"]) for c in selected[1:]])
                ax.set(xlabel="JPEG quality" if family == "jpeg" else "Blur radius (pixels)",
                       ylabel="Accuracy (%)" if row == 0 else "Macro F1 (%)", ylim=(0, 103))
                ax.grid(alpha=.2)
        axes[0, col].legend(fontsize=8)
    fig.suptitle("CIFAKE validation-only model extension - primary seed 42")
    fig.tight_layout()
    fig.savefig(output / "four_model_validation.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=tuple(WEIGHTS), default=list(WEIGHTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.patience) < 1 or args.learning_rate <= 0:
        parser.error("Settings must be positive")
    if len(set(args.models)) != len(args.models) or len(set(args.seeds)) != len(args.seeds) or 42 not in args.seeds:
        parser.error("Use distinct models/seeds and include primary seed 42")
    device = torch.device(("mps" if torch.backends.mps.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True, warn_only=True)
    start = datetime.now(ZoneInfo("Asia/Seoul"))
    output = RESULTS / "model_extension" / start.strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    print("New CIFAKE-only validation experiment:", output, "Device:", device, flush=True)
    old_run = Path(json.loads((RESULTS / "robustness/latest_run.json").read_text())["run_directory"])
    old_config = json.loads((old_run / "config.json").read_text())
    old_metrics = json.loads((old_run / "metrics.json").read_text())
    preservation = {item["path"]: digest(Path(item["path"])) for item in old_config["checkpoints"].values()}
    for item in old_config["checkpoints"].values():
        if preservation[item["path"]] != item["sha256"]:
            raise ValueError("Original checkpoint no longer matches the baseline reference")
    for path in (ROOT / "protocols/final_test_protocol.json", ROOT / "output/pdf/CIFAKE_Final_Project_Report.pdf"):
        if path.exists():
            preservation[str(path)] = digest(path)
    test_pointer = RESULTS / "test/latest_run.json"
    if test_pointer.exists():
        previous_test = Path(json.loads(test_pointer.read_text())["run_directory"])
        for name in ("paired_predictions.npz", "metrics.json"):
            preservation[str(previous_test / name)] = digest(previous_test / name)
    config = {**vars(args), "device": str(device), "started_at": start.isoformat(),
              "experiment": "CIFAKE-only exploratory frozen-feature model extension",
              "primary_seed": 42, "additional_seeds": [s for s in args.seeds if s != 42],
              "training_policy": "unweighted cross entropy; Adam; original clean training images; no augmentation",
              "checkpoint_selection": "lowest original-image validation loss; patience 3; min_delta 0",
              "development_comparison": "primary seed 42; mean macro F1 across all seven fixed validation conditions; also report worst FAKE recall and clean accuracy",
              "scope": "post-test exploratory development; original test already examined in earlier study; no new held-out claims",
              "test_images_loaded_or_evaluated": False, "original_study_files_sha256": preservation,
              "conditions": old_config["conditions"], "baseline_robustness_run": str(old_run),
              "versions": {p: importlib.metadata.version(p) for p in ("torch", "torchvision", "numpy", "datasets", "Pillow", "scikit-learn")}}
    save_json(output / "config.json", config)  # Fixed before training, not selected from results.
    for name in ("12_extend_cifake_models.py", "extended_models.py", "training_data.py", "common.py"):
        (output / name).write_bytes((ROOT / "src" / name).read_bytes())
    spec = importlib.util.spec_from_file_location("extension_corruptions", old_run / "09_robustness_validation.py")
    transforms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transforms)
    if transforms.CONDITIONS != config["conditions"]:
        raise ValueError("Baseline condition definitions changed")
    train, validation, info = load_clean_training_data()
    if info["source"] != old_config["source"] or info["clean_indices_sha256"] != old_config["clean_indices_sha256"]:
        raise ValueError("Dataset/source differs from original study")
    config.update(info)
    save_json(output / "config.json", config)
    with np.load(DATA / "split_indices_clean.npz", allow_pickle=False) as archive:
        val_indices = archive["val_idx"].copy()
    labels = validation.labels[validation.indices].numpy()
    with np.load(old_run / "paired_predictions.npz", allow_pickle=False) as archive:
        if not np.array_equal(labels, archive["labels"]) or not np.array_equal(val_indices, archive["original_train_indices"]):
            raise ValueError("Validation labels/index ordering differ from baselines")
        all_predictions = {key: archive[key].copy() for key in archive.files if "__" in key}
    rows, details, original_results = [], {}, {}
    for model in ("cnn", "mobilenet"):
        for condition in config["conditions"]:
            result = old_metrics[f"{model}__{condition['name']}"]
            rows.append({"model": model, "seed": 42, "condition": condition["name"], "family": condition["family"],
                         "accuracy": result["accuracy"], "macro_f1": result["macro_f1"],
                         "fake_recall": result["classification_report"]["FAKE"]["recall"],
                         "real_recall": result["classification_report"]["REAL"]["recall"]})
    for name in args.models:
        model_output = output / name
        model_output.mkdir()
        model = FrozenTransferModel(name).to(device)
        frozen_state = {key: value.detach().cpu().clone() for key, value in model.features.state_dict().items()}
        model_config = {**config, "model": name, "weights": str(WEIGHTS[name]), "weights_url": WEIGHTS[name].url,
                        "preprocessing": str(WEIGHTS[name].transforms()), "feature_dimension": model.feature_dim,
                        "total_parameters": sum(p.numel() for p in model.parameters()),
                        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                        "frozen_features_and_batchnorm": True, "head": str(model.head)}
        save_json(model_output / "config.json", model_config)
        begin = time.perf_counter()
        training_features = feature_dataset(model, train, device, args.batch_size, output, "train")
        validation_features = feature_dataset(model, validation, device, args.batch_size, output, "validation_original")
        extraction_seconds = time.perf_counter() - begin
        heads = {}
        for seed in args.seeds:
            seed_output = model_output / f"seed_{seed}"
            seed_output.mkdir()
            seed_config = {**model_config, "seed": seed}
            save_json(seed_output / "config.json", seed_config)
            result, predictions, head = train_seed(model, training_features, validation_features, seed,
                                                  args, seed_config, seed_output, device)
            heads[seed] = head
            original_results[f"{name}__seed{seed}"] = result
            all_predictions[f"{name}__seed{seed}__original"] = predictions
        del training_features
        for condition in config["conditions"]:
            cname = condition["name"]
            if cname == "original":
                data = validation_features
            else:
                data = feature_dataset(model, validation, device, args.batch_size, output, cname,
                                       lambda image, c=condition: transforms.degrade(image, c))
            for seed in args.seeds:
                model.head.load_state_dict(heads[seed], strict=True)
                predictions = predict_head(model.head, data, device, args.batch_size)
                if cname == "original" and not np.array_equal(predictions, all_predictions[f"{name}__seed{seed}__original"]):
                    raise ValueError("Reloaded head does not reproduce original predictions")
                result = evaluate_predictions(labels, predictions)
                all_predictions[f"{name}__seed{seed}__{cname}"] = predictions
                rows.append({"model": name, "seed": seed, "condition": cname, "family": condition["family"],
                             **{k: result[k] for k in ("accuracy", "macro_f1", "fake_recall", "real_recall")}})
                details[f"{name}__seed{seed}__{cname}"] = result
                print(f"{name} seed {seed} {cname}: accuracy={result['accuracy']:.2%}, F1={result['macro_f1']:.4f}", flush=True)
            if cname != "original":
                del data
        if any(not torch.equal(value.detach().cpu(), frozen_state[key]) for key, value in model.features.state_dict().items()):
            raise ValueError("Frozen features/BatchNorm changed")
        save_json(model_output / "verification.json", {"features_and_batchnorm_unchanged": True,
                  "extraction_seconds": extraction_seconds, "test_evaluated": False})
        write_csv(output / "condition_metrics.csv", rows)
        save_json(output / "condition_metrics.json", details)
        np.savez_compressed(output / "paired_validation_predictions.npz", original_train_indices=val_indices, labels=labels, **all_predictions)
        del model, frozen_state, validation_features
        if device.type == "mps":
            torch.mps.empty_cache()
    summary = []
    for name in ("cnn", "mobilenet", *args.models):
        for seed in ([42] if name in ("cnn", "mobilenet") else args.seeds):
            selected = [r for r in rows if r["model"] == name and r["seed"] == seed]
            original = next(r for r in selected if r["condition"] == "original")
            summary.append({"model": name, "seed": seed, "clean_accuracy": original["accuracy"],
                            "clean_macro_f1": original["macro_f1"],
                            "mean_macro_f1_all_conditions": float(np.mean([r["macro_f1"] for r in selected])),
                            "worst_fake_recall": min(r["fake_recall"] for r in selected)})
    write_csv(output / "model_summary.csv", summary)
    variability = []
    for name in args.models:
        selected = [r for r in summary if r["model"] == name]
        variability.append({"model": name, "seeds": len(selected),
            **{f"{field}_{stat}": float(np.mean([r[field] for r in selected])) if stat == "mean"
               else float(np.std([r[field] for r in selected], ddof=1)) if len(selected) > 1 else None
               for field in ("clean_accuracy", "mean_macro_f1_all_conditions", "worst_fake_recall") for stat in ("mean", "std")}})
    write_csv(output / "new_model_seed_variability.csv", variability)
    if set(args.models) == set(WEIGHTS):
        plot_comparison(rows, config["conditions"], output)
    for path, expected in preservation.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Original study artifact changed: {path}")
    if digest(DATA / "split_indices_clean.npz") != info["clean_indices_sha256"]:
        raise ValueError("Clean split changed")
    report = ("# CIFAKE-only model extension - exploratory validation results\n\n"
        "CIFAKE, its pinned source revision, and the existing cleaned split remain unchanged. "
        "ResNet18 and EfficientNet-B0 use frozen ImageNet features and architecture-specific binary heads. "
        "This first extension isolates extra frozen-feature baselines; it does not add augmentation or backbone fine-tuning.\n\n"
        "Training uses original images only, Adam 0.001, batch 128, at most 15 epochs and patience 3. "
        "Lowest original-image validation loss selects each checkpoint. Primary comparison uses seed 42 for every model. "
        "The two added models also run seeds 43/44 to describe their head-training variability; old models remain single-seed references.\n\n"
        "| Model | Seed | Clean validation accuracy | Clean macro F1 | Mean macro F1 across 7 conditions | Worst FAKE recall |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: |\n")
    for r in summary:
        report += f"| {r['model']} | {r['seed']} | {r['clean_accuracy']:.2%} | {r['clean_macro_f1']:.4f} | {r['mean_macro_f1_all_conditions']:.4f} | {r['worst_fake_recall']:.2%} |\n"
    report += ("\n`condition_metrics.csv` reports every original/JPEG/blur condition. No conditions are excluded from the development summary. "
        "`new_model_seed_variability.csv` reports sample standard deviations across new-model seeds. "
        "Those are training-seed variation, not confidence intervals for the four-model comparison. "
        "The average macro F1 is an explicitly chosen development score, not a deployment performance estimate.\n\n"
        "The original test has already been examined in the completed study. This extension loads only the original training "
        "partition and evaluates cleaned validation rows; it makes no new independent held-out claim. "
        "Original checkpoints, protocol, test predictions/metrics and final PDF were verified unchanged. "
        "Different heads, pretraining and preprocessing mean this compares pipelines rather than architecture alone. "
        "Higher validation scores do not establish a universally best detector.\n")
    (output / "REPORT.md").write_text(report)
    save_json(output / "verification.json", {"cifake_source_and_clean_indices_unchanged": True,
        "original_study_artifacts_unchanged": True, "test_images_loaded_or_evaluated": False,
        "original_results_preserved": preservation})
    save_json(output / "progress.json", {"status": "complete", "models": args.models, "seeds": args.seeds})
    save_json(RESULTS / "model_extension/latest_run.json", {"run_directory": str(output)})
    print(report, flush=True)


if __name__ == "__main__":
    main()
