"""Paired JPEG/blur validation evaluation; no training and no test access."""
import argparse
import csv
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import sys
import time
from zoneinfo import ZoneInfo

from common import DATA, RESULTS, ROOT, SOURCE, SEED, save_json
from cnn_baseline import BaselineCNN, prepare_batch
from mobilenet_transfer import build_model, extract_batch
import numpy as np
from PIL import Image, ImageFilter, features as pillow_features
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import torch
from tqdm import tqdm

CONDITIONS = [
    {"name": "original", "family": "original", "strength": 0},
    *[{"name": f"jpeg_q{q}", "family": "jpeg", "strength": q} for q in (90, 70, 50)],
    *[{"name": f"blur_r{r}", "family": "blur", "strength": r} for r in (0.5, 1.0, 1.5)],
]


def degrade(image, condition):
    """Each condition starts from original RGB pixels; degradations are not chained."""
    family, strength = condition["family"], condition["strength"]
    if family == "original":
        return image.copy()
    if family == "jpeg":
        with BytesIO() as buffer:
            image.save(buffer, format="JPEG", quality=int(strength), subsampling=2,
                       optimize=False, progressive=False)
            buffer.seek(0)
            with Image.open(buffer) as decoded:
                return decoded.convert("RGB")
    if family == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=float(strength)))
    raise ValueError(f"Unknown condition: {condition}")


def plot_results(rows, originals, labels, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {"cnn": "CNN", "mobilenet": "MobileNetV3-Small"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for col, family in enumerate(("jpeg", "blur")):
        values = [c["strength"] for c in CONDITIONS if c["family"] == family]
        xs = [100 if family == "jpeg" else 0] + values
        ticks = ["Original"] + [str(v) for v in values]
        for name in names:
            chosen = [next(row for row in rows if row["model"] == name and row["condition"] == "original")]
            chosen += [row for row in rows if row["model"] == name and row["family"] == family]
            for axis, metric in zip(axes[:, col], ("accuracy", "macro_f1")):
                axis.plot(xs, [row[f"{metric}_drop_pp"] for row in chosen], marker="o", label=names[name])
                axis.set(ylabel=f"{metric.replace('_', ' ').title()} drop (percentage points)",
                         xlabel="JPEG quality (4:2:0)" if family == "jpeg" else "Gaussian blur radius (pixels)")
                axis.set_xticks(xs, ticks)
                axis.axhline(0, color="gray", linewidth=0.7)
                axis.grid(alpha=0.2)
                axis.legend()
        if family == "jpeg":
            for axis in axes[:, col]:
                axis.invert_xaxis()
    fig.suptitle("Validation robustness — drops relative to each model's original-image result")
    fig.tight_layout()
    fig.savefig(output / "robustness_drops.png", dpi=170)
    plt.close(fig)
    rng = np.random.default_rng(SEED)
    selected = [int(rng.choice(np.flatnonzero(labels == label))) for label in (0, 1)]
    fig, axes = plt.subplots(2, len(CONDITIONS), figsize=(14, 5))
    for row, index in enumerate(selected):
        original = Image.fromarray(originals[index])
        for col, condition in enumerate(CONDITIONS):
            axes[row, col].imshow(degrade(original, condition), interpolation="nearest")
            axes[row, col].set_title(condition["name"], fontsize=10)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if col == 0:
                axes[row, col].set_ylabel("FAKE" if row == 0 else "REAL")
    fig.suptitle("Same validation examples — degradation at native 32 × 32 resolution")
    fig.tight_layout()
    fig.savefig(output / "degradation_examples.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    device = torch.device(("mps" if torch.backends.mps.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True, warn_only=True)
    start = datetime.now(ZoneInfo("Asia/Seoul"))
    output = RESULTS / "robustness" / start.strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    print("Saving results to:", output, "Device:", device, flush=True)
    split_path = DATA / "split_indices_clean.npz"
    split_checksum = sha256(split_path.read_bytes()).hexdigest()
    cleanup = json.loads((RESULTS / "cleanup_summary.json").read_text())
    source = json.loads(SOURCE.read_text())
    if split_checksum != cleanup["clean_indices_sha256"] or source != cleanup["source"]:
        raise ValueError("Clean split/source identity mismatch")
    if any(cleanup["unique_hash_overlaps_between_splits"].values()):
        raise ValueError("Cleanup report has cross-split duplicates")
    with np.load(split_path, allow_pickle=False) as saved:
        indices = saved["val_idx"].copy()
    if (len(indices) != cleanup["counts"]["validation"]["after"] or indices.ndim != 1
            or not np.issubdtype(indices.dtype, np.integer) or len(np.unique(indices)) != len(indices)
            or np.any(indices < 0) or np.any(indices >= source["splits"]["train"]["rows"])):
        raise ValueError("Invalid validation indices")
    runs, checkpoints, models, original_metrics = {}, {}, {}, {}
    for name, builder, module in (("cnn", BaselineCNN, "cnn_baseline.py"),
                                   ("mobilenet", lambda: build_model(pretrained=False), "mobilenet_transfer.py")):
        run = Path(json.loads((RESULTS / name / "latest_run.json").read_text())["run_directory"])
        config = json.loads((run / "config.json").read_text())
        if config["source"] != source or config["clean_indices_sha256"] != split_checksum:
            raise ValueError(f"{name} checkpoint does not use this cleaned dataset")
        if (ROOT / "src" / module).read_bytes() != (run / module).read_bytes():
            raise ValueError(f"{name} implementation changed since training; review inference code")
        path = run / "best.pt"
        checkpoints[name] = {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["config"] != config:
            raise ValueError(f"{name} checkpoint config mismatch")
        model = builder()
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        models[name] = model.to(device).eval()
        runs[name] = str(run)
        original_metrics[name] = json.loads((run / "validation_metrics.json").read_text())
    config = {"started_at": start.isoformat(), "seed": SEED, "device": str(device), "batch_size": args.batch_size,
              "partition": "validation", "conditions": CONDITIONS, "source": source,
              "clean_indices_sha256": split_checksum, "validation_index_order_sha256": sha256(indices.tobytes()).hexdigest(),
              "model_runs": runs, "checkpoints": checkpoints, "inference_only": True, "test_evaluated": False,
              "protocol": "Fixed condition grid saved before evaluation; same images/order and degraded pixels for both models",
              "degradation_order": "Independent transformation of original 32x32 RGB pixels, then each saved model's preprocessing",
              "jpeg": {"implementation": "Pillow JPEG encode/decode in memory", "quality": [90, 70, 50],
                       "subsampling": "4:2:0 (subsampling=2)", "optimize": False, "progressive": False},
              "blur": {"implementation": "Pillow ImageFilter.GaussianBlur", "radius_pixels": [0.5, 1.0, 1.5],
                       "note": "Pillow approximates Gaussian filtering with extended box filters; radius specifies standard deviation"},
              "cnn_preprocessing": "float32 /127.5 -1, native 32x32",
              "mobilenet_preprocessing": "saved ImageNet transforms: resize 256, center crop 224, ImageNet normalization",
              "labels": {"0": "FAKE", "1": "REAL"}, "decision_rule": "argmax of two logits; no threshold tuning",
              "metric_drops": "100 * (original metric - degraded metric); positive means worse performance",
              "python": sys.version, "platform": platform.platform(),
              "versions": {p: importlib.metadata.version(p) for p in ("torch", "torchvision", "numpy", "Pillow", "datasets", "scikit-learn")},
              "jpeg_codec": pillow_features.version_codec("jpg"),
              "documentation": ["https://pillow.readthedocs.io/en/stable/reference/ImageFilter.html#PIL.ImageFilter.GaussianBlur",
                                "https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html#jpeg"]}
    save_json(output / "config.json", config)
    for name in ("09_robustness_validation.py", "cnn_baseline.py", "mobilenet_transfer.py", "common.py"):
        (output / name).write_bytes((ROOT / "src" / name).read_bytes())
    from datasets import load_dataset
    original = load_dataset(source["repository"], revision=source["revision"], split="train")
    if (len(original) != source["splits"]["train"]["rows"]
            or original._fingerprint != source["splits"]["train"]["fingerprint"]
            or original.features["label"].names != ["FAKE", "REAL"]):
        raise ValueError("Original training partition identity mismatch")
    images = np.empty((len(indices), 32, 32, 3), dtype=np.uint8)
    labels = np.empty(len(indices), dtype=np.int64)
    for i, row in enumerate(tqdm(original.select(indices.tolist()), desc="Read validation only")):
        pixels = np.asarray(row["image"])
        if pixels.shape != (32, 32, 3) or pixels.dtype != np.uint8 or row["image"].mode != "RGB":
            raise ValueError("Unexpected source image")
        images[i], labels[i] = pixels, row["label"]
    expected = cleanup["counts"]["validation"]
    if np.bincount(labels, minlength=2).tolist() != [expected["FAKE"], expected["REAL"]]:
        raise ValueError("Validation label counts differ")
    rows, details, predictions, degraded_hashes = [], {}, {}, {}
    reference = {}
    for condition in CONDITIONS:
        condition_start = time.perf_counter()
        name = condition["name"]
        batches = {model_name: [] for model_name in models}
        pixel_hash = sha256()
        with torch.inference_mode():
            for begin in range(0, len(images), args.batch_size):
                end = min(begin + args.batch_size, len(images))
                altered = np.stack([np.asarray(degrade(Image.fromarray(pixels), condition)) for pixels in images[begin:end]])
                if altered.shape != (end - begin, 32, 32, 3) or altered.dtype != np.uint8:
                    raise ValueError("Degradation changed expected dimensions or type")
                pixel_hash.update(altered.tobytes())
                raw = torch.from_numpy(altered.transpose(0, 3, 1, 2).copy())
                cnn_input, _ = prepare_batch(raw, torch.from_numpy(labels[begin:end]), device)
                batches["cnn"].append(models["cnn"](cnn_input).argmax(1).cpu().numpy())
                features = extract_batch(models["mobilenet"], raw, device)
                batches["mobilenet"].append(models["mobilenet"].classifier(features).argmax(1).cpu().numpy())
        degraded_hashes[name] = pixel_hash.hexdigest()
        for model_name in models:
            predicted = np.concatenate(batches[model_name])
            predictions[f"{model_name}__{name}"] = predicted
            matrix = confusion_matrix(labels, predicted, labels=[0, 1])
            report = classification_report(labels, predicted, labels=[0, 1], target_names=["FAKE", "REAL"], output_dict=True, zero_division=0)
            accuracy, macro_f1 = accuracy_score(labels, predicted), report["macro avg"]["f1-score"]
            if name == "original":
                if matrix.tolist() != original_metrics[model_name]["confusion_matrix"]:
                    raise ValueError(f"{model_name} original validation predictions do not reproduce saved results")
                reference[model_name] = (accuracy, macro_f1, predicted.copy())
            clean_accuracy, clean_f1, clean_predictions = reference[model_name]
            row = {"model": model_name, "condition": name, "family": condition["family"],
                   "strength": condition["strength"], "images": len(labels), "accuracy": accuracy,
                   "macro_f1": macro_f1, "accuracy_drop_pp": 100 * (clean_accuracy - accuracy),
                   "macro_f1_drop_pp": 100 * (clean_f1 - macro_f1),
                   "prediction_flips_from_original": int(np.sum(predicted != clean_predictions)),
                   "original_correct_now_wrong": int(np.sum((clean_predictions == labels) & (predicted != labels))),
                   "original_wrong_now_correct": int(np.sum((clean_predictions != labels) & (predicted == labels)))}
            rows.append(row)
            details[f"{model_name}__{name}"] = {**row, "confusion_matrix": matrix.tolist(),
                        "confusion_matrix_order": ["FAKE", "REAL"], "classification_report": report}
            print(f"{name} — {model_name}: accuracy={accuracy:.2%}, macro F1={macro_f1:.4f}, "
                  f"accuracy drop={row['accuracy_drop_pp']:.2f} pp", flush=True)
        print(f"Condition completed in {time.perf_counter() - condition_start:.1f}s", flush=True)
        with (output / "metrics.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        save_json(output / "metrics.json", details)
        save_json(output / "progress.json", {"status": "evaluating", "completed_condition": name,
                                             "conditions_completed": len(rows) // 2, "conditions_total": len(CONDITIONS)})
    np.savez_compressed(output / "paired_predictions.npz", original_train_indices=indices, labels=labels, **predictions)
    for model_name, model in models.items():
        path = Path(checkpoints[model_name]["path"])
        if sha256(path.read_bytes()).hexdigest() != checkpoints[model_name]["sha256"]:
            raise ValueError("Checkpoint file changed")
        saved = torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
        if any(not torch.equal(value.detach().cpu(), saved[key]) for key, value in model.state_dict().items()):
            raise ValueError("Model state or BatchNorm changed during evaluation")
    if sha256(split_path.read_bytes()).hexdigest() != split_checksum:
        raise ValueError("Clean split changed")
    save_json(output / "verification.json", {"original_validation_results_reproduced_for_both_models": True,
              "both_checkpoint_files_and_model_states_unchanged": True, "clean_split_unchanged": True,
              "same_degraded_pixels_for_both_models": True, "degraded_pixels_sha256_by_condition": degraded_hashes,
              "validation_images_per_condition": len(labels), "test_evaluated": False, "retrained": False})
    plot_results(rows, images, labels, output)
    report = ("# Validation robustness — JPEG and Gaussian blur\n\n"
              "Both saved checkpoints evaluated on the same 9,766 cleaned validation images. "
              "No retraining, test access, threshold tuning, or checkpoint changes.\n\n"
              "| Condition | CNN accuracy | MobileNet accuracy | CNN macro F1 | MobileNet macro F1 |\n"
              "| --- | ---: | ---: | ---: | ---: |\n")
    for condition in CONDITIONS:
        a, b = (details[f"{model}__{condition['name']}"] for model in ("cnn", "mobilenet"))
        report += f"| {condition['name']} | {a['accuracy']:.2%} | {b['accuracy']:.2%} | {a['macro_f1']:.4f} | {b['macro_f1']:.4f} |\n"
    report += ("\nEach degradation is independently applied to original 32×32 RGB pixels before the models' "
               "unchanged preprocessing. JPEG uses explicit 4:2:0 chroma subsampling with qualities 90, 70, 50. "
               "Pillow GaussianBlur uses radii 0.5, 1.0, 1.5 pixels. Corruptions are not combined. "
               "Lower JPEG quality and larger blur radius represent stronger settings within their respective families.\n\n"
               "`metrics.csv` includes accuracy and macro-F1 drops in percentage points from each model's original result. "
               "`metrics.json` includes per-class metrics and confusion matrices. `paired_predictions.npz` stores the "
               "original validation row indices, labels, and predictions for every model/condition in identical order.\n\n"
               "These are validation experiments, not final held-out test results. The degradation settings were fixed "
               "before this run; they remain provisional for a later test protocol. The models have different pretraining "
               "and preprocessing, so this compares complete pipelines rather than architecture alone. One dataset mirror, "
               "one training seed, and a limited corruption grid do not establish universal robustness or statistical significance. "
               "Near-duplicates and mirror provenance remain unverified.\n\n"
               "Implementation references: [Pillow JPEG options](https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html#jpeg), "
               "[Pillow GaussianBlur](https://pillow.readthedocs.io/en/stable/reference/ImageFilter.html#PIL.ImageFilter.GaussianBlur).\n")
    (output / "REPORT.md").write_text(report)
    save_json(output / "progress.json", {"status": "complete", "conditions_completed": len(CONDITIONS), "models": 2})
    save_json(RESULTS / "robustness/latest_run.json", {"run_directory": str(output)})
    print(report, flush=True)


if __name__ == "__main__":
    main()
