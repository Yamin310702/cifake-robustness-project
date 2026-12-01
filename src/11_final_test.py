"""Run the finalized held-out protocol. Default: preflight only, no test access."""
import argparse
from datetime import datetime
from hashlib import sha256
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import random
import sys
import time
from zoneinfo import ZoneInfo

from common import ROOT, RESULTS, DATA, SOURCE, save_json
from cnn_baseline import BaselineCNN, prepare_batch
from mobilenet_transfer import build_model, extract_batch
from test_statistics import summarize, clustered_accuracy_bootstrap, interval_rows, write_csv
import numpy as np
from PIL import Image, features as pillow_features
import torch
from tqdm import tqdm


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def preflight(device):
    path = ROOT / "protocols/final_test_protocol.json"
    expected = (path.parent / "final_test_protocol.sha256").read_text().split()[0]
    if checksum(path) != expected:
        raise ValueError("Protocol checksum mismatch")
    protocol = json.loads(path.read_text())
    if json.loads(SOURCE.read_text()) != protocol["source"]:
        raise ValueError("Dataset source changed")
    if checksum(DATA / "split_indices_clean.npz") != protocol["clean_indices_sha256"]:
        raise ValueError("Clean split changed")
    with np.load(DATA / "split_indices_clean.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["test_idx"], np.arange(protocol["test_partition"]["images"])):
            raise ValueError("Original test indices or order changed")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    versions = {p: importlib.metadata.version(p) for p in ("torch", "torchvision", "numpy", "datasets", "scikit-learn", "Pillow")}
    if versions["Pillow"] != protocol["codec_versions"]["Pillow"] or pillow_features.version_codec("jpg") != protocol["codec_versions"]["jpeg_codec"]:
        raise ValueError("Pillow/JPEG codec differs from locked protocol")
    resolved, states, checkpoint_configs = {}, {}, {}
    for model, identity in protocol["checkpoints"].items():
        candidate = ROOT / identity["path"]
        if candidate.exists():
            candidates = [candidate]
        else:
            candidates = sorted((RESULTS / model).glob("*/best.pt"))
        matches = [p for p in candidates if checksum(p) == identity["sha256"]]
        if not matches:
            raise ValueError(f"Cannot find locked {model} checkpoint by SHA-256")
        chosen = matches[0]
        checkpoint = torch.load(chosen, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        if config["source"] != protocol["source"] or config["clean_indices_sha256"] != protocol["clean_indices_sha256"]:
            raise ValueError(f"{model} checkpoint source/split mismatch")
        for name, version in config["versions"].items():
            if versions[name] != version:
                raise ValueError(f"{model}: {name} version differs from training")
        module = "cnn_baseline.py" if model == "cnn" else "mobilenet_transfer.py"
        if (ROOT / "src" / module).read_bytes() != (chosen.parent / module).read_bytes():
            raise ValueError(f"{model} inference implementation differs from saved source")
        resolved[model] = str(chosen)
        states[model] = checkpoint["model_state_dict"]
        checkpoint_configs[model] = config
    robustness_run = Path(json.loads((RESULTS / "robustness/latest_run.json").read_text())["run_directory"])
    validation_config = json.loads((robustness_run / "config.json").read_text())
    if (validation_config["conditions"] != protocol["conditions"]
            or any(validation_config["checkpoints"][name]["sha256"] != identity["sha256"]
                   for name, identity in protocol["checkpoints"].items())):
        raise ValueError("Validation reference differs from locked models/conditions")
    # Reuse exactly the corruption implementation that produced validation results.
    transform_path = robustness_run / "09_robustness_validation.py"
    spec = importlib.util.spec_from_file_location("locked_validation_transforms", transform_path)
    transforms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transforms)
    if transforms.CONDITIONS != protocol["conditions"]:
        raise ValueError("Corruption implementation conditions differ from protocol")
    report = {"protocol_sha256": expected, "resolved_checkpoints": resolved,
              "checkpoint_hashes_verified": True, "split_verified": True,
              "versions": versions, "jpeg_codec": pillow_features.version_codec("jpg"),
              "device": device, "test_images_read": False,
              "corruption_source": str(transform_path), "corruption_source_sha256": checksum(transform_path)}
    return protocol, report, states, checkpoint_configs, transforms, robustness_run


def plot_results(rows, intervals, conditions, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    full = [r for r in rows if r["population"] == "full_test"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for col, family in enumerate(("jpeg", "blur")):
        selected_conditions = [c for c in conditions if c["family"] in ("original", family)]
        positions = np.arange(len(selected_conditions))
        for model, label in (("cnn", "CNN"), ("mobilenet", "MobileNetV3-Small")):
            selected = [next(r for r in full if r["model"] == model and r["condition"] == c["name"]) for c in selected_conditions]
            for axis, metric, title in ((axes[0, col], "accuracy_drop_pp", "Accuracy drop (pp)"),
                                        (axes[1, col], "macro_f1_drop_pp", "Macro F1 drop (pp)")):
                axis.plot(positions, [r[metric] for r in selected], marker="o", label=label)
                axis.set_xticks(positions, ["Original"] + [str(c["strength"]) for c in selected_conditions[1:]])
                axis.set(xlabel="JPEG quality (4:2:0)" if family == "jpeg" else "Blur radius (pixels)", ylabel=title)
                axis.axhline(0, color="gray", linewidth=.7)
                axis.grid(alpha=.2)
                axis.legend()
    fig.suptitle("Held-out test: performance drops relative to original inputs")
    fig.tight_layout()
    fig.savefig(output / "test_robustness_drops.png", dpi=170)
    plt.close(fig)
    selected = [r for r in intervals if r["population"] == "full_test"]
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, row in enumerate(selected):
        ax.plot([row["ci95_low_pp"], row["ci95_high_pp"]], [i, i], color="navy", linewidth=2)
        ax.scatter([row["difference_pp"]], [i], color="navy")
    ax.axvline(0, color="gray", linestyle="--")
    ax.set(yticks=range(len(selected)), yticklabels=[r["condition"] for r in selected],
           xlabel="MobileNet minus CNN accuracy (percentage points)",
           title="Held-out test: paired cluster-bootstrap pointwise 95% intervals")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "test_accuracy_difference_intervals.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for model in ("cnn", "mobilenet"):
        selected = [next(r for r in full if r["model"] == model and r["condition"] == c["name"]) for c in conditions]
        for axis, metric, title in zip(axes, ("fake_recall", "real_recall", "predicted_real_fraction"),
                                       ("FAKE recall", "REAL recall", "Predicted REAL")):
            axis.plot(range(len(selected)), [100 * r[metric] for r in selected], marker="o", label=model)
            axis.set_xticks(range(len(selected)), [r["condition"] for r in selected], rotation=45, ha="right")
            axis.set(title=title, ylabel="Percent", ylim=(0, 103))
            axis.legend()
            axis.grid(alpha=.2)
    axes[2].axhline(50, color="gray", linestyle="--")
    fig.tight_layout()
    fig.savefig(output / "test_class_recall_and_prediction_bias.png", dpi=170)
    plt.close(fig)


def evaluate(protocol, preflight_report, states, checkpoint_configs, transforms, validation_run):
    # Stop if the primary experiment already completed: reuse its saved predictions.
    if (RESULTS / "test/latest_run.json").exists():
        raise RuntimeError("A final test run already completed. Review existing results rather than retuning on test.")
    started = datetime.now(ZoneInfo("Asia/Seoul"))
    output = RESULTS / "test" / started.strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    device = torch.device(preflight_report["device"])
    batch_size = protocol["execution"]["batch_size"]
    random.seed(protocol["execution"]["seed"])
    np.random.seed(protocol["execution"]["seed"])
    torch.manual_seed(protocol["execution"]["seed"])
    torch.use_deterministic_algorithms(True, warn_only=True)
    config = {"started_at": started.isoformat(), "partition": "test", "protocol": protocol,
              "preflight": preflight_report, "batch_size": batch_size, "device": str(device),
              "python": sys.version, "platform": platform.platform(),
              "models_retrained": False, "thresholds_tuned": False}
    save_json(output / "config.json", config)
    (output / "final_test_protocol.json").write_bytes((ROOT / "protocols/final_test_protocol.json").read_bytes())
    for name in ("11_final_test.py", "test_statistics.py", "common.py", "cnn_baseline.py", "mobilenet_transfer.py"):
        (output / name).write_bytes((ROOT / "src" / name).read_bytes())
    (output / "locked_corruptions.py").write_bytes(Path(preflight_report["corruption_source"]).read_bytes())
    save_json(output / "progress.json", {"status": "preflight_passed", "test_evaluated": False})
    print("Final test run:", output, "Device:", device, flush=True)
    models = {"cnn": BaselineCNN(), "mobilenet": build_model(pretrained=False)}
    for name, model in models.items():
        model.load_state_dict(states[name], strict=True)
        models[name] = model.to(device).eval()
    # Verify original validation predictions first, before any held-out test access.
    from datasets import load_dataset
    source = protocol["source"]
    original_train = load_dataset(source["repository"], revision=source["revision"], split="train")
    if original_train._fingerprint != source["splits"]["train"]["fingerprint"]:
        raise ValueError("Training fingerprint mismatch")
    with np.load(DATA / "split_indices_clean.npz", allow_pickle=False) as split:
        validation_indices = split["val_idx"].copy()
    with np.load(validation_run / "paired_predictions.npz", allow_pickle=False) as saved:
        if not np.array_equal(validation_indices, saved["original_train_indices"]):
            raise ValueError("Validation reference index order mismatch")
        references = {name: saved[f"{name}__original"].copy() for name in models}
    def predict_batch(pixels):
        raw = torch.from_numpy(pixels.transpose(0, 3, 1, 2).copy())
        cnn_pixels, _ = prepare_batch(raw, torch.zeros(len(raw), dtype=torch.int64), device)
        return {"cnn": models["cnn"](cnn_pixels).argmax(1).cpu().numpy(),
                "mobilenet": models["mobilenet"].classifier(extract_batch(models["mobilenet"], raw, device)).argmax(1).cpu().numpy()}
    with torch.inference_mode():
        selected = original_train.select(validation_indices.tolist())
        for begin in range(0, len(selected), batch_size):
            end = min(begin + batch_size, len(selected))
            rows = selected[begin:end]
            pixels = np.stack([np.asarray(im) for im in rows["image"]])
            predicted = predict_batch(pixels)
            if any(not np.array_equal(predicted[name], references[name][begin:end]) for name in models):
                raise ValueError("Full validation reference predictions differ; test remains unaccessed")
    print("All original validation predictions reproduced. Beginning the locked held-out evaluation.", flush=True)
    save_json(output / "progress.json", {"status": "loading_test", "validation_reference_reproduced": True,
                                         "test_access_started_at": datetime.now(ZoneInfo("Asia/Seoul")).isoformat()})
    original = load_dataset(source["repository"], revision=source["revision"], split="test")
    if (len(original) != source["splits"]["test"]["rows"]
            or original._fingerprint != source["splits"]["test"]["fingerprint"]
            or original.features["label"].names != ["FAKE", "REAL"]):
        raise ValueError("Original test partition identity mismatch")
    images = np.empty((len(original), 32, 32, 3), dtype=np.uint8)
    labels = np.empty(len(original), dtype=np.int64)
    clusters, first_indices, cluster_ids, hashes = {}, [], [], []
    for i, row in enumerate(tqdm(original, desc="Inspect original test images")):
        pixels = np.asarray(row["image"])
        if row["image"].mode != "RGB" or pixels.shape != (32, 32, 3) or pixels.dtype != np.uint8:
            raise ValueError(f"Unexpected test image {i}")
        images[i], labels[i] = pixels, row["label"]
        digest = sha256(pixels.tobytes()).hexdigest()
        hashes.append(digest)
        if digest not in clusters:
            clusters[digest] = len(first_indices)
            first_indices.append(i)
        cluster_ids.append(clusters[digest])
    first_indices = np.asarray(first_indices, dtype=np.int64)
    cluster_ids = np.asarray(cluster_ids, dtype=np.int64)
    expected_counts = protocol["test_partition"]
    if np.bincount(labels, minlength=2).tolist() != [expected_counts["FAKE"], expected_counts["REAL"]]:
        raise ValueError("Unexpected test label distribution")
    if len(labels) - len(first_indices) != expected_counts["known_extra_exact_repeat_rows"]:
        raise ValueError("Unique-image count differs from prespecified expectation; inspect before interpretation")
    if not np.array_equal(labels, labels[first_indices][cluster_ids]):
        raise ValueError("Conflicting test labels for identical content")
    print(f"Test rows: {len(labels):,}; unique original images: {len(first_indices):,}; repeats: {len(labels)-len(first_indices)}", flush=True)
    predictions, degraded_hashes = {}, {}
    condition_names = [c["name"] for c in protocol["conditions"]]
    for condition in protocol["conditions"]:
        name = condition["name"]
        begin_time = time.perf_counter()
        collected = {model: [] for model in models}
        pixel_hash = sha256()
        with torch.inference_mode():
            for begin in range(0, len(images), batch_size):
                end = min(begin + batch_size, len(images))
                altered = np.stack([np.asarray(transforms.degrade(Image.fromarray(p), condition)) for p in images[begin:end]])
                if altered.shape != (end-begin, 32, 32, 3) or altered.dtype != np.uint8:
                    raise ValueError("Unexpected degraded shape/type")
                pixel_hash.update(altered.tobytes())
                values = predict_batch(altered)
                for model in models:
                    collected[model].append(values[model])
        degraded_hashes[name] = pixel_hash.hexdigest()
        for model in models:
            p = np.concatenate(collected[model]).astype(np.int8)
            if not np.array_equal(p, p[first_indices][cluster_ids]):
                raise ValueError("Identical test images yielded different predictions")
            predictions[f"{model}__{name}"] = p
            print(f"{name} — {model}: {(p == labels).mean():.2%} accuracy", flush=True)
        # Save intermediate predictions so post-processing never requires re-inference.
        np.savez_compressed(output / "paired_predictions.npz", original_test_indices=np.arange(len(labels)),
                            labels=labels, original_rgb_sha256=np.asarray(hashes), cluster_ids=cluster_ids,
                            unique_test_indices=first_indices, **predictions)
        save_json(output / "progress.json", {"status": "evaluating_test", "completed_condition": name,
            "conditions_completed": len(predictions) // 2, "conditions_total": len(protocol["conditions"])})
        print(f"Condition completed in {time.perf_counter()-begin_time:.1f}s", flush=True)
    rows, details = summarize(labels, predictions, protocol["conditions"], np.arange(len(labels)), "full_test")
    unique_rows, unique_details = summarize(labels, predictions, protocol["conditions"], first_indices, "unique_test")
    rows += unique_rows
    details.update(unique_details)
    write_csv(output / "metrics.csv", rows)
    save_json(output / "metrics.json", details)
    deltas = np.column_stack([(predictions[f"mobilenet__{name}"] == labels).astype(np.int8)
                              - (predictions[f"cnn__{name}"] == labels).astype(np.int8) for name in condition_names])
    print("Computing 20,000 paired cluster bootstrap replicates...", flush=True)
    save_json(output / "progress.json", {"status": "bootstrap", "conditions_completed": len(protocol["conditions"])})
    samples = clustered_accuracy_bootstrap(deltas, cluster_ids, first_indices,
        resamples=protocol["test_bootstrap"]["replicates"], seed=protocol["test_bootstrap"]["seed"])
    intervals = interval_rows(deltas, first_indices, samples, protocol["conditions"])
    write_csv(output / "accuracy_difference_intervals.csv", intervals)
    np.savez_compressed(output / "bootstrap_samples.npz", full_test_difference_pp=samples[0],
                        unique_test_difference_pp=samples[1], conditions=np.asarray(condition_names))
    for name, model in models.items():
        if checksum(Path(preflight_report["resolved_checkpoints"][name])) != protocol["checkpoints"][name]["sha256"]:
            raise ValueError("Checkpoint file changed")
        if any(not torch.equal(value.detach().cpu(), states[name][key]) for key, value in model.state_dict().items()):
            raise ValueError("Model state changed during evaluation")
    if checksum(DATA / "split_indices_clean.npz") != protocol["clean_indices_sha256"]:
        raise ValueError("Clean indices changed")
    if checksum(ROOT / "protocols/final_test_protocol.json") != preflight_report["protocol_sha256"]:
        raise ValueError("Protocol changed")
    plot_results(rows, intervals, protocol["conditions"], output)
    text = ("# Final held-out test evaluation\n\n"
        f"Executed {started.isoformat()} using the protocol finalized on {protocol['finalized_at']}. "
        f"Protocol SHA-256: `{preflight_report['protocol_sha256']}`.\n\n"
        "Both original locked checkpoints were evaluated without retraining, threshold adjustment, "
        "or setting changes. All 20,000 original test rows were retained.\n\n"
        "| Condition | CNN accuracy | MobileNet accuracy | CNN macro F1 | MobileNet macro F1 |\n"
        "| --- | ---: | ---: | ---: | ---: |\n")
    for name in condition_names:
        a, b = (details[f"full_test__{model}__{name}"] for model in ("cnn", "mobilenet"))
        text += f"| {name} | {a['accuracy']:.2%} | {b['accuracy']:.2%} | {a['macro_f1']:.4f} | {b['macro_f1']:.4f} |\n"
    text += ("\n## Paired accuracy differences\n\nPositive differences favor MobileNet. Pointwise intervals are 95%; "
             "adjusted intervals account for all seven primary comparisons via Bonferroni percentile bounds.\n\n"
             "| Condition | MobileNet minus CNN (pp) | 95% CI | Adjusted CI |\n| --- | ---: | --- | --- |\n")
    for r in intervals:
        if r["population"] == "full_test":
            text += f"| {r['condition']} | {r['difference_pp']:+.2f} | [{r['ci95_low_pp']:+.2f}, {r['ci95_high_pp']:+.2f}] | [{r['bonferroni_low_pp']:+.2f}, {r['bonferroni_high_pp']:+.2f}] |\n"
    text += ("\n## Class recall\n\n| Condition | Model | FAKE recall | REAL recall | Predicted REAL |\n"
             "| --- | --- | ---: | ---: | ---: |\n")
    for name in condition_names:
        for model in ("cnn", "mobilenet"):
            r = details[f"full_test__{model}__{name}"]
            text += f"| {name} | {model} | {r['fake_recall']:.2%} | {r['real_recall']:.2%} | {r['predicted_real_fraction']:.2%} |\n"
    differences = [abs(details[f"full_test__{m}__{c}"]["accuracy"] - details[f"unique_test__{m}__{c}"]["accuracy"]) * 100
                   for m in ("cnn", "mobilenet") for c in condition_names]
    text += (f"\n## Unique-image sensitivity\n\nThere are {len(first_indices):,} unique original images and 38 extra repeated rows. "
        "Sensitivity metrics retain the lowest original test index per RGB SHA-256 hash. "
        f"The largest full-vs-unique accuracy difference across both models and all conditions is {max(differences):.3f} percentage points. "
        "All sensitivity metrics and intervals are saved alongside primary results.\n\n"
        "Bootstrap: 20,000 shared draws, seed 42. Full-test replicates resample original-content hash clusters, "
        "retaining every member row with cluster multiplicity and using the resulting replicate row denominator. "
        "Unique-image replicates resample those unique originals. Group definitions precede degradation and are shared "
        "between both models and every condition. Percentile intervals are approximate sampling intervals conditional "
        "on these fitted models, not training-seed variability.\n\n"
        "`metrics.json` includes per-class metrics, confusion matrices and paired correctness transitions. "
        "`paired_predictions.npz` contains all test indices, labels, content hashes, cluster membership, unique-image "
        "indices and model predictions. `verification.json` records preservation and protocol checks.\n\n"
        "The pipelines differ in pretraining and preprocessing. Results are limited to this pinned CIFAKE mirror, "
        "single seed and fixed corruption grid. Near-duplicates and correspondence with the original Kaggle release "
        "remain unverified; no direct published-benchmark comparability or causal image-feature claim is made. "
        "Do not tune models or settings using these held-out results.\n")
    (output / "REPORT.md").write_text(text)
    save_json(output / "verification.json", {"protocol_preserved": True, "checkpoints_and_model_states_preserved": True,
        "clean_indices_preserved": True, "all_validation_reference_predictions_reproduced_before_test": True,
        "source_test_fingerprint_verified": True, "test_rows": len(labels), "unique_test_images": len(first_indices),
        "same_degraded_pixels_for_both_models": True, "degraded_pixels_sha256_by_condition": degraded_hashes,
        "test_evaluated": True, "models_retrained": False, "thresholds_tuned": False})
    save_json(output / "progress.json", {"status": "complete", "test_evaluated": True})
    save_json(RESULTS / "test/latest_run.json", {"run_directory": str(output)})
    print(text, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true", help="Execute the locked held-out experiment after preflight")
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    device = ("mps" if torch.backends.mps.is_available() else "cpu") if args.device == "auto" else args.device
    values = preflight(device)
    save_json(RESULTS / "test_preflight.json", values[1])
    print("Preflight passed: locked protocol, checkpoint hashes, split, versions, and inference code. No test images read.", flush=True)
    if args.evaluate:
        evaluate(*values)


if __name__ == "__main__":
    main()
