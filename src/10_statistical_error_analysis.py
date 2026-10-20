"""Paired validation bootstrap, class/error analysis, and locked test protocol."""
import argparse
import csv
from datetime import datetime
from hashlib import sha256
import importlib.metadata
import importlib.util
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from common import ROOT, RESULTS, DATA, SOURCE, SEED, save_json
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_bootstrap(differences, resamples=10000, seed=SEED, batch=100):
    """Resample complete image rows, shared across models and all conditions."""
    rng = np.random.default_rng(seed)
    n, conditions = differences.shape
    values = np.empty((resamples, conditions), dtype=np.float64)
    for begin in range(0, resamples, batch):
        end = min(resamples, begin + batch)
        indices = rng.integers(0, n, size=(end - begin, n))
        values[begin:end] = differences[indices].mean(axis=1) * 100
    return values


def figures(intervals, recall_rows, examples, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["condition"] for r in intervals]
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, row in enumerate(intervals):
        ax.plot([row["ci95_low_pp"], row["ci95_high_pp"]], [i, i], color="navy", linewidth=2)
        ax.scatter([row["difference_pp"]], [i], color="navy")
    ax.axvline(0, color="gray", linestyle="--")
    ax.set(yticks=range(len(names)), yticklabels=names,
           xlabel="Accuracy difference: MobileNet − CNN (percentage points)",
           title="Paired bootstrap 95% intervals — validation images")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "accuracy_difference_intervals.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for model, color in (("cnn", "tab:blue"), ("mobilenet", "tab:orange")):
        rows = [r for r in recall_rows if r["model"] == model]
        for ax, field, title in zip(axes, ("fake_recall", "real_recall", "predicted_real_fraction"),
                                    ("FAKE recall", "REAL recall", "Fraction predicted REAL")):
            ax.plot(range(len(rows)), [100 * r[field] for r in rows], marker="o", label=model, color=color)
            ax.set_xticks(range(len(rows)), [r["condition"] for r in rows], rotation=50, ha="right")
            ax.set(title=title, ylabel="Percent", ylim=(0, 103))
            ax.legend()
            ax.grid(alpha=0.2)
    axes[2].axhline(100 * recall_rows[0]["actual_real_fraction"], color="gray", linestyle="--", label="actual REAL share")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(output / "class_recall_and_prediction_bias.png", dpi=170)
    plt.close(fig)
    if examples:
        fig, axes = plt.subplots(len(examples), 2, figsize=(7, 2.2 * len(examples)), squeeze=False)
        for i, sample in enumerate(examples):
            for col, key in enumerate(("original_image", "degraded_image")):
                axes[i, col].imshow(sample[key], interpolation="nearest")
                axes[i, col].set_xticks([])
                axes[i, col].set_yticks([])
            label = "FAKE" if sample["true_label"] == 0 else "REAL"
            wrong = "REAL" if sample["degraded_prediction"] == 1 else "FAKE"
            axes[i, 0].set_title(f"{sample['model']} · train row {sample['original_train_index']}\nOriginal: {label} → {label}", fontsize=9)
            axes[i, 1].set_title(f"{sample['condition']}\nDegraded: {label} → {wrong}", fontsize=9)
        fig.suptitle("Seeded examples: correct on original, incorrect after degradation", y=1)
        fig.tight_layout()
        fig.savefig(output / "new_error_examples.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args()
    if args.resamples < 10000:
        parser.error("Use at least 10,000 bootstrap replicates")
    started = datetime.now(ZoneInfo("Asia/Seoul"))
    output = RESULTS / "analysis" / started.strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    run = Path(json.loads((RESULTS / "robustness/latest_run.json").read_text())["run_directory"])
    source_config = json.loads((run / "config.json").read_text())
    metrics = json.loads((run / "metrics.json").read_text())
    prediction_file = run / "paired_predictions.npz"
    prediction_checksum = sha256(prediction_file.read_bytes()).hexdigest()
    split_checksum = sha256((DATA / "split_indices_clean.npz").read_bytes()).hexdigest()
    if split_checksum != source_config["clean_indices_sha256"]:
        raise ValueError("Cleaned split changed")
    if json.loads(SOURCE.read_text()) != source_config["source"]:
        raise ValueError("Source identity changed")
    with np.load(prediction_file, allow_pickle=False) as saved:
        labels, indices = saved["labels"].copy(), saved["original_train_indices"].copy()
        predicted = {key: saved[key].copy() for key in saved.files if "__" in key}
    with np.load(DATA / "split_indices_clean.npz", allow_pickle=False) as split:
        if not np.array_equal(indices, split["val_idx"]):
            raise ValueError("Paired predictions do not match validation index order")
    if len(labels) != 9766 or not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Unexpected labels")
    for key, values in predicted.items():
        if values.shape != labels.shape or not np.isin(values, [0, 1]).all():
            raise ValueError(f"Invalid prediction array {key}")
        if (confusion_matrix(labels, values, labels=[0, 1]).tolist() != metrics[key]["confusion_matrix"]
                or abs(accuracy_score(labels, values) - metrics[key]["accuracy"]) > 1e-12
                or abs(f1_score(labels, values, average="macro") - metrics[key]["macro_f1"]) > 1e-12):
            raise ValueError(f"Saved metric mismatch: {key}")
    conditions = source_config["conditions"]
    names = [c["name"] for c in conditions]
    if set(predicted) != {f"{model}__{name}" for model in ("cnn", "mobilenet") for name in names}:
        raise ValueError("Unexpected model/condition arrays")
    for checkpoint in source_config["checkpoints"].values():
        if sha256(Path(checkpoint["path"]).read_bytes()).hexdigest() != checkpoint["sha256"]:
            raise ValueError("A checkpoint changed since robustness evaluation")
    config = {"started_at": started.isoformat(), "robustness_run": str(run),
              "paired_predictions_sha256": prediction_checksum, "clean_indices_sha256": split_checksum,
              "bootstrap": {"replicates": args.resamples, "seed": SEED, "method": "paired ordinary image-row percentile bootstrap",
                "resampling": "with replacement, n=9766; same sampled rows for both models and all conditions",
                "difference_direction": "MobileNet accuracy minus CNN accuracy, in percentage points",
                "pointwise_confidence_level": 0.95, "quantile_method": "numpy linear",
                "multiplicity": "Also report Bonferroni percentile intervals with alpha=0.05/7 per comparison; approximate familywise coverage"},
              "scope": "Fixed fitted models; sample uncertainty only, not training-seed or model-selection uncertainty",
              "test_evaluated": False, "models_retrained": False,
              "versions": {p: importlib.metadata.version(p) for p in ("numpy", "scikit-learn", "Pillow", "datasets")}}
    save_json(output / "config.json", config)
    (output / "10_statistical_error_analysis.py").write_bytes((ROOT / "src/10_statistical_error_analysis.py").read_bytes())
    differences = np.column_stack([(predicted[f"mobilenet__{name}"] == labels).astype(np.int8)
                                  - (predicted[f"cnn__{name}"] == labels).astype(np.int8) for name in names])
    print("Computing paired bootstrap:", args.resamples, "replicates across", len(names), "conditions", flush=True)
    samples = paired_bootstrap(differences, args.resamples)
    np.savez_compressed(output / "bootstrap_samples.npz", accuracy_difference_pp=samples, conditions=np.asarray(names))
    intervals = []
    for col, name in enumerate(names):
        low, high = np.quantile(samples[:, col], [0.025, 0.975], method="linear")
        adjusted_low, adjusted_high = np.quantile(samples[:, col], [0.05 / (2 * len(names)), 1 - 0.05 / (2 * len(names))], method="linear")
        row = {"condition": name, "difference_pp": float(differences[:, col].mean() * 100),
               "ci95_low_pp": float(low), "ci95_high_pp": float(high),
               "bonferroni_low_pp": float(adjusted_low), "bonferroni_high_pp": float(adjusted_high),
               "cnn_accuracy": metrics[f"cnn__{name}"]["accuracy"],
               "mobilenet_accuracy": metrics[f"mobilenet__{name}"]["accuracy"],
               "cnn_only_correct": int(np.sum(differences[:, col] == -1)),
               "mobilenet_only_correct": int(np.sum(differences[:, col] == 1))}
        intervals.append(row)
        print(f"{name}: MobileNet − CNN = {row['difference_pp']:+.2f} pp, 95% CI [{low:+.2f}, {high:+.2f}]", flush=True)
    write_csv(output / "accuracy_difference_intervals.csv", intervals)
    recalls, transitions, changed_rows, profiles, overlaps = [], [], [], [], []
    new_errors = {}
    for model in ("cnn", "mobilenet"):
        original = predicted[f"{model}__original"]
        for condition in conditions:
            name = condition["name"]
            values = predicted[f"{model}__{name}"]
            fake_recall = float(np.mean(values[labels == 0] == 0))
            real_recall = float(np.mean(values[labels == 1] == 1))
            recalls.append({"model": model, "condition": name, "fake_recall": fake_recall,
                            "real_recall": real_recall, "balanced_accuracy": (fake_recall + real_recall) / 2,
                            "predicted_real_fraction": float(np.mean(values == 1)),
                            "predicted_fake_fraction": float(np.mean(values == 0)),
                            "actual_real_fraction": float(np.mean(labels == 1)),
                            "fake_support": int(np.sum(labels == 0)), "real_support": int(np.sum(labels == 1))})
            new = (original == labels) & (values != labels)
            recovered = (original != labels) & (values == labels)
            new_errors[f"{model}__{name}"] = new
            for class_id, class_name in ((None, "ALL"), (0, "FAKE"), (1, "REAL")):
                select = np.ones(len(labels), dtype=bool) if class_id is None else labels == class_id
                correct_before = int(np.sum(select & (original == labels)))
                transitions.append({"model": model, "condition": name, "true_class": class_name,
                    "support": int(np.sum(select)), "correct_before": correct_before,
                    "correct_to_incorrect": int(np.sum(select & new)),
                    "incorrect_to_correct": int(np.sum(select & recovered)),
                    "remained_correct": int(np.sum(select & (original == labels) & (values == labels))),
                    "remained_incorrect": int(np.sum(select & (original != labels) & (values != labels))),
                    "correct_to_incorrect_rate_among_original_correct": float(np.sum(select & new) / correct_before) if correct_before else None})
            for position in np.flatnonzero(values != original):
                changed_rows.append({"model": model, "condition": name,
                    "validation_position": int(position), "original_partition": "train",
                    "original_train_index": int(indices[position]), "true_label": int(labels[position]),
                    "original_prediction": int(original[position]), "degraded_prediction": int(values[position]),
                    "change": "correct_to_incorrect" if new[position] else "incorrect_to_correct"})
    for name in names[1:]:
        a, b = new_errors[f"cnn__{name}"], new_errors[f"mobilenet__{name}"]
        union = np.sum(a | b)
        overlaps.append({"condition": name, "both_models_newly_wrong": int(np.sum(a & b)),
                         "cnn_only_newly_wrong": int(np.sum(a & ~b)), "mobilenet_only_newly_wrong": int(np.sum(b & ~a)),
                         "new_error_set_jaccard": float(np.sum(a & b) / union) if union else 0.0})
    for position, index in enumerate(indices):
        row = {"validation_position": position, "original_partition": "train", "original_train_index": int(index), "true_label": int(labels[position])}
        for model in ("cnn", "mobilenet"):
            row[f"{model}_original_correct"] = int(predicted[f"{model}__original"][position] == labels[position])
            for family in ("jpeg", "blur"):
                row[f"{model}_{family}_new_error_conditions"] = sum(int(new_errors[f"{model}__{c['name']}"][position]) for c in conditions if c["family"] == family)
            row[f"{model}_degraded_error_conditions"] = sum(int(predicted[f"{model}__{name}"][position] != labels[position]) for name in names[1:])
        profiles.append(row)
    write_csv(output / "class_recall_and_prediction_bias.csv", recalls)
    write_csv(output / "correctness_transitions.csv", transitions)
    write_csv(output / "changed_predictions.csv", changed_rows)
    write_csv(output / "newly_incorrect_images.csv", [r for r in changed_rows if r["change"] == "correct_to_incorrect"])
    write_csv(output / "per_image_error_profiles.csv", profiles)
    write_csv(output / "shared_new_errors.csv", overlaps)
    # Seeded, class-balanced illustrations of newly wrong cases at strongest settings.
    rng = np.random.default_rng(SEED)
    examples = []
    for name in ("jpeg_q50", "blur_r1.5"):
        for model in ("cnn", "mobilenet"):
            for label in (0, 1):
                eligible = np.flatnonzero(new_errors[f"{model}__{name}"] & (labels == label))
                if len(eligible):
                    position = int(rng.choice(eligible))
                    examples.append({"model": model, "condition": name, "true_label": label,
                        "validation_position": position, "original_train_index": int(indices[position]),
                        "degraded_prediction": int(predicted[f"{model}__{name}"][position])})
    save_json(output / "illustrated_examples.json", examples)
    from datasets import load_dataset
    original = load_dataset(source_config["source"]["repository"], revision=source_config["source"]["revision"], split="train")
    if original._fingerprint != source_config["source"]["splits"]["train"]["fingerprint"]:
        raise ValueError("Image source fingerprint changed")
    spec = importlib.util.spec_from_file_location("robustness_transforms", run / "09_robustness_validation.py")
    transform_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transform_module)
    for example in examples:
        row = original[example["original_train_index"]]
        if row["label"] != example["true_label"]:
            raise ValueError("Illustration label mismatch")
        example["original_image"] = row["image"]
        condition = next(c for c in conditions if c["name"] == example["condition"])
        example["degraded_image"] = transform_module.degrade(row["image"], condition)
    figures(intervals, recalls, examples, output)
    # Freeze exact settings without reading, decoding, or evaluating test images.
    protocol = {"version": "1.0", "status": "finalized_before_test_evaluation", "finalized_at": started.isoformat(),
        "source": source_config["source"], "clean_indices_sha256": split_checksum,
        "checkpoints": source_config["checkpoints"], "labels": {"0": "FAKE", "1": "REAL"},
        "test_partition": {"primary": "all original 20,000 test rows, in original order",
            "images": 20000, "FAKE": 10000, "REAL": 10000, "known_extra_exact_repeat_rows": 38,
            "sensitivity": "Additionally report metrics on one row per decoded RGB SHA-256 hash, keeping lowest original test index; expected 19,962 unique images; flag any discrepancy",
            "no_test_access_during_this_analysis": True},
        "conditions": conditions, "jpeg": source_config["jpeg"], "blur": source_config["blur"],
        "order": source_config["degradation_order"], "preprocessing": {
            "cnn": source_config["cnn_preprocessing"], "mobilenet": source_config["mobilenet_preprocessing"]},
        "decision_rule": "two-logit argmax, no threshold tuning; eval and inference mode; no augmentation or retraining",
        "primary_estimands": "MobileNet minus CNN accuracy difference at each of seven fixed conditions; report all seven",
        "secondary_metrics": ["each model accuracy and macro F1", "FAKE and REAL recall", "confusion matrix",
                              "predicted class proportions", "drops relative to original", "paired correctness transitions"],
        "test_bootstrap": {"replicates": 20000, "seed": SEED, "confidence_level": 0.95,
            "method": "paired percentile bootstrap by original-image exact-content hash cluster",
            "rationale": "Original test has repeated content; resampling repeated rows independently would ignore clustering",
            "algorithm": "Group original test rows by decoded RGB SHA-256. Draw G cluster IDs with replacement per replicate. Include all member rows with cluster multiplicity; compute row-weighted metrics with the resulting replicate denominator. Same cluster draw for both models and all seven conditions. Groups are defined on original images, not degraded pixels.",
            "unique_test_sensitivity": "On the unique-image test, resample its unique images in pairs across models/conditions",
            "multiplicity": "Report pointwise 95% CIs and Bonferroni percentile intervals at individual confidence 1-0.05/7 for the seven primary comparisons; no unadjusted seven-comparison significance claim",
            "uncertainty_scope": "Test sampling uncertainty conditional on fitted models; not training-seed variability"},
        "integrity": "Verify source revision/fingerprints, clean indices, both checkpoint hashes, label order, preprocessing and codec versions before test; verify checkpoints and model state unchanged afterward",
        "codec_versions": {"Pillow": source_config["versions"]["Pillow"], "jpeg_codec": source_config["jpeg_codec"]},
        "execution": {"batch_size": source_config["batch_size"], "preferred_device": source_config["device"],
                      "seed": SEED, "record_environment_and_source_snapshots": True},
        "reporting": "Save all paired per-row predictions, complete condition tables, confidence intervals, class metrics, and plots; do not report only favorable conditions",
        "no_post_test_tuning": "Do not change weights, thresholds, corruption levels, preprocessing, endpoints or stopping rules after test results. Any amendment must be separately versioned and declared before test access; follow-up analyses labeled exploratory.",
        "limitations": ["Validation selected checkpoints and informed protocol, so validation intervals are exploratory",
                        "Models differ in pretraining and preprocessing; comparison is between complete pipelines",
                        "Single training seed; no claim about training variability", "Near-duplicates not checked",
                        "Mirror correspondence with original release unverified; no direct published-benchmark comparability claim"]}
    save_json(output / "final_test_protocol.json", protocol)
    protocol_hash = sha256((output / "final_test_protocol.json").read_bytes()).hexdigest()
    (output / "final_test_protocol.sha256").write_text(protocol_hash + "  final_test_protocol.json\n")
    report = ("# Step 5 — validation statistical and error analysis\n\n"
              f"Same 9,766 validation images; {args.resamples:,} paired image bootstrap replicates, seed 42. "
              "Positive differences favor MobileNet. Intervals below are pointwise 95% percentile intervals.\n\n"
              "| Condition | MobileNet − CNN accuracy (pp) | 95% CI (pp) |\n| --- | ---: | --- |\n")
    for row in intervals:
        report += f"| {row['condition']} | {row['difference_pp']:+.2f} | [{row['ci95_low_pp']:+.2f}, {row['ci95_high_pp']:+.2f}] |\n"
    report += ("\nResampling selects an image row together with both model predictions for every condition. "
               "This preserves pairing and cross-condition dependence. `accuracy_difference_intervals.csv` also includes "
               "Bonferroni-adjusted interval bounds for seven comparisons. These bootstrap intervals are approximate; "
               "validation helped select checkpoints and protocol, so these results are exploratory and conditional on the fitted models. "
               "They do not capture training-seed uncertainty or remove model-selection bias.\n\n"
               "## Class recall and prediction proportions\n\n"
               "Recall means the fraction of actual images of that class classified correctly. "
               "A high predicted-REAL share is an output tendency on this dataset, not a general fairness claim.\n\n"
               "| Condition | Model | FAKE recall | REAL recall | Predicted REAL |\n| --- | --- | ---: | ---: | ---: |\n")
    for condition in names:
        for row in (r for r in recalls if r["condition"] == condition):
            report += f"| {condition} | {row['model']} | {row['fake_recall']:.2%} | {row['real_recall']:.2%} | {row['predicted_real_fraction']:.2%} |\n"
    report += ("\nActual REAL prevalence is 51.20% (5,000 of 9,766). At blur radius 1.0, both models "
               "strongly favor REAL predictions, losing FAKE recall while retaining high REAL recall. "
               "At radius 1.5 this tendency weakens but remains; MobileNet loses more REAL recall than CNN. "
               "This explains why relative overall accuracy and FAKE recall need not rank the models identically.\n\n"
               "## Which images become wrong?\n\n"
               "A newly wrong image was correct on the original and incorrect under that condition. "
               "Recovered errors are counted separately; newly wrong counts are not net accuracy loss. "
               "The same image can appear in several conditions, so counts should not be summed as unique images.\n\n"
               "| Condition | Model | New FAKE errors | New REAL errors | All newly wrong | Recovered errors |\n| --- | --- | ---: | ---: | ---: | ---: |\n")
    for name in names[1:]:
        for model in ("cnn", "mobilenet"):
            lookup = {r["true_class"]: r for r in transitions if r["model"] == model and r["condition"] == name}
            report += f"| {name} | {model} | {lookup['FAKE']['correct_to_incorrect']} | {lookup['REAL']['correct_to_incorrect']} | {lookup['ALL']['correct_to_incorrect']} | {lookup['ALL']['incorrect_to_correct']} |\n"
    report += ("\n`newly_incorrect_images.csv` lists every affected original training-partition row index, "
               "true class, clean prediction, degraded prediction, model and condition. `changed_predictions.csv` also "
               "includes recoveries. `per_image_error_profiles.csv` records how many settings break each image, "
               "and `shared_new_errors.csv` compares model overlap. Seeded illustrations sample one newly wrong "
               "case per class/model at JPEG 50 and blur 1.5; they are examples, not evidence of causal visual features.\n\n"
               "## Finalized held-out test protocol\n\n"
               "`final_test_protocol.json` fixes both checkpoint hashes, source/split identity, all seven conditions, "
               "preprocessing, argmax decision rule, metrics, and no-retraining/no-tuning policy. "
               "The primary test uses all original 20,000 rows; unique-image metrics are a prespecified sensitivity analysis. "
               "Because the original test has 38 repeated rows, test confidence intervals will resample original-image "
               "hash clusters in pairs, with 20,000 bootstrap replicates and seven-comparison adjusted intervals. "
               "This differs from the validation row bootstrap because cleaned validation has no exact repeats.\n\n"
               f"Protocol SHA-256: `{protocol_hash}`.\n\n"
               "No test images were read or evaluated. No model was trained or altered. "
               "Provenance, near-duplicates, and single-seed limitations must accompany final results.\n\n"
               "Method references: [SciPy paired bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html), "
               "[scikit-learn recall](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.recall_score.html).\n")
    (output / "REPORT.md").write_text(report)
    protocol_md = ("# Final held-out test protocol — version 1.0\n\n"
        "Status: finalized before any held-out test evaluation.\n\n"
        "1. Use the two locked checkpoints and pinned dataset revision in the companion JSON. Verify their hashes.\n"
        "2. Evaluate all original 20,000 test rows in order. Do not retrain or tune thresholds.\n"
        "3. Evaluate original, JPEG qualities 90/70/50 (4:2:0), and Gaussian blur radii 0.5/1.0/1.5. "
        "Apply each independently at native 32×32 resolution before the saved model preprocessing.\n"
        "4. Report accuracy differences (MobileNet − CNN) for all seven conditions, plus accuracy, macro F1, "
        "FAKE/REAL recall, confusion matrices, class prediction shares and degradation drops.\n"
        "5. Use 20,000 paired bootstrap replicates (seed 42), resampling original-image exact-content hash clusters "
        "for the full test set to account for duplicates. Keep all rows from each selected cluster, with multiplicity; "
        "use the replicate's row total as denominator. Use the same draw for both models/all conditions.\n"
        "6. Report pointwise 95% percentile CIs and Bonferroni intervals across the seven primary accuracy comparisons.\n"
        "7. Also report a unique-original-image sensitivity analysis: keep the lowest test index per RGB SHA-256 hash. "
        "Expect 19,962 unique images; flag discrepancies. Resample unique images in pairs for its CIs.\n"
        "8. Verify models, split, and checkpoint files unchanged; save predictions, source snapshots, codec/software versions, tables and plots.\n"
        "9. Do not revise settings after observing test performance. Declare any later analysis exploratory.\n\n"
        "Complete executable specifications and exact identities are in `final_test_protocol.json`. "
        "This protocol was informed by validation data. It does not claim mirror equivalence with the original release, "
        "near-duplicate independence, or reproducibility across training seeds.\n\n"
        f"JSON SHA-256: `{protocol_hash}`.\n")
    (output / "FINAL_TEST_PROTOCOL.md").write_text(protocol_md)
    if sha256(prediction_file.read_bytes()).hexdigest() != prediction_checksum:
        raise ValueError("Input prediction archive changed")
    for checkpoint in source_config["checkpoints"].values():
        if sha256(Path(checkpoint["path"]).read_bytes()).hexdigest() != checkpoint["sha256"]:
            raise ValueError("Checkpoint changed during analysis")
    save_json(output / "verification.json", {"input_metrics_recomputed": True,
        "validation_index_order_verified": True, "paired_predictions_unchanged": True,
        "checkpoints_unchanged": True, "test_evaluated": False, "models_retrained": False,
        "protocol_sha256": protocol_hash})
    save_json(RESULTS / "analysis/latest_run.json", {"run_directory": str(output)})
    print("Saved analysis:", output, flush=True)


if __name__ == "__main__":
    main()
