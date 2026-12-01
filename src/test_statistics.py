"""Statistics for the locked test protocol; no dataset or model access."""
import csv

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def summarize(labels, predictions, conditions, selected, population):
    rows, details = [], {}
    y = labels[selected]
    for model in ("cnn", "mobilenet"):
        original = predictions[f"{model}__original"][selected]
        original_accuracy = accuracy_score(y, original)
        original_report = classification_report(y, original, labels=[0, 1], target_names=["FAKE", "REAL"], output_dict=True, zero_division=0)
        for condition in conditions:
            name = condition["name"]
            p = predictions[f"{model}__{name}"][selected]
            report = classification_report(y, p, labels=[0, 1], target_names=["FAKE", "REAL"], output_dict=True, zero_division=0)
            accuracy, f1 = accuracy_score(y, p), report["macro avg"]["f1-score"]
            row = {"population": population, "model": model, "condition": name,
                   "family": condition["family"], "strength": condition["strength"],
                   "images": len(y), "accuracy": accuracy, "macro_f1": f1,
                   "fake_recall": report["FAKE"]["recall"], "real_recall": report["REAL"]["recall"],
                   "predicted_real_fraction": float(np.mean(p == 1)),
                   "accuracy_drop_pp": float(100 * (original_accuracy - accuracy)),
                   "macro_f1_drop_pp": float(100 * (original_report["macro avg"]["f1-score"] - f1)),
                   "correct_to_incorrect": int(np.sum((original == y) & (p != y))),
                   "incorrect_to_correct": int(np.sum((original != y) & (p == y)))}
            rows.append(row)
            details[f"{population}__{model}__{name}"] = {**row,
                "confusion_matrix": confusion_matrix(y, p, labels=[0, 1]).tolist(),
                "confusion_matrix_order": ["FAKE", "REAL"], "classification_report": report}
    return rows, details


def clustered_accuracy_bootstrap(deltas, cluster_ids, first_indices, resamples=20000, seed=42, batch=100):
    """Same cluster draw for both models, all conditions, full and unique tests.

    Full-test statistics preserve each cluster's original row multiplicity.
    Unique-test statistics give every original-image hash one observation.
    """
    deltas = np.asarray(deltas)
    groups = len(first_indices)
    if deltas.ndim != 2 or len(cluster_ids) != len(deltas) or not groups:
        raise ValueError("Invalid cluster bootstrap inputs")
    if (not np.array_equal(np.unique(cluster_ids), np.arange(groups))
            or not np.array_equal(cluster_ids[first_indices], np.arange(groups))):
        raise ValueError("Cluster IDs and first occurrences are inconsistent")
    sizes = np.bincount(cluster_ids, minlength=groups)
    sums = np.zeros((groups, deltas.shape[1]), dtype=np.int32)
    np.add.at(sums, cluster_ids, deltas)
    unique = deltas[first_indices]
    rng = np.random.default_rng(seed)
    full_samples = np.empty((resamples, deltas.shape[1]))
    unique_samples = np.empty_like(full_samples)
    for begin in range(0, resamples, batch):
        end = min(begin + batch, resamples)
        draw = rng.integers(0, groups, size=(end - begin, groups))
        denominators = sizes[draw].sum(axis=1)
        full_samples[begin:end] = 100 * sums[draw].sum(axis=1, dtype=np.int64) / denominators[:, None]
        unique_samples[begin:end] = 100 * unique[draw].mean(axis=1)
    return full_samples, unique_samples


def interval_rows(deltas, first_indices, samples, conditions):
    output = []
    for population, points, values in (
        ("full_test", deltas.mean(axis=0) * 100, samples[0]),
        ("unique_test", deltas[first_indices].mean(axis=0) * 100, samples[1]),
    ):
        for col, condition in enumerate(conditions):
            low, high = np.quantile(values[:, col], [.025, .975], method="linear")
            adjusted_low, adjusted_high = np.quantile(values[:, col],
                [.05 / (2 * len(conditions)), 1 - .05 / (2 * len(conditions))], method="linear")
            output.append({"population": population, "condition": condition["name"],
                "difference_pp": float(points[col]), "ci95_low_pp": float(low), "ci95_high_pp": float(high),
                "bonferroni_low_pp": float(adjusted_low), "bonferroni_high_pp": float(adjusted_high)})
    return output
