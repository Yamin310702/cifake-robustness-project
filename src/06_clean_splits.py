"""Preserve original test; remove exact content leakage from train/validation."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json

from common import DATA, RESULTS, SOURCE, load_source, load_splits, save_json
import numpy as np
from tqdm import tqdm


def hash_partition(partition, name):
    hashes = []
    for index, row in enumerate(tqdm(partition, desc=f"Hash original {name}")):
        image = row["image"]
        if image.size != (32, 32) or image.mode != "RGB":
            raise ValueError(f"Unexpected image properties at {name}[{index}]")
        hashes.append(sha256(image.tobytes()).hexdigest())
    return hashes


def clean_partition(indices, hashes, test_hashes, training_hashes=None):
    """Retain the first occurrence in saved index order; exclusions are exclusive."""
    retained, removed, seen = [], [], set()
    for index in indices:
        index = int(index)
        digest = hashes[index]
        if digest in test_hashes:
            reason = "matches_original_test"
        elif training_hashes is not None and digest in training_hashes:
            reason = "matches_clean_training"
        elif digest in seen:
            reason = "repeat_within_partition"
        else:
            retained.append(index)
            seen.add(digest)
            continue
        removed.append({"original_train_index": index, "sha256": digest, "reason": reason})
    return np.asarray(retained, dtype=np.int64), removed


def main():
    dataset = load_source()
    original = load_splits(dataset)
    original_path = DATA / "split_indices.npz"
    original_checksum = sha256(original_path.read_bytes()).hexdigest()
    train_hashes = hash_partition(dataset["train"], "train")
    test_hashes = hash_partition(dataset["test"], "test")
    # Avoid silently choosing a class if identical pixels have conflicting labels.
    labels_by_hash = {}
    for name, hashes in (("train", train_hashes), ("test", test_hashes)):
        for digest, label in zip(hashes, dataset[name]["label"]):
            if digest in labels_by_hash and labels_by_hash[digest] != label:
                raise ValueError("Conflicting labels for identical pixels; manual review required")
            labels_by_hash[digest] = label

    train_idx, train_removed = clean_partition(original["train_idx"], train_hashes, set(test_hashes))
    kept_train_hashes = {train_hashes[int(i)] for i in train_idx}
    val_idx, val_removed = clean_partition(original["val_idx"], train_hashes, set(test_hashes),
                                          kept_train_hashes)
    cleaned = {"train_idx": train_idx, "val_idx": val_idx, "test_idx": original["test_idx"].copy()}
    groups = {"train": [train_hashes[int(i)] for i in train_idx],
              "validation": [train_hashes[int(i)] for i in val_idx],
              "test": [test_hashes[int(i)] for i in cleaned["test_idx"]]}
    overlaps = {f"{a} vs {b}": len(set(groups[a]) & set(groups[b]))
                for a, b in combinations(groups, 2)}
    if any(overlaps.values()):
        raise ValueError(f"Cleanup left cross-split duplicates: {overlaps}")
    for name, key in (("train", "train_idx"), ("validation", "val_idx")):
        if len(groups[name]) != len(set(groups[name])):
            raise ValueError(f"Cleanup left duplicates within {name}")
        if not set(cleaned[key]).issubset(set(original[key])):
            raise ValueError(f"Cleanup moved original rows into {name}")
    if not np.array_equal(cleaned["test_idx"], original["test_idx"]):
        raise ValueError("Original test rows or order changed")
    if sha256(original_path.read_bytes()).hexdigest() != original_checksum:
        raise ValueError("Original split archive changed")

    path = DATA / "split_indices_clean.npz"
    np.savez(path, **cleaned)
    with np.load(path, allow_pickle=False) as saved:
        if any(not np.array_equal(saved[key], value) for key, value in cleaned.items()):
            raise ValueError("Saved indices do not match verified indices")
    counts = {}
    for name, key, source_name in (("train", "train_idx", "train"),
                                   ("validation", "val_idx", "train"),
                                   ("test", "test_idx", "test")):
        labels = np.asarray(dataset[source_name]["label"])[cleaned[key]]
        balance = np.bincount(labels, minlength=2)
        counts[name] = {"before": len(original[key]), "after": len(cleaned[key]),
                        "removed": len(original[key]) - len(cleaned[key]),
                        "FAKE": int(balance[0]), "REAL": int(balance[1])}
        print(f"{name}: {counts[name]}")
    report = {
        "source": json.loads(SOURCE.read_text()),
        "original_indices_sha256": original_checksum,
        "clean_indices_sha256": sha256(path.read_bytes()).hexdigest(),
        "index_spaces": {"train_idx": "original train", "val_idx": "original train",
                         "test_idx": "original test"},
        "policy": ["Preserve every original test row in original order",
                   "Exclude train/validation content matching test",
                   "Training has priority over validation for shared content",
                   "Keep first occurrence in saved index order within train/validation"],
        "counts": counts,
        "removal_reasons": {"train": dict(Counter(r["reason"] for r in train_removed)),
                            "validation": dict(Counter(r["reason"] for r in val_removed))},
        "unique_hash_overlaps_between_splits": overlaps,
        "repeated_images_within_split": {name: len(rows) - len(set(rows)) for name, rows in groups.items()},
        "verified_images": len(train_hashes) + len(test_hashes),
        "limitations": ["Exact decoded pixel duplicates only; near-duplicates not checked",
                        "Original test retains repeated content; counts are not perfectly balanced after cleanup",
                        "Mirror correspondence with original release not independently verified"],
    }
    save_json(RESULTS / "cleanup_summary.json", report)
    save_json(RESULTS / "cleanup_removed_rows.json", {"train": train_removed, "validation": val_removed})
    print("Cross-split exact hash overlaps:", overlaps)
    print("Saved:", path)
    print("Original split archive preserved:", original_checksum)


if __name__ == "__main__":
    main()
