"""Stratify only original train; retain every original test row in order."""
import json
from hashlib import sha256
from common import DATA, RESULTS, SEED, SOURCE, load_source, load_splits, save_json
import numpy as np
from sklearn.model_selection import train_test_split


def main():
    dataset = load_source()
    labels = np.asarray(dataset["train"]["label"])
    train_idx, val_idx = train_test_split(np.arange(len(labels)), test_size=0.10,
                                          random_state=SEED, stratify=labels)
    test_idx = np.arange(len(dataset["test"]))
    counts = {}
    for name, values, expected in (("train", labels[train_idx], 45000),
                                   ("validation", labels[val_idx], 5000),
                                   ("test", np.asarray(dataset["test"]["label"]), 10000)):
        count = np.bincount(values, minlength=2)
        if count.tolist() != [expected, expected]:
            raise ValueError(f"Unexpected {name} balance: {count}")
        counts[name] = {"FAKE": int(count[0]), "REAL": int(count[1])}
        print(f"{name}: FAKE={count[0]}, REAL={count[1]}")
    path = DATA / "split_indices.npz"
    np.savez(path, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)
    save_json(RESULTS / "split_metadata.json", {
        "seed": SEED, "validation_fraction": 0.10, "counts": counts,
        "index_spaces": {"train_idx": "original train", "val_idx": "original train",
                         "test_idx": "original test"},
        "source": json.loads(SOURCE.read_text()),
        "indices_sha256": sha256(path.read_bytes()).hexdigest(),
    })
    load_splits(dataset)
    print("Saved:", path)


if __name__ == "__main__":
    main()
