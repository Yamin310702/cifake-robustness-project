"""Shared paths, pinned source loading, and preparation validation."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
SOURCE = RESULTS / "dataset_source.json"
REPO = "dragonintelligence/CIFAKE-image-dataset"
SEED = 42
for path in (DATA, RESULTS, FIGURES, ROOT / "notebooks"):
    path.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def load_source():
    from datasets import load_dataset
    from huggingface_hub import HfApi

    if SOURCE.exists():
        source = json.loads(SOURCE.read_text())
        if source["repository"] != REPO:
            raise ValueError("Saved source belongs to a different repository")
    else:
        source = {"repository": REPO, "revision": HfApi().dataset_info(REPO).sha}
        save_json(SOURCE, source)
    dataset = load_dataset(REPO, revision=source["revision"])
    for name, count in (("train", 100000), ("test", 20000)):
        split = dataset[name]
        if len(split) != count:
            raise ValueError(f"Unexpected {name} count: {len(split)}")
        if split.features["label"].names != ["FAKE", "REAL"]:
            raise ValueError(f"Unexpected label mapping: {split.features['label']}")
        from collections import Counter
        if Counter(split["label"]) != {0: count // 2, 1: count // 2}:
            raise ValueError(f"Unexpected class balance in {name}")
    observed = {
        "repository": REPO, "revision": source["revision"],
        "labels": {"0": "FAKE", "1": "REAL"},
        "splits": {name: {"rows": len(dataset[name]),
                           "fingerprint": dataset[name]._fingerprint}
                   for name in ("train", "test")},
        "provenance_note": "Community mirror; correspondence with original Kaggle rows not independently verified.",
    }
    if "splits" in source and source["splits"] != observed["splits"]:
        raise ValueError("Dataset fingerprints changed; review before reusing saved indices")
    save_json(SOURCE, observed)
    return dataset


def load_splits(dataset):
    import numpy as np
    metadata = json.loads((RESULTS / "split_metadata.json").read_text())
    if metadata["source"] != json.loads(SOURCE.read_text()):
        raise ValueError("Split indices belong to a different dataset source")
    from hashlib import sha256
    path = DATA / "split_indices.npz"
    if sha256(path.read_bytes()).hexdigest() != metadata["indices_sha256"]:
        raise ValueError("Split archive checksum mismatch")
    with np.load(path, allow_pickle=False) as archive:
        splits = {key: archive[key].copy() for key in ("train_idx", "val_idx", "test_idx")}
    combined = np.concatenate([splits["train_idx"], splits["val_idx"]])
    if not np.array_equal(np.sort(combined), np.arange(len(dataset["train"]))):
        raise ValueError("Training and validation indices must partition original train")
    if not np.array_equal(splits["test_idx"], np.arange(len(dataset["test"]))):
        raise ValueError("Test partition must preserve all original test rows")
    if len(splits["train_idx"]) != 90000 or len(splits["val_idx"]) != 10000:
        raise ValueError("Unexpected split sizes")
    return splits
