"""Load the cleaned CIFAKE training and validation images."""

import json
from hashlib import sha256

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from common import DATA, RESULTS, SOURCE


class CIFAKEImages(Dataset):
    def __init__(self, images, labels, indices):
        self.images = images
        self.labels = labels
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = int(self.indices[position])
        return self.images[index], self.labels[index]


def load_clean_training_data():
    from datasets import load_dataset

    # Make sure we are using the same dataset and cleaned split as Day 1.
    source = json.loads(SOURCE.read_text())
    cleanup = json.loads((RESULTS / "cleanup_summary.json").read_text())
    if cleanup["source"] != source:
        raise ValueError("Dataset source does not match the cleanup report")
    if any(cleanup["unique_hash_overlaps_between_splits"].values()):
        raise ValueError("The cleanup report still has duplicate images across splits")

    split_file = DATA / "split_indices_clean.npz"
    checksum = sha256(split_file.read_bytes()).hexdigest()
    if checksum != cleanup["clean_indices_sha256"]:
        raise ValueError("The cleaned split file has changed")

    with np.load(split_file, allow_pickle=False) as saved:
        train_idx = saved["train_idx"].copy()
        val_idx = saved["val_idx"].copy()
        test_idx = saved["test_idx"].copy()

    # These indices point to rows in the ORIGINAL train/test partitions.
    for name, indices in (("train", train_idx), ("validation", val_idx)):
        expected = cleanup["counts"][name]["after"]
        if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
                or len(indices) != expected or len(np.unique(indices)) != expected
                or np.any(indices < 0) or np.any(indices >= 100000)):
            raise ValueError(f"Invalid {name} indices")
    if len(np.intersect1d(train_idx, val_idx)) != 0:
        raise ValueError("Train and validation indices overlap")
    if not np.array_equal(test_idx, np.arange(source["splits"]["test"]["rows"])):
        raise ValueError("Original test indices have changed")

    # Load only the original training partition. We do not evaluate test here.
    original = load_dataset(source["repository"], revision=source["revision"], split="train")
    if (len(original) != source["splits"]["train"]["rows"]
            or original._fingerprint != source["splits"]["train"]["fingerprint"]
            or original.features["label"].names != ["FAKE", "REAL"]):
        raise ValueError("Loaded data does not match the saved dataset")

    selected_idx = np.concatenate([train_idx, val_idx])
    images = np.empty((len(selected_idx), 3, 32, 32), dtype=np.uint8)
    labels = np.empty(len(selected_idx), dtype=np.int64)

    for i, row in enumerate(tqdm(original.select(selected_idx.tolist()), desc="Loading images")):
        picture = row["image"]
        pixels = np.asarray(picture)
        if picture.mode != "RGB" or pixels.shape != (32, 32, 3) or pixels.dtype != np.uint8:
            raise ValueError(f"Unexpected image at index {selected_idx[i]}")
        images[i] = pixels.transpose(2, 0, 1)
        labels[i] = row["label"]

    n_train = len(train_idx)
    for name, part_labels in (("train", labels[:n_train]), ("validation", labels[n_train:])):
        counts = np.bincount(part_labels, minlength=2)
        expected = cleanup["counts"][name]
        if list(counts) != [expected["FAKE"], expected["REAL"]]:
            raise ValueError(f"Wrong class counts in {name}")

    # Store images as uint8 tensors to avoid unnecessary memory use.
    images = torch.from_numpy(images)
    labels = torch.from_numpy(labels)
    train_data = CIFAKEImages(images, labels, np.arange(n_train))
    val_data = CIFAKEImages(images, labels, np.arange(n_train, len(selected_idx)))
    information = {"source": source, "clean_indices_sha256": checksum, "counts": cleanup["counts"]}
    return train_data, val_data, information
