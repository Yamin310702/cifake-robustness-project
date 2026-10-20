"""Audit all pixels; retain row references and labels for duplicate review."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from common import RESULTS, load_source, load_splits, save_json
import numpy as np
from tqdm import tqdm


def main():
    dataset = load_source()
    splits = load_splits(dataset)
    validation = set(splits["val_idx"].tolist())
    by_hash = defaultdict(list)
    hashes = {name: [] for name in ("train", "validation", "test")}
    properties = Counter()
    for source_name in ("train", "test"):
        for idx, sample in enumerate(tqdm(dataset[source_name], desc=source_name)):
            image = sample["image"]
            array = np.asarray(image)
            if image.size != (32, 32) or image.mode != "RGB" or array.dtype != np.uint8:
                raise ValueError(f"Unexpected image properties at {source_name}[{idx}]")
            properties[f"{image.size} {image.mode} {array.dtype}"] += 1
            digest = sha256(image.convert("RGB").tobytes()).hexdigest()
            group = "test" if source_name == "test" else ("validation" if idx in validation else "train")
            hashes[group].append(digest)
            by_hash[digest].append({"original_split": source_name, "index": idx,
                                    "split": group, "label": sample["label"]})
    repeated = {name: len(values) - len(set(values)) for name, values in hashes.items()}
    overlaps = {f"{a} vs {b}": len(set(hashes[a]) & set(hashes[b]))
                for a, b in combinations(hashes, 2)}
    duplicates = [{"sha256": digest, "occurrences": rows,
                   "conflicting_labels": len({row["label"] for row in rows}) > 1}
                  for digest, rows in by_hash.items() if len(rows) > 1]
    report = {"images_checked": sum(map(len, hashes.values())),
              "properties": dict(properties), "repeated_images_within_split": repeated,
              "unique_hash_overlaps_between_splits": overlaps,
              "conflicting_label_groups": sum(row["conflicting_labels"] for row in duplicates),
              "cross_split_exact_duplicate_free": not any(overlaps.values()),
              "duplicate_groups": duplicates,
              "scope": "Exact decoded RGB pixels only; near-duplicates not checked. No rows removed."}
    save_json(RESULTS / "duplicate_report.json", report)
    print("Repeated images within split:", repeated)
    print("Unique hash overlaps between splits:", overlaps)
    print("Conflicting label groups:", report["conflicting_label_groups"])
    if any(overlaps.values()):
        print("REVIEW REQUIRED: exact content crosses split boundaries. Inspect duplicate_report.json before training.")
    print("Saved:", RESULTS / "duplicate_report.json")


if __name__ == "__main__":
    main()
