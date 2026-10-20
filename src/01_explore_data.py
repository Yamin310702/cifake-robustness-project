"""Download pinned CIFAKE source and verify labels and class balance."""
from collections import Counter
from common import RESULTS, load_source, save_json


def main():
    dataset = load_source()
    print(dataset)
    report = {}
    for name in ("train", "test"):
        split = dataset[name]
        counts = Counter(split["label"])
        report[name] = {"total": len(split), "FAKE": counts[0], "REAL": counts[1]}
        print(f"{name}: {report[name]}")
    sample = dataset["train"][0]
    print("Classes:", dataset["train"].features["label"].names)
    print("First sample:", sample["label"], sample["image"].size, sample["image"].mode)
    save_json(RESULTS / "class_balance.json", report)


if __name__ == "__main__":
    main()
