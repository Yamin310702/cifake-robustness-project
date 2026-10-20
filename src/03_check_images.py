"""Inspect a reproducible sample of 1,000 original training images."""
from collections import Counter
from common import RESULTS, SEED, load_source, save_json
import numpy as np


def main():
    train = load_source()["train"]
    indices = np.random.default_rng(SEED).choice(len(train), 1000, replace=False)
    sizes, modes, dtypes = Counter(), Counter(), Counter()
    for idx in indices:
        image = train[int(idx)]["image"]
        array = np.asarray(image)
        sizes[str(image.size)] += 1
        modes[image.mode] += 1
        dtypes[str(array.dtype)] += 1
        if array.shape != (32, 32, 3) or array.dtype != np.uint8 or image.mode != "RGB":
            raise ValueError(f"Unexpected image properties at train row {idx}")
    sample = np.asarray(train[int(indices[0])]["image"])
    report = {"sample_count": 1000, "seed": SEED, "sizes": dict(sizes),
              "modes": dict(modes), "dtypes": dict(dtypes),
              "first_sample_pixel_range": [int(sample.min()), int(sample.max())]}
    save_json(RESULTS / "image_inspection.json", report)
    print(report)


if __name__ == "__main__":
    main()
