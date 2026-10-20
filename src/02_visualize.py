"""Save eight seeded examples per class without requiring a display."""
from common import FIGURES, SEED, load_source
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    train = load_source()["train"]
    labels = np.asarray(train["label"])
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(2, 8, figsize=(15, 4.5))
    for row, class_id in enumerate((1, 0)):
        selected = rng.choice(np.flatnonzero(labels == class_id), size=8, replace=False)
        for col, idx in enumerate(selected):
            axes[row, col].imshow(train[int(idx)]["image"], interpolation="nearest")
            axes[row, col].set_title(f"{train.features['label'].names[class_id]} · {idx}", fontsize=9)
            axes[row, col].axis("off")
    fig.suptitle("CIFAKE: REAL (top) and FAKE (bottom) · seed 42")
    fig.tight_layout()
    path = FIGURES / "cifake_samples.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print("Saved:", path)


if __name__ == "__main__":
    main()
