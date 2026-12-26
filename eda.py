"""Inspect ShapeSense data before splitting. Run with python eda.py."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

DATA = Path(__file__).resolve().parent / "data"
CLASSES = ["circle", "triangle", "square", "star", "hexagon"]


def main():
    with np.load(DATA / "shapes.npz", allow_pickle=False) as dataset:
        images = dataset["images"]
        labels = dataset["labels"]
        classes = dataset["classes"].tolist()

    print("Images:", images.shape, images.dtype)
    print("Labels:", labels.shape, labels.dtype)
    if images.shape != (15000, 28, 28) or images.dtype != np.uint8:
        raise ValueError("Expected 15,000 grayscale 28 x 28 images in uint8 format.")
    if classes != CLASSES or labels.shape != (len(images),) or labels.dtype.kind not in "iu":
        raise ValueError("Check class order and integer labels in download_data.py.")
    if labels.min() < 0 or labels.max() >= len(classes):
        raise ValueError("Labels must be between 0 and 4.")

    counts = np.bincount(labels, minlength=len(classes))
    for index, name in enumerate(classes):
        print(f"{index}  {name:10} {counts[index]}")

    # Each row now contains the 784 pixels of one drawing.
    rows = images.reshape(len(images), -1)
    blank = np.sum(rows.max(axis=1) == rows.min(axis=1))
    # Byte-for-byte matches are exact duplicates, even if their labels differ.
    seen = {}
    conflicts = set()
    for row, label in zip(rows, labels):
        key = row.tobytes()
        if seen.setdefault(key, label) != label:
            conflicts.add(key)
    duplicates = len(images) - len(seen)
    print("Pixel range:", images.min(), "to", images.max())
    print("Blank or uniform images:", blank)
    print("Extra copies of identical images:", duplicates)
    print("Distinct images with conflicting labels:", len(conflicts))

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    bars = ax.bar([name.title() for name in classes], counts, color="#157875", width=0.6)
    ax.bar_label(bars, padding=4)
    ax.set_ylim(0, counts.max() * 1.2)
    ax.set_ylabel("Number of drawings")
    ax.set_title("ShapeSense | Drawings per class", loc="left", weight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(DATA / "class_counts.png", dpi=160)
    plt.close(fig)
    if blank or duplicates or np.any(counts != 3000):
        print("Review flagged data before splitting. No images were changed.")
    else:
        print("Counts and quality checks passed. Inspect data/preview.png for label quality.")


if __name__ == "__main__":
    main()
