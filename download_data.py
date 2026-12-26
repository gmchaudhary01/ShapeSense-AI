"""Prepare ShapeSense data from Google Quick, Draw! (CC BY 4.0).
Source: https://github.com/googlecreativelab/quickdraw-dataset
Changes: sample, reshape, label and shuffle five categories.
"""
from pathlib import Path
from urllib.request import urlopen
import shutil

import numpy as np
from PIL import Image, ImageDraw

DATA = Path(__file__).resolve().parent / "data"
BASE_URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap"
CLASSES = ("circle", "triangle", "square", "star", "hexagon")
PER_CLASS = 3000
SEED = 42


def sample_class(name, rng):
    path = DATA / "raw" / f"{name}.npy"
    if not path.exists():
        print(f"Downloading {name} ...", flush=True)
        temp = path.with_suffix(".part")
        with urlopen(f"{BASE_URL}/{name}.npy", timeout=90) as response:
            with temp.open("wb") as output:
                shutil.copyfileobj(response, output)
        temp.replace(path)

    # Memory mapping lets us read just the rows we select.
    drawings = np.load(path, mmap_mode="r", allow_pickle=False)
    if drawings.shape[1:] != (784,) or drawings.dtype != np.uint8 or len(drawings) < PER_CLASS:
        raise ValueError(f"Unexpected data in {path}. Check the file before continuing.")
    rows = rng.choice(len(drawings), PER_CLASS, replace=False)
    return drawings[rows].reshape(PER_CLASS, 28, 28)


def save_preview(images, labels):
    sheet = Image.new("RGB", (780, 5 * 108), "white")
    pen = ImageDraw.Draw(sheet)
    for label, name in enumerate(CLASSES):
        y = label * 108
        pen.text((12, y + 42), f"{label}  {name}", fill="black")
        for col, index in enumerate(np.flatnonzero(labels == label)[:6]):
            tile = Image.fromarray(255 - images[index]).resize((96, 96))
            sheet.paste(tile, (120 + col * 108, y + 6))
    sheet.save(DATA / "preview.png")


def main():
    (DATA / "raw").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    samples = []
    for label, name in enumerate(CLASSES):
        samples.append(sample_class(name, rng))
        print(f"{label}  {name}: {len(samples[-1])} images")

    images = np.concatenate(samples)
    labels = np.repeat(np.arange(len(CLASSES), dtype=np.int64), PER_CLASS)
    # Shuffle both arrays in the same order to keep each label with its drawing.
    order = rng.permutation(len(labels))
    images, labels = images[order], labels[order]
    np.savez_compressed(DATA / "shapes.npz", images=images, labels=labels, classes=CLASSES)
    save_preview(images, labels)
    print("Images:", images.shape)
    print("Labels:", labels.shape)
    print("Saved shapes.npz and preview.png in", DATA)


if __name__ == "__main__":
    main()
