"""Prepare reproducible ShapeSense splits and PyTorch batches."""
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

DATA = Path(__file__).resolve().parent / "data" / "shapes.npz"
SEED = 42


def split_indices(labels):
    # Reserve 30%, then divide it equally between validation and testing.
    indices = np.arange(len(labels))
    train, remaining = train_test_split(
        indices, test_size=0.30, stratify=labels, random_state=SEED
    )
    val, test = train_test_split(
        remaining, test_size=0.50, stratify=labels[remaining], random_state=SEED
    )
    return train, val, test


def make_loaders(batch_size=32):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    with np.load(DATA, allow_pickle=False) as data:
        images = data["images"]
        labels = data["labels"]

    train, val, test = split_indices(labels)
    # Keep the image dimensions until nn.Flatten() in the model.
    x = torch.from_numpy(images).float().div_(255.0)
    y = torch.from_numpy(labels).long()

    def make_dataset(indices):
        return TensorDataset(x[indices], y[indices])

    train_loader = DataLoader(
        make_dataset(train), batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(SEED)
    )
    val_loader = DataLoader(make_dataset(val), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(make_dataset(test), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    loaders = make_loaders()
    for name, loader in zip(["Train", "Validation", "Test"], loaders):
        images, labels = loader.dataset.tensors
        print(f"{name}: {len(labels)} images | per class: {labels.bincount().tolist()}")
    batch_x, batch_y = next(iter(loaders[0]))
    print("Batch images:", tuple(batch_x.shape), batch_x.dtype)
    print("Batch labels:", tuple(batch_y.shape), batch_y.dtype)
    print("First batch pixel range:", batch_x.min().item(), "to", batch_x.max().item())
