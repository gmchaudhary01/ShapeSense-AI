"""ShapeSense AI | Run python model.py to inspect one training batch."""

import torch
from torch import nn


class ShapeClassifier(nn.Module):
    """Classify circle, triangle, square, star and hexagon drawings."""

    def __init__(self, hidden_size=128, dropout=0.2):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(start_dim=1),  # Keep the batch dimension.
            nn.Linear(28 * 28, hidden_size),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, 5),  # Raw class scores for CrossEntropyLoss.
        )

    def forward(self, images):
        return self.layers(images)


def inspect_batch():
    from dataset import make_loaders

    train_loader, _, _ = make_loaders(batch_size=32)
    images, labels = next(iter(train_loader))
    model = ShapeClassifier()
    model.eval()  # Disable dropout for a repeatable trace.
    print("Input images:", tuple(images.shape))
    print("Labels:", tuple(labels.shape))

    with torch.no_grad():
        x = images
        for index, layer in enumerate(model.layers, start=1):
            x = layer(x)
            print(f"{index}. {layer.__class__.__name__:8} -> {tuple(x.shape)}")

        # Confirm the trace matches the normal forward pass.
        logits = model(images)
        torch.testing.assert_close(x, logits)
        assert logits.shape == (len(labels), 5)
        assert labels.dtype == torch.long
        loss = nn.CrossEntropyLoss()(logits, labels)
        assert torch.isfinite(loss).item(), "Loss is not finite."

    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total:,}")
    print(f"Initial batch loss: {loss.item():.4f}")
    print("Forward pass verified. The model has not been trained yet.")


if __name__ == "__main__":
    inspect_batch()
