"""Train the ShapeSense baseline. Run from the project folder with python train.py."""
from copy import deepcopy
from pathlib import Path
import inspect
import os

import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import torch
from torch import nn

from dataset import make_loaders, SEED
from model import ShapeClassifier

ROOT = Path(__file__).resolve().parent
CLASSES = ["circle", "triangle", "square", "star", "hexagon"]


def train_epoch(model, loader, loss_fn, optimizer):
    model.train()
    total_loss, correct = 0.0, 0
    for images, labels in loader:
        optimizer.zero_grad()                 # Clear gradients from the previous batch.
        logits = model(images)                # Forward pass.
        loss = loss_fn(logits, labels)         # Compare scores with true labels.
        loss.backward()                       # Compute gradients.
        optimizer.step()                      # Update weights and biases.

        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
    size = len(loader.dataset)
    return total_loss / size, correct / size


def validate(model, loader, loss_fn):
    model.eval()                              # Disable dropout.
    total_loss, correct = 0.0, 0
    with torch.no_grad():                     # Skip gradient tracking.
        for images, labels in loader:
            logits = model(images)
            total_loss += loss_fn(logits, labels).item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
    size = len(loader.dataset)
    return total_loss / size, correct / size


def save_curves(history, best_epoch, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    epochs = range(1, len(history) + 1)
    for ax, metric in zip(axes, ["loss", "accuracy"]):
        for split, color in [("train", "#136c80"), ("val", "#c95528")]:
            values = [row[f"{split}_{metric}"] for row in history]
            ax.plot(epochs, values, label=split, color=color, marker=".")
        ax.axvline(best_epoch, color="gray", linestyle="--", label="Lowest validation loss")
        ax.set(xlabel="Epoch", ylabel=metric.capitalize())
        ax.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    os.chdir(ROOT)  # Keep the SQLite database in the project folder.
    torch.manual_seed(SEED)
    epochs, batch_size = 15, 32
    hidden_size, dropout, lr = 128, 0.2, 0.001
    train_loader, val_loader, _ = make_loaders(batch_size=batch_size)
    model = ShapeClassifier(hidden_size=hidden_size, dropout=dropout)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("ShapeSense-AI")
    with mlflow.start_run(run_name="baseline") as run:
        folder = ROOT / "mlruns" / "outputs" / run.info.run_id
        folder.mkdir(parents=True, exist_ok=True)
        print("Run ID:", run.info.run_id)
        mlflow.log_params(dict(epochs=epochs, batch_size=batch_size, hidden_size=hidden_size,
                               dropout=dropout, learning_rate=lr, optimizer="Adam", seed=SEED,
                               loss="CrossEntropyLoss", device="cpu", second_hidden=64))
        history = []
        best_loss = float("inf")
        best_weights = None
        for epoch in range(1, epochs + 1):
            train_loss, train_acc = train_epoch(model, train_loader, loss_fn, optimizer)
            val_loss, val_acc = validate(model, val_loader, loss_fn)
            metrics = dict(train_loss=train_loss, train_accuracy=train_acc,
                           val_loss=val_loss, val_accuracy=val_acc)
            history.append(metrics)
            mlflow.log_metrics(metrics, step=epoch)
            print(f"Epoch {epoch:02}/{epochs} | train loss {train_loss:.4f}, acc {train_acc:.2%} "
                  f"| val loss {val_loss:.4f}, acc {val_acc:.2%}", flush=True)
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                best_weights = deepcopy(model.state_dict())

        if best_weights is None:
            raise RuntimeError("No valid validation loss. Check the training output.")
        model.load_state_dict(best_weights)
        model.eval()
        print(f"Best epoch: {best_epoch} | validation loss: {best_loss:.4f}")
        mlflow.log_metrics({"best_epoch": best_epoch, "best_val_loss": best_loss,
                            "val_accuracy_at_best_loss": history[best_epoch-1]["val_accuracy"]})
        torch.save(best_weights, folder / "best_weights.pth")
        save_curves(history, best_epoch, folder / "curves.png")
        mlflow.log_artifacts(str(folder))
        mlflow.log_dict({"classes": CLASSES, "input": "float32 [batch,28,28], pixels / 255"},
                        "preprocessing.json")

        # The Sequential block is the complete forward pass, with no custom class dependency.
        sample, targets = next(iter(val_loader))
        sample = sample[:2]
        params = inspect.signature(mlflow.pytorch.log_model).parameters
        key = "name" if "name" in params else "artifact_path"
        info = mlflow.pytorch.log_model(model.layers, input_example=sample.numpy(),
                                        **{key: "shape_classifier"})
        print("Model URI:", info.model_uri)
        mlflow.log_text(info.model_uri, "model_uri.txt")
        restored = mlflow.pytorch.load_model(info.model_uri)
        with torch.no_grad():
            scores = restored(sample)
            torch.testing.assert_close(scores, model(sample))
            predicted = scores[0].argmax().item()
        print("Reload verified | first validation drawing:",
              CLASSES[predicted], "| true label:", CLASSES[targets[0].item()])
        print("Curves:", folder / "curves.png")


if __name__ == "__main__":
    main()
