"""ShapeSense final evaluation. Run beside tune.py after selecting a winner."""
from pathlib import Path
import json
import os
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parent
CLASSES = ["circle", "triangle", "square", "star", "hexagon"]


def report(y, guesses, loss, folder):
    rows = classification_report(y, guesses, labels=range(5), target_names=CLASSES,
                                 output_dict=True, zero_division=0)
    metrics = {"test_loss": float(loss), "test_accuracy": float(rows.pop("accuracy"))}
    for field in ("precision", "recall", "f1-score"):
        name = "f1" if field == "f1-score" else field
        metrics["test_macro_" + name] = float(rows["macro avg"][field])
    pd.DataFrame(rows).T.to_csv(folder / "classification_report.csv", index_label="class")
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(y, guesses, labels=range(5),
        display_labels=CLASSES, ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"ShapeSense | Test accuracy {metrics['test_accuracy']:.2%}", pad=14)
    fig.savefig(folder / "confusion_matrix.png", dpi=180)
    plt.close(fig)
    return metrics


def main():
    os.chdir(ROOT)
    selection = Path("mlruns/selected_model.json")
    if not selection.is_file():
        raise SystemExit("No mlruns/selected_model.json. Check the final output of tune.py in this folder.")
    if not Path("mlflow.db").is_file():
        raise SystemExit("Missing mlflow.db. Run this script in the original training folder.")
    winner = json.loads(selection.read_text(encoding="utf-8"))
    print("Selected run:", winner["run_name"], "| best epoch:", winner["best_epoch"])
    print("Validation loss:", winner["best_val_loss"])
    print("Parameters:", winner["params"])

    import mlflow
    import mlflow.pytorch
    import torch
    from dataset import make_loaders
    from model import ShapeClassifier

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    run_id = winner["run_id"]
    run = mlflow.get_run(run_id)
    if run.info.status != "FINISHED":
        raise SystemExit("Selected run is not finished. Check MLflow before testing.")

    def artifact(name):
        return Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=name))

    if artifact("model_uri.txt").read_text(encoding="utf-8").strip() != winner["model_uri"]:
        raise ValueError("Selected URI differs from the winning run's saved model URI.")
    config = {"hidden_size": int(run.data.params["hidden_size"]),
              "dropout": float(run.data.params["dropout"])}
    weights = artifact("best_weights.pth")
    model = ShapeClassifier(**config)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()

    # Use a two-image validation batch matching the MLflow export example.
    _, val_loader, test_loader = make_loaders(batch_size=128)
    sample, targets = next(iter(val_loader))
    logged = mlflow.pytorch.load_model(winner["model_uri"])
    with torch.no_grad():
        scores = logged(sample[:2])
        torch.testing.assert_close(scores, model(sample[:2]))
        print("MLflow prediction:", CLASSES[scores[0].argmax().item()],
              "| actual:", CLASSES[targets[0].item()])

    if len(test_loader.dataset) != 2250:
        raise ValueError("Unexpected test size. Check dataset.py and data/shapes.npz.")
    # Evaluate the matching checkpoint, keeping the smaller last batch.
    truth, predicted, loss_sum = [], [], 0.0
    loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images)
            loss_sum += loss_fn(logits, labels).item()
            truth.extend(labels.tolist())
            predicted.extend(logits.argmax(1).tolist())
    if np.bincount(truth).tolist() != [450] * 5:
        raise ValueError("Expected 450 examples per class. Check your test split.")

    results, models = Path("results"), Path("models")
    for folder in (results, models):
        folder.mkdir(exist_ok=True)
    metrics = report(truth, predicted, loss_sum / len(truth), results)
    print("Test images:", len(truth))
    for name, value in metrics.items():
        print(name, f"{value:.5f}" if name == "test_loss" else f"{value:.2%}")
    shutil.copyfile(artifact("curves.png"), results / "training_curves.png")
    shutil.copyfile(weights, models / "best_model.pth")
    shutil.copyfile(ROOT / "model.py", models / "model.py")
    (models / "class_names.json").write_text(json.dumps(CLASSES, indent=2), encoding="utf-8")
    (models / "config.json").write_text(json.dumps({
        "model_kwargs": config, "run_id": run_id, "input_shape": [28, 28],
        "input": "float32, light strokes on black background, pixel values divided by 255"
    }, indent=2), encoding="utf-8")
    # Record test metrics separately without modifying the finished training run.
    with mlflow.start_run(experiment_id=run.info.experiment_id, run_name="final_evaluation"):
        mlflow.log_params({"source_run_id": run_id, "model_uri": winner["model_uri"],
                           "test_size": len(truth), "best_epoch": winner["best_epoch"]})
        mlflow.log_metrics(metrics)
        for filename in ("metrics.json", "classification_report.csv", "confusion_matrix.png",
                         "training_curves.png"):
            mlflow.log_artifact(str(results / filename))
        mlflow.log_artifact(str(selection))
    print("Saved results/ and models/. MLflow run: final_evaluation")


if __name__ == "__main__":
    main()
