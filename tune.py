"""ShapeSense: compare 15 Optuna trials with the existing MLflow baseline."""
from copy import deepcopy
from pathlib import Path
import json
import math
import os

import mlflow
import mlflow.pytorch
import optuna
import torch
from torch import nn

from dataset import make_loaders, SEED
from model import ShapeClassifier
from train import train_epoch, validate, save_curves, CLASSES

ROOT = Path(__file__).resolve().parent
TRIALS, EPOCHS = 15, 15


def objective(trial):
    # Change only the four settings below. Keep the data split and seed fixed.
    lr = trial.suggest_float("learning_rate", 0.0001, 0.005, log=True)
    batch = trial.suggest_categorical("batch_size", [32, 64, 128])
    hidden = trial.suggest_categorical("hidden_size", [64, 128, 256])
    dropout = trial.suggest_float("dropout", 0.1, 0.5, step=0.1)

    with mlflow.start_run(run_name=f"optuna_{trial.number:02d}") as run:
        trial.set_user_attr("run_id", run.info.run_id)
        mlflow.log_params({**trial.params, "epochs": EPOCHS, "seed": SEED,
                           "optimizer": "Adam", "loss": "CrossEntropyLoss",
                           "device": "cpu", "second_hidden": 64})
        print(f"Trial {trial.number}: {trial.params}", flush=True)
        torch.manual_seed(SEED)
        train_loader, val_loader, _ = make_loaders(batch_size=batch)
        model = ShapeClassifier(hidden_size=hidden, dropout=dropout)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()
        best_loss = math.inf
        history = []

        for epoch in range(1, EPOCHS + 1):
            train_loss, train_acc = train_epoch(model, train_loader, loss_fn, optimizer)
            val_loss, val_acc = validate(model, val_loader, loss_fn)
            if not math.isfinite(val_loss):
                raise ValueError("Validation loss is not finite.")
            metrics = dict(train_loss=train_loss, train_accuracy=train_acc,
                           val_loss=val_loss, val_accuracy=val_acc)
            mlflow.log_metrics(metrics, step=epoch)
            history.append(metrics)
            if val_loss < best_loss:
                best_loss, best_epoch, best_acc = val_loss, epoch, val_acc
                weights = deepcopy(model.state_dict())
            if epoch % 5 == 0:
                print(f"  Epoch {epoch}: val loss {val_loss:.5f}, accuracy {val_acc:.2%}", flush=True)

        model.load_state_dict(weights)
        model.eval()
        mlflow.log_metrics(dict(best_epoch=best_epoch, best_val_loss=best_loss,
                                val_accuracy_at_best_loss=best_acc))
        folder = ROOT / "mlruns" / "outputs" / run.info.run_id
        folder.mkdir(parents=True, exist_ok=True)
        save_curves(history, best_epoch, folder / "curves.png")
        torch.save(weights, folder / "best_weights.pth")
        mlflow.log_artifacts(str(folder))
        mlflow.log_dict({"classes": CLASSES, "input": "float32 [batch,28,28], pixels / 255"},
                        "preprocessing.json")

        sample = next(iter(val_loader))[0][:2]
        info = mlflow.pytorch.log_model(model.layers, name="shape_classifier",
                                        input_example=sample.numpy())
        mlflow.log_text(info.model_uri, "model_uri.txt")
        restored = mlflow.pytorch.load_model(info.model_uri)
        with torch.no_grad():
            torch.testing.assert_close(restored(sample), model(sample))
        return best_loss


def main():
    os.chdir(ROOT)
    if not Path("mlflow.db").is_file():
        raise FileNotFoundError("Place tune.py beside train.py and the baseline mlflow.db.")
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    experiment = mlflow.set_experiment("ShapeSense-AI")
    baselines = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="tags.mlflow.runName = 'baseline' AND attributes.status = 'FINISHED'",
        output_format="list", order_by=["metrics.best_val_loss ASC"])
    if not baselines:
        raise RuntimeError("No completed baseline found. Check the MLflow database.")
    baseline = baselines[0]
    print("Baseline validation loss:", baseline.data.metrics["best_val_loss"])

    # Keep the study under mlruns, which is already excluded from Git.
    Path("mlruns").mkdir(exist_ok=True)
    study = optuna.create_study(
        study_name="shapes_" + baseline.info.run_id,
        storage="sqlite:///mlruns/optuna.db", load_if_exists=True,
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    print(f"Completed trials: {done}/{TRIALS}")
    if done < TRIALS:
        study.optimize(objective, n_trials=TRIALS - done)

    best = study.best_trial
    tuned = mlflow.get_run(best.user_attrs["run_id"])
    winner = min([baseline, tuned], key=lambda r: r.data.metrics["best_val_loss"])
    uri_file = mlflow.artifacts.download_artifacts(run_id=winner.info.run_id,
                                                   artifact_path="model_uri.txt")
    result = dict(run_id=winner.info.run_id, run_name=winner.data.tags["mlflow.runName"],
                  model_uri=Path(uri_file).read_text(encoding="utf-8").strip(),
                  params=winner.data.params, best_epoch=int(winner.data.metrics["best_epoch"]),
                  best_val_loss=winner.data.metrics["best_val_loss"],
                  val_accuracy_at_best_loss=winner.data.metrics["val_accuracy_at_best_loss"])
    output = Path("mlruns") / "selected_model.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Best Optuna trial: {best.number} | loss {best.value:.6f}")
    print("Best Optuna settings:", best.params)
    print("Overall winner:", result["run_name"], "| epoch:", result["best_epoch"])
    print(f"Validation loss: {result['best_val_loss']:.6f}")
    print(f"Validation accuracy: {result['val_accuracy_at_best_loss']:.2%}")
    print("Model URI:", result["model_uri"])
    print("Selection saved to", output)


if __name__ == "__main__":
    main()
