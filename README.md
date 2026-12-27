# ShapeSense AI

A PyTorch classifier for hand-drawn circles, triangles, squares, stars and hexagons.
The project covers model training, experiment tracking and Python inference. See it in action here: [ShapeSense AI](https://shapesense-ai.onrender.com)

## Held-out test results

The test set contains 2,250 drawings, 450 per class. Precision, recall and F1 give each class equal weight.

| Metric | Score |
|---|---:|
| Accuracy | 90.09% |
| Macro precision | 90.34% |
| Macro recall | 90.09% |
| Macro F1 | 90.03% |
| Cross-entropy loss | 0.28399 |

![Confusion matrix with true labels on rows and predictions on columns](results/confusion_matrix.png)

In the original project evaluation, the model classified 71 of 450 hexagons as circles.
The strongest class was star, with 432 of 450 recognized. Performance on a new drawing
canvas may differ with line thickness, margins and image preprocessing.

Run evaluate.py to generate the per-class CSV report and metrics JSON locally.

## Model selection

The experiment included a baseline and 15 completed Optuna trials. The checkpoint with the lowest
validation cross-entropy won. The test set did not determine the winner.

| Selected setting | Value |
|---|---|
| MLflow run | optuna_10 |
| Best epoch | 5 of 15 |
| Validation loss | 0.286152 |
| Accuracy at that epoch | 90.18% |
| Learning rate | 0.002919883 |
| Batch size | 32 |
| Hidden layers | 256, 64 |
| Dropout | 0.40 |
| Optimizer | Adam |

The network flattens 28 by 28 pixels into 784 features, applies two fully connected
hidden layers with ReLU and dropout after the first activation, then returns five logits.
Training uses cross-entropy. Validation disables dropout and gradient tracking.

The baseline reached its lowest validation loss of 0.2970 at epoch 4. Training loss
continued to fall while validation loss generally rose. Each run restored its best epoch.
Optuna searched learning rates from 0.0001 to 0.005 on a log scale, batch sizes of
32, 64 or 128, first-layer widths of 64, 128 or 256, and dropout from 0.1 to 0.5.

![Training and validation curves for the selected run](results/training_curves.png)

## Reproduce on Windows

The recorded environment used Python 3.14.6. Open PowerShell at the repository root.
The first download fetches all five category files. Training and tuning run locally on CPU.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_data.py
.\.venv\Scripts\python.exe eda.py
.\.venv\Scripts\python.exe dataset.py
.\.venv\Scripts\python.exe model.py
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe tune.py
.\.venv\Scripts\python.exe evaluate.py
```

The scripts sample 3,000 drawings per class with seed 42, normalize pixels to [0, 1]
and split by class into 10,500 training, 2,250 validation and 2,250 test images.
Training recreates the local checkpoints and tracking database. Results can vary by environment.

## Inspect experiments and make a prediction

```powershell
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db
```

Open [MLflow](http://127.0.0.1:5000) and select ShapeSense-AI. Sort training runs by
best_val_loss ascending. The final_evaluation run holds the test metrics and plots.
The winning training run holds the model URI, weights and preprocessing details.

After evaluation, open another terminal and supply one PNG drawing on a plain background.

```powershell
.\.venv\Scripts\python.exe models/predict.py drawing.png
```

The evaluation step exports the weights, configuration, class labels and model code into models/.
The model always picks one of five classes. Its softmax scores are uncalibrated.

## Dataset credit

[Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) by Google and
Quick, Draw! contributors, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
This project samples, labels, reshapes and normalizes five categories from the bitmap files.

