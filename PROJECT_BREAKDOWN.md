# ShapeSense AI — Complete Codebase & Architecture Breakdown

## 1. Executive Summary & What Is Really Happening

**ShapeSense AI** is an end-to-end, reproducible PyTorch machine learning and MLOps pipeline that classifies 28×28 grayscale hand-drawn sketches into five geometric categories: **`circle`**, **`triangle`**, **`square`**, **`star`**, and **`hexagon`**.

Behind the scenes, the repository implements a disciplined, leak-free ML lifecycle across eight sequential scripts:

1. **Data Acquisition & Curation (`download_data.py`)**: Streams raw NumPy bitmap files from Google's *Quick, Draw!* dataset, memory-maps them to avoid high RAM usage, samples **3,000 drawings per class** (`15,000` total) with fixed seed `42`, shuffles drawings and integer labels together, compresses them into `data/shapes.npz`, and renders an inverted visual contact sheet (`data/preview.png`).
2. **Exploratory Data Validation (`eda.py`)**: Audits tensor shapes, data types, label bounds, class balance, blank/uniform images, byte-for-byte duplicate drawings, and cross-class label conflicts without mutating the dataset, and plots `data/class_counts.png`.
3. **Stratified Splitting & Batching (`dataset.py`)**: Splits the 15,000 drawings into **70% Train (`10,500`)**, **15% Validation (`2,250`)**, and **15% Held-out Test (`2,250`)** with exact class stratification (`2,100 / 450 / 450` per class), normalizes pixels from `uint8 [0, 255]` to `float32 [0.0, 1.0]`, and builds seeded PyTorch `DataLoader`s.
4. **Neural Network Definition (`model.py`)**: Defines `ShapeClassifier`, a 3-Linear-layer Multi-Layer Perceptron (`784 -> hidden_size -> 64 -> 5`) using `ReLU` activations and `Dropout` after the first hidden layer, returning raw unnormalized logits for `nn.CrossEntropyLoss`. Includes a standalone batch-tracing verifier.
5. **Baseline Training & MLflow Tracking (`train.py`)**: Trains a fixed baseline configuration (`hidden_size=128, dropout=0.2, lr=0.001, batch_size=32, epochs=15`) with Adam, logs all hyperparameters, per-epoch metrics, best-checkpoint weights (`deepcopy` at lowest validation loss), learning curves, preprocessing metadata, and a class-independent `nn.Sequential` MLflow PyTorch model into `sqlite:///mlflow.db` under experiment **`ShapeSense-AI`**.
6. **Resumable Optuna Hyperparameter Tuning (`tune.py`)**: Verifies a completed baseline exists in MLflow, runs **15 Bayesian TPE trials** (`optuna.samplers.TPESampler(seed=42)`) persisted in `sqlite:///mlruns/optuna.db`, logs each trial as its own MLflow run (`optuna_00` … `optuna_14`), compares the best Optuna trial fairly against the baseline strictly by **`best_val_loss`**, and writes the winning run's metadata to `mlruns/selected_model.json`.
7. **Leak-Free Held-Out Evaluation & Packaging (`evaluate.py`)**: Loads the winning model selected in `tune.py`, verifies cryptographic/numerical parity between the saved `.pth` state dict and the logged MLflow model artifact, evaluates **once** on the untouched 2,250-image test set, writes CSV/JSON/PNG evaluation reports to `results/`, logs a separate immutable `final_evaluation` run in MLflow, and exports a self-contained inference bundle into `models/`.
8. **Standalone Inference Engine (`models/predict.py`)**: Provides both a Python API and CLI that preprocesses arbitrary real-world images (handling EXIF rotation, alpha transparency, dark-on-light vs. light-on-dark polarity detection, noise thresholding, tight bounding-box cropping, and aspect-ratio-preserving 26×26 centering inside a 28×28 frame) and returns top class predictions with uncalibrated softmax percentages.

---

## 2. End-to-End Pipeline Architecture

```mermaid
flowchart TD
    QD["Google Quick, Draw! Cloud Storage<br/>(5 raw .npy bitmap files)"] -->|"download_data.py<br/>Atomic .part download + mmap sample (3,000/class, seed=42)"| NPZ["data/shapes.npz (15,000 x 28 x 28 uint8)<br/>+ data/preview.png"]
    NPZ -->|"eda.py<br/>Schema, blank, duplicate & conflict checks"| EDA["data/class_counts.png<br/>(Read-only quality gate)"]
    NPZ -->|"dataset.py<br/>Stratified 70/15/15 split + /255.0 float32"| LOADERS["PyTorch DataLoaders<br/>Train: 10,500 | Val: 2,250 | Test: 2,250"]
    LOADERS -->|"model.py"| ARCH["ShapeClassifier (nn.Sequential)<br/>Flatten -> Linear(784, H) -> ReLU -> Dropout(p) -> Linear(H, 64) -> ReLU -> Linear(64, 5)"]
    ARCH -->|"train.py<br/>15 epochs, H=128, p=0.2, lr=1e-3, bs=32"| BASE["MLflow Run: 'baseline'<br/>(sqlite:///mlflow.db)"]
    ARCH -->|"tune.py<br/>15 TPE trials (sqlite:///mlruns/optuna.db)"| OPT["MLflow Runs: 'optuna_00' .. 'optuna_14'<br/>Search: lr, batch_size, hidden_size, dropout"]
    BASE -->|"Compare lowest best_val_loss"| WIN["mlruns/selected_model.json<br/>(Winner: optuna_10, epoch 5, val_loss=0.286152)"]
    OPT -->|"Compare lowest best_val_loss"| WIN
    WIN -->|"evaluate.py<br/>Single pass on untouched Test Loader (2,250 imgs)"| EVAL["results/ (metrics.json, classification_report.csv, PNGs)<br/>+ MLflow Run: 'final_evaluation'"]
    EVAL -->|"Export standalone deployment bundle"| EXPORT["models/ (best_model.pth, config.json, class_names.json, model.py)"]
    EXPORT -->|"models/predict.py"| INF["CLI / Python Inference on User Sketches<br/>(Auto-polarity, bbox crop, 26px Lanczos center, Softmax)"]
```

---

## 3. Repository File Inventory

| File / Path | Lines | Tracked in Git | Role in Project |
|---|---:|:---:|---|
| `.gitignore` | 21 | Yes | Excludes virtualenvs, raw/processed data, MLflow/Optuna SQLite DBs, `.pth` weights, and generated export files while keeping code and summary PNGs. |
| `requirements.txt` | 8 | Yes | Exact pinned dependencies (`torch`, `numpy`, `Pillow`, `matplotlib`, `pandas`, `scikit-learn`, `mlflow`, `optuna`). |
| `README.md` | 99 | Yes | Project documentation, held-out test metrics, winning hyperparameter summary, and Windows reproduction commands. |
| `download_data.py` | 70 | Yes | Downloads 5 *Quick, Draw!* `.npy` files, samples 3,000 images/class, shuffles, writes `data/shapes.npz` and `data/preview.png`. |
| `eda.py` | 61 | Yes | Validates dataset dimensions/types, checks blanks, exact byte duplicates, and label conflicts, and renders `data/class_counts.png`. |
| `dataset.py` | 56 | Yes | Performs reproducible two-step stratified `70/15/15` index splitting, scales pixels to `[0, 1]`, and constructs PyTorch `DataLoader`s. |
| `model.py` | 57 | Yes | Defines `ShapeClassifier` (`nn.Module`) and runs a standalone layer-by-layer forward-pass and initial loss diagnostic. |
| `train.py` | 130 | Yes | Trains the 15-epoch baseline MLP, restores best validation epoch weights, logs metrics/artifacts/Sequential model to MLflow, and verifies reload. |
| `tune.py` | 128 | Yes | Executes 15 resumable Optuna TPE trials logged to MLflow, compares the best trial against `baseline`, and writes `mlruns/selected_model.json`. |
| `evaluate.py` | 121 | Yes | Verifies winning MLflow run & model parity, evaluates once on the 2,250-image test set, logs `final_evaluation`, and populates `results/` and `models/`. |
| `models/predict.py` | 80 | Yes | Standalone inference module & CLI with smart canvas preprocessing and built-in synthetic-circle smoke test. |
| `results/confusion_matrix.png` | Binary | Yes | Saved 5×5 confusion matrix on the 2,250 held-out test drawings (`90.09%` accuracy). |
| `results/training_curves.png` | Binary | Yes | Saved train vs. validation loss and accuracy curves for winning run `optuna_10` (best epoch = `5`). |

---

## 4. Detailed File-by-File & Line-by-Line Breakdown

### 4.1 `.gitignore` (Lines 1–21)

**Purpose:** Keeps the Git repository lightweight and prevents data leakage or machine-specific binary artifacts from polluting version control.

* **Environment & Editor (Lines 2–7):** Ignores `.venv/`, `__pycache__/`, `*.py[cod]`, `.env`, `.env.*`, and `.vscode/`.
* **Data & Experiment Stores (Lines 8–13):** Ignores `data/` (raw QuickDraw `.npy` downloads + `shapes.npz`), `mlruns/`, `mlartifacts/`, `mlflow.db*` (MLflow SQLite tracking database and WAL/journal files), and `optuna.db*`.
* **Weights & Packaging (Lines 14–20):** Ignores `dist/`, `*.pth`, `*.pt`, `*.zip`, and the dynamically exported deployment files inside `/models/` (`model.py`, `config.json`, `class_names.json`) as well as `/results/classification_report.csv` and `/results/metrics.json`.
* **Design Nuance:** Because `/results/*.png` and `/models/predict.py` are **not** ignored, the repository commits `results/confusion_matrix.png`, `results/training_curves.png`, and `models/predict.py` directly for documentation and immediate inspection.

---

### 4.2 `requirements.txt` (Lines 1–8)

**Purpose:** Locks exact package versions (recorded with Python 3.14.6) for deterministic environment recreation:

* `torch==2.16.0` — Neural network layers, autograd, tensors, `DataLoader`, serialization.
* `numpy==2.5.5` — Memory-mapped `.npy` reading, seeded `default_rng` sampling, compressed `.npz` storage.
* `Pillow==13.0.0` — Contact-sheet rendering (`download_data.py`) and user-sketch preprocessing (`models/predict.py`).
* `matplotlib==3.11.2` — EDA bar chart, training/validation learning curves, and confusion matrix rendering.
* `pandas==3.1.2` — Tabular formatting and CSV export of scikit-learn's per-class classification report.
* `scikit-learn==1.10.0` — Stratified `train_test_split`, `classification_report`, and `ConfusionMatrixDisplay`.
* `mlflow==3.19.0` — Experiment tracking (`sqlite:///mlflow.db`), parameter/metric logging, artifact storage, and `mlflow.pytorch` model packaging.
* `optuna==5.1.0` — Bayesian hyperparameter optimization (`TPESampler`) with SQLite study persistence.

---

### 4.3 `download_data.py` (Lines 1–70)

**Purpose:** Fetches the raw Google *Quick, Draw!* bitmap arrays for five shape classes, validates their binary format, samples an equal subset per class, shuffles them deterministically, saves `data/shapes.npz`, and creates a human-auditable image grid `data/preview.png`.

#### Constants & Configuration (Lines 12–16)
* `DATA = Path(__file__).resolve().parent / "data"` — Anchors output to `<repo_root>/data` regardless of current working directory.
* `BASE_URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap"` — Public GCS bucket hosting pre-rendered 28×28 grayscale *Quick, Draw!* NumPy arrays.
* `CLASSES = ("circle", "triangle", "square", "star", "hexagon")` — Canonical class tuple defining integer label IDs `0` through `4`.
* `PER_CLASS = 3000`, `SEED = 42` — 3,000 examples × 5 classes = 15,000 total examples.

#### `sample_class(name, rng)` (Lines 19–34)
* **Idempotent & Atomic Download (Lines 20–27):** Checks if `data/raw/{name}.npy` already exists. If not, streams `{BASE_URL}/{name}.npy` with a `90`-second timeout into a temporary `.part` file (`path.with_suffix(".part")`) via `shutil.copyfileobj`, then atomically renames it to `{name}.npy` via `temp.replace(path)`. If a network drop or Ctrl+C interrupts a download, no half-written `.npy` file is left behind to corrupt future runs.
* **Memory-Mapped Safe Loading (Line 30):** `np.load(path, mmap_mode="r", allow_pickle=False)` opens the large `.npy` file (~80–120 MB per class, containing >100,000 drawings) via OS virtual-memory mapping without reading the entire file into RAM, and disables pickle deserialization for security.
* **Integrity Check (Lines 31–32):** Verifies every row has shape `(784,)`, dtype `uint8`, and at least `3000` rows.
* **Uniform Sampling Without Replacement (Lines 33–34):** Draws `3,000` distinct row indices using the passed `Generator` (`rng.choice(len(drawings), PER_CLASS, replace=False)`) and reshapes `(3000, 784)` into 2D images `(3000, 28, 28)`.

#### `save_preview(images, labels)` (Lines 37–46)
* Creates a white RGB canvas of size `780 × 540` (`5 * 108` px tall).
* Iterates over each class `0..4`, writes `"{label}  {name}"` on the left margin, locates the first 6 indices matching that label (`np.flatnonzero(labels == label)[:6]`), **inverts** the grayscale values (`255 - images[index]`) so *Quick, Draw!*'s white-stroke-on-black bitmaps render as black-ink-on-white tiles, upscales each `28×28` bitmap to `96×96`, pastes them across 6 columns, and saves `data/preview.png`.

#### `main()` (Lines 49–66)
* Creates `data/raw/` and initializes a single PCG64 generator `rng = np.random.default_rng(42)`.
* Calls `sample_class(name, rng)` sequentially across all 5 classes (advancing `rng` deterministically from class to class), concatenates into `images` `(15000, 28, 28)`, and builds `labels` `(15000,)` via `np.repeat(np.arange(5, dtype=np.int64), 3000)`.
* Permutes both `images` and `labels` identically using `order = rng.permutation(len(labels))` so arrays aren't ordered in contiguous 3,000-sample class blocks, compresses them into `data/shapes.npz` (`images`, `labels`, `classes`), and generates `data/preview.png`.

---

### 4.4 `eda.py` (Lines 1–61)

**Purpose:** Acts as a read-only data quality gate on `data/shapes.npz` prior to splitting or training.

* **Dataset Loading & Contract Validation (Lines 11–23):**
  * Loads `data/shapes.npz` with `allow_pickle=False`.
  * Enforces exact invariants:
    1. `images.shape == (15000, 28, 28)` and `images.dtype == np.uint8`.
    2. `classes == ["circle", "triangle", "square", "star", "hexagon"]`, `labels.shape == (15000,)`, and `labels.dtype.kind in "iu"` (signed/unsigned integer).
    3. `0 <= labels.min()` and `labels.max() < 5`.
* **Class Balance & Pixel Anomaly Checks (Lines 25–43):**
  * Counts examples per class with `np.bincount(labels, minlength=5)`.
  * Flattens images to `rows` of shape `(15000, 784)`.
  * **Blank/Uniform Check (Line 30):** `np.sum(rows.max(axis=1) == rows.min(axis=1))` counts any image where every pixel has identical intensity (e.g., all `0` or all `255`).
  * **Exact Duplicate & Cross-Label Conflict Detection (Lines 32–38):** Converts each 784-pixel image into an immutable raw byte string (`key = row.tobytes()`) and stores the first-seen label in `seen = {}` via `seen.setdefault(key, label)`.
    * If the returned first-seen label differs from the current `label`, two identical 28×28 bitmaps exist under *different* shape labels and `key` is added to `conflicts`.
    * `duplicates = len(images) - len(seen)` counts total redundant identical copies across the dataset.
* **Visualization & Non-Mutating Report (Lines 45–57):**
  * Plots a clean teal (`#157875`) bar chart of class counts with top/right spines hidden and saves `data/class_counts.png` at `160` DPI.
  * Prints either a warning (`"Review flagged data before splitting. No images were changed."`) if any blank, duplicate, or count!=3000 is found, or `"Counts and quality checks passed."`

---

### 4.5 `dataset.py` (Lines 1–56)

**Purpose:** Guarantees identical train/validation/test splits across baseline training, all 15 Optuna trials, and final test evaluation, while converting NumPy arrays into normalized PyTorch `DataLoader` batches.

#### `split_indices(labels)` (Lines 11–20)
* Uses two chained stratified splits with `SEED = 42` on `indices = np.arange(len(labels))`:
  1. **70% / 30% Split:** `train_test_split(indices, test_size=0.30, stratify=labels, random_state=42)` produces `10,500` training indices (`2,100` per class) and `4,500` remaining indices (`900` per class).
  2. **15% / 15% Split:** `train_test_split(remaining, test_size=0.50, stratify=labels[remaining], random_state=42)` divides the remaining 30% equally into `2,250` validation indices (`450` per class) and `2,250` test indices (`450` per class).

#### `make_loaders(batch_size=32)` (Lines 23–45)
* Imports `torch`, `DataLoader`, and `TensorDataset` lazily inside the function.
* Loads `images` and `labels` from `data/shapes.npz` and computes `(train, val, test)` index arrays.
* **Normalization & Type Casting (Lines 32–33):**
  * `x = torch.from_numpy(images).float().div_(255.0)` converts `(15000, 28, 28)` `uint8` values `[0, 255]` into `float32` values `[0.0, 1.0]` in-place on the float tensor, deliberately retaining the 2D spatial shape `(28, 28)` until the model's `nn.Flatten` layer.
  * `y = torch.from_numpy(labels).long()` converts labels to `torch.int64` (`torch.long`), required by PyTorch's `nn.CrossEntropyLoss`.
* **DataLoaders (Lines 35–44):**
  * Wraps each split in a `TensorDataset(x[indices], y[indices])`.
  * `train_loader`: `shuffle=True` with an explicit seeded generator `torch.Generator().manual_seed(42)` so mini-batch ordering is deterministic across runs.
  * `val_loader` and `test_loader`: `shuffle=False` for deterministic evaluation order.

#### Script Entrypoint (`if __name__ == "__main__":`, Lines 48–56)
* Builds default `batch_size=32` loaders, prints total and per-class counts (`[2100, 2100, 2100, 2100, 2100]`, `[450]*5`, `[450]*5`), and inspects the first training batch's shape `(32, 28, 28)`, dtype `torch.float32`, label dtype `torch.int64`, and `[0.0, 1.0]` pixel range.

---

### 4.6 `model.py` (Lines 1–57)

**Purpose:** Defines the PyTorch neural network `ShapeClassifier` and provides a self-check (`python model.py`) that traces tensor dimensions through every layer on one real training batch.

#### `ShapeClassifier(nn.Module)` (Lines 7–23)
* Constructor signature: `__init__(self, hidden_size=128, dropout=0.2)`.
* Encapsulates the entire forward pass inside `self.layers = nn.Sequential(...)`:

| Step | Layer | Input Shape | Output Shape | Trainable Parameters (`H = hidden_size`) |
|---:|---|---|---|---:|
| 1 | `nn.Flatten(start_dim=1)` | `(B, 28, 28)` | `(B, 784)` | `0` |
| 2 | `nn.Linear(784, H)` | `(B, 784)` | `(B, H)` | `784 * H + H` |
| 3 | `nn.ReLU()` | `(B, H)` | `(B, H)` | `0` |
| 4 | `nn.Dropout(p=dropout)` | `(B, H)` | `(B, H)` | `0` |
| 5 | `nn.Linear(H, 64)` | `(B, H)` | `(B, 64)` | `H * 64 + 64` |
| 6 | `nn.ReLU()` | `(B, 64)` | `(B, 64)` | `0` |
| 7 | `nn.Linear(64, 5)` | `(B, 64)` | `(B, 5)` | `64 * 5 + 5 = 325` |

* **Total Parameter Counts Across Configurations:**
  * `hidden_size = 64`: `50,240 + 4,160 + 325` = **54,725** parameters
  * `hidden_size = 128` (Baseline): `100,480 + 8,256 + 325` = **109,061** parameters
  * `hidden_size = 256` (Winning Optuna Trial `optuna_10`): `200,960 + 16,448 + 325` = **217,733** parameters
* **Architectural Choices:**
  * **No `Softmax` in `forward()`:** Layer 7 outputs raw logits because `nn.CrossEntropyLoss` fuses `LogSoftmax` and `NLLLoss` internally for numerical stability. Softmax is only applied during user inference in `models/predict.py`.
  * **Why `self.layers` is a single `nn.Sequential`:** Both `train.py` and `tune.py` log `model.layers` (rather than `model`) via `mlflow.pytorch.log_model(model.layers, ...)`. Logging a pure built-in `torch.nn.Sequential` avoids pickling a custom local Python class (`model.ShapeClassifier`), making `mlflow.pytorch.load_model()` portable anywhere PyTorch is installed.

#### `inspect_batch()` (Lines 26–53)
* Loads one 32-image batch from `make_loaders(batch_size=32)`, instantiates `ShapeClassifier()`, and calls `model.eval()` so `Dropout` is deterministic when comparing two passes.
* Under `torch.no_grad()`, manually passes `x` sequentially through `model.layers`, printing each layer's class name and output tuple shape, then asserts `torch.testing.assert_close(x, model(images))`.
* Verifies output shape `(32, 5)`, `labels.dtype == torch.long`, and finite initial `CrossEntropyLoss` (~`1.61`, matching $-\ln(1/5) \approx 1.6094$ for uniform random 5-class predictions).

---

### 4.7 `train.py` (Lines 1–130)

**Purpose:** Trains the baseline `ShapeClassifier` for 15 epochs, tracks every parameter, per-epoch curve, best-epoch checkpoint, and serialized PyTorch model in MLflow (`sqlite:///mlflow.db`), and exports reusable helper functions (`train_epoch`, `validate`, `save_curves`, `CLASSES`) imported by `tune.py`.

#### `train_epoch(model, loader, loss_fn, optimizer)` (Lines 19–32)
* Calls `model.train()` so `nn.Dropout` randomly zeroes activations during training.
* Executes the standard 5-step optimization loop per mini-batch:
  1. `optimizer.zero_grad()`
  2. `logits = model(images)`
  3. `loss = loss_fn(logits, labels)`
  4. `loss.backward()`
  5. `optimizer.step()`
* **Exact Dataset-Weighted Aggregation (Lines 29–32):** Multiplies batch mean `loss.item()` by `len(labels)` before summing and dividing by `len(loader.dataset)`. Because `10,500` is not evenly divisible by `32` (`328 × 32 + 4 = 10,500`) or `128` (`82 × 128 + 4 = 10,500`), weighting by `len(labels)` prevents the 4-sample tail batch from being over-weighted by 8× or 32×.

#### `validate(model, loader, loss_fn)` (Lines 35–44)
* Calls `model.eval()` (disabling `Dropout`) and enters `with torch.no_grad():` (disabling autograd graph allocation), computing exact sample-weighted average loss and accuracy over `val_loader` (`2,250` images; notice `test_loader` returned by `make_loaders` is discarded with `_` on Line 65 so test data is never touched).

#### `save_curves(history, best_epoch, path)` (Lines 47–58)
* Renders a 2-panel `10×4` inch figure (`loss` on left, `accuracy` on right) across epochs `1..15`, plotting `train` (`#136c80` teal) vs. `val` (`#c95528` orange) and marking `best_epoch` with a vertical dashed gray line (`"Lowest validation loss"`).

#### `main()` (Lines 61–125)
1. **Determinism & Working Directory (Lines 62–69):** `os.chdir(ROOT)` ensures `sqlite:///mlflow.db` and `mlruns/` always live in the repo root. Seeds PyTorch (`torch.manual_seed(42)`), initializes baseline hyperparameters (`epochs=15, batch_size=32, hidden_size=128, dropout=0.2, lr=0.001`), `CrossEntropyLoss()`, and `Adam`.
2. **MLflow Setup & Parameter Logging (Lines 71–79):**
   * `mlflow.set_tracking_uri("sqlite:///mlflow.db")`
   * `mlflow.set_experiment("ShapeSense-AI")`
   * Starts run `run_name="baseline"`, creates staging folder `mlruns/outputs/<run_id>/`, and logs 10 parameters: `epochs`, `batch_size`, `hidden_size`, `dropout`, `learning_rate`, `optimizer="Adam"`, `seed=42`, `loss="CrossEntropyLoss"`, `device="cpu"`, `second_hidden=64`.
3. **Epoch Loop & In-Memory Best Checkpoint Selection (Lines 80–95):**
   * Logs `train_loss`, `train_accuracy`, `val_loss`, and `val_accuracy` at `step=epoch` in MLflow.
   * Whenever `val_loss < best_loss`, updates `best_loss`, `best_epoch`, and snapshots `best_weights = deepcopy(model.state_dict())`. (`deepcopy` is critical because `model.state_dict()` returns live tensor views into `model`'s parameters that mutate on subsequent `optimizer.step()` calls.)
4. **Best-Epoch Restoration & Artifact Logging (Lines 97–108):**
   * Loads `best_weights` back into `model`, sets `model.eval()`, and logs summary metrics `best_epoch`, `best_val_loss`, and `val_accuracy_at_best_loss`.
   * Saves `best_weights.pth` and `curves.png` locally into `mlruns/outputs/<run_id>/` and uploads them via `mlflow.log_artifacts(str(folder))`.
   * Logs `preprocessing.json` (`{"classes": CLASSES, "input": "float32 [batch,28,28], pixels / 255"}`) directly via `mlflow.log_dict`.
5. **Cross-Version MLflow Model Packaging & Round-Trip Verification (Lines 110–124):**
   * Takes a 2-image validation slice `sample = sample[:2]` (`(2, 28, 28)`).
   * Inspects `mlflow.pytorch.log_model` signature to dynamically choose `name="shape_classifier"` (MLflow 3.x) or `artifact_path="shape_classifier"` (MLflow 2.x).
   * Logs `model.layers` (`nn.Sequential`) with `input_example=sample.numpy()`, records `info.model_uri` into `model_uri.txt`, immediately reloads the model via `mlflow.pytorch.load_model(info.model_uri)`, and asserts `torch.testing.assert_close(restored(sample), model(sample))`.

---

### 4.8 `tune.py` (Lines 1–128)

**Purpose:** Performs Bayesian hyperparameter optimization across 15 Optuna trials, logs every trial as a full MLflow run with checkpoints and models, compares the best trial against the existing `baseline` run, and persists the winning run metadata to `mlruns/selected_model.json`.

#### Hyperparameter Search Space in `objective(trial)` (Lines 21–26)
Optuna tunes **4 hyperparameters** while holding data splits, random seed (`42`), second hidden width (`64`), optimizer (`Adam`), loss (`CrossEntropyLoss`), and epoch budget (`15`) fixed:

| Hyperparameter | Optuna Suggestion API | Search Range / Choices | Winning Value (`optuna_10`) |
|---|---|---|---|
| `learning_rate` | `suggest_float(..., log=True)` | `[0.0001, 0.005]` (log-uniform) | `0.002919883` |
| `batch_size` | `suggest_categorical(...)` | `[32, 64, 128]` | `32` |
| `hidden_size` | `suggest_categorical(...)` | `[64, 128, 256]` | `256` |
| `dropout` | `suggest_float(..., step=0.1)` | `{0.1, 0.2, 0.3, 0.4, 0.5}` | `0.4` |

#### Per-Trial Execution & MLflow Integration (Lines 28–76)
* Starts an MLflow run named `optuna_00` through `optuna_14` (`f"optuna_{trial.number:02d}"`).
* **Bidirectional Optuna ↔ MLflow Linking (Line 29):** Stores the MLflow `run_id` onto the Optuna trial via `trial.set_user_attr("run_id", run.info.run_id)` so Optuna's SQLite DB knows exactly which MLflow run corresponds to each trial.
* Resets `torch.manual_seed(42)` at the start of every trial so weight initialization and batch shuffling are consistent across trials.
* Trains 15 epochs using `train_epoch` and `validate` imported from `train.py`, guarding against diverging learning rates via `if not math.isfinite(val_loss): raise ValueError(...)`.
* Restores `deepcopy` weights from the trial's lowest-validation-loss epoch, logs `best_epoch`, `best_val_loss`, and `val_accuracy_at_best_loss`, saves `curves.png`, `best_weights.pth`, `preprocessing.json`, `shape_classifier` MLflow model (`name="shape_classifier"`), and `model_uri.txt`, verifies reload parity with `torch.testing.assert_close`, and returns `best_loss` for Optuna to minimize.

#### Study Persistence, Resume Logic & Winner Selection in `main()` (Lines 79–124)
1. **Baseline Prerequisite Check (Lines 81–92):** Requires `mlflow.db` to exist and queries `mlflow.search_runs` in experiment `"ShapeSense-AI"` with filter `"tags.mlflow.runName = 'baseline' AND attributes.status = 'FINISHED'"` ordered by `metrics.best_val_loss ASC`. Fails fast if no finished baseline exists.
2. **Crash-Resilient Resumable Optuna Study (Lines 95–103):**
   * Creates or reloads Optuna study `"shapes_" + baseline.info.run_id` stored in `sqlite:///mlruns/optuna.db` (`load_if_exists=True`, `direction="minimize"`, `TPESampler(seed=42)`).
   * Tying `study_name` to `baseline.info.run_id` ensures that if a brand-new baseline is trained, a clean Optuna study starts; conversely, if `tune.py` is interrupted mid-way (e.g., at trial 9/15), rerunning `python tune.py` counts `done = sum(t.state == COMPLETE)` and runs only the remaining `TRIALS - done` trials!
3. **Championship Comparison (`baseline` vs. `best_trial`, Lines 105–116):**
   * Retrieves the best Optuna trial's MLflow run via `mlflow.get_run(best.user_attrs["run_id"])`.
   * Selects `winner = min([baseline, tuned], key=lambda r: r.data.metrics["best_val_loss"])`. If none of the 15 Optuna trials beat the baseline's validation loss, the baseline itself is crowned winner.
   * Downloads the winner's `model_uri.txt` artifact and writes `mlruns/selected_model.json` containing `run_id`, `run_name`, `model_uri`, `params`, `best_epoch`, `best_val_loss`, and `val_accuracy_at_best_loss`.

---

### 4.9 `evaluate.py` (Lines 1–121)

**Purpose:** Performs the **single held-out test set evaluation** on the winning checkpoint chosen by `tune.py`, verifies artifact consistency, generates publication-ready evaluation reports in `results/`, logs a separate `final_evaluation` run in MLflow, and exports the standalone `models/` deployment directory.

#### `report(y, guesses, loss, folder)` (Lines 15–30)
* Runs `sklearn.metrics.classification_report(y, guesses, labels=range(5), target_names=CLASSES, output_dict=True, zero_division=0)`.
* Extracts scalar `accuracy` and macro-averaged `precision`, `recall`, and `f1-score` into `metrics`:
  * `test_loss`, `test_accuracy`, `test_macro_precision`, `test_macro_recall`, `test_macro_f1`.
* Saves the per-class precision/recall/F1/support DataFrame (`macro avg` and `weighted avg` included) to `results/classification_report.csv` and summary dictionary to `results/metrics.json`.
* Plots the 5×5 integer confusion matrix via `ConfusionMatrixDisplay.from_predictions(..., cmap="Blues", colorbar=False, values_format="d")` and saves `results/confusion_matrix.png` at `180` DPI.

#### `main()` (Lines 33–117)
1. **Pre-Flight Provenance Checks (Lines 34–66):**
   * Verifies `mlruns/selected_model.json` and `mlflow.db` exist.
   * Fetches `run = mlflow.get_run(run_id)` and ensures `run.info.status == "FINISHED"`.
   * Downloads `model_uri.txt` from the winning run's MLflow artifacts and confirms it matches `winner["model_uri"]`.
   * Rebuilds `ShapeClassifier(hidden_size=int(...), dropout=float(...))` from MLflow run params and loads `best_weights.pth` safely with `torch.load(..., map_location="cpu", weights_only=True)` (`weights_only=True` prevents arbitrary pickle execution).
2. **Dual-Model Equivalence Verification (Lines 69–76):**
   * Loads `mlflow.pytorch.load_model(winner["model_uri"])` (the serialized `nn.Sequential` artifact) and verifies with `torch.testing.assert_close` on 2 validation images that its logits match the reconstructed `ShapeClassifier` loaded from `best_weights.pth`.
3. **Held-Out Test Evaluation (Lines 78–90):**
   * Asserts `len(test_loader.dataset) == 2250`.
   * Evaluates over `test_loader` (`batch_size=128`: 17 full batches of 128 + 1 final batch of 74) using `torch.nn.CrossEntropyLoss(reduction="sum")` under `torch.no_grad()`, dividing `loss_sum / len(truth)` for exact per-sample cross-entropy loss.
   * Asserts exact test class balance: `np.bincount(truth).tolist() == [450, 450, 450, 450, 450]`.
4. **Exporting `results/` and Standalone `models/` Package (Lines 92–106):**
   * Writes `classification_report.csv`, `metrics.json`, and `confusion_matrix.png` into `results/`, and copies the winning run's `curves.png` to `results/training_curves.png`.
   * Populates `models/` with everything `models/predict.py` needs to run without MLflow or training scripts:
     * `models/best_model.pth` (copied from winning `best_weights.pth`)
     * `models/model.py` (copied from root `model.py`)
     * `models/class_names.json` (`["circle", "triangle", "square", "star", "hexagon"]`)
     * `models/config.json` (`model_kwargs`, `run_id`, `input_shape: [28, 28]`, and input specification string)
5. **Immutable MLflow Test Logging (Lines 108–116):**
   * Rather than reopening and mutating the finished training run (which would mix validation-time selection metrics with post-selection test metrics), starts a dedicated run `run_name="final_evaluation"` in the same experiment, logging `source_run_id`, `model_uri`, `test_size`, `best_epoch`, all 5 `test_*` metrics, all 4 files in `results/`, and `selected_model.json`.

---

### 4.10 `models/predict.py` (Lines 1–80)

**Purpose:** Production-style inference wrapper that converts arbitrary user-drawn sketches into *Quick, Draw!*-compatible 28×28 bitmaps and predicts shape probabilities using the exported bundle in `models/`.

#### `prepare_image(source)` (Lines 12–37) — Domain-Adaptation Pipeline
Real user sketches differ drastically from *Quick, Draw!* bitmaps (high resolution, transparent PNGs vs. white paper photos, dark pen on light background, off-center placement, wide empty margins). `prepare_image` bridges that gap in five steps:

1. **Flexible Input & EXIF Normalization (Lines 14–18):** Accepts a `PIL.Image.Image`, raw `bytes` (wrapped in `BytesIO`), or a file path/stream. Applies `ImageOps.exif_transpose(im)` so phone photos rotated via EXIF tags aren't classified sideways, and converts to `"RGBA"`.
2. **Corner-Based Transparency & Polarity Detection (Lines 20–26):** Samples the 4 image corners `[(0, 0), (0, h-1), (w-1, 0), (w-1, h-1)]`:
   * **Transparent Canvas (`sum(alpha at 4 corners) < 128`):** Uses the alpha channel (`opacity`) directly as `ink`, regardless of stroke RGB color (so black ink on a transparent canvas becomes bright `255` ink!).
   * **Opaque Canvas (`sum(alpha) >= 128`):** Alpha-composites onto a white background, converts to grayscale `"L"`, and checks corner brightness:
     * If `sum(gray at 4 corners) > 510` (average corner intensity `> 127.5`, i.e., light background with dark strokes), inverts via `ImageOps.invert(gray)` so strokes are light (`>0`) on a black (`0`) background.
     * Otherwise (`<= 510`, already light strokes on dark background), keeps `gray` uninverted.
3. **Noise-Thresholded Bounding Box & Blank Check (Lines 27–29):**
   * `box = ink.point(lambda p: 255 if p > 40 else 0).getbbox()` ignores faint background compression noise (`<= 40`) when finding the tight stroke bounding box.
   * Rejects blank or ultra-low-contrast images (`not box` or `max_pixel - min_pixel < 30`) with `ValueError("Please draw one shape on a plain background.")`.
4. **Aspect-Ratio-Preserving Resize to 26px Max Side (Lines 31–34):**
   * Crops tightly to `box` and scales the longer dimension to `26` pixels (`scale = 26 / max(crop.size)`) using `Image.Resampling.LANCZOS`, clamping the shorter side to at least `1` pixel.
5. **Centering on a 28×28 Black Canvas (Lines 35–37):**
   * Pastes the resized drawing onto a `28×28` zero-filled `"L"` canvas at `((28 - w) // 2, (28 - h) // 2)`, leaving a clean ≥1-pixel black border around the shape — closely mirroring Google *Quick, Draw!*'s rasterization pipeline.

#### `load_model()` (Lines 40–52)
* Decorated with `@lru_cache(maxsize=1)` so repeated `predict_shape()` calls (e.g., inside a web API or batch loop) load `config.json`, `class_names.json`, and `best_model.pth` from disk only once.
* Supports both package imports (`from .model import ShapeClassifier` when `__package__` is set) and direct CLI execution (`from model import ShapeClassifier`).
* Loads weights safely (`map_location="cpu", weights_only=True`) and sets `model.eval()`.

#### `predict_shape(source)` (Lines 55–66)
* Runs `prepare_image(source)` and `load_model()`, converts the `28×28` image bytes to a `(1, 28, 28)` `float32` tensor scaled by `/ 255`, computes `.softmax(dim=1)[0]` under `torch.no_grad()`, checks output validity (`len(names) == len(scores)` and `torch.isfinite(scores).all()`), and returns:
  ```json
  {
    "prediction": "circle",
    "confidence": 99.12,
    "scores": {
      "circle": 99.12,
      "triangle": 0.01,
      "square": 0.08,
      "star": 0.02,
      "hexagon": 0.77
    }
  }
  ```

#### CLI & Built-In Smoke Test (Lines 69–80)
* Accepts an optional positional `image` argument (`python models/predict.py sketch.png`).
* If `image` is omitted (`python models/predict.py`), automatically synthesizes an in-memory `256×256` white grayscale canvas with a black circle (`outline=0, width=16` inside `(28, 28, 228, 228)`) and classifies it to verify model loading, preprocessing, and inference end-to-end.

---

### 4.11 Visual Artifacts in `results/` & `README.md`

#### `results/training_curves.png` (Winning Run: `optuna_10`)
* **Winning Hyperparameters:** `learning_rate = 0.002919883`, `batch_size = 32`, `hidden_size = 256` (architecture `784 -> 256 -> 64 -> 5`), `dropout = 0.40`, `Adam`.
* **Dynamics Observed in Plot:**
  * Training loss drops smoothly from `~0.47` (Epoch 1) to `~0.11` (Epoch 15), while training accuracy climbs from `~81.8%` to `~96.0%`.
  * Validation loss reaches its global minimum of **`0.286152`** (validation accuracy **`90.18%`**) at **Epoch 5** (indicated by the vertical dashed gray line), improving over the baseline's best validation loss of `0.2970` (Epoch 4).
  * Beyond Epoch 5, validation loss rises back toward `~0.36` even as validation accuracy hovers around `90–91.6%` — showing increasing overconfidence on misclassified validation samples and proving why checkpoint selection by **minimum validation cross-entropy loss** (`best_epoch = 5`) prevents overfit weight export.

#### `results/confusion_matrix.png` (Held-Out Test Set: 2,250 Drawings, 450/Class)
Exact counts read from `results/confusion_matrix.png` (`2,027 / 2,250` correct = **`90.09%` accuracy**, **`0.28399` test loss**, **`90.03%` macro F1**):

| True \ Predicted | `circle` | `triangle` | `square` | `star` | `hexagon` | Per-Class Recall |
|---|---:|---:|---:|---:|---:|---:|
| **`circle`** | **411** | 2 | 8 | 8 | 21 | **91.33%** (411/450) |
| **`triangle`** | 5 | **426** | 3 | 13 | 3 | **94.67%** (426/450) |
| **`square`** | 10 | 4 | **412** | 11 | 13 | **91.56%** (412/450) |
| **`star`** | 7 | 7 | 2 | **432** | 2 | **96.00%** (432/450) |
| **`hexagon`** | 71 | 5 | 10 | 18 | **346** | **76.89%** (346/450) |
| **Predicted Total** | 504 | 444 | 435 | 482 | 385 | **90.09% Macro Recall** |
| **Per-Class Precision** | **81.55%** | **95.95%** | **94.71%** | **89.63%** | **89.87%** | **90.34% Macro Precision** |

* **Key Error-Mode Insight:** The single largest off-diagonal cell is **71 true `hexagon` drawings predicted as `circle`** (plus 21 `circle` drawings predicted as `hexagon`). At `28×28` bitmap resolution, hastily sketched hexagons often have soft obtuse angles that strongly overlap spatially with circles when flattened into a 784-dimensional pixel vector fed to a dense MLP (which lacks local convolutional edge/corner detectors). Conversely, **`star`** achieves the highest recall (**96.00%**, 432/450) due to its distinctive high-frequency radial spikes, and **`triangle`** achieves the highest precision (**95.95%**, 426/444).

---

## 5. How MLflow & Optuna Work Together in This Project

| Tracking Layer | Storage Location | Runs / Records Created | What Gets Logged |
|---|---|---|---|
| **MLflow Tracking Store** | `sqlite:///mlflow.db` (Experiment: `ShapeSense-AI`) | • `baseline` (1 run)<br/>• `optuna_00` … `optuna_14` (15 runs)<br/>• `final_evaluation` (1 run) | • **Params:** `epochs`, `batch_size`, `hidden_size`, `second_hidden`, `dropout`, `learning_rate`, `optimizer`, `loss`, `device`, `seed` (plus `source_run_id`, `model_uri`, `test_size`, `best_epoch` on `final_evaluation`).<br/>• **Step Metrics (epochs 1–15):** `train_loss`, `train_accuracy`, `val_loss`, `val_accuracy`.<br/>• **Summary Metrics:** `best_epoch`, `best_val_loss`, `val_accuracy_at_best_loss` (training runs); `test_loss`, `test_accuracy`, `test_macro_precision`, `test_macro_recall`, `test_macro_f1` (`final_evaluation`).<br/>• **Artifacts:** `best_weights.pth`, `curves.png`, `preprocessing.json`, `model_uri.txt`, `shape_classifier/` (MLflow PyTorch `nn.Sequential` model with `input_example`), and final CSV/JSON/PNG test reports. |
| **Optuna Study Store** | `sqlite:///mlruns/optuna.db` (Study: `shapes_<baseline_run_id>`) | • 15 Trials (`0` … `14`) | • Sampled hyperparameters (`learning_rate`, `batch_size`, `hidden_size`, `dropout`), trial state (`COMPLETE`), objective value (`best_val_loss`), and `user_attrs["run_id"]` pointing back to the corresponding MLflow run. |
| **Selection Bridge** | `mlruns/selected_model.json` | • 1 Winning Run Summary | • Bridges `tune.py` → `evaluate.py` with winning `run_id`, `run_name`, `model_uri`, `params`, `best_epoch`, `best_val_loss`, and `val_accuracy_at_best_loss`. |
| **Deployment Bundle** | `models/` | • Exported Winning Checkpoint | • Decouples inference (`models/predict.py`) from MLflow/Optuna databases via `best_model.pth`, `model.py`, `config.json`, and `class_names.json`. |

---

## 6. Notable Engineering Practices & Subtle Details

1. **Zero Test-Set Leakage:** `train.py` and `tune.py` unpack `train_loader, val_loader, _ = make_loaders(...)`, discarding `test_loader`. Both early-stopping epoch restoration and Optuna vs. Baseline model selection rely strictly on validation cross-entropy loss (`best_val_loss`). `test_loader` is iterated only once in `evaluate.py`.
2. **Class-Free MLflow Model Serialization:** Logging `model.layers` (`nn.Sequential`) rather than `model` (`ShapeClassifier`) to `mlflow.pytorch.log_model` avoids Python module-path coupling during `mlflow.pytorch.load_model`, while `evaluate.py` still cross-verifies that `mlflow.pytorch.load_model` and `ShapeClassifier` loaded from `best_weights.pth` produce identical logits (`torch.testing.assert_close`).
3. **Minor API Difference Between `train.py` and `tune.py`:** `train.py` dynamically inspects `mlflow.pytorch.log_model` parameters (`"name" if "name" in params else "artifact_path"`) for backward compatibility with MLflow 2.x, whereas `tune.py` passes `name="shape_classifier"` directly (requiring MLflow 3.x, matching `mlflow==3.19.0` in `requirements.txt`).
4. **Safe Deserialization Everywhere:** All NumPy loads use `allow_pickle=False`, and all PyTorch weight loads (`evaluate.py`, `models/predict.py`) use `weights_only=True`, preventing arbitrary code execution from untrusted archive or checkpoint files.
5. **Exact Sample-Weighted Metrics:** Training, validation, and testing all weight batch losses by batch size (`loss.item() * len(labels)` or `reduction="sum"`) before dividing by total dataset length, eliminating tail-batch bias when dataset sizes (`10,500` or `2,250`) are not multiples of `batch_size` (`32`, `64`, or `128`).
