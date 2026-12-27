"""Export ShapeSense PyTorch weights into a compact Float32 binary + JSON manifest for <2ms browser inference."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
OUT_DIR = ROOT / "web" / "public" / "model"


def main() -> None:
    config_path = MODELS_DIR / "config.json"
    classes_path = MODELS_DIR / "class_names.json"
    weights_path = MODELS_DIR / "best_model.pth"

    if not (config_path.is_file() and classes_path.is_file() and weights_path.is_file()):
        raise FileNotFoundError(
            "Missing exported model files in models/. Run train.py -> tune.py -> evaluate.py first."
        )

    config = json.loads(config_path.read_text(encoding="utf-8"))
    classes = json.loads(classes_path.read_text(encoding="utf-8"))
    metrics = {}
    if (RESULTS_DIR / "metrics.json").is_file():
        metrics = json.loads((RESULTS_DIR / "metrics.json").read_text(encoding="utf-8"))

    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from model import ShapeClassifier

    model = ShapeClassifier(**config["model_kwargs"])
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    # Extract sequential Linear layers: layers.1 (784->H), layers.4 (H->64), layers.6 (64->5)
    tensor_keys = [
        ("w1", "layers.1.weight"),
        ("b1", "layers.1.bias"),
        ("w2", "layers.4.weight"),
        ("b2", "layers.4.bias"),
        ("w3", "layers.6.weight"),
        ("b3", "layers.6.bias"),
    ]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    layout = {}
    chunks: list[np.ndarray] = []
    offset = 0

    for alias, key in tensor_keys:
        arr = state[key].detach().cpu().numpy().astype("<f4", copy=False)
        flat = np.ascontiguousarray(arr.reshape(-1), dtype="<f4")
        count = int(flat.size)
        layout[alias] = {
            "key": key,
            "shape": list(arr.shape),
            "offset": offset,
            "length": count,
        }
        chunks.append(flat)
        offset += count

    packed = np.concatenate(chunks)
    bin_path = OUT_DIR / "weights.bin"
    packed.tofile(bin_path)

    # Verify numerical parity between packed Float32 buffer and PyTorch forward pass
    rng = np.random.default_rng(42)
    dummy = rng.random((4, 28, 28), dtype=np.float32)
    with torch.no_grad():
        pt_probs = model(torch.from_numpy(dummy)).softmax(dim=1).numpy()

    def slice_arr(name: str) -> np.ndarray:
        spec = layout[name]
        raw = packed[spec["offset"] : spec["offset"] + spec["length"]]
        return raw.reshape(spec["shape"])

    x = dummy.reshape(4, 784)
    h1 = np.maximum(0.0, x @ slice_arr("w1").T + slice_arr("b1"))
    h2 = np.maximum(0.0, h1 @ slice_arr("w2").T + slice_arr("b2"))
    logits = h2 @ slice_arr("w3").T + slice_arr("b3")
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    np_probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

    max_diff = float(np.max(np.abs(pt_probs - np_probs)))
    if max_diff > 1e-5:
        raise RuntimeError(f"Parity check failed: max softmax diff {max_diff}")

    manifest = {
        "classes": classes,
        "config": config,
        "metrics": metrics,
        "total_floats": int(packed.size),
        "byte_length": int(packed.nbytes),
        "max_parity_diff": max_diff,
        "layout": layout,
    }
    meta_path = OUT_DIR / "model_meta.json"
    meta_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Exported {bin_path} ({packed.nbytes:,} bytes, {packed.size:,} float32 params)")
    print(f"Exported {meta_path} | PyTorch parity max diff: {max_diff:.2e}")


if __name__ == "__main__":
    main()
