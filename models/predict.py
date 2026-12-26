"""Place beside best_model.pth in models/. Run python models/predict.py sketch.png."""
import argparse
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent


def prepare_image(source):
    """Accept an image path, PNG/JPEG bytes, or a PIL image of one shape."""
    if isinstance(source, Image.Image):
        rgba = source.convert("RGBA")
    else:
        with Image.open(BytesIO(source) if isinstance(source, bytes) else source) as im:
            rgba = ImageOps.exif_transpose(im).convert("RGBA")
    # On transparent canvases, use opacity as the ink when the background is clear.
    alpha = rgba.getchannel("A")
    w, h = rgba.size
    corners = [(0, 0), (0, h-1), (w-1, 0), (w-1, h-1)]
    if sum(alpha.getpixel(p) for p in corners) < 128:
        ink = alpha
    else:
        gray = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("L")
        ink = ImageOps.invert(gray) if sum(gray.getpixel(p) for p in corners) > 510 else gray
    box = ink.point(lambda p: 255 if p > 40 else 0).getbbox()
    if not box or ink.getextrema()[1] - ink.getextrema()[0] < 30:
        raise ValueError("Please draw one shape on a plain background.")
    # Preserve the aspect ratio. Approximate Quick Draw's centered bitmap format.
    crop = ink.crop(box)
    scale = 26 / max(crop.size)
    size = tuple(max(1, round(side * scale)) for side in crop.size)
    crop = crop.resize(size, Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(crop, ((28-size[0])//2, (28-size[1])//2))
    return canvas


@lru_cache(maxsize=1)
def load_model():
    import torch
    if __package__:
        from .model import ShapeClassifier
    else:
        from model import ShapeClassifier
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    names = json.loads((HERE / "class_names.json").read_text(encoding="utf-8"))
    model = ShapeClassifier(**config["model_kwargs"])
    model.load_state_dict(torch.load(HERE / "best_model.pth", map_location="cpu", weights_only=True))
    model.eval()
    return model, names


def predict_shape(source):
    """Return the top class and softmax scores in percent. Scores are uncalibrated."""
    import torch
    image = prepare_image(source)
    model, names = load_model()
    x = torch.tensor(list(image.tobytes()), dtype=torch.float32).reshape(1, 28, 28) / 255
    with torch.no_grad():
        scores = model(x).softmax(dim=1)[0]
    if len(names) != len(scores) or not torch.isfinite(scores).all():
        raise ValueError("Invalid model output or class list.")
    best = int(scores.argmax())
    values = {name: round(100 * float(score), 2) for name, score in zip(names, scores)}
    return {"prediction": names[best], "confidence": values[names[best]], "scores": values}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", help="One drawing. Omit for a generated circle check.")
    args = parser.parse_args()
    source = args.image
    if source is None:
        source = Image.new("L", (256, 256), 255)
        ImageDraw.Draw(source).ellipse((28, 28, 228, 228), outline=0, width=16)
        print("Smoke test with a generated circle. This checks loading and inference.")
    print(json.dumps(predict_shape(source), indent=2))
