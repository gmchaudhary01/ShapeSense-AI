/**
 * Hybrid ShapeSense Inference Engine
 * 1. Client-side <2ms Float32 MLP engine + QuickDraw 28x28 preprocessor (exact mirror of models/predict.py)
 * 2. Canonical FastAPI PyTorch verification client (/api/predict & /api/predict/upload)
 */

let cachedBrowserModel = null;
let loadingPromise = null;

/**
 * Load exported Float32 binary weights + JSON manifest from /model/
 */
export async function loadBrowserModel() {
  if (cachedBrowserModel) return cachedBrowserModel;
  if (loadingPromise) return loadingPromise;

  loadingPromise = (async () => {
    const [metaRes, binRes] = await Promise.all([
      fetch('/model/model_meta.json'),
      fetch('/model/weights.bin'),
    ]);

    if (!metaRes.ok || !binRes.ok) {
      throw new Error('Browser model weights not available yet.');
    }

    const meta = await metaRes.json();
    const buffer = await binRes.arrayBuffer();
    const floats = new Float32Array(buffer);

    const sliceTensor = (alias) => {
      const spec = meta.layout[alias];
      return {
        shape: spec.shape,
        data: floats.subarray(spec.offset, spec.offset + spec.length),
      };
    };

    cachedBrowserModel = {
      meta,
      classes: meta.classes,
      w1: sliceTensor('w1'),
      b1: sliceTensor('b1'),
      w2: sliceTensor('w2'),
      b2: sliceTensor('b2'),
      w3: sliceTensor('w3'),
      b3: sliceTensor('b3'),
    };
    return cachedBrowserModel;
  })();

  try {
    return await loadingPromise;
  } catch (err) {
    loadingPromise = null;
    throw err;
  }
}

/**
 * Dense linear layer y = x @ W^T + b (optional ReLU)
 */
function denseForward(input, weight, bias, applyRelu) {
  const [outDim, inDim] = weight.shape;
  const out = new Float32Array(outDim);
  const wData = weight.data;
  const bData = bias.data;

  for (let o = 0; o < outDim; o++) {
    let sum = bData[o];
    const rowOffset = o * inDim;
    for (let i = 0; i < inDim; i++) {
      sum += input[i] * wData[rowOffset + i];
    }
    out[o] = applyRelu && sum < 0 ? 0 : sum;
  }
  return out;
}

/**
 * Replicates models/predict.py prepare_image() on any HTMLCanvasElement or HTMLImageElement:
 * - Detects transparent vs opaque corners and auto-inverts dark-on-light sketches
 * - Thresholds > 40 to find tight ink bounding box
 * - Preserves aspect ratio scaled to 26px max side with step-down anti-aliased resampling
 * - Centers inside a 28x28 zero-filled QuickDraw frame
 */
export function prepareCanvasTo28x28(sourceEl) {
  const srcW = sourceEl.naturalWidth || sourceEl.width;
  const srcH = sourceEl.naturalHeight || sourceEl.height;
  if (!srcW || !srcH) {
    return { empty: true, pixels: new Uint8Array(784) };
  }

  // Work at max 512px working resolution for fast pixel scanning
  const maxWork = 512;
  const workScale = Math.min(1, maxWork / Math.max(srcW, srcH));
  const w = Math.max(1, Math.round(srcW * workScale));
  const h = Math.max(1, Math.round(srcH * workScale));

  const workCanvas = document.createElement('canvas');
  workCanvas.width = w;
  workCanvas.height = h;
  const ctx = workCanvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(sourceEl, 0, 0, w, h);

  const rgba = ctx.getImageData(0, 0, w, h).data;
  const cornerCoords = [
    [0, 0],
    [0, h - 1],
    [w - 1, 0],
    [w - 1, h - 1],
  ];

  let cornerAlphaSum = 0;
  for (const [cx, cy] of cornerCoords) {
    cornerAlphaSum += rgba[(cy * w + cx) * 4 + 3];
  }

  const ink = new Uint8ClampedArray(w * h);
  let polarity = 'transparent';

  if (cornerAlphaSum < 128) {
    // Transparent canvas: use alpha opacity as ink
    for (let i = 0; i < w * h; i++) {
      ink[i] = rgba[i * 4 + 3];
    }
  } else {
    // Composite over white and convert to grayscale L
    const gray = new Uint8ClampedArray(w * h);
    for (let i = 0; i < w * h; i++) {
      const r = rgba[i * 4];
      const g = rgba[i * 4 + 1];
      const b = rgba[i * 4 + 2];
      const a = rgba[i * 4 + 3] / 255;
      const rc = r * a + 255 * (1 - a);
      const gc = g * a + 255 * (1 - a);
      const bc = b * a + 255 * (1 - a);
      gray[i] = Math.round(0.299 * rc + 0.587 * gc + 0.114 * bc);
    }

    let cornerGraySum = 0;
    for (const [cx, cy] of cornerCoords) {
      cornerGraySum += gray[cy * w + cx];
    }

    const shouldInvert = cornerGraySum > 510;
    polarity = shouldInvert ? 'light-bg-inverted' : 'dark-bg-native';
    for (let i = 0; i < w * h; i++) {
      ink[i] = shouldInvert ? 255 - gray[i] : gray[i];
    }
  }

  // Compute tight bounding box for pixels > 40 and extrema range
  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;
  let minVal = 255;
  let maxVal = 0;

  for (let y = 0; y < h; y++) {
    const rowOff = y * w;
    for (let x = 0; x < w; x++) {
      const v = ink[rowOff + x];
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
      if (v > 40) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (maxX < minX || maxY < minY || maxVal - minVal < 30) {
    return { empty: true, pixels: new Uint8Array(784), polarity };
  }

  const cropW = maxX - minX + 1;
  const cropH = maxY - minY + 1;

  // Build cropped grayscale canvas
  const cropCanvas = document.createElement('canvas');
  cropCanvas.width = cropW;
  cropCanvas.height = cropH;
  const cropCtx = cropCanvas.getContext('2d');
  const cropImg = cropCtx.createImageData(cropW, cropH);

  for (let y = 0; y < cropH; y++) {
    for (let x = 0; x < cropW; x++) {
      const val = ink[(minY + y) * w + (minX + x)];
      const dst = (y * cropW + x) * 4;
      cropImg.data[dst] = val;
      cropImg.data[dst + 1] = val;
      cropImg.data[dst + 2] = val;
      cropImg.data[dst + 3] = 255;
    }
  }
  cropCtx.putImageData(cropImg, 0, 0);

  // Progressive 2x halving downscale to prevent aliasing on thin strokes before final 26px fit
  const scale = 26 / Math.max(cropW, cropH);
  const targetW = Math.max(1, Math.round(cropW * scale));
  const targetH = Math.max(1, Math.round(cropH * scale));

  let stageCanvas = cropCanvas;
  while (stageCanvas.width > targetW * 2 && stageCanvas.height > targetH * 2) {
    const halfW = Math.max(targetW, Math.round(stageCanvas.width / 2));
    const halfH = Math.max(targetH, Math.round(stageCanvas.height / 2));
    const next = document.createElement('canvas');
    next.width = halfW;
    next.height = halfH;
    const nCtx = next.getContext('2d');
    nCtx.imageSmoothingEnabled = true;
    nCtx.imageSmoothingQuality = 'high';
    nCtx.drawImage(stageCanvas, 0, 0, halfW, halfH);
    stageCanvas = next;
  }

  const outCanvas = document.createElement('canvas');
  outCanvas.width = 28;
  outCanvas.height = 28;
  const outCtx = outCanvas.getContext('2d', { willReadFrequently: true });
  outCtx.fillStyle = '#000000';
  outCtx.fillRect(0, 0, 28, 28);
  outCtx.imageSmoothingEnabled = true;
  outCtx.imageSmoothingQuality = 'high';

  const padX = Math.floor((28 - targetW) / 2);
  const padY = Math.floor((28 - targetH) / 2);
  outCtx.drawImage(stageCanvas, 0, 0, stageCanvas.width, stageCanvas.height, padX, padY, targetW, targetH);

  const outRgba = outCtx.getImageData(0, 0, 28, 28).data;
  const pixels = new Uint8Array(784);
  let activePixels = 0;
  let peakIntensity = 0;
  for (let i = 0; i < 784; i++) {
    const px = outRgba[i * 4];
    pixels[i] = px;
    if (px > 20) activePixels++;
    if (px > peakIntensity) peakIntensity = px;
  }

  return {
    empty: false,
    pixels,
    polarity,
    bbox: {
      x: Math.round(minX / workScale),
      y: Math.round(minY / workScale),
      width: Math.round(cropW / workScale),
      height: Math.round(cropH / workScale),
      scaledSize: [targetW, targetH],
    },
    stats: {
      active_pixels: activePixels,
      fill_ratio: Number((activePixels / 784).toFixed(4)),
      peak_intensity: peakIntensity,
    },
  };
}

/**
 * Instant <2ms client-side MLP inference on 28x28 Uint8Array
 */
export async function predictInBrowser(sourceEl) {
  const t0 = performance.now();
  const prep = prepareCanvasTo28x28(sourceEl);
  if (prep.empty) {
    return null;
  }

  const model = await loadBrowserModel();
  const x = new Float32Array(784);
  for (let i = 0; i < 784; i++) {
    x[i] = prep.pixels[i] / 255.0;
  }

  const h1 = denseForward(x, model.w1, model.b1, true);
  const h2 = denseForward(h1, model.w2, model.b2, true);
  const logits = denseForward(h2, model.w3, model.b3, false);

  let maxLogit = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxLogit) maxLogit = logits[i];
  }

  let expSum = 0;
  const probs = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i++) {
    probs[i] = Math.exp(logits[i] - maxLogit);
    expSum += probs[i];
  }

  const scores = {};
  let bestIdx = 0;
  let bestProb = -1;
  for (let i = 0; i < model.classes.length; i++) {
    const p = probs[i] / expSum;
    const pct = Math.round(p * 10000) / 100;
    scores[model.classes[i]] = pct;
    if (p > bestProb) {
      bestProb = p;
      bestIdx = i;
    }
  }

  const latencyMs = Number((performance.now() - t0).toFixed(2));
  const topClass = model.classes[bestIdx];

  return {
    engine: 'browser-float32',
    latency_ms: latencyMs,
    prediction: topClass,
    confidence: scores[topClass],
    scores,
    tensor_28x28: Array.from(prep.pixels),
    polarity: prep.polarity,
    bbox: prep.bbox,
    stats: prep.stats,
  };
}

/**
 * Canonical FastAPI PyTorch prediction (/api/predict or /api/predict/upload)
 */
export async function predictViaFastAPI(payload) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 3500);

  try {
    let res;
    if (payload instanceof File || payload instanceof Blob) {
      const form = new FormData();
      form.append('file', payload, payload.name || 'sketch.png');
      res = await fetch('/api/predict/upload', {
        method: 'POST',
        body: form,
        signal: controller.signal,
      });
    } else {
      res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image_base64: payload }),
        signal: controller.signal,
      });
    }

    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `HTTP ${res.status}`);
    }
    return await res.json();
  } finally {
    clearTimeout(timeout);
  }
}

export async function checkFastAPIHealth() {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 1800);
  try {
    const res = await fetch('/api/health', { signal: controller.signal });
    if (!res.ok) return { online: false };
    const data = await res.json();
    return { online: data.status === 'ok' && data.model_loaded, ...data };
  } catch {
    return { online: false };
  } finally {
    clearTimeout(timeout);
  }
}
