import React, { useCallback, useEffect, useRef, useState } from 'react';
import gsap from 'gsap';
import { useGSAP } from '@gsap/react';
import { ShapeGlyph, StarburstDecal } from './StickerVectors';
import { predictInBrowser, predictViaFastAPI } from '../lib/shapeEngine';

gsap.registerPlugin(useGSAP);

const CLASSES = ['circle', 'triangle', 'square', 'star', 'hexagon'];

const BRUSH_SIZES = [
  { id: 'S', label: 'THIN', width: 11 },
  { id: 'M', label: 'BOLD', width: 18 },
  { id: 'L', label: 'MARKER', width: 26 },
];

const CANVAS_SIZE = 440;

export default function SketchLabStage({ apiStatus, onApiStatusConfirmed }) {
  const stageRef = useRef(null);
  const canvasRef = useRef(null);
  const xrayCanvasRef = useRef(null);
  const fileInputRef = useRef(null);

  const isDrawingRef = useRef(false);
  const currentStrokeRef = useRef([]);
  const strokesHistoryRef = useRef([]); // Array of { points, width } or { image: HTMLImageElement }
  const liveThrottleRef = useRef(0);
  const apiAbortTimerRef = useRef(null);
  const barRefs = useRef({});

  const [brushWidth, setBrushWidth] = useState(18);
  const [hasContent, setHasContent] = useState(false);
  const [isDraggingFile, setIsDraggingFile] = useState(false);
  const [showPixelGrid, setShowPixelGrid] = useState(true);
  const [heatmapMode, setHeatmapMode] = useState(false);
  const [uploadedName, setUploadedName] = useState('');
  const [errorBanner, setErrorBanner] = useState('');

  const [inference, setInference] = useState({
    prediction: null,
    confidence: 0,
    scores: { circle: 0, triangle: 0, square: 0, star: 0, hexagon: 0 },
    tensor_28x28: new Array(784).fill(0),
    engine: 'idle',
    browserLatency: null,
    serverLatency: null,
    polarity: 'light-bg-inverted',
    stats: { active_pixels: 0, fill_ratio: 0, peak_intensity: 0 },
  });

  // Stage entrance animation
  useGSAP(
    () => {
      gsap.from('.lab-panel', {
        y: 28,
        opacity: 0,
        scale: 0.97,
        duration: 0.52,
        stagger: 0.09,
        ease: 'back.out(1.5)',
      });
    },
    { scope: stageRef }
  );

  // Render 28x28 Tensor X-Ray Canvas whenever tensor_28x28 or display toggles update
  useEffect(() => {
    const xCanvas = xrayCanvasRef.current;
    if (!xCanvas) return;
    const scale = 8; // 28 * 8 = 224px crisp integer scaling
    xCanvas.width = 28 * scale;
    xCanvas.height = 28 * scale;
    const ctx = xCanvas.getContext('2d');

    const pixels = inference.tensor_28x28;
    for (let row = 0; row < 28; row++) {
      for (let col = 0; col < 28; col++) {
        const val = pixels[row * 28 + col] || 0;
        if (heatmapMode) {
          if (val <= 8) {
            ctx.fillStyle = '#0d0d0d';
          } else if (val < 128) {
            const t = val / 128;
            const r = Math.round(13 + t * (70 - 13));
            const g = 0;
            const b = Math.round(13 + t * (249 - 13));
            ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
          } else {
            const t = (val - 128) / 127;
            const r = Math.round(70 + t * (252 - 70));
            const g = Math.round(t * 92);
            const b = Math.round(249 + t * (101 - 249));
            ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
          }
        } else {
          ctx.fillStyle = `rgb(${val}, ${val}, ${val})`;
        }
        ctx.fillRect(col * scale, row * scale, scale, scale);
      }
    }

    if (showPixelGrid) {
      ctx.strokeStyle = heatmapMode ? 'rgba(255,255,255,0.13)' : 'rgba(252, 92, 101, 0.22)';
      ctx.lineWidth = 1;
      for (let i = 1; i < 28; i++) {
        ctx.beginPath();
        ctx.moveTo(i * scale + 0.5, 0);
        ctx.lineTo(i * scale + 0.5, 28 * scale);
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(0, i * scale + 0.5);
        ctx.lineTo(28 * scale, i * scale + 0.5);
        ctx.stroke();
      }
      // Highlight inner 26x26 QuickDraw target bounding box
      ctx.strokeStyle = 'rgba(70, 0, 249, 0.65)';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(scale, scale, 26 * scale, 26 * scale);
    }
  }, [inference.tensor_28x28, showPixelGrid, heatmapMode]);

  // Animate 5-class probability bars smoothly with GSAP
  useEffect(() => {
    CLASSES.forEach((cls) => {
      const barEl = barRefs.current[cls];
      if (!barEl) return;
      const pct = inference.scores?.[cls] || 0;
      gsap.to(barEl, {
        width: `${Math.min(100, Math.max(0, pct))}%`,
        duration: 0.28,
        ease: 'power3.out',
        overwrite: 'auto',
      });
    });
  }, [inference.scores]);

  // Repaint main sketch canvas from strokesHistoryRef
  const repaintCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);

    for (const item of strokesHistoryRef.current) {
      if (item.type === 'image' && item.img) {
        // Fit uploaded image cleanly inside canvas while preserving aspect ratio
        const iw = item.img.naturalWidth || item.img.width;
        const ih = item.img.naturalHeight || item.img.height;
        const fit = Math.min((CANVAS_SIZE - 36) / iw, (CANVAS_SIZE - 36) / ih);
        const dw = iw * fit;
        const dh = ih * fit;
        ctx.drawImage(item.img, (CANVAS_SIZE - dw) / 2, (CANVAS_SIZE - dh) / 2, dw, dh);
      } else if (item.points && item.points.length > 0) {
        drawSmoothStroke(ctx, item.points, item.width);
      }
    }
  }, []);

  useEffect(() => {
    repaintCanvas();
  }, [repaintCanvas]);

  function drawSmoothStroke(ctx, pts, width) {
    if (!pts.length) return;
    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = '#0d0d0d';
    ctx.fillStyle = '#0d0d0d';
    ctx.lineWidth = width;

    if (pts.length === 1) {
      ctx.beginPath();
      ctx.arc(pts[0].x, pts[0].y, width / 2, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      return;
    }

    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length - 1; i++) {
      const midX = (pts[i].x + pts[i + 1].x) / 2;
      const midY = (pts[i].y + pts[i + 1].y) / 2;
      ctx.quadraticCurveTo(pts[i].x, pts[i].y, midX, midY);
    }
    const last = pts[pts.length - 1];
    ctx.lineTo(last.x, last.y);
    ctx.stroke();
    ctx.restore();
  }

  // Run instant <2ms Browser MLP prediction
  const runLiveBrowserPrediction = useCallback(async () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    try {
      const res = await predictInBrowser(canvas);
      if (!res) return;
      setErrorBanner('');
      setInference((prev) => ({
        ...prev,
        prediction: res.prediction,
        confidence: res.confidence,
        scores: res.scores,
        tensor_28x28: res.tensor_28x28,
        engine: 'browser-live',
        browserLatency: res.latency_ms,
        polarity: res.polarity || prev.polarity,
        stats: res.stats || prev.stats,
      }));
    } catch {
      // Browser weights might still be loading; FastAPI fallback handles it
    }
  }, []);

  // Run canonical FastAPI PyTorch verification on stroke end or file upload
  const triggerCanonicalVerification = useCallback(
    (uploadedBlob = null) => {
      if (apiAbortTimerRef.current) {
        clearTimeout(apiAbortTimerRef.current);
      }
      apiAbortTimerRef.current = setTimeout(async () => {
        try {
          const payload = uploadedBlob || canvasRef.current?.toDataURL('image/png');
          if (!payload) return;
          const pyRes = await predictViaFastAPI(payload);
          onApiStatusConfirmed?.(true);
          setErrorBanner('');
          setInference((prev) => ({
            ...prev,
            prediction: pyRes.prediction,
            confidence: pyRes.confidence,
            scores: pyRes.scores,
            tensor_28x28: pyRes.tensor_28x28,
            engine: 'pytorch-verified',
            serverLatency: pyRes.latency_ms,
            stats: pyRes.stats || prev.stats,
          }));
        } catch (err) {
          if (err?.message?.includes('draw one shape')) {
            setErrorBanner(err.message);
          }
        }
      }, 65);
    },
    [onApiStatusConfirmed]
  );

  const getCanvasPoint = (e) => {
    const canvas = canvasRef.current;
    const rect = canvas.getBoundingClientRect();
    const scaleX = CANVAS_SIZE / rect.width;
    const scaleY = CANVAS_SIZE / rect.height;
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
    };
  };

  const handlePointerDown = (e) => {
    if (e.button !== undefined && e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    isDrawingRef.current = true;
    setUploadedName('');
    const pt = getCanvasPoint(e);
    currentStrokeRef.current = [pt];
    strokesHistoryRef.current.push({
      type: 'stroke',
      points: currentStrokeRef.current,
      width: brushWidth,
    });
    setHasContent(true);
    repaintCanvas();
  };

  const handlePointerMove = (e) => {
    if (!isDrawingRef.current) return;
    const pt = getCanvasPoint(e);
    const pts = currentStrokeRef.current;
    const prev = pts[pts.length - 1];
    if (prev && Math.hypot(pt.x - prev.x, pt.y - prev.y) < 2.2) return;
    pts.push(pt);
    repaintCanvas();

    const now = performance.now();
    if (now - liveThrottleRef.current > 45) {
      liveThrottleRef.current = now;
      runLiveBrowserPrediction();
    }
  };

  const handlePointerUp = () => {
    if (!isDrawingRef.current) return;
    isDrawingRef.current = false;
    runLiveBrowserPrediction();
    triggerCanonicalVerification();
  };

  const handleUndo = () => {
    if (!strokesHistoryRef.current.length) return;
    strokesHistoryRef.current.pop();
    setUploadedName('');
    repaintCanvas();
    if (strokesHistoryRef.current.length === 0) {
      handleClear();
    } else {
      runLiveBrowserPrediction();
      triggerCanonicalVerification();
    }
  };

  const handleClear = () => {
    strokesHistoryRef.current = [];
    currentStrokeRef.current = [];
    setHasContent(false);
    setUploadedName('');
    setErrorBanner('');
    repaintCanvas();
    setInference({
      prediction: null,
      confidence: 0,
      scores: { circle: 0, triangle: 0, square: 0, star: 0, hexagon: 0 },
      tensor_28x28: new Array(784).fill(0),
      engine: 'idle',
      browserLatency: null,
      serverLatency: null,
      polarity: 'light-bg-inverted',
      stats: { active_pixels: 0, fill_ratio: 0, peak_intensity: 0 },
    });
  };

  // Handle PNG / JPEG Upload or Drag-and-Drop
  const processUploadedFile = (file) => {
    if (!file || !file.type.startsWith('image/')) {
      setErrorBanner('Please drop a PNG, JPEG, or WebP sketch image.');
      return;
    }
    setErrorBanner('');
    setUploadedName(file.name);
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = async () => {
        strokesHistoryRef.current = [{ type: 'image', img }];
        setHasContent(true);
        repaintCanvas();
        // Run browser preview directly on raw image element so transparent PNGs preserve alpha
        try {
          const res = await predictInBrowser(img);
          if (res) {
            setInference((prev) => ({
              ...prev,
              prediction: res.prediction,
              confidence: res.confidence,
              scores: res.scores,
              tensor_28x28: res.tensor_28x28,
              engine: 'browser-live',
              browserLatency: res.latency_ms,
              polarity: res.polarity,
              stats: res.stats,
            }));
          }
        } catch {
          // Wait for FastAPI response
        }
        triggerCanonicalVerification(file);
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  };

  // Generate an authentic slightly hand-wobbled sample drawing for 1-click testing
  const drawSampleShape = (shapeName) => {
    const cx = CANVAS_SIZE / 2;
    const cy = CANVAS_SIZE / 2;
    const r = 136;
    const pts = [];
    const jitter = (amp = 3.2) => (Math.random() - 0.5) * amp;

    if (shapeName === 'circle') {
      const steps = 54;
      for (let i = 0; i <= steps; i++) {
        const a = (i / steps) * Math.PI * 2;
        const rad = r + Math.sin(a * 3) * 4 + jitter(2.5);
        pts.push({ x: cx + rad * Math.cos(a), y: cy + rad * Math.sin(a) });
      }
    } else if (shapeName === 'triangle') {
      const verts = [
        { x: cx + jitter(5), y: cy - r },
        { x: cx + r * 0.96, y: cy + r * 0.78 },
        { x: cx - r * 0.96, y: cy + r * 0.78 },
      ];
      verts.push(verts[0]);
      for (let v = 0; v < 3; v++) {
        for (let s = 0; s <= 14; s++) {
          const t = s / 14;
          pts.push({
            x: verts[v].x + (verts[v + 1].x - verts[v].x) * t + jitter(2.2),
            y: verts[v].y + (verts[v + 1].y - verts[v].y) * t + jitter(2.2),
          });
        }
      }
    } else if (shapeName === 'square') {
      const h = r * 0.84;
      const verts = [
        { x: cx - h, y: cy - h },
        { x: cx + h, y: cy - h },
        { x: cx + h, y: cy + h },
        { x: cx - h, y: cy + h },
        { x: cx - h, y: cy - h },
      ];
      for (let v = 0; v < 4; v++) {
        for (let s = 0; s <= 12; s++) {
          const t = s / 12;
          pts.push({
            x: verts[v].x + (verts[v + 1].x - verts[v].x) * t + jitter(2.0),
            y: verts[v].y + (verts[v + 1].y - verts[v].y) * t + jitter(2.0),
          });
        }
      }
    } else if (shapeName === 'star') {
      const verts = [];
      for (let i = 0; i <= 10; i++) {
        const a = (i * Math.PI) / 5 - Math.PI / 2;
        const rad = i % 2 === 0 ? r * 1.05 : r * 0.43;
        verts.push({ x: cx + rad * Math.cos(a), y: cy + rad * Math.sin(a) });
      }
      for (let v = 0; v < 10; v++) {
        for (let s = 0; s <= 7; s++) {
          const t = s / 7;
          pts.push({
            x: verts[v].x + (verts[v + 1].x - verts[v].x) * t + jitter(1.6),
            y: verts[v].y + (verts[v + 1].y - verts[v].y) * t + jitter(1.6),
          });
        }
      }
    } else if (shapeName === 'hexagon') {
      const verts = [];
      for (let i = 0; i <= 6; i++) {
        const a = (i * Math.PI) / 3 - Math.PI / 2;
        verts.push({ x: cx + r * Math.cos(a), y: cy + r * Math.sin(a) });
      }
      for (let v = 0; v < 6; v++) {
        for (let s = 0; s <= 9; s++) {
          const t = s / 9;
          pts.push({
            x: verts[v].x + (verts[v + 1].x - verts[v].x) * t + jitter(1.8),
            y: verts[v].y + (verts[v + 1].y - verts[v].y) * t + jitter(1.8),
          });
        }
      }
    }

    strokesHistoryRef.current = [{ type: 'stroke', points: pts, width: brushWidth }];
    setUploadedName(`sample_${shapeName}.sketch`);
    setHasContent(true);
    setErrorBanner('');
    repaintCanvas();
    runLiveBrowserPrediction();
    triggerCanonicalVerification();
  };

  // Rank classes to style #1 winner & #2 runner-up
  const sortedClasses = [...CLASSES].sort(
    (a, b) => (inference.scores?.[b] || 0) - (inference.scores?.[a] || 0)
  );
  const topWinner = inference.prediction;
  const runnerUp = topWinner ? sortedClasses[1] : null;

  return (
    <section ref={stageRef} className="lab-stage" aria-label="Free Sketch and Image Upload Lab">
      <div className="lab-grid">
        {/* LEFT COLUMN: Interactive Sketch Pad & Drag-and-Drop Image Upload */}
        <div className="lab-panel sketch-pad-card">
          <span className="card-pink-backing" aria-hidden="true" />
          <div className="card-face">
            {/* Toolbar */}
            <div className="pad-toolbar">
              <div className="pad-title-group">
                <span className="pad-step-tag">01</span>
                <h2 className="pad-heading">
                  SKETCH <span className="serif-accent">or</span> DROP
                </h2>
              </div>

              <div className="brush-group" role="group" aria-label="Brush thickness">
                {BRUSH_SIZES.map((b) => (
                  <button
                    key={b.id}
                    type="button"
                    className={`tool-chip ${brushWidth === b.width ? 'is-active' : ''}`}
                    onClick={() => setBrushWidth(b.width)}
                    data-cursor="action"
                    data-cursor-label={b.label}
                  >
                    {b.id}
                  </button>
                ))}
              </div>

              <div className="pad-actions">
                <button
                  type="button"
                  className="tool-btn"
                  onClick={handleUndo}
                  disabled={!hasContent}
                  data-cursor="action"
                  data-cursor-label="UNDO"
                >
                  UNDO
                </button>
                <button
                  type="button"
                  className="tool-btn btn-coral"
                  onClick={handleClear}
                  disabled={!hasContent}
                  data-cursor="action"
                  data-cursor-label="WIPE"
                >
                  CLEAR
                </button>
                <button
                  type="button"
                  className="tool-btn btn-indigo"
                  onClick={() => fileInputRef.current?.click()}
                  data-cursor="action"
                  data-cursor-label="UPLOAD"
                >
                  UPLOAD PNG
                </button>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  className="sr-only"
                  onChange={(e) => {
                    if (e.target.files?.[0]) {
                      processUploadedFile(e.target.files[0]);
                      e.target.value = '';
                    }
                  }}
                />
              </div>
            </div>

            {/* Interactive Drawing Canvas + File Dropzone */}
            <div
              className={`canvas-viewport ${isDraggingFile ? 'is-dragging' : ''}`}
              onDragOver={(e) => {
                e.preventDefault();
                setIsDraggingFile(true);
              }}
              onDragLeave={() => setIsDraggingFile(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDraggingFile(false);
                const file = e.dataTransfer.files?.[0];
                if (file) processUploadedFile(file);
              }}
            >
              <canvas
                ref={canvasRef}
                width={CANVAS_SIZE}
                height={CANVAS_SIZE}
                className="drawing-canvas"
                data-cursor="draw"
                onPointerDown={handlePointerDown}
                onPointerMove={handlePointerMove}
                onPointerUp={handlePointerUp}
                onPointerCancel={handlePointerUp}
              />

              {!hasContent && !isDraggingFile && (
                <div className="canvas-empty-hint" aria-hidden="true">
                  <StarburstDecal size={30} fill="#fc5c65" stroke="#0d0d0d" />
                  <p className="hint-headline">Draw one bold geometric shape</p>
                  <p className="hint-sub">
                    Circle · Triangle · Square · Star · Hexagon — or drag &amp; drop an image file
                  </p>
                </div>
              )}

              {isDraggingFile && (
                <div className="canvas-drop-overlay">
                  <span>DROP SKETCH IMAGE TO DECODE</span>
                </div>
              )}

              {uploadedName && (
                <span className="uploaded-file-pill" title={uploadedName}>
                  FILE: {uploadedName}
                </span>
              )}
            </div>

            {errorBanner && <div className="error-sticker">{errorBanner}</div>}

            {/* 1-Click Sample Shape Presets */}
            <div className="preset-strip">
              <span className="preset-label">QUICK TEST:</span>
              <div className="preset-buttons">
                {CLASSES.map((shape) => (
                  <button
                    key={shape}
                    type="button"
                    className="preset-chip"
                    onClick={() => drawSampleShape(shape)}
                    data-cursor="action"
                    data-cursor-label={`DRAW ${shape.toUpperCase()}`}
                  >
                    <ShapeGlyph shape={shape} size={15} stroke="#0d0d0d" strokeWidth={2.4} />
                    <span>{shape}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>
        </div>

        {/* RIGHT COLUMN: Live Verdict Stamp + 28x28 Tensor X-Ray + 5-Class Softmax Bars */}
        <div className="inspector-column">
          {/* Card A: Live Verdict Sticker Header */}
          <div className={`lab-panel verdict-card ${topWinner ? 'has-verdict' : ''}`}>
            <span className="card-indigo-backing" aria-hidden="true" />
            <div className="card-face verdict-face">
              <div className="verdict-top-row">
                <span className="pad-step-tag tag-indigo">02</span>
                <span className="verdict-kicker">LIVE NEURAL VERDICT</span>
              </div>

              {topWinner ? (
                <div className="verdict-main">
                  <div className="verdict-glyph-box">
                    <ShapeGlyph
                      shape={topWinner}
                      size={34}
                      fill="#ffd4dc"
                      stroke="#0d0d0d"
                      strokeWidth={2.5}
                    />
                  </div>
                  <div className="verdict-copy">
                    <div className="verdict-headline-row">
                      <span className="verdict-shape-name">{topWinner.toUpperCase()}</span>
                      <span className="verdict-conf-pill">{inference.confidence.toFixed(2)}%</span>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="verdict-idle-row">
                  <div className="verdict-glyph-box is-idle">
                    <StarburstDecal size={26} fill="#ffffff" stroke="#0d0d0d" />
                  </div>
                  <span className="verdict-idle-label">AWAITING SKETCH</span>
                </div>
              )}
            </div>
          </div>

          {/* Card B: Live 28x28 "What AI Sees" Tensor X-Ray + 5-Class Probability Bars */}
          <div className="lab-panel xray-bars-card">
            <span className="card-coral-backing" aria-hidden="true" />
            <div className="card-face xray-bars-face">
              {/* Left side of Inspector: 28x28 Tensor X-Ray Monitor */}
              <div className="xray-module">
                <div className="xray-header">
                  <span className="xray-title">28×28 X-RAY</span>
                  <div className="xray-toggles">
                    <button
                      type="button"
                      className={`mini-toggle ${showPixelGrid ? 'on' : ''}`}
                      onClick={() => setShowPixelGrid((v) => !v)}
                      data-cursor="action"
                      data-cursor-label="GRID"
                    >
                      GRID
                    </button>
                    <button
                      type="button"
                      className={`mini-toggle ${heatmapMode ? 'on' : ''}`}
                      onClick={() => setHeatmapMode((v) => !v)}
                      data-cursor="action"
                      data-cursor-label="HEAT"
                    >
                      HEAT
                    </button>
                  </div>
                </div>

                <div className="xray-screen-frame">
                  <canvas ref={xrayCanvasRef} className="xray-canvas" />
                </div>

                <div className="xray-telemetry">
                  <div className="tele-row">
                    <span>ACTIVE PX:</span>
                    <strong>{inference.stats.active_pixels} / 784</strong>
                  </div>
                  <div className="tele-row">
                    <span>FRAME FIT:</span>
                    <strong>26×26 CENTERED</strong>
                  </div>
                  <div className="tele-row">
                    <span>POLARITY:</span>
                    <strong>
                      {inference.polarity === 'transparent'
                        ? 'ALPHA → INK'
                        : inference.polarity === 'dark-bg-native'
                        ? 'DARK NATIVE'
                        : 'AUTO-INVERT'}
                    </strong>
                  </div>
                </div>
              </div>

              {/* Right side of Inspector: 5-Class Softmax Probability Bars */}
              <div className="bars-module">
                <div className="bars-header">
                  <span className="uncal-note">UNCALIBRATED %</span>
                </div>

                <div className="prob-bars-list">
                  {CLASSES.map((cls) => {
                    const score = inference.scores?.[cls] || 0;
                    const isTop = topWinner === cls && score > 0;
                    const isSecond = runnerUp === cls && score > 0;
                    return (
                      <div
                        key={cls}
                        className={`prob-row ${isTop ? 'is-winner' : ''} ${
                          isSecond ? 'is-runner' : ''
                        }`}
                      >
                        <div className="prob-label-row">
                          <span className="prob-class-info">
                            <ShapeGlyph
                              shape={cls}
                              size={15}
                              fill={isTop ? '#4600f9' : 'none'}
                              stroke="#0d0d0d"
                              strokeWidth={2.4}
                            />
                            <span className="prob-name">{cls.toUpperCase()}</span>
                          </span>
                          <span className="prob-pct">{score.toFixed(2)}%</span>
                        </div>
                        <div className="prob-track">
                          <div
                            ref={(el) => {
                              barRefs.current[cls] = el;
                            }}
                            className="prob-fill"
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
