import React from 'react';
import { ScribbleAccent, ShapeGlyph } from './StickerVectors';

const SHAPES = ['circle', 'triangle', 'square', 'star', 'hexagon'];

export default function PersistentHud({ activeStage, onNavigate }) {
  const isLab = activeStage === 'lab';

  return (
    <>
      {/* TOP-LEFT: Slightly tilted monochrome ShapeSense wordmark sticker */}
      <header className="hud-corner hud-top-left">
        <button
          type="button"
          className="wordmark-sticker"
          onClick={() => onNavigate('title')}
          data-cursor="action"
          data-cursor-label={isLab ? 'HOME' : 'SHAPESENSE'}
          aria-label="Return to ShapeSense Title Screen"
        >
          <span className="wordmark-backing" aria-hidden="true" />
          <span className="wordmark-face">
            <span className="wordmark-icon" aria-hidden="true">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
                <polygon
                  points="12,2 21,8.5 17.6,19.5 6.4,19.5 3,8.5"
                  fill="#0d0d0d"
                />
                <circle cx="12" cy="11.5" r="3.2" fill="#ffffff" />
              </svg>
            </span>
            <span className="wordmark-text">
              <span className="wm-sans">Shape</span>
              <span className="wm-serif">Sense</span>
            </span>
            <span className="wordmark-ai-tag">AI</span>
          </span>
        </button>
      </header>

      {/* TOP-RIGHT: Only show BACK pill when inside Sketch Lab */}
      {isLab && (
        <nav className="hud-corner hud-top-right" aria-label="Navigation">
          <div className="hud-pill-cluster">
            <ScribbleAccent className="hud-scribble" color="#ffd4dc" strokeWidth={11} />
            <button
              type="button"
              className="stage-switch-btn is-lab"
              onClick={() => onNavigate('title')}
              data-cursor="action"
              data-cursor-label="BACK"
            >
              <span className="stage-switch-backing" aria-hidden="true" />
              <span className="stage-switch-face">← BACK</span>
            </button>
          </div>
        </nav>
      )}

      {/* BOTTOM-LEFT: 5 Target Shape Vocabulary Legend */}
      <div className="hud-corner hud-bottom-left">
        <div className="vocab-pill">
          <span className="vocab-label">5 SHAPES:</span>
          <div className="vocab-icons">
            {SHAPES.map((s) => (
              <span key={s} className="vocab-glyph" title={s.toUpperCase()}>
                <ShapeGlyph shape={s} size={16} stroke="#0d0d0d" strokeWidth={2.5} />
              </span>
            ))}
          </div>
        </div>
      </div>
    </>
  );
}
