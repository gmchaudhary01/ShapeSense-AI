import React, { useEffect, useRef, useState } from 'react';
import gsap from 'gsap';

/**
 * Custom FigJam / Design-Quiz Tactile Vector Cursor
 * Driven at 60fps+ with gsap.quickTo. Morphs contextually over buttons, dropzones, and the drawing pad.
 */
export default function CustomCursor() {
  const rootRef = useRef(null);
  const arrowRef = useRef(null);
  const nibRef = useRef(null);
  const [cursorState, setCursorState] = useState({
    visible: false,
    mode: 'default', // 'default' | 'action' | 'draw' | 'drop'
    label: 'AI',
    pressed: false,
  });

  useEffect(() => {
    // Only activate custom cursor on fine-pointer desktop devices
    const mediaQuery = window.matchMedia('(pointer: fine)');
    if (!mediaQuery.matches) return undefined;

    document.documentElement.classList.add('has-custom-cursor');
    const el = rootRef.current;
    if (!el) return undefined;

    const xTo = gsap.quickTo(el, 'x', { duration: 0.09, ease: 'power3.out' });
    const yTo = gsap.quickTo(el, 'y', { duration: 0.09, ease: 'power3.out' });

    const resolveTargetContext = (target) => {
      if (!target || !(target instanceof Element)) {
        return { mode: 'default', label: '' };
      }
      const tagged = target.closest('[data-cursor]');
      if (tagged) {
        const mode = tagged.getAttribute('data-cursor') || 'action';
        const label = tagged.getAttribute('data-cursor-label') || '';
        return { mode, label };
      }
      if (target.closest('button, a, label, [role="button"]')) {
        return { mode: 'action', label: 'CLICK' };
      }
      return { mode: 'default', label: '' };
    };

    const onPointerMove = (e) => {
      xTo(e.clientX);
      yTo(e.clientY);
      const ctx = resolveTargetContext(e.target);
      setCursorState((prev) => {
        if (prev.visible && prev.mode === ctx.mode && prev.label === ctx.label) {
          return prev;
        }
        return { ...prev, visible: true, mode: ctx.mode, label: ctx.label };
      });
    };

    const onPointerDown = () => {
      setCursorState((prev) => ({ ...prev, pressed: true }));
    };

    const onPointerUp = () => {
      setCursorState((prev) => ({ ...prev, pressed: false }));
    };

    const onMouseLeave = () => {
      setCursorState((prev) => ({ ...prev, visible: false }));
    };

    window.addEventListener('pointermove', onPointerMove, { passive: true });
    window.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('pointerup', onPointerUp);
    document.addEventListener('mouseleave', onMouseLeave);

    return () => {
      document.documentElement.classList.remove('has-custom-cursor');
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('pointerup', onPointerUp);
      document.removeEventListener('mouseleave', onMouseLeave);
    };
  }, []);

  useEffect(() => {
    if (!arrowRef.current || !nibRef.current) return;
    if (cursorState.mode === 'draw') {
      gsap.to(arrowRef.current, { scale: 0, opacity: 0, duration: 0.16, ease: 'power2.out' });
      gsap.to(nibRef.current, {
        scale: cursorState.pressed ? 0.82 : 1,
        opacity: 1,
        duration: 0.16,
        ease: 'back.out(2)',
      });
    } else {
      const targetScale = cursorState.pressed ? 0.86 : cursorState.mode === 'action' ? 1.14 : 1;
      const targetRotate = cursorState.mode === 'action' ? -8 : 0;
      gsap.to(arrowRef.current, {
        scale: targetScale,
        rotation: targetRotate,
        opacity: 1,
        duration: 0.18,
        ease: 'back.out(2.2)',
      });
      gsap.to(nibRef.current, { scale: 0, opacity: 0, duration: 0.14 });
    }
  }, [cursorState.mode, cursorState.pressed]);

  return (
    <div
      ref={rootRef}
      className={`custom-cursor ${cursorState.visible ? 'is-visible' : ''} mode-${cursorState.mode}`}
      aria-hidden="true"
    >
      {/* Crisp FigJam / Design-Quiz Vector Pointer + Hard 2D Offset */}
      <div ref={arrowRef} className="cursor-arrow-wrap">
        <svg width="34" height="36" viewBox="0 0 34 36" fill="none">
          {/* Hard 2D offset shadow */}
          <path
            d="M5 4 L29 15.5 L17.5 19.2 L12.5 31 Z"
            transform="translate(2.5, 2.5)"
            fill="#fc5c65"
            stroke="#0d0d0d"
            strokeWidth="1.8"
            strokeLinejoin="round"
          />
          {/* Crisp jet-black & indigo pointer face */}
          <path
            d="M5 4 L29 15.5 L17.5 19.2 L12.5 31 Z"
            fill={cursorState.mode === 'action' ? '#4600f9' : '#0d0d0d'}
            stroke="#ffffff"
            strokeWidth="2.2"
            strokeLinejoin="round"
          />
        </svg>
        {cursorState.label && (
          <span className={`cursor-tag ${cursorState.mode === 'action' ? 'tag-indigo' : 'tag-coral'}`}>
            {cursorState.label}
          </span>
        )}
      </div>

      {/* Precision Drawing Nib Crosshair Ring when hovering over the Sketch Pad */}
      <div ref={nibRef} className="cursor-draw-nib">
        <svg width="40" height="40" viewBox="0 0 40 40" fill="none">
          <circle
            cx="20"
            cy="20"
            r="14"
            fill="rgba(70, 0, 249, 0.08)"
            stroke="#0d0d0d"
            strokeWidth="2.4"
          />
          <circle cx="20" cy="20" r="3.2" fill="#fc5c65" stroke="#0d0d0d" strokeWidth="1.5" />
          <line x1="20" y1="1" x2="20" y2="8" stroke="#0d0d0d" strokeWidth="2" strokeLinecap="round" />
          <line x1="20" y1="32" x2="20" y2="39" stroke="#0d0d0d" strokeWidth="2" strokeLinecap="round" />
          <line x1="1" y1="20" x2="8" y2="20" stroke="#0d0d0d" strokeWidth="2" strokeLinecap="round" />
          <line x1="32" y1="20" x2="39" y2="20" stroke="#0d0d0d" strokeWidth="2" strokeLinecap="round" />
        </svg>
        <span className="cursor-nib-pill">{cursorState.pressed ? 'INKING' : 'SKETCH'}</span>
      </div>
    </div>
  );
}
