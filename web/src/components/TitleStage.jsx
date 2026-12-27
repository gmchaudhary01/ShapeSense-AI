import React, { useRef } from 'react';
import gsap from 'gsap';
import { useGSAP } from '@gsap/react';
import {
  JaggedCloudBacking,
  ScallopedGearShape,
  ScribbleAccent,
  ShapeGlyph,
  StarburstDecal,
} from './StickerVectors';

gsap.registerPlugin(useGSAP);

export default function TitleStage({ onLaunchLab }) {
  const containerRef = useRef(null);
  const gearWrapRef = useRef(null);

  useGSAP(
    () => {
      const tl = gsap.timeline({ defaults: { ease: 'back.out(1.75)' } });

      tl.from('.hero-cloud-word', {
        scale: 0.72,
        opacity: 0,
        rotation: -9,
        duration: 0.65,
      })
        .from(
          '.hero-serif-row',
          {
            y: 34,
            opacity: 0,
            duration: 0.6,
          },
          '-=0.38'
        )
        .from(
          '.hero-subtitle',
          {
            y: 20,
            opacity: 0,
            duration: 0.5,
            ease: 'power3.out',
          },
          '-=0.32'
        )
        .from(
          '.play-scallop-btn',
          {
            scale: 0.5,
            opacity: 0,
            rotation: -24,
            duration: 0.68,
            ease: 'elastic.out(1, 0.6)',
          },
          '-=0.28'
        )
        .from(
          '.floating-sticker',
          {
            scale: 0,
            opacity: 0,
            rotation: () => gsap.utils.random(-35, 35),
            stagger: 0.06,
            duration: 0.55,
          },
          '-=0.55'
        );

      // Continuous tactile ambient rotation on starbursts and scalloped gear rim
      gsap.to('.spin-slow', {
        rotation: 360,
        duration: 24,
        repeat: -1,
        ease: 'none',
      });

      gsap.to('.float-bob', {
        y: 'random(-8, 8)',
        rotation: '+=random(-5, 5)',
        duration: 'random(2.4, 3.6)',
        repeat: -1,
        yoyo: true,
        ease: 'sine.inOut',
        stagger: 0.2,
      });

      // Subtle mouse parallax across floating geometric stickers
      const stickers = gsap.utils.toArray('.floating-sticker');
      const onMove = (e) => {
        const nx = (e.clientX / window.innerWidth - 0.5) * 2;
        const ny = (e.clientY / window.innerHeight - 0.5) * 2;
        stickers.forEach((el, idx) => {
          const depth = ((idx % 3) + 1) * 9;
          gsap.to(el, {
            x: nx * depth,
            y: ny * depth,
            duration: 0.55,
            ease: 'power2.out',
            overwrite: 'auto',
          });
        });
      };

      window.addEventListener('pointermove', onMove, { passive: true });
      return () => window.removeEventListener('pointermove', onMove);
    },
    { scope: containerRef }
  );

  const handleLaunchClick = () => {
    // Tactile punch transition before switching stage
    gsap.to(containerRef.current, {
      scale: 0.96,
      opacity: 0,
      duration: 0.26,
      ease: 'power2.in',
      onComplete: onLaunchLab,
    });
  };

  return (
    <section ref={containerRef} className="title-stage" aria-label="ShapeSense Title Screen">
      {/* Floating Neo-Brutalist Geometric Stickers on the Graph-Grid Artboard */}
      <div className="floating-stickers-layer" aria-hidden="true">
        <div className="floating-sticker sticker-pos-1 float-bob">
          <div className="shape-chip chip-pink">
            <ShapeGlyph shape="star" size={30} fill="#fc5c65" stroke="#0d0d0d" strokeWidth={2.4} />
          </div>
        </div>
        <div className="floating-sticker sticker-pos-2 float-bob">
          <div className="shape-chip chip-indigo">
            <ShapeGlyph shape="hexagon" size={30} fill="#ffffff" stroke="#0d0d0d" strokeWidth={2.4} />
          </div>
        </div>
        <div className="floating-sticker sticker-pos-3 float-bob">
          <div className="shape-chip chip-white">
            <ShapeGlyph shape="triangle" size={28} fill="#ffd4dc" stroke="#0d0d0d" strokeWidth={2.4} />
          </div>
        </div>
        <div className="floating-sticker sticker-pos-4 float-bob">
          <div className="shape-chip chip-butter">
            <ShapeGlyph shape="circle" size={28} fill="#4600f9" stroke="#0d0d0d" strokeWidth={2.4} />
          </div>
        </div>
        <div className="floating-sticker sticker-pos-5 float-bob">
          <div className="shape-chip chip-mint">
            <ShapeGlyph shape="square" size={26} fill="#ffffff" stroke="#0d0d0d" strokeWidth={2.4} />
          </div>
        </div>
        <div className="floating-sticker sticker-star-left">
          <StarburstDecal size={46} fill="#0d0d0d" className="spin-slow" />
        </div>
        <div className="floating-sticker sticker-star-right">
          <StarburstDecal size={38} fill="#4600f9" stroke="#0d0d0d" className="spin-slow" />
        </div>
      </div>

      {/* Centerpiece Mixed-Register Hero Lockup */}
      <div className="hero-lockup">
        <h1 className="hero-headline">
          {/* Row 1: "Shape" set over the Jagged Coral (#fc5c65) Cloud/Speech Sticker */}
          <span className="hero-cloud-word">
            <JaggedCloudBacking className="hero-cloud-svg" fill="#fc5c65" shadowFill="#ffd4dc" />
            <span className="cloud-display-text">Shape</span>
          </span>

          {/* Row 2: Mixed-register Editorial Serif Italic "Sense" + Electric Indigo Sticker Badge */}
          <span className="hero-serif-row">
            <span className="serif-italic-word">Sense</span>
            <span className="indigo-vision-badge">
              <span className="badge-backing" aria-hidden="true" />
              <span className="badge-face">STUDIO</span>
            </span>
          </span>
        </h1>

        <p className="hero-subtitle">
          Draw freehand or drop any sketch onto the graph artboard.
        </p>

        {/* Tactile Scalloped / Gear PLAY Sticker CTA over shifted Coral-Pink backing */}
        <div className="hero-cta-zone" ref={gearWrapRef}>
          <ScribbleAccent className="cta-scribble-bg" color="#ffd4dc" strokeWidth={13} />
          <button
            type="button"
            className="play-scallop-btn"
            onClick={handleLaunchClick}
            data-cursor="action"
            data-cursor-label="LET'S DRAW!"
          >
            <ScallopedGearShape
              size={156}
              fill="#4600f9"
              backingFill="#fc5c65"
              className="play-scallop-svg"
            />
            <span className="play-btn-content">
              <svg width="24" height="26" viewBox="0 0 24 26" fill="none" aria-hidden="true">
                <polygon
                  points="4,3 22,13 4,23"
                  fill="#ffffff"
                  stroke="#0d0d0d"
                  strokeWidth="2.5"
                  strokeLinejoin="round"
                />
              </svg>
              <span className="play-btn-label">START</span>
              <span className="play-btn-sub">SKETCH LAB</span>
            </span>
          </button>
        </div>
      </div>
    </section>
  );
}
