import React from 'react';

/**
 * Jagged Cloud / Comic-Burst Sticker SVG behind Hero Display Word
 * Inspired by Design Quiz's coral jagged speech/cloud backing shape.
 */
export function JaggedCloudBacking({ className = '', fill = '#fc5c65', shadowFill = '#ffd4dc' }) {
  // Multi-lobe jagged comic cloud path inside a 420x170 viewBox
  const cloudPath =
    'M 38,88 L 16,62 L 48,46 L 42,18 L 84,28 L 106,6 L 146,24 L 182,5 L 216,25 L 258,7 L 286,28 L 332,12 L 348,40 L 392,34 L 382,68 L 408,92 L 376,114 L 390,146 L 344,142 L 322,164 L 278,146 L 242,165 L 204,146 L 166,164 L 132,144 L 88,160 L 72,134 L 26,140 L 42,108 Z';

  return (
    <svg
      className={className}
      viewBox="0 0 424 178"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
      preserveAspectRatio="none"
    >
      {/* Hard 2D pastel-pink shifted sticker backing */}
      <path
        d={cloudPath}
        transform="translate(9, 10)"
        fill={shadowFill}
        stroke="#0d0d0d"
        strokeWidth="3.5"
        strokeLinejoin="round"
      />
      {/* Primary Coral jagged cloud face */}
      <path
        d={cloudPath}
        fill={fill}
        stroke="#0d0d0d"
        strokeWidth="3.5"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/**
 * Scalloped / Gear 16-Tooth Sticker Badge SVG for the PLAY CTA Button
 * Features a shifted coral-pink 2D backing silhouette + crisp black stroke.
 */
export function ScallopedGearShape({
  size = 148,
  fill = '#4600f9',
  backingFill = '#ffb8c3',
  className = '',
}) {
  // Generate a smooth 14-lobe scalloped gear path mathematically
  const cx = 100;
  const cy = 100;
  const lobes = 14;
  const outerR = 86;
  const innerR = 73;
  const points = [];
  const totalSteps = lobes * 2;

  for (let i = 0; i < totalSteps; i++) {
    const angle = (i * Math.PI) / lobes;
    const r = i % 2 === 0 ? outerR : innerR;
    const x = (cx + r * Math.cos(angle)).toFixed(2);
    const y = (cy + r * Math.sin(angle)).toFixed(2);
    points.push({ x: Number(x), y: Number(y) });
  }

  // Build smooth quadratic closed curve through midpoints for tactile scalloped sticker teeth
  let d = '';
  for (let i = 0; i < points.length; i++) {
    const curr = points[i];
    const next = points[(i + 1) % points.length];
    const midX = ((curr.x + next.x) / 2).toFixed(2);
    const midY = ((curr.y + next.y) / 2).toFixed(2);
    if (i === 0) {
      const prev = points[points.length - 1];
      const startX = ((prev.x + curr.x) / 2).toFixed(2);
      const startY = ((prev.y + curr.y) / 2).toFixed(2);
      d += `M ${startX},${startY} `;
    }
    d += `Q ${curr.x},${curr.y} ${midX},${midY} `;
  }
  d += 'Z';

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 212 212"
      fill="none"
      className={className}
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      {/* Offset coral-pink 2D sticker shadow */}
      <path
        d={d}
        transform="translate(10, 10)"
        fill={backingFill}
        stroke="#0d0d0d"
        strokeWidth="3.5"
        strokeLinejoin="round"
      />
      {/* Main scalloped sticker face */}
      <path
        className="scallop-face"
        d={d}
        fill={fill}
        stroke="#0d0d0d"
        strokeWidth="3.5"
        strokeLinejoin="round"
      />
      {/* Inner dashed sticker ring */}
      <circle
        cx="100"
        cy="100"
        r="58"
        stroke="#ffffff"
        strokeOpacity="0.45"
        strokeWidth="2"
        strokeDasharray="6 6"
      />
    </svg>
  );
}

/**
 * Crisp Jet-Black / Accent Starburst Ornament
 */
export function StarburstDecal({ size = 44, fill = '#0d0d0d', stroke = 'none', className = '' }) {
  const cx = 50;
  const cy = 50;
  const spikes = 10;
  const outer = 46;
  const inner = 21;
  const coords = [];
  for (let i = 0; i < spikes * 2; i++) {
    const a = (i * Math.PI) / spikes - Math.PI / 2;
    const r = i % 2 === 0 ? outer : inner;
    coords.push(`${(cx + r * Math.cos(a)).toFixed(1)},${(cy + r * Math.sin(a)).toFixed(1)}`);
  }

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 100 100"
      className={className}
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <polygon
        points={coords.join(' ')}
        fill={fill}
        stroke={stroke}
        strokeWidth={stroke !== 'none' ? '4' : '0'}
        strokeLinejoin="round"
      />
    </svg>
  );
}

/**
 * Hand-drawn pastel-pink / black scribble loop behind HUD pills & stickers
 */
export function ScribbleAccent({ className = '', color = '#ffd4dc', strokeWidth = 9 }) {
  return (
    <svg
      className={className}
      viewBox="0 0 180 64"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <path
        d="M8 44 C 32 10, 62 56, 92 22 C 118 -4, 140 52, 172 18"
        stroke={color}
        strokeWidth={strokeWidth}
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/**
 * Clean geometric icon for each of the 5 recognized ShapeSense classes
 */
export function ShapeGlyph({ shape, size = 20, fill = 'none', stroke = '#0d0d0d', strokeWidth = 2.6 }) {
  switch (shape) {
    case 'circle':
      return (
        <svg width={size} height={size} viewBox="0 0 28 28" aria-hidden="true">
          <circle cx="14" cy="14" r="10" fill={fill} stroke={stroke} strokeWidth={strokeWidth} />
        </svg>
      );
    case 'triangle':
      return (
        <svg width={size} height={size} viewBox="0 0 28 28" aria-hidden="true">
          <polygon
            points="14,4 25,23 3,23"
            fill={fill}
            stroke={stroke}
            strokeWidth={strokeWidth}
            strokeLinejoin="round"
          />
        </svg>
      );
    case 'square':
      return (
        <svg width={size} height={size} viewBox="0 0 28 28" aria-hidden="true">
          <rect
            x="5"
            y="5"
            width="18"
            height="18"
            rx="2"
            fill={fill}
            stroke={stroke}
            strokeWidth={strokeWidth}
          />
        </svg>
      );
    case 'star':
      return (
        <svg width={size} height={size} viewBox="0 0 28 28" aria-hidden="true">
          <polygon
            points="14,2.8 17.4,10.1 25.4,11.1 19.5,16.6 21.0,24.5 14,20.6 7.0,24.5 8.5,16.6 2.6,11.1 10.6,10.1"
            fill={fill}
            stroke={stroke}
            strokeWidth={strokeWidth}
            strokeLinejoin="round"
          />
        </svg>
      );
    case 'hexagon':
      return (
        <svg width={size} height={size} viewBox="0 0 28 28" aria-hidden="true">
          <polygon
            points="14,3 24,8.5 24,19.5 14,25 4,19.5 4,8.5"
            fill={fill}
            stroke={stroke}
            strokeWidth={strokeWidth}
            strokeLinejoin="round"
          />
        </svg>
      );
    default:
      return null;
  }
}
