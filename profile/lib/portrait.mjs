import sharp from 'sharp';

function hexToRgb(hex) {
  const clean = hex.replace('#', '');
  return [
    parseInt(clean.slice(0, 2), 16),
    parseInt(clean.slice(2, 4), 16),
    parseInt(clean.slice(4, 6), 16)
  ];
}

function rgbToHex([r, g, b]) {
  const clamp = (v) => Math.max(0, Math.min(255, Math.round(v)));
  return '#' + [r, g, b].map((v) => clamp(v).toString(16).padStart(2, '0')).join('').toUpperCase();
}

function lerpColor(hexA, hexB, t) {
  const a = hexToRgb(hexA);
  const b = hexToRgb(hexB);
  return rgbToHex([
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t
  ]);
}

export function buildSevenShades(squares5) {
  const stops = squares5.slice(1);
  const shades = [];
  for (let i = 0; i < 7; i++) {
    const pos = (i / 6) * (stops.length - 1);
    const idx = Math.min(stops.length - 2, Math.floor(pos));
    const frac = pos - idx;
    shades.push(lerpColor(stops[idx], stops[idx + 1], frac));
  }
  return shades;
}

/**
 * High-res portrait processor with smooth wall/backdrop removal:
 * Handles both pure white backdrops and softly lit colored walls (with lighting gradients),
 * keeps hair/face/shoulders intact with zero white halo, and enhances facial feature clarity.
 */
export async function buildPortraitGrid(avatarPath, size = 40) {
  const sub = 6;
  const hi = size * sub; // 240x240

  const { data } = await sharp(avatarPath)
    .resize(hi, hi, {
      fit: 'cover',
      position: sharp.strategy.attention
    })
    .sharpen({ sigma: 1.2, m1: 1.2, m2: 2.0 })
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });

  // Sample left & right upper-middle borders (rows 15%..65%) to estimate wall/backdrop RGB cleanly
  const sampleR = [];
  const sampleG = [];
  const sampleB = [];
  for (let r = Math.floor(hi * 0.15); r < Math.floor(hi * 0.65); r++) {
    for (const c of [0, 1, 2, hi - 3, hi - 2, hi - 1]) {
      const o = (r * hi + c) * 3;
      sampleR.push(data[o]);
      sampleG.push(data[o + 1]);
      sampleB.push(data[o + 2]);
    }
  }
  sampleR.sort((a, b) => a - b);
  sampleG.sort((a, b) => a - b);
  sampleB.sort((a, b) => a - b);
  const bgR = sampleR[Math.floor(sampleR.length / 2)];
  const bgG = sampleG[Math.floor(sampleG.length / 2)];
  const bgB = sampleB[Math.floor(sampleB.length / 2)];
  const bgLum = 0.299 * bgR + 0.587 * bgG + 0.114 * bgB;

  const colorDist = (o, r, g, b) =>
    Math.hypot(data[o] - r, data[o + 1] - g, data[o + 2] - b);

  const isBg = new Uint8Array(hi * hi);
  const queue = new Int32Array(hi * hi);
  let qHead = 0;
  let qTail = 0;

  // Allow slightly wider wall gradient tolerance while stopping sharply at hair/skin edges
  const seedTol = 38;
  const globalTol = 62;
  const stepTol = 16;

  const trySeed = (idx) => {
    if (isBg[idx]) return;
    if (colorDist(idx * 3, bgR, bgG, bgB) <= seedTol) {
      isBg[idx] = 1;
      queue[qTail++] = idx;
    }
  };

  for (let c = 0; c < hi; c++) trySeed(c);
  for (let r = 0; r < Math.floor(hi * 0.85); r++) {
    trySeed(r * hi);
    trySeed(r * hi + (hi - 1));
  }

  while (qHead < qTail) {
    const idx = queue[qHead++];
    const r = Math.floor(idx / hi);
    const c = idx % hi;
    const oCur = idx * 3;
    const neighbors = [
      r > 0 ? idx - hi : -1,
      r < hi - 1 ? idx + hi : -1,
      c > 0 ? idx - 1 : -1,
      c < hi - 1 ? idx + 1 : -1
    ];
    for (const n of neighbors) {
      if (n < 0 || isBg[n]) continue;
      const nr = Math.floor(n / hi);
      const oN = n * 3;
      const tol = nr < hi * 0.26 ? 95 : globalTol;
      const sTol = nr < hi * 0.26 ? 26 : stepTol;
      if (
        colorDist(oN, bgR, bgG, bgB) <= tol &&
        colorDist(oN, data[oCur], data[oCur + 1], data[oCur + 2]) <= sTol
      ) {
        isBg[n] = 1;
        queue[qTail++] = n;
      }
    }
  }

  // Keep only the largest connected foreground component (removes disconnected wall frames in corners!)
  const bgRatio = qTail / (hi * hi);
  const useBgMask = bgRatio >= 0.08 && bgRatio <= 0.72;

  if (useBgMask) {
    const compId = new Int32Array(hi * hi);
    const compSizes = [0];
    let nextComp = 0;
    const bfs = new Int32Array(hi * hi);

    for (let i = 0; i < hi * hi; i++) {
      if (isBg[i] || compId[i] !== 0) continue;
      nextComp++;
      let h = 0;
      let t = 0;
      compId[i] = nextComp;
      bfs[t++] = i;
      while (h < t) {
        const cur = bfs[h++];
        const r = Math.floor(cur / hi);
        const c = cur % hi;
        const nb = [
          r > 0 ? cur - hi : -1,
          r < hi - 1 ? cur + hi : -1,
          c > 0 ? cur - 1 : -1,
          c < hi - 1 ? cur + 1 : -1
        ];
        for (const n of nb) {
          if (n >= 0 && !isBg[n] && compId[n] === 0) {
            compId[n] = nextComp;
            bfs[t++] = n;
          }
        }
      }
      compSizes.push(t);
    }

    let mainComp = 1;
    for (let k = 2; k <= nextComp; k++) {
      if (compSizes[k] > compSizes[mainComp]) mainComp = k;
    }
    for (let i = 0; i < hi * hi; i++) {
      if (!isBg[i] && compId[i] !== mainComp) {
        isBg[i] = 1;
      }
    }

    // 1px fringe cleanup around hair/wall boundary
    const dilated = new Uint8Array(isBg);
    for (let r = 1; r < hi - 1; r++) {
      for (let c = 1; c < hi - 1; c++) {
        const idx = r * hi + c;
        if (isBg[idx]) continue;
        if (isBg[idx - 1] || isBg[idx + 1] || isBg[idx - hi] || isBg[idx + hi]) {
          const o = idx * 3;
          const lum = 0.299 * data[o] + 0.587 * data[o + 1] + 0.114 * data[o + 2];
          if (Math.abs(lum - bgLum) < 55) {
            dilated[idx] = 1;
          }
        }
      }
    }
    isBg.set(dilated);
  }

  // Downsample foreground-only subpixels into 40x40 luminance grid
  const rawLum = Array.from({ length: size }, () => Array(size).fill(-1));
  const fgValues = [];

  for (let gr = 0; gr < size; gr++) {
    const r0 = Math.floor((gr / size) * hi);
    const r1 = Math.max(r0 + 1, Math.floor(((gr + 1) / size) * hi));
    for (let gc = 0; gc < size; gc++) {
      const c0 = Math.floor((gc / size) * hi);
      const c1 = Math.max(c0 + 1, Math.floor(((gc + 1) / size) * hi));

      let sumLum = 0;
      let fgCount = 0;
      let totalCount = 0;

      for (let r = r0; r < r1 && r < hi; r++) {
        for (let c = c0; c < c1 && c < hi; c++) {
          const idx = r * hi + c;
          totalCount++;
          if (useBgMask && isBg[idx]) continue;
          const o = idx * 3;
          const lum = 0.32 * data[o] + 0.56 * data[o + 1] + 0.12 * data[o + 2];
          sumLum += lum;
          fgCount++;
        }
      }

      if (useBgMask && fgCount < totalCount * 0.4) {
        rawLum[gr][gc] = -1;
      } else {
        const avg = fgCount > 0 ? sumLum / fgCount : 0;
        rawLum[gr][gc] = avg;
        fgValues.push(avg);
      }
    }
  }

  // Gentle 3x3 unsharp mask on foreground cells for crisp eyes, nose, and lips
  const sharpLum = rawLum.map((row) => [...row]);
  for (let r = 1; r < size - 1; r++) {
    for (let c = 1; c < size - 1; c++) {
      const center = rawLum[r][c];
      if (center < 0) continue;
      let sum = 0;
      let cnt = 0;
      for (let dr = -1; dr <= 1; dr++) {
        for (let dc = -1; dc <= 1; dc++) {
          if (dr === 0 && dc === 0) continue;
          const v = rawLum[r + dr][c + dc];
          if (v >= 0) {
            sum += v;
            cnt++;
          }
        }
      }
      if (cnt >= 4) {
        const avgNeighbor = sum / cnt;
        sharpLum[r][c] = Math.max(0, Math.min(255, center + (center - avgNeighbor) * 0.6));
      }
    }
  }

  fgValues.sort((a, b) => a - b);
  const pLow = fgValues[Math.floor(fgValues.length * 0.02)] ?? 0;
  const pHigh = fgValues[Math.floor(fgValues.length * 0.98)] ?? 255;
  const range = Math.max(1, pHigh - pLow);

  const grid = Array.from({ length: size }, () => Array(size).fill(0));
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      const v = sharpLum[r][c];
      if (v < 0) {
        grid[r][c] = 0;
      } else {
        const clamped = Math.max(0, Math.min(1, (v - pLow) / range));
        const curved = Math.pow(clamped, 0.92);
        const darkness = 1 - curved;
        grid[r][c] = Math.max(1, Math.min(7, 1 + Math.floor(darkness * 6.999)));
      }
    }
  }

  return grid;
}
