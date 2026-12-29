/**
 * tabletop_pbr_detail.js — Photo-Coupled 2K White Oak, Board Slate/Beech, Room Surfaces,
 * Contact AO, Vehicle Secondary Materials & Box-Truck Flush Windshield Builder.
 *
 * Strictly zero network requests (`Origin: null` safe), deterministic seeded PRNG,
 * explicit linear mipmaps + anisotropy on every DataTexture, zero bit-shift pore blocks.
 */

import * as THREE from "three";

function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clampByte(v) {
  return v < 0 ? 0 : v > 255 ? 255 : v | 0;
}

function makeCanvas(w, h) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return c;
}

function configTex(tex, { isSrgb = false, repeat = true, aniso = 8, flipY = true } = {}) {
  tex.colorSpace = isSrgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.flipY = flipY;
  tex.wrapS = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.wrapT = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.anisotropy = Math.max(1, aniso || 1);
  tex.needsUpdate = true;
  return tex;
}

/**
 * Tileable bilinear 2D value-noise grid helper (fast, smooth, zero bit-shift blocks).
 */
function createValueNoise2D(gridSize, seed) {
  const mask = gridSize - 1;
  const rng = mulberry32(seed);
  const g = new Float32Array(gridSize * gridSize);
  for (let i = 0; i < g.length; i++) g[i] = rng();
  return function sample(x, y) {
    const xi = Math.floor(x);
    const yi = Math.floor(y);
    const fx = x - xi;
    const fy = y - yi;
    const sx = fx * fx * (3.0 - 2.0 * fx);
    const sy = fy * fy * (3.0 - 2.0 * fy);
    const x0 = xi & mask;
    const x1 = (xi + 1) & mask;
    const y0 = (yi & mask) * gridSize;
    const y1 = ((yi + 1) & mask) * gridSize;
    const n00 = g[y0 + x0];
    const n10 = g[y0 + x1];
    const n01 = g[y1 + x0];
    const n11 = g[y1 + x1];
    return (n00 + (n10 - n00) * sx) * (1.0 - sy) + (n01 + (n11 - n01) * sx) * sy;
  };
}

function buildSobelNormalFromHeight(height, W, H, strength, wrap = true) {
  const normal = new Uint8Array(W * H * 4);
  const wm = W - 1;
  const hm = H - 1;
  for (let y = 0; y < H; y++) {
    const ym = wrap ? (y - 1) & hm : Math.max(0, y - 1);
    const yp = wrap ? (y + 1) & hm : Math.min(hm, y + 1);
    const rm = ym * W;
    const rc = y * W;
    const rp = yp * W;
    for (let x = 0; x < W; x++) {
      const xm = wrap ? (x - 1) & wm : Math.max(0, x - 1);
      const xp = wrap ? (x + 1) & wm : Math.min(wm, x + 1);
      const tl = height[rm + xm];
      const tc = height[rm + x];
      const tr = height[rm + xp];
      const ml = height[rc + xm];
      const mr = height[rc + xp];
      const bl = height[rp + xm];
      const bc = height[rp + x];
      const br = height[rp + xp];
      const gx = (tr + 2.0 * mr + br - tl - 2.0 * ml - bl) * strength;
      const gy = (bl + 2.0 * bc + br - tl - 2.0 * tc - tr) * strength;
      const invLen = 1.0 / Math.sqrt(gx * gx + gy * gy + 1.0);
      const idx = (rc + x) << 2;
      normal[idx] = clampByte((0.5 - gx * invLen * 0.5) * 255.0);
      normal[idx + 1] = clampByte((0.5 + gy * invLen * 0.5) * 255.0);
      normal[idx + 2] = clampByte((0.5 + invLen * 0.5) * 255.0);
      normal[idx + 3] = 255;
    }
  }
  return normal;
}

/**
 * 2048x2048 Photo-Coupled Wide-Plank Scandinavian Pale White-Oak PBR Suite.
 * Samples clean horizontal interior bands of `tex_pale_white_oak_v3.jpg` into 4 wide solid-oak
 * planks (8 planks across the table at vScale=2.0), adds smooth continuous anti-aliased open pores,
 * subtle cathedral-grain depth, per-plank warm/pale tone shifts, and soft beveled V-groove joints.
 */
export function buildPhotoCoupledWhiteOakSuite(oakImgTex, maxAniso = 16) {
  const W = 2048;
  const H = 2048;
  const numPlanks = 4;
  const plankH = H / numPlanks;
  const rng = mulberry32(0x20270a9);

  // 1. Compose clean 2048x2048 base albedo canvas from photo oak strips
  const baseCanvas = makeCanvas(W, H);
  const ctx = baseCanvas.getContext("2d");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.fillStyle = "#dfd0b9";
  ctx.fillRect(0, 0, W, H);

  const img = oakImgTex && oakImgTex.image && oakImgTex.image.width >= 64 ? oakImgTex.image : null;
  // Clean interior band Y offsets inside tex_pale_white_oak_v3.jpg (1024px tall, ~10 slats)
  // chosen to stay strictly inside each slat and avoid pre-baked slat borders
  const bandRanges = [
    [0.06, 0.145],
    [0.24, 0.34],
    [0.44, 0.535],
    [0.71, 0.805],
  ];
  const plankWarmShift = [
    [7.0, 4.0, -0.5],
    [-8.0, -6.2, -3.5],
    [3.8, 4.2, 4.8],
    [-4.8, -3.0, 0.8],
  ];

  for (let p = 0; p < numPlanks; p++) {
    const py = p * plankH;
    if (img) {
      const iw = img.width;
      const ih = img.height;
      const [v0, v1] = bandRanges[p];
      const sy = Math.round(v0 * ih);
      const sh = Math.max(24, Math.round((v1 - v0) * ih));
      const xShift = Math.floor(rng() * W);
      const flipY = p % 2 === 1;
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, py, W, plankH);
      ctx.clip();
      // Tile seamlessly horizontally across 2x width with mirrored wrap to eliminate any X seam
      for (let rep = -1; rep <= 2; rep++) {
        const dx = rep * W - xShift;
        const mirrorX = (rep & 1) !== 0;
        ctx.save();
        ctx.translate(dx + (mirrorX ? W : 0), py + (flipY ? plankH : 0));
        ctx.scale(mirrorX ? -1 : 1, flipY ? -1 : 1);
        ctx.drawImage(img, 0, sy, iw, sh, 0, 0, W + 2, plankH + 2);
        ctx.restore();
      }
      ctx.restore();
    } else {
      ctx.fillStyle = p % 2 === 0 ? "#e2d3bc" : "#d9c8ae";
      ctx.fillRect(0, py, W, plankH);
    }

    // Subtle organic longitudinal cathedral tonal sweep per plank
    const grad = ctx.createLinearGradient(0, py, W, py);
    const a1 = 0.02 + rng() * 0.025;
    const a2 = 0.02 + rng() * 0.02;
    grad.addColorStop(0.0, `rgba(176, 148, 114, ${a1.toFixed(3)})`);
    grad.addColorStop(0.35 + rng() * 0.25, `rgba(255, 250, 242, ${a2.toFixed(3)})`);
    grad.addColorStop(1.0, `rgba(176, 148, 114, ${a1.toFixed(3)})`);
    ctx.fillStyle = grad;
    ctx.fillRect(0, py, W, plankH);

    // Organic fine anti-aliased horizontal wood fibers (smooth strokes, zero pixel blocks)
    ctx.lineCap = "round";
    for (let f = 0; f < 520; f++) {
      const fy = py + 5 + rng() * (plankH - 10);
      const fx = rng() * W;
      const flen = 110 + rng() * 580;
      const dark = rng() > 0.34;
      ctx.strokeStyle = dark
        ? `rgba(128, 100, 68, ${(0.048 + rng() * 0.072).toFixed(3)})`
        : `rgba(252, 246, 236, ${(0.035 + rng() * 0.052).toFixed(3)})`;
      ctx.lineWidth = 0.9 + rng() * 2.1;
      ctx.beginPath();
      const wave = (rng() - 0.5) * 8.0;
      ctx.moveTo(fx, fy);
      ctx.quadraticCurveTo(fx + flen * 0.5, fy + wave, fx + flen, fy);
      ctx.stroke();
      if (fx + flen > W) {
        ctx.beginPath();
        ctx.moveTo(fx - W, fy);
        ctx.quadraticCurveTo(fx - W + flen * 0.5, fy + wave, fx - W + flen, fy);
        ctx.stroke();
      }
    }

    // Soft organic tapered cathedral arch grain inside each wide plank
    for (let c = 0; c < 5; c++) {
      const cx = rng() * W;
      const cy = py + plankH * (0.24 + rng() * 0.52);
      const rx = 280 + rng() * 520;
      const ry = 26 + rng() * 92;
      ctx.strokeStyle = `rgba(136, 106, 72, ${(0.068 + rng() * 0.055).toFixed(3)})`;
      ctx.lineWidth = 1.8 + rng() * 2.6;
      for (let ring = 0; ring < 4; ring++) {
        const s = 0.44 + ring * 0.24;
        ctx.beginPath();
        ctx.ellipse(cx, cy, rx * s, ry * s, 0, 0, Math.PI * 2);
        ctx.stroke();
        if (cx + rx * s > W) {
          ctx.beginPath();
          ctx.ellipse(cx - W, cy, rx * s, ry * s, 0, 0, Math.PI * 2);
          ctx.stroke();
        }
        if (cx - rx * s < 0) {
          ctx.beginPath();
          ctx.ellipse(cx + W, cy, rx * s, ry * s, 0, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
    }
  }

  // 2. Smooth anti-aliased open-oak-pore overlay canvas (single-channel height contribution)
  const poreCanvas = makeCanvas(W, H);
  const pctx = poreCanvas.getContext("2d");
  pctx.fillStyle = "#000000";
  pctx.fillRect(0, 0, W, H);
  pctx.lineCap = "round";
  for (let i = 0; i < 6500; i++) {
    const px = rng() * W;
    const py = rng() * H;
    const localY = (py % plankH) / plankH;
    if (localY < 0.014 || localY > 0.986) continue;
    const len = 4 + rng() * 22;
    const alpha = 0.08 + rng() * 0.28;
    pctx.strokeStyle = `rgba(255, 255, 255, ${alpha.toFixed(3)})`;
    pctx.lineWidth = 0.65 + rng() * 1.15;
    const drift = (rng() - 0.5) * 1.1;
    pctx.beginPath();
    pctx.moveTo(px, py);
    pctx.lineTo(px + len, py + drift);
    pctx.stroke();
  }

  // 3. Extract pixels & lift gently to clean airy pale Scandinavian white oak (no muddy yellow-grey)
  const srcData = ctx.getImageData(0, 0, W, H).data;
  const poreData = pctx.getImageData(0, 0, W, H).data;
  const albedo = new Uint8Array(W * H * 4);
  const orm = new Uint8Array(W * H * 4);
  const height = new Float32Array(W * H);
  const heightU8 = new Uint8Array(W * H);

  for (let y = 0; y < H; y++) {
    const pIdx = Math.min(numPlanks - 1, (y / plankH) | 0);
    const localY = y - pIdx * plankH;
    const seamDist = Math.min(localY, plankH - 1 - localY);
    // Smooth 5.5px half-width cabinetmaker micro-bevel V-groove
    let seamDepth = 0.0;
    if (seamDist < 5.5) {
      const t = 1.0 - seamDist / 5.5;
      seamDepth = t * t * (1.25 - 0.25 * t);
    }
    // Tiny subtle bright shoulder highlight right outside the groove
    const shoulder = seamDist >= 5.0 && seamDist < 8.5 ? 1.0 - Math.abs(seamDist - 6.6) / 1.9 : 0.0;
    const [wr, wg, wb] = plankWarmShift[pIdx];
    const rowOff = y * W;

    for (let x = 0; x < W; x++) {
      const pix = rowOff + x;
      const idx = pix << 2;
      const sr = srcData[idx];
      const sg = srcData[idx + 1];
      const sb = srcData[idx + 2];
      // Expand organic grain contrast around measured photo mean (~203.6, 178.4, 142.5, std ~6.5)
      // into true warm pale Scandinavian white oak (lit luma ~174-184, std ~9.5-11, pops behind linen napkin!)
      const lum = (sr * 0.299 + sg * 0.587 + sb * 0.114) / 255.0;
      const pore = poreData[idx] / 255.0;

      let r = 211.0 + (sr - 203.0) * 1.92 + wr + shoulder * 5.0 - pore * 22.0 - seamDepth * 52.0;
      let g = 191.0 + (sg - 178.0) * 1.88 + wg + shoulder * 4.5 - pore * 20.5 - seamDepth * 49.0;
      let b = 161.0 + (sb - 142.0) * 1.80 + wb + shoulder * 4.0 - pore * 18.5 - seamDepth * 44.0;

      albedo[idx] = clampByte(r);
      albedo[idx + 1] = clampByte(g);
      albedo[idx + 2] = clampByte(b);
      albedo[idx + 3] = 255;

      const hVal = Math.max(
        0.02,
        Math.min(1.0, 0.72 + (lum - 0.72) * 0.56 - pore * 0.30 - seamDepth * 0.66)
      );
      height[pix] = hVal;
      heightU8[pix] = clampByte(hVal * 255.0);

      const ao = Math.max(0.42, Math.min(1.0, 1.0 - pore * 0.20 - seamDepth * 0.52));
      // Natural satin hardwax-oil white oak: 0.48..0.60 on flat grain, 0.68..0.74 in pores/seams
      const rgh = Math.max(
        0.46,
        Math.min(0.74, 0.53 + (0.72 - lum) * 0.24 + pore * 0.18 + seamDepth * 0.20)
      );
      orm[idx] = clampByte(ao * 255.0);
      orm[idx + 1] = clampByte(rgh * 255.0);
      orm[idx + 2] = 0;
      orm[idx + 3] = 255;
    }
  }

  const normal = buildSobelNormalFromHeight(height, W, H, 1.55, true);

  const albedoTex = configTex(new THREE.DataTexture(albedo, W, H, THREE.RGBAFormat), {
    isSrgb: true,
    aniso: maxAniso,
  });
  const normalTex = configTex(new THREE.DataTexture(normal, W, H, THREE.RGBAFormat), {
    isSrgb: false,
    aniso: maxAniso,
  });
  const ormTex = configTex(new THREE.DataTexture(orm, W, H, THREE.RGBAFormat), {
    isSrgb: false,
    aniso: maxAniso,
  });
  const heightTex = new THREE.DataTexture(heightU8, W, H, THREE.RedFormat);
  heightTex.unpackAlignment = 1;
  configTex(heightTex, { isSrgb: false, aniso: maxAniso });

  return { albedoTex, normalTex, ormTex, heightTex };
}

/**
 * 1024x1024 Matte-Satin Wide-Plank Oak Floor Suite (`roughnessMap` in 0.66..0.82, zero glare).
 */
export function buildMatteOakFloorSuite(oakImgTex, maxAniso = 8) {
  const S = 1024;
  const c = makeCanvas(S, S);
  const ctx = c.getContext("2d");
  const rc = makeCanvas(S, S);
  const rctx = rc.getContext("2d");

  ctx.fillStyle = "#d2be9f";
  ctx.fillRect(0, 0, S, S);
  rctx.fillStyle = "#bababa"; // ~0.73 roughness
  rctx.fillRect(0, 0, S, S);

  const img = oakImgTex && oakImgTex.image && oakImgTex.image.width >= 64 ? oakImgTex.image : null;
  const planks = 6;
  const ph = S / planks;
  const rng = mulberry32(0xf1004202);

  for (let i = 0; i < planks; i++) {
    const py = i * ph;
    if (img) {
      const sy = Math.round(((i * 0.17 + 0.06) % 0.78) * img.height);
      const sh = Math.round(0.11 * img.height);
      const ox = Math.floor(rng() * S);
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, py, S, ph);
      ctx.clip();
      ctx.globalAlpha = 0.78;
      ctx.drawImage(img, 0, sy, img.width, sh, -ox, py, S, ph);
      ctx.drawImage(img, 0, sy, img.width, sh, S - ox, py, S, ph);
      ctx.restore();
    }
    const tone = (rng() - 0.5) * 0.10;
    ctx.fillStyle = tone > 0 ? `rgba(242, 226, 200, ${tone.toFixed(3)})` : `rgba(156, 130, 96, ${(-tone).toFixed(3)})`;
    ctx.fillRect(0, py, S, ph);

    // Subtle soft matte plank roughness variation (0.68..0.80)
    const rByte = clampByte((0.73 + (rng() - 0.5) * 0.10) * 255);
    rctx.fillStyle = `rgb(${rByte},${rByte},${rByte})`;
    rctx.fillRect(0, py, S, ph);

    // Soft plank seam
    const sg = ctx.createLinearGradient(0, py - 2.5, 0, py + 2.5);
    sg.addColorStop(0.0, "rgba(92, 74, 52, 0)");
    sg.addColorStop(0.5, "rgba(82, 64, 44, 0.34)");
    sg.addColorStop(1.0, "rgba(92, 74, 52, 0)");
    ctx.fillStyle = sg;
    ctx.fillRect(0, py - 2.5, S, 5.0);

    rctx.fillStyle = "rgb(220,220,220)"; // ~0.86 inside seam
    rctx.fillRect(0, py - 1.5, S, 3.0);
  }

  // Gentle grain micro-roughness streaks
  for (let i = 0; i < 900; i++) {
    const x = rng() * S;
    const y = rng() * S;
    const w = 18 + rng() * 90;
    rctx.fillStyle = rng() > 0.5 ? "rgba(218,218,218,0.18)" : "rgba(168,168,168,0.16)";
    rctx.fillRect(x, y, w, 1.5);
  }

  const map = configTex(new THREE.CanvasTexture(c), { isSrgb: true, aniso: maxAniso });
  map.repeat.set(4.5, 4.5);
  const roughnessMap = configTex(new THREE.CanvasTexture(rc), { isSrgb: false, aniso: maxAniso });
  roughnessMap.repeat.set(4.5, 4.5);
  return { map, roughnessMap };
}

/**
 * 512x512 Warm Scandinavian Off-White Limewash Plaster PBR Suite.
 */
export function buildLimewashPlasterTextures(maxAniso = 8) {
  const S = 512;
  const n1 = createValueNoise2D(6, 0x11aa01);
  const n2 = createValueNoise2D(16, 0x11aa02);
  const n3 = createValueNoise2D(40, 0x11aa03);
  const n4 = createValueNoise2D(128, 0x11aa04);

  const albedo = new Uint8Array(S * S * 4);
  const rough = new Uint8Array(S * S * 4);
  const height = new Float32Array(S * S);

  for (let y = 0; y < S; y++) {
    const v = y / S;
    for (let x = 0; x < S; x++) {
      const u = x / S;
      // Soft cross-brushed matte Scandinavian mineral limewash clouding (legible std ~3.5-6 in close-ups)
      const strokeA = n2(u * 16 + v * 4, v * 16 * 0.65);
      const strokeB = n3(u * 40 - v * 6, v * 40 * 0.82);
      const cloud = n1(u * 6, v * 6) * 0.44 + strokeA * 0.30 + strokeB * 0.18 + n4(u * 128, v * 128) * 0.08;
      const d = (cloud - 0.5) * 48.0;
      const pix = y * S + x;
      const idx = pix << 2;
      albedo[idx] = clampByte(236 + d);
      albedo[idx + 1] = clampByte(231 + d * 0.96);
      albedo[idx + 2] = clampByte(223 + d * 0.90);
      albedo[idx + 3] = 255;
      height[pix] = cloud;
      const rb = clampByte((0.86 + (0.5 - cloud) * 0.18) * 255);
      rough[idx] = rb;
      rough[idx + 1] = rb;
      rough[idx + 2] = rb;
      rough[idx + 3] = 255;
    }
  }
  const normal = buildSobelNormalFromHeight(height, S, S, 1.15, true);
  const map = configTex(new THREE.DataTexture(albedo, S, S, THREE.RGBAFormat), { isSrgb: true, aniso: maxAniso });
  const roughnessMap = configTex(new THREE.DataTexture(rough, S, S, THREE.RGBAFormat), { isSrgb: false, aniso: maxAniso });
  const normalMap = configTex(new THREE.DataTexture(normal, S, S, THREE.RGBAFormat), { isSrgb: false, aniso: maxAniso });
  for (const t of [map, roughnessMap, normalMap]) t.repeat.set(5, 3.5);
  return { map, roughnessMap, normalMap };
}

/**
 * Shared honed-charcoal 6x6 slate deck PBR suite:
 *  - Calibrated to render at sRGB ~50..62 (never crushed black — keeps dark cars separated!)
 *  - Single-pass composited grid mask -> mathematically ZERO double-blended `+` intersection hotspots!
 *  - 512x512 mipmapped cleavage normal, 1024x1024 coupled roughness (0.52..0.76), 1024x1024 inner-wall AO.
 */
export function buildUpgradedBoardSlateSuite(BOARD6, maxAniso = 16) {
  const S = 2048;
  const SLATE_UV_HALF = 7.5;
  const SLATE_UV_SPAN = SLATE_UV_HALF * 2.0;
  const innerHalf = BOARD6.innerHalf;
  const wxToPx = (wx, sz = S) => ((wx + SLATE_UV_HALF) / SLATE_UV_SPAN) * sz;
  const wzToPy = (wz, sz = S) => ((wz + SLATE_UV_HALF) / SLATE_UV_SPAN) * sz;

  const canvas = makeCanvas(S, S);
  const ctx = canvas.getContext("2d");
  // Calibrated honed-charcoal base (#424852) paired with explicit envMapIntensity=0.30 & compact PMREM
  // so 01/07 read true charcoal (lit sRGB ~66-76) and 08 AI top-down stays strictly in [54, 70] (never < 50).
  ctx.fillStyle = "#424852";
  ctx.fillRect(0, 0, S, S);

  // Rich organic quarried-slate mineral clouding
  const rng = mulberry32(0x64642029);
  for (let i = 0; i < 620; i++) {
    const cx = rng() * S;
    const cy = rng() * S;
    const r = 24 + rng() * 115;
    const bright = rng() > 0.48;
    const g = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
    g.addColorStop(
      0,
      bright ? `rgba(92, 100, 114, ${(0.045 + rng() * 0.048).toFixed(3)})` : `rgba(38, 44, 52, ${(0.045 + rng() * 0.048).toFixed(3)})`
    );
    g.addColorStop(1, "rgba(66, 72, 82, 0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();
  }

  // Delicate forked natural mineral quartz hairline veins
  ctx.save();
  ctx.lineCap = "round";
  for (const [x0, y0, cx1, cy1, cx2, cy2, x1, y1, alpha, lw] of [
    [0.06, 0.14, 0.32, 0.27, 0.56, 0.42, 0.94, 0.69, 0.055, 2.2],
    [0.44, 0.35, 0.54, 0.24, 0.69, 0.18, 0.88, 0.12, 0.036, 1.4],
    [0.12, 0.78, 0.34, 0.66, 0.58, 0.72, 0.86, 0.58, 0.040, 1.6],
  ]) {
    ctx.strokeStyle = `rgba(182, 190, 202, ${alpha})`;
    ctx.lineWidth = lw;
    ctx.beginPath();
    ctx.moveTo(S * x0, S * y0);
    ctx.bezierCurveTo(S * cx1, S * cy1, S * cx2, S * cy2, S * x1, S * y1);
    ctx.stroke();
  }
  ctx.restore();

  // Fine mineral honed grain tile
  const gt = makeCanvas(256, 256);
  const gctx = gt.getContext("2d");
  const imgData = gctx.createImageData(256, 256);
  const gd = imgData.data;
  for (let i = 0; i < gd.length; i += 4) {
    const n = (rng() - 0.5) * 18;
    const v = clampByte(66 + n);
    gd[i] = v;
    gd[i + 1] = clampByte(v + 6);
    gd[i + 2] = clampByte(v + 15);
    gd[i + 3] = 76;
  }
  gctx.putImageData(imgData, 0, 0);
  ctx.fillStyle = ctx.createPattern(gt, "repeat");
  ctx.fillRect(0, 0, S, S);

  // Subtle exit lip bevel highlight at F3
  const exitTopPy = wzToPy(BOARD6.exitZMin);
  const exitBotPy = wzToPy(BOARD6.exitZMax);
  const bevelStartPx = wxToPx(BOARD6.bevelStartX);
  const bevelEndPx = wxToPx(BOARD6.bevelEndX);
  const lipGrad = ctx.createLinearGradient(bevelStartPx - 6, 0, bevelEndPx + 4, 0);
  lipGrad.addColorStop(0.0, "rgba(255, 250, 240, 0)");
  lipGrad.addColorStop(0.18, "rgba(222, 218, 210, 0.14)");
  lipGrad.addColorStop(0.60, "rgba(38, 43, 51, 0.08)");
  lipGrad.addColorStop(1.0, "rgba(18, 21, 26, 0.26)");
  ctx.fillStyle = lipGrad;
  ctx.fillRect(bevelStartPx - 6, exitTopPy - 6, bevelEndPx - bevelStartPx + 14, exitBotPy - exitTopPy + 12);

  // Single-pass grid mask (opaque white -> composited once -> ZERO double-blend `+` hotspots!)
  const maskCanvas = makeCanvas(S, S);
  const mctx = maskCanvas.getContext("2d");
  const gridInset = 0.06;
  const gLeft = wxToPx(-innerHalf + gridInset);
  const gRight = wxToPx(innerHalf - gridInset);
  const gTop = wzToPy(-innerHalf + gridInset);
  const gBot = wzToPy(innerHalf - gridInset);
  const throatGuideEndPx = wxToPx(BOARD6.bevelStartX - 0.10);
  const exitRowTopZ = -innerHalf + BOARD6.exitRow * BOARD6.cellSize;
  const exitRowBotZ = exitRowTopZ + BOARD6.cellSize;

  mctx.strokeStyle = "#ffffff";
  mctx.lineCap = "butt";
  mctx.lineWidth = 2.6;
  mctx.beginPath();
  for (let k = 1; k < BOARD6.gridSize; k++) {
    const px = wxToPx(-innerHalf + k * BOARD6.cellSize);
    mctx.moveTo(px, gTop);
    mctx.lineTo(px, gBot);
    const py = wzToPy(-innerHalf + k * BOARD6.cellSize);
    const endX = k === BOARD6.exitRow || k === BOARD6.exitRow + 1 ? throatGuideEndPx : gRight;
    mctx.moveTo(gLeft, py);
    mctx.lineTo(endX, py);
  }
  // Outer perimeter inset border (open at F3 exit)
  mctx.moveTo(gRight, gTop);
  mctx.lineTo(gLeft, gTop);
  mctx.lineTo(gLeft, gBot);
  mctx.lineTo(gRight, gBot);
  mctx.moveTo(gRight, gTop);
  mctx.lineTo(gRight, wzToPy(exitRowTopZ));
  mctx.moveTo(gRight, wzToPy(exitRowBotZ));
  mctx.lineTo(gRight, gBot);
  mctx.stroke();

  // Dark recessed engraved groove offset (1.4px toward NW shadow edge)
  const darkMask = makeCanvas(S, S);
  const dmctx = darkMask.getContext("2d");
  dmctx.drawImage(maskCanvas, 0, 0);
  dmctx.globalCompositeOperation = "source-in";
  dmctx.fillStyle = "#0e1116";
  dmctx.fillRect(0, 0, S, S);
  ctx.save();
  ctx.globalAlpha = 0.42;
  ctx.drawImage(darkMask, -1.5, -1.5);
  // Soft warm-ivory inlaid hairline composited in a single pass
  const ivoryMask = makeCanvas(S, S);
  const imctx = ivoryMask.getContext("2d");
  imctx.drawImage(maskCanvas, 0, 0);
  imctx.globalCompositeOperation = "source-in";
  imctx.fillStyle = "#ece6da";
  imctx.fillRect(0, 0, S, S);
  ctx.globalAlpha = 0.46;
  ctx.drawImage(ivoryMask, 0, 0);
  ctx.restore();

  // Crisp silk-screened/engraved triple East exit chevrons (`>>>`) at F3
  const exitCenterPy = wzToPy(BOARD6.cellToLocalZ(BOARD6.exitRow, 1));
  ctx.save();
  ctx.strokeStyle = "rgba(244, 232, 206, 0.56)";
  ctx.lineWidth = 3.6;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (const cxWorld of [5.42, 5.94, 6.46]) {
    const cx = wxToPx(cxWorld);
    ctx.beginPath();
    ctx.moveTo(cx - 9, exitCenterPy - 24);
    ctx.lineTo(cx + 9, exitCenterPy);
    ctx.lineTo(cx - 9, exitCenterPy + 24);
    ctx.stroke();
  }
  ctx.restore();

  // Subtle baked perimeter edge darkening in albedo (paired with dedicated aoMap below)
  const xMinPx = wxToPx(-innerHalf);
  const xMaxPx = wxToPx(innerHalf);
  const zMinPy = wzToPy(-innerHalf);
  const zMaxPy = wzToPy(innerHalf);
  const paintEdge = (targetCtx, x0, y0, x1, y1, rx, ry, rw, rh, a0, col = "10,13,17") => {
    const g = targetCtx.createLinearGradient(x0, y0, x1, y1);
    g.addColorStop(0, `rgba(${col}, ${a0})`);
    g.addColorStop(0.45, `rgba(${col}, ${(a0 * 0.36).toFixed(3)})`);
    g.addColorStop(1, `rgba(${col}, 0)`);
    targetCtx.fillStyle = g;
    targetCtx.fillRect(rx, ry, rw, rh);
  };
  const aoSpan = 42;
  paintEdge(ctx, xMinPx, 0, xMinPx + aoSpan, 0, xMinPx - 8, zMinPy - 8, aoSpan + 8, zMaxPy - zMinPy + 16, 0.32);
  paintEdge(ctx, 0, zMinPy, 0, zMinPy + aoSpan, xMinPx - 8, zMinPy - 8, xMaxPx - xMinPx + 16, aoSpan + 8, 0.32);
  paintEdge(ctx, 0, zMaxPy, 0, zMaxPy - aoSpan, xMinPx - 8, zMaxPy - aoSpan, xMaxPx - xMinPx + 16, aoSpan + 8, 0.32);
  paintEdge(ctx, xMaxPx, 0, xMaxPx - aoSpan, 0, xMaxPx - aoSpan, zMinPy - 8, aoSpan + 8, exitTopPy - zMinPy + 8, 0.32);
  paintEdge(ctx, xMaxPx, 0, xMaxPx - aoSpan, 0, xMaxPx - aoSpan, exitBotPy, aoSpan + 8, zMaxPy - exitBotPy + 8, 0.32);

  // Coupled 1024x1024 Roughness map (0.62..0.80 honed slate mottling + matte 0.86 grooves)
  const RS = 1024;
  const rn1 = createValueNoise2D(16, 0x51a701);
  const rn2 = createValueNoise2D(64, 0x51a702);
  const rCanvas = makeCanvas(RS, RS);
  const rctx = rCanvas.getContext("2d");
  const rImg = rctx.createImageData(RS, RS);
  for (let y = 0; y < RS; y++) {
    const v = y / RS;
    for (let x = 0; x < RS; x++) {
      const u = x / RS;
      const m = rn1(u * 16, v * 16) * 0.65 + rn2(u * 64, v * 64) * 0.35;
      const rb = clampByte((0.62 + m * 0.18) * 255);
      const idx = (y * RS + x) << 2;
      rImg.data[idx] = rb;
      rImg.data[idx + 1] = rb;
      rImg.data[idx + 2] = rb;
      rImg.data[idx + 3] = 255;
    }
  }
  rctx.putImageData(rImg, 0, 0);
  rctx.save();
  rctx.globalAlpha = 0.55;
  rctx.drawImage(maskCanvas, 0, 0, RS, RS);
  rctx.restore();

  // Dedicated 1024x1024 inner-wall & corner crevice aoMap
  const aoCanvas = makeCanvas(RS, RS);
  const actx = aoCanvas.getContext("2d");
  actx.fillStyle = "#ffffff";
  actx.fillRect(0, 0, RS, RS);
  const ax0 = wxToPx(-innerHalf, RS);
  const ax1 = wxToPx(innerHalf, RS);
  const az0 = wzToPy(-innerHalf, RS);
  const az1 = wzToPy(innerHalf, RS);
  const ae0 = wzToPy(BOARD6.exitZMin, RS);
  const ae1 = wzToPy(BOARD6.exitZMax, RS);
  const aspan = 44;
  paintEdge(actx, ax0, 0, ax0 + aspan, 0, ax0 - 6, az0 - 6, aspan + 6, az1 - az0 + 12, 0.58, "0,0,0");
  paintEdge(actx, 0, az0, 0, az0 + aspan, ax0 - 6, az0 - 6, ax1 - ax0 + 12, aspan + 6, 0.58, "0,0,0");
  paintEdge(actx, 0, az1, 0, az1 - aspan, ax0 - 6, az1 - aspan, ax1 - ax0 + 12, aspan + 6, 0.58, "0,0,0");
  paintEdge(actx, ax1, 0, ax1 - aspan, 0, ax1 - aspan, az0 - 6, aspan + 6, ae0 - az0 + 6, 0.58, "0,0,0");
  paintEdge(actx, ax1, 0, ax1 - aspan, 0, ax1 - aspan, ae1, aspan + 6, az1 - ae1 + 6, 0.58, "0,0,0");
  // Slight groove crevice darkening in AO
  actx.save();
  actx.globalAlpha = 0.24;
  actx.drawImage(darkMask, 0, 0, RS, RS);
  actx.restore();

  // 512x512 Mipmapped honed-slate riven cleavage normal map (LinearMipmapLinearFilter!)
  const NS = 512;
  const sn1 = createValueNoise2D(16, 0x51a711);
  const sn2 = createValueNoise2D(64, 0x51a712);
  const sn3 = createValueNoise2D(128, 0x51a713);
  const sh = new Float32Array(NS * NS);
  for (let y = 0; y < NS; y++) {
    const v = y / NS;
    for (let x = 0; x < NS; x++) {
      const u = x / NS;
      sh[y * NS + x] =
        sn1(u * 16 + v * 4, v * 16) * 0.50 +
        sn2(u * 64, v * 64) * 0.32 +
        sn3(u * 128, v * 128) * 0.18;
    }
  }
  const sNorm = buildSobelNormalFromHeight(sh, NS, NS, 0.72, true);
  const normalMap = configTex(new THREE.DataTexture(sNorm, NS, NS, THREE.RGBAFormat), {
    isSrgb: false,
    aniso: maxAniso,
  });
  normalMap.repeat.set(5, 5);

  const map = configTex(new THREE.CanvasTexture(canvas), { isSrgb: true, repeat: false, aniso: maxAniso });
  const roughnessMap = configTex(new THREE.CanvasTexture(rCanvas), { isSrgb: false, repeat: false, aniso: maxAniso });
  const aoMap = configTex(new THREE.CanvasTexture(aoCanvas), { isSrgb: false, repeat: false, aniso: maxAniso });
  aoMap.channel = 0;

  return { map, normalMap, roughnessMap, aoMap };
}

/**
 * 2048x2048 Mitered Steamed-Beechwood 6x6 Frame PBR Suite:
 *  - Rotates `tex_beech_wood.jpg` 90° so grain runs LENGTHWISE along all 4 rails into the 45° miters!
 *  - Top/bottom frame occupies UV [0.04, 0.96]; unused center [0.15, 0.85] x [0.22, 0.78] stores
 *    a clean horizontal grain-only band for all vertical side walls & F3 end-cuts (zero streaking!).
 *  - Clean single 45° miter joinery (no faint X marks), crisp recessed laser-etched A..F / 1..6.
 */
export const BEECH_UV_LAYOUT = {
  pad: 0.04,
  span: 0.92,
  outerHalf: 7.42,
  sideU0: 0.16,
  sideU1: 0.84,
  sideV0: 0.24,
  sideV1: 0.76,
};

export function buildUpgradedBoardBeechSuite(beechImgTex, BOARD6, maxAniso = 16) {
  const S = 2048;
  const { pad, span, outerHalf } = BEECH_UV_LAYOUT;
  const wxToPx = (wx, sz = S) => (pad + ((wx + outerHalf) / (outerHalf * 2.0)) * span) * sz;
  const wzToPy = (wz, sz = S) => (pad + ((wz + outerHalf) / (outerHalf * 2.0)) * span) * sz;

  // Build 512x512 horizontal-grain steamed European beech tile (rotate vertical source image 90°!)
  // Warmed & deepened ~12-14% with richer medullary rays & longitudinal fiber contrast vs smooth source photo
  const tile = makeCanvas(512, 512);
  const tctx = tile.getContext("2d");
  tctx.fillStyle = "#c9a478";
  tctx.fillRect(0, 0, 512, 512);
  if (beechImgTex && beechImgTex.image && beechImgTex.image.width >= 32) {
    tctx.save();
    tctx.translate(256, 256);
    tctx.rotate(Math.PI * 0.5); // vertical source grain -> horizontal grain!
    tctx.globalAlpha = 0.68;
    tctx.drawImage(beechImgTex.image, -256, -256, 512, 512);
    tctx.restore();
    // Warm honey-steamed balance (clearly separates from pale white-oak tabletop)
    tctx.fillStyle = "rgba(176, 134, 88, 0.36)";
    tctx.fillRect(0, 0, 512, 512);
  }
  const rng = mulberry32(0xbee66099);
  // Subtle fine longitudinal steamed-beech growth fibers
  tctx.lineCap = "round";
  for (let i = 0; i < 420; i++) {
    const fx = rng() * 512;
    const fy = rng() * 512;
    const fw = 55 + rng() * 210;
    tctx.strokeStyle =
      rng() > 0.38
        ? `rgba(122, 84, 48, ${(0.06 + rng() * 0.085).toFixed(3)})`
        : `rgba(244, 224, 194, ${(0.05 + rng() * 0.065).toFixed(3)})`;
    tctx.lineWidth = 0.8 + rng() * 1.4;
    tctx.beginPath();
    tctx.moveTo(fx, fy);
    tctx.quadraticCurveTo(fx + fw * 0.5, fy + (rng() - 0.5) * 3.0, fx + fw, fy);
    tctx.stroke();
    if (fx + fw > 512) {
      tctx.beginPath();
      tctx.moveTo(fx - 512, fy);
      tctx.lineTo(fx - 512 + fw, fy);
      tctx.stroke();
    }
  }
  // Characteristic short steamed-beech medullary ray flecks along horizontal grain
  for (let i = 0; i < 2800; i++) {
    const fx = rng() * 512;
    const fy = rng() * 512;
    const fw = 5 + rng() * 20;
    const fh = 0.9 + rng() * 1.9;
    tctx.fillStyle =
      rng() > 0.24
        ? `rgba(116, 80, 46, ${(0.14 + rng() * 0.16).toFixed(3)})`
        : `rgba(244, 226, 198, ${(0.07 + rng() * 0.10).toFixed(3)})`;
    tctx.fillRect(fx, fy, fw, fh);
    if (fx + fw > 512) tctx.fillRect(fx - 512, fy, fw, fh);
  }

  const canvas = makeCanvas(S, S);
  const ctx = canvas.getContext("2d");
  const paintTiledGrain = (rotated90 = false, tint = null) => {
    ctx.save();
    if (rotated90) {
      ctx.translate(S * 0.5, S * 0.5);
      ctx.rotate(Math.PI * 0.5);
      ctx.translate(-S * 0.5, -S * 0.5);
    }
    ctx.fillStyle = ctx.createPattern(tile, "repeat");
    ctx.fillRect(0, 0, S, S);
    if (tint) {
      ctx.fillStyle = tint;
      ctx.fillRect(0, 0, S, S);
    }
    ctx.restore();
  };

  // North & South quadrants: horizontal grain along X
  paintTiledGrain(false, "rgba(255, 246, 232, 0.04)");

  // West & East quadrants: clip to left & right 45° miter triangles -> vertical grain along Z
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.lineTo(S * 0.5, S * 0.5);
  ctx.lineTo(0, S);
  ctx.closePath();
  ctx.moveTo(S, 0);
  ctx.lineTo(S * 0.5, S * 0.5);
  ctx.lineTo(S, S);
  ctx.closePath();
  ctx.clip();
  paintTiledGrain(true, "rgba(164, 128, 90, 0.055)"); // subtle natural cross-grain luminance contrast
  ctx.restore();

  // Fill unused interior center rectangle [0.13..0.87] with clean horizontal grain-only beech
  // for vertical side walls & F3 end-cuts (zero miter seam crossing, zero dragged lettering!)
  ctx.save();
  ctx.beginPath();
  ctx.rect(S * 0.13, S * 0.13, S * 0.74, S * 0.74);
  ctx.clip();
  paintTiledGrain(false, "rgba(202, 168, 126, 0.04)");
  ctx.restore();

  const outerMinPx = wxToPx(-outerHalf);
  const outerMaxPx = wxToPx(outerHalf);
  const innerMinPx = wxToPx(-BOARD6.innerHalf);
  const innerMaxPx = wxToPx(BOARD6.innerHalf);

  // Clean single 45° cabinetmaker miter join seam (leaving tiny clearance right on the brass pin)
  ctx.save();
  ctx.strokeStyle = "rgba(74, 49, 26, 0.44)";
  ctx.lineWidth = 2.0;
  for (const [x0, y0, x1, y1] of [
    [outerMinPx, outerMinPx, innerMinPx, innerMinPx],
    [outerMaxPx, outerMinPx, innerMaxPx, innerMinPx],
    [outerMinPx, outerMaxPx, innerMinPx, innerMaxPx],
    [outerMaxPx, outerMaxPx, innerMaxPx, innerMaxPx],
  ]) {
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();
  }
  ctx.restore();

  // Separate etch mask canvas for recessed normal bevel, matte roughness, and crisp AO
  const etchCanvas = makeCanvas(S, S);
  const ectx = etchCanvas.getContext("2d");
  ectx.strokeStyle = "#ffffff";
  ectx.fillStyle = "#ffffff";
  ectx.lineCap = "round";
  ectx.lineWidth = 2.8;

  // Clean intentional laser-etched stall divider notches along inner rail edge
  const tickIn = 0.06;
  const tickOut = 0.21;
  for (let k = 1; k < BOARD6.gridSize; k++) {
    const wc = -BOARD6.innerHalf + k * BOARD6.cellSize;
    const p = wxToPx(wc);
    ectx.beginPath();
    ectx.moveTo(p, wzToPy(-BOARD6.innerHalf - tickOut));
    ectx.lineTo(p, wzToPy(-BOARD6.innerHalf - tickIn));
    ectx.moveTo(p, wzToPy(BOARD6.innerHalf + tickIn));
    ectx.lineTo(p, wzToPy(BOARD6.innerHalf + tickOut));
    ectx.moveTo(wxToPx(-BOARD6.innerHalf - tickOut), p);
    ectx.lineTo(wxToPx(-BOARD6.innerHalf - tickIn), p);
    if (k !== BOARD6.exitRow && k !== BOARD6.exitRow + 1) {
      ectx.moveTo(wxToPx(BOARD6.innerHalf + tickIn), p);
      ectx.lineTo(wxToPx(BOARD6.innerHalf + tickOut), p);
    }
    ectx.stroke();
  }

  // CNC Laser-Engraved Column Letters (A..F) & Row Numbers (1..6) — bold & crisp for Race View & AI!
  const railCenter = (BOARD6.innerHalf + outerHalf) * 0.5;
  ectx.font = "700 58px 'EditorialSans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ectx.textAlign = "center";
  ectx.textBaseline = "middle";
  ectx.lineWidth = 1.9;
  ectx.lineJoin = "round";
  const drawGlyph = (txt, gx, gy) => {
    ectx.strokeText(txt, gx, gy);
    ectx.fillText(txt, gx, gy);
  };
  for (let c = 0; c < BOARD6.gridSize; c++) {
    const letter = BOARD6.colLetters[c];
    const cx = wxToPx(BOARD6.cellToLocalX(c, 1));
    drawGlyph(letter, cx, wzToPy(-railCenter));
    drawGlyph(letter, cx, wzToPy(railCenter));
  }
  for (let r = 0; r < BOARD6.gridSize; r++) {
    const numStr = String(r + 1);
    const cy = wzToPy(BOARD6.cellToLocalZ(r, 1));
    drawGlyph(numStr, wxToPx(-railCenter), cy);
    if (r !== BOARD6.exitRow) {
      drawGlyph(numStr, wxToPx(railCenter), cy);
    }
  }

  // Composite subtle sunlit bevel highlight + deep roasted-umber laser burn onto albedo
  const hiMask = makeCanvas(S, S);
  const hmctx = hiMask.getContext("2d");
  hmctx.drawImage(etchCanvas, 0, 0);
  hmctx.globalCompositeOperation = "source-in";
  hmctx.fillStyle = "#fff5e4";
  hmctx.fillRect(0, 0, S, S);

  const burnMask = makeCanvas(S, S);
  const bmctx = burnMask.getContext("2d");
  bmctx.drawImage(etchCanvas, 0, 0);
  bmctx.globalCompositeOperation = "source-in";
  bmctx.fillStyle = "#100803";
  bmctx.fillRect(0, 0, S, S);

  ctx.save();
  ctx.globalAlpha = 0.18;
  ctx.drawImage(hiMask, 1.2, 1.2);
  ctx.globalAlpha = 0.98;
  ctx.drawImage(burnMask, 0, 0);
  ctx.restore();

  // Derive 1024x1024 coupled normal, roughness (0.42..0.58 wood, 0.86 laser etch), and AO
  const MS = 1024;
  const colSmall = makeCanvas(MS, MS);
  colSmall.getContext("2d").drawImage(canvas, 0, 0, MS, MS);
  const colD = colSmall.getContext("2d").getImageData(0, 0, MS, MS).data;

  const etchSmall = makeCanvas(MS, MS);
  etchSmall.getContext("2d").drawImage(etchCanvas, 0, 0, MS, MS);
  const etchD = etchSmall.getContext("2d").getImageData(0, 0, MS, MS).data;

  const hArr = new Float32Array(MS * MS);
  const rArr = new Uint8Array(MS * MS * 4);
  const aoArr = new Uint8Array(MS * MS * 4);

  for (let i = 0; i < MS * MS; i++) {
    const idx = i << 2;
    const lum = (colD[idx] * 0.3 + colD[idx + 1] * 0.59 + colD[idx + 2] * 0.11) / 255.0;
    const etch = etchD[idx + 3] / 255.0;
    hArr[i] = 0.72 + (lum - 0.74) * 0.38 - etch * 0.45;
    const rVal = Math.min(0.90, 0.46 + (0.76 - lum) * 0.24 + etch * 0.38);
    const rb = clampByte(rVal * 255);
    rArr[idx] = rb;
    rArr[idx + 1] = rb;
    rArr[idx + 2] = rb;
    rArr[idx + 3] = 255;
    const ab = clampByte(Math.max(0.56, 1.0 - etch * 0.32) * 255);
    aoArr[idx] = ab;
    aoArr[idx + 1] = ab;
    aoArr[idx + 2] = ab;
    aoArr[idx + 3] = 255;
  }
  const nArr = buildSobelNormalFromHeight(hArr, MS, MS, 1.15, false);

  const map = configTex(new THREE.CanvasTexture(canvas), { isSrgb: true, repeat: false, aniso: maxAniso });
  const normalMap = configTex(new THREE.DataTexture(nArr, MS, MS, THREE.RGBAFormat), { isSrgb: false, repeat: false, aniso: maxAniso });
  const roughnessMap = configTex(new THREE.DataTexture(rArr, MS, MS, THREE.RGBAFormat), { isSrgb: false, repeat: false, aniso: maxAniso });
  const aoMap = configTex(new THREE.DataTexture(aoArr, MS, MS, THREE.RGBAFormat), { isSrgb: false, repeat: false, aniso: maxAniso });
  aoMap.channel = 0;

  return { map, normalMap, roughnessMap, aoMap };
}

/**
 * Tight, crisp multi-layer contact AO decals for vehicles (rounded-rect core + 4 tire patches)
 * and dual boards (tight warm-umber crevice hugging all 4 frame edges, including lit N/W sides),
 * plus a soft Gaussian-blurred dining-table floor shadow texture.
 */
export function buildUpgradedContactShadowTextures() {
  // 1. Vehicle 256x512 (tight under-chassis rounded-rect + 4 dark tire contact patches)
  const vw = 256;
  const vh = 512;
  const vc = makeCanvas(vw, vh);
  const vctx = vc.getContext("2d");
  // Soft outer ambient skirt
  vctx.save();
  vctx.translate(vw * 0.5, vh * 0.5);
  vctx.scale(1.0, vh / vw);
  const outer = vctx.createRadialGradient(0, 0, vw * 0.16, 0, 0, vw * 0.49);
  outer.addColorStop(0.0, "rgba(8, 10, 14, 0.34)");
  outer.addColorStop(0.62, "rgba(8, 10, 14, 0.16)");
  outer.addColorStop(1.0, "rgba(8, 10, 14, 0.0)");
  vctx.fillStyle = outer;
  vctx.beginPath();
  vctx.arc(0, 0, vw * 0.49, 0, Math.PI * 2);
  vctx.fill();
  vctx.restore();

  // Layered tight rounded-rect under-chassis core (hugs chassis width ~0.82, length ~0.86)
  for (let k = 0; k < 8; k++) {
    const px = 22 + k * 4.5;
    const py = 28 + k * 6.0;
    vctx.fillStyle = "rgba(6, 8, 12, 0.11)";
    vctx.beginPath();
    vctx.roundRect(px, py, vw - px * 2, vh - py * 2, Math.max(14, 42 - k * 3));
    vctx.fill();
  }

  // 4 sharp dark tire-patch contact dots (even visible on the lit side of every tire!)
  for (const [tx, ty] of [
    [0.24, 0.24],
    [0.76, 0.24],
    [0.24, 0.76],
    [0.76, 0.76],
  ]) {
    vctx.save();
    vctx.translate(vw * tx, vh * ty);
    vctx.scale(1.0, 1.9);
    const tg = vctx.createRadialGradient(0, 0, 2, 0, 0, 22);
    tg.addColorStop(0.0, "rgba(3, 4, 7, 0.88)");
    tg.addColorStop(0.55, "rgba(3, 4, 7, 0.44)");
    tg.addColorStop(1.0, "rgba(3, 4, 7, 0.0)");
    vctx.fillStyle = tg;
    vctx.beginPath();
    vctx.arc(0, 0, 22, 0, Math.PI * 2);
    vctx.fill();
    vctx.restore();
  }
  const vehicleContactTex = configTex(new THREE.CanvasTexture(vc), { isSrgb: true, repeat: false, aniso: 8 });

  // 2. Board 512x512 (board is 14.84u inside 17.04u plane -> exact edge inset = 1.10/17.04 = 6.45% = 33px)
  const bs = 512;
  const bc = makeCanvas(bs, bs);
  const bctx = bc.getContext("2d");
  // Soft outer penumbra skirt fading from 6px to 33px
  for (let k = 0; k < 14; k++) {
    const t = k / 13;
    const pad = 6 + t * 26;
    const a = 0.018 + t * t * 0.065;
    bctx.fillStyle = `rgba(22, 16, 10, ${a.toFixed(4)})`;
    bctx.beginPath();
    bctx.roundRect(pad, pad, bs - pad * 2, bs - pad * 2, Math.max(8, 22 - k));
    bctx.fill();
  }
  // Razor-tight dark crevice hugging the exact beechwood outer perimeter (31..35px, firm on lit N/W edges)
  bctx.strokeStyle = "rgba(10, 7, 4, 0.80)";
  bctx.lineWidth = 5.6;
  bctx.beginPath();
  bctx.roundRect(32, 32, bs - 64, bs - 64, 9);
  bctx.stroke();
  const boardAoTex = configTex(new THREE.CanvasTexture(bc), { isSrgb: true, repeat: false, aniso: 8 });

  // 3. Soft dining-table floor shadow decal (256x256, large morning-window penumbra for 52u drop)
  const fs = 256;
  const fc = makeCanvas(fs, fs);
  const fctx = fc.getContext("2d");
  for (let k = 0; k < 18; k++) {
    const t = k / 17;
    const pad = 8 + t * 28;
    const a = 0.016 + t * 0.042;
    fctx.fillStyle = `rgba(28, 26, 28, ${a.toFixed(4)})`;
    fctx.beginPath();
    fctx.roundRect(pad, pad, fs - pad * 2, fs - pad * 2, Math.max(10, 32 - k));
    fctx.fill();
  }
  const tableFloorShadowTex = configTex(new THREE.CanvasTexture(fc), { isSrgb: true, repeat: false, aniso: 4 });

  return { vehicleContactTex, boardAoTex, tableFloorShadowTex };
}

/**
 * 256x256 Mipmapped Metallic Flake Normal Map (LinearMipmapLinearFilter, zero NearestFilter aliasing).
 */
export function buildMetallicFlakeNormalMapV2(maxAniso = 8) {
  const size = 256;
  const data = new Uint8Array(size * size * 4);
  const rng = mulberry32(0x51a7e2);
  for (let i = 0; i < size * size; i++) {
    const r1 = (rng() - 0.5) * 0.36;
    const r2 = (rng() - 0.5) * 0.36;
    const idx = i << 2;
    data[idx] = clampByte((0.5 + r1 * 0.5) * 255);
    data[idx + 1] = clampByte((0.5 + r2 * 0.5) * 255);
    data[idx + 2] = 248;
    data[idx + 3] = 255;
  }
  const tex = configTex(new THREE.DataTexture(data, size, size, THREE.RGBAFormat), {
    isSrgb: false,
    aniso: maxAniso,
  });
  tex.repeat.set(22, 22);
  return tex;
}

/**
 * Builds secondary PBR maps:
 *  - walnut (512x512): oiled American walnut for nameplate wedges
 *  - brushedBrass / brushedSlate / brushedDark (512x256): directional brushed normal + roughness
 *  - headlight (256x256): fluted radial reflector albedo + normal
 *  - boxTruckCargo (512x512): warm oatmeal-taupe matte-satin ribbed canvas/painted panel cargo
 *  - saddleLeather (512x512): smooth fine-grain cognac saddle leather for Mat_InteriorTan
 *  - limestone (512x512): honed matte limestone roughness + subtle normal
 */
export function buildSecondaryLookdevTextures(maxAniso = 16) {
  // 1. Oiled American Walnut
  const WS = 512;
  const wc = makeCanvas(WS, WS);
  const wctx = wc.getContext("2d");
  wctx.fillStyle = "#563e2c";
  wctx.fillRect(0, 0, WS, WS);
  const wrng = mulberry32(0x9a1a07);
  for (let i = 0; i < 420; i++) {
    const y = wrng() * WS;
    const dark = wrng() > 0.35;
    wctx.strokeStyle = dark
      ? `rgba(42, 26, 16, ${(0.08 + wrng() * 0.16).toFixed(3)})`
      : `rgba(128, 94, 66, ${(0.06 + wrng() * 0.12).toFixed(3)})`;
    wctx.lineWidth = 0.8 + wrng() * 2.8;
    wctx.beginPath();
    wctx.moveTo(0, y);
    wctx.bezierCurveTo(WS * 0.33, y + (wrng() - 0.5) * 14, WS * 0.66, y + (wrng() - 0.5) * 14, WS, y);
    wctx.stroke();
  }
  const wData = wctx.getImageData(0, 0, WS, WS).data;
  const wH = new Float32Array(WS * WS);
  const wR = new Uint8Array(WS * WS * 4);
  for (let i = 0; i < WS * WS; i++) {
    const idx = i << 2;
    const lum = (wData[idx] * 0.3 + wData[idx + 1] * 0.59 + wData[idx + 2] * 0.11) / 255.0;
    wH[i] = lum;
    const rb = clampByte((0.46 + (0.28 - lum) * 0.45) * 255);
    wR[idx] = rb;
    wR[idx + 1] = rb;
    wR[idx + 2] = rb;
    wR[idx + 3] = 255;
  }
  const walnut = {
    map: configTex(new THREE.CanvasTexture(wc), { isSrgb: true, aniso: maxAniso }),
    normalMap: configTex(new THREE.DataTexture(buildSobelNormalFromHeight(wH, WS, WS, 1.0, true), WS, WS, THREE.RGBAFormat), { isSrgb: false, aniso: maxAniso }),
    roughnessMap: configTex(new THREE.DataTexture(wR, WS, WS, THREE.RGBAFormat), { isSrgb: false, aniso: maxAniso }),
  };

  // 2. Directional horizontal brushed metal (shared normal + 3 roughness calibrations)
  const BW = 512;
  const BH = 256;
  const brng = mulberry32(0xb70511);
  const bH = new Float32Array(BW * BH);
  const rowBias = new Float32Array(BH);
  for (let y = 0; y < BH; y++) rowBias[y] = (brng() - 0.5) * 0.65;
  for (let y = 0; y < BH; y++) {
    const rb = rowBias[y];
    const row = y * BW;
    for (let x = 0; x < BW; x++) {
      bH[row + x] = 0.5 + rb * 0.65 + (brng() - 0.5) * 0.22;
    }
  }
  const brushedNormal = configTex(
    new THREE.DataTexture(buildSobelNormalFromHeight(bH, BW, BH, 0.55, true), BW, BH, THREE.RGBAFormat),
    { isSrgb: false, aniso: maxAniso }
  );
  const makeBrushedRough = (base, spread) => {
    const arr = new Uint8Array(BW * BH * 4);
    for (let i = 0; i < BW * BH; i++) {
      const rb = clampByte((base + (bH[i] - 0.5) * spread) * 255);
      const idx = i << 2;
      arr[idx] = rb;
      arr[idx + 1] = rb;
      arr[idx + 2] = rb;
      arr[idx + 3] = 255;
    }
    return configTex(new THREE.DataTexture(arr, BW, BH, THREE.RGBAFormat), { isSrgb: false, aniso: maxAniso });
  };
  const brushed = {
    normalMap: brushedNormal,
    brassRough: makeBrushedRough(0.27, 0.14),
    slateRough: makeBrushedRough(0.42, 0.12),
    anodizedRough: makeBrushedRough(0.38, 0.16),
  };

  // 3. Radial fluted headlight reflector (256x256)
  const HS = 256;
  const hMap = new Uint8Array(HS * HS * 4);
  const hH = new Float32Array(HS * HS);
  for (let y = 0; y < HS; y++) {
    const dy = (y / (HS - 1)) * 2.0 - 1.0;
    for (let x = 0; x < HS; x++) {
      const dx = (x / (HS - 1)) * 2.0 - 1.0;
      const r = Math.hypot(dx, dy);
      const ang = Math.atan2(dy, dx);
      const flute = Math.sin(ang * 24.0) * 0.25 + Math.sin(r * 28.0) * 0.35 + Math.sin(dx * 36.0) * 0.2;
      const bowl = Math.max(0.0, 1.0 - r * r * 0.85);
      const core = Math.exp(-r * r * 14.0);
      const val = 0.72 + bowl * 0.18 + flute * 0.05 + core * 0.14;
      const pix = y * HS + x;
      const idx = pix << 2;
      hMap[idx] = clampByte(val * 252);
      hMap[idx + 1] = clampByte(val * 248);
      hMap[idx + 2] = clampByte(val * 238);
      hMap[idx + 3] = 255;
      hH[pix] = bowl * 0.6 + flute * 0.25 + core * 0.2;
    }
  }
  const headlight = {
    map: configTex(new THREE.DataTexture(hMap, HS, HS, THREE.RGBAFormat), { isSrgb: true, aniso: 8 }),
    normalMap: configTex(new THREE.DataTexture(buildSobelNormalFromHeight(hH, HS, HS, 1.1, true), HS, HS, THREE.RGBAFormat), { isSrgb: false, aniso: 8 }),
  };

  // 4. Box-truck artisan warm oatmeal-taupe ribbed canvas / painted cargo box (512x512)
  const CS = 512;
  const cc = makeCanvas(CS, CS);
  const cctx = cc.getContext("2d");
  cctx.fillStyle = "#cfc2ac"; // distinct warm oatmeal-taupe (separated from cream SUV roof)
  cctx.fillRect(0, 0, CS, CS);
  const crng = mulberry32(0xc47901);
  // Subtle organic woven duck-canvas weft/warp
  for (let i = 0; i < CS; i += 3) {
    cctx.fillStyle = `rgba(128, 114, 94, ${(0.04 + crng() * 0.04).toFixed(3)})`;
    cctx.fillRect(0, i, CS, 1.2);
    cctx.fillStyle = `rgba(246, 240, 228, ${(0.04 + crng() * 0.04).toFixed(3)})`;
    cctx.fillRect(i, 0, 1.2, CS);
  }
  // Soft tonal canvas mottling
  for (let i = 0; i < 90; i++) {
    const gx = crng() * CS;
    const gy = crng() * CS;
    const gr = 24 + crng() * 68;
    const g = cctx.createRadialGradient(gx, gy, 0, gx, gy, gr);
    g.addColorStop(0, crng() > 0.5 ? "rgba(244, 236, 222, 0.06)" : "rgba(130, 116, 94, 0.06)");
    g.addColorStop(1, "rgba(207, 194, 172, 0)");
    cctx.fillStyle = g;
    cctx.beginPath();
    cctx.arc(gx, gy, gr, 0, Math.PI * 2);
    cctx.fill();
  }
  // Clean transverse ribs / structural frame seams (6 evenly spaced panels along U)
  const ribMask = makeCanvas(CS, CS);
  const rmctx = ribMask.getContext("2d");
  rmctx.fillStyle = "#808080";
  rmctx.fillRect(0, 0, CS, CS);
  const ribs = 5;
  for (let k = 1; k < ribs; k++) {
    const rx = (k / ribs) * CS;
    const rg = cctx.createLinearGradient(rx - 8, 0, rx + 8, 0);
    rg.addColorStop(0.0, "rgba(108, 96, 78, 0)");
    rg.addColorStop(0.35, "rgba(102, 90, 72, 0.22)");
    rg.addColorStop(0.5, "rgba(248, 242, 230, 0.20)");
    rg.addColorStop(0.65, "rgba(102, 90, 72, 0.18)");
    rg.addColorStop(1.0, "rgba(108, 96, 78, 0)");
    cctx.fillStyle = rg;
    cctx.fillRect(rx - 8, 18, 16, CS - 36);

    const rhg = rmctx.createLinearGradient(rx - 6, 0, rx + 6, 0);
    rhg.addColorStop(0.0, "rgb(128,128,128)");
    rhg.addColorStop(0.5, "rgb(228,228,228)");
    rhg.addColorStop(1.0, "rgb(128,128,128)");
    rmctx.fillStyle = rhg;
    rmctx.fillRect(rx - 6, 16, 12, CS - 32);
  }
  // Subtle perimeter reinforced edge molding + soft edge crease AO
  cctx.strokeStyle = "rgba(96, 84, 68, 0.28)";
  cctx.lineWidth = 10;
  cctx.strokeRect(5, 5, CS - 10, CS - 10);
  cctx.strokeStyle = "rgba(244, 236, 224, 0.26)";
  cctx.lineWidth = 2;
  cctx.strokeRect(14, 14, CS - 28, CS - 28);
  // Tiny subtle rivets/grommets along perimeter
  cctx.fillStyle = "rgba(92, 82, 68, 0.34)";
  for (let i = 28; i < CS - 20; i += 32) {
    for (const [px, py] of [[i, 10], [i, CS - 10], [10, i], [CS - 10, i]]) {
      cctx.beginPath();
      cctx.arc(px, py, 2.0, 0, Math.PI * 2);
      cctx.fill();
    }
  }
  rmctx.strokeStyle = "rgb(192,192,192)";
  rmctx.lineWidth = 10;
  rmctx.strokeRect(8, 8, CS - 16, CS - 16);

  const cD = cctx.getImageData(0, 0, CS, CS).data;
  const rMD = rmctx.getImageData(0, 0, CS, CS).data;
  const cH = new Float32Array(CS * CS);
  const cR = new Uint8Array(CS * CS * 4);
  for (let i = 0; i < CS * CS; i++) {
    const idx = i << 2;
    const weave = (cD[idx] / 255.0 - 0.78) * 0.28;
    const rib = rMD[idx] / 255.0;
    cH[i] = rib * 0.75 + weave;
    // Matte-satin duck canvas / painted panel: 0.76..0.88
    const rb = clampByte((0.82 + (0.5 - rib) * 0.10 - weave * 0.14) * 255);
    cR[idx] = rb;
    cR[idx + 1] = rb;
    cR[idx + 2] = rb;
    cR[idx + 3] = 255;
  }
  const boxTruckCargo = {
    map: configTex(new THREE.CanvasTexture(cc), { isSrgb: true, aniso: maxAniso }),
    normalMap: configTex(new THREE.DataTexture(buildSobelNormalFromHeight(cH, CS, CS, 0.9, true), CS, CS, THREE.RGBAFormat), { isSrgb: false, aniso: maxAniso }),
    roughnessMap: configTex(new THREE.DataTexture(cR, CS, CS, THREE.RGBAFormat), { isSrgb: false, aniso: maxAniso }),
  };

  // 5. Smooth fine-grain cognac saddle leather (512x512, replaces blotchy cork-like v27_leather_tan)
  const LS = 512;
  const ln1 = createValueNoise2D(32, 0x7ea701);
  const ln2 = createValueNoise2D(128, 0x7ea702);
  const lA = new Uint8Array(LS * LS * 4);
  const lH = new Float32Array(LS * LS);
  for (let y = 0; y < LS; y++) {
    const v = y / LS;
    for (let x = 0; x < LS; x++) {
      const u = x / LS;
      const g = ln1(u * 32, v * 32) * 0.55 + ln2(u * 128, v * 128) * 0.45;
      const d = (g - 0.5) * 14.0;
      const pix = y * LS + x;
      const idx = pix << 2;
      lA[idx] = clampByte(142 + d);
      lA[idx + 1] = clampByte(86 + d * 0.72);
      lA[idx + 2] = clampByte(48 + d * 0.52);
      lA[idx + 3] = 255;
      lH[pix] = g;
    }
  }
  const saddleLeather = {
    map: configTex(new THREE.DataTexture(lA, LS, LS, THREE.RGBAFormat), { isSrgb: true, aniso: 8 }),
    normalMap: configTex(new THREE.DataTexture(buildSobelNormalFromHeight(lH, LS, LS, 0.48, true), LS, LS, THREE.RGBAFormat), { isSrgb: false, aniso: 8 }),
  };
  saddleLeather.map.repeat.set(3, 3);
  saddleLeather.normalMap.repeat.set(3, 3);

  // 6. Honed matte limestone counter PBR maps (256x256)
  const KS = 256;
  const kn1 = createValueNoise2D(16, 0x91e501);
  const kn2 = createValueNoise2D(64, 0x91e502);
  const kH = new Float32Array(KS * KS);
  const kR = new Uint8Array(KS * KS * 4);
  for (let y = 0; y < KS; y++) {
    const v = y / KS;
    for (let x = 0; x < KS; x++) {
      const u = x / KS;
      const g = kn1(u * 16, v * 16) * 0.65 + kn2(u * 64, v * 64) * 0.35;
      kH[y * KS + x] = g;
      const rb = clampByte((0.60 + g * 0.16) * 255);
      const idx = (y * KS + x) << 2;
      kR[idx] = rb;
      kR[idx + 1] = rb;
      kR[idx + 2] = rb;
      kR[idx + 3] = 255;
    }
  }
  const limestone = {
    normalMap: configTex(new THREE.DataTexture(buildSobelNormalFromHeight(kH, KS, KS, 0.42, true), KS, KS, THREE.RGBAFormat), { isSrgb: false, aniso: 8 }),
    roughnessMap: configTex(new THREE.DataTexture(kR, KS, KS, THREE.RGBAFormat), { isSrgb: false, aniso: 8 }),
  };
  limestone.normalMap.repeat.set(4, 2);
  limestone.roughnessMap.repeat.set(4, 2);

  return { walnut, brushed, headlight, boxTruckCargo, saddleLeather, limestone };
}

/**
 * Box-projects `Vehicle_box_truck` cargo box vertices onto clean [0..1] panel UVs
 * (separating top roof, left/right flanks, and front/rear bulkheads with ribs aligned along length Z).
 */
export function applyBoxProjectedCargoUVs(geom) {
  if (!geom || !geom.attributes?.position) return;
  const pos = geom.attributes.position;
  geom.computeBoundingBox();
  const bb = geom.boundingBox;
  if (!bb) return;
  const sx = Math.max(0.01, bb.max.x - bb.min.x);
  const sy = Math.max(0.01, bb.max.y - bb.min.y);
  const sz = Math.max(0.01, bb.max.z - bb.min.z);
  const norm = geom.attributes.normal;
  const uvs = new Float32Array(pos.count * 2);

  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const nx = norm ? Math.abs(norm.getX(i)) : 0;
    const ny = norm ? Math.abs(norm.getY(i)) : 1;
    const nz = norm ? Math.abs(norm.getZ(i)) : 0;
    let u, v;
    if (ny >= nx && ny >= nz) {
      u = (z - bb.min.z) / sz;
      v = (x - bb.min.x) / sx;
    } else if (nx >= ny && nx >= nz) {
      u = (z - bb.min.z) / sz;
      v = (y - bb.min.y) / sy;
    } else {
      u = (x - bb.min.x) / sx;
      v = (y - bb.min.y) / sy;
    }
    uvs[i * 2] = Math.max(0.002, Math.min(0.998, u));
    uvs[i * 2 + 1] = Math.max(0.002, Math.min(0.998, v));
  }
  geom.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
}

/**
 * Strips the inverted cab window-bezel triangles from `Vehicle_box_truck` `Mat_DarkTrim`
 * (using bounds relative to `cabMinY`/`cabMinZ` so it is immune to chassis pivot offset).
 */
export function stripBoxTruckInvertedBezelTris(nonIndexedGeo, yCutoff = 1.05, zCutoff = 0.72) {
  const pos = nonIndexedGeo.attributes.position;
  const norm = nonIndexedGeo.attributes.normal;
  const uv = nonIndexedGeo.attributes.uv;
  const outPos = [];
  const outNorm = [];
  const outUv = [];
  for (let i = 0; i < pos.count; i += 3) {
    const cy = (pos.getY(i) + pos.getY(i + 1) + pos.getY(i + 2)) / 3;
    const cz = (pos.getZ(i) + pos.getZ(i + 1) + pos.getZ(i + 2)) / 3;
    if (cy > yCutoff && cz > zCutoff) continue;
    for (let k = 0; k < 3; k++) {
      const vi = i + k;
      outPos.push(pos.getX(vi), pos.getY(vi), pos.getZ(vi));
      if (norm) outNorm.push(norm.getX(vi), norm.getY(vi), norm.getZ(vi));
      else outNorm.push(0, 1, 0);
      if (uv) outUv.push(uv.getX(vi), uv.getY(vi));
      else outUv.push(0, 0);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(outPos, 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(outNorm, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(outUv, 2));
  return g;
}

/**
 * Builds flush, surface-projected curved split front windshields, side cab windows, opaque
 * charcoal cabin backing, slim matte-black rubber bezels, and dual wipers for `Vehicle_box_truck`
 * by raycasting directly onto the actual merged `Mat_BodyPaint` cab triangles (once at boot).
 */
export function buildBoxTruckWindowGeometries(bodyPaintGeo) {
  if (!bodyPaintGeo || !bodyPaintGeo.attributes?.position) return null;
  const bpPos = bodyPaintGeo.attributes.position;
  bodyPaintGeo.computeBoundingBox();
  const bb = bodyPaintGeo.boundingBox;
  if (!bb) return null;

  // Compute cab-relative shift in case Chassis pivot differs slightly from root
  // (known root bounds: minY=0.341, maxY=1.859, minZ=0.782, maxZ=3.035)
  const dyShift = bb.max.y - 1.859;
  const dzShift = bb.max.z - 3.035;

  // Gather upper cab triangles (y > 1.05 + dyShift, z > 0.80 + dzShift)
  const tris = [];
  for (let i = 0; i < bpPos.count; i += 3) {
    const x0 = bpPos.getX(i), y0 = bpPos.getY(i), z0 = bpPos.getZ(i);
    const x1 = bpPos.getX(i + 1), y1 = bpPos.getY(i + 1), z1 = bpPos.getZ(i + 1);
    const x2 = bpPos.getX(i + 2), y2 = bpPos.getY(i + 2), z2 = bpPos.getZ(i + 2);
    if (Math.max(y0, y1, y2) < 1.0 + dyShift) continue;
    if (Math.max(z0, z1, z2) < 0.78 + dzShift) continue;
    const e1x = x1 - x0, e1y = y1 - y0, e1z = z1 - z0;
    const e2x = x2 - x0, e2y = y2 - y0, e2z = z2 - z0;
    let nx = e1y * e2z - e1z * e2y;
    let ny = e1z * e2x - e1x * e2z;
    let nz = e1x * e2y - e1y * e2x;
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;
    tris.push([x0, y0, z0, x1, y1, z1, x2, y2, z2, nx, ny, nz]);
  }
  if (tris.length === 0) return null;

  const sampleFront = (x, y) => {
    let bestZ = -Infinity;
    let bnx = 0, bny = 0.55, bnz = 0.83;
    for (let i = 0; i < tris.length; i++) {
      const t = tris[i];
      if (t[11] <= 0.34) continue;
      const e1x = t[3] - t[0], e1y = t[4] - t[1];
      const e2x = t[6] - t[0], e2y = t[7] - t[1];
      const det = e1x * e2y - e1y * e2x;
      if (Math.abs(det) < 1e-8) continue;
      const px = x - t[0], py = y - t[1];
      const u = (px * e2y - py * e2x) / det;
      const v = (e1x * py - e1y * px) / det;
      if (u >= -0.002 && v >= -0.002 && u + v <= 1.002) {
        const z = t[2] + u * (t[5] - t[2]) + v * (t[8] - t[2]);
        if (z > bestZ) {
          bestZ = z;
          bnx = t[9]; bny = t[10]; bnz = t[11];
        }
      }
    }
    if (!Number.isFinite(bestZ)) return null;
    return [x, y, bestZ, bnx, bny, bnz];
  };

  const sampleSide = (signX, z, y) => {
    let bestAbsX = -Infinity;
    let bnx = signX * 0.9, bny = 0.42, bnz = 0;
    for (let i = 0; i < tris.length; i++) {
      const t = tris[i];
      if (t[9] * signX <= 0.12) continue;
      const e1z = t[5] - t[2], e1y = t[4] - t[1];
      const e2z = t[8] - t[2], e2y = t[7] - t[1];
      const det = e1z * e2y - e1y * e2z;
      if (Math.abs(det) < 1e-8) continue;
      const pz = z - t[2], py = y - t[1];
      const u = (pz * e2y - py * e2z) / det;
      const v = (e1z * py - e1y * pz) / det;
      if (u >= -0.002 && v >= -0.002 && u + v <= 1.002) {
        const x = t[0] + u * (t[3] - t[0]) + v * (t[6] - t[0]);
        if (x * signX > bestAbsX) {
          bestAbsX = x * signX;
          bnx = t[9]; bny = t[10]; bnz = t[11];
        }
      }
    }
    if (!Number.isFinite(bestAbsX)) return null;
    return [bestAbsX * signX, y, z, bnx, bny, bnz];
  };

  const makeAcc = () => ({ pos: [], norm: [], uv: [] });
  const backingAcc = makeAcc();
  const glassAcc = makeAcc();
  const bezelAcc = makeAcc();

  const pushTri = (acc, a, b, c, uva, uvb, uvc, flip = false, smoothNorm = false) => {
    const p0 = a, p1 = flip ? c : b, p2 = flip ? b : c;
    const uv0 = uva, uv1 = flip ? uvc : uvb, uv2 = flip ? uvb : uvc;
    const e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
    const e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
    let fnx = e1y * e2z - e1z * e2y;
    let fny = e1z * e2x - e1x * e2z;
    let fnz = e1x * e2y - e1y * e2x;
    const nl = Math.hypot(fnx, fny, fnz) || 1;
    fnx /= nl; fny /= nl; fnz /= nl;
    for (const [p, uv] of [[p0, uv0], [p1, uv1], [p2, uv2]]) {
      acc.pos.push(p[0], p[1], p[2]);
      if (smoothNorm && p.length >= 8) {
        acc.norm.push(p[5], p[6], p[7]);
      } else {
        acc.norm.push(fnx, fny, fnz);
      }
      acc.uv.push(uv[0], uv[1]);
    }
  };

  const emitSurfacePatch = (acc, evalPt, nu, nv, offset, flip = false, holePad = 0.0, cornerR = 0.14, smoothNorm = false, maxEdge = 0.0) => {
    const grid = [];
    for (let j = 0; j <= nv; j++) {
      const v = j / nv;
      const row = [];
      for (let i = 0; i <= nu; i++) {
        const u = i / nu;
        const hit = evalPt(u, v);
        if (!hit) {
          row.push(null);
        } else {
          row.push([
            hit[0] + hit[3] * offset,
            hit[1] + hit[4] * offset,
            hit[2] + hit[5] * offset,
            u,
            v,
            hit[3],
            hit[4],
            hit[5],
          ]);
        }
      }
      grid.push(row);
    }
    const insideRounded = (u, v, pad, r) => {
      const ax = Math.abs(u - 0.5) - (0.5 - pad - r);
      const ay = Math.abs(v - 0.5) - (0.5 - pad - r);
      const d = Math.hypot(Math.max(ax, 0), Math.max(ay, 0)) + Math.min(Math.max(ax, ay), 0);
      return d <= r;
    };
    for (let j = 0; j < nv; j++) {
      for (let i = 0; i < nu; i++) {
        const a = grid[j][i], b = grid[j][i + 1], c = grid[j + 1][i + 1], d = grid[j + 1][i];
        if (!a || !b || !c || !d) continue;
        const uc = (i + 0.5) / nu;
        const vc = (j + 0.5) / nv;
        if (!insideRounded(uc, vc, 0.0, cornerR)) continue;
        if (holePad > 0 && insideRounded(uc, vc, holePad, Math.max(0.04, cornerR - holePad * 0.6))) continue;
        if (maxEdge > 0) {
          const me2 = maxEdge * maxEdge;
          const d2 = (p, q) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2;
          if (d2(a, b) > me2 || d2(b, c) > me2 || d2(c, d) > me2 || d2(d, a) > me2 || d2(a, c) > me2) continue;
        }
        pushTri(acc, a, b, c, [a[3], a[4]], [b[3], b[4]], [c[3], c[4]], flip, smoothNorm);
        pushTri(acc, a, c, d, [a[3], a[4]], [c[3], c[4]], [d[3], d[4]], flip, smoothNorm);
      }
    }
  };

  // Front split windshields (left & right panes matching classic vintage delivery cab)
  const fy0 = 1.25 + dyShift;
  const fy1 = 1.585 + dyShift;
  for (const [bx0, bx1, tx0, tx1] of [
    [-0.50, -0.042, -0.425, -0.038],
    [0.042, 0.50, 0.038, 0.425],
  ]) {
    const bPadX = 0.024;
    const bPadY = 0.024;
    const evalFrontPane = (u, v) => {
      const xL = bx0 - bPadX * 0.42 + (tx0 - bx0) * v;
      const xR = bx1 + bPadX * 0.42 + (tx1 - bx1) * v;
      return sampleFront(xL + (xR - xL) * u, fy0 - bPadY * 0.42 + (fy1 - fy0 + bPadY * 0.84) * v);
    };
    const evalFrontBezel = (u, v) => {
      const xL = bx0 - bPadX + (tx0 - bx0) * v;
      const xR = bx1 + bPadX + (tx1 - bx1) * v;
      return sampleFront(xL + (xR - xL) * u, fy0 - bPadY + (fy1 - fy0 + bPadY * 2) * v);
    };
    // Ensure winding faces +Z: u goes +X, v goes +Y -> cross(+X, +Y) = +Z (flip=false)
    emitSurfacePatch(bezelAcc, evalFrontBezel, 22, 14, 0.022, false, 0.088, 0.16, true, 0.078);
    emitSurfacePatch(backingAcc, evalFrontPane, 12, 8, 0.011, false, 0.0, 0.13, true, 0.095);
    emitSurfacePatch(glassAcc, evalFrontPane, 12, 8, 0.019, false, 0.0, 0.13, true, 0.095);

    // Subtle resting dark wiper blade along bottom of each pane
    const evalWiper = (u, v) => {
      const xL = bx0 + 0.05;
      const xR = bx1 - 0.08;
      const x = xL + (xR - xL) * u;
      const y = fy0 + 0.024 + u * 0.012 + (v - 0.5) * 0.015;
      return sampleFront(x, y);
    };
    emitSurfacePatch(bezelAcc, evalWiper, 6, 1, 0.028, false, 0.0, 0.0, true);
  }

  // Left (+X) & Right (-X) side cab windows
  const sy0 = 1.265 + dyShift;
  const sy1 = 1.565 + dyShift;
  const sz0 = 1.15 + dzShift;
  const sz1Bot = 1.98 + dzShift;
  const sz1Top = 1.88 + dzShift;
  for (const signX of [1, -1]) {
    const evalSidePane = (u, v) => {
      const zMax = sz1Bot + 0.014 + (sz1Top - sz1Bot) * v;
      return sampleSide(signX, sz0 - 0.014 + (zMax - (sz0 - 0.014)) * u, sy0 - 0.012 + (sy1 - sy0 + 0.024) * v);
    };
    const evalSideBezel = (u, v) => {
      const zMax = sz1Bot + 0.03 + (sz1Top - sz1Bot) * v;
      return sampleSide(signX, sz0 - 0.03 + (zMax - (sz0 - 0.03)) * u, sy0 - 0.026 + (sy1 - sy0 + 0.052) * v);
    };
    // For signX = +1: u goes +Z, v goes +Y -> cross(+Z, +Y) = -X, so flip=true!
    const flip = signX > 0;
    emitSurfacePatch(bezelAcc, evalSideBezel, 22, 14, 0.020, flip, 0.088, 0.16, true, 0.085);
    emitSurfacePatch(backingAcc, evalSidePane, 12, 8, 0.010, flip, 0.0, 0.12, true);
    emitSurfacePatch(glassAcc, evalSidePane, 12, 8, 0.017, flip, 0.0, 0.12, true);
  }

  const toGeo = (acc) => {
    if (acc.pos.length === 0) return null;
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(acc.pos, 3));
    g.setAttribute("normal", new THREE.Float32BufferAttribute(acc.norm, 3));
    g.setAttribute("uv", new THREE.Float32BufferAttribute(acc.uv, 2));
    return g;
  };
  return {
    backingGeo: toGeo(backingAcc),
    glassGeo: toGeo(glassAcc),
    bezelGeo: toGeo(bezelAcc),
  };
}
