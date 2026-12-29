/**
 * src/kits/cafe_props_upgrade.js
 * Photoreal cafe tabletop prop upgrade module (x20web Origin:null safe, zero GLB rebuild).
 *
 * Upgrades `Prop_MugCoasterCup` (latte meniscus + calibrated photographic winged-tulip plate
 * + aligned normal/ORM/clearcoat + lacy inner-wall crema cling ring + split speckled stoneware
 * bowl/handle + coarse-grogged raw clay foot + Voronoi cork & veined travertine coaster) and
 * `Prop_NapkinSpoon` (mip-surviving woven slub flax linen + longitudinal brushed stainless
 * espresso spoon with seam-free UV/normal smoothing + surface-fitted contact shadow), plus a
 * 2-draw-call volumetric GLSL curl-noise steam plume (`Cafe_SteamPlume`).
 *
 * Compatible with Three.js r170+ and linear-HDR Fused AgX post-processing.
 */

import * as THREE from "three";

// ---------------------------------------------------------------------------
// 1. Deterministic PRNG, Fast Precomputed-Axis FBM, Voronoi & Map Packing
// ---------------------------------------------------------------------------

function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp01(x) {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

function clamp(x, lo, hi) {
  return x < lo ? lo : x > hi ? hi : x;
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function smoothstep(e0, e1, x) {
  const t = clamp01((x - e0) / Math.max(e1 - e0, 1e-6));
  return t * t * (3 - 2 * t);
}

function hexToRgb(hex) {
  const h = hex.replace("#", "");
  return [
    parseInt(h.slice(0, 2), 16) / 255,
    parseInt(h.slice(2, 4), 16) / 255,
    parseInt(h.slice(4, 6), 16) / 255,
  ];
}

function makeCanvas(w, h) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return c;
}

/**
 * Generates a tileable quintic-interpolated value-noise field in [0, 1] using
 * precomputed axis index/weight tables for fast startup at 1K-2K resolutions.
 */
function addValueOctave(acc, W, H, gx, gy, amp, seed, wrapX = true, wrapY = true) {
  const rng = mulberry32(seed);
  const gStride = gx + 1;
  const grid = new Float32Array(gStride * (gy + 1));
  for (let y = 0; y < gy; y++) {
    const row = y * gStride;
    for (let x = 0; x < gx; x++) {
      grid[row + x] = rng();
    }
    grid[row + gx] = wrapX ? grid[row] : rng();
  }
  const lastRow = gy * gStride;
  for (let x = 0; x <= gx; x++) {
    grid[lastRow + x] = wrapY ? grid[x] : rng();
  }

  const ixArr = new Int32Array(W);
  const uxArr = new Float32Array(W);
  const sx = gx / W;
  for (let x = 0; x < W; x++) {
    const p = x * sx;
    const i = p | 0;
    const f = p - i;
    ixArr[x] = i;
    uxArr[x] = f * f * f * (f * (f * 6 - 15) + 10);
  }

  const sy = gy / H;
  for (let y = 0; y < H; y++) {
    const p = y * sy;
    const iy = p | 0;
    const fy = p - iy;
    const uy = fy * fy * fy * (fy * (fy * 6 - 15) + 10);
    const r0 = iy * gStride;
    const r1 = r0 + gStride;
    const outRow = y * W;
    for (let x = 0; x < W; x++) {
      const ix = ixArr[x];
      const ux = uxArr[x];
      const v00 = grid[r0 + ix];
      const v10 = grid[r0 + ix + 1];
      const v01 = grid[r1 + ix];
      const v11 = grid[r1 + ix + 1];
      const top = v00 + (v10 - v00) * ux;
      const bot = v01 + (v11 - v01) * ux;
      acc[outRow + x] += amp * (top + (bot - top) * uy);
    }
  }
}

function fbmField(W, H, baseGx, baseGy, octaves, seed, gain = 0.5, wrapX = true, wrapY = true) {
  const acc = new Float32Array(W * H);
  let amp = 1.0;
  let tot = 0.0;
  for (let o = 0; o < octaves; o++) {
    const gx = Math.min(W >> 1, Math.max(2, baseGx << o));
    const gy = Math.min(H >> 1, Math.max(2, baseGy << o));
    addValueOctave(acc, W, H, gx, gy, amp, seed + o * 977, wrapX, wrapY);
    tot += amp;
    amp *= gain;
  }
  let mn = 1e9;
  let mx = -1e9;
  const invTot = 1 / Math.max(tot, 1e-6);
  for (let i = 0; i < acc.length; i++) {
    const v = acc[i] * invTot;
    acc[i] = v;
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
  const span = mx - mn;
  if (span > 1e-5) {
    const invS = 1 / span;
    for (let i = 0; i < acc.length; i++) {
      acc[i] = (acc[i] - mn) * invS;
    }
  }
  return acc;
}

function makeCanvasTexture(canvas, { isColor = false, wrapS = THREE.ClampToEdgeWrapping, wrapT = THREE.ClampToEdgeWrapping, aniso = 8, flipY = false, isAo = false } = {}) {
  const tex = new THREE.CanvasTexture(canvas);
  tex.flipY = flipY;
  tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.wrapS = wrapS;
  tex.wrapT = wrapT;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = Math.max(1, Math.min(16, aniso | 0));
  if (isAo) tex.channel = 0;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Converts a scalar heightfield (row 0 = top = glTF v=0 when flipY=false) into a tangent-space
 * normal map aligned with Three.js perturbNormal2Arb (+X = +u = +col, +Y = +v = +row).
 * Using positive `normalScale` with this helper ensures bumps pop outward and pits sink inward.
 */
function heightToNormalCanvas(h, W, H, strength, wrapX = true, wrapY = false) {
  const c = makeCanvas(W, H);
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(W, H);
  const d = img.data;
  const halfS = 0.5 * strength;
  for (let y = 0; y < H; y++) {
    const ym = y > 0 ? y - 1 : wrapY ? H - 1 : 0;
    const yp = y < H - 1 ? y + 1 : wrapY ? 0 : H - 1;
    const row = y * W;
    const rowM = ym * W;
    const rowP = yp * W;
    for (let x = 0; x < W; x++) {
      const xm = x > 0 ? x - 1 : wrapX ? W - 1 : 0;
      const xp = x < W - 1 ? x + 1 : wrapX ? 0 : W - 1;
      const dhdx = h[row + xp] - h[row + xm];
      const dhdy = h[rowP + x] - h[rowM + x];
      let nx = -dhdx * halfS;
      let ny = -dhdy * halfS;
      let nz = 1.0;
      const invL = 1.0 / Math.sqrt(nx * nx + ny * ny + nz * nz);
      nx *= invL;
      ny *= invL;
      nz *= invL;
      const idx = (row + x) << 2;
      d[idx] = clamp(Math.round((nx * 0.5 + 0.5) * 255), 0, 255);
      d[idx + 1] = clamp(Math.round((ny * 0.5 + 0.5) * 255), 0, 255);
      d[idx + 2] = clamp(Math.round((nz * 0.5 + 0.5) * 255), 0, 255);
      d[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

function ensureUv1(geom) {
  if (!geom || !geom.attributes) return;
  if (geom.attributes.uv && !geom.attributes.uv1) {
    geom.setAttribute("uv1", geom.attributes.uv);
  }
}

function applyCohesion(injectCohesion, mat, bounceWeight, goboWeight) {
  if (typeof injectCohesion !== "function" || !mat) return;
  if (mat.userData) delete mat.userData.__ctCohesionApplied;
  injectCohesion(mat, { bounceWeight, goboWeight });
}

// ---------------------------------------------------------------------------
// 2. Exact Mug Inner-Wall Radius Helper & Geometry Builders
// ---------------------------------------------------------------------------

// Verified against kitchen_props.glb `Mug_Bowl` Prim[0] rings:
// (r=2.605, y=4.650) -> (r=2.625, y=5.140)
function mugInnerRadiusAtY(y) {
  if (y >= 4.65) {
    return 2.605 + ((y - 4.65) * 0.02) / 0.49;
  }
  return 2.605 - ((4.65 - y) * 0.05) / 1.25;
}

// Exact (glTF_v, r) table for `Mug_Bowl` Prim[0] used for isotropic world-space speckles
const MUG_BOWL_VR_TABLE = [
  [0.0, 0.05],
  [0.0999, 1.42],
  [0.1466, 2.04],
  [0.2111, 2.41],
  [0.3241, 2.555],
  [0.412, 2.605],
  [0.4465, 2.625],
  [0.4545, 2.675],
  [0.4602, 2.755],
  [0.466, 2.835],
  [0.4735, 2.89],
  [0.4927, 2.925],
  [0.535, 2.985],
  [0.5858, 3.045],
  [0.6351, 3.085],
  [0.6773, 3.1],
  [0.7111, 3.09],
  [0.7436, 3.04],
  [0.8548, 2.06],
  [1.0, 0.05],
];

function mugBowlRadiusAtV(v) {
  const vc = clamp01(v);
  for (let i = 0; i < MUG_BOWL_VR_TABLE.length - 1; i++) {
    const a = MUG_BOWL_VR_TABLE[i];
    const b = MUG_BOWL_VR_TABLE[i + 1];
    if (vc >= a[0] && vc <= b[0]) {
      const t = (vc - a[0]) / Math.max(b[0] - a[0], 1e-6);
      return a[1] + (b[1] - a[1]) * t;
    }
  }
  return 2.6;
}

/**
 * Builds a smooth 96x18 concave capillary-meniscus lathe geometry for `Mug_LatteSurface`,
 * with subtle proud microfoam dome in the center and crisp upward capillary lip tucked
 * tightly into `Mug_Bowl`'s inner ceramic wall (zero gap, zero outer overhang).
 */
function buildLatteMeniscusGeometry() {
  const segs = 96;
  const rEdge = 2.6075; // rIn(4.718) = 2.6078
  const rSamples = [
    0.0005, 0.24, 0.54, 0.88, 1.24, 1.56, 1.84, 2.05, 2.21,
    2.32, 2.405, 2.468, 2.515, 2.55, 2.576, 2.594, 2.605, 2.613,
  ];
  const pts = rSamples.map((r, i) => {
    const rn = r / rEdge;
    // Gentle proud microfoam crown where steamed milk rests in the middle
    const dome = 0.016 * Math.exp(-(rn * rn) / 0.36);
    // Soft, organic capillary rise against the ceramic wall (gentle slope avoids razor-sharp mirror pinstriping)
    const dist = Math.max(0, rEdge - r);
    const meniscus = 0.052 * Math.exp(-dist / 0.24) - 0.052 * Math.exp(-rEdge / 0.24);
    let y = 4.624 + dome + meniscus;
    // Final outer anchor ring tucks 0.005u into the 0.32u-thick inner ceramic wall so zero sub-pixel crack opens
    if (i === rSamples.length - 1) {
      y = 4.678;
    }
    return new THREE.Vector2(r, y);
  });

  const geo = new THREE.LatheGeometry(pts, segs);
  geo.computeVertexNormals();

  // Guarantee upward (+Y) face winding regardless of LatheGeometry version convention
  const pos = geo.attributes.position;
  const nrm = geo.attributes.normal;
  let nySum = 0;
  for (let i = 0; i < nrm.count; i++) nySum += nrm.getY(i);
  if (nySum < 0 && geo.index) {
    const idx = geo.index.array;
    for (let i = 0; i < idx.length; i += 3) {
      const tmp = idx[i + 1];
      idx[i + 1] = idx[i + 2];
      idx[i + 2] = tmp;
    }
    geo.index.needsUpdate = true;
    geo.computeVertexNormals();
  }

  // Smooth the phi = 0 / 2pi seam and enforce strictly vertical (0, 1, 0) center pole normal
  const stride = pts.length;
  for (let j = 0; j < stride; j++) {
    const i0 = j;
    const i1 = segs * stride + j;
    const nx = nrm.getX(i0) + nrm.getX(i1);
    const ny = nrm.getY(i0) + nrm.getY(i1);
    const nz = nrm.getZ(i0) + nrm.getZ(i1);
    const l = Math.hypot(nx, ny, nz) || 1;
    nrm.setXYZ(i0, nx / l, ny / l, nz / l);
    nrm.setXYZ(i1, nx / l, ny / l, nz / l);
  }
  for (let s = 0; s <= segs; s++) {
    nrm.setXYZ(s * stride, 0, 1, 0);
  }
  nrm.needsUpdate = true;

  // Assign exact planar [0,1]x[0,1] top-down UV0 and UV1 (flipY=false: v=0 is -Z north = tulip tip)
  const rUv = 2.605;
  const uvArr = new Float32Array(pos.count * 2);
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const z = pos.getZ(i);
    uvArr[i * 2] = 0.5 + x / (2 * rUv);
    uvArr[i * 2 + 1] = 0.5 + z / (2 * rUv);
  }
  geo.setAttribute("uv", new THREE.BufferAttribute(uvArr, 2));
  geo.setAttribute("uv1", new THREE.BufferAttribute(uvArr.slice(), 2));
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

/**
 * Open-ended inward-facing collar hugging `Mug_Bowl`'s inner ceramic wall just above the
 * latte meniscus for delicate lacy wet crema cling residue.
 */
function buildCremaClingGeometry() {
  const segs = 96;
  // Start slightly below meniscus (4.625 < 4.676) and hug rIn - 0.003 so zero pale ceramic slit appears
  const yStart = 4.625;
  const yEnd = 5.025;
  const rings = 10;
  const pts = [];
  for (let i = 0; i <= rings; i++) {
    const t = i / rings;
    const y = lerp(yStart, yEnd, t);
    const r = mugInnerRadiusAtY(y) - 0.003;
    pts.push(new THREE.Vector2(r, y));
  }
  const geo = new THREE.LatheGeometry(pts, segs);
  geo.computeVertexNormals();

  // Ensure normals point INWARD toward the mug center axis (0, y, 0)
  const pos = geo.attributes.position;
  const nrm = geo.attributes.normal;
  let dotSum = 0;
  for (let i = 0; i < pos.count; i++) {
    dotSum += pos.getX(i) * nrm.getX(i) + pos.getZ(i) * nrm.getZ(i);
  }
  if (dotSum > 0 && geo.index) {
    const idx = geo.index.array;
    for (let i = 0; i < idx.length; i += 3) {
      const tmp = idx[i + 1];
      idx[i + 1] = idx[i + 2];
      idx[i + 2] = tmp;
    }
    geo.index.needsUpdate = true;
    geo.computeVertexNormals();
  }

  // Remap UV so u wraps [0,1] seamlessly and v=0 is bottom (meniscus) -> v=1 is top (5.025)
  const uv = geo.attributes.uv;
  const stride = pts.length;
  for (let s = 0; s <= segs; s++) {
    const u = s / segs;
    for (let j = 0; j < stride; j++) {
      uv.setXY(s * stride + j, u, j / rings);
    }
  }
  uv.needsUpdate = true;
  ensureUv1(geo);
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

// ---------------------------------------------------------------------------
// 3. Latte Art Procedural Fallback & Pixel-Aligned PBR Derivation
// ---------------------------------------------------------------------------

function buildLatteFallbackAlbedo(S = 64) {
  const c = makeCanvas(S, S);
  const ctx = c.getContext("2d");
  const g = ctx.createRadialGradient(S * 0.5, S * 0.5, S * 0.05, S * 0.5, S * 0.5, S * 0.5);
  g.addColorStop(0.0, "#b88a5d");
  g.addColorStop(0.75, "#9c5e2e");
  g.addColorStop(1.0, "#4f2912");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, S, S);
  return c;
}

/**
 * Derives pixel-aligned 1024x1024 normal, packed ORM (R=AO, G=Roughness, B=Metalness),
 * and packed clearcoat (R=clearcoat, G=clearcoatRoughness) maps directly from the
 * decoded latte albedo canvas so micro-bubbles and foam petals match 1:1.
 */
function deriveLattePbrFromAlbedo(albedoCanvas, aniso) {
  const S = albedoCanvas.width;
  const ctx = albedoCanvas.getContext("2d", { willReadFrequently: true });
  const src = ctx.getImageData(0, 0, S, S).data;
  const N = S * S;

  const luma = new Float32Array(N);
  const foam = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const k = i << 2;
    const r = src[k] / 255;
    const g = src[k + 1] / 255;
    const b = src[k + 2] / 255;
    const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    luma[i] = lum;
    const cmax = Math.max(r, g, b);
    const cmin = Math.min(r, g, b);
    const sat = cmax > 1e-4 ? (cmax - cmin) / cmax : 0;
    // Foam is bright and low-saturation ivory; crema is darker, warmer hazelnut-amber
    foam[i] = clamp01((lum - 0.5) * 2.55 * (1 - smoothstep(0.16, 0.56, sat)));
  }

  // Fast 2-pass separable box blur for soft foam mound & local micro-bubble dip detection
  const blur = new Float32Array(N);
  const tmp = new Float32Array(N);
  const radB = 3;
  for (let y = 0; y < S; y++) {
    const row = y * S;
    let sum = 0;
    for (let x = -radB; x <= radB; x++) sum += luma[row + clamp(x, 0, S - 1)];
    const inv = 1 / (radB * 2 + 1);
    for (let x = 0; x < S; x++) {
      tmp[row + x] = sum * inv;
      sum += luma[row + Math.min(S - 1, x + radB + 1)] - luma[row + Math.max(0, x - radB)];
    }
  }
  for (let x = 0; x < S; x++) {
    let sum = 0;
    for (let y = -radB; y <= radB; y++) sum += tmp[clamp(y, 0, S - 1) * S + x];
    const inv = 1 / (radB * 2 + 1);
    for (let y = 0; y < S; y++) {
      blur[y * S + x] = sum * inv;
      sum += tmp[Math.min(S - 1, y + radB + 1) * S + x] - tmp[Math.max(0, y - radB) * S + x];
    }
  }

  // Softly smooth foam mask so petal height ridges don't look sharp/stair-stepped
  const foamSoft = new Float32Array(N);
  const radF = 5;
  for (let y = 0; y < S; y++) {
    const row = y * S;
    let sum = 0;
    for (let x = -radF; x <= radF; x++) sum += foam[row + clamp(x, 0, S - 1)];
    const inv = 1 / (radF * 2 + 1);
    for (let x = 0; x < S; x++) {
      tmp[row + x] = sum * inv;
      sum += foam[row + Math.min(S - 1, x + radF + 1)] - foam[row + Math.max(0, x - radF)];
    }
  }
  for (let x = 0; x < S; x++) {
    let sum = 0;
    for (let y = -radF; y <= radF; y++) sum += tmp[clamp(y, 0, S - 1) * S + x];
    const inv = 1 / (radF * 2 + 1);
    for (let y = 0; y < S; y++) {
      foamSoft[y * S + x] = sum * inv;
      sum += tmp[Math.min(S - 1, y + radF + 1) * S + x] - tmp[Math.max(0, y - radF) * S + x];
    }
  }

  const micro = fbmField(S, S, 112, 112, 2, 4271, 0.5, false, false);
  const swirl = fbmField(S, S, 20, 20, 3, 4289, 0.5, false, false);

  const height = new Float32Array(N);
  const ormCanvas = makeCanvas(S, S);
  const ormCtx = ormCanvas.getContext("2d");
  const ormImg = ormCtx.createImageData(S, S);
  const od = ormImg.data;

  const ccCanvas = makeCanvas(S, S);
  const ccCtx = ccCanvas.getContext("2d");
  const ccImg = ccCtx.createImageData(S, S);
  const cd = ccImg.data;

  const invHalf = 2 / (S - 1);
  for (let y = 0; y < S; y++) {
    const ny = y * invHalf - 1;
    const row = y * S;
    for (let x = 0; x < S; x++) {
      const nx = x * invHalf - 1;
      const r = Math.hypot(nx, ny);
      const i = row + x;
      const fm = foam[i];
      const fms = foamSoft[i];
      const rim = smoothstep(0.76, 0.99, r);
      const rimTight = smoothstep(0.9, 1.0, r);

      // Dark local dips in the real photograph correspond directly to micro-bubbles & pinholes
      const dip = clamp01((blur[i] - luma[i] - 0.015) * 4.8) * (1 - 0.55 * fm);
      const microRim = clamp01((luma[i] - blur[i] - 0.01) * 2.6) * (0.4 + 0.6 * rim);

      height[i] =
        0.52 * fms +
        0.14 * swirl[i] +
        0.09 * micro[i] * (0.35 + 0.65 * fm) -
        0.92 * dip +
        0.22 * microRim;

      // AO: crisp subtle micro-bubble depth + broad organic ceramic wall cavity (no hard concentric ring)
      const ao = clamp(0.98 - 0.22 * smoothstep(0.68, 1.0, r) - 0.24 * dip, 0.44, 1.0);
      // Roughness: silky-wet crema (~0.17-0.23) vs velvety microfoam (~0.32-0.40); frothy slightly softer meniscus
      const rough = clamp(
        lerp(0.185, 0.345, fm) +
          (micro[i] - 0.5) * 0.055 * (0.45 + 0.55 * fm) +
          0.045 * rimTight +
          0.05 * dip,
        0.15,
        0.42
      );

      // Clearcoat: restrained localized glossy wet sheen on crema, near-zero on velvety foam;
      // keep meniscus clearcoatRoughness frothy (0.16-0.22) so PMREM window mullions NEVER mirror as CAD pinstripes!
      const cc = clamp(lerp(0.28, 0.04, fm) + 0.08 * rim * (1 - rimTight * 0.5) - 0.14 * dip, 0.02, 0.38);
      const ccr = clamp(lerp(0.068, 0.22, fm) + 0.125 * rim + 0.05 * rimTight, 0.055, 0.28);

      const k = i << 2;
      od[k] = Math.round(ao * 255);
      od[k + 1] = Math.round(rough * 255);
      od[k + 2] = 0;
      od[k + 3] = 255;

      cd[k] = Math.round(cc * 255);
      cd[k + 1] = Math.round(ccr * 255);
      cd[k + 2] = 0;
      cd[k + 3] = 255;
    }
  }
  ormCtx.putImageData(ormImg, 0, 0);
  ccCtx.putImageData(ccImg, 0, 0);

  const normalCanvas = heightToNormalCanvas(height, S, S, 1.35, false, false);
  const opts = { wrapS: THREE.ClampToEdgeWrapping, wrapT: THREE.ClampToEdgeWrapping, aniso, flipY: false };
  return {
    normalTex: makeCanvasTexture(normalCanvas, opts),
    ormTex: makeCanvasTexture(ormCanvas, { ...opts, isAo: true }),
    ccTex: makeCanvasTexture(ccCanvas, opts),
  };
}

// ---------------------------------------------------------------------------
// 4. Inner-Wall Lacy Wet Crema Cling Ring Maps (1024x192)
// ---------------------------------------------------------------------------

function buildCremaClingMaps(aniso) {
  const W = 1024;
  const H = 192;
  const nBroad = fbmField(W, H, 14, 3, 4, 5101, 0.52, true, false);
  const nLace = fbmField(W, H, 64, 14, 3, 5119, 0.55, true, false);
  const nSpeck = fbmField(W, H, 160, 32, 2, 5147, 0.5, true, false);

  const albC = makeCanvas(W, H);
  const albCtx = albC.getContext("2d");
  const albImg = albCtx.createImageData(W, H);
  const ad = albImg.data;

  const ormC = makeCanvas(W, H);
  const ormCtx = ormC.getContext("2d");
  const ormImg = ormCtx.createImageData(W, H);
  const od = ormImg.data;

  const cEsp = hexToRgb("#4f2710");
  const cAmb = hexToRgb("#8a5025");
  const cLace = hexToRgb("#d9be98");

  // Highly irregular organic swirling cling height around 360 deg (zero uniform horizontal pinstripe!)
  const waveTop = new Float32Array(W);
  for (let x = 0; x < W; x++) {
    const a = (x / W) * Math.PI * 2;
    waveTop[x] =
      0.32 +
      0.16 * Math.sin(a * 2.0 + 0.7) +
      0.11 * Math.cos(a * 3.0 - 1.2) +
      0.07 * Math.sin(a * 5.0 + 2.1) +
      0.05 * Math.cos(a * 8.0 - 0.5);
  }

  for (let y = 0; y < H; y++) {
    const v = y / (H - 1); // 0 = below meniscus (4.625), ~0.13 = meniscus (4.676), 1 = top (5.025)
    const row = y * W;
    const topOut = 1 - smoothstep(0.68, 0.96, v);
    for (let x = 0; x < W; x++) {
      const i = row + x;
      const nb = nBroad[i];
      const nl = nLace[i];
      const ns = nSpeck[i];
      const edgeH = waveTop[x] + (nb - 0.5) * 0.34 + (nl - 0.5) * 0.2;

      // Soft, organically broken frothy seam hugging the liquid line (v ~ 0.08..0.28, NO sharp pinstripe!)
      const seamNoise = 0.24 * nb + 0.18 * nl;
      const softFoot = (1 - smoothstep(0.08, 0.22 + seamNoise, v)) * (0.45 + 0.55 * nl);
      // Higher broken feathery lacy crema & residual micro-foam bubble flecks
      const underWave = 1 - smoothstep(edgeH - 0.2, edgeH + 0.12, v);
      const laceBreak = smoothstep(0.42, 0.78, nl * 0.62 + nb * 0.38);
      const specks = smoothstep(0.64, 0.86, ns) * (1 - smoothstep(edgeH - 0.04, edgeH + 0.22, v));
      const stain = underWave * (0.14 + 0.54 * laceBreak);

      const alpha = clamp(topOut * Math.max(softFoot * 0.52, stain * 0.44 + specks * 0.42), 0, 0.58);
      const laceMix = clamp01(specks * 0.88 + laceBreak * smoothstep(0.14, 0.4, v) * 0.52 + (1 - nb) * 0.16);
      const ambMix = clamp01(smoothstep(0.08, 0.3, v) * 0.82 + nb * 0.28);

      let cr = lerp(cEsp[0], cAmb[0], ambMix);
      let cg = lerp(cEsp[1], cAmb[1], ambMix);
      let cb = lerp(cEsp[2], cAmb[2], ambMix);
      cr = lerp(cr, cLace[0], laceMix);
      cg = lerp(cg, cLace[1], laceMix);
      cb = lerp(cb, cLace[2], laceMix);

      const k = i << 2;
      ad[k] = Math.round(cr * 255);
      ad[k + 1] = Math.round(cg * 255);
      ad[k + 2] = Math.round(cb * 255);
      ad[k + 3] = Math.round(alpha * 255);

      const rough = lerp(0.24, 0.38, laceMix);
      od[k] = 240;
      od[k + 1] = Math.round(rough * 255);
      od[k + 2] = 0;
      od[k + 3] = 255;
    }
  }
  albCtx.putImageData(albImg, 0, 0);
  ormCtx.putImageData(ormImg, 0, 0);

  const opts = { wrapS: THREE.RepeatWrapping, wrapT: THREE.ClampToEdgeWrapping, aniso, flipY: false };
  return {
    map: makeCanvasTexture(albC, { ...opts, isColor: true }),
    ormTex: makeCanvasTexture(ormC, opts),
  };
}

// ---------------------------------------------------------------------------
// 5. Split Stoneware Mug Bowl (2048x1024), Handle (512x1024), Raw Foot (1024x256)
// ---------------------------------------------------------------------------

function scatterIsotropicSpeckles(speckCore, speckHalo, W, H, worldScaleUAtV, worldSpanV, seed, count, rMinU, rMaxU, wrapY, vMax = 1.0) {
  const rng = mulberry32(seed);
  for (let s = 0; s < count; s++) {
    const v = rng() * vMax;
    const spanU = worldScaleUAtV(v);
    // Reject-sample proportionally to radius so density per unit area stays uniform around tapered foot
    const maxSpanU = 2 * Math.PI * 3.1;
    if (rng() > Math.min(1, spanU / maxSpanU) && spanU < maxSpanU * 0.99) continue;
    const u = rng();
    const radW = lerp(rMinU, rMaxU, Math.pow(rng(), 1.8));
    const rxPx = Math.max(0.55, (radW / Math.max(spanU, 0.35)) * W);
    const ryPx = Math.max(0.55, (radW / worldSpanV) * H);
    const cx = u * W;
    const cy = v * H;
    const strength = lerp(0.55, 1.0, rng());
    const haloMult = radW > 0.022 ? 2.4 : 1.75;
    const padX = Math.ceil(rxPx * haloMult) + 1;
    const padY = Math.ceil(ryPx * haloMult) + 1;
    const x0 = Math.floor(cx) - padX;
    const x1 = Math.floor(cx) + padX;
    const y0 = Math.floor(cy) - padY;
    const y1 = Math.floor(cy) + padY;
    const invRx = 1 / rxPx;
    const invRy = 1 / ryPx;
    for (let yy = y0; yy <= y1; yy++) {
      let wy = yy;
      if (wy < 0 || wy >= H) {
        if (!wrapY) continue;
        wy = ((wy % H) + H) % H;
      }
      const dy = (yy - cy) * invRy;
      const dy2 = dy * dy;
      const row = wy * W;
      for (let xx = x0; xx <= x1; xx++) {
        const wx = ((xx % W) + W) % W;
        const dx = (xx - cx) * invRx;
        const d = Math.sqrt(dx * dx + dy2);
        if (d > haloMult) continue;
        const idx = row + wx;
        const core = (1 - smoothstep(0.35, 1.05, d)) * strength;
        const halo = (1 - smoothstep(0.65, haloMult, d)) * strength * 0.55;
        if (core > speckCore[idx]) speckCore[idx] = core;
        if (halo > speckHalo[idx]) speckHalo[idx] = halo;
      }
    }
  }
}

function buildMugBowlMaps(aniso) {
  const W = 2048;
  const H = 1024;
  const N = W * H;
  const worldSpanV = 14.5;

  const glazeVar = fbmField(W, H, 10, 6, 3, 6101, 0.52, true, false);
  const microClay = fbmField(W, H, 96, 56, 2, 6121, 0.5, true, false);
  const speckCore = new Float32Array(N);
  const speckHalo = new Float32Array(N);

  const spanUAtV = (v) => 2 * Math.PI * mugBowlRadiusAtV(v);
  // 3 tiers of crisp kiln-iron speckles: fine dust, medium flecks, sparse russet-haloed hero spots (skip hidden underside v>0.78)
  scatterIsotropicSpeckles(speckCore, speckHalo, W, H, spanUAtV, worldSpanV, 6201, 4600, 0.0085, 0.017, false, 0.78);
  scatterIsotropicSpeckles(speckCore, speckHalo, W, H, spanUAtV, worldSpanV, 6217, 1550, 0.017, 0.032, false, 0.78);
  scatterIsotropicSpeckles(speckCore, speckHalo, W, H, spanUAtV, worldSpanV, 6233, 270, 0.03, 0.052, false, 0.78);

  const albC = makeCanvas(W, H);
  const albCtx = albC.getContext("2d");
  const albImg = albCtx.createImageData(W, H);
  const ad = albImg.data;

  const ormC = makeCanvas(W, H);
  const ormCtx = ormC.getContext("2d");
  const ormImg = ormCtx.createImageData(W, H);
  const od = ormImg.data;

  const ccC = makeCanvas(W, H);
  const ccCtx = ccC.getContext("2d");
  const ccImg = ccCtx.createImageData(W, H);
  const cd = ccImg.data;

  const hField = new Float32Array(N);

  const cGlazeLo = hexToRgb("#ddd2c0");
  const cGlazeHi = hexToRgb("#efe7d7");
  const cGlazePool = hexToRgb("#f1ebe0");
  const cRimToast = hexToRgb("#9c7550");
  const cFootBlush = hexToRgb("#b9926c");
  const cHalo = hexToRgb("#7c593e");
  const cIron = hexToRgb("#3a281b");

  // Organic wavy hand-dipped glaze line centered at v = 0.7365 (strictly <= prim 0 end v = 0.7436)
  // so the scalloped reveal below it blends seamlessly as matte raw toasted clay into prim 1!
  const dipWave = new Float32Array(W);
  const wetWave = new Float32Array(W);
  for (let x = 0; x < W; x++) {
    const a = (x / W) * Math.PI * 2;
    dipWave[x] =
      -0.0072 +
      0.0036 * Math.sin(a * 4 + 0.5) +
      0.0019 * Math.cos(a * 7 - 1.1) +
      0.0011 * Math.sin(a * 11 + 2.3);
    wetWave[x] = 0.005 * Math.sin(a * 2 + 0.7) + 0.003 * Math.cos(a * 3 - 1.2);
  }
  const cRawClayLo = hexToRgb("#8a7056");
  const cRawClayHi = hexToRgb("#b29576");

  for (let y = 0; y < H; y++) {
    const v = y / (H - 1);
    const row = y * W;
    // Incommensurate hand-thrown potter's wheel ribs (strongest on outer belly v in [0.49, 0.73])
    const outerMask = smoothstep(0.47, 0.51, v) * (1 - smoothstep(0.72, 0.746, v));
    const innerWallMask = smoothstep(0.18, 0.3, v) * (1 - smoothstep(0.435, 0.455, v));
    // Warm toasted rim glaze break centered tightly at crest v = 0.4602
    const rimDist = Math.abs(v - 0.4602);
    const rimBase = 1 - smoothstep(0.003, 0.014, rimDist);
    // Inner-cavity gentle darkening deep inside mug
    const innerCavity = 1 - smoothstep(0.32, 0.445, v);
    for (let x = 0; x < W; x++) {
      const i = row + x;
      const gv = glazeVar[i];
      const mc = microClay[i];
      const sc = speckCore[i];
      const sh = speckHalo[i];

      const vw = v + (gv - 0.5) * 0.008;
      const rib =
        0.5 +
        0.24 * Math.sin(vw * 118.0 + 0.4) +
        0.16 * Math.sin(vw * 204.0 - 1.3) +
        0.1 * Math.cos(vw * 316.0 + 2.1);
      const ribAmt = (outerMask * 0.85 + innerWallMask * 0.3) * (rib - 0.5);

      const tone = clamp01(0.62 * gv + 0.22 * mc + 0.28 * ribAmt + 0.12);
      let cr = lerp(cGlazeLo[0], cGlazeHi[0], tone);
      let cg = lerp(cGlazeLo[1], cGlazeHi[1], tone);
      let cb = lerp(cGlazeLo[2], cGlazeHi[2], tone);

      // Subtle rim glaze thinning / toasted iron-clay break (organically broken by glaze variation)
      const rimBreak = clamp01(rimBase * (0.55 + 0.68 * gv));
      cr = lerp(cr, cRimToast[0], rimBreak * 0.76);
      cg = lerp(cg, cRimToast[1], rimBreak * 0.76);
      cb = lerp(cb, cRimToast[2], rimBreak * 0.76);

      // Organic wavy dipped glaze bead & matte raw-clay reveal strip (kills laser-straight polygon seam!)
      const dFoot = 0.7436 + dipWave[x] - v;
      const inClayReveal = 1 - smoothstep(-0.0018, 0.0014, dFoot);
      const isOuterLower = smoothstep(0.68, 0.72, v) * (1 - smoothstep(0.75, 0.77, v));
      const clayMask = inClayReveal * isOuterLower;
      const dipBead = dFoot > 0 ? Math.exp(-Math.pow((dFoot - 0.0062) / 0.0044, 2)) * isOuterLower : 0;
      const dipBlush = dFoot > 0 ? Math.exp(-Math.pow((dFoot - 0.0022) / 0.0038, 2)) * (0.45 + 0.55 * gv) * isOuterLower : 0;
      const dipGroove = Math.exp(-Math.pow((dFoot + 0.0008) / 0.0024, 2)) * isOuterLower;
      cr = lerp(cr, cGlazePool[0], dipBead * 0.34);
      cg = lerp(cg, cGlazePool[1], dipBead * 0.34);
      cb = lerp(cb, cGlazePool[2], dipBead * 0.34);
      cr = lerp(cr, cFootBlush[0], dipBlush * 0.44);
      cg = lerp(cg, cFootBlush[1], dipBlush * 0.44);
      cb = lerp(cb, cFootBlush[2], dipBlush * 0.44);

      // Subtle iron speckles with warm kiln-bleed halo (suppressed inside unglazed raw clay reveal)
      const spVis = 1 - clayMask * 0.85;
      cr = lerp(cr, cHalo[0], sh * 0.42 * spVis);
      cg = lerp(cg, cHalo[1], sh * 0.42 * spVis);
      cb = lerp(cb, cHalo[2], sh * 0.42 * spVis);
      cr = lerp(cr, cIron[0], sc * 0.84 * spVis);
      cg = lerp(cg, cIron[1], sc * 0.84 * spVis);
      cb = lerp(cb, cIron[2], sc * 0.84 * spVis);

      // Blend exposed scalloped strip seamlessly into matte toasted stoneware clay (matches prim 1 foot!)
      if (clayMask > 0.001) {
        const ct = clamp01(0.45 * gv + 0.55 * mc);
        const rCr = lerp(cRawClayLo[0], cRawClayHi[0], ct) * (1 - 0.16 * dipGroove);
        const rCg = lerp(cRawClayLo[1], cRawClayHi[1], ct) * (1 - 0.16 * dipGroove);
        const rCb = lerp(cRawClayLo[2], cRawClayHi[2], ct) * (1 - 0.16 * dipGroove);
        cr = lerp(cr, rCr, clayMask);
        cg = lerp(cg, rCg, clayMask);
        cb = lerp(cb, rCb, clayMask);
      }

      // Soft, organically broken damp inner glaze band (gentle feather — zero parallel horizontal ring!)
      const wetRaw = (1 - smoothstep(0.414 + wetWave[x], 0.442 + wetWave[x], v)) * smoothstep(0.39, 0.416, v);
      const wetBand = wetRaw * (0.35 + 0.65 * gv);
      const wetDark = 1 - 0.06 * wetBand;
      cr *= wetDark * (1 - 0.04 * innerCavity);
      cg *= wetDark * (1 - 0.05 * innerCavity) * (1 - 0.02 * wetBand);
      cb *= wetDark * (1 - 0.06 * innerCavity) * (1 - 0.03 * wetBand);

      // Heightfield: throwing rings + micro glaze orange-peel + thickened glaze-dip bead - dip step/groove - iron pits
      hField[i] =
        0.95 * ribAmt +
        0.16 * gv +
        0.12 * mc +
        0.92 * dipBead -
        0.58 * dipGroove -
        0.55 * clayMask -
        0.34 * sc * spVis -
        0.12 * rimBreak;

      const ao = clamp(0.96 - 0.16 * innerCavity - 0.34 * dipGroove - 0.08 * clayMask - 0.12 * sc * spVis + 0.04 * ribAmt, 0.52, 1.0);
      // Crisp satin stoneware glaze ~0.16-0.22 (catches vertical curved window ribbon!); matte raw clay reveal ~0.91
      let rough = 0.175 + (1 - gv) * 0.045 + (mc - 0.5) * 0.02 + 0.095 * rimBreak + 0.16 * sc * spVis;
      rough = lerp(rough, 0.135, wetBand);
      rough = lerp(rough, 0.91 + 0.04 * (1 - mc), clayMask);
      rough = clamp(rough, 0.12, 0.96);

      // Clean clearcoat ribbon (~0.66, ccr ~0.095) modulated by throwing rings; strictly 0 on raw clay reveal
      let cc = (0.66 - 0.28 * rimBreak - 0.36 * sc + 0.14 * dipBead) * (1 - clayMask);
      cc = lerp(cc, 0.68, wetBand);
      cc = clamp(cc, 0.0, 0.78);
      const ccr = clamp(lerp(0.095, 0.115, wetBand) + 0.065 * rimBreak + 0.05 * sc, 0.075, 0.22);

      const k = i << 2;
      ad[k] = clamp(Math.round(cr * 255), 0, 255);
      ad[k + 1] = clamp(Math.round(cg * 255), 0, 255);
      ad[k + 2] = clamp(Math.round(cb * 255), 0, 255);
      ad[k + 3] = 255;

      od[k] = Math.round(ao * 255);
      od[k + 1] = Math.round(rough * 255);
      od[k + 2] = 0;
      od[k + 3] = 255;

      cd[k] = Math.round(cc * 255);
      cd[k + 1] = Math.round(ccr * 255);
      cd[k + 2] = 0;
      cd[k + 3] = 255;
    }
  }
  albCtx.putImageData(albImg, 0, 0);
  ormCtx.putImageData(ormImg, 0, 0);
  ccCtx.putImageData(ccImg, 0, 0);

  const normalC = heightToNormalCanvas(hField, W, H, 2.35, true, false);
  const opts = { wrapS: THREE.RepeatWrapping, wrapT: THREE.ClampToEdgeWrapping, aniso, flipY: false };
  return {
    map: makeCanvasTexture(albC, { ...opts, isColor: true }),
    normalMap: makeCanvasTexture(normalC, opts),
    ormTex: makeCanvasTexture(ormC, { ...opts, isAo: true }),
    ccTex: makeCanvasTexture(ccC, opts),
  };
}

function buildMugHandleMaps(aniso) {
  const W = 512;
  const H = 1024;
  const N = W * H;
  // Tube circumference ~2.10u, arc length ~7.7u (v spans [0.07, 1.00])
  const glazeVar = fbmField(W, H, 4, 8, 4, 6301, 0.52, true, false);
  const microClay = fbmField(W, H, 32, 64, 3, 6319, 0.5, true, false);
  const speckCore = new Float32Array(N);
  const speckHalo = new Float32Array(N);

  const rng = mulberry32(6353);
  const tiers = [
    [300, 0.0085, 0.017],
    [110, 0.017, 0.032],
    [20, 0.03, 0.05],
  ];
  const spanU = 2.1;
  const spanV = 7.7;
  for (const [cnt, rMin, rMax] of tiers) {
    for (let s = 0; s < cnt; s++) {
      const u = rng();
      const v = rng();
      const radW = lerp(rMin, rMax, Math.pow(rng(), 1.8));
      const rxPx = Math.max(0.6, (radW / spanU) * W);
      const ryPx = Math.max(0.6, (radW / spanV) * H);
      const cx = u * W;
      const cy = v * H;
      const strength = lerp(0.55, 1.0, rng());
      const hm = radW > 0.022 ? 2.4 : 1.75;
      const padX = Math.ceil(rxPx * hm) + 1;
      const padY = Math.ceil(ryPx * hm) + 1;
      for (let yy = Math.floor(cy) - padY; yy <= Math.floor(cy) + padY; yy++) {
        if (yy < 0 || yy >= H) continue;
        const dy = (yy - cy) / ryPx;
        const row = yy * W;
        for (let xx = Math.floor(cx) - padX; xx <= Math.floor(cx) + padX; xx++) {
          const wx = ((xx % W) + W) % W;
          const dx = (xx - cx) / rxPx;
          const d = Math.hypot(dx, dy);
          if (d > hm) continue;
          const idx = row + wx;
          const core = (1 - smoothstep(0.35, 1.05, d)) * strength;
          const halo = (1 - smoothstep(0.65, hm, d)) * strength * 0.55;
          if (core > speckCore[idx]) speckCore[idx] = core;
          if (halo > speckHalo[idx]) speckHalo[idx] = halo;
        }
      }
    }
  }

  const albC = makeCanvas(W, H);
  const albCtx = albC.getContext("2d");
  const albImg = albCtx.createImageData(W, H);
  const ad = albImg.data;
  const ormC = makeCanvas(W, H);
  const ormCtx = ormC.getContext("2d");
  const ormImg = ormCtx.createImageData(W, H);
  const od = ormImg.data;
  const hField = new Float32Array(N);

  const cGlazeLo = hexToRgb("#ddd2c0");
  const cGlazeHi = hexToRgb("#efe7d7");
  const cHalo = hexToRgb("#7c593e");
  const cIron = hexToRgb("#3a281b");

  for (let y = 0; y < H; y++) {
    const v = y / (H - 1);
    const row = y * W;
    // Soft contact AO & glaze pooling where the handle joins the mug body (v ~ 0.07 and v ~ 1.00)
    const joinBot = 1 - smoothstep(0.06, 0.16, v);
    const joinTop = smoothstep(0.89, 0.995, v);
    const joinAo = Math.max(joinBot, joinTop);
    for (let x = 0; x < W; x++) {
      const i = row + x;
      const gv = glazeVar[i];
      const mc = microClay[i];
      const sc = speckCore[i];
      const sh = speckHalo[i];
      const u = x / W;
      // Subtle pulled-clay longitudinal rib along the handle strap
      const pull = 0.08 * Math.sin(u * Math.PI * 6 + gv * 1.4);
      const tone = clamp01(0.66 * gv + 0.24 * mc + pull + 0.1);
      let cr = lerp(cGlazeLo[0], cGlazeHi[0], tone);
      let cg = lerp(cGlazeLo[1], cGlazeHi[1], tone);
      let cb = lerp(cGlazeLo[2], cGlazeHi[2], tone);
      cr = lerp(cr, cHalo[0], sh * 0.42);
      cg = lerp(cg, cHalo[1], sh * 0.42);
      cb = lerp(cb, cHalo[2], sh * 0.42);
      cr = lerp(cr, cIron[0], sc * 0.84);
      cg = lerp(cg, cIron[1], sc * 0.84);
      cb = lerp(cb, cIron[2], sc * 0.84);
      const joinDark = 1 - 0.14 * joinAo;
      cr *= joinDark;
      cg *= joinDark;
      cb *= joinDark;

      hField[i] = 0.18 * gv + 0.08 * mc + 0.2 * pull - 0.34 * sc - 0.25 * joinAo;
      const ao = clamp(0.97 - 0.32 * joinAo - 0.12 * sc, 0.56, 1.0);
      const rough = clamp(0.175 + (1 - gv) * 0.045 + 0.15 * sc - 0.025 * joinAo, 0.15, 0.38);

      const k = i << 2;
      ad[k] = Math.round(cr * 255);
      ad[k + 1] = Math.round(cg * 255);
      ad[k + 2] = Math.round(cb * 255);
      ad[k + 3] = 255;
      od[k] = Math.round(ao * 255);
      od[k + 1] = Math.round(rough * 255);
      od[k + 2] = 0;
      od[k + 3] = 255;
    }
  }
  albCtx.putImageData(albImg, 0, 0);
  ormCtx.putImageData(ormImg, 0, 0);
  const normalC = heightToNormalCanvas(hField, W, H, 1.6, true, false);
  const opts = { wrapS: THREE.RepeatWrapping, wrapT: THREE.ClampToEdgeWrapping, aniso, flipY: false };
  return {
    map: makeCanvasTexture(albC, { ...opts, isColor: true }),
    normalMap: makeCanvasTexture(normalC, opts),
    ormTex: makeCanvasTexture(ormC, { ...opts, isAo: true }),
  };
}

function buildRawClayFootMaps(aniso) {
  // Remapped on prim 1 so v spans [0,1] directly across y = 1.32 -> 0.30 (full crisp resolution!)
  const W = 1024;
  const H = 256;
  const N = W * H;
  const macro = fbmField(W, H, 14, 4, 3, 6401, 0.5, true, false);
  const grog = fbmField(W, H, 160, 40, 3, 6421, 0.55, true, false);
  const grit = fbmField(W, H, 320, 80, 2, 6449, 0.5, true, false);

  const albC = makeCanvas(W, H);
  const albCtx = albC.getContext("2d");
  const albImg = albCtx.createImageData(W, H);
  const ad = albImg.data;
  const ormC = makeCanvas(W, H);
  const ormCtx = ormC.getContext("2d");
  const ormImg = ormCtx.createImageData(W, H);
  const od = ormImg.data;
  const hField = new Float32Array(N);

  const cLo = hexToRgb("#886e54");
  const cHi = hexToRgb("#b39677");
  const cQuartz = hexToRgb("#d6c6b0");
  const cDarkGrog = hexToRgb("#523c28");

  for (let y = 0; y < H; y++) {
    const v = y / (H - 1); // 0 = top of prim 1 (y=1.32, right below wavy clay reveal), 1 = underside contact (y=0.30)
    const row = y * W;
    const lipShadow = (1 - smoothstep(0.0, 0.08, v)) * 0.18;
    const botContact = smoothstep(0.76, 0.98, v);
    const trimLine = 0.5 + 0.5 * Math.sin(v * 68 + 0.7);
    for (let x = 0; x < W; x++) {
      const i = row + x;
      const m = macro[i];
      const g = grog[i];
      const gr = grit[i];
      const qSpeck = smoothstep(0.8, 0.94, gr);
      const dSpeck = smoothstep(0.82, 0.95, 1 - gr);
      const tone = clamp01(0.45 * m + 0.4 * g + 0.15 * trimLine);
      let cr = lerp(cLo[0], cHi[0], tone);
      let cg = lerp(cLo[1], cHi[1], tone);
      let cb = lerp(cLo[2], cHi[2], tone);
      cr = lerp(cr, cQuartz[0], qSpeck * 0.55);
      cg = lerp(cg, cQuartz[1], qSpeck * 0.55);
      cb = lerp(cb, cQuartz[2], qSpeck * 0.55);
      cr = lerp(cr, cDarkGrog[0], dSpeck * 0.6);
      cg = lerp(cg, cDarkGrog[1], dSpeck * 0.6);
      cb = lerp(cb, cDarkGrog[2], dSpeck * 0.6);
      const edgeDark = 1 - 0.16 * lipShadow - 0.14 * botContact;
      cr *= edgeDark;
      cg *= edgeDark;
      cb *= edgeDark;

      hField[i] = 0.48 * g + 0.25 * gr + 0.18 * trimLine - 0.42 * lipShadow - 0.3 * dSpeck + 0.22 * qSpeck;
      const ao = clamp(0.9 - 0.36 * lipShadow - 0.38 * botContact - 0.18 * (1 - g), 0.36, 1.0);
      const rough = clamp(0.88 + 0.08 * (1 - g) + 0.03 * dSpeck, 0.86, 0.96);

      const k = i << 2;
      ad[k] = Math.round(cr * 255);
      ad[k + 1] = Math.round(cg * 255);
      ad[k + 2] = Math.round(cb * 255);
      ad[k + 3] = 255;
      od[k] = Math.round(ao * 255);
      od[k + 1] = Math.round(rough * 255);
      od[k + 2] = 0;
      od[k + 3] = 255;
    }
  }
  albCtx.putImageData(albImg, 0, 0);
  ormCtx.putImageData(ormImg, 0, 0);
  const normalC = heightToNormalCanvas(hField, W, H, 3.2, true, false);
  const opts = { wrapS: THREE.RepeatWrapping, wrapT: THREE.ClampToEdgeWrapping, aniso, flipY: false };
  return {
    map: makeCanvasTexture(albC, { ...opts, isColor: true }),
    normalMap: makeCanvasTexture(normalC, opts),
    ormTex: makeCanvasTexture(ormC, { ...opts, isAo: true }),
  };
}

// ---------------------------------------------------------------------------
// 6. Coaster: Voronoi Agglomerated Cork & Veined Honed Travertine (1024x1024)
// ---------------------------------------------------------------------------

function jitteredVoronoiRange(S, G, warpX, warpY, warpAmp, seed, xStart, xEnd) {
  const N = S * S;
  const edgeArr = new Float32Array(N);
  const idArr = new Float32Array(N);

  const ptsX = new Float32Array(G * G);
  const ptsY = new Float32Array(G * G);
  const cellVal = new Float32Array(G * G);
  const rng = mulberry32(seed);
  for (let i = 0; i < G * G; i++) {
    ptsX[i] = 0.08 + rng() * 0.84;
    ptsY[i] = 0.08 + rng() * 0.84;
    cellVal[i] = rng();
  }

  const invS = G / S;
  for (let y = 0; y < S; y++) {
    const row = y * S;
    const baseGy = y * invS;
    for (let x = xStart; x < xEnd; x++) {
      const i = row + x;
      const gx = x * invS + (warpX[i] - 0.5) * warpAmp;
      const gy = baseGy + (warpY[i] - 0.5) * warpAmp;
      const ix = gx < 0 ? (gx | 0) - 1 : gx | 0;
      const iy = gy < 0 ? (gy | 0) - 1 : gy | 0;
      let d1 = 99;
      let d2 = 99;
      let bestId = 0;
      for (let oy = -1; oy <= 1; oy++) {
        let cy = iy + oy;
        while (cy < 0) cy += G;
        while (cy >= G) cy -= G;
        const cRow = cy * G;
        const wy = iy + oy - gy;
        for (let ox = -1; ox <= 1; ox++) {
          let cx = ix + ox;
          while (cx < 0) cx += G;
          while (cx >= G) cx -= G;
          const ci = cRow + cx;
          const dx = ix + ox + ptsX[ci] - gx;
          const dy = wy + ptsY[ci];
          const d = dx * dx + dy * dy;
          if (d < d1) {
            d2 = d1;
            d1 = d;
            bestId = cellVal[ci];
          } else if (d < d2) {
            d2 = d;
          }
        }
      }
      edgeArr[i] = Math.sqrt(d2) - Math.sqrt(d1);
      idArr[i] = bestId;
    }
  }
  return { edge: edgeArr, id: idArr };
}

function buildCorkCoasterMaps(aniso) {
  const S = 1024;
  const N = S * S;
  // Cork primitive covers u in [0.012, 0.500]; leave generous 24px bleed past u=0.500 for mipmaps
  const xLimit = (S >> 1) + 24;
  const warpX = fbmField(S, S, 28, 28, 2, 7101, 0.52);
  const warpY = fbmField(S, S, 28, 28, 2, 7121, 0.52);
  const pores = fbmField(S, S, 180, 180, 2, 7151, 0.55);
  const micro = fbmField(S, S, 300, 300, 1, 7177, 0.5);

  const vCoarse = jitteredVoronoiRange(S, 54, warpX, warpY, 1.08, 7207, 0, xLimit);
  const vFine = jitteredVoronoiRange(S, 128, warpX, warpY, 0.85, 7229, 0, xLimit);

  const palette = [
    hexToRgb("#cca274"), // pale buff cork flake
    hexToRgb("#c09261"), // warm honey cork
    hexToRgb("#b28150"), // golden-ochre cork
    hexToRgb("#a16f40"), // toasted sienna flake
    hexToRgb("#c6996a"), // mid natural cork
    hexToRgb("#885a32"), // occasional roasted bark piece
  ];
  const cCrevice = hexToRgb("#59361a");

  const albC = makeCanvas(S, S);
  const albCtx = albC.getContext("2d");
  const albImg = albCtx.createImageData(S, S);
  const ad = albImg.data;
  const ormC = makeCanvas(S, S);
  const ormCtx = ormC.getContext("2d");
  const ormImg = ormCtx.createImageData(S, S);
  const od = ormImg.data;
  const hField = new Float32Array(N);

  const invHalf = 2 / (S - 1);
  for (let y = 0; y < S; y++) {
    const py = y * invHalf - 1;
    const row = y * S;
    const v = y / (S - 1);
    for (let x = 0; x < S; x++) {
      const i = row + x;
      const k = i << 2;
      if (x >= xLimit) {
        // Mirror warm mid-cork fill into unused travertine half for mip safety without Voronoi cost
        ad[k] = 178; ad[k + 1] = 130; ad[k + 2] = 82; ad[k + 3] = 255;
        od[k] = 230; od[k + 1] = 235; od[k + 2] = 0; od[k + 3] = 255;
        hField[i] = 0.5;
        continue;
      }
      const px = x * invHalf - 1;
      const u = x / (S - 1);
      const r = Math.hypot(px, py);

      const cid = vCoarse.id[i];
      const fid = vFine.id[i];
      const edgeC = vCoarse.edge[i];
      const edgeF = vFine.edge[i];

      // Mix tightly pressed coarse cork crumbs with fine filler granules
      const useFine = clamp01(smoothstep(0.0, 0.16, 0.22 - edgeC) * 0.72 + (cid > 0.82 ? 0.35 : 0));
      const palIdx = clamp(Math.floor(lerp(cid, fid, useFine) * palette.length), 0, palette.length - 1);
      const baseCol = palette[palIdx];

      // Subtle directional internal cellular grain inside each cork flake
      const angC = cid * Math.PI * 2;
      const grainPhase = (u * Math.cos(angC) + v * Math.sin(angC)) * 210 + warpX[i] * 2.4;
      const cellGrain = 0.5 + 0.5 * Math.sin(grainPhase);
      const shade = 0.88 + 0.12 * cellGrain + 0.12 * (micro[i] - 0.5);

      // Broken organic pressed-cork pores & interrupted seams (never continuous cobblestone mortar lines!)
      const pVal = pores[i];
      const seamC = (1 - smoothstep(0.012, 0.085, edgeC)) * (0.24 + 0.62 * smoothstep(0.32, 0.78, pVal));
      const seamF = (1 - smoothstep(0.01, 0.06, edgeF)) * (0.18 + 0.42 * pVal) * (0.3 + 0.7 * useFine);
      const pit = smoothstep(0.72, 0.9, pVal) * (0.45 + 0.55 * micro[i]);
      const voidAmt = clamp01(seamC * 0.62 + seamF * 0.26 + pit * 0.82);

      let cr = lerp(baseCol[0] * shade, cCrevice[0], voidAmt * 0.74);
      let cg = lerp(baseCol[1] * shade, cCrevice[1], voidAmt * 0.74);
      let cb = lerp(baseCol[2] * shade, cCrevice[2], voidAmt * 0.74);

      // Tiny recessed dark groove along cork-to-travertine split at u = 0.500
      const dSplit = Math.abs(u - 0.5);
      const splitGroove = 1 - smoothstep(0.0015, 0.0075, dSplit);
      // Coaster mug-well recess step AO (r ~ 0.66) + mug foot contact AO (r < 0.69)
      const wellStep = Math.exp(-Math.pow((r - 0.672) / 0.032, 2)) * 0.24;
      const mugShadow = (1 - smoothstep(0.6, 0.74, r)) * 0.34;
      const outerAo = smoothstep(0.93, 1.0, r) * 0.18;

      const geomDark = 1 - 0.42 * splitGroove - 0.1 * wellStep - 0.14 * mugShadow;
      cr *= geomDark;
      cg *= geomDark;
      cb *= geomDark;

      const flakeH = 0.56 + 0.16 * (cid - 0.5) + 0.1 * cellGrain;
      hField[i] = flakeH * (1 - 0.72 * voidAmt) + 0.16 * micro[i] - 1.15 * splitGroove - 0.3 * wellStep;

      const ao = clamp(0.95 - 0.46 * voidAmt - 0.56 * splitGroove - wellStep - mugShadow - outerAo, 0.24, 1.0);
      const rough = clamp(0.9 + 0.07 * voidAmt + 0.03 * (1 - micro[i]), 0.88, 0.97);

      ad[k] = clamp(Math.round(cr * 255), 0, 255);
      ad[k + 1] = clamp(Math.round(cg * 255), 0, 255);
      ad[k + 2] = clamp(Math.round(cb * 255), 0, 255);
      ad[k + 3] = 255;
      od[k] = Math.round(ao * 255);
      od[k + 1] = Math.round(rough * 255);
      od[k + 2] = 0;
      od[k + 3] = 255;
    }
  }
  albCtx.putImageData(albImg, 0, 0);
  ormCtx.putImageData(ormImg, 0, 0);
  const normalC = heightToNormalCanvas(hField, S, S, 4.2, false, false);
  const opts = { wrapS: THREE.ClampToEdgeWrapping, wrapT: THREE.ClampToEdgeWrapping, aniso, flipY: false };
  return {
    map: makeCanvasTexture(albC, { ...opts, isColor: true }),
    normalMap: makeCanvasTexture(normalC, opts),
    ormTex: makeCanvasTexture(ormC, { ...opts, isAo: true }),
  };
}

function buildTravertineCoasterMaps(aniso) {
  const S = 1024;
  const N = S * S;
  const warp = fbmField(S, S, 10, 10, 4, 7307, 0.52, false, false);
  const strata = fbmField(S, S, 8, 36, 4, 7321, 0.55, false, false);
  const vugField = fbmField(S, S, 44, 150, 3, 7349, 0.54, false, false);
  const fineStone = fbmField(S, S, 140, 140, 2, 7369, 0.5, false, false);

  const cBase0 = hexToRgb("#cfc2ac");
  const cBase1 = hexToRgb("#e9e1d2");
  const cVein = hexToRgb("#b6a388");
  const cPit = hexToRgb("#8a7a64");

  const albC = makeCanvas(S, S);
  const albCtx = albC.getContext("2d");
  const albImg = albCtx.createImageData(S, S);
  const ad = albImg.data;
  const ormC = makeCanvas(S, S);
  const ormCtx = ormC.getContext("2d");
  const ormImg = ormCtx.createImageData(S, S);
  const od = ormImg.data;
  const hField = new Float32Array(N);

  const invHalf = 2 / (S - 1);
  const cosA = Math.cos(0.32);
  const sinA = Math.sin(0.32);
  for (let y = 0; y < S; y++) {
    const py = y * invHalf - 1;
    const v = y / (S - 1);
    const row = y * S;
    for (let x = 0; x < S; x++) {
      const px = x * invHalf - 1;
      const u = x / (S - 1);
      const r = Math.hypot(px, py);
      const i = row + x;

      const w = warp[i];
      const st = strata[i];
      const fs = fineStone[i];
      const bedCoord = px * sinA + py * cosA + (w - 0.5) * 0.42;
      const band = 0.5 + 0.5 * Math.sin(bedCoord * 19.0 + st * 4.2);
      const vein = smoothstep(0.72, 0.94, band) * (0.35 + 0.65 * st);
      // Elongated calcite travertine pinholes/vugs clustered along bedding planes
      const vug = smoothstep(0.75, 0.9, vugField[i]) * (0.45 + 0.55 * vein);

      const tone = clamp01(0.45 * w + 0.35 * st + 0.2 * fs);
      let cr = lerp(cBase0[0], cBase1[0], tone);
      let cg = lerp(cBase0[1], cBase1[1], tone);
      let cb = lerp(cBase0[2], cBase1[2], tone);
      cr = lerp(cr, cVein[0], vein * 0.44);
      cg = lerp(cg, cVein[1], vein * 0.44);
      cb = lerp(cb, cVein[2], vein * 0.44);
      cr = lerp(cr, cPit[0], vug * 0.68);
      cg = lerp(cg, cPit[1], vug * 0.68);
      cb = lerp(cb, cPit[2], vug * 0.68);

      const dSplit = Math.abs(u - 0.5);
      const splitGroove = 1 - smoothstep(0.0015, 0.0075, dSplit);
      const wellStep = Math.exp(-Math.pow((r - 0.672) / 0.032, 2)) * 0.22;
      const mugShadow = (1 - smoothstep(0.6, 0.74, r)) * 0.34;
      const outerAo = smoothstep(0.93, 1.0, r) * 0.14;

      const geomDark = 1 - 0.38 * splitGroove - 0.09 * wellStep - 0.14 * mugShadow;
      cr *= geomDark;
      cg *= geomDark;
      cb *= geomDark;

      hField[i] = 0.24 * st + 0.14 * fs - 0.95 * vug - 1.15 * splitGroove - 0.28 * wellStep;
      const ao = clamp(0.96 - 0.4 * vug - 0.55 * splitGroove - wellStep - mugShadow - outerAo, 0.26, 1.0);
      const rough = clamp(0.59 + 0.1 * (1 - tone) + 0.18 * vug + 0.06 * vein, 0.56, 0.82);

      const k = i << 2;
      ad[k] = clamp(Math.round(cr * 255), 0, 255);
      ad[k + 1] = clamp(Math.round(cg * 255), 0, 255);
      ad[k + 2] = clamp(Math.round(cb * 255), 0, 255);
      ad[k + 3] = 255;
      od[k] = Math.round(ao * 255);
      od[k + 1] = Math.round(rough * 255);
      od[k + 2] = 0;
      od[k + 3] = 255;
    }
  }
  albCtx.putImageData(albImg, 0, 0);
  ormCtx.putImageData(ormImg, 0, 0);
  const normalC = heightToNormalCanvas(hField, S, S, 2.8, false, false);
  const opts = { wrapS: THREE.ClampToEdgeWrapping, wrapT: THREE.ClampToEdgeWrapping, aniso, flipY: false };
  return {
    map: makeCanvasTexture(albC, { ...opts, isColor: true }),
    normalMap: makeCanvasTexture(normalC, opts),
    ormTex: makeCanvasTexture(ormC, { ...opts, isAo: true }),
  };
}

// ---------------------------------------------------------------------------
// 7. Mip-Surviving Woven Oatmeal Flax Linen Napkin (1024x1024)
// ---------------------------------------------------------------------------

function buildLinenNapkinMaps(aniso) {
  const S = 1024;
  const N = S * S;
  const macro = fbmField(S, S, 8, 10, 4, 8101, 0.52, false, false);
  const wrinkle = fbmField(S, S, 16, 20, 3, 8117, 0.5, false, false);
  const slubU = fbmField(S, S, 180, 12, 3, 8147, 0.54, false, false);
  const slubV = fbmField(S, S, 12, 240, 3, 8161, 0.54, false, false);
  const shive = fbmField(S, S, 220, 260, 2, 8179, 0.5, false, false);

  // Tactile European flax plain weave (~5 px/half-cycle at 1024: crisp in 06 close-up, zero Nyquist moire!)
  const pairsU = 92; // 184 threads across 7.2u napkin width
  const pairsV = 128; // 256 threads across 10.2u napkin length
  const rng = mulberry32(8209);
  const warpTone = new Float32Array(pairsU * 2 + 2);
  const warpThick = new Float32Array(pairsU * 2 + 2);
  for (let i = 0; i < warpTone.length; i++) {
    warpTone[i] = (rng() - 0.5) * 0.24;
    warpThick[i] = 0.78 + rng() * 0.44;
  }
  const weftTone = new Float32Array(pairsV * 2 + 2);
  const weftThick = new Float32Array(pairsV * 2 + 2);
  for (let i = 0; i < weftTone.length; i++) {
    weftTone[i] = (rng() - 0.5) * 0.24;
    weftThick[i] = 0.78 + rng() * 0.44;
  }

  const albC = makeCanvas(S, S);
  const albCtx = albC.getContext("2d");
  const albImg = albCtx.createImageData(S, S);
  const ad = albImg.data;
  const ormC = makeCanvas(S, S);
  const ormCtx = ormC.getContext("2d");
  const ormImg = ormCtx.createImageData(S, S);
  const od = ormImg.data;
  const hField = new Float32Array(N);

  const cLo = hexToRgb("#c6b89e");
  const cHi = hexToRgb("#e8e0d0");
  const cShive = hexToRgb("#7c684d");
  const cStitch = hexToRgb("#efe9dc");

  // Precompute warp thread coordinates along X
  const tuIdx = new Int32Array(S);
  const tuProf = new Float32Array(S);
  for (let x = 0; x < S; x++) {
    const tu = (x / (S - 1)) * pairsU * 2;
    const ti = tu | 0;
    const tf = tu - ti;
    tuIdx[x] = ti;
    // Rounded cylindrical yarn cross-section with crisp dark gap between adjacent threads
    const s = Math.sin(tf * Math.PI);
    tuProf[x] = Math.pow(Math.max(s, 0), 0.72);
  }

  for (let y = 0; y < S; y++) {
    const v = y / (S - 1);
    const tv = v * pairsV * 2;
    const vi = tv | 0;
    const vf = tv - vi;
    const vProf = Math.pow(Math.max(Math.sin(vf * Math.PI), 0), 0.72);
    const wfT = weftTone[vi];
    const wfK = weftThick[vi];
    const row = y * S;

    // Soft perimeter hem AO at north/south tucked edges (v ~ 0.04 and 0.96)
    const perimV = Math.max(1 - smoothstep(0.03, 0.085, v), smoothstep(0.915, 0.97, v));
    // Accurate running hem-stitch on top flap's north (v=0.118) & south (v=0.868) borders
    const dHemV = Math.min(Math.abs(v - 0.112), Math.abs(v - 0.876));
    const stitchDashV = Math.sin(v * 210 * Math.PI) > -0.05 ? 1 : 0;

    for (let x = 0; x < S; x++) {
      const u = x / (S - 1);
      const i = row + x;
      const ui = tuIdx[x];
      const uProf = tuProf[x];
      const wpT = warpTone[ui];
      const wpK = warpThick[ui];

      const su = slubU[i];
      const sv = slubV[i];
      const m = macro[i];
      const wr = wrinkle[i];

      // True over-under plain weave alternation
      const warpOver = ((ui + vi) & 1) === 0;
      const uH = uProf * wpK * (0.76 + 0.42 * su);
      const vH = vProf * wfK * (0.76 + 0.42 * sv);
      const topH = warpOver ? uH : vH;
      const underH = warpOver ? vH : uH;
      const yarnH = clamp01(topH * 0.78 + underH * 0.22);
      const threadGap = 1 - Math.max(uProf, vProf);
      const threadTint = warpOver ? wpT + (su - 0.5) * 0.16 : wfT + (sv - 0.5) * 0.16;

      // Delicate inset hem-stitch on visible right hem (u=0.818) + north/south hems (skip left folded spine u~0.044!)
      const inTopU = smoothstep(0.04, 0.06, u) * (1 - smoothstep(0.816, 0.823, u));
      const inTopV = smoothstep(0.107, 0.114, v) * (1 - smoothstep(0.874, 0.881, v));
      const dHemU = Math.abs(u - 0.818);
      const grooveU = Math.exp(-Math.pow(dHemU / 0.0042, 2)) * inTopV;
      const grooveV = Math.exp(-Math.pow(dHemV / 0.0042, 2)) * inTopU;
      const stitchDashU = Math.sin(u * 150 * Math.PI) > -0.05 ? 1 : 0;
      const hemGroove = Math.max(grooveU, grooveV);
      const stitch = Math.max(grooveU * stitchDashV, grooveV * stitchDashU);

      // Subtle stepped fold-edge crease darkening along right folds (u ~ 0.869 top edge, u ~ 0.922 mid edge)
      const foldCrease =
        Math.exp(-Math.pow((u - 0.869) / 0.011, 2)) * 0.15 +
        Math.exp(-Math.pow((u - 0.924) / 0.01, 2)) * 0.18 +
        Math.exp(-Math.pow((u - 0.052) / 0.018, 2)) * 0.09;
      const perimAo = Math.max(perimV * 0.22, smoothstep(0.95, 0.99, u) * 0.22);

      // Gentle soft-ironed diagonal micro-crease undulation
      const softCrease = 0.5 + 0.5 * Math.sin(u * 10.5 - v * 14.0 + wr * 5.2);

      const tone = clamp01(0.42 * yarnH + 0.32 * m + 0.14 * softCrease + 0.12 + threadTint);
      let cr = lerp(cLo[0], cHi[0], tone);
      let cg = lerp(cLo[1], cHi[1], tone);
      let cb = lerp(cLo[2], cHi[2], tone);

      const flx = smoothstep(0.84, 0.96, shive[i]);
      cr = lerp(cr, cShive[0], flx * 0.45);
      cg = lerp(cg, cShive[1], flx * 0.45);
      cb = lerp(cb, cShive[2], flx * 0.45);

      cr = lerp(cr * (1 - 0.08 * hemGroove), cStitch[0], stitch * 0.42);
      cg = lerp(cg * (1 - 0.08 * hemGroove), cStitch[1], stitch * 0.42);
      cb = lerp(cb * (1 - 0.08 * hemGroove), cStitch[2], stitch * 0.42);

      const creaseDark = 1 - 0.16 * foldCrease - 0.12 * perimAo;
      cr *= creaseDark;
      cg *= creaseDark;
      cb *= creaseDark;

      hField[i] = 0.72 * yarnH + 0.16 * (su + sv - 1) + 0.14 * softCrease - 0.45 * hemGroove + 0.36 * stitch;
      const ao = clamp(0.94 - 0.2 * threadGap - 0.18 * hemGroove - foldCrease - perimAo, 0.42, 1.0);
      const rough = clamp(0.87 + 0.08 * (1 - yarnH) + 0.02 * flx, 0.86, 0.96);

      const k = i << 2;
      ad[k] = clamp(Math.round(cr * 255), 0, 255);
      ad[k + 1] = clamp(Math.round(cg * 255), 0, 255);
      ad[k + 2] = clamp(Math.round(cb * 255), 0, 255);
      ad[k + 3] = 255;
      od[k] = Math.round(ao * 255);
      od[k + 1] = Math.round(rough * 255);
      od[k + 2] = 0;
      od[k + 3] = 255;
    }
  }
  albCtx.putImageData(albImg, 0, 0);
  ormCtx.putImageData(ormImg, 0, 0);
  const normalC = heightToNormalCanvas(hField, S, S, 2.25, false, false);
  const opts = { wrapS: THREE.ClampToEdgeWrapping, wrapT: THREE.ClampToEdgeWrapping, aniso, flipY: false };
  return {
    map: makeCanvasTexture(albC, { ...opts, isColor: true }),
    normalMap: makeCanvasTexture(normalC, opts),
    ormTex: makeCanvasTexture(ormC, { ...opts, isAo: true }),
  };
}

// ---------------------------------------------------------------------------
// 8. Brushed Stainless Espresso Spoon (1024x1024 + Seamless UV/Tangent + Shadow)
// ---------------------------------------------------------------------------

/**
 * Eliminates the handle-tip Coons-cap UV/shading pinch on `Spoon_EspressoSteel` by:
 *  1) 2-pass position-aware Laplacian normal smoothing on the top/bottom tail cap (z > 4.08)
 *     and front bowl tip (z < -4.18) while preserving the crisp outer rolled bevel.
 *  2) Continuous planar (X, Z) longitudinal UV remap (u across width, v along length) with
 *     slight outward-normal unfold on the thin bevel rim (zero v=0.78->0.83 seam jump!).
 *  3) Explicit orthonormal VEC4 `tangent` attribute aligned with +X (so bitangent is +Z)
 *     for distortion-free anisotropic satin brushing across rounded tips.
 */
function smoothAndRemapSpoonGeometry(geo) {
  if (!geo || !geo.attributes || !geo.attributes.position || !geo.attributes.normal) return;
  const pos = geo.attributes.position;
  const nrm = geo.attributes.normal;
  const count = pos.count;

  // Build adjacency over welded positions so UV-split rim loops share smooth normals
  const keyToRep = new Map();
  const vertToRep = new Int32Array(count);
  const repVerts = [];
  for (let i = 0; i < count; i++) {
    const k = `${Math.round(pos.getX(i) * 2000)}_${Math.round(pos.getY(i) * 2000)}_${Math.round(pos.getZ(i) * 2000)}`;
    let r = keyToRep.get(k);
    if (r === undefined) {
      r = repVerts.length;
      keyToRep.set(k, r);
      repVerts.push([]);
    }
    vertToRep[i] = r;
    repVerts[r].push(i);
  }
  const nRep = repVerts.length;
  const adj = Array.from({ length: nRep }, () => new Set());
  const index = geo.index;
  if (index) {
    const arr = index.array;
    for (let i = 0; i < arr.length; i += 3) {
      const a = vertToRep[arr[i]];
      const b = vertToRep[arr[i + 1]];
      const c = vertToRep[arr[i + 2]];
      if (a !== b) { adj[a].add(b); adj[b].add(a); }
      if (b !== c) { adj[b].add(c); adj[c].add(b); }
      if (c !== a) { adj[c].add(a); adj[a].add(c); }
    }
  }

  // Average normals per representative position
  const rnX = new Float32Array(nRep);
  const rnY = new Float32Array(nRep);
  const rnZ = new Float32Array(nRep);
  const rpZ = new Float32Array(nRep);
  for (let r = 0; r < nRep; r++) {
    const vs = repVerts[r];
    let sx = 0, sy = 0, sz = 0;
    for (let j = 0; j < vs.length; j++) {
      sx += nrm.getX(vs[j]);
      sy += nrm.getY(vs[j]);
      sz += nrm.getZ(vs[j]);
    }
    const l = Math.hypot(sx, sy, sz) || 1;
    rnX[r] = sx / l;
    rnY[r] = sy / l;
    rnZ[r] = sz / l;
    rpZ[r] = pos.getZ(vs[0]);
  }

  // 3 gentle Laplacian smoothing passes strictly on the flat top/bottom tail & tip caps
  for (let pass = 0; pass < 3; pass++) {
    const nx2 = rnX.slice();
    const ny2 = rnY.slice();
    const nz2 = rnZ.slice();
    for (let r = 0; r < nRep; r++) {
      const z = rpZ[r];
      const absNy = Math.abs(rnY[r]);
      if (absNy < 0.72) continue;
      const tailW = smoothstep(4.02, 4.46, z) * 0.58;
      const tipW = (1 - smoothstep(-4.48, -4.12, z)) * 0.35;
      const w = Math.max(tailW, tipW);
      if (w < 0.01) continue;
      const nbs = adj[r];
      let ax = rnX[r], ay = rnY[r], az = rnZ[r];
      const signY = rnY[r] >= 0 ? 1 : -1;
      for (const nb of nbs) {
        if (rnY[nb] * signY < 0.45) continue;
        ax += rnX[nb];
        ay += rnY[nb];
        az += rnZ[nb];
      }
      const l = Math.hypot(ax, ay, az) || 1;
      ax /= l; ay /= l; az /= l;
      let bx = lerp(rnX[r], ax, w);
      let by = lerp(rnY[r], ay, w);
      let bz = lerp(rnZ[r], az, w);
      const bl = Math.hypot(bx, by, bz) || 1;
      nx2[r] = bx / bl;
      ny2[r] = by / bl;
      nz2[r] = bz / bl;
    }
    rnX.set(nx2);
    rnY.set(ny2);
    rnZ.set(nz2);
  }

  const uvArr = new Float32Array(count * 2);
  const tanArr = new Float32Array(count * 4);
  for (let i = 0; i < count; i++) {
    const r = vertToRep[i];
    const nx = rnX[r];
    const ny = rnY[r];
    const nz = rnZ[r];
    nrm.setXYZ(i, nx, ny, nz);

    const x = pos.getX(i);
    const z = pos.getZ(i);
    // Slight normal unfold keeps bevel rim UVs non-degenerate
    const ux = x + nx * 0.03;
    const uz = z + nz * 0.03;
    uvArr[i * 2] = (ux + 1.05) / 2.1;
    uvArr[i * 2 + 1] = (uz + 4.75) / 9.5;

    // Explicit tangent aligned with +X (projected onto tangent plane), bitangent aligned with +Z
    let tx = 1.0 - nx * nx;
    let ty = -nx * ny;
    let tz = -nx * nz;
    let tl = Math.hypot(tx, ty, tz);
    if (tl < 1e-4) {
      tx = 0; ty = 1; tz = 0;
      tl = 1;
    }
    tx /= tl; ty /= tl; tz /= tl;

    // Right-handedness w = sign(dot(cross(N, T), (0, 0, 1)))
    const cx = ny * tz - nz * ty;
    const cy = nz * tx - nx * tz;
    const cz = nx * ty - ny * tx;
    const wSign = cz >= 0 ? 1.0 : -1.0;
    void cx; void cy;
    tanArr[i * 4] = tx;
    tanArr[i * 4 + 1] = ty;
    tanArr[i * 4 + 2] = tz;
    tanArr[i * 4 + 3] = wSign;
  }

  nrm.needsUpdate = true;
  geo.setAttribute("uv", new THREE.BufferAttribute(uvArr, 2));
  geo.setAttribute("uv1", new THREE.BufferAttribute(uvArr.slice(), 2));
  geo.setAttribute("tangent", new THREE.BufferAttribute(tanArr, 4));
}

function buildBrushedSteelMaps(aniso) {
  const S = 1024;
  const N = S * S;
  // Crisp longitudinal satin brush streaks running along V (handle-to-bowl axis)
  const brushA = fbmField(S, S, 360, 14, 3, 9101, 0.54, true, false);
  const brushB = fbmField(S, S, 512, 8, 2, 9127, 0.5, true, false);
  const patina = fbmField(S, S, 12, 16, 3, 9151, 0.5, false, false);

  // Subtle realistic faint hairline polish micro-scratches along V
  const scratch = new Float32Array(N);
  const rng = mulberry32(9181);
  for (let s = 0; s < 320; s++) {
    const x0 = rng() * S;
    const y0 = rng() * S;
    const len = 40 + rng() * 260;
    const drift = (rng() - 0.5) * 6.0;
    const amp = (rng() - 0.5) * 0.45;
    for (let t = 0; t < len; t++) {
      const yy = Math.floor(y0 + t);
      if (yy < 0 || yy >= S) continue;
      const xx = Math.floor(x0 + (t / len) * drift);
      if (xx < 0 || xx >= S) continue;
      scratch[yy * S + xx] += amp;
    }
  }

  const albC = makeCanvas(S, S);
  const albCtx = albC.getContext("2d");
  const albImg = albCtx.createImageData(S, S);
  const ad = albImg.data;
  const ormC = makeCanvas(S, S);
  const ormCtx = ormC.getContext("2d");
  const ormImg = ormCtx.createImageData(S, S);
  const od = ormImg.data;
  const hField = new Float32Array(N);

  // Warm-neutral 18/10 brushed stainless steel (avoids cool blue-grey cast and avoids yellow champagne)
  const cLo = hexToRgb("#cac7c0");
  const cHi = hexToRgb("#e4e1da");

  for (let y = 0; y < S; y++) {
    const v = y / (S - 1); // ~0.02 = bowl front tip (z=-4.57), ~0.98 = handle tail tip (z=+4.57)
    // Concave bowl interior (z in [-4.3, -1.0] -> v in [0.05, 0.39]) is slightly more burnished/polished
    const bowlMask = smoothstep(0.03, 0.14, v) * (1 - smoothstep(0.32, 0.44, v));
    // Softly calm brush streaks at the very rounded ends so rolled tips glint cleanly
    const endFade = smoothstep(0.02, 0.06, v) * (1 - smoothstep(0.93, 0.975, v));
    const row = y * S;
    for (let x = 0; x < S; x++) {
      const i = row + x;
      const br = 0.62 * brushA[i] + 0.38 * brushB[i];
      const pt = patina[i];
      const sc = clamp(scratch[i], -0.4, 0.4);
      const tone = clamp01(0.55 * br + 0.35 * pt + 0.12 + 0.08 * bowlMask + sc * 0.12);
      const cr = lerp(cLo[0], cHi[0], tone);
      const cg = lerp(cLo[1], cHi[1], tone);
      const cb = lerp(cLo[2], cHi[2], tone);

      hField[i] = ((br - 0.5) * 0.72 + sc * 0.45) * endFade * (1 - 0.35 * bowlMask);
      const ao = clamp(0.95 + 0.05 * br - 0.04 * bowlMask, 0.88, 1.0);
      const rough = clamp(lerp(0.215, 0.165, bowlMask) + (0.5 - br) * 0.075 + (0.5 - pt) * 0.025, 0.14, 0.27);
      const metal = clamp(0.95 + 0.02 * bowlMask - 0.02 * (1 - br), 0.93, 0.97);

      const k = i << 2;
      ad[k] = Math.round(cr * 255);
      ad[k + 1] = Math.round(cg * 255);
      ad[k + 2] = Math.round(cb * 255);
      ad[k + 3] = 255;
      od[k] = Math.round(ao * 255);
      od[k + 1] = Math.round(rough * 255);
      od[k + 2] = Math.round(metal * 255);
      od[k + 3] = 255;
    }
  }
  albCtx.putImageData(albImg, 0, 0);
  ormCtx.putImageData(ormImg, 0, 0);
  const normalC = heightToNormalCanvas(hField, S, S, 1.15, true, false);
  const opts = { wrapS: THREE.RepeatWrapping, wrapT: THREE.ClampToEdgeWrapping, aniso, flipY: false };
  return {
    map: makeCanvasTexture(albC, { ...opts, isColor: true }),
    normalMap: makeCanvasTexture(normalC, opts),
    ormTex: makeCanvasTexture(ormC, { ...opts, isAo: true }),
  };
}

/**
 * Builds a compact contact-shadow mesh snapped cleanly onto the top flap of `Napkin_FoldedLinen`
 * right beneath the spoon's bowl contact (z~-2.5), tail contact (z~+4.2), and arched stem.
 */
function buildSpoonContactShadow(napkinMesh, aniso) {
  const xMin = -1.15;
  const xMax = 0.85;
  const zMin = -4.62;
  const zMax = 4.68;
  const nx = 12;
  const nz = 32;

  // Extract upward-facing napkin triangles once for exact height fitting
  const tris = [];
  if (napkinMesh && napkinMesh.geometry && napkinMesh.geometry.attributes.position) {
    const p = napkinMesh.geometry.attributes.position;
    const idx = napkinMesh.geometry.index;
    const triCount = idx ? idx.count / 3 : p.count / 3;
    for (let t = 0; t < triCount; t++) {
      const i0 = idx ? idx.getX(t * 3) : t * 3;
      const i1 = idx ? idx.getX(t * 3 + 1) : t * 3 + 1;
      const i2 = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;
      const ax = p.getX(i0), ay = p.getY(i0), az = p.getZ(i0);
      const bx = p.getX(i1), by = p.getY(i1), bz = p.getZ(i1);
      const cx = p.getX(i2), cy = p.getY(i2), cz = p.getZ(i2);
      if (ay < 0.25 && by < 0.25 && cy < 0.25) continue;
      if (Math.max(ax, bx, cx) < xMin - 0.1 || Math.min(ax, bx, cx) > xMax + 0.1) continue;
      if (Math.max(az, bz, cz) < zMin - 0.1 || Math.min(az, bz, cz) > zMax + 0.1) continue;
      const ny = (bz - az) * (cx - ax) - (bx - ax) * (cz - az);
      if (Math.abs(ny) <= 1e-6) continue;
      tris.push(ax, ay, az, bx, by, bz, cx, cy, cz);
    }
  }

  function sampleNapkinY(x, z) {
    let bestY = -1e9;
    for (let k = 0; k < tris.length; k += 9) {
      const ax = tris[k], ay = tris[k + 1], az = tris[k + 2];
      const bx = tris[k + 3], by = tris[k + 4], bz = tris[k + 5];
      const cx = tris[k + 6], cy = tris[k + 7], cz = tris[k + 8];
      const v0x = cx - ax, v0z = cz - az;
      const v1x = bx - ax, v1z = bz - az;
      const v2x = x - ax, v2z = z - az;
      const d00 = v0x * v0x + v0z * v0z;
      const d01 = v0x * v1x + v0z * v1z;
      const d11 = v1x * v1x + v1z * v1z;
      const d20 = v2x * v0x + v2z * v0z;
      const d21 = v2x * v1x + v2z * v1z;
      const denom = d00 * d11 - d01 * d01;
      if (Math.abs(denom) < 1e-10) continue;
      const u = (d11 * d20 - d01 * d21) / denom;
      const v = (d00 * d21 - d01 * d20) / denom;
      if (u >= -1e-4 && v >= -1e-4 && u + v <= 1.0001) {
        const y = ay + u * (cy - ay) + v * (by - ay);
        if (y > bestY) bestY = y;
      }
    }
    return bestY > 0.1 ? bestY : 0.42;
  }

  const geo = new THREE.PlaneGeometry(xMax - xMin, zMax - zMin, nx, nz);
  geo.rotateX(-Math.PI * 0.5);
  const pos = geo.attributes.position;
  const uv = geo.attributes.uv;
  const cxMid = 0.5 * (xMin + xMax);
  const czMid = 0.5 * (zMin + zMax);
  const invSpanX = 1 / (xMax - xMin);
  const invSpanZ = 1 / (zMax - zMin);
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i) + cxMid;
    const z = pos.getZ(i) + czMid;
    const y = sampleNapkinY(x, z) + 0.004;
    pos.setXYZ(i, x, y, z);
    // Explicit UV so flipY=false canvas iy=0 (v=0) maps strictly to zMin (bowl tip)
    uv.setXY(i, (x - xMin) * invSpanX, (z - zMin) * invSpanZ);
  }
  pos.needsUpdate = true;
  uv.needsUpdate = true;
  geo.computeVertexNormals();

  // Bake crisp contact shadow alpha map (strong at bowl & tail rest patches, soft under raised arch)
  const W = 256;
  const H = 512;
  const c = makeCanvas(W, H);
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(W, H);
  const d = img.data;
  for (let iy = 0; iy < H; iy++) {
    const v = iy / (H - 1); // flipY=false: 0 -> zMin (-4.62), 1 -> zMax (+4.68)
    const z = lerp(zMin, zMax, v);
    // Approximate spoon clearance above napkin along z
    const zBowl = (z + 2.55) / 1.38;
    const zTail = (z - 4.18) / 0.56;
    const bowlContact = Math.exp(-zBowl * zBowl);
    const tailContact = Math.exp(-zTail * zTail);
    const inStem = smoothstep(-2.4, -1.6, z) * (1 - smoothstep(3.8, 4.45, z));
    // Slight SE offset (+X, +Z) matching NW sun key light
    const archHeight = clamp01(Math.sin(clamp01((z + 2.5) / 6.7) * Math.PI));
    const xCenter = -0.15 + 0.03 + 0.09 * archHeight;
    const stemHalfW = lerp(0.15, 0.34, clamp01((z + 0.7) / 4.9));
    const edgeFade = smoothstep(0.02, 0.1, v) * (1 - smoothstep(0.9, 0.98, v));
    for (let ix = 0; ix < W; ix++) {
      const u = ix / (W - 1);
      const x = lerp(xMin, xMax, u);
      const dx = x - xCenter;
      const bowlA = bowlContact * Math.exp(-Math.pow((x + 0.12) / 0.54, 2)) * 0.52;
      const bowlCore = Math.exp(-Math.pow((x + 0.13) / 0.28, 2) - Math.pow((z + 2.55) / 0.66, 2)) * 0.44;
      const tailA = tailContact * Math.exp(-Math.pow((x + 0.12) / 0.26, 2)) * 0.56;
      const tailCore = Math.exp(-Math.pow((x + 0.13) / 0.16, 2) - Math.pow((z - 4.18) / 0.34, 2)) * 0.34;
      const stemSpread = stemHalfW + 0.12 * archHeight;
      const stemA = inStem * Math.exp(-Math.pow(dx / stemSpread, 2)) * lerp(0.32, 0.13, archHeight);
      const uFade = smoothstep(0.04, 0.16, u) * (1 - smoothstep(0.84, 0.96, u));
      const a = clamp((bowlA + bowlCore + tailA + tailCore + stemA) * edgeFade * uFade, 0, 0.74);
      const k = (iy * W + ix) << 2;
      // Warm deep umber-taupe shadow tinted like occluded oatmeal linen (never flat black)
      d[k] = 52;
      d[k + 1] = 40;
      d[k + 2] = 28;
      d[k + 3] = Math.round(a * 255);
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = makeCanvasTexture(c, { isColor: true, aniso, flipY: false });
  const mat = new THREE.MeshBasicMaterial({
    name: "Mat_SpoonContactShadow",
    map: tex,
    transparent: true,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = "Spoon_ContactShadow";
  mesh.castShadow = false;
  mesh.receiveShadow = false;
  mesh.raycast = () => {};
  mesh.renderOrder = 2;
  return { mesh, geo, mat, tex };
}

// ---------------------------------------------------------------------------
// 9. Volumetric-Feeling GLSL Curl-Noise Steam Plume (2 Draw Calls)
// ---------------------------------------------------------------------------

const STEAM_NOISE_GLSL = /* glsl */ `
float hash31(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.x + p.y) * p.z);
}

float vnoise3(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  vec3 u = f * f * (3.0 - 2.0 * f);
  float n000 = hash31(i + vec3(0.0, 0.0, 0.0));
  float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
  float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
  float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
  float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
  float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
  float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
  float n111 = hash31(i + vec3(1.0, 1.0, 1.0));
  float nx00 = mix(n000, n100, u.x);
  float nx10 = mix(n010, n110, u.x);
  float nx01 = mix(n001, n101, u.x);
  float nx11 = mix(n011, n111, u.x);
  float nxy0 = mix(nx00, nx10, u.y);
  float nxy1 = mix(nx01, nx11, u.y);
  return mix(nxy0, nxy1, u.z);
}

float fbmSteam(vec3 p) {
  float sum = 0.0;
  float amp = 0.54;
  sum += amp * vnoise3(p); p = p * 2.03 + vec3(13.1, 7.7, 5.3); amp *= 0.5;
  sum += amp * vnoise3(p); p = p * 2.07 + vec3(4.9, 19.3, 11.7); amp *= 0.5;
  sum += amp * vnoise3(p);
  #ifndef STEAM_LOW_OCTAVES
  p = p * 2.05 + vec3(17.2, 3.4, 23.8); amp *= 0.5;
  sum += amp * vnoise3(p);
  #endif
  return sum;
}

// Smooth divergence-free-like lateral curl offset for organic rising vapor eddies
vec3 curlDrift(vec3 p) {
  float e = 0.28;
  float nX1 = vnoise3(p + vec3(0.0, e, 0.0));
  float nX0 = vnoise3(p - vec3(0.0, e, 0.0));
  float nY1 = vnoise3(p + vec3(0.0, 0.0, e));
  float nY0 = vnoise3(p - vec3(0.0, 0.0, e));
  float nZ1 = vnoise3(p + vec3(e, 0.0, 0.0));
  float nZ0 = vnoise3(p - vec3(e, 0.0, 0.0));
  return vec3((nX1 - nX0) - (nY1 - nY0), (nY1 - nY0) * 0.45, (nZ1 - nZ0) - (nX1 - nX0));
}
`;

function buildMergedSteamShellsGeometry() {
  // 3 sparse FrontSide gently flaring curved sleeves (3 layers instead of 10 -> defeats CLT fog flattening
  // so distinct curling filaments remain separated by crystal-clear alpha=0 air gaps!).
  const layers = [
    { rBot: 0.68, rTop: 1.58, yBot: 5.14, yTop: 9.35, phase: 0.4, speed: 0.58, density: 1.0, twist: 0.85 },
    { rBot: 1.34, rTop: 2.52, yBot: 5.2, yTop: 9.75, phase: 2.55, speed: 0.5, density: 0.92, twist: -0.78 },
    { rBot: 1.94, rTop: 3.18, yBot: 5.26, yTop: 8.95, phase: 4.65, speed: 0.43, density: 0.72, twist: 0.65 },
  ];

  const segU = 36;
  const segV = 18;
  const vertsPerLayer = (segU + 1) * (segV + 1);
  const trisPerLayer = segU * segV * 2;
  const totalVerts = layers.length * vertsPerLayer;
  const totalIdx = layers.length * trisPerLayer * 3;

  const pos = new Float32Array(totalVerts * 3);
  const nrm = new Float32Array(totalVerts * 3);
  const uv = new Float32Array(totalVerts * 2);
  const layerAttr = new Float32Array(totalVerts * 4);
  const indices = new Uint16Array(totalIdx);

  let vOff = 0;
  let iOff = 0;
  for (let li = 0; li < layers.length; li++) {
    const L = layers[li];
    const baseV = vOff;
    for (let iv = 0; iv <= segV; iv++) {
      const v = iv / segV;
      // Soft trumpet expansion as rising warm air cools & entrains ambient room air
      const flare = Math.pow(v, 0.82);
      const r = lerp(L.rBot, L.rTop, flare);
      const y = lerp(L.yBot, L.yTop, v);
      // Slight gentle static S-lean toward warm sunlit room draft (+X, +Z away from NW window)
      const leanX = Math.sin(v * Math.PI * 1.15 + L.phase) * 0.24 * v + 0.32 * v * v;
      const leanZ = Math.cos(v * Math.PI * 0.95 + L.phase * 1.3) * 0.18 * v + 0.16 * v * v;
      for (let iu = 0; iu <= segU; iu++) {
        const u = iu / segU;
        const ang = u * Math.PI * 2;
        const ca = Math.cos(ang);
        const sa = Math.sin(ang);
        // Subtle organic cross-section ripple so sleeves never look like rigid mechanical cones
        const wobble = 1.0 + 0.11 * Math.sin(ang * 3 + v * 3.5 + L.phase) * v;
        const rr = r * wobble;
        pos[vOff * 3] = ca * rr + leanX;
        pos[vOff * 3 + 1] = y;
        pos[vOff * 3 + 2] = sa * rr + leanZ;

        nrm[vOff * 3] = ca;
        nrm[vOff * 3 + 1] = 0.08;
        nrm[vOff * 3 + 2] = sa;

        uv[vOff * 2] = u;
        uv[vOff * 2 + 1] = v;

        layerAttr[vOff * 4] = L.phase;
        layerAttr[vOff * 4 + 1] = L.speed;
        layerAttr[vOff * 4 + 2] = L.density;
        layerAttr[vOff * 4 + 3] = L.twist;
        vOff++;
      }
    }
    for (let iv = 0; iv < segV; iv++) {
      for (let iu = 0; iu < segU; iu++) {
        const a = baseV + iv * (segU + 1) + iu;
        const b = a + 1;
        const c = a + (segU + 1);
        const d = c + 1;
        indices[iOff++] = a;
        indices[iOff++] = c;
        indices[iOff++] = b;
        indices[iOff++] = b;
        indices[iOff++] = c;
        indices[iOff++] = d;
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setAttribute("normal", new THREE.BufferAttribute(nrm, 3));
  geo.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  geo.setAttribute("aLayer", new THREE.BufferAttribute(layerAttr, 4));
  geo.setIndex(new THREE.BufferAttribute(indices, 1));
  geo.computeVertexNormals();
  // Verify outward winding so THREE.FrontSide renders cleanly from every azimuth
  let outDot = 0;
  for (let i = 0; i < pos.length; i += 3) {
    outDot += pos[i] * geo.attributes.normal.array[i] + pos[i + 2] * geo.attributes.normal.array[i + 2];
  }
  if (outDot < 0) {
    for (let i = 0; i < indices.length; i += 3) {
      const tmp = indices[i + 1];
      indices[i + 1] = indices[i + 2];
      indices[i + 2] = tmp;
    }
    geo.index.needsUpdate = true;
    geo.computeVertexNormals();
  }
  geo.boundingBox = new THREE.Box3(new THREE.Vector3(-4.0, 5.0, -4.0), new THREE.Vector3(4.2, 10.4, 4.2));
  geo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0.15, 7.6, 0.1), 5.0);
  return geo;
}

function createVolumetricSteamPlume(mugGroup, sunDir, isSoftwareWebGL, initialOpacity) {
  const group = new THREE.Group();
  group.name = "Cafe_SteamPlume";
  if (mugGroup) {
    group.position.copy(mugGroup.position);
  }
  const initSun = (sunDir ? sunDir.clone() : new THREE.Vector3(-0.526, 0.631, -0.561)).normalize();

  const sharedUniforms = {
    uTime: { value: 0.0 },
    uSunDir: { value: initSun },
    uOpacity: { value: clamp(initialOpacity, 0, 2) },
    uRimY: { value: (mugGroup ? mugGroup.position.y : 0) + 5.26 },
  };

  const defines = isSoftwareWebGL ? { STEAM_LOW_OCTAVES: 1 } : {};

  // Draw Call 1: Nested flaring curl-noise curved volumetric sleeves
  const shellGeo = buildMergedSteamShellsGeometry();
  const shellMat = new THREE.ShaderMaterial({
    name: "Mat_CafeSteamShells",
    defines,
    uniforms: sharedUniforms,
    vertexShader: /* glsl */ `
      attribute vec4 aLayer;
      uniform float uTime;
      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
      varying vec3 vLocalPos;
      varying vec4 vLayer;

      void main() {
        vUv = uv;
        vLayer = aLayer;
        float v = uv.y;
        float phase = aLayer.x;
        float spd = aLayer.y;
        // Gentle buoyant convective sway (pinned at base v=0 so it never clips mug rim)
        float swayAmp = v * v * 0.42;
        vec3 p = position;
        p.x += sin(uTime * spd * 1.45 + v * 3.1 + phase) * swayAmp;
        p.z += cos(uTime * spd * 1.18 + v * 2.6 + phase * 1.37) * swayAmp * 0.85;
        vLocalPos = p;

        vec4 wp = modelMatrix * vec4(p, 1.0);
        vWorldPos = wp.xyz;
        vec3 wn = mat3(modelMatrix) * normal;
        vWorldNormal = wn / max(length(wn), 1e-5);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uSunDir;
      uniform float uOpacity;
      uniform float uRimY;
      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
      varying vec3 vLocalPos;
      varying vec4 vLayer;

      ${STEAM_NOISE_GLSL}

      void main() {
        vec3 toCam = cameraPosition - vWorldPos;
        vec3 V = toCam / max(length(toCam), 1e-5);
        vec3 N = vWorldNormal / max(length(vWorldNormal), 1e-5);
        vec3 L = uSunDir / max(length(uSunDir), 1e-5);

        // Smooth overhead pitch fade so top-down view has zero smudge over the latte art
        float pitchFade = 1.0 - smoothstep(0.68, 0.88, abs(V.y));
        if (pitchFade < 0.004) discard;

        // Grazing silhouette Fresnel fade so curved cylinder edges are completely invisible
        float ndv = abs(dot(N, V));
        float edgeFade = smoothstep(0.10, 0.56, ndv);
        if (edgeFade < 0.004) discard;

        float v = vUv.y;
        float phase = vLayer.x;
        float spd = vLayer.y;
        float densW = vLayer.z;
        float twist = vLayer.w;

        // Generous soft bottom emergence & tapered top dissipation (zero hard edges, won't veil window sill)
        float vFadeIn = smoothstep(0.0, 0.20, v);
        float vFadeOut = 1.0 - smoothstep(0.28, 0.88, v);
        // Strictly alpha=0 at/below mug rim crest; gentle gossamer emergence so rear inner-rim speckles stay crisp
        float rimClear = smoothstep(uRimY + 0.14, uRimY + 1.08, vWorldPos.y);
        if (rimClear < 0.004) discard;

        // Seamless cylindrical 3D coordinates with helical curl & crisp upward buoyancy
        float ang = vUv.x * 6.2831853 + v * twist * 2.5 + sin(uTime * spd * 0.72 + phase) * 0.62;
        vec3 baseCoord = vec3(
          cos(ang) * (1.28 + 0.58 * v),
          v * 2.85 - uTime * spd * 1.48 + phase * 1.7,
          sin(ang) * (1.28 + 0.58 * v)
        );

        // Domain-warped FBM with strong curl-like vortex drift (distinct curling tendrils, zero fog blanket!)
        vec3 drift = curlDrift(baseCoord * 0.76 + vec3(phase, -uTime * 0.24, phase * 0.6));
        vec3 warped = baseCoord + drift * (0.92 + 0.98 * v);
        float n1 = fbmSteam(warped * 0.84 + vec3(0.0, -uTime * spd * 0.34, phase));
        float n2 = fbmSteam(warped * 1.48 + vec3(n1 * 1.65, -uTime * spd * 0.56, -n1 * 1.35));

        // Hard-thresholded sparse wispy filaments so ~65-75% of every shell drops cleanly to alpha = 0 (clear air!)
        float carrier = smoothstep(0.45, 0.78, n1);
        float ridge = 1.0 - abs(n2 * 2.0 - 1.0);
        float filament = pow(max(smoothstep(0.56, 0.95, ridge), 1e-4), 1.45);
        float subWisp = smoothstep(0.58, 0.88, n2) * smoothstep(0.52, 0.82, n1) * 0.24;
        float wisp = filament * carrier + subWisp;

        float alpha = wisp * vFadeIn * vFadeOut * edgeFade * pitchFade * rimClear * densW * 0.29 * uOpacity;
        alpha = clamp(alpha, 0.0, 0.21);
        if (alpha < 0.004) discard;

        // Crisp warm backlit/sidelit sunlit lift in linear HDR (strictly <= 1.0 below bloom knee)
        float backScatter = pow(max(dot(-V, L), 0.0), 2.0);
        float sideScatter = 0.5 + 0.5 * dot(N, L);
        float sunMix = clamp(0.28 * sideScatter + 0.56 * backScatter + 0.28 * filament, 0.0, 1.0);
        vec3 colAmbient = vec3(0.92, 0.88, 0.83);
        vec3 colSunlit = vec3(1.0, 0.97, 0.91);
        vec3 col = clamp(mix(colAmbient, colSunlit, sunMix), vec3(0.0), vec3(1.0));

        gl_FragColor = vec4(col, alpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    depthTest: true,
    side: THREE.FrontSide,
    blending: THREE.NormalBlending,
    toneMapped: false,
  });
  shellMat.customProgramCacheKey = () => (isSoftwareWebGL ? "cafe_steam_shells_lo_v2" : "cafe_steam_shells_v2");
  const shellMesh = new THREE.Mesh(shellGeo, shellMat);
  shellMesh.name = "Cafe_SteamShells";
  shellMesh.castShadow = false;
  shellMesh.receiveShadow = false;
  shellMesh.raycast = () => {};
  shellMesh.renderOrder = 4;
  group.add(shellMesh);

  // Draw Call 2: 3-4 tiny sparse GPU-animated interior curl wisps (zero broad fog blanket!)
  const puffCount = isSoftwareWebGL ? 3 : 4;
  const puffGeo = new THREE.PlaneGeometry(1, 1);
  const seedData = new Float32Array(puffCount * 4);
  const rng = mulberry32(9503);
  for (let i = 0; i < puffCount; i++) {
    seedData[i * 4] = i / puffCount + (rng() - 0.5) * 0.06; // staggered lifecycle phase
    seedData[i * 4 + 1] = rng() * Math.PI * 2; // spawn azimuth
    seedData[i * 4 + 2] = 0.25 + rng() * 1.25; // wide spawn radius across mug mouth (0.25..1.50)
    seedData[i * 4 + 3] = 0.82 + rng() * 0.42; // size/speed variation
  }
  puffGeo.setAttribute("aSeed", new THREE.InstancedBufferAttribute(seedData, 4));
  puffGeo.boundingBox = new THREE.Box3(new THREE.Vector3(-4.0, 4.8, -4.0), new THREE.Vector3(4.5, 11.6, 4.5));
  puffGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0.2, 8.2, 0.1), 5.4);

  const puffMat = new THREE.ShaderMaterial({
    name: "Mat_CafeSteamPuffs",
    defines,
    uniforms: sharedUniforms,
    vertexShader: /* glsl */ `
      attribute vec4 aSeed;
      uniform float uTime;
      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying float vAge;
      varying float vSeed;

      void main() {
        vUv = uv;
        float spd = 0.19 * aSeed.w;
        float age = fract(uTime * spd + aSeed.x);
        vAge = age;
        vSeed = aSeed.y;

        float az = aSeed.y + age * (1.25 * (aSeed.w - 0.95));
        float rad = aSeed.z * (0.85 + 0.72 * age);
        // Gentle lateral vortex drift + slight warm draft away from NW window
        float cx = cos(az) * rad + sin(age * 4.4 + aSeed.y * 2.1) * (0.28 + 0.35 * age) + 0.34 * age * age;
        float cz = sin(az) * rad + cos(age * 3.7 + aSeed.y * 1.7) * (0.24 + 0.28 * age) + 0.18 * age * age;
        float cy = 5.38 + age * 3.85;

        vec4 centerWS = modelMatrix * vec4(cx, cy, cz, 1.0);
        // True camera-facing quad extracted directly from viewMatrix (zero JS billboarding!)
        vec3 camRight = vec3(viewMatrix[0][0], viewMatrix[1][0], viewMatrix[2][0]);
        vec3 camUp = vec3(viewMatrix[0][1], viewMatrix[1][1], viewMatrix[2][1]);
        float rot = aSeed.y + age * 0.9 * (aSeed.w > 1.0 ? 1.0 : -1.0);
        float cr = cos(rot);
        float sr = sin(rot);
        vec2 lp = vec2(position.x * cr - position.y * sr, position.x * sr + position.y * cr);
        float size = (1.55 + 2.35 * pow(max(age, 1e-4), 0.72)) * aSeed.w;

        vec3 wp = centerWS.xyz + (camRight * lp.x + camUp * lp.y) * size;
        vWorldPos = wp;
        gl_Position = projectionMatrix * viewMatrix * vec4(wp, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uSunDir;
      uniform float uOpacity;
      uniform float uRimY;
      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying float vAge;
      varying float vSeed;

      ${STEAM_NOISE_GLSL}

      void main() {
        vec2 p = vUv * 2.0 - 1.0;
        float r2 = dot(p, p);
        if (r2 > 0.96) discard;
        float r = sqrt(max(r2, 1e-6));

        vec3 toCam = cameraPosition - vWorldPos;
        vec3 V = toCam / max(length(toCam), 1e-5);
        float pitchFade = 1.0 - smoothstep(0.66, 0.86, abs(V.y));
        if (pitchFade < 0.004) discard;

        // Generous circular radial feather so zero quad corners ever exist
        float radial = 1.0 - smoothstep(0.12, 0.88, r);
        float ageFade = smoothstep(0.0, 0.22, vAge) * (1.0 - smoothstep(0.36, 0.92, vAge));
        float rimClear = smoothstep(uRimY + 0.08, uRimY + 0.82, vWorldPos.y);
        if (rimClear < 0.004) discard;

        vec3 nc = vec3(p * 1.95, vAge * 2.5 + vSeed * 3.1 - uTime * 0.22);
        vec3 dr = curlDrift(nc * 0.9);
        float n = fbmSteam(nc + dr * 0.82);
        // Sparse ridge-thresholded wisp (never a uniform fuzzy fog circle)
        float ridge = 1.0 - abs(n * 2.0 - 1.0);
        float wisp = smoothstep(0.64, 0.94, ridge) * smoothstep(0.46, 0.78, n);
        float softCore = wisp * radial;

        float alpha = softCore * ageFade * pitchFade * rimClear * 0.075 * uOpacity;
        alpha = clamp(alpha, 0.0, 0.09);
        if (alpha < 0.004) discard;

        vec3 L = uSunDir / max(length(uSunDir), 1e-5);
        float backScatter = pow(max(dot(-V, L), 0.0), 2.0);
        vec3 col = clamp(mix(vec3(0.92, 0.88, 0.83), vec3(1.0, 0.97, 0.91), 0.35 + 0.55 * backScatter + 0.1 * wisp), vec3(0.0), vec3(1.0));
        gl_FragColor = vec4(col, alpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    depthTest: true,
    side: THREE.DoubleSide,
    blending: THREE.NormalBlending,
    toneMapped: false,
  });
  puffMat.customProgramCacheKey = () => (isSoftwareWebGL ? "cafe_steam_puffs_lo_v2" : "cafe_steam_puffs_v2");
  const puffMesh = new THREE.InstancedMesh(puffGeo, puffMat, puffCount);
  puffMesh.name = "Cafe_SteamPuffs";
  const ident = new THREE.Matrix4();
  for (let i = 0; i < puffCount; i++) puffMesh.setMatrixAt(i, ident);
  puffMesh.instanceMatrix.needsUpdate = true;
  puffMesh.castShadow = false;
  puffMesh.receiveShadow = false;
  puffMesh.raycast = () => {};
  puffMesh.frustumCulled = false;
  puffMesh.renderOrder = 5;
  group.add(puffMesh);

  return { group, sharedUniforms, shellGeo, shellMat, puffGeo, puffMat };
}

// ---------------------------------------------------------------------------
// 10. Public Entry Point: `upgradeCafeProps(...)`
// ---------------------------------------------------------------------------

export function upgradeCafeProps({
  mugGroup = null,
  napkinGroup = null,
  steamParent = null,
  sunDir = null,
  maxAnisotropy = 8,
  injectCohesion = null,
  isSoftwareWebGL = false,
  envMapIntensityScale = 1.0,
  steamOpacity = 1.0,
  latteYawOffset = 0.0,
} = {}) {
  const aniso = Math.max(1, Math.min(16, Number(maxAnisotropy) || 8));
  const envScale = Number.isFinite(envMapIntensityScale) ? envMapIntensityScale : 1.0;

  const ownedGeos = [];
  const ownedMats = [];
  const ownedTexs = [];
  const addedNodes = [];
  const envTracked = []; // [{ mat, base }]
  const materials = {};
  let disposed = false;

  const trackMat = (key, mat, baseEnv) => {
    ownedMats.push(mat);
    materials[key] = mat;
    if (typeof baseEnv === "number") envTracked.push({ mat, base: baseEnv });
    return mat;
  };
  const trackTex = (t) => {
    if (t) ownedTexs.push(t);
    return t;
  };

  let latteMesh = null;
  let cremaClingMesh = null;
  let spoonShadowMesh = null;
  let steamRig = null;
  let ready = Promise.resolve();

  // --- A. Upgrade `Prop_MugCoasterCup` ---
  if (mugGroup) {
    const bowlMaps = buildMugBowlMaps(aniso);
    const handleMaps = buildMugHandleMaps(aniso);
    const footMaps = buildRawClayFootMaps(aniso);
    const corkMaps = buildCorkCoasterMaps(aniso);
    const travMaps = buildTravertineCoasterMaps(aniso);
    for (const m of [bowlMaps, handleMaps, footMaps, corkMaps, travMaps]) {
      trackTex(m.map);
      trackTex(m.normalMap);
      trackTex(m.ormTex);
      trackTex(m.ccTex);
    }

    const bowlMat = trackMat(
      "mugBowl",
      new THREE.MeshPhysicalMaterial({
        name: "Mat_SpeckledOatmealStonewareBowl",
        color: 0xffffff,
        map: bowlMaps.map,
        normalMap: bowlMaps.normalMap,
        normalScale: new THREE.Vector2(0.72, 0.72),
        roughness: 1.0,
        roughnessMap: bowlMaps.ormTex,
        metalness: 0.0,
        aoMap: bowlMaps.ormTex,
        aoMapIntensity: 0.82,
        clearcoat: 1.0,
        clearcoatMap: bowlMaps.ccTex,
        clearcoatRoughness: 1.0,
        clearcoatRoughnessMap: bowlMaps.ccTex,
        ior: 1.5,
        envMapIntensity: 1.24 * envScale,
      }),
      1.24
    );
    applyCohesion(injectCohesion, bowlMat, 0.82, 0.85);

    const handleMat = trackMat(
      "mugHandle",
      new THREE.MeshPhysicalMaterial({
        name: "Mat_SpeckledOatmealStonewareHandle",
        color: 0xffffff,
        map: handleMaps.map,
        normalMap: handleMaps.normalMap,
        normalScale: new THREE.Vector2(0.62, 0.62),
        roughness: 1.0,
        roughnessMap: handleMaps.ormTex,
        metalness: 0.0,
        aoMap: handleMaps.ormTex,
        aoMapIntensity: 0.88,
        clearcoat: 0.64,
        clearcoatRoughness: 0.098,
        ior: 1.5,
        envMapIntensity: 1.22 * envScale,
      }),
      1.22
    );
    applyCohesion(injectCohesion, handleMat, 0.82, 0.85);

    const footMat = trackMat(
      "mugFoot",
      new THREE.MeshStandardMaterial({
        name: "Mat_RawToastedStonewareFoot",
        color: 0xffffff,
        map: footMaps.map,
        normalMap: footMaps.normalMap,
        normalScale: new THREE.Vector2(1.05, 1.05),
        roughness: 1.0,
        roughnessMap: footMaps.ormTex,
        metalness: 0.0,
        aoMap: footMaps.ormTex,
        aoMapIntensity: 0.9,
        envMapIntensity: 0.45 * envScale,
      }),
      0.45
    );
    applyCohesion(injectCohesion, footMat, 0.85, 0.85);

    const corkMat = trackMat(
      "coasterCork",
      new THREE.MeshStandardMaterial({
        name: "Mat_VoronoiNaturalCork",
        color: 0xffffff,
        map: corkMaps.map,
        normalMap: corkMaps.normalMap,
        normalScale: new THREE.Vector2(1.22, 1.22),
        roughness: 1.0,
        roughnessMap: corkMaps.ormTex,
        metalness: 0.0,
        aoMap: corkMaps.ormTex,
        aoMapIntensity: 0.92,
        envMapIntensity: 0.38 * envScale,
      }),
      0.38
    );
    applyCohesion(injectCohesion, corkMat, 0.82, 0.85);

    const travMat = trackMat(
      "coasterTravertine",
      new THREE.MeshStandardMaterial({
        name: "Mat_HonedVeinedTravertine",
        color: 0xffffff,
        map: travMaps.map,
        normalMap: travMaps.normalMap,
        normalScale: new THREE.Vector2(0.85, 0.85),
        roughness: 1.0,
        roughnessMap: travMaps.ormTex,
        metalness: 0.0,
        aoMap: travMaps.ormTex,
        aoMapIntensity: 0.88,
        envMapIntensity: 0.56 * envScale,
      }),
      0.56
    );
    applyCohesion(injectCohesion, travMat, 0.82, 0.85);

    // Latte material starts with a lightweight 64x64 crema placeholder and immediately upgrades to
    // the calibrated 1024x1024 photographic winged-tulip plate + pixel-aligned PBR when `ready` resolves.
    const fbCanvas = buildLatteFallbackAlbedo(64);
    const fbTex = trackTex(makeCanvasTexture(fbCanvas, { isColor: true, aniso, flipY: false }));

    const latteMat = trackMat(
      "latte",
      new THREE.MeshPhysicalMaterial({
        name: "Mat_PhotorealLatteMicrofoam",
        color: 0xffffff,
        map: fbTex,
        normalMap: null,
        normalScale: new THREE.Vector2(0.48, 0.48),
        roughness: 0.28,
        roughnessMap: null,
        metalness: 0.0,
        aoMap: null,
        aoMapIntensity: 0.76,
        clearcoat: 0.2,
        clearcoatMap: null,
        clearcoatRoughness: 0.12,
        clearcoatRoughnessMap: null,
        clearcoatNormalMap: null,
        clearcoatNormalScale: new THREE.Vector2(0.38, 0.38),
        ior: 1.33,
        specularIntensity: 0.46,
        sheen: 0.06,
        sheenRoughness: 0.68,
        sheenColor: new THREE.Color(0xf6ede0),
        envMapIntensity: 0.46 * envScale,
      }),
      0.46
    );
    applyCohesion(injectCohesion, latteMat, 0.32, 0.52);

    // Traverse mugGroup meshes and assign upgraded materials + meniscus geometry
    const mugMeshes = [];
    mugGroup.traverse((c) => {
      if (c.isMesh) mugMeshes.push(c);
    });
    for (const child of mugMeshes) {
      const mName = child.material?.name || "";
      const cName = child.name || "";
      const pName = child.parent?.name || "";
      child.raycast = () => {};

      if (cName === "Mug_LatteSurface" || /Latte/i.test(mName)) {
        const menGeo = buildLatteMeniscusGeometry();
        ownedGeos.push(menGeo);
        child.geometry = menGeo;
        child.material = latteMat;
        child.castShadow = false;
        child.receiveShadow = true;
        // Orient tulip gracefully toward the front-right seated Race View camera
        child.rotation.y = 0.2 - (mugGroup.rotation?.y || 0) + (Number(latteYawOffset) || 0);
        latteMesh = child;
      } else if (/Handle/i.test(cName) || /Handle/i.test(pName)) {
        ensureUv1(child.geometry);
        child.material = handleMat;
        child.castShadow = true;
        child.receiveShadow = true;
      } else if (/Foot/i.test(mName) || ((/Bowl/i.test(cName) || /Bowl/i.test(pName)) && (() => {
        child.geometry.computeBoundingBox();
        return (child.geometry.boundingBox?.max.y ?? 99) < 1.5;
      })())) {
        // Remap foot prim UV.y from [0.7436, 0.8548] -> [0, 1] for full crisp vertical resolution (bounds untouched!)
        if (!child.geometry.userData.__cafeFootUvRemapped && child.geometry.attributes.uv) {
          const uv = child.geometry.attributes.uv;
          const v0 = 0.7436;
          const invSpan = 1 / (0.8548 - v0);
          for (let i = 0; i < uv.count; i++) {
            uv.setY(i, clamp01((uv.getY(i) - v0) * invSpan));
          }
          uv.needsUpdate = true;
          child.geometry.userData.__cafeFootUvRemapped = true;
        }
        ensureUv1(child.geometry);
        child.material = footMat;
        child.castShadow = true;
        child.receiveShadow = true;
      } else if (/Coaster/i.test(cName) || /Coaster/i.test(pName) || /Cork|Travertine/i.test(mName)) {
        ensureUv1(child.geometry);
        let isCork = /Cork/i.test(mName);
        if (!isCork && !/Travertine/i.test(mName)) {
          child.geometry.computeBoundingBox();
          const bb = child.geometry.boundingBox;
          isCork = bb ? 0.5 * (bb.min.x + bb.max.x) < 0 : false;
        }
        child.material = isCork ? corkMat : travMat;
        child.castShadow = true;
        child.receiveShadow = true;
      } else if (/Bowl/i.test(cName) || /Bowl/i.test(pName) || /Stoneware/i.test(mName)) {
        ensureUv1(child.geometry);
        child.material = bowlMat;
        child.castShadow = true;
        child.receiveShadow = true;
      }
    }

    // Add lacy inner-wall wet crema cling ring parented to `mugGroup` (NOT inside `Mug_Bowl` -> getScaleAudit safe!)
    const clingMaps = buildCremaClingMaps(aniso);
    trackTex(clingMaps.map);
    trackTex(clingMaps.ormTex);
    const clingGeo = buildCremaClingGeometry();
    ownedGeos.push(clingGeo);
    const clingMat = trackMat(
      "cremaCling",
      new THREE.MeshPhysicalMaterial({
        name: "Mat_CremaClingRing",
        color: 0xffffff,
        map: clingMaps.map,
        roughness: 1.0,
        roughnessMap: clingMaps.ormTex,
        metalness: 0.0,
        clearcoat: 0.24,
        clearcoatRoughness: 0.22,
        transparent: true,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -2,
        polygonOffsetUnits: -2,
        side: THREE.FrontSide,
        envMapIntensity: 0.48 * envScale,
      }),
      0.48
    );
    cremaClingMesh = new THREE.Mesh(clingGeo, clingMat);
    cremaClingMesh.name = "Mug_CremaClingRing";
    cremaClingMesh.castShadow = false;
    cremaClingMesh.receiveShadow = true;
    cremaClingMesh.raycast = () => {};
    cremaClingMesh.renderOrder = 2;
    mugGroup.add(cremaClingMesh);
    addedNodes.push(cremaClingMesh);

    // Mount volumetric GLSL curl-noise steam plume under `steamParent` (hidden automatically by captureBoardPng!)
    const targetSteamParent = steamParent || mugGroup.parent || mugGroup;
    steamRig = createVolumetricSteamPlume(mugGroup, sunDir, isSoftwareWebGL, steamOpacity);
    if (targetSteamParent === mugGroup) {
      steamRig.group.position.set(0, 0, 0);
      steamRig.group.rotation.y = -(mugGroup.rotation?.y || 0);
    }
    targetSteamParent.add(steamRig.group);
    addedNodes.push(steamRig.group);
    ownedGeos.push(steamRig.shellGeo, steamRig.puffGeo);
    ownedMats.push(steamRig.shellMat, steamRig.puffMat);
    materials.steamShells = steamRig.shellMat;
    materials.steamPuffs = steamRig.puffMat;

    // Decode calibrated 1024x1024 inline JPEG latte plate (zero network requests, Origin:null safe)
    if (typeof Image !== "undefined" && LATTE_ART_DATA_URI) {
      ready = new Promise((resolve) => {
        const img = new Image();
        img.decoding = "sync";
        img.onload = () => {
          if (disposed) {
            resolve();
            return;
          }
          try {
            const S = 1024;
            const c = makeCanvas(S, S);
            const ctx = c.getContext("2d");
            ctx.drawImage(img, 0, 0, S, S);
            const hiTex = trackTex(makeCanvasTexture(c, { isColor: true, aniso, flipY: false }));
            latteMat.map = hiTex;
            try {
              const pbr = deriveLattePbrFromAlbedo(c, aniso);
              trackTex(pbr.normalTex);
              trackTex(pbr.ormTex);
              trackTex(pbr.ccTex);
              latteMat.normalMap = pbr.normalTex;
              latteMat.roughness = 1.0;
              latteMat.roughnessMap = pbr.ormTex;
              latteMat.aoMap = pbr.ormTex;
              latteMat.clearcoat = 1.0;
              latteMat.clearcoatMap = pbr.ccTex;
              latteMat.clearcoatRoughness = 1.0;
              latteMat.clearcoatRoughnessMap = pbr.ccTex;
              latteMat.clearcoatNormalMap = pbr.normalTex;
            } catch (_) {
              latteMat.roughness = 0.2;
              latteMat.clearcoat = 0.32;
              latteMat.clearcoatRoughness = 0.12;
            }
            latteMat.needsUpdate = true;
          } catch (_) {
            // Keep procedural fallback safely
          }
          resolve();
        };
        img.onerror = () => resolve();
        img.src = LATTE_ART_DATA_URI;
      });
    }
  }

  // --- B. Upgrade `Prop_NapkinSpoon` ---
  if (napkinGroup) {
    const linenMaps = buildLinenNapkinMaps(aniso);
    const steelMaps = buildBrushedSteelMaps(aniso);
    for (const m of [linenMaps, steelMaps]) {
      trackTex(m.map);
      trackTex(m.normalMap);
      trackTex(m.ormTex);
    }

    const linenMat = trackMat(
      "napkinLinen",
      new THREE.MeshPhysicalMaterial({
        name: "Mat_WovenOatmealFlaxLinen",
        color: 0xffffff,
        map: linenMaps.map,
        normalMap: linenMaps.normalMap,
        normalScale: new THREE.Vector2(0.76, 0.76),
        roughness: 1.0,
        roughnessMap: linenMaps.ormTex,
        metalness: 0.0,
        aoMap: linenMaps.ormTex,
        aoMapIntensity: 0.9,
        sheen: 0.56,
        sheenRoughness: 0.72,
        sheenColor: new THREE.Color(0xf7f1e6),
        envMapIntensity: 0.52 * envScale,
      }),
      0.52
    );
    applyCohesion(injectCohesion, linenMat, 0.85, 0.85);

    const steelMat = trackMat(
      "spoonSteel",
      new THREE.MeshPhysicalMaterial({
        name: "Mat_BrushedStainlessEspressoSpoon",
        color: 0xffffff,
        map: steelMaps.map,
        normalMap: steelMaps.normalMap,
        normalScale: new THREE.Vector2(0.34, 0.34),
        roughness: 1.0,
        roughnessMap: steelMaps.ormTex,
        metalness: 1.0,
        metalnessMap: steelMaps.ormTex,
        aoMap: steelMaps.ormTex,
        aoMapIntensity: 0.72,
        anisotropy: 0.56,
        anisotropyRotation: Math.PI * 0.5,
        envMapIntensity: 1.28 * envScale,
      }),
      1.28
    );
    applyCohesion(injectCohesion, steelMat, 0.25, 0.72);

    let napkinMesh = null;
    const napMeshes = [];
    napkinGroup.traverse((c) => {
      if (c.isMesh) napMeshes.push(c);
    });
    for (const child of napMeshes) {
      const mName = child.material?.name || "";
      const cName = child.name || "";
      child.raycast = () => {};
      if (/Spoon|Steel/i.test(cName) || /Steel/i.test(mName)) {
        if (!child.geometry.userData.__cafeSpoonRemapped) {
          smoothAndRemapSpoonGeometry(child.geometry);
          child.geometry.userData.__cafeSpoonRemapped = true;
        }
        ensureUv1(child.geometry);
        child.material = steelMat;
        child.castShadow = true;
        child.receiveShadow = true;
      } else if (/Napkin|Linen/i.test(cName) || /Linen/i.test(mName)) {
        ensureUv1(child.geometry);
        child.material = linenMat;
        child.castShadow = true;
        child.receiveShadow = true;
        napkinMesh = child;
      }
    }

    if (napkinMesh) {
      const sh = buildSpoonContactShadow(napkinMesh, aniso);
      spoonShadowMesh = sh.mesh;
      ownedGeos.push(sh.geo);
      ownedMats.push(sh.mat);
      trackTex(sh.tex);
      materials.spoonShadow = sh.mat;
      napkinGroup.add(spoonShadowMesh);
      addedNodes.push(spoonShadowMesh);
    }
  }

  // Zero-allocation per-frame update (all billboarding & advection happen on the GPU)
  function update(elapsed = 0, _camera = null, liveSunDir = null) {
    if (disposed || !steamRig) return;
    const u = steamRig.sharedUniforms;
    u.uTime.value = Number.isFinite(elapsed) ? elapsed : 0;
    if (liveSunDir && liveSunDir.isVector3) {
      const len = liveSunDir.length();
      if (len > 1e-5) {
        u.uSunDir.value.copy(liveSunDir).multiplyScalar(1 / len);
      }
    }
    if (mugGroup) {
      const targetRimY = mugGroup.position.y + 5.26;
      if (u.uRimY.value !== targetRimY) u.uRimY.value = targetRimY;
    }
  }

  function setEnvScale(scale) {
    if (!Number.isFinite(scale)) return;
    for (let i = 0; i < envTracked.length; i++) {
      envTracked[i].mat.envMapIntensity = envTracked[i].base * scale;
    }
  }

  function setSteamOpacity(opacity) {
    if (!steamRig || !Number.isFinite(opacity)) return;
    steamRig.sharedUniforms.uOpacity.value = clamp(opacity, 0, 2);
  }

  function dispose() {
    if (disposed) return;
    disposed = true;
    for (let i = 0; i < addedNodes.length; i++) {
      const n = addedNodes[i];
      if (n.parent) n.parent.remove(n);
    }
    for (let i = 0; i < ownedGeos.length; i++) ownedGeos[i].dispose();
    for (let i = 0; i < ownedMats.length; i++) ownedMats[i].dispose();
    for (let i = 0; i < ownedTexs.length; i++) ownedTexs[i].dispose();
    addedNodes.length = 0;
    ownedGeos.length = 0;
    ownedMats.length = 0;
    ownedTexs.length = 0;
    envTracked.length = 0;
  }

  return {
    ready,
    update,
    setEnvScale,
    setSteamOpacity,
    dispose,
    refs: {
      latteMesh,
      cremaClingMesh,
      steamGroup: steamRig ? steamRig.group : null,
      spoonShadowMesh,
      materials,
    },
  };
}

// Calibrated 1024x1024 cross-polarized overhead latte-art albedo plate (radially bled dark
// hazelnut-espresso rim, zero white fringe pixels, zero network requests / Origin:null safe).
const LATTE_ART_DATA_URI = "data:image/jpeg;base64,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";
