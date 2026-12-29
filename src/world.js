/**
 * src/world.js — Elite CT Brain v2.7 Medium-Format Photoreal Scandinavian Kitchen,
 * Sunlit Sculpted European White-Oak Dining Table, Dual 6x6 Laser-Etched Beechwood & Slate
 * Race Boards (Foreground = YOU at z = +9.2, Background = AI Opponent at z = -9.2),
 * Coupled 2K POM, Two-Tier 4096+4096 Shadows, Fused Golden-Hour AgX,
 * All 10 Omni-Referenced 1:64 Collector Die-Cast Models in Shared THREE.BatchedMesh Pools,
 * Independent Dual Exit Gates, Tactile Tabletop Plaques & Fair Blind AI Back-Board PNG Capture
 * Project: Parking Bench · 6×6 Race — Human vs. Gemini AI (hydrogen-parking-bench)
 */

import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import {
  GRID_SPEC,
  BOARD_PHYSICS,
  PHYSICAL_SCALE_SPEC,
  VEHICLE_CLASSES,
  CURATED_FINISHES,
  DEMO_EVENTS,
  bus,
  state,
} from "./contract.js";
import * as vehiclesGlbMod from "./assets/vehiclesGlb.js";
import * as boardTrayGlbMod from "./assets/boardTrayGlb.js";
import * as kitchenPropsGlbMod from "./assets/kitchenPropsGlb.js";
import {
  PALE_WHITE_OAK_DATA_URI,
  BEECH_WOOD_DATA_URI,
  CREAM_LIMESTONE_DATA_URI,
} from "./assets/tabletopTextures.js";
import {
  isSoftwareWebGL,
  ensureTelemetry,
  registerInlineGlbBytes,
  getWindowGoboStrength,
  updateWorldCohesionUniforms,
  injectWorldCohesionHook,
  createCalibratedPBR,
  createFusedAgXComposer,
} from "./kits/world_cohesion_agx.js";
import { createTwoTierShadowRig } from "./kits/open_world_60fps.js";
import { upgradeCafeProps } from "./kits/cafe_props_upgrade.js";
import {
  BEECH_UV_LAYOUT,
  buildPhotoCoupledWhiteOakSuite,
  buildMatteOakFloorSuite,
  buildLimewashPlasterTextures,
  buildUpgradedBoardSlateSuite,
  buildUpgradedBoardBeechSuite,
  buildUpgradedContactShadowTextures,
  buildMetallicFlakeNormalMapV2,
  buildSecondaryLookdevTextures,
  applyBoxProjectedCargoUVs,
  stripBoxTruckInvertedBezelTris,
  buildBoxTruckWindowGeometries,
} from "./kits/tabletop_pbr_detail.js";

const BOARD_ROLES = ["human", "ai"];

/**
 * Canonical Dual-Board World Offsets on the Sunlit European White-Oak Table:
 *  - `human` (Foreground Board): z = +9.2 (front half of table, Row 3 F3 exit at worldZ = +8.10)
 *  - `ai`    (Background Board): z = -9.2 (back half of table,  Row 3 F3 exit at worldZ = -10.30)
 */
export const BOARD_OFFSETS = {
  human: { x: 0, z: 9.2 },
  ai: { x: 0, z: -9.2 },
};

/**
 * Self-contained 6x6 board-local metric constants (1.0 scene unit = 1.42 cm)
 * ensuring exact 6x6 geometry (`13.20 x 13.20` slate deck, `14.84 x 14.84` beech frame, F3 exit).
 */
const BOARD6 = {
  gridSize: 6,
  cellSize: 2.2,
  exitRow: 2, // 0-indexed Row 2 = 1-indexed Row "3" (`F3`), localZ = -1.10
  exitCol: 5, // Column "F"
  colLetters: "ABCDEF",
  deckY: 0.0,
  tableY: -0.16,
  railTopY: 0.44,
  innerHalf: 6.60,
  outerHalf: 7.42,
  bevelStartX: 6.96,
  bevelEndX: 7.42,
  exitZMin: -2.28,
  exitZMax: 0.08,
  cellToLocalX(col, length = 1) {
    return (col + (length - 1) * 0.5 - 2.5) * 2.2;
  },
  cellToLocalZ(row, length = 1) {
    return (row + (length - 1) * 0.5 - 2.5) * 2.2;
  },
  evalExitSurfaceY(worldX) {
    if (!(worldX > 6.96)) return 0.0;
    if (worldX >= 7.42) return -0.16;
    const u = (worldX - 6.96) / (7.42 - 6.96);
    const smooth = u * u * (3 - 2 * u);
    return -0.16 * smooth;
  },
};

/**
 * Deterministic Mulberry32 PRNG for reproducible procedural micro-grain & fallback textures.
 */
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

/**
 * Self-contained damped spherical OrbitControls matching Three.js OrbitControls API.
 */
class CourtyardOrbitControls {
  constructor(camera, domElement) {
    this.object = camera;
    this.domElement = domElement;
    this.target = new THREE.Vector3();

    this.enabled = true;
    this.enableDamping = true;
    this.dampingFactor = 0.085;
    this.enableRotate = true;
    this.enableZoom = true;
    this.enablePan = false;
    this.rotateSpeed = 0.76;
    this.zoomSpeed = 0.95;

    this.minDistance = 12.0;
    this.maxDistance = 145.0;
    this.minPolarAngle = 0.06;
    this.maxPolarAngle = Math.PI * 0.472;

    this._spherical = new THREE.Spherical();
    this._sphericalDelta = new THREE.Spherical(0, 0, 0);
    this._scale = 1;
    this._isDragging = false;
    this._activePointerId = null;
    this._lastX = 0;
    this._lastY = 0;
    this._offset = new THREE.Vector3();
    this._listeners = { start: [] };

    this._onPointerDown = (e) => {
      if (!this.enabled || !this.enableRotate) return;
      if (e.button !== 0 && e.button !== 2) return;
      if (e.defaultPrevented) return;
      this._isDragging = true;
      this._activePointerId = e.pointerId;
      this._lastX = e.clientX;
      this._lastY = e.clientY;
      this._emitStart();
    };

    this._onPointerMove = (e) => {
      if (!this._isDragging || !this.enabled || !this.enableRotate) return;
      if (this._activePointerId !== null && e.pointerId !== this._activePointerId) return;
      const dx = e.clientX - this._lastX;
      const dy = e.clientY - this._lastY;
      this._lastX = e.clientX;
      this._lastY = e.clientY;

      const element = this.domElement;
      const h = (element && element.clientHeight) || 800;
      const twoPi = 2 * Math.PI;
      this._sphericalDelta.theta -= (twoPi * dx * this.rotateSpeed) / h;
      this._sphericalDelta.phi -= (twoPi * dy * this.rotateSpeed) / h;
    };

    this._onPointerUp = (e) => {
      if (this._activePointerId !== null && e.pointerId !== this._activePointerId) return;
      this._isDragging = false;
      this._activePointerId = null;
    };

    this._onWheel = (e) => {
      if (!this.enabled || !this.enableZoom) return;
      e.preventDefault();
      this._emitStart();
      const zoomFactor = Math.pow(0.95, this.zoomSpeed);
      if (e.deltaY < 0) {
        this._scale *= zoomFactor;
      } else if (e.deltaY > 0) {
        this._scale /= zoomFactor;
      }
    };

    this._onContextMenu = (e) => {
      if (this.enabled) e.preventDefault();
    };

    if (domElement && domElement.addEventListener) {
      domElement.addEventListener("pointerdown", this._onPointerDown);
      window.addEventListener("pointermove", this._onPointerMove);
      window.addEventListener("pointerup", this._onPointerUp);
      window.addEventListener("pointercancel", this._onPointerUp);
      domElement.addEventListener("wheel", this._onWheel, { passive: false });
      domElement.addEventListener("contextmenu", this._onContextMenu);
    }
  }

  addEventListener(type, fn) {
    if (!this._listeners[type]) this._listeners[type] = [];
    this._listeners[type].push(fn);
  }

  _emitStart() {
    const arr = this._listeners.start;
    if (!arr) return;
    for (let i = 0; i < arr.length; i++) arr[i]();
  }

  cancelDrag() {
    this._isDragging = false;
    this._activePointerId = null;
    this._sphericalDelta.set(0, 0, 0);
    this._scale = 1;
  }

  syncFromCamera() {
    this._offset.copy(this.object.position).sub(this.target);
    this._spherical.setFromVector3(this._offset);
    this._sphericalDelta.set(0, 0, 0);
    this._scale = 1;
  }

  update() {
    this._offset.copy(this.object.position).sub(this.target);
    this._spherical.setFromVector3(this._offset);

    if (this.enableDamping) {
      this._spherical.theta += this._sphericalDelta.theta * this.dampingFactor;
      this._spherical.phi += this._sphericalDelta.phi * this.dampingFactor;
    } else {
      this._spherical.theta += this._sphericalDelta.theta;
      this._spherical.phi += this._sphericalDelta.phi;
    }

    this._spherical.phi = Math.max(
      this.minPolarAngle,
      Math.min(this.maxPolarAngle, this._spherical.phi)
    );
    this._spherical.makeSafe();

    this._spherical.radius *= this._scale;
    this._spherical.radius = Math.max(
      this.minDistance,
      Math.min(this.maxDistance, this._spherical.radius)
    );

    this._offset.setFromSpherical(this._spherical);
    this.object.position.copy(this.target).add(this._offset);
    this.object.lookAt(this.target);

    if (this.enableDamping) {
      this._sphericalDelta.theta *= 1 - this.dampingFactor;
      this._sphericalDelta.phi *= 1 - this.dampingFactor;
    } else {
      this._sphericalDelta.set(0, 0, 0);
    }
    this._scale = 1;
    return false;
  }

  dispose() {
    if (this.domElement && this.domElement.removeEventListener) {
      this.domElement.removeEventListener("pointerdown", this._onPointerDown);
      this.domElement.removeEventListener("wheel", this._onWheel);
      this.domElement.removeEventListener("contextmenu", this._onContextMenu);
    }
    window.removeEventListener("pointermove", this._onPointerMove);
    window.removeEventListener("pointerup", this._onPointerUp);
    window.removeEventListener("pointercancel", this._onPointerUp);
  }
}

/**
 * Deterministic fallback procedural texture builder if Image Data URI decode ever fails.
 */
function createProceduralFallbackTexture(kind) {
  const size = 256;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  const rng = mulberry32(kind === "oak" ? 0x10a4 : kind === "beech" ? 0xbee4 : 0xc1ae);

  if (kind === "limestone") {
    ctx.fillStyle = "#e6dfd3";
    ctx.fillRect(0, 0, size, size);
    for (let i = 0; i < 220; i++) {
      const a = 0.03 + rng() * 0.06;
      ctx.fillStyle = rng() > 0.5 ? `rgba(130, 120, 106, ${a})` : `rgba(252, 249, 242, ${a})`;
      ctx.beginPath();
      ctx.arc(rng() * size, rng() * size, 1 + rng() * 4.5, 0, Math.PI * 2);
      ctx.fill();
    }
  } else {
    const isOak = kind === "oak";
    ctx.fillStyle = isOak ? "#e1d0b8" : "#ecd4b4";
    ctx.fillRect(0, 0, size, size);
    for (let i = 0; i < 180; i++) {
      const alpha = 0.025 + rng() * 0.045;
      ctx.fillStyle = rng() > 0.5 ? `rgba(148, 122, 92, ${alpha})` : `rgba(252, 246, 236, ${alpha})`;
      if (isOak) {
        ctx.fillRect(0, rng() * size, size, 1 + rng() * 2.4);
      } else {
        ctx.fillRect(rng() * size, 0, 1 + rng() * 2.2, size);
      }
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Loads an inline Data URI texture with ZERO network requests (Origin: null safe).
 */
function loadDataUriTexture(dataUri, fallbackKind = "oak", { repeat = null, anisotropy = 8 } = {}) {
  const actualKind = typeof fallbackKind === "string" ? fallbackKind : "oak";
  const opts = fallbackKind && typeof fallbackKind === "object" ? fallbackKind : { repeat, anisotropy };
  const rep = opts.repeat || (opts.repeatX && opts.repeatY ? [opts.repeatX, opts.repeatY] : null);
  const aniso = opts.anisotropy || 8;

  return new Promise((resolve) => {
    const applySampling = (tex) => {
      tex.colorSpace = THREE.SRGBColorSpace;
      if (rep) {
        tex.wrapS = THREE.RepeatWrapping;
        tex.wrapT = THREE.RepeatWrapping;
        tex.repeat.set(rep[0], rep[1]);
      } else {
        tex.wrapS = THREE.ClampToEdgeWrapping;
        tex.wrapT = THREE.ClampToEdgeWrapping;
      }
      tex.anisotropy = aniso;
      tex.needsUpdate = true;
      return tex;
    };

    if (typeof Image === "undefined" || !dataUri) {
      resolve(applySampling(createProceduralFallbackTexture(actualKind)));
      return;
    }

    const img = new Image();
    img.decoding = "sync";
    img.onload = () => {
      const tex = new THREE.Texture(img);
      resolve(applySampling(tex));
    };
    img.onerror = () => {
      resolve(applySampling(createProceduralFallbackTexture(actualKind)));
    };
    img.src = dataUri;
  });
}

/**
 * High-Contrast Scene-Matched Scandinavian Studio-Kitchen HDR Equirectangular PMREM (`1024x512`).
 * Combines cool shaded plaster walls & deeper negative-fill behind the camera (giving chrome,
 * brushed stainless, and dark-tinted car glass crisp dark reflection ribbons) against bright HDR
 * NW casement window panes, an overhead cool daylight skylight strip (for angled hood/roof ribbons),
 * a warm front-left ceramic catchlight window, and a cool right-side rim card for dark-car separation.
 */
function buildSceneMatchedKitchenPMREM(renderer) {
  const W = 1024;
  const H = 512;
  const data = new Float32Array(W * H * 4);

  const worldUp = new THREE.Vector3(0, 1, 0);
  const makeBasis = (dx, dy, dz) => {
    const f = new THREE.Vector3(dx, dy, dz).normalize();
    const r = new THREE.Vector3().crossVectors(worldUp, f).normalize();
    const u = new THREE.Vector3().crossVectors(f, r).normalize();
    return { f, r, u };
  };

  // Main sunlit NW casement window — compact sharp mullioned strip shifted slightly W of 07 coupe
  // reflection (-0.43, 0.50, -0.75) so flat horizontal hoods stay rich while curves & windshields catch crisp panes
  const mainWin = makeBasis(-0.78, 0.38, -0.50);
  // Narrow overhead cool daylight skylight strip (misses 01 AI plaque & 08 straight-up; sleek fender ribbons)
  const skylight = makeBasis(-0.36, 0.82, -0.44);
  // Tall narrow front-left window catchlight (vertical specular ribbon across mug left-front shoulder & car flanks)
  const sideLeft = makeBasis(-0.88, 0.18, 0.10);
  // Sunlit left oak tabletop bounce reflection pool (continues the vertical specular ribbon down curved mug wall in 04)
  const sideLeftBounce = makeBasis(-0.82, -0.42, 0.06);
  // Restrained right-side cool sky rim card (preserves real mug core-shadow falloff while separating dark cars)
  const sideRight = makeBasis(0.78, 0.34, 0.52);
  // Subtle rear-right cool rim highlight
  const rearRight = makeBasis(0.68, 0.48, -0.55);
  const dir = new THREE.Vector3();

  const rectMask = (u, v, hw, hh, soft = 0.04) => {
    const ax = Math.abs(u);
    const ay = Math.abs(v);
    if (ax >= hw || ay >= hh) return 0.0;
    const ex = ax > hw - soft ? (hw - ax) / soft : 1.0;
    const ey = ay > hh - soft ? (hh - ay) / soft : 1.0;
    return ex * ex * (3.0 - 2.0 * ex) * ey * ey * (3.0 - 2.0 * ey);
  };

  for (let iy = 0; iy < H; iy++) {
    const v = (iy + 0.5) / H;
    const lat = (v - 0.5) * Math.PI;
    const cosLat = Math.cos(lat);
    const sinLat = Math.sin(lat);

    for (let ix = 0; ix < W; ix++) {
      const u = (ix + 0.5) / W;
      const lon = (u - 0.5) * Math.PI * 2.0;
      dir.set(cosLat * Math.cos(lon), sinLat, cosLat * Math.sin(lon));

      let r = 0.0;
      let g = 0.0;
      let b = 0.0;

      if (dir.y >= 0.0) {
        // Cool-neutral Scandinavian plaster interior with deeper +X/+Z negative fill for sculptural core shadows
        const upT = Math.pow(dir.y, 0.62);
        const backNeg = Math.max(0.0, dir.z * 0.50 + dir.x * 0.76) * (1.0 - upT * 0.32);
        const negScale = 1.0 - 0.72 * backNeg;
        // Thin dark architectural horizon band just above eye level for crisp metallic specular breaks
        const horizonDip = 1.0 - 0.28 * Math.exp(-dir.y * dir.y * 55.0);
        r = (0.20 + 0.11 * upT) * negScale * horizonDip;
        g = (0.235 + 0.135 * upT) * negScale * horizonDip;
        b = (0.285 + 0.165 * upT) * negScale * horizonDip;
      } else {
        // Warm pale white-oak tabletop bounce fading into darker room under-table shadow
        const dnT = Math.min(1.0, -dir.y * 1.55);
        const fade = 1.0 - 0.46 * dnT;
        r = 0.28 * fade;
        g = 0.23 * fade;
        b = 0.175 * fade;
      }

      // 1. Main NW sunlit casement window — compact 2x2 mullioned HDR strip (no broad diffuse washout)
      const mDot = dir.dot(mainWin.f);
      if (mDot > 0.52) {
        const uW = dir.dot(mainWin.r) / Math.max(0.25, mDot);
        const vW = dir.dot(mainWin.u) / Math.max(0.25, mDot);
        const mask = rectMask(uW, vW, 0.26, 0.20, 0.030);
        if (mask > 0.0) {
          const inVert = Math.abs(uW) < 0.015;
          const inHoriz = Math.abs(vW - 0.025) < 0.013;
          if (inVert || inHoriz) {
            r = 0.06;
            g = 0.055;
            b = 0.05;
          } else {
            const skyGrad = 0.86 + 0.26 * Math.max(0.0, (vW + 0.20) / 0.40);
            const sunCore = Math.exp(-((uW + 0.07) * (uW + 0.07) * 26.0 + (vW - 0.04) * (vW - 0.04) * 32.0)) * 0.80;
            const peak = (3.4 * skyGrad + sunCore) * mask;
            r += peak * 1.0;
            g += peak * 0.955;
            b += peak * 0.865;
          }
        }
      }

      // 2. Narrow overhead cool daylight skylight strip (crisp specular ribbons without pink-veiling flat roofs)
      const sDot = dir.dot(skylight.f);
      if (sDot > 0.62) {
        const uS = dir.dot(skylight.r) / sDot;
        const vS = dir.dot(skylight.u) / sDot;
        const mask = rectMask(uS, vS, 0.24, 0.055, 0.018);
        if (mask > 0.0) {
          const bar = Math.abs(uS) < 0.014 ? 0.10 : 1.0;
          const peak = 1.65 * mask * bar;
          r += peak * 0.92;
          g += peak * 0.97;
          b += peak * 1.0;
        }
      }

      // 3. Tall narrow front-left window catchlight (ripples vertically across mug throwing rings & left flanks)
      const lDot = dir.dot(sideLeft.f);
      if (lDot > 0.55) {
        const uL = dir.dot(sideLeft.r) / lDot;
        const vL = dir.dot(sideLeft.u) / lDot;
        const mask = rectMask(uL, vL, 0.095, 0.30, 0.024);
        if (mask > 0.0) {
          const bar = Math.abs(vL - 0.03) < 0.012 ? 0.14 : 1.0;
          const peak = 4.4 * mask * bar;
          r += peak * 1.0;
          g += peak * 0.96;
          b += peak * 0.89;
        }
      }

      // 3b. Bright sunlit oak tabletop pool reflection below left window (continues vertical ribbon on mug wall)
      const lbDot = dir.dot(sideLeftBounce.f);
      if (lbDot > 0.55) {
        const uB = dir.dot(sideLeftBounce.r) / lbDot;
        const vB = dir.dot(sideLeftBounce.u) / lbDot;
        const mask = rectMask(uB, vB, 0.14, 0.24, 0.050);
        if (mask > 0.0) {
          const peak = 3.4 * mask;
          r += peak * 1.0;
          g += peak * 0.94;
          b += peak * 0.84;
        }
      }

      // 4. Restrained right-side cool sky rim card (keeps right mug side in core shadow)
      const rDot = dir.dot(sideRight.f);
      if (rDot > 0.62) {
        const uR = dir.dot(sideRight.r) / rDot;
        const vR = dir.dot(sideRight.u) / rDot;
        const mask = rectMask(uR, vR, 0.14, 0.10, 0.04);
        if (mask > 0.0) {
          const peak = 0.72 * mask;
          r += peak * 0.74;
          g += peak * 0.87;
          b += peak * 1.0;
        }
      }

      // 5. Subtle rear-right cool rim highlight
      const rrDot = Math.max(0.0, dir.dot(rearRight.f));
      if (rrDot > 0.72) {
        const rimAmt = Math.pow((rrDot - 0.72) / 0.28, 3.0) * 0.60;
        r += rimAmt * 0.78;
        g += rimAmt * 0.89;
        b += rimAmt * 1.0;
      }

      const idx = (iy * W + ix) * 4;
      data[idx] = r;
      data[idx + 1] = g;
      data[idx + 2] = b;
      data[idx + 3] = 1.0;
    }
  }

  const hdrEquirect = new THREE.DataTexture(data, W, H, THREE.RGBAFormat, THREE.FloatType);
  hdrEquirect.mapping = THREE.EquirectangularReflectionMapping;
  hdrEquirect.colorSpace = THREE.LinearSRGBColorSpace;
  hdrEquirect.minFilter = THREE.LinearFilter;
  hdrEquirect.magFilter = THREE.LinearFilter;
  hdrEquirect.needsUpdate = true;

  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();
  const envRT = pmrem.fromEquirectangular(hdrEquirect);
  hdrEquirect.dispose();
  pmrem.dispose();
  return envRT;
}

/**
 * Coupled 1024x1024 Procedural Rift-Sawn European White-Oak PBR Texture Suite.
 */
function buildCoupledRiftOakPBRSuite() {
  const W = 1024;
  const H = 1024;
  const albedo = new Uint8Array(W * H * 4);
  const normal = new Uint8Array(W * H * 4);
  const orm = new Uint8Array(W * H * 4);
  const height = new Uint8Array(W * H);

  const sinLut = new Float32Array(4096);
  for (let i = 0; i < 4096; i++) {
    sinLut[i] = Math.sin((i / 4096) * Math.PI * 2.0);
  }

  const numPlanks = 6;
  const rng = mulberry32(0x20270a4);
  const plankPhase = new Int32Array(numPlanks);
  const plankTone = new Float32Array(numPlanks);
  const plankArchCenter = new Float32Array(numPlanks);
  const plankArchFreq = new Float32Array(numPlanks);
  for (let p = 0; p < numPlanks; p++) {
    plankPhase[p] = Math.floor(rng() * 4096);
    plankTone[p] = (rng() - 0.5) * 11.5;
    plankArchCenter[p] = 0.28 + rng() * 0.44;
    plankArchFreq[p] = 1.0 + rng() * 0.85;
  }

  const G = 64;
  const warpGrid = new Float32Array(G * G);
  for (let i = 0; i < G * G; i++) {
    warpGrid[i] = rng() - 0.5;
  }

  const N = 256;
  const noiseLut = new Float32Array(N * N);
  for (let i = 0; i < N * N; i++) {
    noiseLut[i] = rng();
  }

  const longArchLut = new Float32Array(W);
  for (let x = 0; x < W; x++) {
    const u = x / W;
    longArchLut[x] =
      Math.sin(u * Math.PI * 2.0) * 0.55 + Math.sin(u * Math.PI * 4.0 + 1.1) * 0.22;
  }

  for (let y = 0; y < H; y++) {
    const plankIdx = Math.min(numPlanks - 1, Math.floor((y * numPlanks) / H));
    const plankLocalY = ((y * numPlanks) % H) / H;
    const seamDist = Math.min(plankLocalY, 1.0 - plankLocalY);
    const seamGroove = seamDist < 0.0075 ? 1.0 - seamDist / 0.0075 : 0.0;
    const seamSign = plankLocalY < 0.5 ? -1.0 : 1.0;
    const pOff = plankPhase[plankIdx];
    const pTone = plankTone[plankIdx];
    const archC = plankArchCenter[plankIdx];
    const archF = plankArchFreq[plankIdx];

    const distFromHeart = Math.abs(plankLocalY - archC);
    const radialBase = Math.pow(distFromHeart + 0.055, 0.82) * 3950.0 * archF;

    const gy = (y / H) * G;
    const gy0 = gy & (G - 1);
    const gy1 = (gy0 + 1) & (G - 1);
    const fy = gy - Math.floor(gy);

    const ny = (y & 255) << 8;
    const nyPore = ((y * 3) & 255) << 8;
    const nyRay = ((y >> 2) & 255) << 8;
    const rowOff = y * W;

    for (let x = 0; x < W; x++) {
      const pix = rowOff + x;
      const idx = pix << 2;

      const gx = (x / W) * G * 0.35;
      const gx0 = gx & (G - 1);
      const gx1 = (gx0 + 1) & (G - 1);
      const fx = gx - Math.floor(gx);
      const w00 = warpGrid[gy0 * G + gx0];
      const w10 = warpGrid[gy0 * G + gx1];
      const w01 = warpGrid[gy1 * G + gx0];
      const w11 = warpGrid[gy1 * G + gx1];
      const smoothWarp =
        (w00 + (w10 - w00) * fx) * (1.0 - fy) + (w01 + (w11 - w01) * fx) * fy;

      const nFine = noiseLut[ny | (x & 255)];
      const archMod = longArchLut[(x + pOff) & (W - 1)] * 460.0 + smoothWarp * 520.0;
      const waveIdx = (Math.round(radialBase + archMod) + pOff) & 4095;
      const ring = sinLut[waveIdx];
      const ringSharp = ring > 0.0 ? Math.pow(ring, 1.85) : -Math.pow(-ring, 0.75) * 0.55;
      const ringSlope = sinLut[(waveIdx + 1024) & 4095];

      const poreSample = noiseLut[nyPore | ((x >> 3) & 255)];
      const isPore = poreSample > 0.825 && ring > 0.08 ? (poreSample - 0.825) * 5.7 : 0.0;

      const raySample = noiseLut[nyRay | ((x >> 5) & 255)];
      const medRay = raySample > 0.865 ? (raySample - 0.865) * 5.2 : 0.0;

      const hFloat = Math.max(
        0.05,
        Math.min(1.0, 0.79 - ringSharp * 0.085 - isPore * 0.48 - seamGroove * 0.58 + medRay * 0.04)
      );
      height[pix] = (hFloat * 255) | 0;

      const delta =
        -ringSharp * 14.5 -
        isPore * 24.0 -
        seamGroove * 36.0 +
        medRay * 9.5 +
        pTone +
        (nFine - 0.5) * 4.2;
      albedo[idx] = Math.max(124, Math.min(244, (212 + delta) | 0));
      albedo[idx + 1] = Math.max(108, Math.min(234, (190 + delta * 0.93) | 0));
      albedo[idx + 2] = Math.max(88, Math.min(218, (160 + delta * 0.83) | 0));
      albedo[idx + 3] = 255;

      const aoFloat = Math.max(0.42, Math.min(1.0, 1.0 - isPore * 0.38 - seamGroove * 0.48));
      const rghFloat = Math.max(
        0.34,
        Math.min(0.68, 0.45 + ringSharp * 0.055 + isPore * 0.20 + seamGroove * 0.20 - medRay * 0.11)
      );
      orm[idx] = (aoFloat * 255) | 0;
      orm[idx + 1] = (rghFloat * 255) | 0;
      orm[idx + 2] = 0;
      orm[idx + 3] = 255;

      const nx = isPore * 0.34 * (nFine - 0.5);
      const nyVal = ringSlope * 0.18 + seamGroove * seamSign * 0.54 - isPore * 0.26;
      normal[idx] = Math.max(0, Math.min(255, (128 + nx * 127) | 0));
      normal[idx + 1] = Math.max(0, Math.min(255, (128 + nyVal * 127) | 0));
      normal[idx + 2] = 248;
      normal[idx + 3] = 255;
    }
  }

  const configDataTex = (tex, isSrgb = false) => {
    tex.colorSpace = isSrgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.generateMipmaps = true;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.anisotropy = 8;
    tex.needsUpdate = true;
    return tex;
  };

  const albedoTex = configDataTex(new THREE.DataTexture(albedo, W, H, THREE.RGBAFormat), true);
  const normalTex = configDataTex(new THREE.DataTexture(normal, W, H, THREE.RGBAFormat), false);
  const ormTex = configDataTex(new THREE.DataTexture(orm, W, H, THREE.RGBAFormat), false);
  const heightTex = new THREE.DataTexture(height, W, H, THREE.RedFormat);
  heightTex.unpackAlignment = 1;
  configDataTex(heightTex, false);

  return { albedoTex, normalTex, ormTex, heightTex };
}

/**
 * Generates the deterministic 2048x2048 honed charcoal-slate 6x6 rolling deck texture:
 *  - Fine mineral charcoal-slate micro-grain (#292e36 .. #323842)
 *  - Flush silk-screened warm-ivory hairline 6x6 grid lines (1..5 internal dividers)
 *  - Subtle inner-rail perimeter ambient darkening + East Row 3 (F3, localZ in [-2.28, +0.08]) exit gap & chevrons
 */
function buildSlateDeckTexture6x6(maxAniso = 16) {
  const S = 2048;
  const canvas = document.createElement("canvas");
  canvas.width = S;
  canvas.height = S;
  const ctx = canvas.getContext("2d");

  const SLATE_UV_HALF = 7.5;
  const SLATE_UV_SPAN = SLATE_UV_HALF * 2.0;
  const innerHalf = BOARD6.innerHalf; // 6.60
  const wxToPx = (wx) => ((wx + SLATE_UV_HALF) / SLATE_UV_SPAN) * S;
  const wzToPy = (wz) => ((wz + SLATE_UV_HALF) / SLATE_UV_SPAN) * S;

  ctx.fillStyle = "#2b3038";
  ctx.fillRect(0, 0, S, S);

  const rng = mulberry32(0x64642026);
  for (let i = 0; i < 420; i++) {
    const cx = rng() * S;
    const cy = rng() * S;
    const r = 28 + rng() * 95;
    const bright = rng() > 0.5;
    const g = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
    g.addColorStop(0, bright ? "rgba(64, 72, 83, 0.052)" : "rgba(22, 26, 32, 0.056)");
    g.addColorStop(1, "rgba(43, 48, 56, 0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();
  }

  // Subtle mineral quartz/calcite hairline vein across honed slate
  ctx.save();
  ctx.strokeStyle = "rgba(188, 194, 204, 0.045)";
  ctx.lineWidth = 3.2;
  ctx.beginPath();
  ctx.moveTo(S * 0.08, S * 0.16);
  ctx.bezierCurveTo(S * 0.36, S * 0.30, S * 0.58, S * 0.44, S * 0.92, S * 0.68);
  ctx.stroke();
  ctx.restore();

  const grainTile = document.createElement("canvas");
  grainTile.width = 256;
  grainTile.height = 256;
  const gctx = grainTile.getContext("2d");
  const imgData = gctx.createImageData(256, 256);
  const d = imgData.data;
  for (let i = 0; i < d.length; i += 4) {
    const n = (rng() - 0.5) * 14;
    const v = Math.max(0, Math.min(255, Math.round(44 + n)));
    d[i] = v;
    d[i + 1] = Math.min(255, v + 4);
    d[i + 2] = Math.min(255, v + 10);
    d[i + 3] = 96;
  }
  gctx.putImageData(imgData, 0, 0);
  ctx.fillStyle = ctx.createPattern(grainTile, "repeat");
  ctx.fillRect(0, 0, S, S);

  const xMinPx = wxToPx(-innerHalf);
  const xMaxPx = wxToPx(innerHalf);
  const zMinPy = wzToPy(-innerHalf);
  const zMaxPy = wzToPy(innerHalf);
  const exitTopPy = wzToPy(BOARD6.exitZMin);
  const exitBotPy = wzToPy(BOARD6.exitZMax);
  const aoSpan = 34;

  const paintEdgeAO = (x0, y0, x1, y1, rx, ry, rw, rh) => {
    const g = ctx.createLinearGradient(x0, y0, x1, y1);
    g.addColorStop(0, "rgba(10, 13, 17, 0.36)");
    g.addColorStop(1, "rgba(10, 13, 17, 0)");
    ctx.fillStyle = g;
    ctx.fillRect(rx, ry, rw, rh);
  };

  paintEdgeAO(xMinPx, 0, xMinPx + aoSpan, 0, xMinPx - 8, zMinPy - 8, aoSpan + 8, zMaxPy - zMinPy + 16);
  paintEdgeAO(0, zMinPy, 0, zMinPy + aoSpan, xMinPx - 8, zMinPy - 8, xMaxPx - xMinPx + 16, aoSpan + 8);
  paintEdgeAO(0, zMaxPy, 0, zMaxPy - aoSpan, xMinPx - 8, zMaxPy - aoSpan, xMaxPx - xMinPx + 16, aoSpan + 8);
  paintEdgeAO(xMaxPx, 0, xMaxPx - aoSpan, 0, xMaxPx - aoSpan, zMinPy - 8, aoSpan + 8, exitTopPy - zMinPy + 8);
  paintEdgeAO(xMaxPx, 0, xMaxPx - aoSpan, 0, xMaxPx - aoSpan, exitBotPy, aoSpan + 8, zMaxPy - exitBotPy + 8);

  const bevelStartPx = wxToPx(BOARD6.bevelStartX);
  const bevelEndPx = wxToPx(BOARD6.bevelEndX);
  const lipGrad = ctx.createLinearGradient(bevelStartPx - 6, 0, bevelEndPx + 4, 0);
  lipGrad.addColorStop(0.0, "rgba(255, 250, 240, 0)");
  lipGrad.addColorStop(0.14, "rgba(232, 228, 220, 0.16)");
  lipGrad.addColorStop(0.55, "rgba(38, 43, 51, 0.08)");
  lipGrad.addColorStop(1.0, "rgba(18, 21, 26, 0.28)");
  ctx.fillStyle = lipGrad;
  ctx.fillRect(bevelStartPx - 6, exitTopPy - 6, bevelEndPx - bevelStartPx + 14, exitBotPy - exitTopPy + 12);

  ctx.save();
  ctx.lineCap = "butt";
  const gridInset = 0.055;
  const gLeft = wxToPx(-innerHalf + gridInset);
  const gRight = wxToPx(innerHalf - gridInset);
  const gTop = wzToPy(-innerHalf + gridInset);
  const gBot = wzToPy(innerHalf - gridInset);

  ctx.strokeStyle = "rgba(236, 230, 218, 0.44)";
  ctx.lineWidth = 2.4;

  for (let k = 1; k < BOARD6.gridSize; k++) {
    const px = wxToPx(-innerHalf + k * BOARD6.cellSize);
    ctx.beginPath();
    ctx.moveTo(px, gTop);
    ctx.lineTo(px, gBot);
    ctx.stroke();
  }

  const throatGuideEndPx = wxToPx(BOARD6.bevelStartX - 0.10);
  for (let k = 1; k < BOARD6.gridSize; k++) {
    const py = wzToPy(-innerHalf + k * BOARD6.cellSize);
    const endX = k === BOARD6.exitRow || k === BOARD6.exitRow + 1 ? throatGuideEndPx : gRight;
    ctx.beginPath();
    ctx.moveTo(gLeft, py);
    ctx.lineTo(endX, py);
    ctx.stroke();
  }

  const exitRowTopZ = -innerHalf + BOARD6.exitRow * BOARD6.cellSize; // -2.20
  const exitRowBotZ = exitRowTopZ + BOARD6.cellSize;                //  0.00
  ctx.strokeStyle = "rgba(236, 230, 218, 0.30)";
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  ctx.moveTo(gRight, gTop);
  ctx.lineTo(gLeft, gTop);
  ctx.lineTo(gLeft, gBot);
  ctx.lineTo(gRight, gBot);
  ctx.moveTo(gRight, gTop);
  ctx.lineTo(gRight, wzToPy(exitRowTopZ));
  ctx.moveTo(gRight, wzToPy(exitRowBotZ));
  ctx.lineTo(gRight, gBot);
  ctx.stroke();

  ctx.strokeStyle = "rgba(246, 241, 231, 0.64)";
  ctx.lineWidth = 2.2;
  const tick = 7.0;
  for (let kx = 1; kx < BOARD6.gridSize; kx++) {
    const px = wxToPx(-innerHalf + kx * BOARD6.cellSize);
    for (let kz = 1; kz < BOARD6.gridSize; kz++) {
      const py = wzToPy(-innerHalf + kz * BOARD6.cellSize);
      ctx.beginPath();
      ctx.moveTo(px - tick, py);
      ctx.lineTo(px + tick, py);
      ctx.moveTo(px, py - tick);
      ctx.lineTo(px, py + tick);
      ctx.stroke();
    }
  }

  // Silk-screened triple East exit chevrons (`>>>`) at F3 (`localZ = -1.10`)
  const exitCenterPy = wzToPy(BOARD6.cellToLocalZ(BOARD6.exitRow, 1));
  ctx.strokeStyle = "rgba(242, 232, 214, 0.46)";
  ctx.lineWidth = 3.2;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (const cxWorld of [5.45, 5.95, 6.45]) {
    const cx = wxToPx(cxWorld);
    const armX = 14;
    const armY = 24;
    ctx.beginPath();
    ctx.moveTo(cx - armX * 0.6, exitCenterPy - armY);
    ctx.lineTo(cx + armX * 0.6, exitCenterPy);
    ctx.lineTo(cx - armX * 0.6, exitCenterPy + armY);
    ctx.stroke();
  }
  ctx.restore();

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAniso;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Generates the 2048x2048 Mitered Steamed-Beechwood 6x6 Frame Texture + Laser-Etched `A..F` & `1..6` Rails:
 *  - 4 mitered 45-degree European beechwood grain quadrants (`North`/`South` horizontal grain, `West`/`East` vertical grain)
 *  - CNC laser-engraved column letters `A..F` along North & South rails + cell divider ticks
 *  - CNC laser-engraved row numbers `1..6` along West rail & `1, 2, 4, 5, 6` along East rail (Row 3 = open `F3` exit throat)
 */
function buildBeechFrameTexture6x6(beechImgTex, maxAniso = 16) {
  const S = 2048;
  const canvas = document.createElement("canvas");
  canvas.width = S;
  canvas.height = S;
  const ctx = canvas.getContext("2d");

  const FRAME_UV_HALF = 7.60;
  const FRAME_UV_SPAN = FRAME_UV_HALF * 2.0;
  const wxToPx = (wx) => ((wx + FRAME_UV_HALF) / FRAME_UV_SPAN) * S;
  const wzToPy = (wz) => ((wz + FRAME_UV_HALF) / FRAME_UV_SPAN) * S;

  // Build horizontal-grain steamed European beechwood tile (`512x512`)
  const tile = document.createElement("canvas");
  tile.width = 512;
  tile.height = 512;
  const tctx = tile.getContext("2d");
  tctx.fillStyle = "#e3c8a8";
  tctx.fillRect(0, 0, 512, 512);
  if (beechImgTex && beechImgTex.image) {
    tctx.globalAlpha = 0.72;
    tctx.drawImage(beechImgTex.image, 0, 0, 512, 512);
    tctx.globalAlpha = 1.0;
    tctx.fillStyle = "rgba(229, 202, 168, 0.28)";
    tctx.fillRect(0, 0, 512, 512);
  }
  const rng = mulberry32(0xbee66026);
  // Characteristic short dark-honey steamed beechwood medullary ray flecks along grain
  for (let i = 0; i < 1650; i++) {
    const fx = rng() * 512;
    const fy = rng() * 512;
    const fw = 6 + rng() * 22;
    const fh = 1.0 + rng() * 2.2;
    const dark = rng() > 0.28;
    tctx.fillStyle = dark
      ? `rgba(156, 118, 82, ${0.10 + rng() * 0.16})`
      : `rgba(248, 234, 214, ${0.10 + rng() * 0.12})`;
    tctx.fillRect(fx, fy, fw, fh);
  }

  const paintTiledGrain = (rotated90 = false) => {
    ctx.save();
    if (rotated90) {
      ctx.translate(S * 0.5, S * 0.5);
      ctx.rotate(Math.PI * 0.5);
      ctx.translate(-S * 0.5, -S * 0.5);
    }
    const pat = ctx.createPattern(tile, "repeat");
    ctx.fillStyle = pat;
    ctx.fillRect(0, 0, S, S);
    ctx.restore();
  };

  // North & South quadrants: horizontal grain along X
  paintTiledGrain(false);

  // West & East quadrants: clip to left & right 45-degree miter triangles and paint vertical grain along Z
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
  paintTiledGrain(true);
  ctx.restore();

  // Crisp cabinetmaker 45-degree corner miter join seams across the 4 beechwood corners
  const outerMinPx = wxToPx(-BOARD6.outerHalf);
  const outerMaxPx = wxToPx(BOARD6.outerHalf);
  const innerMinPx = wxToPx(-BOARD6.innerHalf);
  const innerMaxPx = wxToPx(BOARD6.innerHalf);

  ctx.save();
  ctx.strokeStyle = "rgba(92, 64, 38, 0.44)";
  ctx.lineWidth = 2.6;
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

  // Laser-etched stall boundary ticks along inner edge of all 4 rails (`k = 1..5`)
  ctx.strokeStyle = "rgba(56, 36, 20, 0.72)";
  ctx.lineWidth = 3.2;
  ctx.lineCap = "round";
  const tickIn = 0.08;
  const tickOut = 0.24;
  for (let k = 1; k < BOARD6.gridSize; k++) {
    const worldCoord = -BOARD6.innerHalf + k * BOARD6.cellSize;
    const pCoord = wxToPx(worldCoord);

    // North rail tick
    ctx.beginPath();
    ctx.moveTo(pCoord, wzToPy(-BOARD6.innerHalf - tickOut));
    ctx.lineTo(pCoord, wzToPy(-BOARD6.innerHalf - tickIn));
    ctx.stroke();

    // South rail tick
    ctx.beginPath();
    ctx.moveTo(pCoord, wzToPy(BOARD6.innerHalf + tickIn));
    ctx.lineTo(pCoord, wzToPy(BOARD6.innerHalf + tickOut));
    ctx.stroke();

    // West rail tick
    ctx.beginPath();
    ctx.moveTo(wxToPx(-BOARD6.innerHalf - tickOut), pCoord);
    ctx.lineTo(wxToPx(-BOARD6.innerHalf - tickIn), pCoord);
    ctx.stroke();

    // East rail tick (skip k === 2 and k === 3 around open Row 3 exit cutout)
    if (k !== BOARD6.exitRow && k !== BOARD6.exitRow + 1) {
      ctx.beginPath();
      ctx.moveTo(wxToPx(BOARD6.innerHalf + tickIn), pCoord);
      ctx.lineTo(wxToPx(BOARD6.innerHalf + tickOut), pCoord);
      ctx.stroke();
    }
  }

  // CNC Laser-Engraved Column Letters (`A`..`F`) & Row Numbers (`1`..`6`)
  const railCenter = (BOARD6.innerHalf + BOARD6.outerHalf) * 0.5; // 7.01
  ctx.font = "600 50px 'EditorialSans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";

  const drawLaserGlyph = (glyph, px, py) => {
    // Subtle sunlit lower-right wood-bevel rim + deep roasted-umber laser burn core
    ctx.fillStyle = "rgba(255, 244, 226, 0.42)";
    ctx.fillText(glyph, px + 1.4, py + 1.4);
    ctx.fillStyle = "#2b1c10";
    ctx.fillText(glyph, px, py);
  };

  for (let c = 0; c < BOARD6.gridSize; c++) {
    const letter = BOARD6.colLetters[c];
    const cx = wxToPx(BOARD6.cellToLocalX(c, 1));
    drawLaserGlyph(letter, cx, wzToPy(-railCenter));
    drawLaserGlyph(letter, cx, wzToPy(railCenter));
  }

  for (let r = 0; r < BOARD6.gridSize; r++) {
    const numStr = String(r + 1);
    const cy = wzToPy(BOARD6.cellToLocalZ(r, 1));
    drawLaserGlyph(numStr, wxToPx(-railCenter), cy);
    if (r !== BOARD6.exitRow) {
      drawLaserGlyph(numStr, wxToPx(railCenter), cy);
    }
  }
  ctx.restore();

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAniso;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Remaps `board_tray_12x12.glb` (`28.64 x 28.64`) in-place onto the exact `6x6` (`14.84 x 14.84`)
 * geometry with `13.20 x 13.20` inner slate deck, `[6.96, 7.42]` East Row 3 (`F3`) exit bevel,
 * planar `6x6` UVs, and `(7.01, 1.12, -2.44)` barrier gate stanchion & boom pivot.
 */
function remapBoardTrayGlbTo6x6(bRoot) {
  const remapRailCoord = (v) => {
    const s = v < 0 ? -1 : 1;
    const a = Math.abs(v);
    if (a <= 3.0) return v;
    if (a <= 13.26) return s * (a - 6.60);
    return s * (6.60 + (a - 13.20) * (0.82 / 1.12));
  };
  const remapSlateX = (x) => {
    if (x < 0) return x + 6.60;
    if (x <= 13.56) return x - 6.60;
    return 6.96 + (x - 13.56) * (0.46 / 0.76);
  };
  const remapSlateZ = (z) => {
    if (Math.abs(z) <= 3.0) return z;
    return z < 0 ? z + 6.60 : z - 6.60;
  };

  bRoot.traverse((node) => {
    const nm = node.name || "";
    if (nm === "Gate_BoomPivot" && node.position.x > 9.5) {
      node.position.x -= 6.75; // 13.76 -> 7.01
    }
    if (!node.isMesh || !node.geometry) return;
    const geom = node.geometry.clone();
    node.geometry = geom;

    const pos = geom.attributes.position;
    if (!pos) return;
    geom.computeBoundingBox();
    const bb = geom.boundingBox;
    const spanX = bb ? bb.max.x - bb.min.x : 0;

    if (nm === "Board_SlateDeck" || /Slate/i.test(nm)) {
      if (spanX > 18.0) {
        const norm = geom.attributes.normal;
        for (let i = 0; i < pos.count; i++) {
          const ox = pos.getX(i);
          const oz = pos.getZ(i);
          pos.setX(i, remapSlateX(ox));
          pos.setZ(i, remapSlateZ(oz));
          if (norm && ox > 13.56) {
            const nx = norm.getX(i) / (0.46 / 0.76);
            const ny = norm.getY(i);
            const nz = norm.getZ(i);
            const len = Math.hypot(nx, ny, nz) || 1;
            norm.setXYZ(i, nx / len, ny / len, nz / len);
          }
        }
        pos.needsUpdate = true;
        if (norm) norm.needsUpdate = true;
      }
      // Apply exact 6x6 planar Slate UVs (`[-7.5, +7.5]`)
      const uvs = new Float32Array(pos.count * 2);
      for (let i = 0; i < pos.count; i++) {
        uvs[i * 2] = (pos.getX(i) + 7.5) / 15.0;
        uvs[i * 2 + 1] = 1.0 - (pos.getZ(i) + 7.5) / 15.0;
      }
      geom.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
      geom.setAttribute("uv1", new THREE.BufferAttribute(uvs, 2));
    } else if (nm === "Board_BeechFrame" || /Beech/i.test(nm)) {
      if (spanX > 18.0) {
        for (let i = 0; i < pos.count; i++) {
          pos.setX(i, remapRailCoord(pos.getX(i)));
          pos.setZ(i, remapRailCoord(pos.getZ(i)));
        }
        pos.needsUpdate = true;
      }
      // Convert to non-indexed so top rail faces and vertical side walls / F3 end-cuts
      // each live in their own clean UV chart (zero seam-crossing stretch or vertical streaking!).
      const bGeo = geom.index ? geom.toNonIndexed() : geom;
      node.geometry = bGeo;
      const bPos = bGeo.attributes.position;
      const uvs = new Float32Array(bPos.count * 2);
      const { pad, span, outerHalf, sideU0, sideU1, sideV0, sideV1 } = BEECH_UV_LAYOUT;
      const sideUSpan = sideU1 - sideU0;
      const sideVSpan = sideV1 - sideV0;
      const outerSpan = outerHalf * 2.0;

      for (let i = 0; i < bPos.count; i += 3) {
        const x0 = bPos.getX(i), y0 = bPos.getY(i), z0 = bPos.getZ(i);
        const x1 = bPos.getX(i + 1), y1 = bPos.getY(i + 1), z1 = bPos.getZ(i + 1);
        const x2 = bPos.getX(i + 2), y2 = bPos.getY(i + 2), z2 = bPos.getZ(i + 2);
        const e1x = x1 - x0, e1y = y1 - y0, e1z = z1 - z0;
        const e2x = x2 - x0, e2y = y2 - y0, e2z = z2 - z0;
        const fnx = e1y * e2z - e1z * e2y;
        const fny = e1z * e2x - e1x * e2z;
        const fnz = e1x * e2y - e1y * e2x;
        const flen = Math.hypot(fnx, fny, fnz) || 1;
        const any = Math.abs(fny) / flen;
        const anx = Math.abs(fnx) / flen;
        const anz = Math.abs(fnz) / flen;

        if (any >= 0.62) {
          // Top/bottom rail face & gentle top bevel -> planar [0.04..0.96] chart with lengthwise mitered grain
          for (let k = 0; k < 3; k++) {
            const vi = i + k;
            const u = pad + ((bPos.getX(vi) + outerHalf) / outerSpan) * span;
            const v = 1.0 - (pad + ((bPos.getZ(vi) + outerHalf) / outerSpan) * span);
            uvs[vi * 2] = Math.max(0.005, Math.min(0.995, u));
            uvs[vi * 2 + 1] = Math.max(0.005, Math.min(0.995, v));
          }
        } else {
          // Vertical inner/outer side wall or F3 end-cut -> clean horizontal grain-only center band!
          // Run horizontal grain (`u`) along the rail length, vertical (`v`) along height `y` (1:1 scale!)
          const runAlongZ = anx >= anz;
          const cx = (x0 + x1 + x2) / 3;
          const cz = (z0 + z1 + z2) / 3;
          const vBandOffset = runAlongZ ? (cx > 0 ? 0.14 : 0.42) : cz > 0 ? 0.04 : 0.56;
          for (let k = 0; k < 3; k++) {
            const vi = i + k;
            const along = runAlongZ ? bPos.getZ(vi) : bPos.getX(vi);
            const hNorm = (bPos.getY(vi) + 0.16) / 0.60; // [0..1] across full 0.60u rail height
            const u = sideU0 + Math.max(0.0, Math.min(1.0, (along + outerHalf) / outerSpan)) * sideUSpan;
            const v = sideV0 + (vBandOffset + hNorm * 0.24) * sideVSpan;
            uvs[vi * 2] = u;
            uvs[vi * 2 + 1] = Math.max(sideV0, Math.min(sideV1, v));
          }
        }
      }
      bGeo.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
      bGeo.setAttribute("uv1", new THREE.BufferAttribute(uvs, 2));
      bGeo.computeBoundingBox();
      bGeo.computeBoundingSphere();
      return;
    } else if (nm === "Board_BrassPins" || /BrassPins/i.test(nm)) {
      if (spanX > 18.0) {
        for (let i = 0; i < pos.count; i++) {
          pos.setX(i, remapRailCoord(pos.getX(i)));
          pos.setZ(i, remapRailCoord(pos.getZ(i)));
        }
        pos.needsUpdate = true;
      }
    } else if (
      (nm === "Gate_Beacon" || nm === "Gate_Stanchion" || /Gate_(?:Beacon|Stanchion)/i.test(nm)) &&
      bb &&
      bb.min.x > 9.5
    ) {
      for (let i = 0; i < pos.count; i++) {
        pos.setX(i, pos.getX(i) - 6.75);
      }
      pos.needsUpdate = true;
    }

    geom.computeBoundingBox();
    geom.computeBoundingSphere();
  });
}

/**
 * Renders a crisp high-contrast brushed-brass & dark-honed-slate tabletop nameplate canvas.
 */
function paintTabletopNameplateCanvas(canvas, labelText, { isHuman = false } = {}) {
  const W = canvas.width;
  const H = canvas.height;
  const ctx = canvas.getContext("2d");

  const grad = ctx.createLinearGradient(0, 0, W, H);
  if (isHuman) {
    // Rich brushed warm antique champagne-brass (contrasts cleanly against pale white oak!)
    grad.addColorStop(0.0, "#e2ca98");
    grad.addColorStop(0.5, "#d4b77d");
    grad.addColorStop(1.0, "#c3a264");
  } else {
    // Deep honed charcoal-slate inlay (stays rich & matte below bloom knee in Race View)
    grad.addColorStop(0.0, "#1f242c");
    grad.addColorStop(0.5, "#191d24");
    grad.addColorStop(1.0, "#13171d");
  }
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, W, H);

  // Subtle horizontal brushed-metal / honed micro-hairlines
  const rng = mulberry32(isHuman ? 0x9001 : 0xa102);
  for (let i = 0; i < 160; i++) {
    const y = rng() * H;
    ctx.fillStyle = isHuman
      ? `rgba(92, 66, 32, ${(0.035 + rng() * 0.05).toFixed(3)})`
      : `rgba(255, 248, 234, ${(0.015 + rng() * 0.03).toFixed(3)})`;
    ctx.fillRect(0, y, W, 1.3);
  }

  // Subtle inset perimeter recessed bevel shadow + champagne-brass hairline border
  ctx.strokeStyle = isHuman ? "rgba(52, 36, 16, 0.56)" : "rgba(218, 190, 138, 0.48)";
  ctx.lineWidth = 5.5;
  ctx.strokeRect(14, 14, W - 28, H - 28);
  ctx.strokeStyle = isHuman ? "rgba(255, 246, 224, 0.34)" : "rgba(255, 248, 232, 0.14)";
  ctx.lineWidth = 2.0;
  ctx.strokeRect(21, 21, W - 42, H - 42);

  const cleanText = String(labelText || (isHuman ? "YOU" : "GEMINI HELIUM"))
    .trim()
    .toUpperCase();

  const dotRadius = cleanText.length > 14 ? 14 : 16;
  let fontSize = cleanText.length > 16 ? 62 : cleanText.length > 10 ? 74 : 88;
  ctx.font = `700 ${fontSize}px 'EditorialSans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";

  const gap = 24;
  const maxTextW = Math.max(160, W - 92 - dotRadius * 2 - gap);
  let textW = ctx.measureText(cleanText).width;
  while (textW > maxTextW && fontSize > 30) {
    fontSize -= 2;
    ctx.font = `700 ${fontSize}px 'EditorialSans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif`;
    textW = ctx.measureText(cleanText).width;
  }
  const totalW = dotRadius * 2 + gap + textW;
  const startX = Math.max(40, (W - totalW) * 0.5);
  const midY = H * 0.52;

  // Recessed status indicator jewel dot (bezel ring + bright emerald/crimson-coral enamel core)
  const dx = startX + dotRadius;
  ctx.fillStyle = isHuman ? "rgba(38, 26, 12, 0.42)" : "rgba(0, 0, 0, 0.58)";
  ctx.beginPath();
  ctx.arc(dx, midY, dotRadius + 3.5, 0, Math.PI * 2);
  ctx.fill();
  const dotGrad = ctx.createRadialGradient(dx - 4, midY - 4, 2, dx, midY, dotRadius);
  if (isHuman) {
    dotGrad.addColorStop(0.0, "#38c47e");
    dotGrad.addColorStop(0.65, "#19804e");
    dotGrad.addColorStop(1.0, "#0f5432");
  } else {
    dotGrad.addColorStop(0.0, "#d84c40");
    dotGrad.addColorStop(0.65, "#b62d22");
    dotGrad.addColorStop(1.0, "#7a1610");
  }
  ctx.fillStyle = dotGrad;
  ctx.beginPath();
  ctx.arc(dx, midY, dotRadius, 0, Math.PI * 2);
  ctx.fill();

  // Crisp engraved text with subtle micro-bevel contrast
  const tx = startX + dotRadius * 2 + gap;
  ctx.fillStyle = isHuman ? "rgba(255, 246, 224, 0.45)" : "rgba(0, 0, 0, 0.55)";
  ctx.fillText(cleanText, tx + 1.5, midY + 1.5);
  ctx.fillStyle = isHuman ? "#1b1209" : "#d8d4cc";
  ctx.fillText(cleanText, tx, midY);
}

let _sharedPlaqueWalnutMat = null;

/**
 * Creates a lightly beveled solid oiled-walnut & brushed-brass/slate angled tabletop nameplate.
 */
function createTabletopNameplate({
  name,
  initialLabel,
  isHuman = false,
  width = 5.0,
  depth = 1.16,
  height = 0.50,
  envTexture,
  radialAoTex,
  secondaryTex,
  maxAniso = 16,
}) {
  const group = new THREE.Group();
  group.name = name;

  const canvas = document.createElement("canvas");
  canvas.width = 1024;
  canvas.height = 208;
  paintTabletopNameplateCanvas(canvas, initialLabel, { isHuman });
  group.userData.label = String(initialLabel || (isHuman ? "YOU" : "GEMINI HELIUM")).trim().toUpperCase();

  const faceTex = new THREE.CanvasTexture(canvas);
  faceTex.colorSpace = THREE.SRGBColorSpace;
  faceTex.anisotropy = maxAniso;
  faceTex.minFilter = THREE.LinearMipmapLinearFilter;
  faceTex.magFilter = THREE.LinearFilter;
  faceTex.needsUpdate = true;

  // Lightly beveled extruded solid-walnut wedge (zero razor-sharp 0-bevel edges!)
  const bevel = 0.036;
  const hd = depth * 0.5 - bevel;
  const y0 = bevel;
  const yFront = 0.14;
  const yBack = height - bevel;
  const profile = new THREE.Shape();
  // Shape in 2D (x = -z so after rotateY(Math.PI/2), shape.x maps to -z and extrusion runs along +x)
  profile.moveTo(-hd, y0);
  profile.lineTo(hd, y0);
  profile.lineTo(hd, yBack);
  profile.lineTo(-hd, yFront);
  profile.closePath();

  const innerW = Math.max(0.5, width - bevel * 2);
  const wedgeGeo = new THREE.ExtrudeGeometry(profile, {
    depth: innerW,
    bevelEnabled: true,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelSegments: 2,
    curveSegments: 1,
  });
  wedgeGeo.translate(0, 0, -innerW * 0.5);
  wedgeGeo.rotateY(Math.PI * 0.5);
  // Box-project smooth walnut grain UVs running lengthwise along X
  {
    const wp = wedgeGeo.attributes.position;
    const wn = wedgeGeo.attributes.normal;
    const wuv = new Float32Array(wp.count * 2);
    for (let i = 0; i < wp.count; i++) {
      const x = wp.getX(i), y = wp.getY(i), z = wp.getZ(i);
      const ax = Math.abs(wn.getX(i)), ay = Math.abs(wn.getY(i)), az = Math.abs(wn.getZ(i));
      if (ax > ay && ax > az) {
        wuv[i * 2] = (z + depth * 0.5) * 0.45;
        wuv[i * 2 + 1] = y * 0.65;
      } else {
        wuv[i * 2] = (x + width * 0.5) * 0.24;
        wuv[i * 2 + 1] = (z + y + depth) * 0.45;
      }
    }
    wedgeGeo.setAttribute("uv", new THREE.BufferAttribute(wuv, 2));
    wedgeGeo.setAttribute("uv1", new THREE.BufferAttribute(wuv, 2));
  }

  if (!_sharedPlaqueWalnutMat) {
    _sharedPlaqueWalnutMat = new THREE.MeshStandardMaterial({
      name: "Mat_PlaqueWalnutShared",
      color: 0xffffff,
      map: secondaryTex?.walnut?.map || null,
      normalMap: secondaryTex?.walnut?.normalMap || null,
      normalScale: new THREE.Vector2(0.32, 0.32),
      roughnessMap: secondaryTex?.walnut?.roughnessMap || null,
      roughness: secondaryTex?.walnut?.roughnessMap ? 1.0 : 0.46,
      metalness: 0.02,
      envMap: envTexture,
      envMapIntensity: 0.68,
    });
    if (!secondaryTex?.walnut?.map) _sharedPlaqueWalnutMat.color.setHex(0x523b2a);
    injectWorldCohesionHook(_sharedPlaqueWalnutMat, { bounceWeight: 0.75, goboWeight: 0.85 });
  }
  const walnutMat = _sharedPlaqueWalnutMat;

  const wedgeMesh = new THREE.Mesh(wedgeGeo, walnutMat);
  wedgeMesh.castShadow = true;
  wedgeMesh.receiveShadow = true;
  wedgeMesh.raycast = () => {};
  group.add(wedgeMesh);

  // Flush sloped inlay face seated cleanly inside a slim recessed bevel collar (zero edge notch!)
  const dy = yBack - yFront;
  const dz = hd * 2.0;
  const slopeLen = Math.hypot(dz, dy);
  const normY = dz / slopeLen;
  const normZ = dy / slopeLen;
  const faceW = innerW - 0.16;
  const faceH = slopeLen - 0.12;
  const faceCenterY = (yFront + yBack) * 0.5 + normY * bevel;
  const faceCenterZ = normZ * bevel;
  const faceRotX = -Math.atan2(normY, normZ);

  // Thin dark-walnut recessed rebate surround frame
  const rebateGeo = new THREE.PlaneGeometry(faceW + 0.055, faceH + 0.055);
  const rebateMat = new THREE.MeshStandardMaterial({
    name: `Mat_PlaqueRebate_${name}`,
    color: 0x261a11,
    roughness: 0.72,
    metalness: 0.05,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  });
  const rebateMesh = new THREE.Mesh(rebateGeo, rebateMat);
  rebateMesh.rotation.x = faceRotX;
  rebateMesh.position.set(0, faceCenterY + normY * 0.002, faceCenterZ + normZ * 0.002);
  rebateMesh.castShadow = false;
  rebateMesh.receiveShadow = true;
  rebateMesh.raycast = () => {};
  group.add(rebateMesh);

  const faceGeo = new THREE.PlaneGeometry(faceW, faceH);
  const faceMat = new THREE.MeshPhysicalMaterial({
    name: `Mat_PlaqueFace_${name}`,
    color: 0xffffff,
    map: faceTex,
    normalMap: secondaryTex?.brushed?.normalMap || null,
    normalScale: new THREE.Vector2(isHuman ? 0.16 : 0.09, isHuman ? 0.16 : 0.09),
    roughnessMap: isHuman
      ? secondaryTex?.brushed?.brassRough || null
      : secondaryTex?.brushed?.slateRough || null,
    roughness: secondaryTex?.brushed ? 1.0 : isHuman ? 0.28 : 0.48,
    metalness: isHuman ? 0.78 : 0.08,
    clearcoat: isHuman ? 0.22 : 0.0,
    clearcoatRoughness: 0.22,
    envMap: envTexture,
    envMapIntensity: isHuman ? 0.84 : 0.30,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2,
  });
  injectWorldCohesionHook(faceMat, { bounceWeight: 0.55, goboWeight: 0.75 });

  const faceMesh = new THREE.Mesh(faceGeo, faceMat);
  faceMesh.rotation.x = faceRotX;
  faceMesh.position.set(0, faceCenterY + normY * 0.005, faceCenterZ + normZ * 0.005);
  faceMesh.castShadow = false;
  faceMesh.receiveShadow = true;
  faceMesh.raycast = () => {};
  group.add(faceMesh);

  // Tight soft contact AO strip beneath plaque
  if (radialAoTex) {
    const aoMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(width + 0.85, depth + 0.72),
      new THREE.MeshBasicMaterial({
        map: radialAoTex,
        transparent: true,
        opacity: 0.66,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -1,
      })
    );
    aoMesh.rotation.x = -Math.PI * 0.5;
    aoMesh.position.y = 0.004;
    aoMesh.raycast = () => {};
    group.add(aoMesh);
  }

  return {
    group,
    setLabel(nextText) {
      paintTabletopNameplateCanvas(canvas, nextText, { isHuman });
      group.userData.label = String(nextText || (isHuman ? "YOU" : "GEMINI HELIUM")).trim().toUpperCase();
      faceTex.needsUpdate = true;
    },
  };
}

/**
 * Riven/honed mineral slate micro-cleavage tangent normal map (`256x256` tileable).
 */
function buildSlateCleavageNormalMap() {
  const S = 256;
  const data = new Uint8Array(S * S * 4);
  const rng = mulberry32(0x51a7e99);
  const h = new Float32Array(S * S);
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const strata = Math.sin((x * 0.11 + y * 0.04) * Math.PI * 0.5) * 0.35;
      h[y * S + x] = strata + (rng() - 0.5) * 0.45;
    }
  }
  for (let y = 0; y < S; y++) {
    const yn = ((y + 1) & (S - 1)) * S;
    const yc = y * S;
    for (let x = 0; x < S; x++) {
      const xn = (x + 1) & (S - 1);
      const dx = (h[yc + xn] - h[yc + x]) * 0.18;
      const dy = (h[yn + x] - h[yc + x]) * 0.18;
      const idx = (yc + x) * 4;
      data[idx] = Math.max(0, Math.min(255, Math.round((0.5 - dx) * 255)));
      data[idx + 1] = Math.max(0, Math.min(255, Math.round((0.5 - dy) * 255)));
      data[idx + 2] = 250;
      data[idx + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, S, S, THREE.RGBAFormat);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(6, 6);
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return tex;
}

function buildStonewareGlazeTexture() {
  const S = 512;
  const canvas = document.createElement("canvas");
  canvas.width = S;
  canvas.height = S;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#e8e0d3";
  ctx.fillRect(0, 0, S, S);

  const rng = mulberry32(0xc0ffee64);
  for (let i = 0; i < 160; i++) {
    const cx = rng() * S;
    const cy = rng() * S;
    const r = 18 + rng() * 54;
    const g = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
    g.addColorStop(0, rng() > 0.5 ? "rgba(255, 250, 242, 0.12)" : "rgba(186, 173, 154, 0.10)");
    g.addColorStop(1, "rgba(232, 224, 211, 0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();
  }

  for (let i = 0; i < 720; i++) {
    const x = rng() * S;
    const y = rng() * S;
    const r = 0.7 + rng() * 1.9;
    const a = 0.16 + rng() * 0.34;
    ctx.fillStyle = `rgba(92, 76, 60, ${a})`;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2, 2);
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return tex;
}

function buildCorkTexture() {
  const S = 256;
  const canvas = document.createElement("canvas");
  canvas.width = S;
  canvas.height = S;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#c0a384";
  ctx.fillRect(0, 0, S, S);

  const rng = mulberry32(0xc0742026);
  for (let i = 0; i < 950; i++) {
    const x = rng() * S;
    const y = rng() * S;
    const rw = 1.6 + rng() * 4.2;
    const rh = 1.2 + rng() * 3.2;
    const rot = rng() * Math.PI;
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(rot);
    ctx.fillStyle =
      rng() > 0.45
        ? `rgba(148, 116, 84, ${0.18 + rng() * 0.22})`
        : `rgba(218, 194, 166, ${0.16 + rng() * 0.20})`;
    ctx.fillRect(-rw * 0.5, -rh * 0.5, rw, rh);
    ctx.restore();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2, 2);
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return tex;
}

function buildWovenFabricTexture(kind = "linen") {
  const S = 256;
  const canvas = document.createElement("canvas");
  canvas.width = S;
  canvas.height = S;
  const ctx = canvas.getContext("2d");
  const isCord = kind === "papercord";
  ctx.fillStyle = isCord ? "#ded5c5" : "#e5ded2";
  ctx.fillRect(0, 0, S, S);

  const step = isCord ? 8 : 5;
  const rng = mulberry32(isCord ? 0xc08d11 : 0x714e22);
  for (let y = 0; y < S; y += step) {
    ctx.fillStyle = `rgba(154, 142, 124, ${0.09 + rng() * 0.06})`;
    ctx.fillRect(0, y, S, Math.max(1, step * 0.36));
  }
  for (let x = 0; x < S; x += step) {
    ctx.fillStyle = `rgba(252, 248, 240, ${0.12 + rng() * 0.08})`;
    ctx.fillRect(x, 0, Math.max(1, step * 0.36), S);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(isCord ? 5 : 7, isCord ? 5 : 7);
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return tex;
}

function buildLatteArtCanvasTexture() {
  const S = 512;
  const canvas = document.createElement("canvas");
  canvas.width = S;
  canvas.height = S;
  const ctx = canvas.getContext("2d");
  const C = S * 0.5;

  const cremaGrad = ctx.createRadialGradient(C, C, S * 0.06, C, C, S * 0.5);
  cremaGrad.addColorStop(0.0, "#a47a55");
  cremaGrad.addColorStop(0.68, "#916846");
  cremaGrad.addColorStop(0.92, "#795436");
  cremaGrad.addColorStop(1.0, "#64442b");
  ctx.fillStyle = cremaGrad;
  ctx.fillRect(0, 0, S, S);

  const rng = mulberry32(0x1a77e01);
  for (let i = 0; i < 460; i++) {
    const ang = rng() * Math.PI * 2;
    const rad = S * (0.30 + rng() * 0.17);
    const bx = C + Math.cos(ang) * rad;
    const by = C + Math.sin(ang) * rad;
    ctx.fillStyle = rng() > 0.4 ? "rgba(246, 235, 218, 0.17)" : "rgba(72, 46, 26, 0.19)";
    ctx.beginPath();
    ctx.arc(bx, by, 0.8 + rng() * 1.9, 0, Math.PI * 2);
    ctx.fill();
  }

  const drawHeartPath = (scale, yShift) => {
    ctx.beginPath();
    ctx.moveTo(C, C + 118 * scale + yShift);
    ctx.bezierCurveTo(
      C - 148 * scale,
      C + 34 * scale + yShift,
      C - 154 * scale,
      C - 102 * scale + yShift,
      C - 66 * scale,
      C - 108 * scale + yShift
    );
    ctx.bezierCurveTo(
      C - 18 * scale,
      C - 112 * scale + yShift,
      C - 2 * scale,
      C - 64 * scale + yShift,
      C,
      C - 44 * scale + yShift
    );
    ctx.bezierCurveTo(
      C + 2 * scale,
      C - 64 * scale + yShift,
      C + 18 * scale,
      C - 112 * scale + yShift,
      C + 66 * scale,
      C - 108 * scale + yShift
    );
    ctx.bezierCurveTo(
      C + 154 * scale,
      C - 102 * scale + yShift,
      C + 148 * scale,
      C + 34 * scale + yShift,
      C,
      C + 118 * scale + yShift
    );
    ctx.closePath();
  };

  for (const [sc, col] of [
    [1.18, "rgba(244, 236, 222, 0.14)"],
    [1.12, "rgba(244, 236, 222, 0.22)"],
    [1.04, "rgba(248, 242, 232, 0.74)"],
    [0.90, "rgba(154, 114, 80, 0.56)"],
    [0.78, "rgba(250, 245, 236, 0.92)"],
    [0.64, "rgba(162, 122, 88, 0.44)"],
    [0.54, "#f7f2e8"],
  ]) {
    ctx.fillStyle = col;
    drawHeartPath(sc, 6 * (1 - sc));
    ctx.fill();
  }

  ctx.strokeStyle = "rgba(250, 245, 236, 0.88)";
  ctx.lineWidth = 4.5;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(C, C - 95);
  ctx.lineTo(C, C + 132);
  ctx.stroke();

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return tex;
}

function buildBoardContactShadowTexture() {
  const S = 256;
  const canvas = document.createElement("canvas");
  canvas.width = S;
  canvas.height = S;
  const ctx = canvas.getContext("2d");

  ctx.clearRect(0, 0, S, S);
  for (let k = 0; k < 10; k++) {
    const pad = 12 + k * 2.1;
    const w = S - pad * 2;
    const r = Math.max(6, 18 - k * 0.9);
    ctx.fillStyle = "rgba(38, 25, 12, 0.068)";
    ctx.beginPath();
    ctx.roundRect(pad, pad, w, w, r);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

function buildRadialContactShadowTexture() {
  const S = 128;
  const canvas = document.createElement("canvas");
  canvas.width = S;
  canvas.height = S;
  const ctx = canvas.getContext("2d");
  const g = ctx.createRadialGradient(S * 0.5, S * 0.5, S * 0.22, S * 0.5, S * 0.5, S * 0.49);
  g.addColorStop(0.0, "rgba(38, 26, 14, 0.46)");
  g.addColorStop(0.68, "rgba(38, 26, 14, 0.22)");
  g.addColorStop(1.0, "rgba(38, 26, 14, 0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, S, S);
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

function buildVehicleContactShadowTexture() {
  const W = 128;
  const H = 256;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");

  ctx.save();
  ctx.translate(W / 2, H / 2);
  ctx.scale(1, H / W);
  const grad = ctx.createRadialGradient(0, 0, 8, 0, 0, W * 0.48);
  grad.addColorStop(0.0, "rgba(10, 12, 16, 0.72)");
  grad.addColorStop(0.55, "rgba(10, 12, 16, 0.40)");
  grad.addColorStop(0.84, "rgba(10, 12, 16, 0.12)");
  grad.addColorStop(1.0, "rgba(10, 12, 16, 0.0)");
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(0, 0, W * 0.49, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

function buildVehicleHaloTexture() {
  const W = 128;
  const H = 256;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");

  const pad = 12;
  const r = 26;
  const x = pad;
  const y = pad;
  const w = W - pad * 2;
  const h = H - pad * 2;

  const drawRoundedRect = () => {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  };

  ctx.save();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
  ctx.lineWidth = 10;
  drawRoundedRect();
  ctx.stroke();

  ctx.strokeStyle = "rgba(255, 255, 255, 0.95)";
  ctx.lineWidth = 4;
  drawRoundedRect();
  ctx.stroke();
  ctx.restore();

  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

function buildChevronTexture() {
  const S = 128;
  const canvas = document.createElement("canvas");
  canvas.width = S;
  canvas.height = S;
  const ctx = canvas.getContext("2d");

  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 14;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(38, 24);
  ctx.lineTo(88, 64);
  ctx.lineTo(38, 104);
  ctx.stroke();

  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

function buildMetallicFlakeNormalMap() {
  const size = 128;
  const data = new Uint8Array(size * size * 4);
  let s = 0x51a7e1;
  for (let i = 0; i < size * size; i++) {
    s = (s * 1664525 + 1013904223) >>> 0;
    const r1 = ((s & 0xff) / 255 - 0.5) * 0.14;
    s = (s * 1664525 + 1013904223) >>> 0;
    const r2 = ((s & 0xff) / 255 - 0.5) * 0.14;
    const idx = i * 4;
    data[idx] = Math.round((r1 * 0.5 + 0.5) * 255);
    data[idx + 1] = Math.round((r2 * 0.5 + 0.5) * 255);
    data[idx + 2] = 255;
    data[idx + 3] = 255;
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(18, 18);
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return tex;
}

function buildBrakeSpillTexture() {
  const S = 64;
  const canvas = document.createElement("canvas");
  canvas.width = S;
  canvas.height = S;
  const ctx = canvas.getContext("2d");
  const g = ctx.createRadialGradient(S / 2, S / 2, 2, S / 2, S / 2, S * 0.48);
  g.addColorStop(0.0, "rgba(255, 42, 28, 0.82)");
  g.addColorStop(0.5, "rgba(255, 28, 18, 0.28)");
  g.addColorStop(1.0, "rgba(255, 20, 14, 0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, S, S);
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

function buildOakPlankFloorTexture(sourceTex) {
  const W = 512;
  const H = 512;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = "#c7b08e";
  ctx.fillRect(0, 0, W, H);

  const img = sourceTex && sourceTex.image;
  if (img) {
    ctx.globalAlpha = 0.68;
    const tw = W / 2;
    const th = H / 2;
    for (let y = 0; y < 2; y++) {
      for (let x = 0; x < 2; x++) {
        ctx.drawImage(img, x * tw, y * th, tw + 1, th + 1);
      }
    }
    ctx.globalAlpha = 1.0;
  }

  ctx.fillStyle = "rgba(196, 170, 134, 0.34)";
  ctx.fillRect(0, 0, W, H);

  const planks = 7;
  const rng = mulberry32(0xf10040a4);
  for (let i = 0; i < planks; i++) {
    const py = (i / planks) * H;
    const ph = H / planks;
    ctx.fillStyle =
      rng() > 0.5 ? "rgba(165, 136, 98, 0.08)" : "rgba(232, 212, 182, 0.07)";
    ctx.fillRect(0, py, W, ph);
    if (i > 0) {
      ctx.strokeStyle = "rgba(86, 68, 48, 0.28)";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(0, py);
      ctx.lineTo(W, py);
      ctx.stroke();
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(5, 5);
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return tex;
}

function buildHdrMorningCourtyardWindowTexture() {
  const W = 512;
  const H = 512;
  const data = new Float32Array(W * H * 4);
  const rng = mulberry32(0x9a2de429);

  // Luminous soft out-of-focus morning birch/sage courtyard foliage bokeh + bright sunlit sky discs
  const discs = [];
  for (let i = 0; i < 96; i++) {
    const pick = rng();
    const kind =
      pick < 0.24
        ? "soft_sage"
        : pick < 0.56
        ? "sunlit_birch"
        : pick < 0.78
        ? "pale_mist"
        : "sun_bokeh";
    discs.push({
      cx: rng(),
      cy: kind === "sun_bokeh" ? 0.08 + rng() * 0.84 : rng() * 0.72,
      r: kind === "sun_bokeh" ? 0.07 + rng() * 0.11 : 0.065 + rng() * 0.16,
      kind,
      strength: 0.42 + rng() * 0.48,
    });
  }

  for (let y = 0; y < H; y++) {
    const v = y / (H - 1);
    // Physically overexposed bright daylight exterior (always brighter than the indoor oak tabletop!)
    const skyMix = Math.max(0.0, Math.min(1.0, (v - 0.26) / 0.74));
    const lowHaze = Math.max(0.0, 1.0 - v * 2.2);
    const baseR = 1.62 + 0.22 * lowHaze + 2.35 * skyMix * skyMix;
    const baseG = 1.88 + 0.26 * lowHaze + 2.45 * skyMix * skyMix;
    const baseB = 1.44 + 0.18 * lowHaze + 2.72 * skyMix * skyMix;

    for (let x = 0; x < W; x++) {
      const u = x / (W - 1);
      const shaftCoord = (u - 0.20) * 0.72 + (0.78 - v) * 0.68;
      const sunShaft = Math.exp(-shaftCoord * shaftCoord * 5.0) * 1.45;
      const sunCoreDx = u - 0.24;
      const sunCoreDy = v - 0.74;
      const sunCore = Math.exp(-(sunCoreDx * sunCoreDx + sunCoreDy * sunCoreDy) * 8.5) * 2.1;

      let pr = baseR + sunShaft * 1.05 + sunCore * 1.15;
      let pg = baseG + sunShaft * 0.98 + sunCore * 1.08;
      let pb = baseB + sunShaft * 0.82 + sunCore * 0.92;

      for (let k = 0; k < discs.length; k++) {
        const d = discs[k];
        const dx = u - d.cx;
        const dy = v - d.cy;
        const d2 = dx * dx + dy * dy;
        const r2 = d.r * d.r;
        if (d2 < r2) {
          const norm = 1.0 - d2 / r2;
          const w = norm * norm * (3.0 - 2.0 * norm) * d.strength;
          if (d.kind === "soft_sage") {
            const lowerBoost = v < 0.55 ? 0.62 : 0.38;
            pr = pr * (1.0 - w * lowerBoost) + 1.42 * w;
            pg = pg * (1.0 - w * (lowerBoost * 0.72)) + 2.04 * w;
            pb = pb * (1.0 - w * (lowerBoost * 1.05)) + 1.16 * w;
          } else if (d.kind === "sunlit_birch") {
            pr = pr * (1.0 - w * 0.30) + 1.55 * w;
            pg = pg * (1.0 - w * 0.24) + 1.78 * w;
            pb = pb * (1.0 - w * 0.36) + 1.18 * w;
          } else if (d.kind === "pale_mist") {
            pr = pr * (1.0 - w * 0.28) + 2.35 * w;
            pg = pg * (1.0 - w * 0.28) + 2.42 * w;
            pb = pb * (1.0 - w * 0.26) + 2.48 * w;
          } else {
            const bokehDisc = norm * norm * d.strength;
            pr += bokehDisc * 1.65;
            pg += bokehDisc * 1.58;
            pb += bokehDisc * 1.28;
          }
        }
      }

      const idx = (y * W + x) * 4;
      data[idx] = pr;
      data[idx + 1] = pg;
      data[idx + 2] = pb;
      data[idx + 3] = 1.0;
    }
  }

  const tex = new THREE.DataTexture(data, W, H, THREE.RGBAFormat, THREE.FloatType);
  tex.colorSpace = THREE.LinearSRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Finite Sculpted European White-Oak Dining Table Slab Geometry.
 */
function createSculptedChamferedOakSlabGeometry(
  xMin,
  xMax,
  zMin,
  zMax,
  topBevel = 0.22,
  fasciaDrop = 1.05,
  totalThick = 2.80
) {
  const cFR = 2.40;
  const cStd = 0.85;
  const cornerArc = (cx, cz, r, a0, a1, segs = 5) => {
    const pts = [];
    for (let s = 0; s <= segs; s++) {
      const a = a0 + ((a1 - a0) * s) / segs;
      pts.push([cx + Math.cos(a) * r, cz + Math.sin(a) * r]);
    }
    return pts;
  };
  // CCW in (x, -z) / matches original outerRing winding for +Y top normal
  const outerRing = [
    ...cornerArc(xMax - cFR, zMax - cFR, cFR, Math.PI * 0.5, 0.0, 5),
    ...cornerArc(xMax - cStd, zMin + cStd, cStd, 0.0, -Math.PI * 0.5, 4),
    ...cornerArc(xMin + cStd, zMin + cStd, cStd, -Math.PI * 0.5, -Math.PI, 4),
    ...cornerArc(xMin + cStd, zMax - cStd, cStd, Math.PI, Math.PI * 0.5, 4),
  ];

  const buildInsetRing = (dist) => {
    if (dist <= 0) return outerRing.map(([x, z]) => [x, z]);
    const n = outerRing.length;
    const edgeNormals = [];
    for (let i = 0; i < n; i++) {
      const a = outerRing[i];
      const b = outerRing[(i + 1) % n];
      const dx = b[0] - a[0];
      const dz = b[1] - a[1];
      const len = Math.hypot(dx, dz) || 1;
      edgeNormals.push([-dz / len, dx / len]);
    }
    const res = [];
    for (let i = 0; i < n; i++) {
      const nPrev = edgeNormals[(i + n - 1) % n];
      const nCur = edgeNormals[i];
      let mx = nPrev[0] + nCur[0];
      let mz = nPrev[1] + nCur[1];
      const mLen = Math.hypot(mx, mz) || 1;
      mx /= mLen;
      mz /= mLen;
      const cosHalf = Math.max(0.5, mx * nCur[0] + mz * nCur[1]);
      const step = dist / cosHalf;
      res.push([outerRing[i][0] - mx * step, outerRing[i][1] - mz * step]);
    }
    return res;
  };

  const topRing = buildInsetRing(topBevel);
  const midUpperRing = buildInsetRing(0.0);
  const midLowerRing = buildInsetRing(0.0);
  const botRing = buildInsetRing(totalThick - fasciaDrop);

  const yTop = 0.0;
  const yBevel = -topBevel;
  const yFascia = -fasciaDrop;
  const yBot = -totalThick;

  const positions = [];
  const normals = [];
  const uvs = [];

  const tmpA = new THREE.Vector3();
  const tmpB = new THREE.Vector3();
  const tmpN = new THREE.Vector3();

  const pushQuad = (p0, p1, p2, p3, uv0, uv1, uv2, uv3) => {
    tmpA.set(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]);
    tmpB.set(p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]);
    tmpN.crossVectors(tmpA, tmpB).normalize();
    for (const [pt, uv] of [
      [p0, uv0],
      [p1, uv1],
      [p2, uv2],
      [p0, uv0],
      [p2, uv2],
      [p3, uv3],
    ]) {
      positions.push(pt[0], pt[1], pt[2]);
      normals.push(tmpN.x, tmpN.y, tmpN.z);
      uvs.push(uv[0], uv[1]);
    }
  };

  const pushTri = (p0, p1, p2, uv0, uv1, uv2) => {
    tmpA.set(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]);
    tmpB.set(p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]);
    tmpN.crossVectors(tmpA, tmpB).normalize();
    for (const [pt, uv] of [
      [p0, uv0],
      [p1, uv1],
      [p2, uv2],
    ]) {
      positions.push(pt[0], pt[1], pt[2]);
      normals.push(tmpN.x, tmpN.y, tmpN.z);
      uvs.push(uv[0], uv[1]);
    }
  };

  const uScale = 2.6 / Math.max(1, xMax - xMin);
  const vScale = 2.0 / Math.max(1, zMax - zMin);
  const topUv = (x, z) => [(x - xMin) * uScale, (zMax - z) * vScale];

  const cx = (xMin + xMax) * 0.5;
  const cz = (zMin + zMax) * 0.5;

  const n = topRing.length;
  for (let i = 0; i < n; i++) {
    const a = topRing[i];
    const b = topRing[(i + 1) % n];
    pushTri([cx, yTop, cz], [a[0], yTop, a[1]], [b[0], yTop, b[1]], topUv(cx, cz), topUv(a[0], a[1]), topUv(b[0], b[1]));
  }

  for (let i = 0; i < n; i++) {
    const a = botRing[i];
    const b = botRing[(i + 1) % n];
    pushTri([cx, yBot, cz], [b[0], yBot, b[1]], [a[0], yBot, a[1]], topUv(cx, cz), topUv(b[0], b[1]), topUv(a[0], a[1]));
  }

  let arcDist = 0.0;
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    const segLen = Math.hypot(midUpperRing[j][0] - midUpperRing[i][0], midUpperRing[j][1] - midUpperRing[i][1]);
    const u0 = arcDist * 0.032;
    const u1 = (arcDist + segLen) * 0.032;
    arcDist += segLen;

    pushQuad(
      [midUpperRing[i][0], yBevel, midUpperRing[i][1]],
      [midUpperRing[j][0], yBevel, midUpperRing[j][1]],
      [topRing[j][0], yTop, topRing[j][1]],
      [topRing[i][0], yTop, topRing[i][1]],
      topUv(midUpperRing[i][0], midUpperRing[i][1]),
      topUv(midUpperRing[j][0], midUpperRing[j][1]),
      topUv(topRing[j][0], topRing[j][1]),
      topUv(topRing[i][0], topRing[i][1])
    );

    pushQuad(
      [midLowerRing[i][0], yFascia, midLowerRing[i][1]],
      [midLowerRing[j][0], yFascia, midLowerRing[j][1]],
      [midUpperRing[j][0], yBevel, midUpperRing[j][1]],
      [midUpperRing[i][0], yBevel, midUpperRing[i][1]],
      [u0, 0.08],
      [u1, 0.08],
      [u1, 0.13],
      [u0, 0.13]
    );

    pushQuad(
      [botRing[i][0], yBot, botRing[i][1]],
      [botRing[j][0], yBot, botRing[j][1]],
      [midLowerRing[j][0], yFascia, midLowerRing[j][1]],
      [midLowerRing[i][0], yFascia, midLowerRing[i][1]],
      [u0, 0.01],
      [u1, 0.01],
      [u1, 0.08],
      [u0, 0.08]
    );
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geo.setAttribute("uv1", new THREE.Float32BufferAttribute(uvs.slice(), 2));
  return geo;
}

function makeNonIndexedTransformedGeo(baseGeo, { x = 0, y = 0, z = 0, rx = 0, ry = 0, rz = 0, uvShift = null } = {}) {
  const g = baseGeo.index ? baseGeo.toNonIndexed() : baseGeo.clone();
  if (rx) g.rotateX(rx);
  if (ry) g.rotateY(ry);
  if (rz) g.rotateZ(rz);
  if (x || y || z) g.translate(x, y, z);
  if (uvShift && g.attributes.uv) {
    const uv = g.attributes.uv;
    for (let i = 0; i < uv.count; i++) {
      uv.setXY(i, uv.getX(i) * uvShift.su + uvShift.ou, uv.getY(i) * uvShift.sv + uvShift.ov);
    }
  }
  for (const key of Object.keys(g.attributes)) {
    if (key !== "position" && key !== "normal" && key !== "uv") {
      g.deleteAttribute(key);
    }
  }
  baseGeo.dispose();
  return g;
}

function createBeveledDoorGeometry(w, h, d, bevel = 0.14, uvShift = null) {
  const hw = w * 0.5;
  const hh = h * 0.5;
  const hd = d * 0.5;
  const iw = Math.max(0.1, hw - bevel);
  const ih = Math.max(0.1, hh - bevel);
  const zBack = -hd;
  const zMid = hd - bevel;
  const zFront = hd;

  const positions = [];
  const normals = [];
  const uvs = [];
  const a = new THREE.Vector3();
  const b = new THREE.Vector3();
  const n = new THREE.Vector3();

  const mapUv = (px, py) => {
    let u = (px + hw) / Math.max(0.1, w);
    let v = (py + hh) / Math.max(0.1, h);
    if (uvShift) {
      u = u * uvShift.su + uvShift.ou;
      v = v * uvShift.sv + uvShift.ov;
    }
    return [u, v];
  };

  const quad = (p0, p1, p2, p3) => {
    a.set(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]);
    b.set(p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]);
    n.crossVectors(a, b).normalize();
    for (const pt of [p0, p1, p2, p0, p2, p3]) {
      positions.push(pt[0], pt[1], pt[2]);
      normals.push(n.x, n.y, n.z);
      const [u, v] = mapUv(pt[0], pt[1]);
      uvs.push(u, v);
    }
  };

  quad([-iw, -ih, zFront], [iw, -ih, zFront], [iw, ih, zFront], [-iw, ih, zFront]);
  quad([-hw, -hh, zMid], [hw, -hh, zMid], [iw, -ih, zFront], [-iw, -ih, zFront]);
  quad([-iw, ih, zFront], [iw, ih, zFront], [hw, hh, zMid], [-hw, hh, zMid]);
  quad([iw, -ih, zFront], [hw, -hh, zMid], [hw, hh, zMid], [iw, ih, zFront]);
  quad([-hw, -hh, zMid], [-iw, -ih, zFront], [-iw, ih, zFront], [-hw, hh, zMid]);
  quad([-hw, -hh, zBack], [hw, -hh, zBack], [hw, -hh, zMid], [-hw, -hh, zMid]);
  quad([hw, hh, zBack], [-hw, hh, zBack], [-hw, hh, zMid], [hw, hh, zMid]);
  quad([hw, -hh, zBack], [hw, hh, zBack], [hw, hh, zMid], [hw, -hh, zMid]);
  quad([-hw, hh, zBack], [-hw, -hh, zBack], [-hw, -hh, zMid], [-hw, hh, zMid]);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  return geo;
}

/**
 * Builds the sunlit Scandinavian architectural kitchen room (`floorY = -52.0`).
 */
function buildScandinavianKitchenArchitecture({
  floorOakSuite,
  cabOakTex,
  cabOakRoughTex,
  cabOakNormalTex,
  plasterSuite,
  limestoneTex,
  limestoneDetail,
  tableFloorShadowTex,
  tableBounds,
  sunDirection,
  envTexture,
  radialAoTex,
}) {
  const kitchenRoot = new THREE.Group();
  kitchenRoot.name = "ScandinavianKitchenEnvironment";

  const FLOOR_Y = -52.0;
  const CEIL_Y = 76.0;
  const REAR_GROUP_Z = -19.2;
  const REAR_WALL_Z = -38.0;

  const oakFloorMat = createCalibratedPBR("weathered_limestone", {
    color: 0xf4ede2,
    map: floorOakSuite?.map || null,
    roughnessMap: floorOakSuite?.roughnessMap || null,
    roughness: floorOakSuite?.roughnessMap ? 1.0 : 0.74,
    metalness: 0.0,
    envMap: envTexture,
    envMapIntensity: 0.36,
    goboWeight: 0.35,
    bounceWeight: 0.35,
  });

  const plasterWallMat = createCalibratedPBR("limewash_plaster", {
    color: 0xf6f2eb,
    map: plasterSuite?.map || null,
    roughnessMap: plasterSuite?.roughnessMap || null,
    roughness: plasterSuite?.roughnessMap ? 1.0 : 0.90,
    normalMap: plasterSuite?.normalMap || null,
    normalScale: new THREE.Vector2(0.32, 0.32),
    metalness: 0.0,
    emissive: new THREE.Color(0x5c5750),
    emissiveIntensity: 0.36,
    envMap: envTexture,
    envMapIntensity: 0.92,
    goboWeight: 0.35,
    bounceWeight: 0.95,
  });

  const plasterRevealMat = createCalibratedPBR("limewash_plaster", {
    color: 0xfcf9f4,
    map: plasterSuite?.map || null,
    roughness: 0.78,
    metalness: 0.0,
    emissive: new THREE.Color(0x6e685c),
    emissiveIntensity: 0.48,
    envMap: envTexture,
    envMapIntensity: 1.05,
    goboWeight: 0.45,
    bounceWeight: 0.85,
  });

  const bronzeMullionMat = createCalibratedPBR("architectural_bronze", {
    color: 0x2c2824,
    roughness: 0.36,
    metalness: 0.78,
    envMap: envTexture,
    envMapIntensity: 0.92,
    goboWeight: 0.0,
  });

  const windowGlassMat = new THREE.MeshPhysicalMaterial({
    color: 0xf6faf8,
    roughness: 0.03,
    metalness: 0.06,
    ior: 1.52,
    reflectivity: 0.94,
    clearcoat: 1.0,
    clearcoatRoughness: 0.015,
    transparent: true,
    opacity: 0.14,
    depthWrite: false,
    envMap: envTexture,
    envMapIntensity: 1.05,
  });

  const hdrGardenTex = buildHdrMorningCourtyardWindowTexture();
  const hdrGardenMat = new THREE.MeshBasicMaterial({
    map: hdrGardenTex,
    toneMapped: true,
  });

  const cabinetOakMat = createCalibratedPBR("weathered_limestone", {
    color: 0xf4ede2,
    map: cabOakTex,
    normalMap: cabOakNormalTex || null,
    normalScale: new THREE.Vector2(0.28, 0.28),
    roughnessMap: cabOakRoughTex || null,
    roughness: cabOakRoughTex ? 1.0 : 0.60,
    metalness: 0.0,
    envMap: envTexture,
    envMapIntensity: 0.36,
    goboWeight: 0.4,
    bounceWeight: 0.65,
  });

  const shadowGapMat = new THREE.MeshStandardMaterial({
    color: 0x4e3e31,
    roughness: 0.88,
    metalness: 0.0,
    envMap: envTexture,
    envMapIntensity: 0.56,
    emissive: new THREE.Color(0x281f17),
    emissiveIntensity: 0.38,
  });
  injectWorldCohesionHook(shadowGapMat, { bounceWeight: 1.0, goboWeight: 0.15 });

  const limestoneMat = createCalibratedPBR("honed_limestone", {
    color: 0xf0ebe2,
    map: limestoneTex,
    normalMap: limestoneDetail?.normalMap || null,
    normalScale: new THREE.Vector2(0.22, 0.22),
    roughnessMap: limestoneDetail?.roughnessMap || null,
    roughness: limestoneDetail?.roughnessMap ? 1.0 : 0.66,
    metalness: 0.0,
    clearcoat: 0.05,
    clearcoatRoughness: 0.48,
    envMap: envTexture,
    envMapIntensity: 0.42,
    goboWeight: 0.45,
    bounceWeight: 0.6,
  });

  const brushedNickelMat = new THREE.MeshPhysicalMaterial({
    color: 0xcbc7be,
    roughness: 0.26,
    metalness: 0.90,
    clearcoat: 0.22,
    clearcoatRoughness: 0.24,
    envMap: envTexture,
    envMapIntensity: 0.95,
  });

  const vesselOatMat = createCalibratedPBR("weathered_limestone", {
    color: 0xded6c8,
    roughness: 0.68,
    metalness: 0.0,
    envMap: envTexture,
    envMapIntensity: 0.36,
    goboWeight: 0.25,
  });

  const vesselClayMat = createCalibratedPBR("weathered_limestone", {
    color: 0xba9674,
    roughness: 0.76,
    metalness: 0.0,
    envMap: envTexture,
    envMapIntensity: 0.32,
    goboWeight: 0.25,
  });

  const floorMesh = new THREE.Mesh(new THREE.PlaneGeometry(360, 280), oakFloorMat);
  floorMesh.name = "KitchenOakPlankFloor";
  floorMesh.rotation.x = -Math.PI / 2;
  floorMesh.position.set(10.0, FLOOR_Y, -24.0);
  floorMesh.receiveShadow = true;
  kitchenRoot.add(floorMesh);

  // Soft natural penumbra shadow cast by the elevated white-oak dining table onto the distant floor
  // (replaces phantom X-ray board/car shadows cleanly while heroSun stays tightly clamped to the table)
  if (tableFloorShadowTex && tableBounds && sunDirection) {
    const dropT = ((tableBounds.topY ?? -0.16) - FLOOR_Y) / Math.max(0.25, sunDirection.y);
    const midX = (tableBounds.xMin + tableBounds.xMax) * 0.5 - sunDirection.x * dropT;
    const midZ = (tableBounds.zMin + tableBounds.zMax) * 0.5 - sunDirection.z * dropT;
    const pad = 12.0;
    const sw = tableBounds.xMax - tableBounds.xMin + pad;
    const sd = tableBounds.zMax - tableBounds.zMin + pad;
    const tblFloorShadow = new THREE.Mesh(
      new THREE.PlaneGeometry(sw, sd),
      new THREE.MeshBasicMaterial({
        map: tableFloorShadowTex,
        color: 0x202226,
        transparent: true,
        opacity: 0.46,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -1,
      })
    );
    tblFloorShadow.name = "TableSoftFloorShadowPlane";
    tblFloorShadow.rotation.x = -Math.PI * 0.5;
    tblFloorShadow.position.set(midX, FLOOR_Y + 0.08, midZ);
    tblFloorShadow.raycast = () => {};
    kitchenRoot.add(tblFloorShadow);
  }

  const rearWallGroup = new THREE.Group();
  rearWallGroup.name = "KitchenRearNorthWall";
  rearWallGroup.position.z = REAR_GROUP_Z;
  kitchenRoot.add(rearWallGroup);

  const WIN_X0 = -36.5;
  const WIN_X1 = -2.5;
  const WIN_SILL_Y = -4.20;
  const WIN_TOP_Y = 28.0;
  const WIN_W = WIN_X1 - WIN_X0;
  const WIN_H = WIN_TOP_Y - WIN_SILL_Y;
  const WIN_CX = (WIN_X0 + WIN_X1) * 0.5;
  const WIN_CY = (WIN_SILL_Y + WIN_TOP_Y) * 0.5;
  const WALL_THICK = 3.6;

  const wallGeos = [
    makeNonIndexedTransformedGeo(new THREE.BoxGeometry(120.0, CEIL_Y - FLOOR_Y, WALL_THICK), {
      x: WIN_X0 - 60.0,
      y: (FLOOR_Y + CEIL_Y) * 0.5,
      z: REAR_WALL_Z,
    }),
    makeNonIndexedTransformedGeo(new THREE.BoxGeometry(180.0, CEIL_Y - FLOOR_Y, WALL_THICK), {
      x: WIN_X1 + 90.0,
      y: (FLOOR_Y + CEIL_Y) * 0.5,
      z: REAR_WALL_Z,
    }),
    makeNonIndexedTransformedGeo(new THREE.BoxGeometry(WIN_W, WIN_SILL_Y - FLOOR_Y, WALL_THICK), {
      x: WIN_CX,
      y: (FLOOR_Y + WIN_SILL_Y) * 0.5,
      z: REAR_WALL_Z,
    }),
    makeNonIndexedTransformedGeo(new THREE.BoxGeometry(WIN_W, CEIL_Y - WIN_TOP_Y, WALL_THICK), {
      x: WIN_CX,
      y: (WIN_TOP_Y + CEIL_Y) * 0.5,
      z: REAR_WALL_Z,
    }),
    makeNonIndexedTransformedGeo(new THREE.BoxGeometry(3.5, CEIL_Y - FLOOR_Y, 200.0), {
      x: -154.0,
      y: (FLOOR_Y + CEIL_Y) * 0.5,
      z: 36.0,
    }),
    makeNonIndexedTransformedGeo(new THREE.BoxGeometry(3.5, CEIL_Y - FLOOR_Y, 200.0), {
      x: 172.0,
      y: (FLOOR_Y + CEIL_Y) * 0.5,
      z: 36.0,
    }),
  ];
  const mergedWallMesh = new THREE.Mesh(mergeGeometries(wallGeos, false), plasterWallMat);
  mergedWallMesh.name = "KitchenPlasterWalls";
  mergedWallMesh.castShadow = true;
  mergedWallMesh.receiveShadow = true;
  rearWallGroup.add(mergedWallMesh);

  const REVEAL_DEPTH = 4.8;
  const revealGeos = [
    makeNonIndexedTransformedGeo(new THREE.BoxGeometry(0.55, WIN_H, REVEAL_DEPTH), {
      x: WIN_X0 + 0.275,
      y: WIN_CY,
      z: REAR_WALL_Z + 0.55,
    }),
    makeNonIndexedTransformedGeo(new THREE.BoxGeometry(0.55, WIN_H, REVEAL_DEPTH), {
      x: WIN_X1 - 0.275,
      y: WIN_CY,
      z: REAR_WALL_Z + 0.55,
    }),
    makeNonIndexedTransformedGeo(new THREE.BoxGeometry(WIN_W, 0.55, REVEAL_DEPTH), {
      x: WIN_CX,
      y: WIN_TOP_Y - 0.275,
      z: REAR_WALL_Z + 0.55,
    }),
  ];
  const revealMesh = new THREE.Mesh(mergeGeometries(revealGeos, false), plasterRevealMat);
  revealMesh.name = "KitchenSunlitWindowReveal";
  revealMesh.castShadow = true;
  revealMesh.receiveShadow = true;
  rearWallGroup.add(revealMesh);

  const SILL_THICK = 0.95;
  const SILL_DEPTH = 5.10;
  const sillMesh = new THREE.Mesh(
    new THREE.BoxGeometry(WIN_W + 2.4, SILL_THICK, SILL_DEPTH),
    limestoneMat
  );
  sillMesh.name = "KitchenLimestoneWindowsill";
  sillMesh.position.set(WIN_CX, WIN_SILL_Y - SILL_THICK * 0.5, REAR_WALL_Z + 2.25);
  sillMesh.castShadow = true;
  sillMesh.receiveShadow = true;
  rearWallGroup.add(sillMesh);

  const MULLION_Z = REAR_WALL_Z - 0.35;
  const mullionGeos = [
    makeNonIndexedTransformedGeo(new THREE.BoxGeometry(WIN_W, 0.72, 0.75), {
      x: WIN_CX,
      y: WIN_TOP_Y - 0.36,
      z: MULLION_Z,
    }),
    makeNonIndexedTransformedGeo(new THREE.BoxGeometry(WIN_W, 0.72, 0.75), {
      x: WIN_CX,
      y: WIN_SILL_Y + 0.36,
      z: MULLION_Z,
    }),
    makeNonIndexedTransformedGeo(new THREE.BoxGeometry(0.72, WIN_H, 0.75), {
      x: WIN_X0 + 0.36,
      y: WIN_CY,
      z: MULLION_Z,
    }),
    makeNonIndexedTransformedGeo(new THREE.BoxGeometry(0.72, WIN_H, 0.75), {
      x: WIN_X1 - 0.36,
      y: WIN_CY,
      z: MULLION_Z,
    }),
    makeNonIndexedTransformedGeo(new THREE.BoxGeometry(0.62, WIN_H, 0.68), {
      x: WIN_CX + 2.2,
      y: WIN_CY,
      z: MULLION_Z,
    }),
    makeNonIndexedTransformedGeo(new THREE.BoxGeometry(WIN_W, 0.52, 0.62), {
      x: WIN_CX,
      y: WIN_SILL_Y + WIN_H * 0.64,
      z: MULLION_Z,
    }),
  ];
  const mullionMesh = new THREE.Mesh(mergeGeometries(mullionGeos, false), bronzeMullionMat);
  mullionMesh.name = "KitchenBronzeWindowMullions";
  mullionMesh.castShadow = true;
  mullionMesh.receiveShadow = true;
  rearWallGroup.add(mullionMesh);

  const glassPaneMesh = new THREE.Mesh(new THREE.PlaneGeometry(WIN_W - 1.2, WIN_H - 1.2), windowGlassMat);
  glassPaneMesh.name = "KitchenWindowGlass";
  glassPaneMesh.position.set(WIN_CX, WIN_CY, MULLION_Z + 0.12);
  glassPaneMesh.castShadow = false;
  rearWallGroup.add(glassPaneMesh);

  const gardenBackdrop = new THREE.Mesh(new THREE.PlaneGeometry(WIN_W + 10.0, WIN_H + 10.0), hdrGardenMat);
  gardenBackdrop.name = "KitchenMorningGardenBackdrop";
  gardenBackdrop.position.set(WIN_CX, WIN_CY + 0.5, REAR_WALL_Z - 3.6);
  rearWallGroup.add(gardenBackdrop);

  const cabGroup = new THREE.Group();
  cabGroup.name = "KitchenLowerCabinetryGroup";
  rearWallGroup.add(cabGroup);

  const CAB_X0 = 6.8;
  const CAB_X1 = 84.8;
  const CAB_W = CAB_X1 - CAB_X0;
  const CAB_CX = (CAB_X0 + CAB_X1) * 0.5;
  const CAB_DEPTH = 4.60;
  const CAB_FRONT_Z = REAR_WALL_Z + WALL_THICK * 0.5 + CAB_DEPTH;
  const COUNTER_TOP = -2.40;
  const SLAB_THICK = 1.26;
  const SLAB_OVERHANG = 1.26;
  const TOE_KICK_TOP = FLOOR_Y + 3.8;
  const CARCASS_TOP = COUNTER_TOP - SLAB_THICK;

  const shadowGapGeos = [
    makeNonIndexedTransformedGeo(
      new THREE.BoxGeometry(CAB_W - 1.2, TOE_KICK_TOP - FLOOR_Y, CAB_DEPTH - 0.9),
      {
        x: CAB_CX,
        y: (FLOOR_Y + TOE_KICK_TOP) * 0.5,
        z: CAB_FRONT_Z - (CAB_DEPTH + 0.9) * 0.5,
      }
    ),
    makeNonIndexedTransformedGeo(
      new THREE.BoxGeometry(CAB_W - 0.4, CARCASS_TOP - TOE_KICK_TOP, CAB_DEPTH - 0.36),
      {
        x: CAB_CX,
        y: (TOE_KICK_TOP + CARCASS_TOP) * 0.5,
        z: CAB_FRONT_Z - (CAB_DEPTH + 0.36) * 0.5,
      }
    ),
    makeNonIndexedTransformedGeo(new THREE.BoxGeometry(CAB_W - 0.4, 0.55, 0.55), {
      x: CAB_CX,
      y: CARCASS_TOP - 0.28,
      z: CAB_FRONT_Z - 0.22,
    }),
  ];
  const shadowGapMesh = new THREE.Mesh(mergeGeometries(shadowGapGeos, false), shadowGapMat);
  shadowGapMesh.name = "KitchenCredenzaShadowChannels";
  shadowGapMesh.castShadow = true;
  shadowGapMesh.receiveShadow = true;
  cabGroup.add(shadowGapMesh);

  const NUM_BAYS = 3;
  const GAP_U = 0.26;
  const bayWidth = (CAB_W - GAP_U * (NUM_BAYS + 1)) / NUM_BAYS;
  const doorHeight = CARCASS_TOP - TOE_KICK_TOP - 0.62;
  const doorCY = TOE_KICK_TOP + doorHeight * 0.5;
  const doorRng = mulberry32(0x3ba90a4);
  const cabOakGeos = [
    makeNonIndexedTransformedGeo(
      new THREE.BoxGeometry(0.65, CARCASS_TOP - FLOOR_Y, CAB_DEPTH + 0.20),
      {
        x: CAB_X0 + 0.325,
        y: (FLOOR_Y + CARCASS_TOP) * 0.5,
        z: CAB_FRONT_Z - (CAB_DEPTH + 0.20) * 0.5,
        uvShift: { su: 0.5, sv: 1.1, ou: 0.11, ov: 0.07 },
      }
    ),
  ];

  for (let b = 0; b < NUM_BAYS; b++) {
    const bx = CAB_X0 + GAP_U + bayWidth * 0.5 + b * (bayWidth + GAP_U);
    const uvShift = {
      su: 0.58 + doorRng() * 0.16,
      sv: 0.82 + doorRng() * 0.16,
      ou: doorRng() * 0.73 + b * 0.29,
      ov: doorRng() * 0.61 + b * 0.19,
    };
    const doorGeo = createBeveledDoorGeometry(bayWidth, doorHeight, 0.44, 0.15, uvShift);
    const uvAttr = doorGeo.attributes.uv;
    for (let k = 0; k < uvAttr.count; k++) {
      uvAttr.setXY(k, uvAttr.getY(k), uvAttr.getX(k));
    }
    doorGeo.translate(bx, doorCY, CAB_FRONT_Z + 0.06);
    cabOakGeos.push(doorGeo);
  }

  const credenzaDoorsMesh = new THREE.Mesh(mergeGeometries(cabOakGeos, false), cabinetOakMat);
  credenzaDoorsMesh.name = "KitchenRiftOakCredenzaBays";
  credenzaDoorsMesh.castShadow = true;
  credenzaDoorsMesh.receiveShadow = true;
  cabGroup.add(credenzaDoorsMesh);

  const slabDepth = CAB_DEPTH + SLAB_OVERHANG;
  const limestoneGeos = [
    makeNonIndexedTransformedGeo(new THREE.BoxGeometry(CAB_W + 1.0, SLAB_THICK, slabDepth), {
      x: CAB_CX,
      y: COUNTER_TOP - SLAB_THICK * 0.5,
      z: CAB_FRONT_Z + SLAB_OVERHANG - slabDepth * 0.5,
    }),
    makeNonIndexedTransformedGeo(new THREE.BoxGeometry(CAB_W + 1.0, 6.2, 0.55), {
      x: CAB_CX,
      y: COUNTER_TOP + 3.1,
      z: REAR_WALL_Z + WALL_THICK * 0.5 + 0.275,
    }),
  ];
  const counterSlabMesh = new THREE.Mesh(mergeGeometries(limestoneGeos, false), limestoneMat);
  counterSlabMesh.name = "KitchenLimestoneCounterSlab";
  counterSlabMesh.castShadow = true;
  counterSlabMesh.receiveShadow = true;
  cabGroup.add(counterSlabMesh);

  const FAUCET_X = 43.5;
  const FAUCET_Z = CAB_FRONT_Z - 2.35;
  const spoutCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(FAUCET_X, COUNTER_TOP + 1.9, FAUCET_Z),
    new THREE.Vector3(FAUCET_X, COUNTER_TOP + 6.4, FAUCET_Z),
    new THREE.Vector3(FAUCET_X, COUNTER_TOP + 8.2, FAUCET_Z + 0.95),
    new THREE.Vector3(FAUCET_X, COUNTER_TOP + 7.4, FAUCET_Z + 2.35),
    new THREE.Vector3(FAUCET_X, COUNTER_TOP + 5.7, FAUCET_Z + 2.55),
  ]);
  const faucetGeos = [
    makeNonIndexedTransformedGeo(new THREE.CylinderGeometry(0.82, 0.94, 0.26, 24), {
      x: FAUCET_X,
      y: COUNTER_TOP + 0.13,
      z: FAUCET_Z,
    }),
    makeNonIndexedTransformedGeo(new THREE.CylinderGeometry(0.52, 0.56, 2.05, 24), {
      x: FAUCET_X,
      y: COUNTER_TOP + 1.15,
      z: FAUCET_Z,
    }),
    makeNonIndexedTransformedGeo(new THREE.CylinderGeometry(0.32, 0.32, 0.68, 18), {
      x: FAUCET_X + 0.62,
      y: COUNTER_TOP + 1.32,
      z: FAUCET_Z,
      rz: Math.PI * 0.5,
    }),
    makeNonIndexedTransformedGeo(new THREE.CylinderGeometry(0.09, 0.10, 1.85, 14), {
      x: FAUCET_X + 0.88,
      y: COUNTER_TOP + 2.15,
      z: FAUCET_Z + 0.18,
      rx: 0.22,
    }),
    makeNonIndexedTransformedGeo(new THREE.TubeGeometry(spoutCurve, 28, 0.28, 16, false), {}),
    makeNonIndexedTransformedGeo(new THREE.CylinderGeometry(0.30, 0.27, 0.24, 18), {
      x: FAUCET_X,
      y: COUNTER_TOP + 5.62,
      z: FAUCET_Z + 2.55,
    }),
  ];
  const faucetMesh = new THREE.Mesh(mergeGeometries(faucetGeos, false), brushedNickelMat);
  faucetMesh.name = "KitchenBrushedNickelFaucet";
  faucetMesh.castShadow = true;
  faucetMesh.receiveShadow = true;
  cabGroup.add(faucetMesh);

  const vesselAoMat = new THREE.MeshBasicMaterial({
    map: radialAoTex,
    transparent: true,
    opacity: 0.52,
    depthWrite: false,
  });

  const oatProfile = [
    new THREE.Vector2(0.0, 0.0),
    new THREE.Vector2(1.45, 0.0),
    new THREE.Vector2(1.88, 1.4),
    new THREE.Vector2(1.96, 3.6),
    new THREE.Vector2(1.42, 5.8),
    new THREE.Vector2(1.18, 7.1),
    new THREE.Vector2(1.30, 7.45),
    new THREE.Vector2(1.06, 7.45),
    new THREE.Vector2(0.98, 5.8),
  ];
  const oatVessel = new THREE.Mesh(new THREE.LatheGeometry(oatProfile, 28), vesselOatMat);
  oatVessel.name = "KitchenStonewarePitcher";
  oatVessel.position.set(22.8, COUNTER_TOP, CAB_FRONT_Z - 1.85);
  oatVessel.castShadow = true;
  oatVessel.receiveShadow = true;
  cabGroup.add(oatVessel);

  const clayProfile = [
    new THREE.Vector2(0.0, 0.0),
    new THREE.Vector2(1.55, 0.0),
    new THREE.Vector2(2.05, 1.8),
    new THREE.Vector2(2.15, 4.4),
    new THREE.Vector2(1.95, 5.2),
    new THREE.Vector2(1.75, 4.4),
    new THREE.Vector2(0.0, 0.6),
  ];
  const clayBowl = new THREE.Mesh(new THREE.LatheGeometry(clayProfile, 28), vesselClayMat);
  clayBowl.name = "KitchenStonewareBowl";
  clayBowl.position.set(28.2, COUNTER_TOP, CAB_FRONT_Z - 1.65);
  clayBowl.castShadow = true;
  clayBowl.receiveShadow = true;
  cabGroup.add(clayBowl);

  const vesselAoGeos = [
    [22.8, CAB_FRONT_Z - 1.85, 3.8],
    [28.2, CAB_FRONT_Z - 1.65, 4.2],
    [FAUCET_X, FAUCET_Z, 2.2],
  ].map(([vx, vz, r]) =>
    makeNonIndexedTransformedGeo(new THREE.PlaneGeometry(r, r), {
      x: vx,
      y: COUNTER_TOP + 0.015,
      z: vz,
      rx: -Math.PI * 0.5,
    })
  );
  const mergedVesselAo = new THREE.Mesh(mergeGeometries(vesselAoGeos, false), vesselAoMat);
  mergedVesselAo.name = "KitchenCounterVesselContactAO";
  mergedVesselAo.raycast = () => {};
  cabGroup.add(mergedVesselAo);

  return {
    kitchenRoot,
    floorY: FLOOR_Y,
    windowsillMesh: sillMesh,
    cabinetGroup: cabGroup,
    sillWorldY: WIN_SILL_Y,
    planterAnchorWorld: new THREE.Vector3(-11.8, WIN_SILL_Y, REAR_GROUP_Z + REAR_WALL_Z + 2.25),
  };
}

/**
 * Procedural fallback 1:64 vehicle builder (used only if GLB decode fails).
 */
function buildProceduralFallbackVehicle(classKey, bodyMat, glassMat, wheelMat, brakeMat) {
  const spec = VEHICLE_CLASSES[classKey] || VEHICLE_CLASSES.sedan;
  const root = new THREE.Group();
  const bodyRig = new THREE.Group();
  bodyRig.name = "BodyRig";
  root.add(bodyRig);

  const chassis = new THREE.Group();
  chassis.name = "Chassis";
  bodyRig.add(chassis);

  const bodyMesh = new THREE.Mesh(
    new THREE.BoxGeometry(spec.widthMeters * 0.94, spec.heightMeters * 0.54, spec.lengthMeters * 0.96),
    bodyMat
  );
  bodyMesh.position.y = spec.wheelRadius + spec.heightMeters * 0.24;
  bodyMesh.castShadow = true;
  bodyMesh.receiveShadow = true;
  chassis.add(bodyMesh);

  const cabinMesh = new THREE.Mesh(
    new THREE.BoxGeometry(spec.widthMeters * 0.78, spec.heightMeters * 0.36, spec.lengthMeters * 0.52),
    glassMat
  );
  cabinMesh.position.set(0, spec.wheelRadius + spec.heightMeters * 0.62, -spec.lengthMeters * 0.04);
  chassis.add(cabinMesh);

  const tailLight = new THREE.Mesh(
    new THREE.BoxGeometry(spec.widthMeters * 0.82, 0.12, 0.08),
    brakeMat
  );
  tailLight.position.set(0, spec.wheelRadius + 0.26, -spec.lengthMeters * 0.48);
  chassis.add(tailLight);

  const wheels = [];
  const halfTrack = spec.widthMeters * 0.43;
  const wheelGeo = new THREE.CylinderGeometry(spec.wheelRadius, spec.wheelRadius, 0.22, 20);
  wheelGeo.rotateZ(Math.PI * 0.5);
  for (const [nm, sx, sz] of [
    ["Wheel_FL", halfTrack, spec.frontAxleOffset],
    ["Wheel_FR", -halfTrack, spec.frontAxleOffset],
    ["Wheel_RL", halfTrack, -spec.rearAxleOffset],
    ["Wheel_RR", -halfTrack, -spec.rearAxleOffset],
  ]) {
    const wPivot = new THREE.Group();
    wPivot.name = nm;
    wPivot.position.set(sx, spec.wheelRadius, sz);
    const wm = new THREE.Mesh(wheelGeo, wheelMat);
    wm.castShadow = true;
    wPivot.add(wm);
    bodyRig.add(wPivot);
    wheels.push(wPivot);
  }

  return { root, bodyRig, chassis, wheels, brakeMeshes: [tailLight] };
}

function resolveGlbDecoder(mod, preferredName) {
  if (mod && typeof mod[preferredName] === "function") return mod[preferredName];
  if (mod && typeof mod.decodeGlbBuffer === "function") return mod.decodeGlbBuffer;
  if (mod) {
    for (const key of Object.keys(mod)) {
      if (typeof mod[key] === "function" && /^decode.*GlbBuffer$/i.test(key)) {
        return mod[key];
      }
    }
  }
  return null;
}

function prepareBakedGlbMaps(origMat, maxAniso = 8) {
  if (!origMat) {
    return {
      map: null,
      normalMap: null,
      roughnessMap: null,
      metalnessMap: null,
      aoMap: null,
      hasAnyBakedMap: false,
    };
  }
  const map = origMat.map || null;
  const normalMap = origMat.normalMap || null;
  const roughnessMap = origMat.roughnessMap || null;
  const metalnessMap = origMat.metalnessMap || null;
  const aoMap = origMat.aoMap || null;
  const targetAniso = Math.max(1, Number(maxAniso) || 8);

  if (map) {
    map.colorSpace = THREE.SRGBColorSpace;
    map.anisotropy = Math.max(map.anisotropy || 1, targetAniso);
    map.needsUpdate = true;
  }
  for (const dataTex of [normalMap, roughnessMap, metalnessMap, aoMap]) {
    if (dataTex) {
      dataTex.anisotropy = Math.max(dataTex.anisotropy || 1, targetAniso);
      dataTex.needsUpdate = true;
    }
  }
  if (aoMap) {
    aoMap.channel = 0;
  }

  return {
    map,
    normalMap,
    roughnessMap,
    metalnessMap,
    aoMap,
    hasAnyBakedMap: Boolean(map || normalMap || roughnessMap || metalnessMap || aoMap),
  };
}

function ensureGeometryUv1(geom) {
  if (!geom || !geom.attributes) return;
  if (geom.attributes.uv && !geom.attributes.uv1) {
    geom.setAttribute("uv1", geom.attributes.uv);
  }
}

const _grayscaleMapCache = new WeakMap();
function isNeutralGrayscaleMap(tex) {
  if (!tex) return false;
  if (_grayscaleMapCache.has(tex)) return _grayscaleMapCache.get(tex);
  const img = tex.image;
  if (!img || !img.width || !img.height) {
    _grayscaleMapCache.set(tex, false);
    return false;
  }
  try {
    const c = document.createElement("canvas");
    c.width = 8;
    c.height = 8;
    const ctx = c.getContext("2d");
    ctx.drawImage(img, 0, 0, 8, 8);
    const d = ctx.getImageData(0, 0, 8, 8).data;
    let maxChroma = 0;
    let avgLum = 0;
    for (let i = 0; i < d.length; i += 4) {
      const r = d[i] / 255;
      const g = d[i + 1] / 255;
      const b = d[i + 2] / 255;
      maxChroma = Math.max(maxChroma, Math.max(r, g, b) - Math.min(r, g, b));
      avgLum += (r + g + b) / 3;
    }
    avgLum /= 64;
    const res = maxChroma < 0.08 && avgLum > 0.72;
    _grayscaleMapCache.set(tex, res);
    return res;
  } catch (_) {
    _grayscaleMapCache.set(tex, false);
    return false;
  }
}

function detectSoftwareWebGL(renderer) {
  return isSoftwareWebGL(renderer);
}

/**
 * Creates the Dual-Board 6x6 Photoreal Scandinavian Kitchen & 1:64 Die-Cast Tabletop World.
 */
export function createCourtyardWorld(canvas) {
  const tel = ensureTelemetry();

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      powerPreference: "high-performance",
      alpha: false,
      stencil: false,
    });
  } catch (_) {
    renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: false,
      alpha: false,
    });
  }

  let isGlContextLost = false;
  const targetCanvas = renderer.domElement || canvas;
  if (targetCanvas && typeof targetCanvas.addEventListener === "function") {
    targetCanvas.addEventListener(
      "webglcontextlost",
      (event) => {
        if (event && typeof event.preventDefault === "function") {
          event.preventDefault();
        }
        isGlContextLost = true;
        console.warn("[world] WebGL2 context lost; halting render loop.");
      },
      false
    );
    targetCanvas.addEventListener(
      "webglcontextrestored",
      () => {
        isGlContextLost = false;
        invalidateShadows();
      },
      false
    );
  }

  const isSoftwareGl = detectSoftwareWebGL(renderer);
  const maxAllowedDpr = 2;
  const shadowMapRes = 4096;

  const initW = Math.max(1, canvas?.clientWidth || window.innerWidth || 1280);
  const initH = Math.max(1, canvas?.clientHeight || window.innerHeight || 720);
  const initDpr = Math.min(window.devicePixelRatio || 1, maxAllowedDpr);

  renderer.setPixelRatio(initDpr);
  renderer.setSize(initW, initH, false);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NoToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.shadowMap.autoUpdate = true;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xeae2d6);

  const maxBoardAnisotropy = Math.min(16, renderer.capabilities?.getMaxAnisotropy?.() || 16);

  const camera = new THREE.PerspectiveCamera(35.0, initW / initH, 0.35, 360.0);

  /**
   * Calibrated Dual-Board Camera Presets:
   *  - `"3d"` (Default Race View): Elevated angled perspective keeping the Foreground Human Board (`z = +9.2`)
   *    large & effortless to drag while the Background AI Board (`z = -9.2`) sits clearly visible behind it
   *    with zero overlap and full clearance above the bottom HUD dock and below the top race bar!
   *  - `"top"` (Overhead Dual-Board Race Flat-Lay): Clean 90-degree overhead view (`pos.z > target.z` so North is strictly UP).
   *  - `"macro"` (Collector Dual-Track Grazing Angle): Dramatic 3/4 grazing shot across foreground cars toward AI board.
   */
  const CAMERA_PRESETS = {
    "3d": {
      pos: new THREE.Vector3(0.25, 37.8, 40.2),
      target: new THREE.Vector3(0.25, -0.35, 3.25),
      fov: 36.8,
      dofFocusRange: 96.0,
      dofMaxBlurPx: 0.0,
    },
    macro: {
      pos: new THREE.Vector3(-12.8, 16.2, 33.2),
      target: new THREE.Vector3(0.8, 0.15, 2.2),
      fov: 34.0,
      dofFocusRange: 40.0,
      dofMaxBlurPx: 2.0,
    },
    top: {
      pos: new THREE.Vector3(0.55, 59.5, 0.56),
      target: new THREE.Vector3(0.55, 0.0, 0.50),
      fov: 42.2,
      dofFocusRange: 96.0,
      dofMaxBlurPx: 0.0,
    },
  };

  camera.position.copy(CAMERA_PRESETS["3d"].pos);
  camera.lookAt(CAMERA_PRESETS["3d"].target);

  const controls = new CourtyardOrbitControls(camera, canvas);
  controls.maxDistance = 145.0;
  controls.target.copy(CAMERA_PRESETS["3d"].target);
  controls.syncFromCamera();

  const envRT = buildSceneMatchedKitchenPMREM(renderer);
  const envTexture = envRT.texture;
  scene.environment = envTexture;
  if ("environmentIntensity" in scene) {
    scene.environmentIntensity = 0.56;
  }

  const sunDirection = new THREE.Vector3(-30.0, 36.0, -32.0).normalize();
  const BASE_HEMI_INTENSITY = 0.28;
  const BASE_STATIC_SUN_INTENSITY = 0.56;
  const BASE_HERO_SUN_INTENSITY = 3.15;
  const BASE_WINDOW_GOBO = 0.56;

  const shadowRig = createTwoTierShadowRig(scene, {
    sunDir: sunDirection,
    skyColor: 0xbadaf8,
    groundColor: 0xb89e7e,
    hemiIntensity: BASE_HEMI_INTENSITY,
    sunColor: 0xfff1d6,
    staticIntensity: BASE_STATIC_SUN_INTENSITY,
    heroIntensity: BASE_HERO_SUN_INTENSITY,
    staticMapSize: shadowMapRes,
    heroMapSize: shadowMapRes,
    staticSpan: 76,
    heroSpan: 29.0,
  });
  if (shadowRig.hemiLight) {
    shadowRig.hemiLight.intensity = BASE_HEMI_INTENSITY;
  }

  const { staticSun, heroSun } = shadowRig;
  staticSun.intensity = BASE_STATIC_SUN_INTENSITY;
  staticSun.target.position.set(6.0, -4.0, -22.0);
  staticSun.target.updateMatrixWorld(true);
  staticSun.position.copy(staticSun.target.position).addScaledVector(sunDirection, 98.0);
  staticSun.shadow.camera.left = -76;
  staticSun.shadow.camera.right = 76;
  staticSun.shadow.camera.top = 68;
  staticSun.shadow.camera.bottom = -68;
  staticSun.shadow.camera.near = 2.0;
  staticSun.shadow.camera.far = 250.0;
  staticSun.shadow.camera.updateProjectionMatrix();
  staticSun.shadow.bias = -0.00028;
  staticSun.shadow.normalBias = 0.018;
  staticSun.shadow.radius = 2.6;
  staticSun.shadow.autoUpdate = false;
  staticSun.shadow.needsUpdate = true;

  // Tier-2 Dynamic Hero Sun (`4096x4096`, `[-29, +29] x [-28, +28]`, `far = 104` clamped strictly above
  // `floorY = -52` hits at `~126` and below max table-corner depth `~92` so zero X-ray ghost shadows reach the floor!)
  let lastHeroTargetX = 0.5;
  heroSun.intensity = BASE_HERO_SUN_INTENSITY;
  heroSun.shadow.mapSize.set(shadowMapRes, shadowMapRes);
  heroSun.target.position.set(lastHeroTargetX, 0.0, 0.0);
  heroSun.target.updateMatrixWorld(true);
  heroSun.position.copy(heroSun.target.position).addScaledVector(sunDirection, 68.0);
  heroSun.shadow.camera.left = -29.0;
  heroSun.shadow.camera.right = 29.0;
  heroSun.shadow.camera.top = 28.0;
  heroSun.shadow.camera.bottom = -28.0;
  heroSun.shadow.camera.near = 2.0;
  heroSun.shadow.camera.far = 104.0;
  heroSun.shadow.camera.updateProjectionMatrix();
  heroSun.shadow.bias = -0.00016;
  heroSun.shadow.normalBias = 0.0075;
  heroSun.shadow.radius = 2.35;
  heroSun.shadow.autoUpdate = false;
  heroSun.shadow.needsUpdate = true;

  tel.isOpenWorld = true;
  tel.staticShadowAutoUpdate = staticSun.shadow.autoUpdate;
  tel.heroShadowMapSize = shadowMapRes;

  const fillLight = new THREE.DirectionalLight(0xc4dcf6, 0.03);
  fillLight.position.set(28.0, 24.0, 36.0);
  fillLight.castShadow = false;
  scene.add(fillLight);

  const oakBounceLight = new THREE.DirectionalLight(0xeed8b8, 0.05);
  oakBounceLight.position.set(-14.0, -18.0, 22.0);
  oakBounceLight.castShadow = false;
  scene.add(oakBounceLight);

  const windowSillBounceLight = new THREE.PointLight(0xfff8ec, 14.0, 48.0, 1.45);
  windowSillBounceLight.position.set(-12.0, 8.5, -42.0);
  windowSillBounceLight.castShadow = false;
  scene.add(windowSillBounceLight);

  updateWorldCohesionUniforms({
    sunDir: sunDirection,
    warmBounceColor: 0xdcc29e,
    hazeColor: 0xf2ece2,
    hazeDensity: 0.00012,
    canopyGoboStrength: 0.0,
    windowGoboStrength: BASE_WINDOW_GOBO,
  });

  // Calibrate nominal contract.js default exposure (1.06) to Pass 2's airy AgX target (0.98)
  // without editing src/contract.js (preserving user exposure-slider scaling cleanly).
  const EXPOSURE_CALIBRATION = 0.98 / 1.06;
  const INITIAL_EXPOSURE =
    (typeof state.params?.exposure === "number"
      ? state.params.exposure
      : typeof state.exposure === "number"
      ? state.exposure
      : 1.06) * EXPOSURE_CALIBRATION;
  let currentDofFocusDist = camera.position.distanceTo(CAMERA_PRESETS["3d"].target);
  let currentDofFocusRange = CAMERA_PRESETS["3d"].dofFocusRange;
  let currentDofMaxBlurPx = CAMERA_PRESETS["3d"].dofMaxBlurPx;
  let targetDofFocusRange = currentDofFocusRange;
  let targetDofMaxBlurPx = currentDofMaxBlurPx;

  const agxComposer = createFusedAgXComposer(renderer, scene, camera, {
    forceComposerOnSoftware: true,
    lightweightPost: isSoftwareGl,
    exposure: INITIAL_EXPOSURE,
    ssaoStrength: isSoftwareGl ? 0.26 : 0.32,
    ssaoRadiusPx: 5.5,
    dofFocusDist: currentDofFocusDist,
    dofFocusRange: currentDofFocusRange,
    dofMaxBlurPx: isSoftwareGl ? 0.0 : currentDofMaxBlurPx,
    bloomStrength: isSoftwareGl ? 0.13 : 0.16,
    bloomThreshold: 1.15,
    vignette: 0.11,
    grain: 0.0055,
  });

  // Scene hierarchy containers
  const worldRoot = new THREE.Group();
  worldRoot.name = "ParkingBenchTabletopRoot";
  scene.add(worldRoot);

  const tableGroup = new THREE.Group();
  tableGroup.name = "SculptedWhiteOakDiningTable";
  worldRoot.add(tableGroup);

  const boardGroup = new THREE.Group();
  boardGroup.name = "DualPuzzleBoardsAssembly";
  worldRoot.add(boardGroup);

  const humanBoardGroup = new THREE.Group();
  humanBoardGroup.name = "HumanForegroundBoardGroup";
  humanBoardGroup.position.set(BOARD_OFFSETS.human.x, 0, BOARD_OFFSETS.human.z);
  boardGroup.add(humanBoardGroup);

  const aiBoardGroup = new THREE.Group();
  aiBoardGroup.name = "AiBackgroundBoardGroup";
  aiBoardGroup.position.set(BOARD_OFFSETS.ai.x, 0, BOARD_OFFSETS.ai.z);
  boardGroup.add(aiBoardGroup);

  const propsGroup = new THREE.Group();
  propsGroup.name = "TabletopEditorialProps";
  worldRoot.add(propsGroup);

  const vehicleLayer = new THREE.Group();
  vehicleLayer.name = "CollectorFleetLayer";
  worldRoot.add(vehicleLayer);

  const instancedVehiclePoolGroup = new THREE.Group();
  instancedVehiclePoolGroup.name = "CollectorFleetInstancedPools";
  worldRoot.add(instancedVehiclePoolGroup);

  const guideGroup = new THREE.Group();
  guideGroup.name = "TactileBoardGuides";
  worldRoot.add(guideGroup);

  // Lazy procedural fallback textures & upgraded lookdev texture suites
  let papercordTex = null;
  const getPapercordTex = () => (papercordTex || (papercordTex = buildWovenFabricTexture("papercord")));
  const { vehicleContactTex, boardAoTex, tableFloorShadowTex } = buildUpgradedContactShadowTextures();
  const secondaryTex = buildSecondaryLookdevTextures(maxBoardAnisotropy);
  const radialAoTex = buildRadialContactShadowTexture();
  const vehicleHaloTex = buildVehicleHaloTexture();
  const chevronTex = buildChevronTexture();
  const metallicFlakeNormal = buildMetallicFlakeNormalMapV2(maxBoardAnisotropy);
  const brakeSpillTex = buildBrakeSpillTexture();

  // Tactile Corridor Guide & Hint Chevron Meshes (anchored to Foreground Human Board by default)
  const corridorRailMat = new THREE.MeshBasicMaterial({
    color: 0xf4ecdc,
    transparent: true,
    opacity: 0.22,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -2,
  });
  const corridorOutlineGeo = new THREE.PlaneGeometry(1, 1);
  corridorOutlineGeo.rotateX(-Math.PI * 0.5);
  const corridorMesh = new THREE.Mesh(corridorOutlineGeo, corridorRailMat);
  corridorMesh.name = "CorridorLaneGuide";
  corridorMesh.position.y = BOARD6.deckY + 0.008;
  corridorMesh.visible = false;
  corridorMesh.raycast = () => {};
  guideGroup.add(corridorMesh);

  const hintChevronMat = new THREE.MeshBasicMaterial({
    map: chevronTex,
    color: 0xf6ebd2,
    transparent: true,
    opacity: 0.86,
    depthWrite: false,
  });
  const hintGroup = new THREE.Group();
  hintGroup.name = "HintChevronGroup";
  hintGroup.visible = false;
  const hintPlaneGeo = new THREE.PlaneGeometry(0.92, 0.92);
  hintPlaneGeo.rotateX(-Math.PI * 0.5);
  const hintChevrons = [0, 1].map((idx) => {
    const m = new THREE.Mesh(hintPlaneGeo, hintChevronMat);
    m.position.x = idx * 0.58;
    m.raycast = () => {};
    hintGroup.add(m);
    return m;
  });
  guideGroup.add(hintGroup);

  // Shared pooled under-chassis ContactShadowPlane (`1` draw call total for up to 64 vehicles across both boards!)
  const MAX_TOTAL_VEHICLES = 64;
  const vehicleContactMat = new THREE.MeshBasicMaterial({
    map: vehicleContactTex,
    transparent: true,
    opacity: 0.92,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -1,
  });
  const contactShadowUnitGeo = new THREE.PlaneGeometry(1, 1);
  contactShadowUnitGeo.rotateX(-Math.PI * 0.5);
  const contactShadowInstMesh = new THREE.InstancedMesh(contactShadowUnitGeo, vehicleContactMat, MAX_TOTAL_VEHICLES);
  contactShadowInstMesh.name = "Pool_VehicleContactShadows";
  contactShadowInstMesh.count = 0;
  contactShadowInstMesh.visible = false;
  contactShadowInstMesh.frustumCulled = false;
  contactShadowInstMesh.castShadow = false;
  contactShadowInstMesh.receiveShadow = false;
  contactShadowInstMesh.raycast = () => {};
  instancedVehiclePoolGroup.add(contactShadowInstMesh);

  // Collector Fleet Shared Optical Materials — single-pass dark smoked automotive Fresnel crystal
  // (replaces blurry 0.25x transmission FBO for crisp reflections & GPU/software-GL parity!)
  const sharedGlassMat = new THREE.MeshPhysicalMaterial({
    name: "CollectorSmokedCrystalGlass",
    color: new THREE.Color(0x0b1118),
    roughness: 0.025,
    metalness: 0.08,
    ior: 1.52,
    opacity: 0.58,
    transparent: true,
    depthWrite: false,
    clearcoat: 1.0,
    clearcoatRoughness: 0.02,
    reflectivity: 1.0,
    envMap: envTexture,
    envMapIntensity: 1.35,
  });

  const sharedCabrioletGlassMat = new THREE.MeshPhysicalMaterial({
    name: "CollectorCabrioletCrystalGlass",
    color: new THREE.Color(0x101922),
    roughness: 0.02,
    metalness: 0.06,
    ior: 1.52,
    opacity: 0.34,
    transparent: true,
    depthWrite: false,
    clearcoat: 1.0,
    clearcoatRoughness: 0.02,
    reflectivity: 1.0,
    envMap: envTexture,
    envMapIntensity: 1.25,
  });

  const sharedClearLensMat = new THREE.MeshPhysicalMaterial({
    name: "CollectorHeadlampLens",
    color: new THREE.Color(0xd8e2ec),
    roughness: 0.025,
    metalness: 0.14,
    ior: 1.54,
    reflectivity: 0.96,
    clearcoat: 1.0,
    clearcoatRoughness: 0.015,
    transparent: true,
    opacity: 0.42,
    depthWrite: false,
    envMap: envTexture,
    envMapIntensity: 1.40,
  });

  const sharedTaillightMat = new THREE.MeshPhysicalMaterial({
    name: "CollectorRubyTaillight",
    color: new THREE.Color(0x7c0e14),
    emissive: new THREE.Color(0xd91e18),
    emissiveIntensity: 0.24,
    roughness: 0.12,
    metalness: 0.06,
    clearcoat: 1.0,
    clearcoatRoughness: 0.04,
    envMap: envTexture,
    envMapIntensity: 0.95,
  });

  // Independent Dual Exit Gate Boom Physics & State (`human` foreground board & `ai` background board)
  const gateStates = {
    human: {
      isOpen: false,
      angle: 0.0,
      vel: 0.0,
      lastShadowAngle: Infinity,
      boomPivot: null,
      beaconMat: null,
      beaconCoreMat: null,
      throatChevronMat: null,
    },
    ai: {
      isOpen: false,
      angle: 0.0,
      vel: 0.0,
      lastShadowAngle: Infinity,
      boomPivot: null,
      beaconMat: null,
      beaconCoreMat: null,
      throatChevronMat: null,
    },
  };

  // Tabletop Nameplate controllers
  let humanNameplate = null;
  let aiNameplate = null;
  let pendingFrontLabel = state.race?.frontLabel || "YOU";
  let pendingAiLabel = state.race?.opponentLabel || state.hydrogen?.modelDisplay || "Gemini Helium";

  // Upgraded cafe props controller (mug, latte, meniscus, volumetric GLSL steam, coaster, napkin, spoon)
  let cafePropsHandle = null;

  // Active vehicles & pooled BatchedMeshes
  const activeVehicles = new Set();
  const vehicleTemplates = new Map();
  const vehicleInstancedPools = [];
  const bodyPaintMaterialCache = new Map();
  let spawnShadowFrames = 4;
  let shadowUpdateCount = 0;
  let lastHeroShadowFrame = 0;

  // Camera transition & cold-boot arrival glide state
  let currentCameraMode = state.cameraMode || "3d";
  let lastLiveRenderEndMs = -Infinity;
  let camGlideActive = false;
  let camGlideElapsed = 0;
  const CAM_GLIDE_DURATION = 0.62;
  const camGlideStartPos = new THREE.Vector3();
  const camGlideStartTarget = new THREE.Vector3();
  let camGlideStartFov = 35.0;
  const camGlideEndPos = new THREE.Vector3();
  const camGlideEndTarget = new THREE.Vector3();
  let camGlideEndFov = 35.0;
  const OPENING_SETTLE_DURATION = 2.0;
  let hasExplicitStateQuery = false;
  try {
    if (typeof window !== "undefined" && window.location?.search) {
      hasExplicitStateQuery = new URLSearchParams(window.location.search).has("state");
    }
  } catch (_) {}
  let openingSettleRemaining = hasExplicitStateQuery ? 0.0 : OPENING_SETTLE_DURATION;

  // Reusable scratch math objects
  const _tmpMat4 = new THREE.Matrix4();
  const _tmpVec3 = new THREE.Vector3();
  const _tmpBox3 = new THREE.Box3();
  const _settleRay = new THREE.Vector3();
  const _settleStartPos = new THREE.Vector3();
  const _settleStartTarget = new THREE.Vector3();

  // Cached scene scale references for `getScaleDiagnostics()`
  let tableSlabMeshRef = null;
  let humanBoardAssemblyRef = null;
  let aiBoardAssemblyRef = null;
  let mugGroupRef = null;
  let napkinGroupRef = null;
  let herbPlanterRef = null;
  let kitchenEnvRefs = null;
  let chairInstancesRef = null;

  function invalidateShadows() {
    heroSun.shadow.needsUpdate = true;
    renderer.shadowMap.needsUpdate = true;
    shadowUpdateCount += 1;
    lastHeroShadowFrame = state.frameCount || 0;
  }

  function getCollectorBodyPaintMaterial(finishKey, isTarget, origMat) {
    const resolvedKey = isTarget ? "rosso_corsa" : finishKey || "glacier_silver";
    const spec = CURATED_FINISHES[resolvedKey] || CURATED_FINISHES.glacier_silver;
    const cacheKey = `${resolvedKey}_${origMat?.uuid || "proc"}`;
    if (bodyPaintMaterialCache.has(cacheKey)) {
      return bodyPaintMaterialCache.get(cacheKey);
    }

    const baked = prepareBakedGlbMaps(origMat);
    const useBakedAlbedo = baked.map && isNeutralGrayscaleMap(baked.map);
    const isRosso = resolvedKey === "rosso_corsa";
    const isMetallic = !isRosso && (spec.metalness ?? 0.42) >= 0.36;
    const hexStr = isRosso ? "#b22028" : spec.hex;

    // Keep baked AO (`R` channel), drop baked `roughnessMap`/`metalnessMap` (`G=0.14, B=0.49`)
    // so calibrated physical scalars never double-multiply into `r=0.022` mirror plastic!
    // Explicit envMap ensures Three.js r186 honors per-material envMapIntensity.
    const mat = new THREE.MeshPhysicalMaterial({
      name: `CollectorPaint_${resolvedKey}`,
      color: new THREE.Color(hexStr),
      map: useBakedAlbedo ? baked.map : null,
      roughness: isRosso ? 0.20 : isMetallic ? 0.27 : 0.22,
      roughnessMap: null,
      metalness: isRosso ? 0.08 : isMetallic ? 0.56 : 0.10,
      metalnessMap: null,
      normalMap: isMetallic ? metallicFlakeNormal : null,
      normalScale: new THREE.Vector2(0.045, 0.045),
      aoMap: baked.aoMap || null,
      aoMapIntensity: baked.aoMap ? 0.92 : 0.0,
      clearcoat: isRosso ? 0.84 : isMetallic ? 0.86 : 0.82,
      clearcoatRoughness: isRosso ? 0.076 : isMetallic ? 0.080 : 0.078,
      ior: 1.54,
      reflectivity: 0.94,
      envMap: envTexture,
      envMapIntensity: isRosso ? 0.62 : isMetallic ? 0.66 : 0.58,
    });
    injectWorldCohesionHook(mat, { bounceWeight: 0.72, goboWeight: 0.65 });
    bodyPaintMaterialCache.set(cacheKey, mat);
    return mat;
  }

  const sharedChromeMat = new THREE.MeshPhysicalMaterial({
    name: "CollectorMirrorChrome",
    color: new THREE.Color(0xeef2f6),
    roughness: 0.09,
    metalness: 0.96,
    clearcoat: 0.24,
    clearcoatRoughness: 0.04,
    envMap: envTexture,
    envMapIntensity: 1.38,
  });
  injectWorldCohesionHook(sharedChromeMat, { bounceWeight: 0.25, goboWeight: 0.45 });

  const sharedUnmappedMetalTrimMat = new THREE.MeshPhysicalMaterial({
    name: "CollectorBatchedSatinMetalTrim",
    color: new THREE.Color(0xffffff),
    vertexColors: true,
    roughness: 0.32,
    metalness: 0.74,
    clearcoat: 0.18,
    clearcoatRoughness: 0.18,
    envMap: envTexture,
    envMapIntensity: 0.92,
  });
  injectWorldCohesionHook(sharedUnmappedMetalTrimMat, { bounceWeight: 0.45, goboWeight: 0.55 });

  const sharedHeadlightMat = new THREE.MeshPhysicalMaterial({
    name: "CollectorFlutedHeadlight",
    color: new THREE.Color(0xffffff),
    map: secondaryTex.headlight.map,
    normalMap: secondaryTex.headlight.normalMap,
    normalScale: new THREE.Vector2(0.42, 0.42),
    emissive: new THREE.Color(0xfff6e0),
    emissiveIntensity: 0.14,
    roughness: 0.06,
    metalness: 0.36,
    clearcoat: 1.0,
    clearcoatRoughness: 0.02,
    envMap: envTexture,
    envMapIntensity: 1.38,
  });

  const sharedUnmappedOpticsMat = new THREE.MeshPhysicalMaterial({
    name: "CollectorBatchedOpticsEnamel",
    color: new THREE.Color(0xffffff),
    vertexColors: true,
    roughness: 0.07,
    metalness: 0.12,
    clearcoat: 1.0,
    clearcoatRoughness: 0.025,
    envMap: envTexture,
    envMapIntensity: 1.15,
  });
  injectWorldCohesionHook(sharedUnmappedOpticsMat, { bounceWeight: 0.45, goboWeight: 0.55 });

  const sharedBoxTruckCargoMat = new THREE.MeshPhysicalMaterial({
    name: "CollectorBoxTruckCargoCanvas",
    color: new THREE.Color(0xffffff),
    map: secondaryTex.boxTruckCargo.map,
    normalMap: secondaryTex.boxTruckCargo.normalMap,
    normalScale: new THREE.Vector2(0.18, 0.18),
    roughnessMap: secondaryTex.boxTruckCargo.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.04,
    clearcoatRoughness: 0.55,
    sheen: 0.28,
    sheenRoughness: 0.78,
    sheenColor: new THREE.Color(0xe6dccb),
    envMap: envTexture,
    envMapIntensity: 0.42,
  });
  injectWorldCohesionHook(sharedBoxTruckCargoMat, { bounceWeight: 0.75, goboWeight: 0.65 });

  const sharedWagonSkiPodMat = new THREE.MeshPhysicalMaterial({
    name: "CollectorWagonSkiPodSlate",
    color: new THREE.Color(0x343b45),
    roughness: 0.28,
    metalness: 0.14,
    clearcoat: 0.52,
    clearcoatRoughness: 0.10,
    envMap: envTexture,
    envMapIntensity: 0.62,
  });
  injectWorldCohesionHook(sharedWagonSkiPodMat, { bounceWeight: 0.55, goboWeight: 0.65 });

  function stampGeometryVertexColor(geom, hex) {
    const c = new THREE.Color(hex);
    const count = geom.attributes.position.count;
    const arr = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      arr[i * 3] = c.r;
      arr[i * 3 + 1] = c.g;
      arr[i * 3 + 2] = c.b;
    }
    geom.setAttribute("color", new THREE.BufferAttribute(arr, 3));
  }

  function resolveBatchedTrimHex(mName, origMat = null) {
    if (/Chrome/i.test(mName)) return 0xe8edf2;
    if (/Pewter/i.test(mName)) return 0xa4acb6;
    if (/PlatePlinth/i.test(mName)) return 0x24262e;
    if (/DarkTrim/i.test(mName)) return 0x1e2126;
    if (/Headlight/i.test(mName)) return 0xfcfaf2;
    if (/AmberLens/i.test(mName)) return 0xe07b18;
    if (/Taillight/i.test(mName)) return 0x9e1218;
    if (origMat?.color) return origMat.color.getHex();
    return 0xd0d6de;
  }

  function normalizeBatchGeometry(rawGeo, needsVertexColors = false, fallbackColorHex = 0xffffff) {
    if (!rawGeo || !rawGeo.attributes?.position) return null;
    const g = rawGeo.index ? rawGeo.toNonIndexed() : rawGeo.clone();
    const posSrc = g.attributes.position;
    const vCount = posSrc.count;
    if (vCount <= 0) return null;

    const toFloat32Attr = (attr, itemSize) => {
      if (
        attr &&
        attr.count === vCount &&
        attr.itemSize === itemSize &&
        attr.normalized === false &&
        attr.array instanceof Float32Array &&
        attr.array.length === vCount * itemSize &&
        !attr.isInterleavedBufferAttribute
      ) {
        return new THREE.BufferAttribute(attr.array, itemSize, false);
      }
      const out = new Float32Array(vCount * itemSize);
      if (attr && attr.count === vCount) {
        for (let i = 0; i < vCount; i++) {
          if (itemSize >= 1) out[i * itemSize] = attr.getX(i);
          if (itemSize >= 2) out[i * itemSize + 1] = attr.getY(i);
          if (itemSize >= 3) out[i * itemSize + 2] = attr.getZ(i);
        }
      }
      return new THREE.BufferAttribute(out, itemSize, false);
    };

    const posAttr = toFloat32Attr(posSrc, 3);
    if (!g.attributes.normal) {
      g.setAttribute("position", posAttr);
      g.computeVertexNormals();
    }
    const normAttr = toFloat32Attr(g.attributes.normal, 3);
    const uvAttr = toFloat32Attr(g.attributes.uv, 2);
    const uv1Attr = new THREE.BufferAttribute(uvAttr.array, 2, false);

    const clean = new THREE.BufferGeometry();
    clean.setAttribute("position", posAttr);
    clean.setAttribute("normal", normAttr);
    clean.setAttribute("uv", uvAttr);
    clean.setAttribute("uv1", uv1Attr);

    if (needsVertexColors) {
      if (g.attributes.color && g.attributes.color.count === vCount) {
        clean.setAttribute("color", toFloat32Attr(g.attributes.color, 3));
      } else {
        stampGeometryVertexColor(clean, fallbackColorHex);
      }
    }

    clean.computeBoundingBox();
    clean.computeBoundingSphere();
    return clean;
  }

  const upgradedSharedMatCache = new Map();
  function upgradeSharedVehicleMaterial(origMat, opts = {}) {
    const mName = origMat?.name || "Mat_DarkTrim";
    const canonicalName = mName.replace(/\.\d+$/, "");
    if (opts.isWheelPart && /DarkTrim/i.test(canonicalName)) {
      return sharedUnmappedMetalTrimMat;
    }

    if (opts.classKey === "cabriolet" && /Glass/i.test(canonicalName)) {
      return sharedCabrioletGlassMat;
    }
    if (opts.classKey === "box_truck" && /CreamRoof/i.test(canonicalName)) {
      return sharedBoxTruckCargoMat;
    }
    if (opts.classKey === "wagon" && /CreamRoof/i.test(canonicalName)) {
      return sharedWagonSkiPodMat;
    }

    const baked = prepareBakedGlbMaps(origMat);
    const isInteriorTan = /InteriorTan|LeatherTan|TanLeather|Saddle/i.test(canonicalName);
    const roleKey = isInteriorTan
      ? "Mat_InteriorTan"
      : /^Mat_(?:DarkTrim|Interior)$/i.test(canonicalName)
      ? "Mat_DarkCharcoalTrim"
      : canonicalName;
    const cacheKey = roleKey;
    if (upgradedSharedMatCache.has(cacheKey)) {
      const existing = upgradedSharedMatCache.get(cacheKey);
      if (!baked.hasAnyBakedMap || existing.map || existing.normalMap || existing.roughnessMap) {
        return existing;
      }
    }

    if (/Glass/i.test(canonicalName)) {
      if (opts.classKey === "cabriolet") {
        return sharedCabrioletGlassMat;
      }
      upgradedSharedMatCache.set(cacheKey, sharedGlassMat);
      return sharedGlassMat;
    }
    if (/ClearLens/i.test(canonicalName)) {
      upgradedSharedMatCache.set(cacheKey, sharedClearLensMat);
      return sharedClearLensMat;
    }

    if (!baked.hasAnyBakedMap && !isInteriorTan) {
      if (/Chrome/i.test(canonicalName)) {
        upgradedSharedMatCache.set(cacheKey, sharedChromeMat);
        return sharedChromeMat;
      }
      if (/Pewter|PlatePlinth/i.test(canonicalName)) {
        upgradedSharedMatCache.set(cacheKey, sharedUnmappedMetalTrimMat);
        return sharedUnmappedMetalTrimMat;
      }
      if (/Headlight/i.test(canonicalName)) {
        upgradedSharedMatCache.set(cacheKey, sharedHeadlightMat);
        return sharedHeadlightMat;
      }
      if (/AmberLens|Taillight/i.test(canonicalName)) {
        upgradedSharedMatCache.set(cacheKey, sharedUnmappedOpticsMat);
        return sharedUnmappedOpticsMat;
      }
    }

    const baseColor = origMat?.color ? origMat.color.clone() : new THREE.Color(0x2b2e33);
    let roughness = typeof origMat?.roughness === "number" ? origMat.roughness : 0.55;
    let metalness = typeof origMat?.metalness === "number" ? origMat.metalness : 0.15;
    let clearcoat = 0.0;
    let clearcoatRoughness = 0.15;
    let envIntensity = 0.92;
    let mapOverride = baked.map;
    let normalOverride = baked.normalMap;
    let normalScaleVal = 0.55;
    let roughMapOverride = baked.roughnessMap;
    let metalMapOverride = baked.metalnessMap;
    let useRawBaseColor = false;

    if (isInteriorTan) {
      mapOverride = secondaryTex.saddleLeather.map;
      normalOverride = secondaryTex.saddleLeather.normalMap;
      normalScaleVal = 0.16;
      roughMapOverride = null;
      metalMapOverride = null;
      roughness = 0.56;
      metalness = 0.0;
      clearcoat = 0.10;
      clearcoatRoughness = 0.45;
      envIntensity = 0.62;
    } else if (/AlloyRim/i.test(canonicalName)) {
      if (!baked.map) baseColor.setHex(0xd8dee4);
      roughness = baked.roughnessMap ? 1.0 : 0.22;
      metalness = baked.metalnessMap ? 1.0 : 0.90;
      clearcoat = 0.32;
      envIntensity = 1.28;
    } else if (/BrakeRotor/i.test(canonicalName)) {
      if (!baked.map) baseColor.setHex(0xc2c8cf);
      roughness = baked.roughnessMap ? 1.0 : 0.30;
      metalness = baked.metalnessMap ? 1.0 : 0.88;
      envIntensity = 1.15;
    } else if (/BrakeCaliper/i.test(canonicalName)) {
      baseColor.setHex(0x941b1b);
      useRawBaseColor = true;
      roughness = 0.34;
      roughMapOverride = null;
      metalness = 0.28;
      metalMapOverride = null;
      clearcoat = 0.55;
      clearcoatRoughness = 0.10;
      envIntensity = 0.88;
    } else if (/Tire/i.test(canonicalName)) {
      baseColor.setHex(0x262b32);
      useRawBaseColor = true;
      mapOverride = null;
      normalScaleVal = 0.36;
      roughMapOverride = null;
      metalMapOverride = null;
      roughness = 0.82;
      metalness = 0.02;
      envIntensity = 0.40;
    } else if (/CreamRoof/i.test(canonicalName)) {
      if (opts.classKey === "box_truck") return sharedBoxTruckCargoMat;
      if (opts.classKey === "wagon") return sharedWagonSkiPodMat;
      // Smooth semi-gloss warm ivory enamel for SUV & Van roofs (eliminates varnished stucco!)
      if (!baked.map) baseColor.setHex(0xf2ece0);
      normalScaleVal = 0.12;
      roughMapOverride = null;
      metalMapOverride = null;
      roughness = 0.28;
      metalness = 0.04;
      clearcoat = 0.44;
      clearcoatRoughness = 0.11;
      envIntensity = 0.86;
    } else if (roleKey === "Mat_DarkCharcoalTrim") {
      // Satin matte charcoal trim (reduces high-contrast zebra aliasing on pickup bed slats!)
      baseColor.setHex(0x1f2329);
      useRawBaseColor = true;
      mapOverride = null;
      normalScaleVal = 0.24;
      roughMapOverride = null;
      metalMapOverride = null;
      roughness = 0.64;
      metalness = 0.12;
      envIntensity = 0.52;
    }

    const resolvedColor = useRawBaseColor
      ? baseColor
      : mapOverride
      ? new THREE.Color(0xffffff)
      : baseColor;

    const commonProps = {
      name: roleKey,
      color: resolvedColor,
      map: mapOverride,
      normalMap: normalOverride,
      normalScale: new THREE.Vector2(normalScaleVal, normalScaleVal),
      roughness,
      roughnessMap: roughMapOverride,
      metalness,
      metalnessMap: metalMapOverride,
      aoMap: baked.aoMap,
      aoMapIntensity: baked.aoMap ? 0.85 : 0.0,
      envMap: envTexture,
      envMapIntensity: envIntensity * 0.74,
    };
    const mat =
      clearcoat > 0
        ? new THREE.MeshPhysicalMaterial({
            ...commonProps,
            clearcoat,
            clearcoatRoughness,
          })
        : new THREE.MeshStandardMaterial(commonProps);
    injectWorldCohesionHook(mat, { bounceWeight: 0.65, goboWeight: 0.55 });
    upgradedSharedMatCache.set(cacheKey, mat);
    return mat;
  }

  const PAINT_FINISH_TIERS = ["rosso", "metallic", "enamel"];
  const _batchBootstrapWhite = new THREE.Color(0xffffff);

  function resolvePaintFinishTier(resolvedPaintKey, isTarget) {
    if (isTarget || resolvedPaintKey === "rosso_corsa") return "rosso";
    const spec = CURATED_FINISHES[resolvedPaintKey] || CURATED_FINISHES.glacier_silver;
    return (spec.metalness ?? 0.42) >= 0.36 ? "metallic" : "enamel";
  }

  function buildCalibratedTierPaintMaterial(tierKey, sampleOrigMat) {
    const basePaint = getCollectorBodyPaintMaterial(
      tierKey === "rosso" ? "rosso_corsa" : tierKey === "metallic" ? "glacier_silver" : "warm_chalk",
      tierKey === "rosso",
      sampleOrigMat
    );
    const instMat = basePaint.clone();
    // Material.clone() deep-copies userData while dropping onBeforeCompile — reset flag before re-hooking!
    instMat.userData = {};
    instMat.name = `CollectorBatchedPaint_${tierKey}`;
    instMat.vertexColors = false;
    instMat.color.setHex(0xffffff);
    instMat.roughnessMap = null;
    instMat.metalnessMap = null;
    instMat.envMap = envTexture;
    if (tierKey === "rosso") {
      instMat.metalness = 0.08;
      instMat.roughness = 0.20;
      instMat.normalMap = null;
      instMat.clearcoat = 0.84;
      instMat.clearcoatRoughness = 0.076;
      instMat.envMapIntensity = 0.62;
    } else if (tierKey === "metallic") {
      instMat.metalness = 0.56;
      instMat.roughness = 0.27;
      instMat.normalMap = metallicFlakeNormal;
      instMat.normalScale.set(0.045, 0.045);
      instMat.clearcoat = 0.86;
      instMat.clearcoatRoughness = 0.080;
      instMat.envMapIntensity = 0.66;
    } else {
      instMat.metalness = 0.10;
      instMat.roughness = 0.22;
      instMat.normalMap = null;
      instMat.clearcoat = 0.82;
      instMat.clearcoatRoughness = 0.078;
      instMat.envMapIntensity = 0.58;
    }
    injectWorldCohesionHook(instMat, { bounceWeight: 0.72, goboWeight: 0.65 });
    return instMat;
  }

  function createConfiguredBatchedMesh({ name, mat, maxInstances, totalVertices, castShadow, initColorTex = false }) {
    const safeVerts = Math.max(36, totalVertices + 64);
    const bm = new THREE.BatchedMesh(maxInstances, safeVerts, 0, mat);
    bm.name = name;
    bm.frustumCulled = false;
    bm.perObjectFrustumCulled = false;
    bm.sortObjects = Boolean(mat.transparent);
    bm.castShadow = Boolean(castShadow);
    bm.receiveShadow = true;
    bm.visible = false;
    bm.raycast = () => {};
    instancedVehiclePoolGroup.add(bm);
    const entry = {
      mesh: bm,
      mat,
      castShadow: Boolean(castShadow),
      maxInstances,
      needsColorBootstrap: Boolean(initColorTex),
      colorBootstrapped: false,
    };
    vehicleInstancedPools.push(entry);
    return entry;
  }

  /**
   * Updates the AI back-board's tabletop nameplate (`"Gemini Helium"`, `"Gemini Hydrogen"`).
   */
  function setAiOpponentLabel(label) {
    const clean = String(label || state.race?.opponentLabel || "Gemini Helium").trim();
    pendingAiLabel = clean;
    if (aiNameplate) {
      aiNameplate.setLabel(clean);
    }
  }

  /**
   * Updates the front-board's tabletop nameplate (`"YOU"` in human vs AI, `"Gemini Hydrogen"` in AI vs AI).
   */
  function setFrontBoardLabel(label) {
    const clean = String(label || state.race?.frontLabel || "YOU").trim();
    pendingFrontLabel = clean;
    if (humanNameplate) {
      humanNameplate.setLabel(clean);
    }
  }

  const subscribeBus = (evt, fn) => {
    if (!evt) return;
    if (typeof bus?.addEventListener === "function") bus.addEventListener(evt, fn);
    else if (typeof bus?.on === "function") bus.on(evt, fn);
  };

  if (DEMO_EVENTS.MODEL_SELECTED) {
    subscribeBus(DEMO_EVENTS.MODEL_SELECTED, (e) => {
      const nextLabel = e?.detail?.label || state.race?.opponentLabel || "Gemini Helium";
      const nextFrontLabel = e?.detail?.frontLabel || state.race?.frontLabel || "YOU";
      setAiOpponentLabel(nextLabel);
      setFrontBoardLabel(nextFrontLabel);
    });
  }

  subscribeBus(DEMO_EVENTS.CAMERA_CHANGED, (e) => {
    if (e.detail?.cameraMode && e.detail.cameraMode !== currentCameraMode) {
      const immediate = (state.frameCount || 0) === 0;
      if (!immediate) interruptOpeningSettle();
      setCameraMode(e.detail.cameraMode, immediate);
    }
  });

  subscribeBus(DEMO_EVENTS.PARAM_CHANGED, (e) => {
    const expParam = e.detail?.params?.exposure;
    if (typeof expParam === "number") {
      agxComposer.setExposure(expParam * EXPOSURE_CALIBRATION);
    }
    const k = e.detail?.key;
    const v = e.detail?.value;
    if (k === "exposure" && typeof v === "number") {
      agxComposer.setExposure(v * EXPOSURE_CALIBRATION);
    } else if (k === "cameraMode" && typeof v === "string") {
      setCameraMode(v, false);
    }
  });

  /**
   * Async scene assembly: builds sculpted white-oak dining table, Scandinavian kitchen room,
   * TWO identical 6x6 laser-etched beechwood & slate boards (`human` at z=+9.2, `ai` at z=-9.2),
   * tabletop plaques (`YOU` & dynamic `AI Opponent`), editorial props, and all 10 collector car BatchedMesh pools.
   */
  const ready = (async () => {
    const [oakImgTex, beechImgTex, limestoneImgTex] = await Promise.all([
      loadDataUriTexture(PALE_WHITE_OAK_DATA_URI, "oak", { repeat: [2, 2] }),
      loadDataUriTexture(BEECH_WOOD_DATA_URI, "beech", { repeat: [2, 2] }),
      loadDataUriTexture(CREAM_LIMESTONE_DATA_URI, "limestone", { repeat: [2, 2] }),
    ]);

    // 1. Sunlit Sculpted European White-Oak Dining Table proportioned cleanly for TWO 6x6 boards + plaques + East runways
    const specTb = PHYSICAL_SCALE_SPEC.tableBounds || {};
    const tb = {
      xMin: Math.min(specTb.xMin ?? -22.8, -21.6),
      xMax: Math.max(specTb.xMax ?? 22.8, 19.8),
      zMin: Math.min(specTb.zMin ?? -21.0, -20.6),
      zMax: Math.max(specTb.zMax ?? 21.0, 20.6),
      topY: specTb.topY ?? BOARD6.tableY,
    };
    const slabThickness = PHYSICAL_SCALE_SPEC.tableSlabThicknessUnits || 2.80;
    const oakPbr = buildPhotoCoupledWhiteOakSuite(oakImgTex, maxBoardAnisotropy);

    const oakSlabMat = new THREE.MeshStandardMaterial({
      name: "Mat_SculptedRiftWhiteOak",
      map: oakPbr.albedoTex,
      normalMap: oakPbr.normalTex,
      normalScale: new THREE.Vector2(0.46, 0.46),
      roughnessMap: oakPbr.ormTex,
      aoMap: oakPbr.ormTex,
      aoMapIntensity: 0.68,
      roughness: 1.0,
      metalness: 0.0,
      envMap: envTexture,
      envMapIntensity: 0.38,
    });
    injectWorldCohesionHook(oakSlabMat, {
      enablePom: true,
      heightMap: oakPbr.heightTex,
      pomScale: 0.005,
      pomMaxDist: 62.0,
      goboWeight: 1.0,
      bounceWeight: 0.45,
    });

    const tableSlabGeo = createSculptedChamferedOakSlabGeometry(
      tb.xMin,
      tb.xMax,
      tb.zMin,
      tb.zMax,
      0.22,
      1.05,
      slabThickness
    );
    const tableSlabMesh = new THREE.Mesh(tableSlabGeo, oakSlabMat);
    tableSlabMesh.name = "WhiteOakTableSlab";
    tableSlabMesh.position.y = tb.topY;
    tableSlabMesh.castShadow = true;
    tableSlabMesh.receiveShadow = true;
    tableSlabMesh.raycast = () => {};
    tableGroup.add(tableSlabMesh);
    tableSlabMeshRef = tableSlabMesh;

    const underSlabY = tb.topY - slabThickness;
    const floorY = -52.0;
    const legH = underSlabY - floorY;
    const apronH = 3.4;
    const apronThick = 1.35;
    const insetX = 5.8;
    const insetZ = 5.2;
    const spanX = tb.xMax - tb.xMin - insetX * 2;
    const spanZ = tb.zMax - tb.zMin - insetZ * 2;
    const midTableX = (tb.xMin + tb.xMax) * 0.5;
    const midTableZ = (tb.zMin + tb.zMax) * 0.5;

    const underframeGeos = [
      makeNonIndexedTransformedGeo(new THREE.BoxGeometry(spanX, apronH, apronThick), {
        x: midTableX,
        y: underSlabY - apronH * 0.5,
        z: tb.zMax - insetZ,
      }),
      makeNonIndexedTransformedGeo(new THREE.BoxGeometry(spanX, apronH, apronThick), {
        x: midTableX,
        y: underSlabY - apronH * 0.5,
        z: tb.zMin + insetZ,
      }),
      makeNonIndexedTransformedGeo(new THREE.BoxGeometry(apronThick, apronH, spanZ), {
        x: tb.xMax - insetX,
        y: underSlabY - apronH * 0.5,
        z: midTableZ,
      }),
      makeNonIndexedTransformedGeo(new THREE.BoxGeometry(apronThick, apronH, spanZ), {
        x: tb.xMin + insetX,
        y: underSlabY - apronH * 0.5,
        z: midTableZ,
      }),
    ];

    for (const [lx, lz] of [
      [tb.xMax - insetX, tb.zMax - insetZ],
      [tb.xMax - insetX, tb.zMin + insetZ],
      [tb.xMin + insetX, tb.zMax - insetZ],
      [tb.xMin + insetX, tb.zMin + insetZ],
    ]) {
      const legGeo = makeNonIndexedTransformedGeo(new THREE.BoxGeometry(3.8, legH, 3.8), {});
      const lUv = legGeo.attributes.uv;
      for (let k = 0; k < lUv.count; k++) {
        lUv.setXY(k, lUv.getY(k) * 0.85, lUv.getX(k) * 0.35);
      }
      legGeo.translate(lx, floorY + legH * 0.5, lz);
      underframeGeos.push(legGeo);
    }

    const underframeMat = new THREE.MeshStandardMaterial({
      name: "Mat_TableOakUnderframe",
      color: new THREE.Color(0xf0e7d8),
      map: oakPbr.albedoTex,
      normalMap: oakPbr.normalTex,
      normalScale: new THREE.Vector2(0.55, 0.55),
      roughness: 0.56,
      metalness: 0.0,
      envMapIntensity: 0.68,
    });
    injectWorldCohesionHook(underframeMat, { bounceWeight: 0.85, goboWeight: 0.5 });
    const underframeGeo = mergeGeometries(underframeGeos, false);
    ensureGeometryUv1(underframeGeo);
    const underframeMesh = new THREE.Mesh(underframeGeo, underframeMat);
    underframeMesh.name = "TableTrestleUnderframe";
    underframeMesh.castShadow = true;
    underframeMesh.receiveShadow = true;
    underframeMesh.raycast = () => {};
    tableGroup.add(underframeMesh);

    // 2. Scandinavian Architectural Kitchen Room
    const floorOakSuite = buildMatteOakFloorSuite(oakImgTex, 8);
    const plasterSuite = buildLimewashPlasterTextures(8);
    kitchenEnvRefs = buildScandinavianKitchenArchitecture({
      floorOakSuite,
      cabOakTex: oakPbr.albedoTex,
      cabOakRoughTex: oakPbr.ormTex,
      cabOakNormalTex: oakPbr.normalTex,
      plasterSuite,
      limestoneTex: limestoneImgTex,
      limestoneDetail: secondaryTex.limestone,
      tableFloorShadowTex,
      tableBounds: tb,
      sunDirection,
      envTexture,
      radialAoTex,
    });
    worldRoot.add(kitchenEnvRefs.kitchenRoot);

    // 3. Await embedded WOFF2 editorial fonts BEFORE painting 6x6 `A..F`/`1..6` rails & tabletop nameplates!
    if (typeof document !== "undefined" && document.fonts) {
      try {
        await Promise.all([
          document.fonts.load("600 50px 'EditorialSans'"),
          document.fonts.load("500 36px 'EditorialSans'"),
          document.fonts.load("700 36px 'JetBrains Mono'"),
          document.fonts.ready,
        ]);
      } catch (_) {}
    }

    // 4. Decode & Register All 3 Inline Gzipped GLB Payloads
    tel.inlineGlbPayloadMB = 0;
    const decodeOneGlb = async (mod, preferredFnName) => {
      const fn = resolveGlbDecoder(mod, preferredFnName);
      if (!fn) return null;
      const rawBuf = await Promise.resolve(fn());
      if (!rawBuf) return null;
      const byteCount = mod.GLB_META?.gzBytes || rawBuf.byteLength || 0;
      registerInlineGlbBytes(byteCount);
      if (rawBuf instanceof ArrayBuffer) return rawBuf;
      if (ArrayBuffer.isView(rawBuf)) {
        return rawBuf.buffer.slice(rawBuf.byteOffset, rawBuf.byteOffset + rawBuf.byteLength);
      }
      return null;
    };

    const [boardBuf, kitchenPropsBuf, vehiclesBuf] = await Promise.all([
      decodeOneGlb(boardTrayGlbMod, "decodeBoardTrayGlbBuffer"),
      decodeOneGlb(kitchenPropsGlbMod, "decodeKitchenPropsGlbBuffer"),
      decodeOneGlb(vehiclesGlbMod, "decodeVehiclesGlbBuffer"),
    ]);

    const gltfLoader = new GLTFLoader();
    const parseGlbAsync = (arrayBuf) =>
      new Promise((resolve, reject) => {
        if (!arrayBuf) {
          resolve(null);
          return;
        }
        gltfLoader.parse(arrayBuf, "", resolve, reject);
      });

    const [boardGltf, kitchenPropsGltf, vehiclesGltf] = await Promise.all([
      parseGlbAsync(boardBuf),
      parseGlbAsync(kitchenPropsBuf),
      parseGlbAsync(vehiclesBuf),
    ]);

    // 5. Remap Board Template to Exact 6x6 (`14.84 x 14.84` outer, `13.20 x 13.20` inner, `F3` exit) & Mount TWO Boards!
    const slateSuite = buildUpgradedBoardSlateSuite(BOARD6, maxBoardAnisotropy);
    const beechSuite = buildUpgradedBoardBeechSuite(beechImgTex, BOARD6, maxBoardAnisotropy);

    if (boardGltf && boardGltf.scene) {
      const templateBoard = boardGltf.scene;
      remapBoardTrayGlbTo6x6(templateBoard);

      // Build shared calibrated board materials once so both Human & AI boards share shader programs
      const sharedSlateMat = new THREE.MeshStandardMaterial({
        name: "Mat_BoardSlate6x6Calibrated",
        color: 0xffffff,
        map: slateSuite.map,
        normalMap: slateSuite.normalMap,
        normalScale: new THREE.Vector2(0.18, 0.18),
        roughnessMap: slateSuite.roughnessMap,
        roughness: 1.0,
        aoMap: slateSuite.aoMap,
        aoMapIntensity: 0.78,
        metalness: 0.03,
        envMap: envTexture,
        envMapIntensity: 0.30,
      });
      injectWorldCohesionHook(sharedSlateMat, { bounceWeight: 0.45, goboWeight: 0.72 });

      const sharedBeechMat = new THREE.MeshPhysicalMaterial({
        name: "Mat_BoardBeech6x6Calibrated",
        color: 0xeadbc6,
        map: beechSuite.map,
        normalMap: beechSuite.normalMap,
        normalScale: new THREE.Vector2(0.36, 0.36),
        roughnessMap: beechSuite.roughnessMap,
        roughness: 1.0,
        aoMap: beechSuite.aoMap,
        aoMapIntensity: 0.68,
        metalness: 0.0,
        clearcoat: 0.12,
        clearcoatRoughness: 0.38,
        envMap: envTexture,
        envMapIntensity: 0.32,
      });
      injectWorldCohesionHook(sharedBeechMat, { bounceWeight: 0.72, goboWeight: 0.85 });

      const sharedBoomRedMat = new THREE.MeshPhysicalMaterial({
        name: "Mat_BoomCrimsonEnamel",
        color: 0xb21a20,
        roughness: 0.22,
        metalness: 0.06,
        clearcoat: 0.84,
        clearcoatRoughness: 0.07,
        envMap: envTexture,
        envMapIntensity: 0.62,
      });
      injectWorldCohesionHook(sharedBoomRedMat, { bounceWeight: 0.55, goboWeight: 0.65 });

      const sharedBoomWhiteMat = new THREE.MeshPhysicalMaterial({
        name: "Mat_BoomIvoryEnamel",
        color: 0xf4efe4,
        roughness: 0.24,
        metalness: 0.04,
        clearcoat: 0.80,
        clearcoatRoughness: 0.08,
        envMap: envTexture,
        envMapIntensity: 0.52,
      });
      injectWorldCohesionHook(sharedBoomWhiteMat, { bounceWeight: 0.55, goboWeight: 0.65 });

      let sharedBrassMat = null;
      let sharedGateDarkMat = null;

      const boardAoSpan = BOARD6.outerHalf * 2.0 + 2.2; // 17.04u
      const sharedBoardAoGeo = new THREE.PlaneGeometry(boardAoSpan, boardAoSpan);
      const sharedBoardAoMat = new THREE.MeshBasicMaterial({
        map: boardAoTex,
        transparent: true,
        opacity: 0.92,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -1,
      });
      const sharedExitThroatGeo = new THREE.PlaneGeometry(0.98, 0.98);
      sharedExitThroatGeo.rotateX(-Math.PI * 0.5);
      const sharedBeaconCoreGeo = new THREE.SphereGeometry(0.036, 14, 10);
      const sharedRestPinGeo = new THREE.CylinderGeometry(0.024, 0.032, 0.62, 12);
      const sharedRestCapGeo = new THREE.CylinderGeometry(0.046, 0.034, 0.05, 12);

      const mountOneBoard6x6 = (roleKey, targetContainer) => {
        const bClone = templateBoard.clone(true);
        bClone.name = `BoardTray6x6_${roleKey}`;
        const gState = gateStates[roleKey];

        const roleBeaconMat = new THREE.MeshPhysicalMaterial({
          name: `Mat_GateBeacon_${roleKey}`,
          color: new THREE.Color(0xc4201a),
          emissive: new THREE.Color(0xc91e14),
          emissiveIntensity: 0.95,
          roughness: 0.05,
          metalness: 0.04,
          ior: 1.52,
          reflectivity: 0.98,
          clearcoat: 1.0,
          clearcoatRoughness: 0.02,
          transparent: true,
          opacity: 0.72,
          envMap: envTexture,
          envMapIntensity: 1.25,
        });
        gState.beaconMat = roleBeaconMat;

        const roleBeaconCoreMat = new THREE.MeshBasicMaterial({
          name: `Mat_GateBeaconCore_${roleKey}`,
          color: new THREE.Color(0xff6b4a).multiplyScalar(1.35),
          toneMapped: true,
        });
        gState.beaconCoreMat = roleBeaconCoreMat;

        bClone.traverse((child) => {
          if (child.name === "Gate_BoomPivot") {
            gState.boomPivot = child;
          }
          if (!child.isMesh) return;
          ensureGeometryUv1(child.geometry);
          child.castShadow = true;
          child.receiveShadow = true;
          child.raycast = () => {};

          const origMat = child.material;
          const mName = origMat?.name || child.name || "";

          if (/Slate/i.test(mName) || child.name === "Board_SlateDeck") {
            child.material = sharedSlateMat;
            child.castShadow = false;
          } else if (/Beech/i.test(mName) || child.name === "Board_BeechFrame") {
            child.material = sharedBeechMat;
          } else if (/Brass/i.test(mName) || child.name === "Board_BrassPins") {
            if (!sharedBrassMat) {
              const baked = prepareBakedGlbMaps(origMat, 8);
              sharedBrassMat = new THREE.MeshPhysicalMaterial({
                name: "Mat_MachinedBrassPins",
                color: 0xdcb872,
                map: null,
                normalMap: baked.normalMap || secondaryTex.brushed.normalMap,
                normalScale: new THREE.Vector2(0.24, 0.24),
                roughnessMap: baked.roughnessMap || secondaryTex.brushed.brassRough,
                roughness: 1.0,
                metalness: 0.88,
                aoMap: baked.aoMap || null,
                aoMapIntensity: baked.aoMap ? 0.80 : 0.0,
                clearcoat: 0.22,
                clearcoatRoughness: 0.16,
                envMap: envTexture,
                envMapIntensity: 1.15,
              });
              injectWorldCohesionHook(sharedBrassMat, { bounceWeight: 0.35, goboWeight: 0.55 });
            }
            child.material = sharedBrassMat;
            if (child.name === "Board_BrassPins") child.castShadow = false;
          } else if (/GateBeacon/i.test(mName) || child.name === "Gate_Beacon") {
            child.material = roleBeaconMat;
            child.castShadow = false;
          } else if (/BoomRed/i.test(mName)) {
            child.material = sharedBoomRedMat;
          } else if (/BoomWhite/i.test(mName)) {
            child.material = sharedBoomWhiteMat;
          } else {
            if (!sharedGateDarkMat) {
              const baked = prepareBakedGlbMaps(origMat, 8);
              sharedGateDarkMat = new THREE.MeshStandardMaterial({
                name: "Mat_GateAnodizedAluminum",
                color: 0x2a3038,
                map: null,
                normalMap: secondaryTex.brushed.normalMap,
                normalScale: new THREE.Vector2(0.18, 0.18),
                roughnessMap: secondaryTex.brushed.anodizedRough,
                roughness: 1.0,
                metalness: 0.78,
                aoMap: baked.aoMap || null,
                aoMapIntensity: baked.aoMap ? 0.80 : 0.0,
                envMap: envTexture,
                envMapIntensity: 0.90,
              });
              injectWorldCohesionHook(sharedGateDarkMat, { bounceWeight: 0.45, goboWeight: 0.65 });
            }
            child.material = sharedGateDarkMat;
          }
        });

        targetContainer.add(bClone);

        // Glowing inner LED/filament core centered inside the translucent Gate_Beacon dome
        const beaconCore = new THREE.Mesh(sharedBeaconCoreGeo, roleBeaconCoreMat);
        beaconCore.name = `GateBeaconCore_${roleKey}`;
        beaconCore.position.set(7.01, 1.408, -2.592);
        beaconCore.castShadow = false;
        beaconCore.raycast = () => {};
        targetContainer.add(beaconCore);

        // Tiny machined brass boom-rest pin seated on rail 4's north tip to cradle the closed boom tip
        if (sharedBrassMat) {
          const restPin = new THREE.Mesh(sharedRestPinGeo, sharedBrassMat);
          restPin.name = `GateBoomRestPin_${roleKey}`;
          restPin.position.set(7.01, 0.44 + 0.31, 0.16);
          restPin.castShadow = true;
          restPin.receiveShadow = true;
          restPin.raycast = () => {};
          targetContainer.add(restPin);

          const restCap = new THREE.Mesh(sharedRestCapGeo, sharedBrassMat);
          restCap.position.set(0, 0.32, 0);
          restCap.raycast = () => {};
          restPin.add(restCap);
        }

        // Tight dark ambient contact AO crevice beneath beechwood board perimeter on white-oak table
        const boardAoPlane = new THREE.Mesh(sharedBoardAoGeo, sharedBoardAoMat);
        boardAoPlane.name = `BoardTableContactAO_${roleKey}`;
        boardAoPlane.rotation.x = -Math.PI * 0.5;
        boardAoPlane.position.set(0, tb.topY + 0.004, 0);
        boardAoPlane.raycast = () => {};
        targetContainer.add(boardAoPlane);

        // Crisp engraved warm-brass Row-3 (`F3`, localZ = -1.10) East exit-throat readiness chevron
        const roleChevronMat = new THREE.MeshBasicMaterial({
          map: chevronTex,
          color: 0xf4dca4,
          transparent: true,
          opacity: 0.60,
          depthWrite: false,
          polygonOffset: true,
          polygonOffsetFactor: -2,
        });
        gState.throatChevronMat = roleChevronMat;

        const exitThroatMesh = new THREE.Mesh(sharedExitThroatGeo, roleChevronMat);
        exitThroatMesh.name = `ExitThroatSilkChevron_${roleKey}`;
        exitThroatMesh.position.set(
          BOARD6.innerHalf + 0.12,
          BOARD6.deckY + 0.009,
          BOARD6.cellToLocalZ(BOARD6.exitRow, 1)
        );
        exitThroatMesh.castShadow = false;
        exitThroatMesh.raycast = () => {};
        targetContainer.add(exitThroatMesh);

        return bClone;
      };

      humanBoardAssemblyRef = mountOneBoard6x6("human", humanBoardGroup);
      aiBoardAssemblyRef = mountOneBoard6x6("ai", aiBoardGroup);
    }

    // 6. Sculpted Walnut & Brushed-Brass Tabletop Plaques (`YOU` / `GEMINI HYDROGEN` on foreground, dynamic AI Opponent on background)
    humanNameplate = createTabletopNameplate({
      name: "HumanTabletopPlaque",
      initialLabel: pendingFrontLabel,
      isHuman: true,
      width: 7.4,
      depth: 1.18,
      height: 0.52,
      envTexture,
      radialAoTex,
      secondaryTex,
      maxAniso: maxBoardAnisotropy,
    });
    humanNameplate.group.position.set(0, tb.topY, BOARD6.outerHalf + 1.02); // local z = +8.44 -> worldZ = +17.64
    humanBoardGroup.add(humanNameplate.group);

    aiNameplate = createTabletopNameplate({
      name: "AiOpponentTabletopPlaque",
      initialLabel: pendingAiLabel,
      isHuman: false,
      width: 8.2,
      depth: 1.24,
      height: 0.60,
      envTexture,
      radialAoTex,
      secondaryTex,
      maxAniso: maxBoardAnisotropy,
    });
    aiNameplate.group.position.set(0, tb.topY, -(BOARD6.outerHalf + 2.22)); // local z = -9.64 -> worldZ = -18.84 (clears tall Row-1 vans in 3D!)
    aiBoardGroup.add(aiNameplate.group);

    // 7. Mount & Upgrade `kitchen_props.glb` positioned cleanly on the West (`x ~ -14.8`) white-oak flank
    if (kitchenPropsGltf && kitchenPropsGltf.scene) {
      const kpScene = kitchenPropsGltf.scene;
      const kitchenPropMatCache = new Map();

      const upgradeKitchenPropMeshes = (rootObj, allowRaycast = false) => {
        rootObj.traverse((child) => {
          if (!child.isMesh) return;
          ensureGeometryUv1(child.geometry);
          child.castShadow = true;
          child.receiveShadow = true;
          if (!allowRaycast) {
            child.raycast = () => {};
          }

          const origMat = child.material;
          const mName = origMat?.name || child.name || "";
          const cacheKey = `${origMat?.uuid || mName}`;
          if (/LatteArt/i.test(mName) || child.name === "Mug_LatteSurface") {
            child.castShadow = false;
          }
          if (kitchenPropMatCache.has(cacheKey)) {
            child.material = kitchenPropMatCache.get(cacheKey);
            return;
          }
          const baked = prepareBakedGlbMaps(origMat);

          if (/OatmealLinen/i.test(mName) || /WovenPaperCord/i.test(mName)) {
            const isCord = /PaperCord/i.test(mName);
            const fabricMat = new THREE.MeshPhysicalMaterial({
              name: mName,
              color: baked.map ? 0xffffff : isCord ? 0xded4c3 : 0xe8e0d3,
              map: baked.map || getPapercordTex(),
              normalMap: baked.normalMap || null,
              normalScale: new THREE.Vector2(isCord ? 0.92 : 0.75, isCord ? 0.92 : 0.75),
              roughness: isCord ? 0.92 : baked.roughnessMap ? 1.0 : 0.88,
              roughnessMap: isCord ? null : baked.roughnessMap || null,
              metalness: 0.0,
              aoMap: baked.aoMap || null,
              aoMapIntensity: baked.aoMap ? 0.85 : 0.0,
              sheen: isCord ? 0.30 : 0.58,
              sheenRoughness: 0.84,
              sheenColor: new THREE.Color(0xf6f0e4),
              envMap: envTexture,
              envMapIntensity: isCord ? 0.34 : 0.48,
            });
            injectWorldCohesionHook(fabricMat, { bounceWeight: 0.75, goboWeight: 0.85 });
            child.material = fabricMat;
          } else if (/Olive(?:Leaf|Stem)/i.test(mName) || /RosemaryLeaf/i.test(mName)) {
            const leafMat = new THREE.MeshStandardMaterial({
              name: mName,
              color: baked.map ? 0xffffff : 0x6f7d5c,
              map: baked.map || null,
              normalMap: null,
              roughness: 0.94,
              metalness: 0.0,
              aoMap: baked.aoMap || null,
              aoMapIntensity: baked.aoMap ? 0.72 : 0.0,
              emissive: new THREE.Color(0x3a4a24),
              emissiveIntensity: 0.08,
              side: THREE.DoubleSide,
              envMap: envTexture,
              envMapIntensity: 0.22,
            });
            injectWorldCohesionHook(leafMat, { bounceWeight: 0.75, goboWeight: 0.35 });
            child.material = leafMat;
          } else if (/PaleWhiteOak/i.test(mName)) {
            // Warm satin oiled-oak chair frame harmonizing with the upgraded tabletop (stronger grain relief)
            const chairOakMat = new THREE.MeshStandardMaterial({
              name: "Mat_ChairOiledWhiteOak",
              color: 0xe6d6be,
              map: baked.map || null,
              normalMap: baked.normalMap || null,
              normalScale: new THREE.Vector2(0.72, 0.72),
              roughness: 0.68,
              roughnessMap: null,
              metalness: 0.0,
              aoMap: baked.aoMap || null,
              aoMapIntensity: baked.aoMap ? 0.86 : 0.0,
              envMap: envTexture,
              envMapIntensity: 0.34,
            });
            injectWorldCohesionHook(chairOakMat, { bounceWeight: 0.72, goboWeight: 0.65 });
            child.material = chairOakMat;
          } else {
            const stdMat = new THREE.MeshStandardMaterial({
              name: mName,
              color: baked.map ? 0xffffff : origMat?.color || 0xdcd3c4,
              map: baked.map || null,
              normalMap: baked.normalMap || null,
              normalScale: new THREE.Vector2(0.65, 0.65),
              roughness: baked.roughnessMap ? 1.0 : origMat?.roughness ?? 0.68,
              roughnessMap: baked.roughnessMap || null,
              metalness: baked.metalnessMap ? 1.0 : origMat?.metalness ?? 0.02,
              metalnessMap: baked.metalnessMap || null,
              aoMap: baked.aoMap || null,
              aoMapIntensity: baked.aoMap ? 0.85 : 0.0,
              envMap: envTexture,
              envMapIntensity: 0.56,
            });
            injectWorldCohesionHook(stdMat, { bounceWeight: 0.75, goboWeight: 0.85 });
            child.material = stdMat;
          }
          kitchenPropMatCache.set(cacheKey, child.material);
        });
      };

      const propAoMat = new THREE.MeshBasicMaterial({
        map: radialAoTex,
        transparent: true,
        opacity: 0.56,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -1,
      });
      const staticPropAoGeos = [];

      const mugCupObj = kpScene.getObjectByName("Prop_MugCoasterCup");
      const napkinSpoonObj = kpScene.getObjectByName("Prop_NapkinSpoon");
      const mugX = Math.min(PHYSICAL_SCALE_SPEC.mugPlacement?.x ?? -14.8, -14.6);
      const mugZ = PHYSICAL_SCALE_SPEC.mugPlacement?.z ?? -2.4;
      const mugY = tb.topY;

      if (mugCupObj) {
        mugCupObj.position.set(mugX, mugY, mugZ);
        mugCupObj.rotation.set(0, 0.38, 0);
        upgradeKitchenPropMeshes(mugCupObj, false);
        propsGroup.add(mugCupObj);
        for (const candidateYaw of [0.38, -1.35, 1.85, -2.65]) {
          mugCupObj.rotation.set(0, candidateYaw, 0);
          mugCupObj.updateMatrixWorld(true);
          _tmpBox3.setFromObject(mugCupObj);
          if (
            _tmpBox3.min.x >= tb.xMin + 0.30 &&
            _tmpBox3.max.x <= -BOARD6.outerHalf - 1.2
          ) {
            break;
          }
        }
        mugGroupRef = mugCupObj;

        staticPropAoGeos.push(
          makeNonIndexedTransformedGeo(new THREE.PlaneGeometry(8.8, 8.8), {
            x: mugX,
            y: mugY + 0.004,
            z: mugZ,
            rx: -Math.PI * 0.5,
          })
        );
      }

      if (napkinSpoonObj) {
        const napX = Math.min(PHYSICAL_SCALE_SPEC.napkinPlacement?.x ?? -15.2, -14.8);
        const napZ = PHYSICAL_SCALE_SPEC.napkinPlacement?.z ?? 6.8;
        const napY = tb.topY;
        napkinSpoonObj.position.set(napX, napY, napZ);
        napkinSpoonObj.rotation.set(0, -0.06, 0);
        upgradeKitchenPropMeshes(napkinSpoonObj, false);
        propsGroup.add(napkinSpoonObj);
        napkinGroupRef = napkinSpoonObj;

        staticPropAoGeos.push(
          makeNonIndexedTransformedGeo(new THREE.PlaneGeometry(8.4, 11.0), {
            x: napX,
            y: napY + 0.004,
            z: napZ,
            rx: -Math.PI * 0.5,
            ry: -0.06,
          })
        );
      }

      if (mugCupObj || napkinSpoonObj) {
        mugCupObj?.updateMatrixWorld(true);
        napkinSpoonObj?.updateMatrixWorld(true);
        cafePropsHandle = upgradeCafeProps({
          mugGroup: mugCupObj || null,
          napkinGroup: napkinSpoonObj || null,
          steamParent: propsGroup,
          sunDir: sunDirection,
          maxAnisotropy: maxBoardAnisotropy,
          injectCohesion: injectWorldCohesionHook,
          isSoftwareWebGL: isSoftwareGl,
          envMapIntensityScale: 0.88,
          steamOpacity: 1.0,
          latteYawOffset: 0.0,
        });
        if (cafePropsHandle?.ready) {
          await cafePropsHandle.ready;
        }
        // Three.js r186 ignores material.envMapIntensity whenever material.envMap === null
        // (overwriting it with scene.environmentIntensity). Bind envTexture explicitly so
        // cafe_props_upgrade's per-material latte/bowl/linen/spoon/foot intensities apply!
        const bindExplicitEnv = (mat) => {
          if (mat && (mat.isMeshStandardMaterial || mat.isMeshPhysicalMaterial) && !mat.envMap) {
            mat.envMap = envTexture;
            mat.needsUpdate = true;
          }
        };
        if (cafePropsHandle?.refs?.materials) {
          for (const m of Object.values(cafePropsHandle.refs.materials)) bindExplicitEnv(m);
        }
        for (const grp of [mugCupObj, napkinSpoonObj]) {
          grp?.traverse((n) => {
            if (n.isMesh) {
              if (Array.isArray(n.material)) n.material.forEach(bindExplicitEnv);
              else bindExplicitEnv(n.material);
            }
          });
        }
      }

      // Windowsill Olive & Rosemary Herb Planters
      const herbObj = kpScene.getObjectByName("Prop_KitchenHerbPlanters");
      if (herbObj && kitchenEnvRefs) {
        const anchor = kitchenEnvRefs.planterAnchorWorld;
        herbObj.position.copy(anchor);
        herbObj.rotation.set(0, 0.05, 0);
        upgradeKitchenPropMeshes(herbObj, false);

        herbObj.updateMatrixWorld(true);
        const invHerbMat = new THREE.Matrix4().copy(herbObj.matrixWorld).invert();
        const herbBuckets = new Map();
        herbObj.traverse((hm) => {
          if (!hm.isMesh || !hm.geometry || !hm.material) return;
          const g = hm.geometry.index ? hm.geometry.toNonIndexed() : hm.geometry.clone();
          g.applyMatrix4(new THREE.Matrix4().multiplyMatrices(invHerbMat, hm.matrixWorld));
          for (const k of Object.keys(g.attributes)) {
            if (k !== "position" && k !== "normal" && k !== "uv") g.deleteAttribute(k);
          }
          if (!herbBuckets.has(hm.material.uuid)) {
            herbBuckets.set(hm.material.uuid, { mat: hm.material, geos: [] });
          }
          herbBuckets.get(hm.material.uuid).geos.push(g);
        });
        while (herbObj.children.length > 0) {
          herbObj.remove(herbObj.children[0]);
        }
        for (const bucket of herbBuckets.values()) {
          const merged = bucket.geos.length === 1 ? bucket.geos[0] : mergeGeometries(bucket.geos, false);
          if (!merged) continue;
          ensureGeometryUv1(merged);
          const m = new THREE.Mesh(merged, bucket.mat);
          m.castShadow = true;
          m.receiveShadow = true;
          m.raycast = () => {};
          herbObj.add(m);
        }

        worldRoot.add(herbObj);
        herbPlanterRef = herbObj;

        for (const ox of [-2.95, 2.95]) {
          staticPropAoGeos.push(
            makeNonIndexedTransformedGeo(new THREE.PlaneGeometry(5.8, 5.8), {
              x: anchor.x + ox,
              y: anchor.y + 0.015,
              z: anchor.z,
              rx: -Math.PI * 0.5,
            })
          );
        }
      }

      if (staticPropAoGeos.length > 0) {
        const mergedPropAo = new THREE.Mesh(mergeGeometries(staticPropAoGeos, false), propAoMat);
        mergedPropAo.name = "MergedStaticPropContactShadow";
        mergedPropAo.castShadow = false;
        mergedPropAo.receiveShadow = false;
        mergedPropAo.raycast = () => {};
        propsGroup.add(mergedPropAo);
      }

      // Scandinavian White-Oak & Woven Papercord Dining Chairs
      const chairObj = kpScene.getObjectByName("Chair_ScandiOak");
      if (chairObj) {
        upgradeKitchenPropMeshes(chairObj, false);
        chairObj.updateMatrixWorld(true);
        _tmpBox3.setFromObject(chairObj);
        const rawChairMaxY = Math.max(1.0, _tmpBox3.max.y - _tmpBox3.min.y);
        const basePlacements =
          Array.isArray(PHYSICAL_SCALE_SPEC.chairPlacements) && PHYSICAL_SCALE_SPEC.chairPlacements.length > 0
            ? PHYSICAL_SCALE_SPEC.chairPlacements
            : [
                { x: 25.4, z: -8.5, crestTopY: 4.15, yawRad: -1.46 },
                { x: -4.5, z: -24.5, crestTopY: 4.25, yawRad: 0.06 },
              ];

        const legCenters = [
          [tb.xMax - insetX, tb.zMax - insetZ],
          [tb.xMax - insetX, tb.zMin + insetZ],
          [tb.xMin + insetX, tb.zMax - insetZ],
          [tb.xMin + insetX, tb.zMin + insetZ],
        ];
        const vScratch = new THREE.Vector3();
        const qScratch = new THREE.Quaternion();
        const sScratch = new THREE.Vector3();
        const zRange = PHYSICAL_SCALE_SPEC.chairBacksZRangeUnits || [-34.0, -4.0];

        const measureChairUpperAndLegBounds = (px, pz, yawRad, scale) => {
          qScratch.setFromAxisAngle(new THREE.Vector3(0, 1, 0), yawRad || 0);
          sScratch.set(scale, scale, scale);
          _tmpMat4.compose(new THREE.Vector3(px, floorY, pz), qScratch, sScratch);
          let upMinX = Infinity, upMaxX = -Infinity, upMinZ = Infinity, upMaxZ = -Infinity;
          let fullMinX = Infinity, fullMaxX = -Infinity, fullMinZ = Infinity, fullMaxZ = -Infinity;
          chairObj.traverse((part) => {
            if (!part.isMesh || !part.geometry?.attributes?.position) return;
            const posAttr = part.geometry.attributes.position;
            const step = Math.max(1, Math.floor(posAttr.count / 240));
            for (let vi = 0; vi < posAttr.count; vi += step) {
              vScratch.fromBufferAttribute(posAttr, vi).applyMatrix4(part.matrix).applyMatrix4(_tmpMat4);
              if (vScratch.x < fullMinX) fullMinX = vScratch.x;
              if (vScratch.x > fullMaxX) fullMaxX = vScratch.x;
              if (vScratch.z < fullMinZ) fullMinZ = vScratch.z;
              if (vScratch.z > fullMaxZ) fullMaxZ = vScratch.z;
              if (vScratch.y >= underSlabY - apronH - 0.35) {
                if (vScratch.x < upMinX) upMinX = vScratch.x;
                if (vScratch.x > upMaxX) upMaxX = vScratch.x;
                if (vScratch.z < upMinZ) upMinZ = vScratch.z;
                if (vScratch.z > upMaxZ) upMaxZ = vScratch.z;
              }
            }
          });
          return { upMinX, upMaxX, upMinZ, upMaxZ, fullMinX, fullMaxX, fullMinZ, fullMaxZ };
        };

        const tuckedPlacements = basePlacements.map((p) => {
          const targetH = (p.crestTopY ?? 4.15) - floorY;
          const s = targetH / rawChairMaxY;
          let px = p.x;
          let pz = p.z;
          const yaw = p.yawRad || 0;
          const b = measureChairUpperAndLegBounds(px, pz, yaw, s);
          const margin = 0.85;
          if (px > tb.xMax * 0.5 && b.upMinX < tb.xMax + margin) {
            px += tb.xMax + margin - b.upMinX;
          } else if (px < tb.xMin * 0.5 && b.upMaxX > tb.xMin - margin) {
            px -= b.upMaxX - (tb.xMin - margin);
          } else if (pz < tb.zMin * 0.5 && b.upMaxZ > tb.zMin - margin) {
            pz = Math.max(zRange[0] + 0.2, pz - (b.upMaxZ - (tb.zMin - margin)));
          }
          const b2 = measureChairUpperAndLegBounds(px, pz, yaw, s);
          for (const [lx, lz] of legCenters) {
            if (
              b2.fullMaxX > lx - 2.4 &&
              b2.fullMinX < lx + 2.4 &&
              b2.fullMaxZ > lz - 2.4 &&
              b2.fullMinZ < lz + 2.4
            ) {
              if (Math.abs(px - lx) >= Math.abs(pz - lz)) {
                px += px >= lx ? lx + 2.5 - b2.fullMinX : -(b2.fullMaxX - (lx - 2.5));
              } else {
                pz += pz >= lz ? lz + 2.5 - b2.fullMinZ : -(b2.fullMaxZ - (lz - 2.5));
              }
            }
          }
          return { x: px, z: pz, crestTopY: p.crestTopY ?? 4.15, yawRad: yaw };
        });

        chairInstancesRef = [];
        chairObj.traverse((part) => {
          if (!part.isMesh) return;
          const chairInst = new THREE.InstancedMesh(part.geometry, part.material, tuckedPlacements.length);
          chairInst.name = `Instanced_${part.name}`;
          chairInst.castShadow = true;
          chairInst.receiveShadow = true;
          chairInst.raycast = () => {};
          for (let i = 0; i < tuckedPlacements.length; i++) {
            const p = tuckedPlacements[i];
            const targetH = (p.crestTopY ?? 4.15) - floorY;
            const s = targetH / rawChairMaxY;
            _tmpMat4.compose(
              new THREE.Vector3(p.x, floorY, p.z),
              new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), p.yawRad || 0),
              new THREE.Vector3(s, s, s)
            );
            chairInst.setMatrixAt(i, _tmpMat4);
          }
          chairInst.instanceMatrix.needsUpdate = true;
          chairInst.computeBoundingSphere();
          worldRoot.add(chairInst);
          chairInstancesRef.push(chairInst);
        });
      }
    }

    // 8. Extract All 10 Omni-Referenced Collector Vehicle Templates & Consolidate into Fleet-Wide `THREE.BatchedMesh` Pools
    if (vehiclesGltf && vehiclesGltf.scene) {
      vehiclesGltf.scene.updateMatrixWorld(true);
      const sharedBatchGroups = new Map();
      const paintBatchGroups = new Map();

      const stageSharedPart = (mat, castShadow, isWheel, rawMergedGeo, targetBindingArray) => {
        const normGeo = normalizeBatchGeometry(rawMergedGeo, Boolean(mat.vertexColors));
        if (!normGeo) return;
        const bKey = `${mat.uuid}__cs_${castShadow ? 1 : 0}`;
        let grp = sharedBatchGroups.get(bKey);
        if (!grp) {
          grp = {
            mat,
            castShadow: Boolean(castShadow),
            hasWheelParts: false,
            totalVertices: 0,
            items: [],
          };
          sharedBatchGroups.set(bKey, grp);
        }
        if (isWheel) grp.hasWheelParts = true;
        grp.totalVertices += normGeo.attributes.position.count;
        grp.items.push({ targetBindingArray, geom: normGeo });
      };

      for (const classKey of Object.keys(VEHICLE_CLASSES)) {
        const vSpec = VEHICLE_CLASSES[classKey];
        const glbNode =
          vehiclesGltf.scene.getObjectByName(vSpec.glbRootName) ||
          vehiclesGltf.scene.getObjectByName(`Vehicle_${classKey}`);
        if (!glbNode) continue;

        glbNode.updateMatrixWorld(true);
        const invRootMat = new THREE.Matrix4().copy(glbNode.matrixWorld).invert();

        let chassisNode = null;
        const wheelNodes = { FL: null, FR: null, RL: null, RR: null };
        glbNode.traverse((n) => {
          const nm = n.name || "";
          if (!chassisNode && !n.isMesh && /^Chassis(?:[._]\d+)?$/.test(nm)) {
            chassisNode = n;
          }
          const wm = nm.match(/^Wheel_(FL|FR|RL|RR)(?:[._]\d+)?$/);
          if (wm && !wheelNodes[wm[1]]) {
            wheelNodes[wm[1]] = n;
          }
        });

        const invChassisMat = chassisNode
          ? new THREE.Matrix4().copy(chassisNode.matrixWorld).invert()
          : invRootMat;

        const bodyPaintGeos = [];
        let bodyPaintOrigMat = null;
        const sharedChassisBuckets = new Map();
        const sharedBodyRigBuckets = new Map();

        const wheelSubtreeSet = new Set();
        for (const wn of Object.values(wheelNodes)) {
          if (wn) wn.traverse((c) => wheelSubtreeSet.add(c));
        }

        let boxTruckDarkTrimOrigMat = null;
        const boxTruckDarkTrimRaws = [];

        glbNode.traverse((mesh) => {
          if (!mesh.isMesh || wheelSubtreeSet.has(mesh)) return;
          const relMat = new THREE.Matrix4().multiplyMatrices(invChassisMat, mesh.matrixWorld);
          const mName = mesh.material?.name || "";

          if (/BodyPaint/i.test(mName)) {
            if (!bodyPaintOrigMat) bodyPaintOrigMat = mesh.material;
            const gRaw = mesh.geometry.index ? mesh.geometry.toNonIndexed() : mesh.geometry.clone();
            gRaw.applyMatrix4(relMat);
            const gNorm = normalizeBatchGeometry(gRaw, false);
            if (gNorm) bodyPaintGeos.push(gNorm);
          } else {
            // Vehicle_box_truck's GLB Mat_Glass & cab bezel trim have an inverted rake angle buried
            // behind the solid cab wall; drop inverted glass and defer bezel stripping until cab bounds exist.
            if (classKey === "box_truck" && /Glass/i.test(mName)) {
              return;
            }
            if (classKey === "box_truck" && /^Mat_DarkTrim/i.test(mName)) {
              if (!boxTruckDarkTrimOrigMat) boxTruckDarkTrimOrigMat = mesh.material;
              const gRaw = mesh.geometry.index ? mesh.geometry.toNonIndexed() : mesh.geometry.clone();
              gRaw.applyMatrix4(relMat);
              boxTruckDarkTrimRaws.push(gRaw);
              return;
            }
            const upMat = upgradeSharedVehicleMaterial(mesh.material, { classKey });
            const gRaw = mesh.geometry.index ? mesh.geometry.toNonIndexed() : mesh.geometry.clone();
            gRaw.applyMatrix4(relMat);
            if (classKey === "box_truck" && /CreamRoof/i.test(mName)) {
              applyBoxProjectedCargoUVs(gRaw);
            }
            const gNorm = normalizeBatchGeometry(
              gRaw,
              Boolean(upMat.vertexColors),
              resolveBatchedTrimHex(mName, mesh.material)
            );
            if (!gNorm) return;
            const castShadow = /CreamRoof|Cargo|BoxBody|Canopy/i.test(mName);
            const bKey = `${upMat.uuid}__cs_${castShadow ? 1 : 0}`;
            if (!sharedChassisBuckets.has(bKey)) {
              sharedChassisBuckets.set(bKey, {
                mat: upMat,
                castShadow,
                geos: [],
              });
            }
            sharedChassisBuckets.get(bKey).geos.push(gNorm);
          }
        });

        let mergedBodyPaintGeo = null;
        if (bodyPaintGeos.length === 1) {
          mergedBodyPaintGeo = bodyPaintGeos[0];
        } else if (bodyPaintGeos.length > 1) {
          mergedBodyPaintGeo = normalizeBatchGeometry(mergeGeometries(bodyPaintGeos, false), false);
        }

        if (classKey === "box_truck") {
          mergedBodyPaintGeo?.computeBoundingBox();
          const cbb = mergedBodyPaintGeo?.boundingBox;
          const yCut = cbb ? cbb.max.y - 0.80 : 1.05;
          const zCut = cbb ? cbb.max.z - 2.32 : 0.72;
          const darkMat = upgradeSharedVehicleMaterial(
            boxTruckDarkTrimOrigMat || { name: "Mat_DarkTrim" },
            { classKey }
          );
          const pushChassisBucket = (mat, geo) => {
            if (!mat || !geo) return;
            const gNorm = normalizeBatchGeometry(geo, Boolean(mat.vertexColors), 0x1e2126);
            if (!gNorm) return;
            const bKey = `${mat.uuid}__cs_0`;
            if (!sharedChassisBuckets.has(bKey)) {
              sharedChassisBuckets.set(bKey, { mat, castShadow: false, geos: [] });
            }
            sharedChassisBuckets.get(bKey).geos.push(gNorm);
          };
          for (const rawDt of boxTruckDarkTrimRaws) {
            pushChassisBucket(darkMat, stripBoxTruckInvertedBezelTris(rawDt, yCut, zCut));
          }
          const winGeos = buildBoxTruckWindowGeometries(mergedBodyPaintGeo);
          if (winGeos) {
            pushChassisBucket(darkMat, winGeos.backingGeo);
            pushChassisBucket(darkMat, winGeos.bezelGeo);
            pushChassisBucket(sharedGlassMat, winGeos.glassGeo);
          }
        }

        const chassisBindings = [];
        for (const bucket of sharedChassisBuckets.values()) {
          const merged = bucket.geos.length === 1 ? bucket.geos[0] : mergeGeometries(bucket.geos, false);
          if (merged) {
            stageSharedPart(bucket.mat, bucket.castShadow, false, merged, chassisBindings);
          }
        }

        const orderedKeys = ["FL", "FR", "RL", "RR"];
        const wheelRestSpecs = [];
        for (let wIdx = 0; wIdx < 4; wIdx++) {
          const wn = wheelNodes[orderedKeys[wIdx]];
          if (!wn) continue;
          const relWheelToRoot = new THREE.Matrix4().multiplyMatrices(invRootMat, wn.matrixWorld);
          const wPos = new THREE.Vector3();
          const wQuat = new THREE.Quaternion();
          const wScale = new THREE.Vector3();
          relWheelToRoot.decompose(wPos, wQuat, wScale);
          const cornerBindings = [];
          wheelRestSpecs.push({
            name: `Wheel_${orderedKeys[wIdx]}`,
            pos: wPos,
            quat: wQuat,
            scale: wScale,
            bindings: cornerBindings,
          });

          const invWheelMat = new THREE.Matrix4().copy(wn.matrixWorld).invert();
          const wheelCornerBuckets = new Map();

          wn.traverse((wMesh) => {
            if (!wMesh.isMesh) return;
            const mName = wMesh.material?.name || "";
            const isCaliper = /BrakeCaliper/i.test(mName);
            const upMat = upgradeSharedVehicleMaterial(wMesh.material, { isWheelPart: !isCaliper });

            if (isCaliper) {
              const gRaw = wMesh.geometry.index ? wMesh.geometry.toNonIndexed() : wMesh.geometry.clone();
              const relToRoot = new THREE.Matrix4().multiplyMatrices(invRootMat, wMesh.matrixWorld);
              gRaw.applyMatrix4(relToRoot);
              const gNorm = normalizeBatchGeometry(
                gRaw,
                Boolean(upMat.vertexColors),
                resolveBatchedTrimHex(mName, wMesh.material)
              );
              if (!gNorm) return;
              if (!sharedBodyRigBuckets.has(upMat.uuid)) {
                sharedBodyRigBuckets.set(upMat.uuid, { mat: upMat, geos: [] });
              }
              sharedBodyRigBuckets.get(upMat.uuid).geos.push(gNorm);
            } else {
              const gRaw = wMesh.geometry.index ? wMesh.geometry.toNonIndexed() : wMesh.geometry.clone();
              const relToPivot = new THREE.Matrix4().multiplyMatrices(invWheelMat, wMesh.matrixWorld);
              gRaw.applyMatrix4(relToPivot);
              const gNorm = normalizeBatchGeometry(
                gRaw,
                Boolean(upMat.vertexColors),
                resolveBatchedTrimHex(mName, wMesh.material)
              );
              if (!gNorm) return;
              const castShadow = /Tire/i.test(mName);
              const bKey = `${upMat.uuid}__cs_${castShadow ? 1 : 0}`;
              if (!wheelCornerBuckets.has(bKey)) {
                wheelCornerBuckets.set(bKey, {
                  mat: upMat,
                  castShadow,
                  geos: [],
                });
              }
              wheelCornerBuckets.get(bKey).geos.push(gNorm);
            }
          });

          for (const bucket of wheelCornerBuckets.values()) {
            const merged = bucket.geos.length === 1 ? bucket.geos[0] : mergeGeometries(bucket.geos, false);
            if (merged) {
              stageSharedPart(bucket.mat, bucket.castShadow, true, merged, cornerBindings);
            }
          }
        }

        const bodyRigBindings = [];
        for (const bucket of sharedBodyRigBuckets.values()) {
          const merged = bucket.geos.length === 1 ? bucket.geos[0] : mergeGeometries(bucket.geos, false);
          if (merged) {
            stageSharedPart(bucket.mat, false, false, merged, bodyRigBindings);
          }
        }

        const chassisRelPos = new THREE.Vector3();
        if (chassisNode) {
          new THREE.Matrix4().multiplyMatrices(invRootMat, chassisNode.matrixWorld).decompose(
            chassisRelPos,
            new THREE.Quaternion(),
            new THREE.Vector3()
          );
        }

        const tmplRecord = {
          classKey,
          spec: vSpec,
          chassisBasePos: chassisRelPos,
          mergedBodyPaintGeo,
          bodyPaintOrigMat,
          bodyPaintBindings: new Map(),
          chassisBindings,
          bodyRigBindings,
          wheelRestSpecs,
        };
        vehicleTemplates.set(classKey, tmplRecord);

        if (mergedBodyPaintGeo) {
          const paintSig = "fleet";
          let pGrp = paintBatchGroups.get(paintSig);
          if (!pGrp) {
            pGrp = { sampleOrigMat: bodyPaintOrigMat, totalVertices: 0, items: [] };
            paintBatchGroups.set(paintSig, pGrp);
          } else if (!pGrp.sampleOrigMat && bodyPaintOrigMat) {
            pGrp.sampleOrigMat = bodyPaintOrigMat;
          }
          pGrp.totalVertices += mergedBodyPaintGeo.attributes.position.count;
          pGrp.items.push({ tmpl: tmplRecord, geom: mergedBodyPaintGeo });
        }
      }

      for (const grp of sharedBatchGroups.values()) {
        const maxInstances = grp.hasWheelParts ? MAX_TOTAL_VEHICLES * 5 : MAX_TOTAL_VEHICLES * 2;
        const batchEntry = createConfiguredBatchedMesh({
          name: `Batch_Fleet_${grp.mat.name || "Shared"}_${grp.castShadow ? "Shadow" : "NoShadow"}`,
          mat: grp.mat,
          maxInstances,
          totalVertices: grp.totalVertices,
          castShadow: grp.castShadow,
          initColorTex: false,
        });
        for (const item of grp.items) {
          const geomId = batchEntry.mesh.addGeometry(item.geom);
          item.targetBindingArray.push({ batchEntry, geomId });
        }
      }

      for (const [paintSig, pGrp] of paintBatchGroups.entries()) {
        for (const tierKey of PAINT_FINISH_TIERS) {
          const tierMat = buildCalibratedTierPaintMaterial(tierKey, pGrp.sampleOrigMat);
          const batchEntry = createConfiguredBatchedMesh({
            name: `Batch_BodyPaint_${tierKey}_${paintSig.slice(0, 12)}`,
            mat: tierMat,
            maxInstances: MAX_TOTAL_VEHICLES * 2,
            totalVertices: pGrp.totalVertices,
            castShadow: true,
            initColorTex: true,
          });
          let firstGeomId = -1;
          for (const item of pGrp.items) {
            const geomId = batchEntry.mesh.addGeometry(item.geom);
            if (firstGeomId < 0) firstGeomId = geomId;
            item.tmpl.bodyPaintBindings.set(tierKey, { batchEntry, geomId });
          }
          if (firstGeomId >= 0) {
            const bootId = batchEntry.mesh.addInstance(firstGeomId);
            batchEntry.mesh.setColorAt(bootId, _batchBootstrapWhite);
            batchEntry.mesh.deleteInstance(bootId);
            batchEntry.colorBootstrapped = true;
          }
        }
      }
    }

    scene.updateMatrixWorld(true);
    camera.updateMatrixWorld(true);
    staticSun.shadow.autoUpdate = false;
    tel.staticShadowAutoUpdate = false;
    invalidateShadows();

    if (typeof window !== "undefined") {
      window.__sceneMetrics = getScaleDiagnostics();
      window.__getShadowDiagnostics = getVehicleShadowDiagnostics;
      window.getShadowDiagnostics = getVehicleShadowDiagnostics;
    }
  })();

  /**
   * Instantiates a collector 1:64 die-cast vehicle across all 10 `VEHICLE_CLASSES` on either
   * the `"human"` foreground board (`z = +9.2`) or `"ai"` background board (`z = -9.2`).
   *
   * Supports BOTH call forms seamlessly:
   *  1) `createVehicleInstance(vehicleClass, finishKey, { isTarget = false, carId = null, boardRole = "human", ... })`
   *  2) `createVehicleInstance({ id, carId, vehicleClass, finishKey, isTarget, boardRole = "human", ... })`
   */
  function createVehicleInstance(arg1, arg2, arg3) {
    let opts;
    if (arg1 && typeof arg1 === "object") {
      opts = arg1;
    } else {
      opts = {
        ...(arg3 && typeof arg3 === "object" ? arg3 : {}),
        vehicleClass: arg1,
        finishKey: arg2,
      };
    }

    const resolvedId = opts.carId ?? opts.id ?? null;
    const resolvedRole = opts.boardRole === "ai" ? "ai" : "human";
    const isTarget = Boolean(opts.isTarget);
    const length = Number(opts.length) || 2;
    const orientation = opts.orientation || "h";
    const finishKey = opts.finishKey || "glacier_silver";
    const rawClass = opts.vehicleClass || "sedan";

    const safeClass = VEHICLE_CLASSES[rawClass]
      ? rawClass
      : length >= 3
      ? "van"
      : isTarget
      ? "gt_coupe"
      : "sedan";
    const vSpec = VEHICLE_CLASSES[safeClass];
    const tmpl =
      vehicleTemplates.get(safeClass) ||
      vehicleTemplates.get(length >= 3 ? "van" : isTarget ? "gt_coupe" : "sedan");
    const isHoriz = String(orientation).toLowerCase().startsWith("h");
    const boardOff = BOARD_OFFSETS[resolvedRole] || BOARD_OFFSETS.human;

    const root = new THREE.Group();
    root.name = `VehicleRoot_${resolvedRole}_${resolvedId || safeClass}`;
    root.position.set(boardOff.x, 0, boardOff.z);
    root.rotation.y = isHoriz ? Math.PI * 0.5 : 0.0;
    root.userData = {
      carId: resolvedId,
      id: resolvedId,
      boardRole: resolvedRole,
    };
    vehicleLayer.add(root);

    const contactShadow = new THREE.Object3D();
    contactShadow.name = "ContactShadowPlane";
    contactShadow.position.y = 0.003;
    contactShadow.scale.set(vSpec.widthMeters * 1.18, 1.0, vSpec.lengthMeters * 1.12);
    root.add(contactShadow);

    const bodyRig = new THREE.Group();
    bodyRig.name = "BodyRig";
    bodyRig.userData = { carId: resolvedId, id: resolvedId, boardRole: resolvedRole };
    root.add(bodyRig);

    const haloMat = new THREE.MeshBasicMaterial({
      map: vehicleHaloTex,
      color: isTarget ? 0xe8c488 : 0xf2ead9,
      transparent: true,
      opacity: 0.0,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -2,
    });
    const haloMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(vSpec.widthMeters * 1.24, vSpec.lengthMeters * 1.16),
      haloMat
    );
    haloMesh.name = "SelectionHaloShadowDecal";
    haloMesh.rotation.x = -Math.PI * 0.5;
    haloMesh.position.y = 0.010;
    haloMesh.visible = false;
    haloMesh.raycast = () => {};
    bodyRig.add(haloMesh);

    const hitProxyMat = new THREE.MeshBasicMaterial({ visible: false });
    const hitProxy = new THREE.Mesh(
      new THREE.BoxGeometry(vSpec.widthMeters * 1.04, vSpec.heightMeters * 1.08, vSpec.lengthMeters * 1.02),
      hitProxyMat
    );
    hitProxy.name = "VehicleHitProxy";
    hitProxy.position.y = vSpec.heightMeters * 0.54;
    hitProxy.userData = { carId: resolvedId, id: resolvedId, boardRole: resolvedRole };
    if (resolvedRole !== "human") {
      // Prevent accidental raycast hits on AI opponent cars even if a caller doesn't filter userData.boardRole!
      hitProxy.raycast = () => {};
    }
    bodyRig.add(hitProxy);

    const chassis = new THREE.Group();
    chassis.name = "Chassis";
    chassis.userData = { carId: resolvedId, id: resolvedId, boardRole: resolvedRole };
    if (tmpl) {
      chassis.position.copy(tmpl.chassisBasePos);
    }
    bodyRig.add(chassis);

    const chassisLift = new THREE.Group();
    chassisLift.name = "ChassisHoverLift";
    chassisLift.userData = { carId: resolvedId, id: resolvedId, boardRole: resolvedRole };
    chassis.add(chassisLift);

    const brakeSpillMat = new THREE.MeshBasicMaterial({
      map: brakeSpillTex,
      transparent: true,
      opacity: 0.0,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const brakeSpillMesh = new THREE.Mesh(new THREE.PlaneGeometry(1.45, 1.15), brakeSpillMat);
    brakeSpillMesh.name = "RearBrakeShadowSpill";
    brakeSpillMesh.rotation.x = -Math.PI * 0.5;
    brakeSpillMesh.position.set(0, 0.012, -vSpec.lengthMeters * 0.54);
    brakeSpillMesh.visible = false;
    brakeSpillMesh.raycast = () => {};
    bodyRig.add(brakeSpillMesh);

    const wheels = [];
    const perCarDisposables = [
      haloMat,
      hitProxyMat,
      hitProxy.geometry,
      haloMesh.geometry,
      brakeSpillMat,
      brakeSpillMesh.geometry,
    ];

    const resolvedPaintKey = isTarget ? "rosso_corsa" : finishKey || "glacier_silver";
    const resolvedPaintHex =
      resolvedPaintKey === "rosso_corsa"
        ? "#b22028"
        : (CURATED_FINISHES[resolvedPaintKey] || CURATED_FINISHES.glacier_silver).hex;
    const paintColor = new THREE.Color(resolvedPaintHex);
    const paintTier = resolvePaintFinishTier(resolvedPaintKey, isTarget);

    let paintHandle = null;
    const chassisHandles = [];
    const bodyRigHandles = [];
    const wheelHandles = [];

    const allocSlot = (binding) => {
      if (!binding || !binding.batchEntry) return null;
      const bm = binding.batchEntry.mesh;
      if (bm.instanceCount >= bm.maxInstanceCount) return null;
      const instanceId = bm.addInstance(binding.geomId);
      bm.visible = true;
      return { mesh: bm, instanceId };
    };

    if (tmpl && (tmpl.mergedBodyPaintGeo || tmpl.chassisBindings.length > 0)) {
      const paintBinding = tmpl.bodyPaintBindings.get(paintTier);
      if (paintBinding) {
        paintHandle = allocSlot(paintBinding);
        if (paintHandle) {
          paintHandle.mesh.setColorAt(paintHandle.instanceId, paintColor);
        }
      }

      for (let i = 0; i < tmpl.chassisBindings.length; i++) {
        const h = allocSlot(tmpl.chassisBindings[i]);
        if (h) chassisHandles.push(h);
      }

      for (let i = 0; i < tmpl.bodyRigBindings.length; i++) {
        const h = allocSlot(tmpl.bodyRigBindings[i]);
        if (h) bodyRigHandles.push(h);
      }

      for (let wIdx = 0; wIdx < tmpl.wheelRestSpecs.length; wIdx++) {
        const ws = tmpl.wheelRestSpecs[wIdx];
        const wPivot = new THREE.Group();
        wPivot.name = ws.name;
        wPivot.position.copy(ws.pos);
        wPivot.quaternion.copy(ws.quat);
        wPivot.scale.copy(ws.scale);
        bodyRig.add(wPivot);
        wheels.push(wPivot);

        for (let bIdx = 0; bIdx < ws.bindings.length; bIdx++) {
          const h = allocSlot(ws.bindings[bIdx]);
          if (h) {
            wheelHandles.push({ mesh: h.mesh, instanceId: h.instanceId, wheelPivot: wPivot });
          }
        }
      }
    } else {
      const fallbackPaint = getCollectorBodyPaintMaterial(finishKey, isTarget, null);
      const fb = buildProceduralFallbackVehicle(
        safeClass,
        fallbackPaint,
        sharedGlassMat,
        upgradeSharedVehicleMaterial({ name: "Mat_Tire" }),
        sharedTaillightMat
      );
      while (fb.chassis.children.length > 0) {
        const c = fb.chassis.children[0];
        c.userData = { carId: resolvedId, id: resolvedId, boardRole: resolvedRole };
        chassisLift.add(c);
      }
      for (const w of fb.wheels) {
        bodyRig.add(w);
        wheels.push(w);
      }
    }

    const instRecord = {
      id: resolvedId,
      carId: resolvedId,
      boardRole: resolvedRole,
      classKey: safeClass,
      paintColor,
      paintHandle,
      chassisHandles,
      bodyRigHandles,
      wheelHandles,
      isTarget: Boolean(isTarget),
      root,
      bodyRig,
      chassis,
      chassisLift,
      wheels,
      contactShadow,
      haloMesh,
      haloMat,
      brakeSpillMesh,
      brakeSpillMat,
      highlightMode: "none",
      _hoverLiftY: 0.0,
      _hoverLiftTarget: 0.0,
      _targetHaloOpacity: 0.0,
      _lastShadowX: Infinity,
      _lastShadowY: Infinity,
      _lastShadowZ: Infinity,
      _lastShadowPitch: Infinity,
      _lastShadowRoll: Infinity,
      _lastChassisY: Infinity,
      _lastChassisPitch: Infinity,
    };

    activeVehicles.add(instRecord);
    spawnShadowFrames = Math.max(spawnShadowFrames, 4);
    invalidateShadows();

    const evalSurfY =
      typeof BOARD_PHYSICS?.evalExitSurfaceY === "function"
        ? BOARD_PHYSICS.evalExitSurfaceY
        : BOARD6.evalExitSurfaceY;

    const setTerrainPose = (pose = {}) => {
      if (typeof pose.x === "number") root.position.x = pose.x;
      if (typeof pose.y === "number") root.position.y = pose.y;
      else if (typeof pose.rootY === "number") root.position.y = pose.rootY;
      if (typeof pose.z === "number") root.position.z = pose.z;
      if (typeof pose.yawRad === "number") root.rotation.y = pose.yawRad;
      bodyRig.rotation.x = pose.pitchRad || 0.0;
      if (typeof pose.wheelSpinRad === "number") {
        for (let i = 0; i < wheels.length; i++) {
          wheels[i].rotation.x = pose.wheelSpinRad;
        }
      }
      const surfY = evalSurfY(root.position.x);
      contactShadow.position.y = surfY - root.position.y + 0.003;
    };

    const setChassisRoll = (rollRad = 0) => {
      chassis.rotation.z = rollRad || 0.0;
    };

    const setBrakeLight = (intensity = 0.15) => {
      const clamped = Math.max(0.08, Math.min(1.5, Number(intensity) || 0.15));
      const spillOp = Math.max(0.0, (clamped - 0.18) * 0.34);
      brakeSpillMat.opacity = spillOp;
      brakeSpillMesh.visible = spillOp > 0.005;
    };

    const setHighlight = (mode = "none") => {
      instRecord.highlightMode = mode || "none";
      if (mode === "dragging" || mode === "selected") {
        instRecord._hoverLiftTarget = 0.034;
        instRecord._targetHaloOpacity = 0.62;
      } else if (mode === "hover") {
        instRecord._hoverLiftTarget = 0.028;
        instRecord._targetHaloOpacity = 0.44;
      } else if (mode === "target_ready" || mode === "hint") {
        instRecord._hoverLiftTarget = 0.016;
        instRecord._targetHaloOpacity = 0.38;
      } else {
        instRecord._hoverLiftTarget = 0.0;
        instRecord._targetHaloOpacity = 0.0;
      }
    };

    let isDisposed = false;
    const dispose = () => {
      if (isDisposed) return;
      isDisposed = true;
      activeVehicles.delete(instRecord);

      if (paintHandle) {
        paintHandle.mesh.deleteInstance(paintHandle.instanceId);
        paintHandle = null;
      }
      for (let i = 0; i < chassisHandles.length; i++) {
        chassisHandles[i].mesh.deleteInstance(chassisHandles[i].instanceId);
      }
      chassisHandles.length = 0;
      for (let i = 0; i < bodyRigHandles.length; i++) {
        bodyRigHandles[i].mesh.deleteInstance(bodyRigHandles[i].instanceId);
      }
      bodyRigHandles.length = 0;
      for (let i = 0; i < wheelHandles.length; i++) {
        wheelHandles[i].mesh.deleteInstance(wheelHandles[i].instanceId);
      }
      wheelHandles.length = 0;

      for (let pIdx = 0; pIdx < vehicleInstancedPools.length; pIdx++) {
        const bm = vehicleInstancedPools[pIdx].mesh;
        bm.visible = bm.instanceCount > 0;
      }

      if (root.parent) root.parent.remove(root);
      for (const d of perCarDisposables) {
        d?.dispose?.();
      }
      invalidateShadows();
    };

    return {
      id: resolvedId,
      carId: resolvedId,
      boardRole: resolvedRole,
      boardOffset: boardOff,
      root,
      bodyRig,
      chassis,
      wheels,
      wheelRadius: vSpec.wheelRadius,
      setTerrainPose,
      setChassisRoll,
      setBrakeLight,
      setHighlight,
      dispose,
    };
  }

  /**
   * Synchronizes all fleet-wide `THREE.BatchedMesh` instance matrices & per-board visibility
   * (`onlyBoardRole = "ai"` hides `"human"` cars cleanly inside `BatchedMesh` during `captureAiBoardPng`!).
   */
  function syncVehicleInstancedPools(onlyBoardRole = null) {
    const evalSurfY =
      typeof BOARD_PHYSICS?.evalExitSurfaceY === "function"
        ? BOARD_PHYSICS.evalExitSurfaceY
        : BOARD6.evalExitSurfaceY;

    let csIdx = 0;
    for (const inst of activeVehicles) {
      const isVis =
        inst.root.visible !== false && (!onlyBoardRole || inst.boardRole === onlyBoardRole);

      if (isVis) {
        const surfY = evalSurfY(inst.root.position.x);
        inst.contactShadow.position.y = surfY - inst.root.position.y + 0.003;
        inst.contactShadow.updateMatrixWorld(false);
        if (csIdx < MAX_TOTAL_VEHICLES) {
          contactShadowInstMesh.setMatrixAt(csIdx, inst.contactShadow.matrixWorld);
          csIdx += 1;
        }
      }

      const liftMat = inst.chassisLift.matrixWorld;
      if (inst.paintHandle) {
        if (typeof inst.paintHandle.mesh.setVisibleAt === "function") {
          inst.paintHandle.mesh.setVisibleAt(inst.paintHandle.instanceId, isVis);
        }
        if (isVis) {
          inst.paintHandle.mesh.setMatrixAt(inst.paintHandle.instanceId, liftMat);
        }
      }

      const cHandles = inst.chassisHandles;
      for (let i = 0; i < cHandles.length; i++) {
        if (typeof cHandles[i].mesh.setVisibleAt === "function") {
          cHandles[i].mesh.setVisibleAt(cHandles[i].instanceId, isVis);
        }
        if (isVis) {
          cHandles[i].mesh.setMatrixAt(cHandles[i].instanceId, liftMat);
        }
      }

      const rHandles = inst.bodyRigHandles;
      const rigMat = inst.bodyRig.matrixWorld;
      for (let i = 0; i < rHandles.length; i++) {
        if (typeof rHandles[i].mesh.setVisibleAt === "function") {
          rHandles[i].mesh.setVisibleAt(rHandles[i].instanceId, isVis);
        }
        if (isVis) {
          rHandles[i].mesh.setMatrixAt(rHandles[i].instanceId, rigMat);
        }
      }

      const wHandles = inst.wheelHandles;
      for (let i = 0; i < wHandles.length; i++) {
        const wh = wHandles[i];
        if (typeof wh.mesh.setVisibleAt === "function") {
          wh.mesh.setVisibleAt(wh.instanceId, isVis);
        }
        if (isVis) {
          wh.mesh.setMatrixAt(wh.instanceId, wh.wheelPivot.matrixWorld);
        }
      }
    }

    contactShadowInstMesh.count = csIdx;
    contactShadowInstMesh.visible = csIdx > 0;
    if (csIdx > 0) {
      contactShadowInstMesh.instanceMatrix.needsUpdate = true;
    }

    for (let pIdx = 0; pIdx < vehicleInstancedPools.length; pIdx++) {
      const bm = vehicleInstancedPools[pIdx].mesh;
      bm.visible = bm.instanceCount > 0;
    }
  }

  /**
   * Marks `heroSun` (`4096x4096`) dirty whenever any vehicle or either board's exit gate moves.
   */
  function syncHeroShadowDirtyState() {
    let dirty = false;
    if (spawnShadowFrames > 0) {
      spawnShadowFrames -= 1;
      dirty = true;
    }

    let maxRolloutX = BOARD6.innerHalf;
    for (const inst of activeVehicles) {
      const p = inst.root.position;
      if (p.x > maxRolloutX) {
        maxRolloutX = p.x;
      }
      const pitch = inst.bodyRig.rotation.x;
      const roll = inst.chassis.rotation.z;
      const cy = inst.chassis.position.y + inst.chassisLift.position.y;
      const cp = inst.chassis.rotation.x;

      if (
        !Number.isFinite(inst._lastShadowX) ||
        Math.abs(p.x - inst._lastShadowX) > 2e-4 ||
        Math.abs(p.y - inst._lastShadowY) > 2e-4 ||
        Math.abs(p.z - inst._lastShadowZ) > 2e-4 ||
        Math.abs(pitch - inst._lastShadowPitch) > 3e-4 ||
        Math.abs(roll - inst._lastShadowRoll) > 3e-4 ||
        Math.abs(cy - inst._lastChassisY) > 2e-4 ||
        Math.abs(cp - inst._lastChassisPitch) > 3e-4
      ) {
        inst._lastShadowX = p.x;
        inst._lastShadowY = p.y;
        inst._lastShadowZ = p.z;
        inst._lastShadowPitch = pitch;
        inst._lastShadowRoll = roll;
        inst._lastChassisY = cy;
        inst._lastChassisPitch = cp;
        dirty = true;
      }
    }

    const desiredTargetX = Math.max(
      0.5,
      Math.min(2.6, 0.5 + Math.max(0.0, maxRolloutX - BOARD6.innerHalf) * 0.24)
    );
    if (Math.abs(desiredTargetX - lastHeroTargetX) > 1e-4) {
      lastHeroTargetX = desiredTargetX;
      heroSun.target.position.set(lastHeroTargetX, 0.0, 0.0);
      heroSun.target.updateMatrixWorld(true);
      heroSun.position.copy(heroSun.target.position).addScaledVector(sunDirection, 68.0);
      dirty = true;
    }

    for (let rIdx = 0; rIdx < BOARD_ROLES.length; rIdx++) {
      const gs = gateStates[BOARD_ROLES[rIdx]];
      if (gs.boomPivot) {
        const gAng = gs.boomPivot.rotation.x;
        if (!Number.isFinite(gs.lastShadowAngle) || Math.abs(gAng - gs.lastShadowAngle) > 1e-5) {
          gs.lastShadowAngle = gAng;
          dirty = true;
        }
      }
    }

    if (dirty) {
      invalidateShadows();
    }
  }

  /**
   * Sets the East Exit Gate state (`isOpen`) independently for `"human"`, `"ai"`, or `"both"`.
   * Accepts `(isOpen, boardRole = "human", { immediate = false })` OR `({ isOpen, boardRole, immediate })`.
   */
  function setExitGateState(arg1, arg2, arg3) {
    let isOpen = false;
    let boardRole = "human";
    let immediate = false;

    if (arg1 && typeof arg1 === "object") {
      isOpen = Boolean(arg1.isOpen);
      boardRole = arg1.boardRole || "human";
      immediate = Boolean(arg1.immediate);
    } else {
      isOpen = Boolean(arg1);
      if (typeof arg2 === "string") {
        boardRole = arg2;
        immediate = Boolean(arg3 && typeof arg3 === "object" ? arg3.immediate : arg3);
      } else if (arg2 && typeof arg2 === "object") {
        boardRole = arg2.boardRole || "human";
        immediate = Boolean(arg2.immediate);
      }
    }

    const rolesToUpdate =
      boardRole === "both" ? ["human", "ai"] : [boardRole === "ai" ? "ai" : "human"];

    for (const rk of rolesToUpdate) {
      const gs = gateStates[rk];
      gs.isOpen = isOpen;
      const targetAng = isOpen ? 1.42 : 0.0;
      if (immediate) {
        gs.angle = targetAng;
        gs.vel = 0.0;
        if (gs.boomPivot) {
          gs.boomPivot.rotation.x = -gs.angle;
        }
      }
      if (gs.beaconMat) {
        if (isOpen) {
          gs.beaconMat.color.setHex(0x28965c);
          gs.beaconMat.emissive.setHex(0x1f9c58);
          gs.beaconMat.emissiveIntensity = 1.15;
        } else {
          gs.beaconMat.color.setHex(0xc4201a);
          gs.beaconMat.emissive.setHex(0xc91e14);
          gs.beaconMat.emissiveIntensity = 0.95;
        }
      }
      if (gs.beaconCoreMat) {
        gs.beaconCoreMat.color.setHex(isOpen ? 0x4eff96 : 0xff6b4a).multiplyScalar(1.38);
      }
    }
    invalidateShadows();
  }

  /**
   * Updates the tactile warm-ivory/gold corridor slide guide on the foreground `"human"` board (`z + 9.2`).
   */
  function setCorridorGuide({
    visible = false,
    orientation = "h",
    fixedIndex = BOARD6.exitRow,
    minCell = 0,
    maxCell = 0,
    carLength = 2,
    isTarget = false,
    boardRole = "human",
  } = {}) {
    if (!visible || maxCell <= minCell) {
      corridorMesh.visible = false;
      return;
    }
    const roleOff = BOARD_OFFSETS[boardRole === "ai" ? "ai" : "human"];
    const cellSize = GRID_SPEC?.cellSize || BOARD6.cellSize;
    const isH = String(orientation || "h").toLowerCase().startsWith("h");
    const spanCells = maxCell - minCell + carLength;
    const lengthWorld = spanCells * cellSize - 0.24;
    const widthWorld = cellSize * 0.76;

    corridorRailMat.color.setHex(isTarget ? 0xebd09a : 0xf2ead9);
    corridorRailMat.opacity = isTarget ? 0.28 : 0.19;

    if (isH) {
      const xStart = BOARD6.cellToLocalX(minCell, 1) - cellSize * 0.5;
      const cx = xStart + (spanCells * cellSize) * 0.5 + roleOff.x;
      const cz = BOARD6.cellToLocalZ(fixedIndex, 1) + roleOff.z;
      corridorMesh.position.set(cx, BOARD6.deckY + 0.007, cz);
      corridorMesh.scale.set(lengthWorld, 1, widthWorld);
    } else {
      const zStart = BOARD6.cellToLocalZ(minCell, 1) - cellSize * 0.5;
      const cz = zStart + (spanCells * cellSize) * 0.5 + roleOff.z;
      const cx = BOARD6.cellToLocalX(fixedIndex, 1) + roleOff.x;
      corridorMesh.position.set(cx, BOARD6.deckY + 0.007, cz);
      corridorMesh.scale.set(widthWorld, 1, lengthWorld);
    }
    corridorMesh.visible = true;
  }

  /**
   * Positions the directional chevron hint on the foreground `"human"` board (`z + 9.2`).
   */
  function setHintIndicator(hint = {}) {
    if (!hint || !hint.visible) {
      hintGroup.visible = false;
      return;
    }
    const roleOff = BOARD_OFFSETS[hint.boardRole === "ai" ? "ai" : "human"];
    const isH = String(hint.orientation || "h").toLowerCase().startsWith("h");
    const dirSign =
      typeof hint.dirX === "number" && Math.abs(hint.dirX) > 0.1
        ? Math.sign(hint.dirX)
        : typeof hint.dirZ === "number" && Math.abs(hint.dirZ) > 0.1
        ? Math.sign(hint.dirZ)
        : typeof hint.direction === "number"
        ? Math.sign(hint.direction)
        : 1;

    const wx =
      typeof hint.worldX === "number"
        ? hint.worldX
        : (isH
            ? BOARD6.cellToLocalX(hint.col ?? 0, hint.carLength ?? 2)
            : BOARD6.cellToLocalX(hint.col ?? 0, 1)) + roleOff.x;

    // Accept either board-local `worldZ` (`|z| <= 6.7`) or world-space `worldZ` (`|z| > 6.7`) seamlessly
    let wz;
    if (typeof hint.worldZ === "number") {
      wz = Math.abs(hint.worldZ) <= 6.7 ? hint.worldZ + roleOff.z : hint.worldZ;
    } else {
      wz =
        (!isH
          ? BOARD6.cellToLocalZ(hint.row ?? 0, hint.carLength ?? 2)
          : BOARD6.cellToLocalZ(hint.row ?? 0, 1)) + roleOff.z;
    }

    const halfLen = ((hint.carLength ?? 2) * BOARD6.cellSize) * 0.5 + 0.42;
    if (isH) {
      hintGroup.position.set(wx + dirSign * halfLen, BOARD6.deckY + 0.016, wz);
      hintGroup.rotation.y = dirSign >= 0 ? 0 : Math.PI;
    } else {
      hintGroup.position.set(wx, BOARD6.deckY + 0.016, wz + dirSign * halfLen);
      hintGroup.rotation.y = dirSign >= 0 ? -Math.PI * 0.5 : Math.PI * 0.5;
    }
    hintGroup.visible = true;
  }

  /**
   * Computes aspect-aware camera preset (`refAspect = 1.15` matches the 66% dual-board stage column on 16:9).
   */
  function resolveResponsivePreset(mode = "3d", aspect = camera.aspect || 1.18) {
    const safeMode = CAMERA_PRESETS[mode] ? mode : "3d";
    const base = CAMERA_PRESETS[safeMode];
    const safeAspect = Math.max(0.42, Number(aspect) || 1.18);
    const refAspect = 1.15;
    if (safeAspect >= refAspect) {
      return {
        pos: base.pos.clone(),
        target: base.target.clone(),
        fov: base.fov,
        dofFocusRange: base.dofFocusRange,
        dofMaxBlurPx: base.dofMaxBlurPx,
      };
    }

    const mobileT = safeAspect < 0.90 ? Math.min(1.0, (0.90 - safeAspect) / (0.90 - 0.45)) : 0.0;
    const fov = base.fov + (safeMode === "top" ? 12.0 : 10.0) * mobileT;
    const tanRatio = Math.tan((base.fov * Math.PI) / 360) / Math.tan((fov * Math.PI) / 360);
    const distScale = Math.min(1.75, (refAspect / safeAspect) * tanRatio);

    if (safeMode === "top") {
      const target = base.target.clone();
      const camY = Math.min(controls.maxDistance - 2.0, base.pos.y * distScale);
      return {
        pos: new THREE.Vector3(target.x, camY, target.z + 0.06),
        target,
        fov,
        dofFocusRange: base.dofFocusRange * distScale,
        dofMaxBlurPx: 0.0,
      };
    }

    const target = base.target.clone();
    const offset = base.pos.clone().sub(base.target);
    const maxAllowedScale = (controls.maxDistance - 2.0) / Math.max(1.0, offset.length());
    offset.multiplyScalar(Math.min(distScale, maxAllowedScale));
    return {
      pos: target.clone().add(offset),
      target,
      fov,
      dofFocusRange: base.dofFocusRange * distScale,
      dofMaxBlurPx: base.dofMaxBlurPx * (1.0 - 0.15 * mobileT),
    };
  }

  function applyOpeningSettlePose() {
    const preset = resolveResponsivePreset("3d", camera.aspect || 1.18);
    if (openingSettleRemaining <= 0.0) {
      camera.position.copy(preset.pos);
      controls.target.copy(preset.target);
    } else {
      const u = Math.min(
        1.0,
        Math.max(0.0, 1.0 - openingSettleRemaining / OPENING_SETTLE_DURATION)
      );
      const quintic = u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
      const easeOut = 1.0 - Math.pow(1.0 - u, 4);
      const ease = 0.55 * quintic + 0.45 * easeOut;

      _settleRay.copy(preset.pos).sub(preset.target).normalize();
      _settleStartPos
        .copy(preset.pos)
        .addScaledVector(_settleRay, 2.4)
        .add(_tmpVec3.set(-1.4, 1.0, 0.0));
      _settleStartTarget.set(preset.target.x - 0.20, preset.target.y + 0.08, preset.target.z);

      camera.position.lerpVectors(_settleStartPos, preset.pos, ease);
      controls.target.lerpVectors(_settleStartTarget, preset.target, ease);
    }

    if (Math.abs(camera.fov - preset.fov) > 1e-4) {
      camera.fov = preset.fov;
      camera.updateProjectionMatrix();
    }
    camera.lookAt(controls.target);
    controls.syncFromCamera();

    currentDofFocusDist = camera.position.distanceTo(controls.target);
    currentDofFocusRange = preset.dofFocusRange;
    currentDofMaxBlurPx = preset.dofMaxBlurPx;
    agxComposer.setDoF({
      focusDist: currentDofFocusDist,
      focusRange: currentDofFocusRange,
      maxBlurPx: isSoftwareGl ? 0.0 : currentDofMaxBlurPx,
    });
  }

  /**
   * Switches between `"3d"` (Dual-Board Race View), `"top"` (Overhead Flat-Lay), and `"macro"` (Collector Grazing).
   */
  function setCameraMode(mode = "3d", immediate = false) {
    const safeMode = CAMERA_PRESETS[mode] ? mode : "3d";
    currentCameraMode = safeMode;
    lastLiveRenderEndMs = -Infinity;
    const preset = resolveResponsivePreset(safeMode, camera.aspect || 1.18);

    targetDofFocusRange = preset.dofFocusRange;
    targetDofMaxBlurPx = preset.dofMaxBlurPx;
    controls.enabled = safeMode !== "top";

    if (
      safeMode !== "3d" ||
      !immediate ||
      state.isAutoplay ||
      (state.race && state.race.phase !== "setup")
    ) {
      openingSettleRemaining = 0.0;
    }

    if (immediate) {
      camGlideActive = false;
      if (openingSettleRemaining > 0.0 && safeMode === "3d") {
        applyOpeningSettlePose();
      } else {
        camera.position.copy(preset.pos);
        camera.fov = preset.fov;
        camera.updateProjectionMatrix();
        controls.target.copy(preset.target);
        camera.lookAt(controls.target);
        controls.syncFromCamera();
        currentDofFocusDist = camera.position.distanceTo(controls.target);
        currentDofFocusRange = targetDofFocusRange;
        currentDofMaxBlurPx = targetDofMaxBlurPx;
        agxComposer.setDoF({
          focusDist: currentDofFocusDist,
          focusRange: currentDofFocusRange,
          maxBlurPx: isSoftwareGl ? 0.0 : currentDofMaxBlurPx,
        });
      }
    } else {
      camGlideActive = true;
      camGlideElapsed = 0.0;
      camGlideStartPos.copy(camera.position);
      camGlideStartTarget.copy(controls.target);
      camGlideStartFov = camera.fov;
      camGlideEndPos.copy(preset.pos);
      camGlideEndTarget.copy(preset.target);
      camGlideEndFov = preset.fov;
    }
  }

  function resetCameraToHero() {
    if ((state.frameCount || 0) > 1) {
      openingSettleRemaining = 0.0;
    }
    setCameraMode(state.cameraMode || currentCameraMode || "3d", true);
  }

  function interruptOpeningSettle() {
    openingSettleRemaining = 0.0;
  }

  function pickChallengeCardStand() {
    return false;
  }

  function triggerCardFlip() {}

  /**
   * Advances dual-board gate counterweight springs, vehicle suspension hover preload,
   * latte steam wisps, smooth camera/DoF transitions, and dynamic hero shadow invalidation.
   */
  function updateWorld(dt = 1 / 60, elapsed = 0) {
    const safeDt = Math.min(Math.max(Number(dt) || 1 / 60, 1 / 240), 0.1);

    // Keep front & AI nameplates synced if `state.race` labels mutated directly
    const liveOpponentLabel = state.race?.opponentLabel;
    if (liveOpponentLabel && liveOpponentLabel !== pendingAiLabel) {
      setAiOpponentLabel(liveOpponentLabel);
    }
    const liveFrontLabel = state.race?.frontLabel;
    if (liveFrontLabel && liveFrontLabel !== pendingFrontLabel) {
      setFrontBoardLabel(liveFrontLabel);
    }

    let justAppliedSettle = false;
    if (openingSettleRemaining > 0 && !camGlideActive && currentCameraMode === "3d") {
      if (controls._isDragging || state.isAutoplay || (state.race && state.race.phase !== "setup")) {
        openingSettleRemaining = 0.0;
      } else {
        openingSettleRemaining = Math.max(0.0, openingSettleRemaining - safeDt);
        applyOpeningSettlePose();
        justAppliedSettle = true;
      }
    }

    if (camGlideActive) {
      camGlideElapsed += safeDt;
      const t = Math.min(1.0, camGlideElapsed / CAM_GLIDE_DURATION);
      const ease = 1.0 - Math.pow(1.0 - t, 4);
      camera.position.lerpVectors(camGlideStartPos, camGlideEndPos, ease);
      controls.target.lerpVectors(camGlideStartTarget, camGlideEndTarget, ease);
      const nextFov = camGlideStartFov + (camGlideEndFov - camGlideStartFov) * ease;
      if (Math.abs(nextFov - camera.fov) > 1e-4) {
        camera.fov = nextFov;
        camera.updateProjectionMatrix();
      }
      camera.lookAt(controls.target);
      controls.syncFromCamera();
      if (t >= 1.0) {
        camGlideActive = false;
      }
    } else if (
      currentCameraMode !== "top" &&
      !justAppliedSettle &&
      (controls._isDragging ||
        Math.abs(controls._sphericalDelta.theta) > 1e-7 ||
        Math.abs(controls._sphericalDelta.phi) > 1e-7 ||
        Math.abs(controls._scale - 1.0) > 1e-7)
    ) {
      controls.update();
    }

    const desiredFocusDist = camera.position.distanceTo(controls.target);
    const dofAlpha = justAppliedSettle ? 1.0 : Math.min(1.0, safeDt * 10.0);
    currentDofFocusDist += (desiredFocusDist - currentDofFocusDist) * dofAlpha;
    currentDofFocusRange += (targetDofFocusRange - currentDofFocusRange) * dofAlpha;
    currentDofMaxBlurPx += (targetDofMaxBlurPx - currentDofMaxBlurPx) * dofAlpha;
    agxComposer.setDoF({
      focusDist: currentDofFocusDist,
      focusRange: currentDofFocusRange,
      maxBlurPx:
        isSoftwareGl || (currentCameraMode === "top" && !camGlideActive) ? 0.0 : currentDofMaxBlurPx,
    });

    // Sub-Stepped Independent Exit Gate Boom Counterweight Springs (`human` & `ai`)
    const gateSubSteps = Math.max(1, Math.ceil(safeDt / (1 / 60)));
    const gateH = safeDt / gateSubSteps;
    for (let rIdx = 0; rIdx < BOARD_ROLES.length; rIdx++) {
      const gs = gateStates[BOARD_ROLES[rIdx]];
      const targetGateAngle = gs.isOpen ? 1.42 : 0.0;
      for (let s = 0; s < gateSubSteps; s++) {
        const gateForce = (targetGateAngle - gs.angle) * 145.0 - gs.vel * 14.5;
        gs.vel += gateForce * gateH;
        gs.angle += gs.vel * gateH;
      }
      if (Math.abs(targetGateAngle - gs.angle) < 1e-4 && Math.abs(gs.vel) < 1e-4) {
        gs.angle = targetGateAngle;
        gs.vel = 0.0;
      }
      if (gs.boomPivot) {
        gs.boomPivot.rotation.x = -gs.angle;
      }
      if (gs.beaconMat) {
        gs.beaconMat.emissiveIntensity = gs.isOpen
          ? 1.15 + 0.18 * Math.sin(elapsed * 3.1)
          : 0.95 + 0.16 * Math.sin(elapsed * 2.6);
      }
      if (gs.throatChevronMat) {
        gs.throatChevronMat.opacity = gs.isOpen
          ? 0.72 + 0.18 * Math.sin(elapsed * 3.6)
          : 0.58 + 0.14 * Math.sin(elapsed * 2.8);
      }
    }

    const liftBlend = Math.min(1.0, safeDt * 18.0);
    for (const inst of activeVehicles) {
      const nextLift = inst._hoverLiftY + (inst._hoverLiftTarget - inst._hoverLiftY) * liftBlend;
      inst._hoverLiftY = Math.abs(nextLift) < 1e-4 && inst._hoverLiftTarget === 0 ? 0.0 : nextLift;
      inst.chassisLift.position.y = inst._hoverLiftY;

      let haloTarget = inst._targetHaloOpacity;
      if (inst.highlightMode === "target_ready" || inst.highlightMode === "hint") {
        haloTarget *= 0.72 + 0.28 * Math.sin(elapsed * 4.2);
      }
      const nextHalo = inst.haloMat.opacity + (haloTarget - inst.haloMat.opacity) * liftBlend;
      inst.haloMat.opacity = nextHalo < 0.005 ? 0.0 : nextHalo;
      inst.haloMesh.visible = inst.haloMat.opacity > 0.005;
    }

    if (hintGroup.visible) {
      for (let i = 0; i < hintChevrons.length; i++) {
        const wave = 0.5 + 0.5 * Math.sin(elapsed * 5.2 - i * 0.9);
        hintChevrons[i].position.x = i * 0.58 + wave * 0.14;
      }
      hintChevronMat.opacity = 0.55 + 0.35 * Math.sin(elapsed * 4.6);
    }

    if (cafePropsHandle && typeof cafePropsHandle.update === "function") {
      cafePropsHandle.update(elapsed, camera, sunDirection);
    }

    syncHeroShadowDirtyState();
  }

  function getVehicleShadowDiagnostics() {
    scene.updateMatrixWorld(true);
    const sCam = heroSun.shadow.camera;
    heroSun.updateMatrixWorld(true);
    sCam.updateMatrixWorld(true);
    const invLightMat = new THREE.Matrix4().copy(sCam.matrixWorld).invert();

    const evalInsideHeroFrustum = (worldVec) => {
      _tmpVec3.copy(worldVec).applyMatrix4(invLightMat);
      return {
        lightSpaceX: +_tmpVec3.x.toFixed(3),
        lightSpaceY: +_tmpVec3.y.toFixed(3),
        insideHeroShadowFrustum:
          _tmpVec3.x >= sCam.left &&
          _tmpVec3.x <= sCam.right &&
          _tmpVec3.y >= sCam.bottom &&
          _tmpVec3.y <= sCam.top,
      };
    };

    const cars = [];
    for (const inst of activeVehicles) {
      const f = evalInsideHeroFrustum(inst.root.position);
      cars.push({
        id: inst.id,
        boardRole: inst.boardRole,
        classKey: inst.classKey,
        isTarget: inst.isTarget,
        worldX: +inst.root.position.x.toFixed(4),
        worldY: +inst.root.position.y.toFixed(4),
        worldZ: +inst.root.position.z.toFixed(4),
        contactShadowWorldY: +(inst.root.position.y + inst.contactShadow.position.y).toFixed(4),
        lightSpaceX: f.lightSpaceX,
        lightSpaceY: f.lightSpaceY,
        insideHeroShadowFrustum: f.insideHeroShadowFrustum,
        lastShadowTrackedX: +inst._lastShadowX.toFixed(4),
      });
    }

    const propNodes = [
      ["Mug", mugGroupRef?.getObjectByName("Mug_Bowl") || mugGroupRef],
      ["Coaster", mugGroupRef?.getObjectByName("Mug_Coaster") || mugGroupRef],
      ["Napkin", napkinGroupRef?.getObjectByName("Napkin_FoldedLinen") || napkinGroupRef],
      ["Spoon", napkinGroupRef?.getObjectByName("Spoon_EspressoSteel") || napkinGroupRef],
      ["HumanBoard", humanBoardAssemblyRef],
      ["AiBoard", aiBoardAssemblyRef],
      ["HumanBarrierGate", gateStates.human.boomPivot || humanBoardAssemblyRef],
      ["AiBarrierGate", gateStates.ai.boomPivot || aiBoardAssemblyRef],
    ];
    const props = [];
    const propCenter = new THREE.Vector3();
    for (const [label, node] of propNodes) {
      if (!node) continue;
      _tmpBox3.setFromObject(node);
      if (_tmpBox3.isEmpty()) {
        node.getWorldPosition(propCenter);
      } else {
        _tmpBox3.getCenter(propCenter);
      }
      const f = evalInsideHeroFrustum(propCenter);
      let anyCastShadow = false;
      node.traverse((c) => {
        if (c.isMesh && c.castShadow) anyCastShadow = true;
      });
      props.push({
        name: label,
        worldX: +propCenter.x.toFixed(3),
        worldY: +propCenter.y.toFixed(3),
        worldZ: +propCenter.z.toFixed(3),
        castShadow: anyCastShadow,
        lightSpaceX: f.lightSpaceX,
        lightSpaceY: f.lightSpaceY,
        insideHeroShadowFrustum: f.insideHeroShadowFrustum,
      });
    }

    return {
      staticShadowMapSize: staticSun.shadow.mapSize.x,
      staticShadowAutoUpdate: staticSun.shadow.autoUpdate,
      staticSunIntensity: staticSun.intensity,
      heroShadowMapSize: heroSun.shadow.mapSize.x,
      heroSunIntensity: heroSun.intensity,
      heroFrustum: {
        left: sCam.left,
        right: sCam.right,
        top: sCam.top,
        bottom: sCam.bottom,
      },
      allCarsInsideHeroFrustum: cars.every((c) => c.insideHeroShadowFrustum),
      allPropsInsideHeroFrustum: props.every((p) => p.insideHeroShadowFrustum && p.castShadow),
      shadowUpdateCount,
      lastHeroShadowFrame,
      cars,
      props,
    };
  }

  function getScaleDiagnostics() {
    scene.updateMatrixWorld(true);
    const box = new THREE.Box3();

    let boardOuterWidthUnits = PHYSICAL_SCALE_SPEC.boardOuterWidthUnits;
    if (humanBoardAssemblyRef) {
      const frameNode = humanBoardAssemblyRef.getObjectByName("Board_BeechFrame") || humanBoardAssemblyRef;
      box.setFromObject(frameNode);
      boardOuterWidthUnits = +(box.max.x - box.min.x).toFixed(4);
    }

    let mugBowlDiameterUnits = PHYSICAL_SCALE_SPEC.mugBowlDiameterUnits;
    let mugBowlHeightUnits = PHYSICAL_SCALE_SPEC.mugBowlHeightUnits;
    let coasterDiameterUnits = PHYSICAL_SCALE_SPEC.coasterDiameterUnits;
    if (mugGroupRef) {
      const measureLocalGroupBox = (node) => {
        const lb = new THREE.Box3();
        node.traverse((child) => {
          if (child.isMesh && child.geometry) {
            child.geometry.computeBoundingBox();
            lb.union(child.geometry.boundingBox);
          }
        });
        return lb;
      };
      const bowlNode = mugGroupRef.getObjectByName("Mug_Bowl");
      if (bowlNode) {
        const gb = measureLocalGroupBox(bowlNode);
        if (!gb.isEmpty()) {
          mugBowlDiameterUnits = +(gb.max.x - gb.min.x).toFixed(4);
          mugBowlHeightUnits = +(gb.max.y - gb.min.y).toFixed(4);
        }
      }
      const coasterNode = mugGroupRef.getObjectByName("Mug_Coaster");
      if (coasterNode) {
        const cb = measureLocalGroupBox(coasterNode);
        if (!cb.isEmpty()) {
          coasterDiameterUnits = +Math.max(cb.max.x - cb.min.x, cb.max.z - cb.min.z).toFixed(4);
        }
      }
    }

    let tableWidthUnits = PHYSICAL_SCALE_SPEC.tableWidthUnits;
    let tableDepthUnits = PHYSICAL_SCALE_SPEC.tableDepthUnits;
    let tableTopY = BOARD6.tableY;
    if (tableSlabMeshRef) {
      box.setFromObject(tableSlabMeshRef);
      tableWidthUnits = +(box.max.x - box.min.x).toFixed(4);
      tableDepthUnits = +(box.max.z - box.min.z).toFixed(4);
      tableTopY = +box.max.y.toFixed(4);
    }

    const measured = {
      cmPerUnit: PHYSICAL_SCALE_SPEC.cmPerUnit,
      boardOuterWidthUnits,
      boardOffsets: BOARD_OFFSETS,
      mugBowlDiameterUnits,
      mugToBoardWidthRatio: +(mugBowlDiameterUnits / Math.max(1e-4, boardOuterWidthUnits)).toFixed(4),
      mugBowlHeightUnits,
      coasterDiameterUnits,
      tableWidthUnits,
      tableDepthUnits,
      tableTopY,
      floorY: kitchenEnvRefs?.floorY ?? -52.0,
      sillWorldY: kitchenEnvRefs?.sillWorldY ?? -4.2,
      herbPlanterMinY: herbPlanterRef
        ? +new THREE.Box3().setFromObject(herbPlanterRef).min.y.toFixed(4)
        : -4.2,
      inlineGlbPayloadMB: +(tel.inlineGlbPayloadMB || 0).toFixed(3),
      drawCalls: tel.drawCalls || 0,
    };

    const validation =
      typeof PHYSICAL_SCALE_SPEC?.validateSceneScale === "function"
        ? PHYSICAL_SCALE_SPEC.validateSceneScale(measured)
        : { ok: true, errors: [] };
    return {
      ...measured,
      ok: validation.ok,
      errors: validation.errors,
    };
  }

  function resize(cssWidth, cssHeight, dpr) {
    lastLiveRenderEndMs = -Infinity;
    const w = Math.max(1, Number(cssWidth) || canvas?.clientWidth || window.innerWidth || 1280);
    const h = Math.max(1, Number(cssHeight) || canvas?.clientHeight || window.innerHeight || 720);
    const pixelRatio = Math.min(Number(dpr) || window.devicePixelRatio || 1, maxAllowedDpr);
    const prevAspect = camera.aspect;
    const nextAspect = w / h;

    renderer.setPixelRatio(pixelRatio);
    renderer.setSize(w, h, false);
    camera.aspect = nextAspect;
    if (Math.abs(nextAspect - prevAspect) > 1e-4 && !controls._isDragging) {
      setCameraMode(currentCameraMode, true);
    } else {
      camera.updateProjectionMatrix();
    }
    agxComposer.setSize(w, h, pixelRatio);
  }

  let staticShadowBaked = false;
  const _savedScissor = new THREE.Vector4();
  const _savedViewport = new THREE.Vector4();
  const _savedCaptureCamPos = new THREE.Vector3();
  const _savedCaptureCamQuat = new THREE.Quaternion();
  const _savedCaptureCamUp = new THREE.Vector3();
  const _topDownCaptureOffset = { dx: 0.15, dy: 45.0, dz: 0.0, fov: 22.0 };
  const _captureTargetVec = new THREE.Vector3();
  const _capturePosVec = new THREE.Vector3();
  let _hydrogenOffscreenCanvas = null;
  let _hydrogenOffscreenCtx = null;

  function ensureStaticShadowsBaked() {
    if (staticShadowBaked) return;
    staticShadowBaked = true;
    const prevVehVis = vehicleLayer.visible;
    const prevPoolVis = instancedVehiclePoolGroup.visible;
    const prevHumanBoomVis = gateStates.human.boomPivot ? gateStates.human.boomPivot.visible : true;
    const prevAiBoomVis = gateStates.ai.boomPivot ? gateStates.ai.boomPivot.visible : true;

    vehicleLayer.visible = false;
    instancedVehiclePoolGroup.visible = false;
    if (gateStates.human.boomPivot) gateStates.human.boomPivot.visible = false;
    if (gateStates.ai.boomPivot) gateStates.ai.boomPivot.visible = false;

    scene.updateMatrixWorld(true);
    camera.updateMatrixWorld(true);
    staticSun.shadow.needsUpdate = true;
    heroSun.shadow.needsUpdate = false;
    renderer.shadowMap.needsUpdate = true;

    // Run staticSun's 4096x4096 shadow pass through renderer.render() so Three.js initializes
    // currentRenderState, using a no-op MeshBasicMaterial override inside a 2x2 scissor so the
    // throwaway color pass never samples the unallocated heroSun shadow map (0 GL_INVALID_OPERATION,
    // 0 redundant shader compiles). WebGLShadowMap.render ignores scene.overrideMaterial.
    const prevTarget = renderer.getRenderTarget();
    const prevAutoClear = renderer.autoClear;
    const prevScissorTest = renderer.getScissorTest();
    const prevOverride = scene.overrideMaterial;
    renderer.getViewport(_savedViewport);
    renderer.getScissor(_savedScissor);
    const noopBakeMat = new THREE.MeshBasicMaterial({
      colorWrite: false,
      depthWrite: false,
      depthTest: false,
      fog: false,
    });
    try {
      scene.overrideMaterial = noopBakeMat;
      renderer.setRenderTarget(null);
      renderer.autoClear = false;
      renderer.setViewport(0, 0, 2, 2);
      renderer.setScissor(0, 0, 2, 2);
      renderer.setScissorTest(true);
      renderer.render(scene, camera);
    } finally {
      scene.overrideMaterial = prevOverride;
      renderer.setScissorTest(prevScissorTest);
      renderer.setScissor(_savedScissor);
      renderer.setViewport(_savedViewport);
      renderer.autoClear = prevAutoClear;
      renderer.setRenderTarget(prevTarget);
      noopBakeMat.dispose();
    }

    staticSun.shadow.autoUpdate = false;
    staticSun.shadow.needsUpdate = false;
    tel.staticShadowAutoUpdate = false;

    const freezeOffBoardShadowCasters = (groupObj) => {
      if (!groupObj) return;
      groupObj.traverse((node) => {
        if (node.isMesh || node.isInstancedMesh) node.castShadow = false;
      });
    };
    freezeOffBoardShadowCasters(tableGroup);
    freezeOffBoardShadowCasters(kitchenEnvRefs?.kitchenRoot);
    freezeOffBoardShadowCasters(herbPlanterRef);
    if (Array.isArray(chairInstancesRef)) {
      for (const ci of chairInstancesRef) ci.castShadow = false;
    }

    vehicleLayer.visible = prevVehVis;
    instancedVehiclePoolGroup.visible = prevPoolVis;
    if (gateStates.human.boomPivot) gateStates.human.boomPivot.visible = prevHumanBoomVis;
    if (gateStates.ai.boomPivot) gateStates.ai.boomPivot.visible = prevAiBoomVis;
    heroSun.shadow.needsUpdate = true;
    renderer.shadowMap.needsUpdate = true;
    scene.updateMatrixWorld(true);
  }

  function render() {
    if (isGlContextLost) return;
    if (typeof window !== "undefined" && window.__CAPTURE_SKIP_DRAW__) return;

    // On Software GL (`Lavapipe`/`SwiftShader`), if `main.js` `rafLoop` runs up to 4 fixed-dt catch-up
    // `subSteps` synchronously inside the same `requestAnimationFrame` callback (`delta < 4ms`),
    // render only once per RAF turn so the browser main thread never starves!
    const isVirtualClock =
      typeof window !== "undefined" &&
      (Boolean(window.__virtualClock) ||
        Boolean(document?.documentElement?.classList?.contains("is-virtual-clock")));
    if (isSoftwareGl && !isVirtualClock && typeof performance !== "undefined") {
      const enterMs = performance.now();
      if (enterMs - lastLiveRenderEndMs < 4.0) {
        return;
      }
    }

    ensureStaticShadowsBaked();
    syncHeroShadowDirtyState();
    scene.updateMatrixWorld(true);
    camera.updateMatrixWorld(true);
    syncVehicleInstancedPools(null);

    agxComposer.render(state.elapsedTime || 0);
    tel.staticShadowAutoUpdate = staticSun.shadow.autoUpdate;

    if (isSoftwareGl && !isVirtualClock && typeof performance !== "undefined") {
      lastLiveRenderEndMs = performance.now();
    }
  }

  /**
   * Captures a 100% fair, straight top-down (`90°`, narrow-FOV `22.0°`) `4:3` image (`768x576` JPEG default)
   * framing **ONLY the requested board** (`"ai"` at `z = -9.2` or `"human"` at `z = +9.2`,
   * `A..F` × `1..6` laser-etched beechwood rails + `F3` East barrier gate) with `maxBlurPx = 0`,
   * minimal perspective parallax so tall vehicles align strictly inside their grid cells,
   * `camera.up = (0, 0, -1)` (North/Row 1 UP, South/Row 6 DOWN, West/Col A LEFT, East/Col F RIGHT),
   * temporarily hiding the opposing board, opposing cars in `BatchedMesh`, plaques, props, and gizmos,
   * then restoring active state unconditionally in `try/finally` with 0 flicker!
   */
  function captureBoardPng(
    boardRole = "ai",
    targetWidth = 768,
    targetHeight = 576,
    mimeType = "image/jpeg",
    quality = 0.85
  ) {
    if (isGlContextLost) return "";
    const role = boardRole === "human" ? "human" : "ai";
    const outW = Math.max(64, Math.round(Number(targetWidth) || 768));
    const outH = Math.max(64, Math.round(Number(targetHeight) || 576));
    const cleanMime = mimeType === "image/png" ? "image/png" : "image/jpeg";
    const cleanQuality = Math.max(0.5, Math.min(1.0, Number(quality) || 0.85));
    const targetAspect = outW / outH;

    ensureStaticShadowsBaked();

    // 1. Save active viewer camera, up vector, DoF, and scene visibility state
    _savedCaptureCamPos.copy(camera.position);
    _savedCaptureCamQuat.copy(camera.quaternion);
    _savedCaptureCamUp.copy(camera.up);
    const savedFov = camera.fov;
    const savedAspect = camera.aspect;
    const savedHumanBoardVis = humanBoardGroup.visible;
    const savedAiBoardVis = aiBoardGroup.visible;
    const savedHumanPlaqueVis = humanNameplate?.group ? humanNameplate.group.visible : true;
    const savedAiPlaqueVis = aiNameplate?.group ? aiNameplate.group.visible : true;
    const savedPropsVis = propsGroup.visible;
    const savedGuideVis = guideGroup.visible;
    const savedCorridorVis = corridorMesh.visible;
    const savedHintVis = hintGroup.visible;
    const savedSkipDraw =
      typeof window !== "undefined" ? Boolean(window.__CAPTURE_SKIP_DRAW__) : false;
    const savedPost = agxComposer.getPostState ? agxComposer.getPostState() : null;
    const savedWindowGobo = getWindowGoboStrength();
    const savedHemiIntensity = shadowRig.hemiLight ? shadowRig.hemiLight.intensity : BASE_HEMI_INTENSITY;
    const savedHeroSunIntensity = heroSun.intensity;
    const savedStaticSunIntensity = staticSun.intensity;

    const visibleHalos = [];
    for (const inst of activeVehicles) {
      if (inst.haloMesh && inst.haloMesh.visible) {
        visibleHalos.push(inst.haloMesh);
        inst.haloMesh.visible = false;
      }
    }

    let pngDataUrl = "";
    try {
      // 2. Isolate ONLY the target board & lock straight-down 90° zero-DoF framing
      humanBoardGroup.visible = role === "human";
      aiBoardGroup.visible = role === "ai";
      if (humanNameplate?.group) humanNameplate.group.visible = false;
      if (aiNameplate?.group) aiNameplate.group.visible = false;
      propsGroup.visible = false;
      guideGroup.visible = false;
      corridorMesh.visible = false;
      hintGroup.visible = false;

      const baseOff = BOARD_OFFSETS[role] || BOARD_OFFSETS.ai;
      _captureTargetVec.set(
        baseOff.x + _topDownCaptureOffset.dx,
        0.0,
        baseOff.z + _topDownCaptureOffset.dz
      );
      _capturePosVec.set(
        baseOff.x + _topDownCaptureOffset.dx,
        _topDownCaptureOffset.dy,
        baseOff.z + _topDownCaptureOffset.dz
      );

      camera.position.copy(_capturePosVec);
      camera.up.set(0, 0, -1);
      camera.fov = _topDownCaptureOffset.fov;
      camera.aspect = targetAspect;
      camera.lookAt(_captureTargetVec);
      camera.updateProjectionMatrix();
      camera.updateMatrixWorld(true);

      const focusDist = _capturePosVec.distanceTo(_captureTargetVec);
      agxComposer.setDoF({
        focusDist,
        focusRange: 80.0,
        maxBlurPx: 0.0,
      });
      // Keep blind-vision 768x576 AI screenshot crisp, clean & free of false-blocker shadow deepening or gobo
      agxComposer.setPostOverrides?.({
        ssaoStrength: 0.0,
        bloomStrength: 0.0,
        grain: 0.0,
        vignette: 0.02,
      });
      updateWorldCohesionUniforms({ windowGoboStrength: 0.0 });
      if (shadowRig.hemiLight) shadowRig.hemiLight.intensity = 0.44;
      heroSun.intensity = 2.45;
      staticSun.intensity = 0.82;

      syncHeroShadowDirtyState();
      scene.updateMatrixWorld(true);
      syncVehicleInstancedPools(role);

      // 3. Synchronously render isolated board frame & copy to offscreen 2D canvas
      //    (Temporarily clear `__CAPTURE_SKIP_DRAW__` so multi-worker 4K60 fast-forward warm-up
      //     still renders a full illuminated board PNG rather than skipping the draw!)
      if (typeof window !== "undefined") window.__CAPTURE_SKIP_DRAW__ = false;
      agxComposer.render(state.elapsedTime || 0);

      if (!_hydrogenOffscreenCanvas && typeof document !== "undefined") {
        _hydrogenOffscreenCanvas = document.createElement("canvas");
        _hydrogenOffscreenCtx = _hydrogenOffscreenCanvas.getContext("2d");
      }

      if (_hydrogenOffscreenCanvas && _hydrogenOffscreenCtx && renderer.domElement) {
        if (_hydrogenOffscreenCanvas.width !== outW || _hydrogenOffscreenCanvas.height !== outH) {
          _hydrogenOffscreenCanvas.width = outW;
          _hydrogenOffscreenCanvas.height = outH;
        }
        _hydrogenOffscreenCtx.imageSmoothingEnabled = true;
        _hydrogenOffscreenCtx.imageSmoothingQuality = "high";
        _hydrogenOffscreenCtx.clearRect(0, 0, outW, outH);
        _hydrogenOffscreenCtx.drawImage(renderer.domElement, 0, 0, outW, outH);
        pngDataUrl =
          cleanMime === "image/jpeg"
            ? _hydrogenOffscreenCanvas.toDataURL("image/jpeg", cleanQuality)
            : _hydrogenOffscreenCanvas.toDataURL("image/png");
      }
    } finally {
      if (typeof window !== "undefined") window.__CAPTURE_SKIP_DRAW__ = savedSkipDraw;

      // 4. Restore all visibility, BatchedMesh instances, viewer camera, and DoF & re-render immediately (0 flicker!)
      humanBoardGroup.visible = savedHumanBoardVis;
      aiBoardGroup.visible = savedAiBoardVis;
      if (humanNameplate?.group) humanNameplate.group.visible = savedHumanPlaqueVis;
      if (aiNameplate?.group) aiNameplate.group.visible = savedAiPlaqueVis;
      propsGroup.visible = savedPropsVis;
      guideGroup.visible = savedGuideVis;
      corridorMesh.visible = savedCorridorVis;
      hintGroup.visible = savedHintVis;
      for (let i = 0; i < visibleHalos.length; i++) {
        visibleHalos[i].visible = true;
      }

      camera.position.copy(_savedCaptureCamPos);
      camera.quaternion.copy(_savedCaptureCamQuat);
      camera.up.copy(_savedCaptureCamUp);
      camera.fov = savedFov;
      camera.aspect = savedAspect;
      camera.updateProjectionMatrix();
      camera.updateMatrixWorld(true);

      if (savedPost) {
        agxComposer.setPostOverrides?.(savedPost);
      }
      updateWorldCohesionUniforms({ windowGoboStrength: savedWindowGobo });
      if (shadowRig.hemiLight) shadowRig.hemiLight.intensity = savedHemiIntensity;
      heroSun.intensity = savedHeroSunIntensity;
      staticSun.intensity = savedStaticSunIntensity;

      agxComposer.setDoF({
        focusDist: currentDofFocusDist,
        focusRange: currentDofFocusRange,
        maxBlurPx:
          isSoftwareGl || (currentCameraMode === "top" && !camGlideActive) ? 0.0 : currentDofMaxBlurPx,
      });

      scene.updateMatrixWorld(true);
      syncVehicleInstancedPools(null);
      // Re-bake dynamic hero shadows for BOTH boards before restoring the main viewer frame (0 shadow flicker!)
      invalidateShadows();

      if (!savedSkipDraw) {
        agxComposer.render(state.elapsedTime || 0);
      }
      tel.staticShadowAutoUpdate = staticSun.shadow.autoUpdate;
    }

    return pngDataUrl;
  }

  function captureAiBoardPng(
    targetWidth = 768,
    targetHeight = 576,
    mimeType = "image/jpeg",
    quality = 0.85
  ) {
    return captureBoardPng("ai", targetWidth, targetHeight, mimeType, quality);
  }

  // Ensure initial boot respects stage aspect ratio immediately
  setCameraMode(currentCameraMode, true);

  return {
    ready,
    scene,
    camera,
    renderer,
    controls,
    BOARD_OFFSETS,
    createVehicleInstance,
    setExitGateState,
    setCorridorGuide,
    setHintIndicator,
    setAiOpponentLabel,
    setFrontBoardLabel,
    captureBoardPng,
    captureAiBoardPng,
    captureHydrogenTabletopPng: captureAiBoardPng,
    setCameraMode,
    resetCameraToHero,
    interruptOpeningSettle,
    invalidateShadows,
    pickChallengeCardStand,
    triggerCardFlip,
    getScaleDiagnostics,
    getVehicleShadowDiagnostics,
    getShadowDiagnostics: getVehicleShadowDiagnostics,
    updateWorld,
    resize,
    render,
    isContextLost: () => isGlContextLost,
    dispose() {
      cafePropsHandle?.dispose?.();
      cafePropsHandle = null;
      controls.dispose();
      envRT?.dispose?.();
      renderer.dispose();
    },
  };
}
