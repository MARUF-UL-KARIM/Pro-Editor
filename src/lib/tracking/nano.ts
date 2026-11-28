// Object tracker: NanoTrack v2 (Siamese network, ONNX). Runs fully on-device through onnxruntime-web.
//
// Pipeline:
//   init   – crop a 127×127 exemplar around the target (with context), embed it with the backbone.
//   update – predict next centre with smoothed velocity momentum, fast-crop a 255×255 search window,
//            embed, correlate with anchor (and adaptive fallback) exemplar in the head, decode the
//            16×16 score/box maps with unbiased score^4 sub-cell parabolic blending, scale/ratio penalties,
//            Hybrid Micro-LK sub-pixel lock, and adaptive One-Euro filtering for zero-jitter pinning.
import { median, OneEuro } from './math';
import type { MaskImage, StepOut, TrackerFrame } from './pointTracker';
import { buildPyramid, detectCorners, trackLK, type Pyramid } from './vision';

export interface OrtTensor {
  data: Float32Array;
  dims: readonly number[];
}
export interface OrtSession {
  inputNames: readonly string[];
  outputNames: readonly string[];
  run(feeds: Record<string, unknown>): Promise<Record<string, OrtTensor>>;
}
export interface OrtLike {
  Tensor: new (type: 'float32', data: Float32Array, dims: number[]) => unknown;
}

const EXEMPLAR = 127;
const INSTANCE = 255;
const STRIDE = 16;
const SCORE = (INSTANCE - EXEMPLAR) / STRIDE + 8; // 16
const N_CELLS = SCORE * SCORE;
const CONTEXT = 0.5;
const WINDOW_INFLUENCE = 0.44;
const PENALTY_K = 0.12;
const LR = 0.34;

const hann = (() => {
  const w = new Float32Array(N_CELLS);
  const h1 = new Float32Array(SCORE);
  for (let i = 0; i < SCORE; i++) h1[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (SCORE - 1));
  for (let y = 0; y < SCORE; y++) for (let x = 0; x < SCORE; x++) w[y * SCORE + x] = h1[y] * h1[x];
  return w;
})();

const GRID_X = (() => {
  const g = new Float32Array(N_CELLS);
  for (let i = 0; i < N_CELLS; i++) g[i] = ((i % SCORE) - SCORE * 0.5) * STRIDE + INSTANCE * 0.5;
  return g;
})();

const GRID_Y = (() => {
  const g = new Float32Array(N_CELLS);
  for (let i = 0; i < N_CELLS; i++) g[i] = (Math.floor(i / SCORE) - SCORE * 0.5) * STRIDE + INSTANCE * 0.5;
  return g;
})();

const sizeCal = (w: number, h: number) => {
  const pad = (w + h) * 0.5;
  return Math.sqrt((w + pad) * (h + pad));
};

export class NanoTracker {
  private ort: OrtLike;
  private backbone: OrtSession;
  private head: OrtSession;
  private zf: OrtTensor | null = null;
  private zfRecentData: Float32Array | null = null;
  private zfRecentDims: number[] | null = null;
  private zRecentTensor: unknown | null = null;
  private zCropBuf = new Float32Array(3 * EXEMPLAR * EXEMPLAR);
  private xCropBuf = new Float32Array(3 * INSTANCE * INSTANCE);
  private zTensor: unknown | null = null;
  private xTensor: unknown | null = null;
  private cellScore = new Float32Array(N_CELLS);
  private cellP = new Float32Array(N_CELLS);
  private cellPen = new Float32Array(N_CELLS);
  private cellCx = new Float32Array(N_CELLS);
  private cellCy = new Float32Array(N_CELLS);
  private cellW = new Float32Array(N_CELLS);
  private cellH = new Float32Array(N_CELLS);
  private px = 0;
  private py = 0;
  private rawPx = 0;
  private rawPy = 0;
  private vx = 0;
  private vy = 0;
  private tw = 0;
  private th = 0;
  private rawTw = 0;
  private rawTh = 0;
  private w0 = 0;
  private h0 = 0;
  private avg: [number, number, number] = [0, 0, 0];
  private searching = 0;
  private frameNo = 0;
  private followSize: boolean;
  private maskMode: 'none' | 'subject' | 'background';
  private fx = new OneEuro(3.2, 0.55, 8.0);
  private fy = new OneEuro(3.2, 0.55, 8.0);
  private fw = new OneEuro(1.8, 0.12, 5.0);
  private fh = new OneEuro(1.8, 0.12, 5.0);
  private prevLkCrop: { ox: number; oy: number; w: number; h: number; pyr: Pyramid } | null = null;
  private lkPts = new Float32Array(0);
  private lkN = 0;
  private lkSrc = new Float32Array(20 * 2);
  private lkGuess = new Float32Array(20 * 2);
  private lkFwd = new Float32Array(20 * 2);
  private lkBack = new Float32Array(20 * 2);
  private lkSt = new Uint8Array(20);
  private lkSt2 = new Uint8Array(20);
  private lkErr = new Float32Array(20);
  private lkErr2 = new Float32Array(20);
  private lkDx = new Float64Array(20);
  private lkDy = new Float64Array(20);
  private lkDevs = new Float64Array(20);
  private lkGrayA = new Float32Array(0);
  private lkGrayB = new Float32Array(0);
  private lkBufToggle = false;
  private ortAvgMs = 0;
  private skipStreak = 0;
  private lastScaleRatio = 1;
  /** last raw network score, 0–1 */
  score = 0;

  constructor(ort: OrtLike, backbone: OrtSession, head: OrtSession, opts: { followSize: boolean; mask: 'none' | 'subject' | 'background' }) {
    this.ort = ort;
    this.backbone = backbone;
    this.head = head;
    this.followSize = opts.followSize;
    this.maskMode = opts.mask;
  }

  get pyramidLevels() {
    return 0;
  }

  /** Square crop of side `size` centred on (cx, cy), resampled into `data` (CHW float BGR, NanoTrack v2 convention). */
  private crop(f: TrackerFrame, cx: number, cy: number, size: number, out: number, mask: MaskImage | null, data: Float32Array): Float32Array {
    const rgba = f.rgba!;
    const { w, h } = f;
    const plane = out * out;
    const plane2 = 2 * plane;
    const k = size / out;
    const halfOut = (out - 1) * 0.5;
    const [ab, ag, ar] = this.avg;

    if (!mask) {
      for (let j = 0; j < out; j++) {
        const sy = cy + (j - halfOut) * k;
        const yi = sy >= 0 ? (sy | 0) : Math.floor(sy);
        const fy = sy - yi;
        const omfy = 1 - fy;
        const yIn = yi >= 0 && yi + 1 < h;
        const row0 = yi * w;
        const row1 = row0 + w;
        const outRow = j * out;
        for (let i = 0; i < out; i++) {
          const sx = cx + (i - halfOut) * k;
          const xi = sx >= 0 ? (sx | 0) : Math.floor(sx);
          const fx = sx - xi;
          const o = outRow + i;
          if (yIn && xi >= 0 && xi + 1 < w) {
            const omfx = 1 - fx;
            const w00 = omfx * omfy;
            const w01 = fx * omfy;
            const w10 = omfx * fy;
            const w11 = fx * fy;
            const p00 = (row0 + xi) << 2;
            const p01 = p00 + 4;
            const p10 = (row1 + xi) << 2;
            const p11 = p10 + 4;
            data[o] = rgba[p00 + 2] * w00 + rgba[p01 + 2] * w01 + rgba[p10 + 2] * w10 + rgba[p11 + 2] * w11;
            data[plane + o] = rgba[p00 + 1] * w00 + rgba[p01 + 1] * w01 + rgba[p10 + 1] * w10 + rgba[p11 + 1] * w11;
            data[plane2 + o] = rgba[p00] * w00 + rgba[p01] * w01 + rgba[p10] * w10 + rgba[p11] * w11;
          } else {
            let b = 0, g = 0, r = 0;
            for (let t = 0; t < 4; t++) {
              const xx = xi + (t & 1), yy = yi + (t >> 1);
              const wgt = (t & 1 ? fx : 1 - fx) * (t >> 1 ? fy : 1 - fy);
              if (wgt === 0) continue;
              if (xx >= 0 && yy >= 0 && xx < w && yy < h) {
                const p = (yy * w + xx) * 4;
                b += rgba[p + 2] * wgt;
                g += rgba[p + 1] * wgt;
                r += rgba[p] * wgt;
              } else {
                b += ab * wgt;
                g += ag * wgt;
                r += ar * wgt;
              }
            }
            data[o] = b;
            data[plane + o] = g;
            data[plane2 + o] = r;
          }
        }
      }
      return data;
    }

    for (let j = 0; j < out; j++) {
      const sy = cy + (j - halfOut) * k;
      const yi = Math.floor(sy);
      const fy = sy - yi;
      for (let i = 0; i < out; i++) {
        const sx = cx + (i - halfOut) * k;
        const xi = Math.floor(sx);
        const fx = sx - xi;
        let b = 0, g = 0, r = 0;
        for (let t = 0; t < 4; t++) {
          const xx = xi + (t & 1), yy = yi + (t >> 1);
          const wgt = (t & 1 ? fx : 1 - fx) * (t >> 1 ? fy : 1 - fy);
          if (wgt === 0) continue;
          let pb = ab, pg = ag, pr = ar;
          if (xx >= 0 && yy >= 0 && xx < w && yy < h) {
            const m = mask.data[Math.min(mask.h - 1, Math.floor((yy / h) * mask.h)) * mask.w + Math.min(mask.w - 1, Math.floor((xx / w) * mask.w))];
            const keep = this.maskMode === 'subject' ? m > 96 : m < 128;
            if (keep) {
              const p = (yy * w + xx) * 4;
              pb = rgba[p + 2];
              pg = rgba[p + 1];
              pr = rgba[p];
            }
          }
          b += pb * wgt;
          g += pg * wgt;
          r += pr * wgt;
        }
        const o = j * out + i;
        data[o] = b;
        data[plane + o] = g;
        data[plane2 + o] = r;
      }
    }
    return data;
  }

  private mean(f: TrackerFrame) {
    const rgba = f.rgba!;
    let b = 0, g = 0, r = 0, n = 0;
    const step = 4 * 67;
    for (let i = 0; i < rgba.length; i += step) {
      b += rgba[i + 2];
      g += rgba[i + 1];
      r += rgba[i];
      n++;
    }
    this.avg = n > 0 ? [b / n, g / n, r / n] : [0, 0, 0];
  }

  private async embed(data: Float32Array, size: number): Promise<OrtTensor> {
    let t: unknown;
    if (size === INSTANCE && data === this.xCropBuf) {
      t = this.xTensor ?? (this.xTensor = new this.ort.Tensor('float32', this.xCropBuf, [1, 3, INSTANCE, INSTANCE]));
    } else if (size === EXEMPLAR && data === this.zCropBuf) {
      t = this.zTensor ?? (this.zTensor = new this.ort.Tensor('float32', this.zCropBuf, [1, 3, EXEMPLAR, EXEMPLAR]));
    } else {
      t = new this.ort.Tensor('float32', data, [1, 3, size, size]);
    }
    const out = await this.backbone.run({ [this.backbone.inputNames[0]]: t });
    return out[this.backbone.outputNames[0]];
  }

  async init(f: TrackerFrame, quad: ArrayLike<number>): Promise<string | null> {
    if (!f.rgba) return 'no-colour';
    const xs = [quad[0], quad[2], quad[4], quad[6]], ys = [quad[1], quad[3], quad[5], quad[7]];
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    this.tw = this.rawTw = this.w0 = Math.max(4, x1 - x0);
    this.th = this.rawTh = this.h0 = Math.max(4, y1 - y0);
    this.px = this.rawPx = (x0 + x1) / 2;
    this.py = this.rawPy = (y0 + y1) / 2;
    this.fx.reset(this.px);
    this.fy.reset(this.py);
    this.fw.reset(this.tw);
    this.fh.reset(this.th);
    this.vx = 0;
    this.vy = 0;
    this.searching = 0;
    this.frameNo = 0;
    this.mean(f);
    const sum = this.rawTw + this.rawTh;
    const sz = Math.sqrt((this.rawTw + CONTEXT * sum) * (this.rawTh + CONTEXT * sum));
    const mask = this.maskMode !== 'none' ? f.mask : null;
    this.zf = await this.embed(this.crop(f, this.rawPx, this.rawPy, Math.round(sz), EXEMPLAR, mask, this.zCropBuf), EXEMPLAR);
    this.zfRecentData = this.zf?.data ? new Float32Array(this.zf.data) : null;
    this.zfRecentDims = this.zf?.dims ? Array.from(this.zf.dims) : null;
    this.zRecentTensor = this.zfRecentData && this.zfRecentDims
      ? new this.ort.Tensor('float32', this.zfRecentData, this.zfRecentDims)
      : null;
    this.initMicroLK(f);
    this.score = 1;
    return null;
  }

  private makeLkCrop(f: TrackerFrame, cx: number, cy: number, half: number) {
    const x0 = Math.max(0, Math.floor(cx - half));
    const y0 = Math.max(0, Math.floor(cy - half));
    const x1 = Math.min(f.w, Math.ceil(cx + half));
    const y1 = Math.min(f.h, Math.ceil(cy + half));
    const cw = Math.max(20, x1 - x0);
    const ch = Math.max(20, y1 - y0);
    const ox = Math.min(x0, Math.max(0, f.w - cw));
    const oy = Math.min(y0, Math.max(0, f.h - ch));
    const rgba = f.rgba!;
    const fw = f.w;
    const need = cw * ch;
    let buf = this.lkBufToggle ? this.lkGrayA : this.lkGrayB;
    if (buf.length < need) {
      buf = new Float32Array(need);
      if (this.lkBufToggle) this.lkGrayA = buf;
      else this.lkGrayB = buf;
    }
    this.lkBufToggle = !this.lkBufToggle;
    const gray = buf.length === need ? buf : buf.subarray(0, need);
    const inv256 = 0.00390625;
    for (let y = 0; y < ch; y++) {
      const srcRow = (oy + y) * fw + ox;
      const dstRow = y * cw;
      for (let x = 0; x < cw; x++) {
        const j = (srcRow + x) << 2;
        gray[dstRow + x] = (77 * rgba[j] + 150 * rgba[j + 1] + 29 * rgba[j + 2]) * inv256;
      }
    }
    const lvls = Math.min(2, Math.max(1, Math.floor(Math.log2(Math.min(cw, ch) / 14))));
    return { ox, oy, w: cw, h: ch, pyr: buildPyramid(gray, cw, ch, lvls) };
  }

  private seedMicroLK(crop: { ox: number; oy: number; w: number; h: number; pyr: Pyramid }, cx: number, cy: number, keepExisting = false) {
    const hw = Math.max(6, this.rawTw * 0.42);
    const hh = Math.max(6, this.rawTh * 0.42);
    let keep = 0;
    const existingLocal = new Float32Array(20 * 2);
    if (keepExisting && this.lkN > 0) {
      for (let i = 0; i < this.lkN && keep < 18; i++) {
        const gx = this.lkPts[i * 2];
        const gy = this.lkPts[i * 2 + 1];
        if (Math.abs(gx - cx) <= hw && Math.abs(gy - cy) <= hh) {
          this.lkPts[keep * 2] = gx;
          this.lkPts[keep * 2 + 1] = gy;
          existingLocal[keep * 2] = gx - crop.ox;
          existingLocal[keep * 2 + 1] = gy - crop.oy;
          keep++;
        }
      }
    }
    const need = 18 - keep;
    if (need <= 0) {
      this.lkN = keep;
      return;
    }
    const found = detectCorners(crop.pyr[0], {
      max: need,
      quality: 0.018,
      minDist: Math.max(3, Math.min(12, Math.hypot(hw, hh) * 0.25)),
      x0: Math.max(2, cx - hw - crop.ox),
      y0: Math.max(2, cy - hh - crop.oy),
      x1: Math.min(crop.w - 3, cx + hw - crop.ox),
      y1: Math.min(crop.h - 3, cy + hh - crop.oy),
      existing: keep > 0 ? existingLocal : undefined,
      nExisting: keep,
    });
    const add = Math.min(20 - keep, found.length >> 1);
    const total = keep + add;
    if (this.lkPts.length < total * 2) {
      const next = new Float32Array(total * 2);
      next.set(this.lkPts.subarray(0, keep * 2));
      this.lkPts = next;
    }
    for (let i = 0; i < add; i++) {
      this.lkPts[(keep + i) * 2] = found[i * 2] + crop.ox;
      this.lkPts[(keep + i) * 2 + 1] = found[i * 2 + 1] + crop.oy;
    }
    this.lkN = total;
  }

  private initMicroLK(f: TrackerFrame) {
    const half = Math.ceil(Math.min(96, Math.max(36, Math.max(this.rawTw, this.rawTh) * 0.85 + 20)));
    const crop = this.makeLkCrop(f, this.rawPx, this.rawPy, half);
    this.prevLkCrop = crop;
    this.seedMicroLK(crop, this.rawPx, this.rawPy, false);
  }

  /** Fast hybrid sub-pixel LK lock bounded to NanoTrack's semantic anchor: eliminates CNN grid tremor cleanly. */
  private refineWithMicroLK(f: TrackerFrame, cnnX: number, cnnY: number, wasSearching: boolean): [number, number] {
    const half = Math.ceil(Math.min(108, Math.max(38, Math.max(this.rawTw, this.rawTh) * 0.9 + Math.hypot(cnnX - this.rawPx, cnnY - this.rawPy) + 18)));
    const curr = this.makeLkCrop(f, cnnX, cnnY, half);
    if (wasSearching || !this.prevLkCrop || this.lkN < 4) {
      this.prevLkCrop = curr;
      this.seedMicroLK(curr, cnnX, cnnY, false);
      return [cnnX, cnnY];
    }

    const prev = this.prevLkCrop;
    const n = Math.min(20, this.lkN);
    const predDx = cnnX - this.rawPx;
    const predDy = cnnY - this.rawPy;

    for (let i = 0; i < n; i++) {
      this.lkSrc[i * 2] = this.lkPts[i * 2] - prev.ox;
      this.lkSrc[i * 2 + 1] = this.lkPts[i * 2 + 1] - prev.oy;
      this.lkGuess[i * 2] = this.lkPts[i * 2] + predDx - curr.ox;
      this.lkGuess[i * 2 + 1] = this.lkPts[i * 2 + 1] + predDy - curr.oy;
    }

    const lkP = { radius: 6, iterations: 10, epsilon: 0.01, minEigen: 0.85, regularize: 0 };
    trackLK(prev.pyr, curr.pyr, this.lkSrc, n, this.lkFwd, this.lkSt, this.lkErr, lkP, this.lkGuess);
    trackLK(curr.pyr, prev.pyr, this.lkFwd, n, this.lkBack, this.lkSt2, this.lkErr2, lkP, this.lkSrc);

    const agreeGate = Math.max(7, Math.max(this.rawTw, this.rawTh) * 0.22);
    const agreeGate2 = agreeGate * agreeGate;
    let m = 0;
    let kSurvive = 0;

    for (let i = 0; i < n; i++) {
      if (!this.lkSt[i] || !this.lkSt2[i] || this.lkErr[i] > 32) continue;
      const bdx = this.lkBack[i * 2] - this.lkSrc[i * 2];
      const bdy = this.lkBack[i * 2 + 1] - this.lkSrc[i * 2 + 1];
      if (bdx * bdx + bdy * bdy > 1.44) continue;
      const gx = this.lkFwd[i * 2] + curr.ox;
      const gy = this.lkFwd[i * 2 + 1] + curr.oy;
      const dx = gx - this.lkPts[i * 2];
      const dy = gy - this.lkPts[i * 2 + 1];
      if ((dx - predDx) * (dx - predDx) + (dy - predDy) * (dy - predDy) > agreeGate2) continue;
      this.lkDx[m] = dx;
      this.lkDy[m] = dy;
      m++;
      this.lkPts[kSurvive * 2] = gx;
      this.lkPts[kSurvive * 2 + 1] = gy;
      kSurvive++;
    }
    this.lkN = kSurvive;

    let outX = cnnX;
    let outY = cnnY;
    if (m >= 5) {
      const mx = median(this.lkDx, m);
      const my = median(this.lkDy, m);
      for (let i = 0; i < m; i++) this.lkDevs[i] = Math.hypot(this.lkDx[i] - mx, this.lkDy[i] - my);
      const mad = median(this.lkDevs, m);
      if (mad <= 1.35) {
        let sx = 0, sy = 0, cnt = 0;
        const gate = Math.max(1.0, mad * 2.5 + 0.4);
        for (let i = 0; i < m; i++) {
          if (this.lkDevs[i] <= gate) {
            sx += this.lkDx[i];
            sy += this.lkDy[i];
            cnt++;
          }
        }
        if (cnt >= 4) {
          const lkX = this.rawPx + sx / cnt;
          const lkY = this.rawPy + sy / cnt;
          const dev = Math.hypot(lkX - cnnX, lkY - cnnY);
          const deadband = Math.max(3.5, Math.min(10, Math.max(this.rawTw, this.rawTh) * 0.08));
          if (dev <= deadband) {
            outX = lkX;
            outY = lkY;
          } else if (dev <= agreeGate) {
            const pull = Math.min(0.18, ((dev - deadband) / dev) * 0.22);
            outX = lkX + (cnnX - lkX) * pull;
            outY = lkY + (cnnY - lkY) * pull;
          }
        }
      }
    }

    this.prevLkCrop = curr;
    if (this.lkN < 12 || this.frameNo % 6 === 0) {
      this.seedMicroLK(curr, outX, outY, true);
    }
    return [outX, outY];
  }

  private decodeHead(cls: Float32Array, box: Float32Array, cx: number, cy: number, scaleZ: number) {
    const tw = this.rawTw * scaleZ;
    const th = this.rawTh * scaleZ;
    const ref = sizeCal(tw, th);
    const ratio = tw / th;
    let bestIdx = 0;
    let bestP = -1;
    let bestScore = 0;

    for (let i = 0; i < N_CELLS; i++) {
      const d = cls[i] - cls[N_CELLS + i];
      const score = d > 40 ? 0 : d < -40 ? 1 : 1 / (1 + Math.exp(d));
      const gx = GRID_X[i];
      const gy = GRID_Y[i];
      const x1 = gx - box[i], y1 = gy - box[N_CELLS + i];
      const x2 = gx + box[2 * N_CELLS + i], y2 = gy + box[3 * N_CELLS + i];
      const pw = Math.max(1e-3, x2 - x1), ph = Math.max(1e-3, y2 - y1);
      let sc = sizeCal(pw, ph) / ref;
      sc = Math.max(sc, 1 / sc);
      let rc = ratio / (pw / ph);
      rc = Math.max(rc, 1 / rc);
      const penalty = Math.exp(-(rc * sc - 1) * PENALTY_K);
      const p = penalty * score * (1 - WINDOW_INFLUENCE) + hann[i] * WINDOW_INFLUENCE;
      this.cellScore[i] = score;
      this.cellP[i] = p;
      this.cellPen[i] = penalty;
      this.cellCx[i] = (x1 + x2) * 0.5;
      this.cellCy[i] = (y1 + y2) * 0.5;
      this.cellW[i] = pw;
      this.cellH[i] = ph;
      if (p > bestP) {
        bestP = p;
        bestScore = score;
        bestIdx = i;
      }
    }

    // Unbiased score^4 3×3 neighborhood blend (no Hann center bias) + 1D parabolic peak refinement
    const r0 = Math.floor(bestIdx / SCORE);
    const c0 = bestIdx - r0 * SCORE;
    const sFloor = bestScore * 0.84;
    let wSum = 0;
    let bx = 0, by = 0, bw = 0, bh = 0, penSum = 0;
    for (let dr = -1; dr <= 1; dr++) {
      const nr = r0 + dr;
      if (nr < 0 || nr >= SCORE) continue;
      for (let dc = -1; dc <= 1; dc++) {
        const nc = c0 + dc;
        if (nc < 0 || nc >= SCORE) continue;
        const ni = nr * SCORE + nc;
        const s = this.cellScore[ni];
        if (s < sFloor) continue;
        const s2 = s * s;
        const w = s2 * s2;
        wSum += w;
        bx += this.cellCx[ni] * w;
        by += this.cellCy[ni] * w;
        bw += this.cellW[ni] * w;
        bh += this.cellH[ni] * w;
        penSum += this.cellPen[ni] * w;
      }
    }
    if (wSum <= 1e-9) {
      wSum = 1;
      bx = this.cellCx[bestIdx];
      by = this.cellCy[bestIdx];
      bw = this.cellW[bestIdx];
      bh = this.cellH[bestIdx];
      penSum = this.cellPen[bestIdx];
    }

    let mx = bx / wSum;
    let my = by / wSum;
    if (c0 > 0 && c0 < SCORE - 1) {
      const sL = this.cellScore[bestIdx - 1], sC = bestScore, sR = this.cellScore[bestIdx + 1];
      const den = sL - 2 * sC + sR;
      if (den < -1e-4) {
        const shift = Math.max(-0.35, Math.min(0.35, (0.5 * (sL - sR)) / den));
        mx += shift * STRIDE * 0.25;
      }
    }
    if (r0 > 0 && r0 < SCORE - 1) {
      const sU = this.cellScore[bestIdx - SCORE], sC = bestScore, sD = this.cellScore[bestIdx + SCORE];
      const den = sU - 2 * sC + sD;
      if (den < -1e-4) {
        const shift = Math.max(-0.35, Math.min(0.35, (0.5 * (sU - sD)) / den));
        my += shift * STRIDE * 0.25;
      }
    }

    const mw = bw / wSum;
    const mh = bh / wSum;
    const mPen = penSum / wSum;

    const nx = cx + (mx - INSTANCE * 0.5) / scaleZ;
    const ny = cy + (my - INSTANCE * 0.5) / scaleZ;
    const lr = mPen * bestScore * LR;
    const nw = (mw / scaleZ) * lr + (1 - lr) * this.rawTw;
    const nh = (mh / scaleZ) * lr + (1 - lr) * this.rawTh;
    return { score: bestScore, x: nx, y: ny, w: nw, h: nh };
  }

  private async evaluate(f: TrackerFrame, cx: number, cy: number) {
    const sum = this.rawTw + this.rawTh;
    const sz = Math.sqrt((this.rawTw + CONTEXT * sum) * (this.rawTh + CONTEXT * sum));
    const scaleZ = EXEMPLAR / sz;
    const sx = sz * (INSTANCE / EXEMPLAR);
    const xf = await this.embed(this.crop(f, cx, cy, Math.round(sx), INSTANCE, null, this.xCropBuf), INSTANCE);
    const out = await this.head.run({ [this.head.inputNames[0]]: this.zf, [this.head.inputNames[1]]: xf });
    let best = this.decodeHead(out[this.head.outputNames[0]].data, out[this.head.outputNames[1]].data, cx, cy, scaleZ);

    // Fallback check against the smoothly adapted recent exemplar only if the anchor exemplar drops below 0.48
    if (best.score < 0.48 && this.zRecentTensor) {
      const outR = await this.head.run({ [this.head.inputNames[0]]: this.zRecentTensor, [this.head.inputNames[1]]: xf });
      const rec = this.decodeHead(outR[this.head.outputNames[0]].data, outR[this.head.outputNames[1]].data, cx, cy, scaleZ);
      if (rec.score > best.score * 1.05) best = rec;
    }

    return best;
  }

  private async maybeAdaptExemplar(f: TrackerFrame, scaleRatio: number) {
    if (!this.zfRecentData || scaleRatio < 0.92 || scaleRatio > 1.08) return;
    const sum = this.rawTw + this.rawTh;
    const sz = Math.sqrt((this.rawTw + CONTEXT * sum) * (this.rawTh + CONTEXT * sum));
    const mask = this.maskMode !== 'none' ? f.mask : null;
    const fresh = await this.embed(this.crop(f, this.rawPx, this.rawPy, Math.round(sz), EXEMPLAR, mask, this.zCropBuf), EXEMPLAR);
    if (fresh?.data && fresh.data.length === this.zfRecentData.length) {
      for (let i = 0; i < this.zfRecentData.length; i++) {
        this.zfRecentData[i] = this.zfRecentData[i] * 0.85 + fresh.data[i] * 0.15;
      }
    }
  }

  private result(state: 0 | 1, conf: number, lost: boolean): StepOut {
    const w = this.followSize ? this.tw : this.w0, h = this.followSize ? this.th : this.h0;
    const x = this.px, y = this.py;
    const quad = [x - w / 2, y - h / 2, x + w / 2, y - h / 2, x + w / 2, y + h / 2, x - w / 2, y + h / 2];
    return { quad, roi: quad, conf, state, lost, points: null };
  }

  private tryFastMicroLkStep(f: TrackerFrame): boolean {
    if (!this.prevLkCrop || this.lkN < 10) return false;
    const predX = Math.max(0, Math.min(f.w, this.rawPx + this.vx));
    const predY = Math.max(0, Math.min(f.h, this.rawPy + this.vy));
    const half = Math.ceil(Math.min(108, Math.max(38, Math.max(this.rawTw, this.rawTh) * 0.9 + Math.hypot(this.vx, this.vy) + 18)));
    const curr = this.makeLkCrop(f, predX, predY, half);
    const prev = this.prevLkCrop;
    const n = Math.min(20, this.lkN);

    for (let i = 0; i < n; i++) {
      this.lkSrc[i * 2] = this.lkPts[i * 2] - prev.ox;
      this.lkSrc[i * 2 + 1] = this.lkPts[i * 2 + 1] - prev.oy;
      this.lkGuess[i * 2] = this.lkPts[i * 2] + this.vx - curr.ox;
      this.lkGuess[i * 2 + 1] = this.lkPts[i * 2 + 1] + this.vy - curr.oy;
    }

    const lkP = { radius: 6, iterations: 10, epsilon: 0.01, minEigen: 0.85, regularize: 0 };
    trackLK(prev.pyr, curr.pyr, this.lkSrc, n, this.lkFwd, this.lkSt, this.lkErr, lkP, this.lkGuess);
    trackLK(curr.pyr, prev.pyr, this.lkFwd, n, this.lkBack, this.lkSt2, this.lkErr2, lkP, this.lkSrc);

    const agreeGate = Math.max(7, Math.max(this.rawTw, this.rawTh) * 0.22);
    const agreeGate2 = agreeGate * agreeGate;
    let m = 0;
    let kSurvive = 0;
    for (let i = 0; i < n; i++) {
      if (!this.lkSt[i] || !this.lkSt2[i] || this.lkErr[i] > 28) continue;
      const bdx = this.lkBack[i * 2] - this.lkSrc[i * 2];
      const bdy = this.lkBack[i * 2 + 1] - this.lkSrc[i * 2 + 1];
      if (bdx * bdx + bdy * bdy > 1.2) continue;
      const gx = this.lkFwd[i * 2] + curr.ox;
      const gy = this.lkFwd[i * 2 + 1] + curr.oy;
      const dx = gx - this.lkPts[i * 2];
      const dy = gy - this.lkPts[i * 2 + 1];
      if ((dx - this.vx) * (dx - this.vx) + (dy - this.vy) * (dy - this.vy) > agreeGate2) continue;
      this.lkDx[m] = dx;
      this.lkDy[m] = dy;
      m++;
      this.lkPts[kSurvive * 2] = gx;
      this.lkPts[kSurvive * 2 + 1] = gy;
      kSurvive++;
    }
    if (m < 8) return false;

    const mx = median(this.lkDx, m);
    const my = median(this.lkDy, m);
    for (let i = 0; i < m; i++) this.lkDevs[i] = Math.hypot(this.lkDx[i] - mx, this.lkDy[i] - my);
    const mad = median(this.lkDevs, m);
    if (mad > 0.45) return false;

    let sx = 0, sy = 0, cnt = 0;
    const gate = Math.max(0.8, mad * 2.5 + 0.3);
    for (let i = 0; i < m; i++) {
      if (this.lkDevs[i] <= gate) {
        sx += this.lkDx[i];
        sy += this.lkDy[i];
        cnt++;
      }
    }
    if (cnt < 8) return false;

    const nx = Math.max(0, Math.min(f.w, this.rawPx + sx / cnt));
    const ny = Math.max(0, Math.min(f.h, this.rawPy + sy / cnt));
    this.vx = this.vx * 0.45 + (nx - this.rawPx) * 0.55;
    this.vy = this.vy * 0.45 + (ny - this.rawPy) * 0.55;
    this.rawPx = nx;
    this.rawPy = ny;
    this.px = this.fx.filter(nx);
    this.py = this.fy.filter(ny);
    this.tw = this.fw.filter(this.rawTw);
    this.th = this.fh.filter(this.rawTh);
    this.lkN = kSurvive;
    this.prevLkCrop = curr;
    if (this.lkN < 12 || this.frameNo % 6 === 0) {
      this.seedMicroLK(curr, nx, ny, true);
    }
    return true;
  }

  async step(f: TrackerFrame): Promise<StepOut> {
    if (!f.rgba || !this.zf) return this.result(1, 0, true);
    this.frameNo++;

    // Only on slow CPUs where full ONNX runs < ~8 FPS, bridge at most 1 rigidly-locked frame via sub-pixel MicroLK
    if (
      this.ortAvgMs > 125 &&
      this.skipStreak === 0 &&
      this.frameNo > 3 &&
      this.searching === 0 &&
      this.score >= 0.8 &&
      Math.abs(this.lastScaleRatio - 1) < 0.02 &&
      this.tryFastMicroLkStep(f)
    ) {
      this.skipStreak = 1;
      return this.result(0, Math.min(1, this.score), false);
    }
    this.skipStreak = 0;

    this.mean(f);
    let cx = Math.max(0, Math.min(f.w, this.rawPx + this.vx));
    let cy = Math.max(0, Math.min(f.h, this.rawPy + this.vy));
    if (this.searching > 0) {
      const reach = Math.max(this.rawTw, this.rawTh) * (0.9 + 0.16 * Math.min(8, this.searching >> 3));
      const ang = (this.searching * 2 * Math.PI) / 8;
      if (this.searching % 3 !== 1) {
        cx = Math.max(0, Math.min(f.w, this.rawPx + Math.cos(ang) * reach));
        cy = Math.max(0, Math.min(f.h, this.rawPy + Math.sin(ang) * reach));
      } else {
        cx = this.rawPx;
        cy = this.rawPy;
      }
    }
    const tEval0 = performance.now();
    const r = await this.evaluate(f, cx, cy);
    const evalDt = performance.now() - tEval0;
    this.ortAvgMs = this.ortAvgMs === 0 ? evalDt : this.ortAvgMs * 0.75 + evalDt * 0.25;
    this.score = r.score;
    const accept = this.searching > 0 ? r.score >= 0.45 : r.score >= 0.22;
    if (!accept) {
      this.searching++;
      this.vx *= 0.5;
      this.vy *= 0.5;
      return this.result(1, 0, this.searching > 60);
    }

    const wasSearching = this.searching > 0;
    const cnnX = Math.max(0, Math.min(f.w, r.x));
    const cnnY = Math.max(0, Math.min(f.h, r.y));
    const [nx, ny] = r.score >= 0.32 ? this.refineWithMicroLK(f, cnnX, cnnY, wasSearching) : [cnnX, cnnY];
    const nw = Math.max(6, Math.min(f.w, Math.max(this.w0 * 0.15, Math.min(this.w0 * 6, r.w))));
    const nh = Math.max(6, Math.min(f.h, Math.max(this.h0 * 0.15, Math.min(this.h0 * 6, r.h))));
    const scaleRatio = Math.hypot(nw, nh) / Math.max(1, Math.hypot(this.rawTw, this.rawTh));
    this.lastScaleRatio = scaleRatio;

    if (!wasSearching) {
      this.vx = this.vx * 0.45 + (nx - this.rawPx) * 0.55;
      this.vy = this.vy * 0.45 + (ny - this.rawPy) * 0.55;
    } else {
      this.vx = 0;
      this.vy = 0;
      this.fx.reset(nx);
      this.fy.reset(ny);
      this.fw.reset(nw);
      this.fh.reset(nh);
    }

    this.searching = 0;
    this.rawPx = nx;
    this.rawPy = ny;
    this.rawTw = nw;
    this.rawTh = nh;

    this.px = wasSearching ? nx : this.fx.filter(nx);
    this.py = wasSearching ? ny : this.fy.filter(ny);
    this.tw = wasSearching ? nw : this.fw.filter(nw);
    this.th = wasSearching ? nh : this.fh.filter(nh);

    if (!wasSearching && this.frameNo % 8 === 0 && r.score >= 0.88) {
      await this.maybeAdaptExemplar(f, scaleRatio);
    }

    return this.result(0, Math.min(1, r.score), false);
  }
}

