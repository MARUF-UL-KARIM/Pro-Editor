import { readFileSync } from 'node:fs';
import { NanoTracker, type OrtLike, type OrtSession } from './src/lib/tracking/nano';
import { quadCx, quadCy, rectQuad } from './src/lib/tracking/math';
import type { StepOut, TrackerFrame } from './src/lib/tracking/pointTracker';

const W = 320, H = 240;
let seed = 12345;
const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
const bgBase = (() => {
  const b = new Uint8ClampedArray(W * H * 4);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const p = (y * W + x) << 2; const n = rnd() * 26;
    b[p] = 34 + (x / W) * 30 + n; b[p + 1] = 44 + (y / H) * 26 + n; b[p + 2] = 58 + n; b[p + 3] = 255;
  }
  for (let k = 0; k < 14; k++) {
    const x0 = Math.floor(rnd() * W), y0 = Math.floor(rnd() * H), w = 20 + Math.floor(rnd() * 60), h = 6 + Math.floor(rnd() * 30), v = 60 + Math.floor(rnd() * 60);
    for (let y = y0; y < Math.min(H, y0 + h); y++) for (let x = x0; x < Math.min(W, x0 + w); x++) { const p = (y * W + x) << 2; b[p] = v; b[p + 1] = v + 8; b[p + 2] = v + 16; }
  }
  return b;
})();

interface Pose { x: number; y: number; bx?: number; by?: number; hidden?: boolean; scale?: number; r?: number }
/** camera offset for the whole picture this frame */
let camX = 0, camY = 0;

function drawTarget(out: Uint8ClampedArray, cx: number, cy: number, r: number, tint = 0, alpha = 1) {
  const taps = 1;
  for (let t = 0; t < taps; t++) {
    const a = alpha / taps;
    for (let y = Math.max(0, Math.floor(cy - r)); y <= Math.min(H - 1, Math.ceil(cy + r)); y++)
      for (let x = Math.max(0, Math.floor(cx - r)); x <= Math.min(W - 1, Math.ceil(cx + r)); x++) {
        const dx = x - cx, dy = y - cy, d = Math.hypot(dx, dy); if (d > r) continue;
        const ang = Math.atan2(dy, dx); const ring = d > r * 0.78, core = d < r * 0.3;
        const stripe = Math.floor(((ang + Math.PI) / (2 * Math.PI)) * 8) % 2 === 0;
        let R = ring ? 240 : core ? 250 : stripe ? 255 : 60, G = ring ? 236 : core ? 250 : stripe ? 106 : 40, B = ring ? 220 : core ? 245 : stripe ? 61 : 30;
        if (d > r * 0.55 && d < r * 0.62) { R = 56; G = 232; B = 208; }
        if (tint === 1) { R = R * 0.9; G = G * 0.9; B = B * 0.9; }
        const p = (y * W + x) << 2;
        out[p] += (R - out[p]) * a; out[p + 1] += (G - out[p + 1]) * a; out[p + 2] += (B - out[p + 2]) * a;
      }
  }
}

function render(pose: Pose, extras: { twins?: { x: number; y: number; r: number }[] } = {}): Uint8ClampedArray {
  const out = new Uint8ClampedArray(bgBase);
  // camera shake: the whole background shifts
  if (camX || camY) {
    const shifted = new Uint8ClampedArray(bgBase);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const sx = Math.min(W - 1, Math.max(0, Math.round(x - camX))), sy = Math.min(H - 1, Math.max(0, Math.round(y - camY)));
      const p = (y * W + x) << 2, q = (sy * W + sx) << 2;
      out[p] = bgBase[q]; out[p + 1] = bgBase[q + 1]; out[p + 2] = bgBase[q + 2];
    }
    void shifted;
  }
  const r = (pose.r ?? 22) * (pose.scale ?? 1);
  const taps = Math.max(1, Math.min(12, Math.round(Math.hypot(pose.bx ?? 0, pose.by ?? 0))));
  for (let t = 0; t < taps; t++) {
    const u = taps === 1 ? 0 : t / (taps - 1) - 0.5;
    drawTarget(out, pose.x + (pose.bx ?? 0) * u, pose.y + (pose.by ?? 0) * u, r, 0, 1 / taps);
  }
  for (const tw of extras.twins ?? []) drawTarget(out, tw.x, tw.y, tw.r, 1, 1);
  if (pose.hidden) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const p = (y * W + x) << 2; const n = ((x * 7 + y * 13) % 17) - 8; out[p] = 96 + n; out[p + 1] = 104 + n; out[p + 2] = 118 + n; }
  return out;
}
const frame = (rgba: Uint8ClampedArray): TrackerFrame => ({ w: W, h: H, gray: new Float32Array(0), pyr: [], rgba, mask: null });

interface Scenario { name: string; poses: Pose[]; box: number; cam?: (i: number) => [number, number]; twins?: (i: number) => { x: number; y: number; r: number }[]; gapFrom: number; gapTo: number }

const mk = (n: number, f: (i: number) => Pose): Pose[] => Array.from({ length: n }, (_, i) => f(i));
const smooth = mk(90, (i) => ({ x: 120 + Math.sin(i / 9) * 60, y: 120 + Math.cos(i / 13) * 40 }));
const fastBlurred = mk(80, (i) => {
  const x = 160 + Math.sin(i / 3.2) * 110, y = 120 + Math.cos(i / 4.1) * 60;
  const px = 160 + Math.sin((i - 1) / 3.2) * 110, py = 120 + Math.cos((i - 1) / 4.1) * 60;
  return { x, y, bx: x - px, by: y - py };
});
const fastBlurredCrisp = mk(80, (i) => {
  if (i === 0) return { x: 160, y: 180 };
  const x = 160 + Math.sin(i / 3.2) * 110, y = 120 + Math.cos(i / 4.1) * 60;
  const px = 160 + Math.sin((i - 1) / 3.2) * 110, py = 120 + Math.cos((i - 1) / 4.1) * 60;
  return { x, y, bx: x - px, by: y - py };
});
const leaveAndReturn = mk(120, (i) => {
  if (i < 40) return { x: 140 + i * 4.2, y: 120 };
  if (i < 62) return { x: 140 + 39 * 4.2 + (i - 39) * 6, y: 120 };
  if (i < 82) return { x: -40, y: 120 };
  return { x: 150 + Math.sin((i - 82) / 6) * 40, y: 120 };
});
// ── new scenarios ──
/** hand-held camera: the whole picture shakes, the target only drifts slowly */
const shake = mk(100, (i) => ({ x: 150 + Math.sin(i / 20) * 30, y: 120 + Math.cos(i / 25) * 20 }));
/** a small target on a busy background */
const tiny = mk(90, (i) => ({ x: 110 + Math.sin(i / 8) * 70, y: 120 + Math.cos(i / 11) * 45, r: 7 }));
/** the target passes right next to a nearly identical twin */
const twins = mk(100, (i) => ({ x: 90 + i * 1.3, y: 120 + Math.sin(i / 9) * 30 }));
/** shaky object: fast, erratic jumps */
const jitter = mk(100, (i) => {
  const s = Math.sin(i * 12.9898) * 43758.5453;
  const s2 = Math.sin(i * 78.233) * 12543.123;
  return { x: 160 + (s - Math.floor(s) - 0.5) * 60, y: 120 + (s2 - Math.floor(s2) - 0.5) * 40, bx: 3, by: 2 };
});

const scenarios: Scenario[] = [
  { name: 'smooth', poses: smooth, box: 44, gapFrom: 0, gapTo: 0 },
  { name: 'fast + blur', poses: fastBlurred, box: 44, gapFrom: 0, gapTo: 0 },
  { name: 'fast + blur (crisp)', poses: fastBlurredCrisp, box: 44, gapFrom: 0, gapTo: 0 },
  { name: 'leaves and returns', poses: leaveAndReturn, box: 44, gapFrom: 62, gapTo: 82 },
  { name: 'camera shake', poses: shake, box: 44, gapFrom: 0, gapTo: 0, cam: (i) => [Math.round(Math.sin(i * 1.7) * 9 + Math.sin(i * 0.6) * 5), Math.round(Math.cos(i * 2.1) * 7)] },
  { name: 'tiny target', poses: tiny, box: 16, gapFrom: 0, gapTo: 0 },
  { name: 'identical twin', poses: twins, box: 44, gapFrom: 0, gapTo: 0, twins: (i) => [{ x: 90 + i * 1.3 + 52, y: 120 + Math.sin(i / 9) * 30 + 4, r: 22 }] },
  { name: 'erratic jitter', poses: jitter, box: 44, gapFrom: 0, gapTo: 0 },
];

async function run(name: string, ort: any, sc: Scenario, tune: any) {
  const poses = sc.poses;
  camX = camY = 0;
  const quad = rectQuad(poses[0].x, poses[0].y, sc.box, sc.box, 0);
  const tr = new NanoTracker(ort.ort, ort.backbone, ort.head, { followSize: true, mask: 'none', tune });
  const err = await tr.init(frame(render(poses[0], { twins: sc.twins?.(0) })), quad);
  if (err) throw new Error(name + ': init failed ' + err);
  let tracked = 0, sum = 0, max = 0, wrong = 0, reacquire: number | null = null;
  const t0 = performance.now();
  for (let i = 1; i < poses.length; i++) {
    const c = sc.cam?.(i) ?? [0, 0];
    camX = c[0]; camY = c[1];
    const out = await tr.step(frame(render(poses[i], { twins: sc.twins?.(i) })));
    const inside = poses[i].x > 0 && poses[i].x < W && poses[i].y > 0 && poses[i].y < H && !poses[i].hidden;
    if (out.state === 0 && !out.lost) {
      tracked++;
      if (inside) {
        const e = Math.hypot(quadCx(out.quad) - poses[i].x, quadCy(out.quad) - poses[i].y);
        sum += e; if (e > max) max = e; if (e > Math.max(6, sc.box * 0.27)) wrong++;
        if (i > sc.gapTo && reacquire === null && e <= 8) reacquire = i - sc.gapTo;
      }
    }
  }
  const ms = (performance.now() - t0) / Math.max(1, poses.length - 1);
  return { name, tracked, total: poses.length - 1, mean: tracked ? sum / tracked : NaN, max, wrong, reacquire, ms };
}

const ort = await import('onnxruntime-node');
const opts = { executionProviders: ['cpu'], graphOptimizationLevel: 'all' as const };
const backbone = (await ort.InferenceSession.create(readFileSync('public/models/tracking/nanotrack_backbone_dyn.onnx'), opts)) as unknown as OrtSession;
const head = (await ort.InferenceSession.create(readFileSync('public/models/tracking/nanotrack_head_sim.onnx'), opts)) as unknown as OrtSession;
const O = { ort: ort as unknown as OrtLike, backbone, head };

const variants: [string, any][] = [
  ['baseline', { pixelLead: false, anchor: false, preEscalate: false }],
  ['all new', { pixelLead: true, anchor: true, preEscalate: true }],
];
const totals: Record<string, { locked: number; total: number; err: number; wrong: number; ms: number }> = {};
for (const [label, tune] of variants) {
  console.log(`\n== ${label} ==`);
  totals[label] = { locked: 0, total: 0, err: 0, wrong: 0, ms: 0 };
  for (const sc of scenarios) {
    const r = await run(sc.name, O, sc, tune);
    console.log(`${r.name.padEnd(22)} locked ${String(r.tracked).padStart(3)}/${r.total}  mean ${r.mean.toFixed(2)}px  max ${r.max.toFixed(1)}px  wrong ${String(r.wrong).padStart(3)}  re-detect ${r.reacquire === null ? 'never' : r.reacquire + 'f'}  ${r.ms.toFixed(1)} ms/f`);
    totals[label].locked += r.tracked; totals[label].total += r.total; totals[label].err += r.mean * r.tracked; totals[label].wrong += r.wrong; totals[label].ms += r.ms;
  }
  const t = totals[label];
  console.log(`${'TOTAL'.padEnd(22)} locked ${t.locked}/${t.total}  mean ${(t.err / t.locked).toFixed(2)}px  wrong ${t.wrong}  ${(t.ms / scenarios.length).toFixed(1)} ms/f`);
}
