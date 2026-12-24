/* 8장 그림과 조작. 한글판(ch08-ffn-data-gpu-KR.html)과 영어판(ch08-ffn-data-gpu.html)이 같이 쓴다
   Chapter 8 figures and interactions, shared by the Korean and English pages
   MNIST로 학습한 weight와 실험 결과는 assets/data/ch08_data.js (tools/ch08_numbers.py가 만든다)
   The MNIST-trained weights and experiment results live in assets/data/ch08_data.js (made by tools/ch08_numbers.py) */
"use strict";

const D8 = CH08_DATA;
const b64bytes = s => Uint8Array.from(atob(s), ch => ch.charCodeAt(0));
function deq(d) { const q = new Int8Array(b64bytes(d.q).buffer), [r, c] = d.shape; return Array.from({ length: r }, (_, i) => Array.from({ length: c }, (_, j) => q[i * c + j] * d.s)); }
const W1 = deq(D8.net.W1), W2 = deq(D8.net.W2), B1 = D8.net.b1, B2 = D8.net.b2;
const SAMP = b64bytes(D8.samples.x), SY = D8.samples.y, NS = SY.length;
const sample28 = i => Array.from(SAMP.subarray(i * 784, (i + 1) * 784), v => v / 255);
// 28×28 → 14×14 (2×2 평균)
// 28×28 → 14×14 (average of each 2×2)
const pool14 = a => Array.from({ length: 196 }, (_, k) => { const r = Math.floor(k / 14) * 2, c = (k % 14) * 2; return (a[r * 28 + c] + a[r * 28 + c + 1] + a[(r + 1) * 28 + c] + a[(r + 1) * 28 + c + 1]) / 4; });
function predict(x196) { const h = W1.map((row, j) => Math.max(0, row.reduce((s, w, i) => s + w * x196[i], B1[j]))); return softmaxV(W2.map((row, k) => row.reduce((s, w, j) => s + w * h[j], B2[k]))); }
function probBars(ctx, c, p, B, hl) {
  const bw = B.w / 10, k = p.indexOf(Math.max(...p));
  for (let d = 0; d < 10; d++) {
    const hgt = p[d] * (B.h - 30), x = B.l + d * bw;
    ctx.fillStyle = d === k ? c.miss : c.sig; ctx.globalAlpha = d === k ? 0.95 : 0.55; ctx.fillRect(x + bw * 0.15, B.t + B.h - 16 - hgt, bw * 0.7, hgt); ctx.globalAlpha = 1;
    txt(ctx, String(d), x + bw / 2, B.t + B.h - 2, { color: d === hl ? c.ok : c.ink, size: 12, w: d === k ? "700" : "400", align: "center", mono: true });
    if (p[d] > 0.05) txt(ctx, Math.round(p[d] * 100) + "%", x + bw / 2, B.t + B.h - 20 - hgt, { color: c.ink, size: 10, align: "center", mono: true });
  }
}

/* ================= 1절 / Section 1 ================= */
// 사진 한 장을 한 줄로 펼친다: 28줄이 차례로 이어져 784칸
// Unroll one picture into a line: the 28 rows join one after another into 784 cells
const S1 = { i: 3, t: 0, timer: 0 };
const F1 = fig("cv1", w => (w >= 600 ? 250 : 330), (ctx, w, h, c) => {
  const a = sample28(S1.i), cell = 6, x0 = 16, y0 = 34, lines = w >= 600 ? 2 : 4, lineW = w - 40 - (w >= 600 ? 200 : 0), cw = lineW * lines / 784;
  const sx0 = w >= 600 ? 200 : 20, sy0 = w >= 600 ? 70 : 34 + 28 * cell + 30;
  panelTitle(ctx, c, tr(`28 × 28 사진 (숫자 ${SY[S1.i]})`, `28 × 28 picture (digit ${SY[S1.i]})`), x0, 18);
  txt(ctx, tr(`한 줄로 펼친 784칸 (${lines}줄로 접어 그림)`, `unrolled into 784 cells (drawn folded into ${lines} lines)`), sx0, sy0 - 12, { color: c.ink, size: 12, w: "600" });
  const e = S1.t * S1.t * (3 - 2 * S1.t), ink = rgb(c.ink), bg = rgb(c.bg);
  for (let r = 0; r < 28; r++) {
    const pos = r * 28, ln = Math.floor(pos * cw / lineW), sx = sx0 + (pos * cw - ln * lineW), sy = sy0 + ln * 34;
    for (let k = 0; k < 28; k++) {
      const v = a[r * 28 + k], ix = x0 + k * cell, iy = y0 + r * cell;
      const px = ix + (sx + k * cw - ix) * e, py = iy + (sy - iy) * e, pw = cell + (cw - cell) * e, ph = cell + (24 - cell) * e;
      ctx.fillStyle = cssRGB(mixRGB(bg, ink, v)); ctx.fillRect(px, py, Math.max(0.6, pw), ph);
    }
  }
  if (S1.t < 0.01) { ctx.strokeStyle = c.line; ctx.strokeRect(x0 - 0.5, y0 - 0.5, 28 * cell + 1, 28 * cell + 1); }
  if (S1.t > 0.99) for (let l = 0; l < lines; l++) { ctx.strokeStyle = c.line; ctx.strokeRect(sx0 - 0.5, sy0 + l * 34 - 0.5, lineW + 1, 25); }
});
function upd1() { paint(F1); $("r1").textContent = tr(`28 × 28 = pixel 값 784개 (0 = 흰색, 1 = 검정). FFN은 이 784개를 한 줄짜리 vector로 받는다. 이 장의 network는 2×2씩 평균 낸 14 × 14 = 196개를 쓴다.`, `28 × 28 = 784 pixel values (0 = white, 1 = black). An FFN takes these 784 as a single vector. This chapter's network uses 14 × 14 = 196 numbers, averaging each 2×2 block.`); }
$("b1play").addEventListener("click", () => { const to = S1.t < 0.5 ? 1 : 0; runSteps(S1, 25, () => { S1.t = clamp(S1.t + (to ? 0.04 : -0.04), 0, 1); paint(F1); }, 30); });
$("b1next").addEventListener("click", () => { S1.i = (S1.i + 3) % NS; upd1(); });

/* ================= 2절 / Section 2 ================= */
// 숫자 그리기: 28×28 칸에 그리면 MNIST처럼 가운데 맞추고 14×14로 줄여 network에 넣는다
// Draw a digit: whatever you draw on the 28×28 grid is centred like MNIST, shrunk to 14×14 and fed to the network
const S2 = { a: sample28(7), lay: null, prev: null };
function prep(a) {
  let x0 = 28, x1 = -1, y0 = 28, y1 = -1, tot = 0;
  for (let r = 0; r < 28; r++) for (let k = 0; k < 28; k++) if (a[r * 28 + k] > 0.05) { x0 = Math.min(x0, k); x1 = Math.max(x1, k); y0 = Math.min(y0, r); y1 = Math.max(y1, r); }
  if (x1 < 0) return new Array(784).fill(0);
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1, s = 20 / Math.max(bw, bh), out = new Array(784).fill(0);
  // 1) 글자 상자를 20칸 크기로 늘이거나 줄인다 (가까운 칸 평균)
  // 1) scale the ink box to 20 cells (average of nearby cells)
  const nw = Math.max(1, Math.round(bw * s)), nh = Math.max(1, Math.round(bh * s)), tmp = [];
  for (let r = 0; r < nh; r++) for (let k = 0; k < nw; k++) {
    const sx = x0 + (k + 0.5) / s - 0.5, sy = y0 + (r + 0.5) / s - 0.5, ix = Math.floor(sx), iy = Math.floor(sy), fx_ = sx - ix, fy = sy - iy;
    const g = (yy, xx) => (yy >= 0 && yy < 28 && xx >= 0 && xx < 28 ? a[yy * 28 + xx] : 0);
    tmp.push(g(iy, ix) * (1 - fx_) * (1 - fy) + g(iy, ix + 1) * fx_ * (1 - fy) + g(iy + 1, ix) * (1 - fx_) * fy + g(iy + 1, ix + 1) * fx_ * fy);
  }
  // 2) ink의 평균 자리(진한 칸일수록 크게 셈)가 (14, 14)에 오도록 놓는다
  // 2) place it so the centre of mass sits at (14, 14)
  let cx = 0, cy = 0; tmp.forEach((v, i) => { cx += v * (i % nw); cy += v * Math.floor(i / nw); tot += v; });
  cx /= tot || 1; cy /= tot || 1;
  const ox = Math.round(14 - cx - 0.5), oy = Math.round(14 - cy - 0.5);
  tmp.forEach((v, i) => { const xx = (i % nw) + ox, yy = Math.floor(i / nw) + oy; if (xx >= 0 && xx < 28 && yy >= 0 && yy < 28) out[yy * 28 + xx] = Math.min(1, v); });
  return out;
}
const F2 = fig("cv2", w => (w >= 640 ? 300 : 620), (ctx, w, h, c) => {
  const wide = w >= 640, cell = wide ? Math.min(9.5, (w * 0.36) / 28) : Math.min(10, (w - 40) / 28), G = { l: 16, t: 30, s: cell * 28 };
  S2.lay = { G, cell };
  panelTitle(ctx, c, tr("여기에 숫자를 그린다 (끌기)", "Draw a digit here (drag)"), G.l, 18);
  drawImg(ctx, c, S2.a, 28, 28, G.l, G.t, cell, { grid: false });
  const x196 = pool14(prep(S2.a)), p = predict(x196);
  const mx = wide ? G.l + G.s + 30 : G.l, my = wide ? G.t : G.t + G.s + 40, mc = wide ? 6 : 6;
  panelTitle(ctx, c, tr("network가 보는 14 × 14", "what the network sees, 14 × 14"), mx, my - 12);
  drawImg(ctx, c, x196, 14, 14, mx, my, mc);
  const B = wide ? { l: mx + 215, t: G.t, w: w - (mx + 215) - 14, h: G.s } : { l: 16, t: my + 14 * mc + 30, w: w - 32, h: 190 };
  panelTitle(ctx, c, tr("softmax 확률", "softmax probabilities"), B.l, B.t - 12);
  probBars(ctx, c, p, B, -1);
});
function upd2() {
  paint(F2);
  const p = predict(pool14(prep(S2.a))), k = p.indexOf(Math.max(...p)), srt = p.map((v, d) => [v, d]).sort((a, b) => b[0] - a[0]);
  $("r2").textContent = tr(`답: ${k} (${Math.round(p[k] * 100)}%), 둘째: ${srt[1][1]} (${Math.round(srt[1][0] * 100)}%)\nnetwork 196-64-10 (parameter 13,258개), MNIST 시험 10,000장 accuracy ${(D8.net.acc * 100).toFixed(1)}%`,
    `answer: ${k} (${Math.round(p[k] * 100)}%), runner-up: ${srt[1][1]} (${Math.round(srt[1][0] * 100)}%)\nnetwork 196-64-10 (13,258 parameters), accuracy on the 10,000 MNIST test images ${(D8.net.acc * 100).toFixed(1)}%`);
}
function paint2(px, py) {
  const { G, cell } = S2.lay, cx = (px - G.l) / cell, cy = (py - G.t) / cell;
  for (let r = Math.floor(cy - 2); r <= Math.ceil(cy + 2); r++) for (let k = Math.floor(cx - 2); k <= Math.ceil(cx + 2); k++) {
    if (r < 0 || r >= 28 || k < 0 || k >= 28) continue;
    const d = Math.hypot(k + 0.5 - cx, r + 0.5 - cy); if (d < 1.7) S2.a[r * 28 + k] = Math.min(1, S2.a[r * 28 + k] + (d < 0.9 ? 1 : 0.45));
  }
}
dragOn(F2, (px, py) => { const L = S2.lay; if (!L) return null; return px >= L.G.l && px <= L.G.l + L.G.s && py >= L.G.t && py <= L.G.t + L.G.s ? 1 : null; }, (k, px, py) => {
  if (S2.prev) { const [qx, qy] = S2.prev, n = Math.ceil(Math.hypot(px - qx, py - qy) / 3); for (let i = 1; i <= n; i++) paint2(qx + (px - qx) * i / n, qy + (py - qy) * i / n); } else paint2(px, py);
  S2.prev = [px, py]; upd2();
});
F2.cv.addEventListener("pointerup", () => { S2.prev = null; });
$("b2clear").addEventListener("click", () => { S2.a = new Array(784).fill(0); upd2(); });
$("b2sample").addEventListener("click", () => { S2.si = ((S2.si || 7) + 4) % NS; S2.a = sample28(S2.si); upd2(); });

/* ================= 3절 / Section 3 ================= */
// 첫 layer weight: 학습 전후 distribution, 그리고 weight를 14×14로 다시 접어 본 "무늬"
// Layer-1 weights: distribution before and after training, and the weights folded back to 14×14 "patterns"
const F3 = fig("cv3", w => (w >= 640 ? 260 : 520), (ctx, w, h, c) => {
  const wide = w >= 640, H = D8.hist, P = { x: 0, y: 0, w: wide ? w * 0.5 : w, h: 260 };
  const B = { l: P.x + 44, t: P.y + 30, w: P.w - 60, h: P.h - 76 }, mx = Math.max(...H.before, ...H.after);
  const A = axes(ctx, c, B, [-0.4, 0.4], [0, mx * 1.05], { xt: [-0.4, -0.2, 0, 0.2, 0.4], yt: ticksR(0, mx, 3), xlabel: "weight" });
  panelTitle(ctx, c, tr("첫 layer weight 12,544개의 distribution", "Distribution of the 12,544 layer-1 weights"), B.l, P.y + 14);
  const bw = (A.X(H.bins[1]) - A.X(H.bins[0]));
  H.before.forEach((v, i) => { ctx.fillStyle = c.muted; ctx.globalAlpha = 0.45; ctx.fillRect(A.X(H.bins[i]), A.Y(v), bw - 1, B.t + B.h - A.Y(v)); });
  H.after.forEach((v, i) => { ctx.fillStyle = c.sig; ctx.globalAlpha = 0.6; ctx.fillRect(A.X(H.bins[i]) + bw * 0.25, A.Y(v), bw * 0.5, B.t + B.h - A.Y(v)); });
  ctx.globalAlpha = 1;
  txtBg(ctx, c, tr(`회색 = 학습 전 (standard deviation ${H.sd_before})`, `grey = before training (SD ${H.sd_before})`), B.l + 6, B.t + 14, { color: c.muted, size: 11.5, w: "600" });
  txtBg(ctx, c, tr(`파랑 = 학습 뒤 (standard deviation ${H.sd_after})`, `blue = after training (SD ${H.sd_after})`), B.l + 6, B.t + 31, { color: c.sig, size: 11.5, w: "600" });
  const nOut = 64 * 196 - H.after.reduce((s, v) => s + v, 0), pOut = Math.round(nOut / (64 * 196) * 100);
  txtBg(ctx, c, tr(`학습 뒤 ${nOut}개(${pOut}%)는 ±0.4 밖: 안 그림`, `${nOut} trained weights (${pOut}%) beyond ±0.4: not drawn`), B.l + 6, B.t + 48, { color: c.muted, size: 11 });
  const tx = wide ? w * 0.5 + 24 : 16, ty = wide ? 30 : 290, cell = wide ? Math.min(5.5, (w * 0.5 - 60) / 4 / 15) : Math.min(5.5, (w - 40) / 4 / 15);
  panelTitle(ctx, c, tr("hidden neuron 8개의 weight를 14 × 14로 (파랑 +, 빨강 −)", "8 hidden neurons' weights as 14 × 14 (blue +, red −)"), tx, ty - 14);
  D8.templates.forEach((t, i) => drawImg(ctx, c, t, 14, 14, tx + (i % 4) * (14 * cell + 12), ty + Math.floor(i / 4) * (14 * cell + 14), cell, { div: true }));
});

/* ================= 4절 / Section 4 ================= */
// pixel 섞기: 사람에게는 noise이지만 FFN에게는 순서가 상관없다
// Scrambled pixels: noise to a person, but the order does not matter to an FFN
const S4 = { i: 12 };
const PERM = D8.scramble.perm;
const F4a = fig("cv4a", 200, (ctx, w, h, c) => {
  const a = pool14(sample28(S4.i)), sc = PERM.map(j => a[j]), cell = Math.min(9, (w - 80) / 28), x0 = 16, y0 = 30;
  panelTitle(ctx, c, tr(`원래 (숫자 ${SY[S4.i]})`, `original (digit ${SY[S4.i]})`), x0, 18);
  drawImg(ctx, c, a, 14, 14, x0, y0, cell);
  const x1 = x0 + 14 * cell + 50;
  arrowS(ctx, x0 + 14 * cell + 10, y0 + 7 * cell, x1 - 10, y0 + 7 * cell, c.muted, 1.6, 7);
  panelTitle(ctx, c, tr("196칸을 정해진 순서로 섞음", "the 196 cells in a fixed shuffled order"), x1, 18);
  drawImg(ctx, c, sc, 14, 14, x1, y0, cell);
});
$("b4next").addEventListener("click", () => { S4.i = (S4.i + 3) % NS; paint(F4a); });
// 옆으로 밀기: 학습한 network는 가운데 맞춘 숫자만 보았다
// Shifting sideways: the trained network has only seen centred digits
const S4b = { s: 0, i: 21 };
function shifted(a, s) { const o = new Array(784).fill(0); for (let r = 0; r < 28; r++) for (let k = 0; k < 28; k++) if (k + s < 28) o[r * 28 + k + s] = a[r * 28 + k]; return o; }
const F4b = fig("cv4b", w => (w >= 640 ? 260 : 560), (ctx, w, h, c) => {
  const wide = w >= 640, a = shifted(sample28(S4b.i), S4b.s), cell = 6, x0 = 16, y0 = 30;
  panelTitle(ctx, c, tr(`${S4b.s} pixel 민 숫자`, `digit shifted by ${S4b.s} px`), x0, 18);
  drawImg(ctx, c, a, 28, 28, x0, y0, cell);
  const p = predict(pool14(a)), B = wide ? { l: x0 + 28 * cell + 24, t: y0, w: w * 0.3, h: 28 * cell } : { l: 16, t: y0 + 28 * cell + 30, w: w - 32, h: 150 };
  panelTitle(ctx, c, tr("network의 답", "the network's answer"), B.l, B.t - 12);
  probBars(ctx, c, p, B, SY[S4b.i]);
  const C = wide ? { l: B.l + B.w + 54, t: y0, w: w - (B.l + B.w + 54) - 14, h: 28 * cell - 30 } : { l: 50, t: B.t + B.h + 50, w: w - 64, h: h - (B.t + B.h + 50) - 40 };
  const A = axes(ctx, c, C, [-0.3, 6.3], [0, 1], { xt: [0, 1, 2, 3, 4, 5, 6], yt: [[0, "0"], [0.5, "50%"], [1, "100%"]], xlabel: tr("민 pixel 수", "pixels shifted") });
  panelTitle(ctx, c, tr("시험 10,000장 accuracy", "accuracy on 10,000 test images"), C.l, C.t - 12);
  line(ctx, D8.shift.map((v, s) => [A.X(s), A.Y(v)]), c.fa, 2); D8.shift.forEach((v, s) => dot(ctx, A.X(s), A.Y(v), 3, c.fa));
  dot(ctx, A.X(S4b.s), A.Y(D8.shift[S4b.s]), 6.5, c.miss, c.bg);
});
function upd4b() {
  paint(F4b);
  const p = predict(pool14(shifted(sample28(S4b.i), S4b.s))), k = p.indexOf(Math.max(...p));
  $("r4b").textContent = tr(`정답 ${SY[S4b.i]}, ${S4b.s} pixel 민 숫자의 답 ${k} (${Math.round(p[k] * 100)}%)\n시험 10,000장을 ${S4b.s} pixel 밀면 accuracy ${(D8.shift[S4b.s] * 100).toFixed(2)}% (안 밀면 ${(D8.shift[0] * 100).toFixed(2)}%)`,
    `true digit ${SY[S4b.i]}, the shifted digit is read as ${k} (${Math.round(p[k] * 100)}%)\nshifting all 10,000 test images by ${S4b.s} px: accuracy ${(D8.shift[S4b.s] * 100).toFixed(2)}% (unshifted ${(D8.shift[0] * 100).toFixed(2)}%)`);
}
bindRange("i4s", "o4s", v => String(v), v => { S4b.s = v; upd4b(); });
$("b4bnext").addEventListener("click", () => { S4b.i = (S4b.i + 3) % NS; upd4b(); });

/* ================= 5절 / Section 5 ================= */
// universal approximation: hidden neuron N개의 sigmoid 계단을 더해 곡선 하나를 흉내 낸다 (출력 weight는 least squares)
// Universal approximation: add up N hidden sigmoid steps to imitate a curve (output weights by least squares)
const target5 = x => Math.sin(2 * Math.PI * x) * 0.6 + 0.35 * Math.exp(-((x - 0.7) ** 2) / 0.004);
const XS5 = Array.from({ length: 200 }, (_, i) => i / 199);
const S5 = { n: 6 };
function fit5(n) {
  const cs = Array.from({ length: n }, (_, i) => (i + 0.5) / n), k = 4 * n + 4;
  const feat = x => [1, ...cs.map(cc => 1 / (1 + Math.exp(-k * (x - cc))))];
  const F = XS5.map(feat), m = n + 1, A = Array.from({ length: m }, (_, i) => Array.from({ length: m }, (_, j) => F.reduce((s, r) => s + r[i] * r[j], 0) + (i === j ? 1e-6 : 0)));
  const coef = (function solve(A, b) { const N = b.length, M = A.map((r, i) => [...r, b[i]]); for (let col = 0; col < N; col++) { let p = col; for (let r = col + 1; r < N; r++) if (Math.abs(M[r][col]) > Math.abs(M[p][col])) p = r; [M[col], M[p]] = [M[p], M[col]]; for (let r = col + 1; r < N; r++) { const f = M[r][col] / M[col][col]; for (let q = col; q <= N; q++) M[r][q] -= f * M[col][q]; } } const x = new Array(N).fill(0); for (let r = N - 1; r >= 0; r--) { let s = M[r][N]; for (let q = r + 1; q < N; q++) s -= M[r][q] * x[q]; x[r] = s / M[r][r]; } return x; })(A, Array.from({ length: m }, (_, i) => F.reduce((s, r, t) => s + r[i] * target5(XS5[t]), 0)));
  return { f: x => feat(x).reduce((s, v, i) => s + v * coef[i], 0), parts: cs.map((cc, i) => x => coef[i + 1] / (1 + Math.exp(-k * (x - cc)))), err: Math.max(...XS5.map(x => Math.abs(feat(x).reduce((s, v, i) => s + v * coef[i], 0) - target5(x)))) };
}
const F5 = fig("cv5", 300, (ctx, w, h, c) => {
  const B = { l: 44, t: 30, w: w - 60, h: h - 74 }, r = fit5(S5.n);
  const A = axes(ctx, c, B, [0, 1], [-1.2, 1.2], { xt: [0, 0.25, 0.5, 0.75, 1], yt: [-1, 0, 1], xlabel: "x" });
  panelTitle(ctx, c, tr(`hidden neuron ${S5.n}개 (sigmoid 계단 ${S5.n}개의 합)`, `${S5.n} hidden neurons (a sum of ${S5.n} sigmoid steps)`), B.l, 16);
  clipBox(ctx, B);
  r.parts.forEach(pf => line(ctx, curve(A, pf, [0, 1], 150), c.line, 1.2));
  line(ctx, curve(A, target5, [0, 1], 300), c.ink, 1.6, [6, 4]);
  line(ctx, curve(A, r.f, [0, 1], 300), c.miss, 2.6);
  ctx.restore();
  txtBg(ctx, c, tr("점선 = 목표 곡선, 주황 = network, 회색 = 계단 하나하나", "dashed = target curve, orange = network, grey = each step"), B.l + 6, B.t + B.h - 8, { color: c.muted, size: 11 });
});
function upd5() { paint(F5); const e = fit5(S5.n).err; $("r5").textContent = tr(`hidden neuron ${S5.n}개: 가장 큰 오차 ${fx(e, 3)}${e < 0.05 ? " → 거의 같다" : ""}`, `${S5.n} hidden neurons: largest error ${fx(e, 3)}${e < 0.05 ? " → almost identical" : ""}`); }
bindRange("i5n", "o5n", v => String(v), v => { S5.n = v; upd5(); });

/* ================= 6절 / Section 6 ================= */
// data 크기 × network 너비 (PyTorch로 미리 돌림, 3000걸음씩). slider로 data 수 하나를 골라 세 너비를 비교한다 (slider 2026-12-24)
// Data size × network width (precomputed in PyTorch, 3000 steps each). The slider picks one data size to compare the three widths (slider 2026-12-24)
const S6 = { k: 0 };
const F6 = fig("cv6", 290, (ctx, w, h, c) => {
  const G = D8.sizeGrid, B = { l: 50, t: 30, w: w - 66, h: h - 74 }, lx = v => Math.log10(v), cols = [c.muted, c.sig, c.miss];
  const A = axes(ctx, c, B, [2.4, 4.9], [0.75, 1], { xt: [[lx(300), "300"], [3, "1,000"], [lx(3000), "3,000"], [4, "10,000"], [lx(60000), "60,000"]], yt: [[0.8, "80%"], [0.9, "90%"], [1, "100%"]], xlabel: tr("학습 data 수 (log)", "training images (log)") });
  panelTitle(ctx, c, tr("시험 accuracy: data 수 × hidden neuron 수", "Test accuracy: data size × hidden neurons"), B.l, 16);
  const xk = A.X(lx(G.sizes[S6.k]));
  line(ctx, [[xk, B.t], [xk, B.t + B.h]], c.ink, 1.2, [5, 4]);
  G.widths.forEach((wd, k) => {
    line(ctx, G.sizes.map((n, i) => [A.X(lx(n)), A.Y(G.acc[k][i])]), cols[k], 2.2); G.sizes.forEach((n, i) => dot(ctx, A.X(lx(n)), A.Y(G.acc[k][i]), i === S6.k ? 5.5 : 3.2, cols[k], i === S6.k ? c.bg : null));
    txtBg(ctx, c, tr(`hidden ${wd}개`, `${wd} hidden`), A.X(lx(60000)) - 4, A.Y(G.acc[k][4]) + (k === 2 ? -8 : 16), { color: cols[k], size: 11.5, w: "700", align: "right" });
  });
  // 고른 data 수에서 256개와 8개의 차이 (세로 화살표) / the 256 vs 8 gap at the chosen size (vertical arrow)
  const y8 = A.Y(G.acc[0][S6.k]), y256 = A.Y(G.acc[2][S6.k]), d = pct1(G.acc[2][S6.k]) - pct1(G.acc[0][S6.k]);
  arrowS(ctx, xk + 10, y8, xk + 10, y256 + 4, c.ink, 1.4, 5);
  txtBg(ctx, c, tr(`차이 ${fx(d, 1)}%p`, `gap ${fx(d, 1)} points`), S6.k < 3 ? xk + 16 : xk - 16, (y8 + y256) / 2 + 4, { color: c.ink, size: 11.5, w: "700", align: S6.k < 3 ? "left" : "right" });
});
const pct1 = v => +(v * 100).toFixed(1);
function upd6() {
  paint(F6);
  const G = D8.sizeGrid, k = S6.k, n = G.sizes[k], a = G.acc.map(r => pct1(r[k])), steps = Math.ceil(n / 64), ep = 3000 / steps;
  $("r6").textContent = tr(`학습 ${commas(n)}장: hidden 8개 ${fx(a[0], 1)}%, 64개 ${fx(a[1], 1)}%, 256개 ${fx(a[2], 1)}% → 256개가 8개보다 ${fx(a[2] - a[0], 1)}%p 높다\n한 epoch = ${steps}걸음 (64장씩) → 3000걸음 = ${Number.isInteger(ep) ? ep : fx(ep, 1)} epoch (같은 사진을 그만큼 되풀이해 본다)`,
    `${commas(n)} training images: 8 hidden ${fx(a[0], 1)}%, 64 hidden ${fx(a[1], 1)}%, 256 hidden ${fx(a[2], 1)}% → 256 beats 8 by ${fx(a[2] - a[0], 1)} points\none epoch = ${steps} steps (64 images each) → 3000 steps = ${Number.isInteger(ep) ? ep : fx(ep, 1)} epochs (each picture is seen that many times)`);
}
bindRange("i6n", "o6n", v => commas(D8.sizeGrid.sizes[v]) + tr("장", ""), v => { S6.k = v; upd6(); });

/* ================= 7절 / Section 7 ================= */
// 불균형 data: 한 class가 아주 적다. accuracy는 높아 보여도 적은 class를 놓친다. oversampling으로 맞추기
// Unbalanced data: one class is rare. Accuracy looks high, yet the rare class is missed. Balance it with oversampling
const S7 = { minor: 5, over: false, res: null };
function data7() {
  const r = makeRng(77), X = [], Y = [], n1 = Math.round(400 * S7.minor / 100), n0 = 400 - n1;
  for (let i = 0; i < n0; i++) { X.push([r.n() * 0.7 - 0.4, r.n() * 0.7]); Y.push(0); }
  for (let i = 0; i < n1; i++) { X.push([r.n() * 0.5 + 0.7, r.n() * 0.5 + 0.2]); Y.push(1); }
  return { X, Y };
}
function run7() {
  const D = data7(); let X = D.X, Y = D.Y;
  if (S7.over) { const idx1 = Y.map((v, i) => (v ? i : -1)).filter(i => i >= 0), need = Y.length - 2 * idx1.length; const add = Array.from({ length: Math.max(0, need) }, (_, k) => idx1[k % idx1.length]); X = X.concat(add.map(i => X[i])); Y = Y.concat(add.map(() => 1)); }
  const net = new TinyNet([2, 8, 1], { hidden: "tanh", seed: 3, opt: { name: "adam", lr: 0.02 } });
  for (let e = 0; e < 40; e++) net.epoch(X, Y, 32);
  const pr = D.X.map(x => (net.predict(x)[0] > 0.5 ? 1 : 0)), tp = pr.filter((p, i) => p && D.Y[i]).length, n1 = D.Y.filter(v => v).length;
  const ok = pr.filter((p, i) => p === D.Y[i]).length, fp = pr.filter((p, i) => p && !D.Y[i]).length;
  S7.res = { net, D, acc: ok / D.Y.length, ok, tp, fp, recall: n1 ? tp / n1 : 0, n1, n: D.Y.length, nTrain1: Y.filter(v => v).length };
}
// 왼쪽: 경계와 점. 오른쪽 (좁으면 아래): 네 칸 = 답의 네 가지 경우의 수 (칸 2026-12-24)
// Left: boundary and points. Right (below when narrow): four tiles = counts of the four kinds of answer (tiles 2026-12-24)
const F7a = fig("cv7a", w => (w >= 640 ? 300 : 504), (ctx, w, h, c) => {
  const R7 = S7.res, { net, D } = R7, wide = w >= 640, fw = wide ? Math.round(w * 0.54) : w, fh = wide ? h : 280;
  const B = { l: 30, t: 24, w: fw - 40, h: fh - 34 }, R = equalRange(B, 2, 0.1, 0);
  drawField(ctx, c, B, R.xr, R.yr, (x, y) => net.probs([x, y]), { alpha: 0.35 });
  const A = axes(ctx, c, B, R.xr, R.yr, { xt: [], yt: [], grid: false });
  clipBox(ctx, B); drawPoints(ctx, c, A, D.X, D.Y, { r: 3 }); ctx.restore();
  panelTitle(ctx, c, tr(`많은 class ${R7.n - R7.n1}개 : 적은 class ${R7.n1}개${S7.over ? " (oversampling)" : ""}`, `common class ${R7.n - R7.n1} : rare class ${R7.n1}${S7.over ? " (oversampled)" : ""}`), B.l, 16);
  const T = wide ? { x: fw + 14, y: 30, w: w - fw - 28 } : { x: 14, y: fh + 26, w: w - 28 }, fn = R7.n1 - R7.tp, tn = R7.n - R7.n1 - R7.fp;
  panelTitle(ctx, c, tr("학습한 network의 답 (점 400개)", "The trained network's answers (400 points)"), T.x, T.y - 8);
  const tw = (T.w - 8) / 2, th = 50;
  [[R7.tp, tr("적은 class → 찾음", "rare → found"), c.ok], [fn, tr("적은 class → 놓침", "rare → missed"), c.fa], [R7.fp, tr("많은 class → false alarm", "common → false alarm"), c.miss], [tn, tr("많은 class → 맞힘", "common → right"), c.sig]].forEach(([v, s, col], k) => {
    const x = T.x + (k % 2) * (tw + 8), y = T.y + 4 + Math.floor(k / 2) * (th + 8);
    rrect(ctx, x, y, tw, th, 6, c.bg, col, 1.6);
    txt(ctx, String(v), x + 10, y + 24, { color: col, size: 18, w: "700", mono: true });
    txt(ctx, s, x + 10, y + 42, { color: c.ink, size: 11 });
  });
  const ly = T.y + 4 + 2 * (th + 8) + 18;
  txt(ctx, `accuracy = (${R7.tp} + ${tn}) / ${R7.n} = ${(100 * R7.ok / R7.n).toFixed(2)}%`, T.x, ly, { color: c.ink, size: 12, mono: true });
  txt(ctx, `recall = ${R7.tp} / (${R7.tp} + ${fn}) = ${Math.round(R7.recall * 100)}%`, T.x, ly + 20, { color: R7.recall < 0.6 ? c.fa : c.ok, size: 12, mono: true, w: "700" });
  txt(ctx, S7.over ? tr(`학습에 넣은 적은 class: ${R7.n1}개를 되풀이해 ${R7.nTrain1}개`, `rare class fed to training: ${R7.n1} repeated to ${R7.nTrain1}`) : tr(`학습에 넣은 적은 class: ${R7.n1}개 그대로`, `rare class fed to training: ${R7.n1} as they are`), T.x, ly + 42, { color: c.muted, size: 11 });
});
function upd7() {
  run7(); paint(F7a);
  const R = S7.res;
  $("r7").textContent = tr(`accuracy ${(100 * R.ok / R.n).toFixed(2)}% (${R.ok} / ${R.n}), 적은 class를 찾은 비율(recall) ${Math.round(R.recall * 100)}% (${R.tp} / ${R.n1})\n→ ${R.recall < 0.6 ? "accuracy는 높지만 적은 class를 많이 놓친다: \"전부 많은 class\"라고만 해도 accuracy가 높기 때문" : `적은 class를 대부분 찾는다. 대신 많은 class ${R.fp}개를 적은 class로 잘못 부른다`}`,
    `accuracy ${(100 * R.ok / R.n).toFixed(2)}% (${R.ok} / ${R.n}), share of the rare class found (recall) ${Math.round(R.recall * 100)}% (${R.tp} / ${R.n1})\n→ ${R.recall < 0.6 ? "accuracy is high but many of the rare class are missed: answering \"common\" every time already scores high" : `most of the rare class is found, but ${R.fp} common points are wrongly called rare`}`);
}
bindRange("i7m", "o7m", v => v + "%", v => { S7.minor = v; upd7(); });
bindSeg("g7o", v => { S7.over = v === "on"; upd7(); });
// augmentation 미리보기: 숫자 하나를 조금씩 움직이고 돌리고 noise를 넣는다
// Augmentation preview: shift, rotate and add noise to one digit, a little each time
const S7b = { seed: 5, i: 15 };
function augment(a, r) {
  const ang = (r.u() - 0.5) * 0.5, sc = 0.9 + r.u() * 0.2, dx = (r.u() - 0.5) * 4, dy = (r.u() - 0.5) * 4, noise = r.u() < 0.5 ? 0.15 : 0, o = new Array(784).fill(0), cs = Math.cos(ang), sn = Math.sin(ang);
  for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
    const u = ((x - 13.5 - dx) * cs + (y - 13.5 - dy) * sn) / sc + 13.5, v = (-(x - 13.5 - dx) * sn + (y - 13.5 - dy) * cs) / sc + 13.5, iu = Math.round(u), iv = Math.round(v);
    o[y * 28 + x] = iu >= 0 && iu < 28 && iv >= 0 && iv < 28 ? a[iv * 28 + iu] : 0;
    if (noise) o[y * 28 + x] = clamp(o[y * 28 + x] + noise * r.n(), 0, 1);
  }
  return o;
}
const F7b = fig("cv7b", w => (w >= 600 ? 130 : 230), (ctx, w, h, c) => {
  const a = sample28(S7b.i), r = makeRng(S7b.seed), n = w >= 600 ? 8 : 6, cell = Math.min(3.4, (w - 30 - (n + 1) * 10) / ((n + 1) * 28)), per = w >= 600 ? n + 1 : 4;
  panelTitle(ctx, c, tr("원래 1장 → 조금씩 바꾼 새 학습 그림", "1 original → slightly altered new training pictures"), 12, 16);
  for (let k = 0; k <= n; k++) { const img = k ? augment(a, r) : a, x = 12 + (k % per) * (28 * cell + 12), y = 28 + Math.floor(k / per) * (28 * cell + 12); drawImg(ctx, c, img, 28, 28, x, y, cell); if (!k) { ctx.strokeStyle = c.miss; ctx.lineWidth = 2; ctx.strokeRect(x - 2, y - 2, 28 * cell + 4, 28 * cell + 4); } }
});
$("b7aug").addEventListener("click", () => { S7b.seed++; paint(F7b); });

/* ================= 8절 / Section 8 ================= */
// 가장 좋은 model 남기기: dev accuracy가 가장 높았던 epoch의 weight를 저장. ▶ = epoch를 하나씩 재생하며 저장하는 순간을 표시 (재생 2026-12-24)
// Keep the best model: save the weights from the epoch with the highest dev accuracy. ▶ = replay epoch by epoch, marking each save (replay 2026-12-24)
const S8 = { ep: 40, timer: 0 };
const SAVES8 = (() => { let b = 0; return D8.ckpt.log.filter(r => (r[2] > b ? ((b = r[2]), true) : false)).map(r => r[0]); })();
const best8 = ep => { const s = SAVES8.filter(e => e <= ep); return D8.ckpt.log[s[s.length - 1] - 1]; };
const F8 = fig("cv8", 290, (ctx, w, h, c) => {
  const L = D8.ckpt.log.slice(0, S8.ep), best = best8(S8.ep), B = { l: 48, t: 30, w: w - 62, h: h - 84 };
  const A = axes(ctx, c, B, [0, 40], [0.6, 1], { xt: [0, 10, 20, 30, 40], yt: [[0.6, "60%"], [0.7, "70%"], [0.8, "80%"], [0.9, "90%"], [1, "100%"]], xlabel: "epoch" });
  panelTitle(ctx, c, tr("학습 1000장 · dev 5000장, 196-256-10", "1000 training · 5000 dev images, 196-256-10"), B.l, 16);
  line(ctx, L.map(r => [A.X(r[0]), A.Y(r[1])]), c.sig, 2); line(ctx, L.map(r => [A.X(r[0]), A.Y(r[2])]), c.miss, 2);
  // 저장한 순간 = 가로축 위의 초록 눈금 / save moments = green ticks on the x-axis
  SAVES8.filter(e => e <= S8.ep).forEach(e => { ctx.fillStyle = c.ok; ctx.beginPath(); ctx.moveTo(A.X(e), B.t + B.h - 9); ctx.lineTo(A.X(e) - 4, B.t + B.h - 1); ctx.lineTo(A.X(e) + 4, B.t + B.h - 1); ctx.closePath(); ctx.fill(); });
  line(ctx, [[A.X(best[0]), B.t], [A.X(best[0]), B.t + B.h]], c.ok, 1.6, [5, 4]); dot(ctx, A.X(best[0]), A.Y(best[2]), 6, c.ok, c.bg);
  const lab = tr(`best_state = epoch ${best[0]}, dev ${(best[2] * 100).toFixed(1)}%`, `best_state = epoch ${best[0]}, dev ${(best[2] * 100).toFixed(1)}%`), right = A.X(best[0]) > B.l + 230;
  txtBg(ctx, c, lab, A.X(best[0]) + (right ? -6 : 6), A.Y(best[2]) + 22, { color: c.ok, size: 11.5, w: "700", align: right ? "right" : "left" });
  txt(ctx, tr("▲ = dev가 지금까지 가장 좋아서 state_dict를 복사한 epoch", "▲ = epochs where dev was the best so far, so the state_dict was copied"), B.l, h - 6, { color: c.ok, size: 11 });
  if (L.length) {
    const last = L[L.length - 1];
    txtBg(ctx, c, tr("학습 accuracy", "training accuracy"), A.X(Math.max(last[0], 8)) - 4, A.Y(last[1]) - 8, { color: c.sig, size: 11.5, w: "700", align: "right" });
    txtBg(ctx, c, tr("dev accuracy", "dev accuracy"), A.X(Math.max(last[0], 8)) - 4, A.Y(last[2]) - 8, { color: c.miss, size: 11.5, w: "700", align: "right" });
  }
});
function upd8() {
  paint(F8);
  const r = D8.ckpt.log[S8.ep - 1], best = best8(S8.ep), saved = SAVES8.includes(S8.ep), s = SAVES8.filter(e => e <= S8.ep);
  $("r8").textContent = tr(`epoch ${S8.ep}: 학습 ${(r[1] * 100).toFixed(1)}%, dev ${(r[2] * 100).toFixed(2)}% → ${saved ? "지금까지 가장 좋다: state_dict를 복사한다" : `best (epoch ${best[0]}, ${(best[2] * 100).toFixed(2)}%)보다 높지 않다: 그대로 둔다`}\n복사한 epoch ${s.length}번: ${s.join(", ")}`,
    `epoch ${S8.ep}: train ${(r[1] * 100).toFixed(1)}%, dev ${(r[2] * 100).toFixed(2)}% → ${saved ? "best so far: copy the state_dict" : `not above the best (epoch ${best[0]}, ${(best[2] * 100).toFixed(2)}%): keep it as it is`}\n${s.length} copies so far, at epochs ${s.join(", ")}`);
  $("b8play").textContent = S8.timer ? tr("멈춤", "Pause") : tr("epoch 하나씩 ▶", "Epoch by epoch ▶");
}
$("b8play").addEventListener("click", () => {
  if (S8.timer) { stopRun(S8); upd8(); return; }
  if (S8.ep >= 40) S8.ep = 1;
  runSteps(S8, 40, () => { if (S8.ep >= 40) return false; S8.ep++; upd8(); }, 180, upd8); upd8();
});

/* ================= 공통: hidden neuron의 순서와 곱 그림 (2026-12-24) =================
   Shared: hidden-neuron order and the product picture (2026-12-24)
   neuron 순서 = 출력 layer로 가는 weight (W₂의 열)의 크기가 큰 순서. 3절 그림의 무늬 8개가 이 순서의 1~8번
   Neuron order = by the size of the weights to the output layer (columns of W₂). The 8 patterns of the section 3 figure are numbers 1–8 here */
const ORDER = Array.from({ length: 64 }, (_, j) => [Math.hypot(...W2.map(r => r[j])), j]).sort((a, b) => b[0] - a[0]).map(p => p[1]);
const r3 = v => Math.round(v * 1000) / 1000;
// hidden neuron j의 계산: s = Σ wᵢxᵢ, z = s + b, h = ReLU(z). 보이는 숫자(소수 셋째 자리)끼리 '='가 맞도록 반올림한 값으로 더한다
// Hidden neuron j: s = Σ wᵢxᵢ, z = s + b, h = ReLU(z). Added from the rounded parts so that the displayed '=' holds to 3 decimals
function neuron(x, j) { const s = r3(W1[j].reduce((a, w, i) => a + w * x[i], 0)), b = r3(B1[j]), z = r3(s + b); return { s, b, z, h: Math.max(0, z) }; }
// 칸 그림을 자리 함수로 그린다 (움직이는 칸). pos(i) → [열, 행] (실수 가능), 상자 밖은 잘라낸다
// Draw cells through a position function (for moving cells). pos(i) → [column, row] (may be fractional); clipped to the box
function drawCells(ctx, c, vals, pos, x0, y0, cell, o = {}) {
  const ink = rgb(c.ink), bg = rgb(c.bg), pc = rgb(c.sig), nc = rgb(c.fa), mx = o.max || Math.max(1e-9, ...vals.map(Math.abs));
  ctx.save(); ctx.beginPath(); ctx.rect(x0, y0, 14 * cell, 14 * cell); ctx.clip();
  ctx.fillStyle = c.bg; ctx.fillRect(x0, y0, 14 * cell, 14 * cell);
  ctx.globalAlpha = o.alpha === undefined ? 1 : o.alpha;
  vals.forEach((v, i) => {
    if (Math.abs(v) < 1e-6) return;
    const [cx, cy] = pos(i);
    ctx.fillStyle = o.div ? cssRGB(mixRGB(bg, v >= 0 ? pc : nc, Math.min(1, Math.abs(v) / mx))) : cssRGB(mixRGB(bg, ink, clamp(v / mx, 0, 1)));
    ctx.fillRect(x0 + cx * cell, y0 + cy * cell, Math.ceil(cell), Math.ceil(cell));
  });
  ctx.restore();
  ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.strokeRect(x0 - 0.5, y0 - 0.5, 14 * cell + 1, 14 * cell + 1);
}
const grid14 = i => [i % 14, Math.floor(i / 14)];

/* ================= 2절 둘째 그림: hidden neuron 하나 = 곱 196개의 합 (2026-12-24) =================
   Section 2, second figure: one hidden neuron = the sum of 196 products (2026-12-24)
   page 안의 학습한 network 그대로: 입력 x (14×14) × neuron의 weight → 곱 196개 → z, h. 64개를 다 구하면 출력 p
   The page's own trained network: input x (14×14) × the neuron's weights → 196 products → z, h. With all 64 done, the output p */
const S2b = { i: 7, k: 0, done: 64, timer: 0 };
const F2b = fig("cv2b", w => (w >= 640 ? 370 : 590), (ctx, w, h, c) => {
  const wide = w >= 640, x = pool14(sample28(S2b.i)), j = ORDER[S2b.k], wj = W1[j], pr = wj.map((v, i) => v * x[i]);
  const cell = Math.min(7, ((wide ? w * 0.6 : w) - 80) / 42), S = 14 * cell, gap = 28, y0 = 36, xs = [14, 14 + S + gap, 14 + 2 * (S + gap)];
  panelTitle(ctx, c, tr(`입력 x (숫자 ${SY[S2b.i]})`, `input x (digit ${SY[S2b.i]})`), xs[0], y0 - 12);
  drawImg(ctx, c, x, 14, 14, xs[0], y0, cell);
  txt(ctx, "×", xs[0] + S + gap / 2, y0 + S / 2 + 6, { color: c.muted, size: 18, align: "center" });
  panelTitle(ctx, c, tr(`neuron ${S2b.k + 1}의 weight`, `neuron ${S2b.k + 1}: weights`), xs[1], y0 - 12);
  drawImg(ctx, c, wj, 14, 14, xs[1], y0, cell, { div: true });
  txt(ctx, "=", xs[1] + S + gap / 2, y0 + S / 2 + 6, { color: c.muted, size: 18, align: "center" });
  panelTitle(ctx, c, tr("칸마다 곱 x·w", "product x·w per cell"), xs[2], y0 - 12);
  drawImg(ctx, c, pr, 14, 14, xs[2], y0, cell, { div: true });
  // 합과 ReLU / the sum and the ReLU
  const N = neuron(x, j), sx = wide ? xs[2] + S + 26 : 14, sy = wide ? y0 + 10 : y0 + S + 28, lh = 20;
  const lines = [[tr(`곱 196개의 합 = ${fx(N.s, 3)}`, `sum of 196 products = ${fx(N.s, 3)}`), c.ink], [tr(`+ bias b = ${paren(N.b, 3)}`, `+ bias b = ${paren(N.b, 3)}`), c.ink],
    [`z = ${fx(N.z, 3)}`, c.ink], [`h = ReLU(z) = ${fx(N.h, 3)}${N.z <= 0 ? tr("  (꺼짐)", "  (off)") : ""}`, N.z > 0 ? c.sig : c.muted]];
  if (wide) lines.forEach(([s, col], k) => txt(ctx, s, sx, sy + k * lh, { color: col, size: 12.5, w: k === 3 ? "700" : "400", mono: true }));
  else { txt(ctx, lines[0][0] + "  " + lines[1][0], sx, sy, { color: c.ink, size: 12, mono: true }); txt(ctx, lines[2][0] + "  →  " + lines[3][0], sx, sy + lh, { color: N.z > 0 ? c.sig : c.muted, size: 12, w: "700", mono: true }); }
  // 아래: hidden 64개의 h와 출력 확률 / below: the 64 h values and the output probabilities
  const H = ORDER.map(jj => neuron(x, jj).h), hm = Math.max(1e-9, ...H);
  const hb = wide ? { l: 14, t: y0 + S + 70, w: w * 0.56, h: h - (y0 + S + 70) - 26 } : { l: 14, t: sy + lh + 44, w: w - 28, h: 118 };
  panelTitle(ctx, c, tr(`hidden 64개의 값 h (계산한 것 ${S2b.done} / 64)`, `the 64 hidden values h (${S2b.done} / 64 computed)`), hb.l, hb.t - 12);
  const bw = hb.w / 64;
  for (let k = 0; k < 64; k++) {
    const x1 = hb.l + k * bw, on = k < S2b.done, hh = on ? H[k] / hm * (hb.h - 14) : 0;
    if (!on) { ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.strokeRect(x1 + 0.5, hb.t + hb.h - 14 - 6, Math.max(1, bw - 1.5), 6); continue; }
    ctx.fillStyle = k === S2b.k ? c.miss : c.sig; ctx.globalAlpha = k === S2b.k ? 1 : 0.6; ctx.fillRect(x1 + 0.5, hb.t + hb.h - 14 - hh, Math.max(1, bw - 1.5), Math.max(hh, 0.8)); ctx.globalAlpha = 1;
  }
  line(ctx, [[hb.l, hb.t + hb.h - 14], [hb.l + hb.w, hb.t + hb.h - 14]], c.muted, 1);
  [1, 16, 32, 48, 64].forEach(k => txt(ctx, String(k), hb.l + (k - 0.5) * bw, hb.t + hb.h, { color: c.muted, size: 10, align: "center", mono: true }));
  const pb = wide ? { l: hb.l + hb.w + 40, t: hb.t, w: w - (hb.l + hb.w + 40) - 14, h: hb.h + 4 } : { l: 14, t: hb.t + hb.h + 40, w: w - 28, h: h - (hb.t + hb.h + 40) - 6 };
  panelTitle(ctx, c, tr("출력: softmax 확률 p", "output: softmax probabilities p"), pb.l, pb.t - 12);
  if (S2b.done === 64) probBars(ctx, c, predict(x), pb, SY[S2b.i]);
  else txt(ctx, tr("64개를 다 구하면 나온다", "appears once all 64 are done"), pb.l + 4, pb.t + pb.h / 2, { color: c.muted, size: 11.5 });
});
function upd2b() {
  paint(F2b);
  const x = pool14(sample28(S2b.i)), N = neuron(x, ORDER[S2b.k]), p = predict(x), a = p.indexOf(Math.max(...p));
  const l1 = tr(`neuron ${S2b.k + 1}: 곱 196개의 합 ${fx(N.s, 3)} + bias ${paren(N.b, 3)} = z ${fx(N.z, 3)} → h = ReLU(z) = ${fx(N.h, 3)}`, `neuron ${S2b.k + 1}: sum of 196 products ${fx(N.s, 3)} + bias ${paren(N.b, 3)} = z ${fx(N.z, 3)} → h = ReLU(z) = ${fx(N.h, 3)}`);
  const l2 = S2b.done < 64 ? tr(`neuron ${S2b.done}개 계산함. 64개가 모두 같은 입력 196개를 자기 weight로 더한다 (fully-connected).`, `${S2b.done} neurons computed. All 64 add up the same 196 inputs, each with its own weights (fully-connected).`)
    : tr(`64개를 다 구했다 → 출력 점수 10개 = W₂h + b₂ → softmax → 답 ${a} (${Math.round(p[a] * 100)}%), 정답 ${SY[S2b.i]}`, `All 64 done → 10 output scores = W₂h + b₂ → softmax → answer ${a} (${Math.round(p[a] * 100)}%), true digit ${SY[S2b.i]}`);
  $("r2b").textContent = l1 + "\n" + l2;
  $("b2bplay").textContent = S2b.timer ? tr("멈춤", "Pause") : tr("64개 차례로 ▶", "All 64 in turn ▶");
}
function setK2b(k) { S2b.k = k; $("i2bk").value = k + 1; $("o2bk").textContent = String(k + 1); }
bindRange("i2bk", "o2bk", v => String(v), v => { stopRun(S2b); S2b.k = v - 1; if (S2b.done < S2b.k + 1) S2b.done = 64; upd2b(); });
$("b2bplay").addEventListener("click", () => {
  if (S2b.timer) { stopRun(S2b); upd2b(); return; }
  if (S2b.done >= 64) S2b.done = 0;
  runSteps(S2b, 64, () => { S2b.done++; setK2b(S2b.done - 1); upd2b(); if (S2b.done >= 64) return false; }, 90, upd2b); upd2b();
});
$("b2bnext").addEventListener("click", () => { S2b.i = (S2b.i + 3) % NS; upd2b(); });

/* ================= 4절 셋째 그림: 같은 neuron에서 섞기 vs 밀기 (2026-12-24) =================
   Section 4, third figure: scramble vs shift seen by one neuron (2026-12-24)
   섞기 = 사진과 weight를 같은 순서 PERM으로 섞는다 → 곱 196개는 자리만 바뀐다 → z 그대로
   밀기 = 사진만 오른쪽으로 2 px (= 14×14에서 1칸) 또는 4 px, weight는 그대로 → ink가 다른 weight 위로 → z가 바뀐다
   Scramble = shuffle the picture and the weights by the same order PERM → the 196 products only move → z unchanged
   Shift = only the picture moves right by 2 px (= 1 cell in 14×14) or 4 px, weights stay → ink lands on other weights → z changes */
const INV4 = (() => { const v = new Array(196); PERM.forEach((o, k) => { v[o] = k; }); return v; })();
const W1P = W1.map(row => PERM.map(o => row[o]));
const MODES4 = ["orig", "scr", "s2", "s4"], CELLS4 = { orig: 0, scr: 0, s2: 1, s4: 2 };
const S4c = { mode: "orig", prev: "orig", t: 1, raf: 0, i: 12, k: 0 };
function pos4c(mode, o, isW) {
  const [cc, r] = grid14(o);
  if (mode === "scr") return grid14(INV4[o]);
  return isW ? [cc, r] : [cc + CELLS4[mode], r];
}
function arr4c(mode) {
  // mode의 최종 배치: 사진 x, weight w (neuron 하나), network 답 p / the final layout in a mode: picture x, weights w (one neuron), network answer p
  const a = sample28(S4c.i), j = ORDER[S4c.k], x0 = pool14(a);
  if (mode === "scr") { const x = PERM.map(o => x0[o]), w = W1P[j]; return { x, w, p: predictW(x, W1P) }; }
  const x = mode === "orig" ? x0 : pool14(shifted(a, 2 * CELLS4[mode]));
  return { x, w: W1[j], p: predict(x) };
}
function predictW(x196, Wa) { const hh = Wa.map((row, j) => Math.max(0, row.reduce((s, w, i) => s + w * x196[i], B1[j]))); return softmaxV(W2.map((row, k) => row.reduce((s, w, jj) => s + w * hh[jj], B2[k]))); }
const z4c = A => r3(r3(A.w.reduce((s, w, i) => s + w * A.x[i], 0)) + r3(B1[ORDER[S4c.k]]));
const F4c = fig("cv4c", w => (w >= 700 ? 186 : 296), (ctx, w, h, c) => {
  const wide = w >= 700, j = ORDER[S4c.k], x0 = pool14(sample28(S4c.i)), w0 = W1[j], e = S4c.t < 1 ? 0.5 - 0.5 * Math.cos(Math.PI * S4c.t) : 1;
  const cell = wide ? Math.min(9, (w - 380) / 42) : Math.min(7.5, (w - 72) / 42), S = 14 * cell, gap = 26, y0 = 36, xs = [14, 14 + S + gap, 14 + 2 * (S + gap)];
  const lerp = (mode0, mode1, o, isW) => { const a = pos4c(mode0, o, isW), b = pos4c(mode1, o, isW); return [a[0] + (b[0] - a[0]) * e, a[1] + (b[1] - a[1]) * e]; };
  const names = { orig: tr("원래", "original"), scr: tr("섞기", "scrambled"), s2: tr("2 px 밀기", "shifted 2 px"), s4: tr("4 px 밀기", "shifted 4 px") };
  panelTitle(ctx, c, tr(`사진 x · ${names[S4c.mode]}`, `picture x · ${names[S4c.mode]}`), xs[0], y0 - 12);
  drawCells(ctx, c, x0, o => lerp(S4c.prev, S4c.mode, o, false), xs[0], y0, cell, { max: 1 });
  txt(ctx, "×", xs[0] + S + gap / 2, y0 + S / 2 + 6, { color: c.muted, size: 18, align: "center" });
  panelTitle(ctx, c, S4c.mode === "scr" ? tr("weight도 같은 순서로", "weights, same order") : tr(`neuron ${S4c.k + 1}의 weight`, `neuron ${S4c.k + 1} weights`), xs[1], y0 - 12);
  drawCells(ctx, c, w0, o => lerp(S4c.prev, S4c.mode, o, true), xs[1], y0, cell, { div: true });
  txt(ctx, "=", xs[1] + S + gap / 2, y0 + S / 2 + 6, { color: c.muted, size: 18, align: "center" });
  const A = arr4c(S4c.mode), O = arr4c("orig"), pr = A.w.map((v, i) => v * A.x[i]), mxp = Math.max(1e-9, ...O.w.map((v, i) => Math.abs(v * O.x[i])));
  panelTitle(ctx, c, tr("곱 x·w", "products x·w"), xs[2], y0 - 12);
  drawCells(ctx, c, pr, grid14, xs[2], y0, cell, { div: true, max: mxp, alpha: e });
  // 표: 네 가지의 z와 network의 답 / table: z and the network's answer in the four cases
  const tx = wide ? xs[2] + S + 30 : 14, ty = wide ? y0 + 4 : y0 + S + 34, colW = wide ? [0, 96, 186] : [0, 100, 196];
  txt(ctx, tr("사진", "picture"), tx + colW[0], ty, { color: c.muted, size: 11 }); txt(ctx, tr(`neuron ${S4c.k + 1}의 z`, `z of neuron ${S4c.k + 1}`), tx + colW[1], ty, { color: c.muted, size: 11 }); txt(ctx, tr("network 답", "network answer"), tx + colW[2], ty, { color: c.muted, size: 11 });
  MODES4.forEach((m, r) => {
    const B = arr4c(m), a = B.p.indexOf(Math.max(...B.p)), yy = ty + 24 + r * 24, cur = m === S4c.mode;
    if (cur) rrect(ctx, tx - 6, yy - 16, colW[2] + 116, 22, 5, c.sigwash, c.sig);
    txt(ctx, names[m], tx + colW[0], yy, { color: c.ink, size: 12, w: cur ? "700" : "400" });
    txt(ctx, fx(z4c(B), 3), tx + colW[1], yy, { color: c.ink, size: 12, mono: true, w: cur ? "700" : "400" });
    txt(ctx, `${a} (${Math.round(B.p[a] * 100)}%)`, tx + colW[2], yy, { color: a === SY[S4c.i] ? c.ok : c.fa, size: 12, mono: true, w: "700" });
  });
});
function upd4c() {
  paint(F4c);
  const A = arr4c(S4c.mode), O = arr4c("orig"), a = A.p.indexOf(Math.max(...A.p)), zo = fx(z4c(O), 3), z = fx(z4c(A), 3);
  const msg = {
    orig: tr(`원래 사진 × neuron ${S4c.k + 1}의 weight: z = ${zo}. 버튼으로 섞기와 밀기를 비교한다.`, `Original picture × neuron ${S4c.k + 1}'s weights: z = ${zo}. Use the buttons to compare scrambling and shifting.`),
    scr: tr(`사진과 weight를 같은 순서로 섞었다: 곱 196개는 자리만 바뀌고 값은 그대로 → z = ${z} (원래 ${zo}).\n→ 섞은 사진에 맞는 weight가 있으니, 섞은 사진으로 새로 학습해도 원래만큼 배울 수 있다.`, `Picture and weights shuffled in the same order: the 196 products only change places → z = ${z} (original ${zo}).\n→ Weights that suit the scrambled pictures exist, so training anew on scrambled pictures can learn just as well.`),
    s2: tr(`사진만 2 px (14 × 14에서 1칸) 밀고 weight는 그대로: ink가 다른 weight 위로 간다 → z = ${z} (원래 ${zo}).\nnetwork 답 ${a} (정답 ${SY[S4c.i]}).`, `Only the picture moves 2 px (1 cell in 14 × 14), the weights stay: the ink lands on other weights → z = ${z} (original ${zo}).\nNetwork answer ${a} (true digit ${SY[S4c.i]}).`),
    s4: tr(`사진만 4 px (2칸) 밀고 weight는 그대로 → z = ${z} (원래 ${zo}).\nnetwork 답 ${a} (정답 ${SY[S4c.i]}). 다른 neuron의 z도 바뀐다.`, `Only the picture moves 4 px (2 cells), the weights stay → z = ${z} (original ${zo}).\nNetwork answer ${a} (true digit ${SY[S4c.i]}). The z of the other neurons changes too.`)
  }[S4c.mode];
  $("r4c").textContent = msg;
}
function go4c(m) {
  cancelAnimationFrame(S4c.raf); S4c.prev = S4c.mode === m ? "orig" : S4c.mode; S4c.mode = m; S4c.t = 0;
  if (reduceMotion) { S4c.t = 1; upd4c(); return; }
  const t0 = performance.now(), tick = now => { S4c.t = Math.min(1, (now - t0) / 900); paint(F4c); if (S4c.t < 1) S4c.raf = requestAnimationFrame(tick); else upd4c(); };
  S4c.raf = requestAnimationFrame(tick); upd4c();
}
bindSeg("g4c", v => go4c(v));
$("b4cn").addEventListener("click", () => { S4c.k = (S4c.k + 1) % 8; S4c.prev = S4c.mode; S4c.t = 1; upd4c(); });
$("b4ci").addEventListener("click", () => { S4c.i = (S4c.i + 3) % NS; S4c.prev = S4c.mode; S4c.t = 1; upd4c(); });

/* ================= 6절 둘째 그림: Dataset → DataLoader → batch tensor (2026-12-24) =================
   Section 6, second figure: Dataset → DataLoader → batch tensor (2026-12-24)
   이 page의 시험 숫자 30장을 Dataset으로, batch_size = 8, shuffle = True. ds[i]를 하나씩 불러 펼친 196칸을 줄로 쌓는다
   The page's 30 test digits as a Dataset, batch_size = 8, shuffle = True. Each ds[i] is fetched and its unrolled 196 cells stacked as a row */
const BS6 = 8, NB6 = Math.ceil(NS / BS6), TH6 = Array.from({ length: NS }, (_, i) => pool14(sample28(i)));
const S6b = { ep: 1, order: shuffled(NS, makeRng(601)), b: 0, n: BS6, timer: 0 };
const size6 = b => Math.min(BS6, NS - b * BS6), batch6 = () => S6b.order.slice(S6b.b * BS6, S6b.b * BS6 + size6(S6b.b));
const F6b = fig("cv6b", w => (w >= 640 ? 350 : 420), (ctx, w, h, c) => {
  const wide = w >= 640, per = wide ? 15 : 10, tc = Math.min(2.6, (w - 28) / per / 17), T = 14 * tc, sxp = (w - 28) / per, rows = Math.ceil(NS / per), ty0 = 34;
  const cur = batch6(), got = cur.slice(0, S6b.n), done = new Set(S6b.order.slice(0, S6b.b * BS6));
  panelTitle(ctx, c, tr(`① ds = Digits(X, y): len(ds) = ${NS} (이 page의 시험 숫자)`, `① ds = Digits(X, y): len(ds) = ${NS} (this page's test digits)`), 14, 18);
  const tpos = i => [14 + (i % per) * sxp + (sxp - T) / 2, ty0 + Math.floor(i / per) * (T + 20)];
  for (let i = 0; i < NS; i++) {
    const [x, y] = tpos(i), isGot = got.includes(i);
    ctx.save(); ctx.globalAlpha = done.has(i) ? 0.28 : 1;
    drawImg(ctx, c, TH6[i], 14, 14, x, y, tc, { frame: !isGot });
    if (isGot) { ctx.strokeStyle = c.miss; ctx.lineWidth = 2; ctx.strokeRect(x - 1.5, y - 1.5, T + 3, T + 3); }
    txt(ctx, String(i), x + T / 2, y + T + 12, { color: isGot ? c.miss : c.muted, size: 10, align: "center", mono: true, w: isGot ? "700" : "400" });
    ctx.restore();
  }
  const by = ty0 + rows * (T + 20) + (wide ? 34 : 50), sz = size6(S6b.b);
  // 좁은 화면에서는 제목을 두 줄로 / two title lines on narrow screens
  const t1 = `② DataLoader(ds, batch_size=${BS6}, shuffle=True)`, t2 = tr(`epoch ${S6b.ep}, batch ${S6b.b + 1}/${NB6}: ds[i]를 하나씩 불러 줄로 쌓는다`, `epoch ${S6b.ep}, batch ${S6b.b + 1}/${NB6}: fetch ds[i] one by one, stack as rows`);
  if (wide) panelTitle(ctx, c, `${t1} · ${t2}`, 14, by - 14);
  else { panelTitle(ctx, c, t1, 14, by - 30); txt(ctx, t2, 14, by - 13, { color: c.ink, size: 11.5 }); }
  const lx = 66, rx = w - 64, cw = (rx - lx) / 196, rh = Math.min(16, (h - by - 30) / BS6);
  for (let r = 0; r < BS6; r++) {
    const yy = by + r * rh;
    if (r < got.length) {
      const i = got[r], v = TH6[i], ink = rgb(c.ink), bg = rgb(c.bg);
      txt(ctx, `ds[${i}]`, lx - 6, yy + rh * 0.72, { color: r === got.length - 1 ? c.miss : c.muted, size: 10.5, align: "right", mono: true });
      for (let k = 0; k < 196; k++) { ctx.fillStyle = cssRGB(mixRGB(bg, ink, clamp(v[k], 0, 1))); ctx.fillRect(lx + k * cw, yy, Math.ceil(cw), rh - 2); }
      txt(ctx, String(SY[i]), rx + 14, yy + rh * 0.72, { color: c.ink, size: 11, mono: true, w: "700" });
    } else if (r < sz) { ctx.strokeStyle = c.line; ctx.setLineDash([3, 3]); ctx.strokeRect(lx + 0.5, yy + 0.5, rx - lx - 1, rh - 3); ctx.setLineDash([]); }
  }
  ctx.strokeStyle = c.line; ctx.strokeRect(lx - 0.5, by - 0.5, rx - lx + 1, sz * rh - 1);
  txt(ctx, tr(`xb.shape = [${got.length}, 196]  (한 줄 = 펼친 숫자 하나)`, `xb.shape = [${got.length}, 196]  (one row = one unrolled digit)`), lx, by + sz * rh + 14, { color: c.sig, size: 11.5, w: "600", mono: true });
  if (wide) txt(ctx, "yb", rx + 14, by - 4, { color: c.muted, size: 10.5, mono: true });
  else txt(ctx, "yb", rx + 14, by + sz * rh + 14, { color: c.muted, size: 10.5, mono: true });
});
function upd6b() {
  paint(F6b);
  const cur = batch6(), got = cur.slice(0, S6b.n), ys = got.map(i => SY[i]);
  $("r6b").textContent = tr(`epoch ${S6b.ep}, batch ${S6b.b + 1}/${NB6}: 섞은 번호 [${got.join(", ")}] → ds[i] (__getitem__)를 ${got.length}번 → 쌓으면 xb.shape = [${got.length}, 196], yb = [${ys.join(", ")}]\n${NS} = ${BS6} × ${NB6 - 1} + ${NS - BS6 * (NB6 - 1)} → batch ${NB6}개, 마지막 batch는 ${NS - BS6 * (NB6 - 1)}개. 흐린 숫자 = 이번 epoch에서 이미 쓴 것.`,
    `epoch ${S6b.ep}, batch ${S6b.b + 1}/${NB6}: shuffled indices [${got.join(", ")}] → ds[i] (__getitem__) ${got.length} times → stacked: xb.shape = [${got.length}, 196], yb = [${ys.join(", ")}]\n${NS} = ${BS6} × ${NB6 - 1} + ${NS - BS6 * (NB6 - 1)} → ${NB6} batches, the last holds ${NS - BS6 * (NB6 - 1)}. Faded digits = already used this epoch.`);
  $("b6bnext").textContent = S6b.timer ? tr("바로 채우기", "Fill now") : tr("다음 batch ▶", "Next batch ▶");
}
$("b6bnext").addEventListener("click", () => {
  if (S6b.timer) { stopRun(S6b); S6b.n = size6(S6b.b); upd6b(); return; }
  if (S6b.n >= size6(S6b.b)) {
    if (S6b.b === NB6 - 1) { S6b.ep++; S6b.order = shuffled(NS, makeRng(600 + S6b.ep)); S6b.b = 0; } else S6b.b++;
    S6b.n = 0;
  }
  runSteps(S6b, BS6, () => { S6b.n++; upd6b(); if (S6b.n >= size6(S6b.b)) return false; }, 220, upd6b); upd6b();
});

/* ================= 7절 셋째 그림: label을 지키는 변형인가? (2026-12-24) =================
   Section 7, third figure: does the transformation keep the label? (2026-12-24)
   돌린 숫자를 2절처럼 가운데 맞춰 network에 넣는다. network의 답 = "아직 그 숫자로 보이나"를 재는 대신
   The rotated digit is centred as in section 2 and fed to the network. Its answer stands in for "does it still look like that digit?" */
const S7c = { i: 19, deg: 0 };
function rotate28(a, deg) {
  // + = 시계 반대 방향. 칸마다 원래 사진의 자리로 되돌려 가까운 4칸을 섞는다 (bilinear)
  // + = counterclockwise. Each cell maps back into the original picture and mixes the 4 nearest cells (bilinear)
  const t = deg * Math.PI / 180, cs = Math.cos(t), sn = Math.sin(t), o = new Array(784).fill(0), g = (yy, xx) => (yy >= 0 && yy < 28 && xx >= 0 && xx < 28 ? a[yy * 28 + xx] : 0);
  for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
    const dx = x - 13.5, dy = y - 13.5, u = 13.5 + cs * dx - sn * dy, v = 13.5 + sn * dx + cs * dy, iu = Math.floor(u), iv = Math.floor(v), fu = u - iu, fv = v - iv;
    o[y * 28 + x] = g(iv, iu) * (1 - fu) * (1 - fv) + g(iv, iu + 1) * fu * (1 - fv) + g(iv + 1, iu) * (1 - fu) * fv + g(iv + 1, iu + 1) * fu * fv;
  }
  return o;
}
const F7c = fig("cv7c", w => (w >= 640 ? 220 : 420), (ctx, w, h, c) => {
  const wide = w >= 640, a = sample28(S7c.i), ra = rotate28(a, S7c.deg), x = pool14(prep(ra)), p = predict(x);
  const cell = wide ? Math.min(4.4, (w * 0.5 - 70) / 56) : Math.min(4.4, (w - 70) / 56), S = 28 * cell, y0 = 36;
  panelTitle(ctx, c, tr(`원래 (label ${SY[S7c.i]})`, `original (label ${SY[S7c.i]})`), 14, y0 - 12);
  drawImg(ctx, c, a, 28, 28, 14, y0, cell);
  const x2 = 14 + S + 40;
  arrowS(ctx, 14 + S + 8, y0 + S / 2, x2 - 8, y0 + S / 2, c.muted, 1.4, 6);
  panelTitle(ctx, c, tr(`${S7c.deg}° 돌림`, `rotated ${S7c.deg}°`), x2, y0 - 12);
  drawImg(ctx, c, ra, 28, 28, x2, y0, cell);
  const B = wide ? { l: x2 + S + 40, t: y0 + 6, w: w - (x2 + S + 40) - 14, h: S - 6 } : { l: 14, t: y0 + S + 44, w: w - 28, h: h - (y0 + S + 44) - 40 };
  panelTitle(ctx, c, tr("network의 답 (가운데 맞춘 뒤)", "network's answer (after centring)"), B.l, B.t - 12);
  probBars(ctx, c, p, B, SY[S7c.i]);
  const k = p.indexOf(Math.max(...p)), keep = k === SY[S7c.i];
  txtBg(ctx, c, keep ? tr(`→ 아직 ${SY[S7c.i]}: label을 지킨다`, `→ still a ${SY[S7c.i]}: label kept`) : tr(`→ ${k}로 읽힌다: label이 바뀐다`, `→ read as ${k}: the label changes`), wide ? B.l : 14, wide ? y0 + S + 26 : h - 12, { color: keep ? c.ok : c.fa, size: 12.5, w: "700" });
});
function upd7c() {
  paint(F7c);
  const p = predict(pool14(prep(rotate28(sample28(S7c.i), S7c.deg)))), k = p.indexOf(Math.max(...p)), L = SY[S7c.i];
  $("r7c").textContent = tr(`label ${L}인 숫자를 ${S7c.deg}° 돌림 → network의 답 ${k} (${Math.round(p[k] * 100)}%)\n→ ${k === L ? "label이 그대로다: 이 변형으로 만든 그림은 학습 예제로 써도 된다" : `${L}이 아니라 ${k}로 보인다: label이 바뀌는 변형은 augmentation으로 쓰면 안 된다`}`,
    `digit with label ${L} rotated ${S7c.deg}° → network answer ${k} (${Math.round(p[k] * 100)}%)\n→ ${k === L ? "the label holds: pictures made this way can serve as training examples" : `it looks like a ${k}, not a ${L}: a transformation that changes the label must not be used for augmentation`}`);
}
bindRange("i7r", "o7r", v => v + "°", v => { S7c.deg = v; upd7c(); });
bindSeg("g7c", v => { S7c.i = +v; upd7c(); });

/* ================= 8절 둘째 그림: model과 data는 같은 device에 (2026-12-24) =================
   Section 8, second figure: the model and the data on the same device (2026-12-24) */
const S8b = { net: "cpu", xb: "cpu", ran: false, pos: { net: 0, xb: 0 }, raf: { net: 0, xb: 0 } };
const MULS8 = 64 * (196 * 64 + 64 * 10);
const F8b = fig("cv8b", w => (w >= 600 ? 230 : 350), (ctx, w, h, c) => {
  const wide = w >= 600, bw = wide ? (w - 60) / 2 : w - 28, bh = wide ? h - 50 : (h - 90) / 2;
  const box = k => (wide ? { x: 14 + k * (bw + 32), y: 30 } : { x: 14, y: 30 + k * (bh + 26) });
  [[0, tr("CPU (보통 memory)", "CPU (ordinary memory)"), c.line], [1, tr("GPU: \"cuda\" (graphics card memory)", "GPU: \"cuda\" (graphics card memory)"), c.ok]].forEach(([k, s, st]) => {
    const B = box(k); rrect(ctx, B.x, B.y, bw, bh, 10, k ? c.okwash : c.wash, st, 1.4);
    txt(ctx, s, B.x + 12, B.y + 20, { color: k ? c.ok : c.ink, size: 12.5, w: "700" });
  });
  const chip = (name, label, row, col) => {
    const t = S8b.pos[name], B0 = box(0), B1 = box(1), cx = B0.x + (B1.x - B0.x) * t, cy = B0.y + (B1.y - B0.y) * t;
    const x = cx + 14, y = cy + 34 + row * 40, cwid = Math.min(bw - 28, 250);
    rrect(ctx, x, y, cwid, 30, 6, c.bg, col, 1.6);
    txt(ctx, label, x + 10, y + 19, { color: c.ink, size: 11.5, mono: true });
  };
  chip("net", tr("net: weight 13,258개", "net: 13,258 weights"), 0, c.sig);
  chip("xb", tr("xb: batch 64장 × 196", "xb: batch of 64 × 196"), 1, c.miss);
  if (S8b.ran) {
    const ok = S8b.net === S8b.xb, s = ok ? tr(`net(xb) OK: ${S8b.net}에서 곱셈 ${commas(MULS8)}번`, `net(xb) OK: ${commas(MULS8)} multiplications on ${S8b.net}`) : "RuntimeError: Expected all tensors to be on the same device …";
    txtBg(ctx, c, s, 14, h - 8, { color: ok ? c.ok : c.fa, size: 12, w: "700", mono: !ok });
  }
});
function upd8b() {
  paint(F8b);
  const ok = S8b.net === S8b.xb;
  $("r8b").textContent = tr(`net = net.to("${S8b.net}")   xb = xb.to("${S8b.xb}")\n`, `net = net.to("${S8b.net}")   xb = xb.to("${S8b.xb}")\n`) + (S8b.ran
    ? (ok ? tr(`→ net(xb) 계산 OK. 둘 다 ${S8b.net}에 있다. batch 64장이면 곱셈 64 × 13,184 = ${commas(MULS8)}번이고, GPU는 이것들을 한꺼번에 나눠 한다.`, `→ net(xb) runs. Both sit on ${S8b.net}. A batch of 64 needs 64 × 13,184 = ${commas(MULS8)} multiplications, and a GPU shares them out all at once.`)
      : tr("→ 오류: net과 xb가 다른 device에 있다. 둘을 같은 device로 옮겨야 계산한다.", "→ Error: net and xb are on different devices. Move both to the same device before computing."))
    : tr("→ net(xb) 계산 버튼을 누른다.", "→ Press the net(xb) button."));
}
function move8b(name, v) {
  // chip마다 따로 움직인다 (둘을 연달아 눌러도 앞의 것이 멈추지 않게)
  // each chip animates on its own (pressing both in a row does not stop the first)
  S8b[name] = v; S8b.ran = false; cancelAnimationFrame(S8b.raf[name]);
  const to = v === "cuda" ? 1 : 0, from = S8b.pos[name];
  if (reduceMotion) { S8b.pos[name] = to; upd8b(); return; }
  const t0 = performance.now(), tick = now => { const t = Math.min(1, (now - t0) / 500); S8b.pos[name] = from + (to - from) * (0.5 - 0.5 * Math.cos(Math.PI * t)); paint(F8b); if (t < 1) S8b.raf[name] = requestAnimationFrame(tick); else upd8b(); };
  S8b.raf[name] = requestAnimationFrame(tick); upd8b();
}
bindSeg("g8n", v => move8b("net", v));
bindSeg("g8x", v => move8b("xb", v));
$("b8run").addEventListener("click", () => { S8b.ran = true; upd8b(); });

// 처음 그리기
// First paint
upd1(); upd2(); upd2b(); paint(F3); paint(F4a); upd4c(); upd4b(); upd5(); upd6(); upd6b(); upd7(); paint(F7b); upd7c(); upd8(); upd8b();
repaintAll();
