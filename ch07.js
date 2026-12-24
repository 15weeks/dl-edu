/* 7장 그림과 조작. 한글판(ch07-optimizers-KR.html)과 영어판(ch07-optimizers.html)이 같이 쓴다
   Chapter 7 figures and interactions, shared by the Korean and English pages */
"use strict";

// 2D 함수 위에서 optimizer 한 종류로 n걸음. 반환 = 지나간 점들
// n steps of one optimizer on a 2D function. Returns the points visited
function optPath(name, grad, start, lr, n, o = {}) {
  const b1 = o.beta === undefined ? 0.9 : o.beta, b2 = 0.999, rho = 0.9, eps = 1e-8;
  let w = start.slice(), m = [0, 0], v = [0, 0]; const P = [w.slice()];
  for (let t = 1; t <= n; t++) {
    const g = grad(w);
    if (name === "sgd") w = w.map((x, i) => x - lr * g[i]);
    else if (name === "momentum") { m = m.map((x, i) => b1 * x + g[i]); w = w.map((x, i) => x - lr * m[i]); }
    else if (name === "rmsprop") { v = v.map((x, i) => rho * x + (1 - rho) * g[i] * g[i]); w = w.map((x, i) => x - lr * g[i] / (Math.sqrt(v[i]) + eps)); }
    else { m = m.map((x, i) => b1 * x + (1 - b1) * g[i]); v = v.map((x, i) => b2 * x + (1 - b2) * g[i] * g[i]); w = w.map((x, i) => x - lr * (m[i] / (1 - b1 ** t)) / (Math.sqrt(v[i] / (1 - b2 ** t)) + eps)); }
    if (!w.every(isFinite) || Math.abs(w[0]) > 1e3 || Math.abs(w[1]) > 1e3) break;
    P.push(w.slice());
  }
  return P;
}
const OPT_COL = c => ({ sgd: c.muted, momentum: c.sig, rmsprop: c.ok, adam: c.miss });
const OPT_NAME = { sgd: "SGD", momentum: "momentum", rmsprop: "RMSprop", adam: "Adam" };
function pathOnMap(ctx, A, P, col, w = 2) { line(ctx, P.map(p => [A.X(p[0]), A.Y(p[1])]), col, w); }
// 세로 축 이름: 90° 돌려 쓴다 (2026-12-24) / vertical axis name, rotated 90° (2026-12-24)
function yLabel1(ctx, c, s, x, y) { ctx.save(); ctx.translate(x, y); ctx.rotate(-Math.PI / 2); txt(ctx, s, 0, 0, { color: c.muted, size: 11.5, align: "center" }); ctx.restore(); }

/* ================= 1절 / Section 1 ================= */
// mini-batch gradient의 흔들림: 왼쪽 = batch마다 다른 gradient (점), 전체 gradient (화살표). 오른쪽 = 3 epoch 동안의 경로
// The wobble of mini-batch gradients: left = gradients of different batches (dots) and the full gradient (arrow). Right = the path over 3 epochs
const R1 = makeRng(8), N1 = 256, X1 = [], Y1 = [];
for (let i = 0; i < N1; i++) { const a = R1.n(), b = R1.n(); X1.push([a, b]); Y1.push(1.5 * a - 0.5 * b + 0.5 * R1.n()); }
function grad1(w, idx) { let g0 = 0, g1 = 0; idx.forEach(i => { const e = w[0] * X1[i][0] + w[1] * X1[i][1] - Y1[i]; g0 += 2 * e * X1[i][0]; g1 += 2 * e * X1[i][1]; }); return [g0 / idx.length, g1 / idx.length]; }
const ALL1 = [...Array(N1).keys()], loss1 = w => meanOf(ALL1.map(i => (w[0] * X1[i][0] + w[1] * X1[i][1] - Y1[i]) ** 2));
const S1 = { B: 8, cloud: null, path: null, seed: 1 };
function comp1() {
  const r = makeRng(S1.seed), w0 = [-0.5, 1];
  S1.cloud = Array.from({ length: 80 }, () => grad1(w0, shuffled(N1, r).slice(0, S1.B)));   // 중복 없이 B개 / B samples without repeats
  let w = [-0.5, 1]; const P = [w.slice()];
  for (let ep = 0; ep < 3; ep++) { const ord = shuffled(N1, r); for (let s = 0; s < N1; s += S1.B) { const g = grad1(w, ord.slice(s, s + S1.B)); w = [w[0] - 0.05 * g[0], w[1] - 0.05 * g[1]]; P.push(w.slice()); } }
  S1.path = P;
}
const F1 = fig("cv1", w => (stacked(w, 270, 2, 28) ? 600 : 310), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 270), gfull = grad1([-0.5, 1], ALL1);
  {
    const p = P[0], side = Math.min(p.w - 50, p.h - 60), B = { l: p.x + 40, t: p.y + 30, w: side, h: side }, R = [-9, 3], Ry = [-4, 8];
    const A = axes(ctx, c, B, R, Ry, { xt: [-8, -4, 0], yt: [-4, 0, 4, 8], xlabel: "∂L/∂w₁" });
    yLabel1(ctx, c, "∂L/∂w₂", B.l - 30, B.t + B.h / 2);
    panelTitle(ctx, c, tr(`batch ${S1.B}개로 잰 gradient 80번`, `80 gradients from batches of ${S1.B}`), B.l, p.y + 14);
    clipBox(ctx, B); S1.cloud.forEach(g => { ctx.globalAlpha = 0.55; dot(ctx, A.X(g[0]), A.Y(g[1]), 3, c.sig); ctx.globalAlpha = 1; }); ctx.restore();
    arrow(ctx, A.X(0), A.Y(0), A.X(gfull[0]), A.Y(gfull[1]), c.fa, 2.6);
    txtBg(ctx, c, tr("전체 data의 gradient", "full-data gradient"), A.X(gfull[0]) + 8, A.Y(gfull[1]) - 8, { color: c.fa, size: 11.5, w: "700" });
  }
  {
    const p = P[1], side = Math.min(p.w - 50, p.h - 60), B = { l: p.x + 40, t: p.y + 30, w: side, h: side }, R = [-1, 2.2], Ry = [-1.6, 1.6];
    contour(ctx, c, B, (a, b) => loss1([a, b]), R, Ry, "ch7mb");
    const A = axes(ctx, c, B, R, Ry, { xt: [-1, 0, 1, 2], yt: [-1, 0, 1], grid: false });
    panelTitle(ctx, c, tr(`3 epoch의 경로 (${S1.path.length - 1}걸음)`, `Path over 3 epochs (${S1.path.length - 1} steps)`), B.l, p.y + 14);
    clipBox(ctx, B); pathOnMap(ctx, A, S1.path, c.miss, S1.B === 1 ? 1 : 1.8); ctx.restore();
    dot(ctx, A.X(-0.5), A.Y(1), 5, c.ink);
  }
});
function upd1() {
  comp1(); paint(F1);
  const gf = grad1([-0.5, 1], ALL1), sd = Math.sqrt(meanOf(S1.cloud.map(g => (g[0] - gf[0]) ** 2 + (g[1] - gf[1]) ** 2))), end = S1.path[S1.path.length - 1];
  $("r1").textContent = tr(`batch ${S1.B}개: epoch마다 ${Math.ceil(N1 / S1.B)}걸음, gradient의 흔들림 = √(전체 gradient와의 거리²의 평균) ≈ ${fx(sd)}\n3 epoch 뒤 w ≈ (${fx(end[0])}, ${fx(end[1])}), loss ${fx(loss1(end), 3)}   (가장 좋은 w ≈ (1.5, −0.5))`,
    `batch of ${S1.B}: ${Math.ceil(N1 / S1.B)} steps per epoch, wobble of the gradient = √(mean squared distance from the full gradient) ≈ ${fx(sd)}\nafter 3 epochs w ≈ (${fx(end[0])}, ${fx(end[1])}), loss ${fx(loss1(end), 3)}   (best w ≈ (1.5, −0.5))`);
}
bindSeg("g1b", v => { S1.B = +v; upd1(); });
$("b1seed").addEventListener("click", () => { S1.seed++; upd1(); });

/* ================= 2절 / Section 2 ================= */
// 길쭉한 골짜기 f = (x² + 50y²)/2: SGD는 지그재그, momentum은 속도를 쌓아 빨리 간다
// A long valley f = (x² + 50y²)/2: SGD zigzags, momentum builds up speed
const fV = w => (w[0] ** 2 + 50 * w[1] ** 2) / 2, gV = w => [w[0], 50 * w[1]];
const S2 = { beta: 0.8, lr: 0.035, n: 40 };
const F2 = fig("cv2", w => Math.round(clamp(w * 0.45, 230, 340)) + 40, (ctx, w, h, c) => {
  const B = { l: 40, t: 14, w: w - 56, h: h - 44 }, R = equalRange(B, 2, -1.5);
  contour(ctx, c, B, (a, b) => fV([a, b]), R.xr, R.yr, "valley");
  const A = axes(ctx, c, B, R.xr, R.yr, { xt: intTicks(R.xr), yt: [-2, -1, 0, 1, 2], grid: false });
  const ps = optPath("sgd", gV, [-4.5, 1], S2.lr, S2.n), pm = optPath("momentum", gV, [-4.5, 1], S2.lr, S2.n, { beta: S2.beta });
  clipBox(ctx, B); pathOnMap(ctx, A, ps, c.muted, 2); pathOnMap(ctx, A, pm, c.sig, 2.4); ctx.restore();
  ps.forEach(p => dot(ctx, A.X(p[0]), A.Y(p[1]), 2, c.muted)); pm.forEach(p => dot(ctx, A.X(p[0]), A.Y(p[1]), 2.4, c.sig));
  dot(ctx, A.X(0), A.Y(0), 5, c.ok); dot(ctx, A.X(-4.5), A.Y(1), 5, c.ink);
  txtBg(ctx, c, tr(`회색 = SGD, 파랑 = momentum (β = ${fx(S2.beta, 2)}), 둘 다 η = ${fx(S2.lr, 3)}, ${S2.n}걸음`, `grey = SGD, blue = momentum (β = ${fx(S2.beta, 2)}), both η = ${fx(S2.lr, 3)}, ${S2.n} steps`), B.l + 6, B.t + 14, { color: c.ink, size: 11 });
});
function upd2() {
  paint(F2);
  const ps = optPath("sgd", gV, [-4.5, 1], S2.lr, S2.n), pm = optPath("momentum", gV, [-4.5, 1], S2.lr, S2.n, { beta: S2.beta });
  const a = ps[ps.length - 1], b = pm[pm.length - 1];
  // β = 0이면 SGD와 같다; 10배 넘게 낮으면 큰 이점; 조금 낮으면 작은 이점; 높으면 출렁임
  // β = 0 equals SGD; over 10× lower = big gain; slightly lower = small gain; higher = swaying
  const why = S2.beta === 0 ? tr("β = 0이면 v = g라 SGD와 똑같다", "with β = 0, v = g, so it is exactly SGD")
    : fV(b) < fV(a) / 10 ? tr("momentum이 긴 방향으로 속도를 쌓아 훨씬 멀리 갔다", "momentum built up speed along the long direction and got much further")
    : fV(b) < fV(a) ? tr("이점이 작다: β가 작으면 속도가 덜 쌓이고, 크면 y 방향으로 출렁인다", "the gain is small: a small β builds up little speed, a large one sways along y")
    : tr("β가 너무 커서 y 방향으로 출렁여 SGD보다 나쁘다", "β is too large: it sways along y and ends worse than SGD");
  $("r2").textContent = tr(`${S2.n}걸음 뒤 loss:  SGD ${sci(fV(a))}  (x ≈ ${fx(a[0])})   momentum ${sci(fV(b))}  (x ≈ ${fx(b[0])})\n→ ${why}`,
    `loss after ${S2.n} steps:  SGD ${sci(fV(a))}  (x ≈ ${fx(a[0])})   momentum ${sci(fV(b))}  (x ≈ ${fx(b[0])})\n→ ${why}`);
}
bindRange("i2b", "o2b", v => fx(v, 2), v => { S2.beta = v; upd2(); });

/* ================= 3절 / Section 3 ================= */
// 같은 골짜기에서 RMSprop과 Adam: 방향마다 걸음 크기를 gradient의 크기로 나눠 맞춘다
// RMSprop and Adam in the same valley: each direction's step is divided by that direction's gradient size
const S3 = { n: 40 };
const F3 = fig("cv3", w => Math.round(clamp(w * 0.45, 230, 340)) + 40, (ctx, w, h, c) => {
  const B = { l: 40, t: 14, w: w - 56, h: h - 44 }, R = equalRange(B, 2, -1.5), col = OPT_COL(c);
  contour(ctx, c, B, (a, b) => fV([a, b]), R.xr, R.yr, "valley");
  const A = axes(ctx, c, B, R.xr, R.yr, { xt: intTicks(R.xr), yt: [-2, -1, 0, 1, 2], grid: false });
  const runs = [["sgd", 0.035], ["rmsprop", 0.2], ["adam", 0.2]];
  clipBox(ctx, B); runs.forEach(([k, lr]) => pathOnMap(ctx, A, optPath(k, gV, [-4.5, 1], lr, S3.n), col[k], 2.2)); ctx.restore();
  runs.forEach(([k, lr]) => optPath(k, gV, [-4.5, 1], lr, S3.n).forEach(p => dot(ctx, A.X(p[0]), A.Y(p[1]), 2.2, col[k])));
  dot(ctx, A.X(0), A.Y(0), 5, c.ink);
  let y = B.t + 14; runs.forEach(([k, lr]) => { txtBg(ctx, c, `${OPT_NAME[k]} (η ${lr})`, B.l + 6, y, { color: col[k], size: 11.5, w: "700" }); y += 17; });
});
function upd3() {
  paint(F3);
  const g = gV([-4.5, 1]), pa = optPath("adam", gV, [-4.5, 1], 0.2, 1), pr = optPath("rmsprop", gV, [-4.5, 1], 0.2, 1);
  const da = [pa[1][0] - pa[0][0], pa[1][1] - pa[0][1]], dr = Math.abs(pr[1][0] - pr[0][0]);
  $("r3").textContent = tr(`출발점의 gradient = (${fx(g[0], 1)}, ${fx(g[1], 1)}): y 방향이 x 방향의 약 ${fx(Math.abs(g[1] / g[0]), 1)}배 가파르다\nAdam의 첫 걸음 ≈ −η × (방향마다 g의 부호) = −0.2 × (−1, +1) = (${fx(da[0])}, ${fx(da[1])}): 방향마다 같은 크기 → 대각선으로 간다\nRMSprop은 s가 0에서 시작해 첫 s = 0.1g²라서 첫 걸음이 방향마다 η/√0.1 ≈ ${fx(dr)} (Adam의 약 3.2배)`,
    `gradient at the start = (${fx(g[0], 1)}, ${fx(g[1], 1)}): the y direction is about ${fx(Math.abs(g[1] / g[0]), 1)}× steeper than x\nAdam's first step ≈ −η × (the sign of g in each direction) = −0.2 × (−1, +1) = (${fx(da[0])}, ${fx(da[1])}): the same size in each direction → it heads along the diagonal\nRMSprop's s starts at 0, so its first s = 0.1g² and its first step is η/√0.1 ≈ ${fx(dr)} in each direction (about 3.2× Adam's)`);
}

/* ================= 4절 / Section 4 ================= */
// optimizer 경주: 굽은 골짜기 f = (1 − x)² + 5(y − x²)² 위에서 네 가지를 동시에. 그림을 누르면 출발점이 바뀐다
// Optimizer race: all four at once on the curved valley f = (1 − x)² + 5(y − x²)². Click the map to move the start
const fR = w => (1 - w[0]) ** 2 + 5 * (w[1] - w[0] ** 2) ** 2, gR = w => [-2 * (1 - w[0]) - 20 * w[0] * (w[1] - w[0] ** 2), 10 * (w[1] - w[0] ** 2)];
const LR4 = { sgd: 0.02, momentum: 0.004, rmsprop: 0.02, adam: 0.05 };
const S4 = { start: [-1.5, 2.2], k: 300, timer: 0, lay: null };
const F4 = fig("cv4", w => (stacked(w, 270, 2, 28) ? 620 : 320), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 270), col = OPT_COL(c);
  const runs = Object.keys(LR4).map(k => [k, optPath(k, gR, S4.start, LR4[k], 300)]);
  {
    const p = P[0], side = Math.min(p.w - 46, p.h - 56), B = { l: p.x + 36, t: p.y + 28, w: side, h: side }, R = [-2, 2], Ry = [-1, 3];
    S4.lay = { B, R, Ry };
    contour(ctx, c, B, (a, b) => Math.log(1 + fR([a, b])), R, Ry, "rosen");
    const A = axes(ctx, c, B, R, Ry, { xt: [-2, -1, 0, 1, 2], yt: [-1, 0, 1, 2, 3], grid: false });
    panelTitle(ctx, c, tr("굽은 골짜기 (바닥 = (1, 1))", "A curved valley (bottom = (1, 1))"), B.l, p.y + 16);
    clipBox(ctx, B); runs.forEach(([k, Pp]) => pathOnMap(ctx, A, Pp.slice(0, S4.k + 1), col[k], 2.2)); ctx.restore();
    runs.forEach(([k, Pp]) => { const q = Pp[Math.min(S4.k, Pp.length - 1)]; dot(ctx, A.X(q[0]), A.Y(q[1]), 5, col[k], c.bg); });
    dot(ctx, A.X(1), A.Y(1), 5, c.ink); dot(ctx, A.X(S4.start[0]), A.Y(S4.start[1]), 5, c.ink);
  }
  {
    const p = P[1], B = { l: p.x + 48, t: p.y + 30, w: p.w - 60, h: p.h - 76 };
    const A = axes(ctx, c, B, [0, 300], [-4, 1.5], { xt: [0, 100, 200, 300], yt: [[-4, "10⁻⁴"], [-2, "0.01"], [0, "1"]], xlabel: tr("걸음", "step") });
    panelTitle(ctx, c, tr("걸음마다 loss (log)", "Loss per step (log)"), B.l, p.y + 14);
    clipBox(ctx, B); runs.forEach(([k, Pp]) => line(ctx, Pp.slice(0, S4.k + 1).map((q, i) => [A.X(i), A.Y(clamp(Math.log10(fR(q) + 1e-6), -4.5, 2))]), col[k], 2)); ctx.restore();
    let y = B.t + 14; runs.forEach(([k]) => { txtBg(ctx, c, `${OPT_NAME[k]} (η ${LR4[k]})`, B.l + B.w - 4, y, { color: col[k], size: 11.5, w: "700", align: "right" }); y += 17; });
  }
});
function upd4() {
  paint(F4);
  const res = Object.keys(LR4).map(k => { const Pp = optPath(k, gR, S4.start, LR4[k], 300), q = Pp[Pp.length - 1]; return `${OPT_NAME[k]} ${sci(fR(q))}`; });
  $("r4").textContent = tr(`출발 (${fx(S4.start[0], 1)}, ${fx(S4.start[1], 1)}), 300걸음 뒤 loss: ${res.join(",  ")}`, `start (${fx(S4.start[0], 1)}, ${fx(S4.start[1], 1)}), loss after 300 steps: ${res.join(",  ")}`);
}
$("b4play").addEventListener("click", () => { S4.k = 0; paint(F4); runSteps(S4, 60, () => { S4.k = Math.min(300, S4.k + 5); paint(F4); }, 40, upd4); });
dragOn(F4, (px, py) => { const L = S4.lay; return L && px >= L.B.l && px <= L.B.l + L.B.w && py >= L.B.t && py <= L.B.t + L.B.h ? 1 : null; }, (k, px, py) => {
  const L = S4.lay; stopRun(S4); S4.start = [L.R[0] + (px - L.B.l) / L.B.w * (L.R[1] - L.R[0]), L.Ry[1] - (py - L.B.t) / L.B.h * (L.Ry[1] - L.Ry[0])]; S4.k = 300; upd4();
});
// 진짜 network로 비교: moons data, 2-16-16-1, 같은 seed로 시작
// Comparison on a real network: moons data, 2-16-16-1, all from the same seed
const D4 = makeData("moons", 200, makeRng(41), 0.12);
const LRN = { sgd: 0.1, momentum: 0.05, rmsprop: 0.005, adam: 0.005 };
const S4b = { nets: null, hist: null, ep: 0, timer: 0 };
function reset4b() { stopRun(S4b); S4b.nets = Object.keys(LRN).map(k => new TinyNet([2, 16, 16, 1], { hidden: "tanh", seed: 2, opt: { name: k, lr: LRN[k] } })); S4b.hist = S4b.nets.map(n => [n.loss(D4.X, D4.Y)]); S4b.ep = 0; upd4b(); }
const F4b = fig("cv4b", 280, (ctx, w, h, c) => {
  const B = { l: 48, t: 30, w: w - 62, h: h - 74 }, col = OPT_COL(c), n = 120;
  const A = axes(ctx, c, B, [0, n], [0, 0.75], { xt: [0, 30, 60, 90, 120], yt: [0, 0.25, 0.5, 0.75], xlabel: "epoch" });
  panelTitle(ctx, c, tr("moons 분류 학습 loss (batch 20, 같은 출발 weight)", "Training loss on moons (batch 20, same starting weights)"), B.l, 16);
  clipBox(ctx, B); Object.keys(LRN).forEach((k, i) => line(ctx, S4b.hist[i].map((v, e) => [A.X(e), A.Y(v)]), col[k], 2.2)); ctx.restore();
  // 아직 학습 전이면 할 일을 그림 안에 쓴다 (2026-12-24) / before training, say what to do inside the plot (2026-12-24)
  if (S4b.ep === 0) txt(ctx, tr("버튼을 누르면 네 optimizer가 같은 출발 weight에서 120 epoch 학습한다", "Press the button: the four optimizers train for 120 epochs from the same starting weights"), B.l + B.w / 2, B.t + B.h * 0.62, { color: c.muted, size: 12, align: "center" });
  let y = B.t + 14; Object.keys(LRN).forEach((k, i) => { const H = S4b.hist[i]; txtBg(ctx, c, `${OPT_NAME[k]} (η ${LRN[k]}): ${fx(H[H.length - 1], 3)}`, B.l + B.w - 4, y, { color: col[k], size: 11.5, w: "700", align: "right" }); y += 17; });
});
function upd4b() { paint(F4b); $("b4brun").textContent = S4b.timer ? tr("멈춤", "Pause") : tr("네 가지 같이 학습", "Train all four"); }
$("b4brun").addEventListener("click", () => {
  if (S4b.timer) { stopRun(S4b); upd4b(); return; }
  runSteps(S4b, 60, () => { for (let r = 0; r < 2; r++) { S4b.nets.forEach((n, i) => S4b.hist[i].push(n.epoch(D4.X, D4.Y, 20))); S4b.ep++; } upd4b(); if (S4b.ep >= 120) return false; }, 30, upd4b); upd4b();
});
$("b4breset").addEventListener("click", reset4b);

/* ================= 5절 / Section 5 ================= */
// Adam + L2 vs AdamW: weight 두 개 중 하나는 gradient가 크다. 실제로 줄어드는 비율(걸음마다)을 비교
// Adam + L2 vs AdamW: one of two weights has large gradients. Compare the actual shrink rate per step
const S5 = { g2: 1 };
const F5 = fig("cv5", 270, (ctx, w, h, c) => {
  const lr = 0.001, lam = 0.01, gs = [0.01, S5.g2], B = { l: 160, t: 40, w: w - 260 };
  const vals = [gs.map(g => lr * lam / (g + 1e-8)), gs.map(() => lr * lam)];
  const mx = Math.max(...vals.flat());
  panelTitle(ctx, c, tr("걸음마다 weight가 줄어드는 비율 (η = 0.001, λ = 0.01)", "Fraction each weight shrinks per step (η = 0.001, λ = 0.01)"), 12, 18);
  [["Adam + L2", c.fa], ["AdamW", c.ok]].forEach(([name, col], r) => {
    gs.forEach((g, k) => {
      const y = B.t + 14 + r * 100 + k * 32, v = vals[r][k], W = Math.max(2, (Math.log10(v) + 8) / (Math.log10(mx) + 8) * B.w);
      if (k === 0) txt(ctx, name, 12, y - 6, { color: col, size: 13, w: "700" });
      txt(ctx, tr(`gradient 크기 ${g}`, `gradient size ${g}`), B.l - 8, y + 16, { color: c.muted, size: 11, align: "right" });
      ctx.fillStyle = col; ctx.globalAlpha = 0.75; ctx.fillRect(B.l, y + 4, W, 20); ctx.globalAlpha = 1;
      txt(ctx, sci(v), B.l + W + 6, y + 18, { color: c.ink, size: 11.5, mono: true });
    });
  });
  txt(ctx, tr("막대 길이 = log 눈금", "bar length = log scale"), w - 12, h - 8, { color: c.muted, size: 10.5, align: "right" });
});
function upd5() {
  paint(F5);
  const r = S5.g2 / 0.01;
  $("r5").textContent = tr(`Adam + L2: λw도 gradient에 섞여 √v로 나뉜다 → gradient가 ${fx(r, 0)}배 큰 weight는 ${fx(r, 0)}배 덜 줄어든다\nAdamW: weight decay를 따로 η·λ·w로 → 모든 weight가 같은 비율(${sci(1e-5)})로 줄어든다`,
    `Adam + L2: λw is mixed into the gradient and divided by √v → a weight whose gradients are ${fx(r, 0)}× larger shrinks ${fx(r, 0)}× less\nAdamW: weight decay applied separately as η·λ·w → every weight shrinks by the same fraction (${sci(1e-5)})`);
}
bindRange("i5g", "o5g", v => String(v), v => { S5.g2 = v; upd5(); });

/* ================= 6절 / Section 6 ================= */
// learning rate schedule 그래프
// Learning-rate schedule plots
const S6 = { k: "cos", warm: 0 };
// warm = warmup epoch 수 (기본은 slider 값; 6절 둘째 그림은 0) / warm = warmup epochs (slider value by default; 0 in section 6's second figure)
function sched(k, t, warm = S6.warm, T = 100, e0 = 0.1) {
  let e;
  if (k === "const") e = e0;
  else if (k === "step") e = e0 * 0.5 ** Math.floor(t / 25);
  else if (k === "exp") e = e0 * 0.97 ** t;
  else e = 0.001 + 0.5 * (e0 - 0.001) * (1 + Math.cos(Math.PI * t / T));
  if (warm && t < warm) e *= (t + 1) / warm;
  return e;
}
const SCH = { const: tr("고정", "constant"), step: tr("계단 (25마다 ×0.5)", "step (×0.5 every 25)"), exp: tr("지수 (×0.97)", "exponential (×0.97)"), cos: "cosine" };
const F6 = fig("cv6", 280, (ctx, w, h, c) => {
  const B = { l: 48, t: 30, w: w - 62, h: h - 74 };
  const A = axes(ctx, c, B, [0, 100], [0, 0.11], { xt: [0, 25, 50, 75, 100], yt: [0, 0.025, 0.05, 0.075, 0.1], xlabel: "epoch" });
  panelTitle(ctx, c, tr("epoch마다 learning rate η", "Learning rate η per epoch"), B.l, 16);
  Object.keys(SCH).forEach(k => { if (k !== S6.k) line(ctx, Array.from({ length: 101 }, (_, t) => [A.X(t), A.Y(sched(k, t))]), c.line, 1.4); });
  line(ctx, Array.from({ length: 101 }, (_, t) => [A.X(t), A.Y(sched(S6.k, t))]), c.miss, 2.8);
  txtBg(ctx, c, SCH[S6.k] + (S6.warm ? tr(` + warmup ${S6.warm}`, ` + warmup ${S6.warm}`) : ""), B.l + B.w - 4, B.t + 14, { color: c.miss, size: 12, w: "700", align: "right" });
});
function upd6() {
  paint(F6);
  const v = [0, 10, 50, 99].map(t => `η${SUB(t)} ≈ ${fx(sched(S6.k, t), 4)}`).join(", ");
  $("r6").textContent = tr(`${SCH[S6.k]}${S6.warm ? `, 처음 ${S6.warm} epoch은 0에서 천천히 올린다 (warmup)` : ""}: ${v}`, `${SCH[S6.k]}${S6.warm ? `, ramping up from 0 over the first ${S6.warm} epochs (warmup)` : ""}: ${v}`);
}
bindSeg("g6k", v => { S6.k = v; upd6(); });
bindRange("i6w", "o6w", v => String(v), v => { S6.warm = v; upd6(); });

/* ================= 7절 / Section 7 ================= */
// hyperparameter 찾기: 격자(grid) vs 무작위(random). 가로 = 중요한 설정, 세로 = 거의 상관없는 설정
// Searching hyperparameters: grid vs random. Horizontal = a setting that matters, vertical = one that barely matters
const S7 = { mode: "grid", seed: 3 };
const score7 = (a, b) => Math.exp(-((a - 0.62) ** 2) / 0.012) * (0.92 + 0.08 * b);
function pts7() {
  if (S7.mode === "grid") { const v = [1 / 6, 0.5, 5 / 6]; return v.flatMap(a => v.map(b => [a, b])); }
  const r = makeRng(S7.seed); return Array.from({ length: 9 }, () => [r.u(), r.u()]);
}
const F7 = fig("cv7", w => (w >= 560 ? 300 : 520), (ctx, w, h, c) => {
  const wide = w >= 560, side = wide ? Math.min(230, h - 70) : Math.min(w - 70, 230), B = { l: 50, t: 30, w: side, h: side }, pts = pts7();
  contour(ctx, c, B, (a, b) => -score7(a, b), [0, 1], [0, 1], "hp");
  const A = axes(ctx, c, B, [0, 1], [0, 1], { xt: [], yt: [], grid: false });
  panelTitle(ctx, c, S7.mode === "grid" ? tr("격자 9칸", "a 3 × 3 grid") : tr("무작위 9번", "9 random tries"), B.l, 16);
  txt(ctx, tr("중요한 설정 (예: learning rate) →", "a setting that matters (e.g. learning rate) →"), B.l + B.w / 2, B.t + B.h + 18, { color: c.muted, size: 11, align: "center" });
  ctx.save(); ctx.translate(B.l - 14, B.t + B.h / 2); ctx.rotate(-Math.PI / 2); txt(ctx, tr("덜 중요한 설정 →", "a setting that barely matters →"), 0, 0, { color: c.muted, size: 11, align: "center" }); ctx.restore();
  pts.forEach(p => dot(ctx, A.X(p[0]), A.Y(p[1]), 5.5, c.miss, c.bg));
  const C = wide ? { l: B.l + B.w + 60, t: 30, w: w - (B.l + B.w + 74), h: side } : { l: 50, t: B.t + B.h + 60, w: w - 64, h: h - (B.t + B.h + 60) - 34 };
  const A2 = axes(ctx, c, C, [0, 1], [0, 1.05], { xt: [], yt: [0, 0.5, 1], xlabel: tr("중요한 설정만 보면", "looking at the important setting only") });
  panelTitle(ctx, c, tr("성능 (진짜 곡선과 시도한 값)", "Performance (true curve and the values tried)"), C.l, C.t - 10);
  line(ctx, curve(A2, a => score7(a, 1), [0, 1], 200), c.sig, 2);
  pts.forEach(p => { line(ctx, [[A2.X(p[0]), C.t + C.h], [A2.X(p[0]), A2.Y(score7(p[0], p[1]))]], c.miss, 1, [3, 3]); dot(ctx, A2.X(p[0]), A2.Y(score7(p[0], p[1])), 4.5, c.miss); });
});
function upd7() {
  paint(F7);
  const pts = pts7(), distinct = new Set(pts.map(p => p[0].toFixed(3))).size, best = Math.max(...pts.map(p => score7(p[0], p[1])));
  $("r7").textContent = tr(`${S7.mode === "grid" ? "격자" : "무작위"} 9번: 중요한 설정의 서로 다른 값 ${distinct}개, 가장 좋은 성능 ${fx(best, 3)} (최고 1)\n→ ${S7.mode === "grid" ? "격자는 같은 값을 세 번씩 다시 본다" : "무작위는 9번 모두 다른 값을 본다: 중요한 설정을 더 촘촘히 훑는다"}`,
    `${S7.mode === "grid" ? "grid" : "random"}, 9 tries: ${distinct} distinct values of the important setting, best performance ${fx(best, 3)} (max 1)\n→ ${S7.mode === "grid" ? "the grid looks at each value three times over" : "random search sees 9 different values: it scans the important setting more finely"}`);
}
bindSeg("g7m", v => { S7.mode = v; upd7(); });
$("b7seed").addEventListener("click", () => { S7.seed++; S7.mode = "random"; document.querySelectorAll("#g7m button").forEach(b => b.setAttribute("aria-pressed", b.dataset.v === "random" ? "true" : "false")); upd7(); });

/* ================= 1절 둘째 그림: B개를 평균하면 흔들림이 1/√B로 준다 (2026-12-24) =================
   Section 1, second figure: averaging B samples shrinks the wobble like 1/√B (2026-12-24)
   왼쪽 = w = (−0.5, 1)에서 sample 하나씩의 gradient 256개와, 뽑은 batch의 평균 g_B. 오른쪽 = B마다 batch 4000개로 잰 흔들림과 (B = 1의 흔들림) ÷ √B
   Left = the 256 single-sample gradients at w = (−0.5, 1) and the mean g_B of each drawn batch. Right = the wobble per B measured over 4000 batches, and (wobble at B = 1) ÷ √B */
const W1 = [-0.5, 1];
const G1 = X1.map((x, i) => { const e = W1[0] * x[0] + W1[1] * x[1] - Y1[i]; return [2 * e * x[0], 2 * e * x[1]]; });
const GF1 = [meanOf(G1.map(g => g[0])), meanOf(G1.map(g => g[1]))];
// B = 1의 흔들림: sample 256개 모두로 정확히 / the wobble at B = 1, exactly, from all 256 samples
const SIG1 = Math.sqrt(meanOf(G1.map(g => (g[0] - GF1[0]) ** 2 + (g[1] - GF1[1]) ** 2)));
const BS1 = [1, 2, 4, 8, 16, 32, 64, 128, 256];
const WOB1 = (() => {
  // batch = 순열 P의 끝 B칸을 Fisher–Yates로 섞어 꺼낸 B개 (중복 없음). 흔들림 = √(전체 gradient와의 거리²의 평균)
  // A batch = the last B slots of permutation P after a partial Fisher–Yates shuffle (no repeats). Wobble = √(mean squared distance from the full gradient)
  const r = makeRng(17), P = Array.from({ length: N1 }, (_, i) => i);
  return BS1.map(B => {
    let ss = 0;
    for (let k = 0; k < 4000; k++) {
      for (let i = N1 - 1; i >= N1 - B; i--) { const j = Math.floor(r.u() * (i + 1)); const t = P[i]; P[i] = P[j]; P[j] = t; }
      let g0 = 0, g1 = 0;
      for (let i = N1 - B; i < N1; i++) { g0 += G1[P[i]][0]; g1 += G1[P[i]][1]; }
      ss += (g0 / B - GF1[0]) ** 2 + (g1 / B - GF1[1]) ** 2;
    }
    return Math.sqrt(ss / 4000);
  });
})();
const S1c = { B: 4, rng: makeRng(5), cur: [], means: [], timer: 0 };
function draw1c() {
  const idx = shuffled(N1, S1c.rng).slice(0, S1c.B);
  S1c.cur = idx; S1c.means.push([meanOf(idx.map(i => G1[i][0])), meanOf(idx.map(i => G1[i][1]))]);
  if (S1c.means.length > 60) S1c.means.shift();
}
const F1b = fig("cv1b", w => (stacked(w, 280, 2, 28) ? 660 : 340), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 280);
  {
    const p = P[0], side = Math.min(p.w - 52, p.h - 66), B = { l: p.x + 44, t: p.y + 30, w: side, h: side }, R = [-20, 6], Ry = [-6, 20];
    const A = axes(ctx, c, B, R, Ry, { xt: [-20, -10, 0], yt: [0, 10, 20], xlabel: "∂L/∂w₁" });
    yLabel1(ctx, c, "∂L/∂w₂", B.l - 32, B.t + B.h / 2);
    panelTitle(ctx, c, tr(`회색 = sample 하나씩의 gradient 256개`, `grey = the 256 single-sample gradients`), p.x + 4, p.y + 14);
    const i = BS1.indexOf(S1c.B), m = S1c.means[S1c.means.length - 1];
    clipBox(ctx, B);
    ctx.globalAlpha = 0.3; G1.forEach(g => dot(ctx, A.X(g[0]), A.Y(g[1]), 2.2, c.muted)); ctx.globalAlpha = 1;
    // 흔들림 원: 가로·세로 눈금이 같아 (26칸씩) 원으로 그린다 / wobble circle: both axes span 26 units, so it is a true circle
    ctx.save(); ctx.strokeStyle = c.miss; ctx.lineWidth = 1.8; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.arc(A.X(GF1[0]), A.Y(GF1[1]), WOB1[i] * B.w / 26, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
    ctx.globalAlpha = 0.55; S1c.means.slice(0, -1).forEach(q => dot(ctx, A.X(q[0]), A.Y(q[1]), 3, c.sig)); ctx.globalAlpha = 1;
    if (m) {
      if (S1c.B <= 16) { ctx.globalAlpha = 0.4; S1c.cur.forEach(k => line(ctx, [[A.X(G1[k][0]), A.Y(G1[k][1])], [A.X(m[0]), A.Y(m[1])]], c.sig, 0.9)); ctx.globalAlpha = 1; }
      S1c.cur.forEach(k => dot(ctx, A.X(G1[k][0]), A.Y(G1[k][1]), 4.2, null, c.sig));
    }
    dot(ctx, A.X(GF1[0]), A.Y(GF1[1]), 5.5, c.fa, c.bg);
    if (m) dot(ctx, A.X(m[0]), A.Y(m[1]), 6, c.sig, c.bg);
    ctx.restore();
    txtBg(ctx, c, tr("빨강 = 전체 gradient", "red = full gradient"), B.l + 6, B.t + B.h - 26, { color: c.fa, size: 11.5, w: "700" });
    txtBg(ctx, c, tr(`파랑 = batch ${S1c.B}개의 평균 g_B`, `blue = mean of a batch of ${S1c.B}, g_B`), B.l + 6, B.t + B.h - 8, { color: c.sig, size: 11.5, w: "700" });
  }
  {
    const p = P[1], B = { l: p.x + 46, t: p.y + 30, w: p.w - 58, h: p.h - 78 };
    const A = axes(ctx, c, B, [-0.4, 8.4], [0, 10], { xt: [[0, "1"], [2, "4"], [4, "16"], [6, "64"], [8, "256"]], yt: [0, 2, 4, 6, 8, 10], xlabel: tr("batch 크기 B (눈금마다 4배)", "batch size B (×4 per tick)") });
    panelTitle(ctx, c, tr("흔들림 (B마다 batch 4000개로 잼)", "Wobble (4000 batches per B)"), B.l, p.y + 14);
    line(ctx, curve(A, u => SIG1 / Math.sqrt(2 ** u), [0, 8], 160), c.muted, 1.6, [6, 4]);
    const i = BS1.indexOf(S1c.B), u = Math.log2(S1c.B);
    dot(ctx, A.X(u), A.Y(WOB1[i]), 9, null, c.miss);
    BS1.forEach((Bv, k) => dot(ctx, A.X(Math.log2(Bv)), A.Y(WOB1[k]), 4, c.sig, c.bg));
    txtBg(ctx, c, tr(`B = ${S1c.B}: ${fx(WOB1[i])}`, `B = ${S1c.B}: ${fx(WOB1[i])}`), Math.min(A.X(u) + 12, B.l + B.w - 70), A.Y(WOB1[i]) - 10, { color: c.miss, size: 12, w: "700" });
    txtBg(ctx, c, tr("● 잰 값", "● measured"), B.l + B.w - 4, B.t + 14, { color: c.sig, size: 11.5, w: "700", align: "right" });
    txtBg(ctx, c, tr("- - 8.28 ÷ √B (8.28 = B = 1의 흔들림)", "- - 8.28 ÷ √B (8.28 = wobble at B = 1)"), B.l + B.w - 4, B.t + 31, { color: c.muted, size: 11.5, w: "700", align: "right" });
  }
});
function upd1b() {
  paint(F1b);
  const B = S1c.B, i = BS1.indexOf(B), m = S1c.means[S1c.means.length - 1];
  $("r1b").textContent = tr(`B = ${B}: 이번 batch의 g_B ≈ (${fx(m[0])}, ${fx(m[1])}), 전체 gradient ≈ (${fx(GF1[0])}, ${fx(GF1[1])}), 지금까지 뽑은 batch ${S1c.means.length}개\n흔들림 (batch 4000개로 잼) ≈ ${fx(WOB1[i])}  ·  B = 1의 흔들림 ÷ √B = ${fx(SIG1)} ÷ √${B} ≈ ${fx(SIG1 / Math.sqrt(B))}${B >= 64 ? "  (B가 data의 큰 몫이라 잰 값이 더 작다)" : ""}`,
    `B = ${B}: this batch's g_B ≈ (${fx(m[0])}, ${fx(m[1])}), full gradient ≈ (${fx(GF1[0])}, ${fx(GF1[1])}), batches drawn so far ${S1c.means.length}\nwobble (measured over 4000 batches) ≈ ${fx(WOB1[i])}  ·  wobble at B = 1 ÷ √B = ${fx(SIG1)} ÷ √${B} ≈ ${fx(SIG1 / Math.sqrt(B))}${B >= 64 ? "  (B is a large share of the data, so the measured value is smaller)" : ""}`);
}
function reset1c() { stopRun(S1c); S1c.means = []; draw1c(); upd1b(); }
bindSeg("g1c", v => { S1c.B = +v; reset1c(); });
$("b1cpick").addEventListener("click", () => { stopRun(S1c); draw1c(); upd1b(); });
$("b1cmany").addEventListener("click", () => { runSteps(S1c, 20, () => { draw1c(); upd1b(); }, 110, upd1b); });
$("b1creset").addEventListener("click", reset1c);

/* ================= 2절 둘째 그림: 속도 v는 지난 gradient를 βᵏ배로 쌓는다 (2026-12-24) =================
   Section 2, second figure: the velocity v adds up past gradients weighted by βᵏ (2026-12-24)
   g는 60걸음: 같은 방향 (+1), 번갈아 (+1, −1, …), t = 30에서 +1 → −1. noise를 켜면 + 0.5 × (standard normal random number, seed 23)
   60 steps of g: same direction (+1), alternating (+1, −1, …), +1 → −1 at t = 30. With noise on, + 0.5 × (standard normal, seed 23) */
const T2E = 60, NZ2E = (() => { const r = makeRng(23); return Array.from({ length: T2E }, () => r.n()); })();
const S2e = { beta: 0.8, mode: "same", noise: true };
function series2e() {
  const g = [], v = []; let vv = 0;
  for (let t = 1; t <= T2E; t++) {
    const s = S2e.mode === "same" ? 1 : S2e.mode === "alt" ? (t % 2 ? 1 : -1) : (t <= 30 ? 1 : -1);
    const gt = s + (S2e.noise ? 0.5 * NZ2E[t - 1] : 0);
    vv = S2e.beta * vv + gt; g.push(gt); v.push(vv);
  }
  return { g, v };
}
const F2b = fig("cv2b", w => (stacked(w, 250, 2, 28) ? 560 : 290), (ctx, w, h, c) => {
  const st = stacked(w, 250, 2, 28), b = S2e.beta, { g, v } = series2e();
  // 나란히일 때 왼쪽 (무게)은 좁게 38% / side by side, the left panel (weights) gets 38%
  const P = st ? panels(w, h, 2, 28, 250) : [{ x: 0, y: 0, w: (w - 28) * 0.38, h }, { x: (w - 28) * 0.38 + 28, y: 0, w: (w - 28) * 0.62, h }];
  {
    const p = P[0], B = { l: p.x + 40, t: p.y + 34, w: p.w - 50, h: p.h - 82 }, K = 20;
    const A = axes(ctx, c, B, [-0.8, K - 0.2], [0, 1.05], { xt: [0, 5, 10, 15], yt: [0, 0.5, 1], xlabel: tr("k (몇 걸음 전)", "k (steps ago)") });
    panelTitle(ctx, c, tr("k걸음 전 gradient에 곱하는 수 βᵏ", "Factor on the gradient from k steps ago, βᵏ"), p.x + 4, p.y + 14);
    const bw = Math.max(2, (A.X(1) - A.X(0)) * 0.7);
    for (let k = 0; k < K; k++) { ctx.fillStyle = c.sig; ctx.globalAlpha = 0.75; ctx.fillRect(A.X(k) - bw / 2, A.Y(b ** k), bw, A.Y(0) - A.Y(b ** k)); ctx.globalAlpha = 1; }
    txtBg(ctx, c, b > 0 ? tr(`모두 더하면 1/(1 − β) = ${fx(1 / (1 - b), 1)}`, `all added: 1/(1 − β) = ${fx(1 / (1 - b), 1)}`) : tr("β = 0: 이번 g만 (SGD)", "β = 0: this g only (SGD)"), B.l + B.w - 4, B.t + 14, { color: c.ink, size: 12, w: "700", align: "right" });
  }
  {
    const p = P[1], B = { l: p.x + 42, t: p.y + 34, w: p.w - 52, h: p.h - 82 };
    // 같은 방향이면 음수 쪽은 조금만 / for "same direction" keep only a little room below 0
    const top = Math.max(1.6, ...v.map(Math.abs), ...g.map(Math.abs)) * 1.1, lo = S2e.mode === "same" ? Math.min(-1, ...g, ...v) * 1.1 : -top, yt = ticksR(lo, top, 4);
    const A = axes(ctx, c, B, [0, T2E + 1], [lo, top], { xt: [1, 10, 20, 30, 40, 50, 60], yt, xlabel: tr("걸음 t", "step t") });
    panelTitle(ctx, c, tr("걸음마다 g (회색 점)와 속도 v (파랑)", "Per step: g (grey dots) and the velocity v (blue)"), p.x + 4, p.y + 14);
    clipBox(ctx, B);
    line(ctx, [[B.l, A.Y(0)], [B.l + B.w, A.Y(0)]], c.muted, 1);
    // 기준선: 같은 방향 → g/(1 − β), 번갈아 → ±1/(1 + β), 바뀜 → ±1/(1 − β) / guide levels
    const lv = S2e.mode === "alt" ? [1 / (1 + b), -1 / (1 + b)] : S2e.mode === "same" ? [1 / (1 - b)] : [1 / (1 - b), -1 / (1 - b)];
    lv.forEach(L => line(ctx, [[B.l, A.Y(L)], [B.l + B.w, A.Y(L)]], c.miss, 1.4, [6, 4]));
    if (S2e.mode === "flip") line(ctx, [[A.X(30.5), B.t], [A.X(30.5), B.t + B.h]], c.muted, 1.2, [3, 3]);
    g.forEach((q, t) => dot(ctx, A.X(t + 1), A.Y(q), 2.6, c.muted));
    line(ctx, v.map((q, t) => [A.X(t + 1), A.Y(q)]), c.sig, 2.4);
    ctx.restore();
    const lab = S2e.mode === "alt" ? `±1/(1 + β) = ±${fx(1 / (1 + b))}` : `${S2e.mode === "flip" ? "±" : ""}1/(1 − β) = ${S2e.mode === "flip" ? "±" : ""}${fx(1 / (1 - b), 1)}`;
    // 글자는 선이 없는 쪽에: 같은 방향이면 아래, 아니면 위 / label where the lines are not: bottom for "same", top otherwise
    txtBg(ctx, c, tr(`주황 점선 = ${lab}`, `orange dashes = ${lab}`), B.l + B.w - 4, S2e.mode === "same" ? B.t + B.h - 8 : B.t + 14, { color: c.miss, size: 11.5, w: "700", align: "right" });
  }
});
function upd2b() {
  paint(F2b);
  const b = S2e.beta, { v } = series2e(), w4 = [0, 1, 2, 3].map(k => fx(b ** k, 2)).join(", ");
  const head = b > 0 ? tr(`β = ${fx(b, 2)}: k걸음 전 gradient의 무게 βᵏ = ${w4}, … → 모두 더하면 1/(1 − β) = ${fx(1 / (1 - b), 1)}`, `β = ${fx(b, 2)}: weight of the gradient from k steps ago βᵏ = ${w4}, … → all added: 1/(1 − β) = ${fx(1 / (1 - b), 1)}`)
    : tr("β = 0: v = g. 지난 gradient를 쌓지 않는다 (SGD와 같다)", "β = 0: v = g. Past gradients are not kept (the same as SGD)");
  let body;
  if (S2e.mode === "same") body = tr(`같은 방향 (g ≈ 1): 마지막 10걸음의 v 평균 ${fx(meanOf(v.slice(-10)))} ≈ 1/(1 − β) = ${fx(1 / (1 - b), 1)} → 같은 η로 그만큼 크게 걷는다`, `same direction (g ≈ 1): mean v over the last 10 steps ${fx(meanOf(v.slice(-10)))} ≈ 1/(1 − β) = ${fx(1 / (1 - b), 1)} → with the same η it steps that much farther`);
  else if (S2e.mode === "alt") body = tr(`번갈아 (g = +1, −1, …): 마지막 10걸음의 |v| 평균 ${fx(meanOf(v.slice(-10).map(Math.abs)))} ≈ 1/(1 + β) = ${fx(1 / (1 + b))} → +와 −가 서로 지워져 출렁임이 준다`, `alternating (g = +1, −1, …): mean |v| over the last 10 steps ${fx(meanOf(v.slice(-10).map(Math.abs)))} ≈ 1/(1 + β) = ${fx(1 / (1 + b))} → + and − cancel, so the swaying shrinks`);
  else {
    const k = v.findIndex((q, t) => t >= 30 && q < 0), lag = k < 0 ? null : k + 1 - 31;
    body = lag === null ? tr("t = 30에서 g가 −1로 바뀌었지만 60걸음까지 v가 0 아래로 내려가지 않았다", "g turned to −1 at t = 30, but v stayed above 0 up to step 60")
      : tr(`t = 30에서 g가 +1 → −1로 바뀐 뒤에도 v는 ${lag}걸음 동안 + 쪽 (t = ${k + 1}에 처음 음수) → β가 클수록 늦게 돌아 출렁인다`, `after g turns from +1 to −1 at t = 30, v stays positive for ${lag} more steps (first negative at t = ${k + 1}) → the larger β, the later it turns, and it sways`);
  }
  $("r2b").textContent = head + "\n" + body;
  $("b2enoise").textContent = S2e.noise ? tr("noise 끄기", "Noise off") : tr("noise 켜기", "Noise on");
}
bindRange("i2e", "o2e", v => fx(v, 2), v => { S2e.beta = v; upd2b(); });
bindSeg("g2e", v => { S2e.mode = v; upd2b(); });
$("b2enoise").addEventListener("click", () => { S2e.noise = !S2e.noise; upd2b(); });

/* ================= 3절 둘째 그림: Adam 한 걸음씩, 방향마다 m̂ ÷ √v̂ (2026-12-24) =================
   Section 3, second figure: Adam one step at a time, m̂ ÷ √v̂ per direction (2026-12-24)
   2절과 같은 골짜기, 출발 (−4.5, 1), η = 0.2, β₁ = 0.9, β₂ = 0.999 (optPath의 "adam"과 같은 식) / the same valley, start (−4.5, 1), η = 0.2 (same formulas as optPath's "adam") */
const ADAM3 = (() => {
  const out = [], b1 = 0.9, b2 = 0.999, lr = 0.2; let w = [-4.5, 1], m = [0, 0], v = [0, 0];
  for (let t = 1; t <= 40; t++) {
    const g = gV(w);
    m = m.map((x, i) => b1 * x + (1 - b1) * g[i]); v = v.map((x, i) => b2 * x + (1 - b2) * g[i] * g[i]);
    const mh = m.map(x => x / (1 - b1 ** t)), sv = v.map(x => Math.sqrt(x / (1 - b2 ** t))), r = mh.map((x, i) => x / (sv[i] + 1e-8));
    const st = r.map(x => -lr * x);
    out.push({ t, w0: w.slice(), g, mh, sv, r, st }); w = w.map((x, i) => x + st[i]);
  }
  return out;
})();
const S3b = { t: 1, timer: 0 };
// 좁은 화면에서도 지도 높이 230 px 이상 / at least 230 px of map on narrow screens
const map3h = w => Math.max(230, Math.round((w - 56) * 2.1 / 6) + 44);
const F3b = fig("cv3b", w => map3h(w) + 132, (ctx, w, h, c) => {
  const mh = map3h(w), B = { l: 40, t: 26, w: w - 56, h: mh - 48 }, yh = 3 * B.h / B.w, R = [-5, 1], Ry = [0.25 - yh, 0.25 + yh], col = OPT_COL(c);
  const S = ADAM3[S3b.t - 1];
  contour(ctx, c, B, (a, b) => fV([a, b]), R, Ry, "valley3b");
  const A = axes(ctx, c, B, R, Ry, { xt: [-5, -4, -3, -2, -1, 0, 1], yt: [-0.5, 0, 0.5, 1], grid: false });
  panelTitle(ctx, c, tr(`2절의 골짜기에서 Adam (η = 0.2), ${S3b.t}번째 걸음`, `Adam (η = 0.2) in section 2's valley, step ${S3b.t}`), B.l, 16);
  const path = ADAM3.slice(0, S3b.t).map(q => q.w0);
  clipBox(ctx, B);
  pathOnMap(ctx, A, path, col.adam, 2); path.forEach(q => dot(ctx, A.X(q[0]), A.Y(q[1]), 2.6, col.adam));
  // SGD (η = 0.035)의 걸음 −η·g와 Adam의 걸음 / SGD's step −η·g (η = 0.035) and Adam's step
  const sg = S.g.map(x => -0.035 * x);
  arrowS(ctx, A.X(S.w0[0]), A.Y(S.w0[1]), A.X(S.w0[0] + sg[0]), A.Y(S.w0[1] + sg[1]), c.muted, 1.8, 7);
  arrowS(ctx, A.X(S.w0[0]), A.Y(S.w0[1]), A.X(S.w0[0] + S.st[0]), A.Y(S.w0[1] + S.st[1]), col.adam, 2.6, 7);
  dot(ctx, A.X(S.w0[0]), A.Y(S.w0[1]), 5, c.ink); dot(ctx, A.X(0), A.Y(0), 4, c.ok);
  ctx.restore();
  txtBg(ctx, c, tr("주황 화살표 = Adam의 걸음", "orange arrow = Adam's step"), B.l + B.w - 4, B.t + 15, { color: col.adam, size: 11.5, w: "700", align: "right" });
  txtBg(ctx, c, tr("회색 화살표 = SGD (η 0.035)였다면", "grey arrow = SGD (η 0.035) instead"), B.l + B.w - 4, B.t + 32, { color: c.muted, size: 11.5, w: "700", align: "right" });
  // 아래 표: 방향마다 계산 / table below: the calculation per direction
  const y0 = mh + 14, cw = Math.min(120, (w - 70) / 5), x0 = 12 + 52;
  panelTitle(ctx, c, tr(`${S3b.t}번째 걸음의 계산: 걸음 = −η × (m̂ ÷ √v̂), x와 y 따로`, `Step ${S3b.t}: step = −η × (m̂ ÷ √v̂), x and y separately`), 12, y0);
  const head = [["g", c.ink], ["m̂", c.sig], ["√v̂", c.vio], ["m̂ ÷ √v̂", c.ink], [tr("걸음", "step"), col.adam]];
  head.forEach(([s, cc], k) => txt(ctx, s, x0 + (k + 1) * cw - 8, y0 + 24, { color: cc, size: 11.5, w: "700", align: "right" }));
  line(ctx, [[12, y0 + 31], [x0 + 5 * cw, y0 + 31]], c.line, 1);
  ["x", "y"].forEach((d, r) => {
    const yy = y0 + 50 + r * 22;
    txt(ctx, tr(`${d} 방향`, `${d} direction`), 12, yy, { color: c.ink, size: 12, w: "600" });
    [fx(S.g[r], 2), fx(S.mh[r], 2), fx(S.sv[r], 2), fx(S.r[r], 3), fx(S.st[r], 3)].forEach((s, k) => txt(ctx, s, x0 + (k + 1) * cw - 8, yy, { color: k === 4 ? col.adam : c.ink, size: 12, mono: true, align: "right", w: k === 4 ? "600" : "400" }));
  });
  txt(ctx, tr(`SGD (η = 0.035)였다면 걸음 = −η × g = (${fx(sg[0], 2)}, ${fx(sg[1], 2)})`, `SGD (η = 0.035) would step −η × g = (${fx(sg[0], 2)}, ${fx(sg[1], 2)})`), 12, y0 + 112, { color: c.muted, size: 11.5 });
});
function upd3b() {
  paint(F3b);
  const S = ADAM3[S3b.t - 1], ratio = Math.abs(S.g[1] / S.g[0]);
  let why;
  if (Math.abs(S.r[0]) > 0.9 && Math.abs(S.r[1]) > 0.9) why = tr(`y의 g가 x의 ${fx(ratio, 1)}배인데도 나눈 값은 둘 다 크기 ≈ 1 → 두 방향 모두 걸음 ≈ η = 0.2`, `y's g is ${fx(ratio, 1)}× x's, yet both divided values are ≈ 1 in size → both directions step ≈ η = 0.2`);
  else {
    // g와 m̂의 부호가 다른 방향 = 바닥을 지나 넘어가는 중 / a direction where g and m̂ differ in sign is running past the bottom
    const d = [1, 0].find(i => Math.sign(S.g[i]) !== Math.sign(S.mh[i]) && Math.abs(S.mh[i]) > 0.05), nm = d === 0 ? "x" : "y";
    why = d !== undefined ? tr(`${nm}의 g는 부호가 바뀌었는데 m̂ (g의 평균)는 아직 옛 방향 → ${nm}가 바닥 (0)을 지나 넘어간다 (momentum과 같은 출렁임)`, `${nm}'s g has changed sign but m̂ (the average of g) still points the old way → ${nm} runs past the bottom (0) (the same swaying as momentum)`)
      : tr("m̂와 √v̂는 지난 g의 평균이라 이번 g보다 천천히 바뀐다 → 걸음도 천천히 바뀐다", "m̂ and √v̂ are averages of past g, so they change more slowly than this g → so does the step");
  }
  $("r3b").textContent = tr(`${S3b.t}번째 걸음: g = (${fx(S.g[0], 2)}, ${fx(S.g[1], 2)}), m̂ ÷ √v̂ = (${fx(S.r[0], 3)}, ${fx(S.r[1], 3)}), 걸음 = (${fx(S.st[0], 3)}, ${fx(S.st[1], 3)})\n→ ${why}`,
    `step ${S3b.t}: g = (${fx(S.g[0], 2)}, ${fx(S.g[1], 2)}), m̂ ÷ √v̂ = (${fx(S.r[0], 3)}, ${fx(S.r[1], 3)}), step = (${fx(S.st[0], 3)}, ${fx(S.st[1], 3)})\n→ ${why}`);
  $("b3next").disabled = S3b.t >= 40; $("b3run").disabled = S3b.t >= 40;
}
$("b3next").addEventListener("click", () => { stopRun(S3b); S3b.t = Math.min(40, S3b.t + 1); upd3b(); });
$("b3run").addEventListener("click", () => { runSteps(S3b, 10, () => { if (S3b.t >= 40) return false; S3b.t++; upd3b(); }, 220, upd3b); });
$("b3reset").addEventListener("click", () => { stopRun(S3b); S3b.t = 1; upd3b(); });

/* ================= 6절 둘째 그림: η를 줄이면 흔들리는 gradient로도 바닥에 앉는다 (2026-12-24) =================
   Section 6, second figure: shrinking η lets wobbly gradients settle at the bottom (2026-12-24)
   f = (x² + 4y²)/2, 출발 (3, 2), 100 epoch × 10걸음, 걸음마다 gradient + 표준 정규 noise (mini-batch 흉내, seed 61).
   고정 η = 0.1과 고른 schedule이 같은 noise를 쓴다 / f = (x² + 4y²)/2, start (3, 2), 100 epochs × 10 steps, gradient + standard normal noise each step (mimics mini-batches, seed 61); the fixed η = 0.1 run and the chosen schedule share the same noise */
const S6c = { k: "cos", seed: 61, ep: 100, timer: 0, runs: null };
const f6c = w => 0.5 * (w[0] ** 2 + 4 * w[1] ** 2);
function run6c(k) {
  const r = makeRng(S6c.seed), L = [], path = []; let w = [3, 2];
  for (let t = 0; t < 100; t++) {
    const e = sched(k, t, 0); let acc = 0;
    for (let s = 0; s < 10; s++) { const g = [w[0] + r.n(), 4 * w[1] + r.n()]; w = [w[0] - e * g[0], w[1] - e * g[1]]; acc += f6c(w); path.push(w.slice()); }
    L.push(acc / 10);
  }
  return { L, path };
}
function comp6c() { S6c.runs = { const: run6c("const"), sch: run6c(S6c.k) }; }
const SCH6C = { step: tr("계단", "step"), exp: tr("지수", "exponential"), cos: "cosine" };
const F6b = fig("cv6b", w => (stacked(w, 270, 2, 28) ? 620 : 310), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 270), n = S6c.ep, R6 = S6c.runs;
  {
    const p = P[0], B = { l: p.x + 36, t: p.y + 30, w: p.w - 46, h: p.h - 70 }, Rg = equalRange(B, 1.6, 1, 0.5);
    contour(ctx, c, B, (a, b) => f6c([a, b]), Rg.xr, Rg.yr, "bowl6c");
    const A = axes(ctx, c, B, Rg.xr, Rg.yr, { xt: intTicks(Rg.xr), yt: [-1, 0, 1, 2], grid: false });
    panelTitle(ctx, c, tr(`w의 자취 (점 = 마지막 10 epoch, 지금 epoch ${n})`, `Track of w (dots = last 10 epochs, now epoch ${n})`), B.l, p.y + 14);
    clipBox(ctx, B);
    [[R6.const, c.muted], [R6.sch, c.miss]].forEach(([run, cc]) => {
      const upto = run.path.slice(0, n * 10);
      ctx.globalAlpha = 0.35; pathOnMap(ctx, A, [[3, 2], ...upto], cc, 1); ctx.globalAlpha = 1;
      upto.slice(Math.max(0, (n - 10) * 10)).forEach(q => dot(ctx, A.X(q[0]), A.Y(q[1]), 2.4, cc));
    });
    dot(ctx, A.X(3), A.Y(2), 5, c.ink); dot(ctx, A.X(0), A.Y(0), 4, c.ok, c.bg);
    // 확대할 곳 (±0.7) 표시 / mark the zoomed square (±0.7)
    line(ctx, [[A.X(-0.7), A.Y(-0.7)], [A.X(0.7), A.Y(-0.7)], [A.X(0.7), A.Y(0.7)], [A.X(-0.7), A.Y(0.7)], [A.X(-0.7), A.Y(-0.7)]], c.ink, 1, [3, 3]);
    ctx.restore();
    // 왼쪽 위 확대 그림: 마지막 10 epoch의 w만, 가운데 ±0.7 (경로는 오른쪽에서 오므로 이 구석은 비어 있다)
    // Top-left zoom: only the last 10 epochs of w, centre ±0.7 (the paths arrive from the right, so this corner is empty)
    const zs = Math.min(B.w, B.h) * 0.46, Z = { l: B.l + 6, t: B.t + 6, w: zs, h: zs }, zx = v => Z.l + (v + 0.7) / 1.4 * zs, zy = v => Z.t + (0.7 - v) / 1.4 * zs;
    ctx.fillStyle = c.bg; ctx.fillRect(Z.l, Z.t, zs, zs); ctx.strokeStyle = c.ink; ctx.lineWidth = 1; ctx.setLineDash([3, 3]); ctx.strokeRect(Z.l, Z.t, zs, zs); ctx.setLineDash([]);
    ctx.save(); ctx.beginPath(); ctx.rect(Z.l, Z.t, zs, zs); ctx.clip();
    line(ctx, [[zx(0), Z.t], [zx(0), Z.t + zs]], c.line, 1); line(ctx, [[Z.l, zy(0)], [Z.l + zs, zy(0)]], c.line, 1);
    [[R6.const, c.muted, 1.9], [R6.sch, c.miss, 2.6]].forEach(([run, cc, rr]) => run.path.slice(Math.max(0, (n - 10) * 10), n * 10).forEach(q => dot(ctx, zx(q[0]), zy(q[1]), rr, cc)));
    ctx.restore();
    txt(ctx, tr("가운데 확대 (±0.7)", "centre zoomed (±0.7)"), Z.l + 4, Z.t + 12, { color: c.ink, size: 10.5, w: "600" });
  }
  {
    const p = P[1], B = { l: p.x + 50, t: p.y + 30, w: p.w - 62, h: p.h - 76 };
    const A = axes(ctx, c, B, [0, 100], [-4, 1], { xt: [0, 25, 50, 75, 100], yt: [[-4, "10⁻⁴"], [-3, "10⁻³"], [-2, "0.01"], [-1, "0.1"], [0, "1"]], xlabel: "epoch" });
    panelTitle(ctx, c, tr("epoch마다 loss (log)", "Loss per epoch (log)"), B.l, p.y + 14);
    clipBox(ctx, B);
    [[R6.const, c.muted], [R6.sch, c.miss]].forEach(([run, cc]) => line(ctx, run.L.slice(0, n).map((q, t) => [A.X(t + 0.5), A.Y(clamp(Math.log10(q), -4.5, 1.5))]), cc, 2));
    ctx.restore();
    txtBg(ctx, c, tr("회색 = η 0.1 고정", "grey = η fixed at 0.1"), B.l + B.w - 4, B.t + 14, { color: c.muted, size: 11.5, w: "700", align: "right" });
    txtBg(ctx, c, tr(`주황 = ${SCH6C[S6c.k]} (0.1에서 출발)`, `orange = ${SCH6C[S6c.k]} (starts at 0.1)`), B.l + B.w - 4, B.t + 31, { color: c.miss, size: 11.5, w: "700", align: "right" });
  }
});
function upd6b() {
  paint(F6b);
  const n = S6c.ep, R6 = S6c.runs, last = run => meanOf(run.L.slice(Math.max(0, n - 10), n));
  const a = last(R6.const), b = last(R6.sch), eta = n > 0 ? sched(S6c.k, n - 1, 0) : 0.1;
  $("r6b").textContent = tr(`epoch ${n}까지: 마지막 10 epoch의 loss 평균  η 0.1 고정 ${sci(a)},  ${SCH6C[S6c.k]} ${sci(b)} (지금 η ≈ ${fx(eta, 4)})${n === 100 ? `\n→ 고른 schedule이 ${fx(a / b, 0)}배 낮다: η가 크면 흔들리는 gradient 때문에 바닥 둘레에서 계속 튄다` : ""}`,
    `up to epoch ${n}: mean loss over the last 10 epochs  η fixed at 0.1 ${sci(a)},  ${SCH6C[S6c.k]} ${sci(b)} (η now ≈ ${fx(eta, 4)})${n === 100 ? `\n→ the schedule is ${fx(a / b, 0)}× lower: with a large η, wobbly gradients keep it bouncing around the bottom` : ""}`);
}
bindSeg("g6c", v => { S6c.k = v; stopRun(S6c); S6c.ep = 100; comp6c(); upd6b(); });
$("b6cplay").addEventListener("click", () => { S6c.ep = 10; upd6b(); runSteps(S6c, 45, () => { S6c.ep = Math.min(100, S6c.ep + 2); upd6b(); }, 60, upd6b); });
$("b6cseed").addEventListener("click", () => { stopRun(S6c); S6c.seed += 1; S6c.ep = 100; comp6c(); upd6b(); });

/* ================= 7절 둘째 그림: η를 보통 눈금 vs log 눈금으로 뽑기 (2026-12-24) =================
   Section 7, second figure: drawing η evenly on a plain scale vs on a log scale (2026-12-24)
   범위 10⁻⁵ ~ 10⁻¹, 20개씩. 보통 눈금 = 길이로 고르게, log 눈금 = 지수 (−5 ~ −1)로 고르게 / range 10⁻⁵ to 10⁻¹, 20 each */
const S7c = { seed: 74, lin: [], log: [] };
function draw7c() { const r = makeRng(S7c.seed); S7c.lin = Array.from({ length: 20 }, () => 1e-5 + r.u() * (0.1 - 1e-5)); S7c.log = Array.from({ length: 20 }, () => 10 ** (-5 + 4 * r.u())); }
const dec7 = a => [0, 1, 2, 3].map(d => a.filter(v => v >= 10 ** (-5 + d) && v < 10 ** (-4 + d)).length);
const F7b = fig("cv7b", 276, (ctx, w, h, c) => {
  const L = 16, Rt = w - 16, X = v => L + (v / 0.1) * (Rt - L), XL = v => L + (Math.log10(v) + 5) / 4 * (Rt - L);
  const rows = [
    [tr("① 보통 눈금 (0 ~ 0.1)에서 고르게 20개", "① 20 drawn evenly on a plain scale (0 to 0.1)"), S7c.lin, X, c.sig],
    [tr("② 같은 20개를 log 눈금 (10⁻⁵ ~ 10⁻¹)에", "② the same 20 on a log scale (10⁻⁵ to 10⁻¹)"), S7c.lin, XL, c.sig],
    [tr("③ log 눈금에서 고르게 20개", "③ 20 drawn evenly on the log scale"), S7c.log, XL, c.ok]
  ];
  rows.forEach(([title, vals, map, cc], r) => {
    const y = 6 + r * 90, ay = y + 54;
    txt(ctx, title, L, y + 12, { color: c.ink, size: 12, w: "600" });
    // 칸 (10배씩) 배경과 칸마다 점 수 / decade bands and the count in each band
    for (let d = 0; d < 4; d++) {
      const a = map(10 ** (-5 + d)), b = map(10 ** (-4 + d));
      if (b - a > 1) { ctx.fillStyle = d % 2 ? c.wash : c.sigwash; ctx.globalAlpha = 0.8; ctx.fillRect(a, ay - 16, b - a, 22); ctx.globalAlpha = 1; }
      if (r > 0) txt(ctx, tr(`${dec7(vals)[d]}개`, `${dec7(vals)[d]}`), (a + b) / 2, ay - 21, { color: c.ink, size: 11.5, w: "700", align: "center" });
    }
    line(ctx, [[L, ay], [Rt, ay]], c.muted, 1.2);
    if (r === 0) {
      [0, 0.02, 0.04, 0.06, 0.08, 0.1].forEach(v => { line(ctx, [[X(v), ay], [X(v), ay + 4]], c.muted, 1); txt(ctx, fmtNum(v), X(v), ay + 17, { color: c.muted, size: 10.5, mono: true, align: v === 0 ? "left" : v === 0.1 ? "right" : "center" }); });
      txt(ctx, tr("10⁻²~10⁻¹ 칸 = 길이의 90%", "10⁻² to 10⁻¹ band = 90% of the length"), (X(0.01) + X(0.1)) / 2, ay - 21, { color: c.sig, size: 11.5, w: "700", align: "center" });
      txt(ctx, tr("0~0.01 = 나머지 세 칸", "0 to 0.01 = the other three"), L, ay - 21, { color: c.muted, size: 10.5 });
    } else {
      [-5, -4, -3, -2, -1].forEach(e => { const x = L + (e + 5) / 4 * (Rt - L); line(ctx, [[x, ay], [x, ay + 4]], c.muted, 1); txt(ctx, `10^${e}`, x, ay + 17, { color: c.muted, size: 10.5, mono: true, align: e === -5 ? "left" : e === -1 ? "right" : "center" }); });
    }
    vals.forEach((v, k) => dot(ctx, map(v), ay - 5 + ((k % 3) - 1) * 4, 3.6, cc, c.bg));
  });
});
function upd7b() {
  paint(F7b);
  const a = dec7(S7c.lin), b = dec7(S7c.log);
  $("r7b").textContent = tr(`칸별 점 수 (10⁻⁵~10⁻⁴, 10⁻⁴~10⁻³, 10⁻³~10⁻², 10⁻²~10⁻¹)\n보통 눈금으로 뽑기: ${a.join(", ")}   (평균: 0.02, 0.18, 1.8, 18)\nlog 눈금으로 뽑기: ${b.join(", ")}   (평균: 5, 5, 5, 5)`,
    `points per band (10⁻⁵–10⁻⁴, 10⁻⁴–10⁻³, 10⁻³–10⁻², 10⁻²–10⁻¹)\ndrawn on a plain scale: ${a.join(", ")}   (average: 0.02, 0.18, 1.8, 18)\ndrawn on a log scale: ${b.join(", ")}   (average: 5, 5, 5, 5)`);
}
$("b7cdraw").addEventListener("click", () => { S7c.seed += 1; draw7c(); upd7b(); });

// 처음 그리기
// First paint
upd1(); upd2(); upd3(); upd4(); reset4b(); upd5(); upd6(); upd7();
draw1c(); upd1b(); upd2b(); upd3b(); comp6c(); upd6b(); draw7c(); upd7b();
repaintAll();
