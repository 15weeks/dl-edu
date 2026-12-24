/* 4장 그림과 조작. 한글판(ch04-ann-practice-KR.html)과 영어판(ch04-ann-practice.html)이 같이 쓴다
   Chapter 4 figures and interactions, shared by the Korean and English pages
   미리 돌린 실험 결과와 iris data는 assets/data/ch04_data.js (tools/ch04_numbers.py가 만든다)
   Precomputed experiments and the iris data live in assets/data/ch04_data.js (made by tools/ch04_numbers.py) */
"use strict";

const D4 = CH04_DATA;
function corr(a, b) { const ma = meanOf(a), mb = meanOf(b); let sab = 0, saa = 0, sbb = 0; a.forEach((v, i) => { sab += (v - ma) * (b[i] - mb); saa += (v - ma) ** 2; sbb += (b[i] - mb) ** 2; }); return sab / Math.sqrt(saa * sbb || 1); }

/* ================= 1절 / Section 1 ================= */
// regression: y = m·x + noise에 neuron 하나(ŷ = w·x + b)를 gradient descent로 맞춘다
// Regression: fit one neuron (ŷ = w·x + b) to y = m·x + noise with gradient descent
const R1 = makeRng(4), X1 = [], E1 = [];
for (let i = 0; i < 60; i++) { X1.push(R1.n()); E1.push(R1.n()); }
const S1 = { m: 1, s: 0.5, w: 0, b: 0, hist: [], timer: 0 };
const ys1 = () => X1.map((x, i) => S1.m * x + S1.s * E1[i]);
const mse1 = () => { const y = ys1(); return meanOf(X1.map((x, i) => (S1.w * x + S1.b - y[i]) ** 2)); };
function step1() {
  const y = ys1(); let gw = 0, gb = 0;
  X1.forEach((x, i) => { const e = S1.w * x + S1.b - y[i]; gw += 2 * e * x; gb += 2 * e; });
  S1.w -= 0.1 * gw / X1.length; S1.b -= 0.1 * gb / X1.length; S1.hist.push(mse1());
}
const F1 = fig("cv1", w => (stacked(w, 260, 2, 28) ? 560 : 290), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 260), y = ys1();
  {
    const p = P[0], B = { l: p.x + 40, t: p.y + 30, w: p.w - 52, h: p.h - 76 };
    const A = axes(ctx, c, B, [-3, 3], [-6, 6], { xt: [-3, -2, -1, 0, 1, 2, 3], yt: [-6, -3, 0, 3, 6], xlabel: "x" });
    panelTitle(ctx, c, tr("data와 neuron 하나의 직선", "Data and one neuron's line"), B.l, p.y + 14);
    clipBox(ctx, B);
    line(ctx, [[A.X(-3), A.Y(-3 * S1.m)], [A.X(3), A.Y(3 * S1.m)]], c.muted, 1.4, [6, 4]);
    line(ctx, [[A.X(-3), A.Y(-3 * S1.w + S1.b)], [A.X(3), A.Y(3 * S1.w + S1.b)]], c.sig, 2.6);
    X1.forEach((x, i) => dot(ctx, A.X(x), A.Y(y[i]), 3.4, c.miss));
    ctx.restore();
    txtBg(ctx, c, tr("점선 = 진짜 slope m, 파랑 = 학습한 직선", "dashed = true slope m, blue = learned line"), B.l + 6, B.t + 13, { color: c.muted, size: 11 });
  }
  {
    const p = P[1], B = { l: p.x + 40, t: p.y + 30, w: p.w - 52, h: p.h - 76 }, n = Math.max(60, S1.hist.length);
    const top = Math.max(1, ...S1.hist, mse1()) * 1.05;
    const A = axes(ctx, c, B, [0, n], [0, top], { xt: ticksR(0, n, 4), yt: ticksR(0, top, 4), xlabel: "epoch" });
    panelTitle(ctx, c, tr("epoch마다 MSE", "MSE per epoch"), B.l, p.y + 14);
    if (S1.hist.length) line(ctx, S1.hist.map((v, i) => [A.X(i + 1), A.Y(v)]), c.fa, 2);
  }
});
function upd1() {
  paint(F1);
  const y = ys1(), yh = X1.map(x => S1.w * x + S1.b), r = corr(yh, y), L = mse1();
  const note = !S1.hist.length ? tr("학습을 누르면 시작", "press Train to start") : Math.abs(r) < 0.5 ? tr("MSE는 작아도 r이 작다: x로 y를 거의 설명하지 못한다", "the MSE is small but r is small too: x barely explains y") : tr("r이 크다: 직선이 data를 잘 설명한다", "r is large: the line explains the data well");
  $("r1").textContent = tr(
    `진짜: y = ${fx(S1.m, 1)}·x + ${fx(S1.s, 1)}·ε   학습: ŷ ≈ ${fx(S1.w)}·x + ${paren(S1.b)}   (${S1.hist.length} epoch)\nMSE ≈ ${fx(L, 3)},  r(ŷ, y) ≈ ${fx(Math.abs(S1.hist.length ? r : 0), 2)}\n→ ${note}`,
    `true: y = ${fx(S1.m, 1)}·x + ${fx(S1.s, 1)}·ε   learned: ŷ ≈ ${fx(S1.w)}·x + ${paren(S1.b)}   (${S1.hist.length} epochs)\nMSE ≈ ${fx(L, 3)},  r(ŷ, y) ≈ ${fx(Math.abs(S1.hist.length ? r : 0), 2)}\n→ ${note}`);
}
function reset1() { stopRun(S1); S1.w = 0; S1.b = 0; S1.hist = []; upd1(); }
$("b1run").addEventListener("click", () => { reset1(); runSteps(S1, 40, () => { step1(); step1(); upd1(); }, 50); });
$("b1reset").addEventListener("click", reset1);
bindRange("i1m", "o1m", v => fx(v, 1), v => { S1.m = v; reset1(); });
bindRange("i1s", "o1s", v => fx(v, 1), v => { S1.s = v; reset1(); });

/* ================= 2절 / Section 2 ================= */
// standard normal distribution의 누적 확률 Φ(t): erf 근사 (Abramowitz–Stegun 7.1.26, 오차 1.5×10⁻⁷) (2026-12-24)
// Standard normal cumulative probability Φ(t): erf approximation (Abramowitz–Stegun 7.1.26, error 1.5×10⁻⁷) (2026-12-24)
function erf4(x) { const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a); return s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a)); }
const Phi4 = t => 0.5 * (1 + erf4(t / Math.SQRT2));
// qwerties: 두 무리 (중심 (1, 1)과 (1 + d, 1), 퍼짐 1). d를 바꾸면 그 자리에서 다시 학습
// Qwerties: two groups (centres (1, 1) and (1 + d, 1), spread 1). Changing d retrains on the spot
function qwerties(d, seed = 31, n = 200) {
  const r = makeRng(seed), X = [], Y = [];
  for (let i = 0; i < n; i++) { const k = i % 2; X.push([(k ? 1 + d : 1) + r.n(), 1 + r.n()]); Y.push(k); }
  return { X, Y };
}
function trainQ(d) {
  const D = qwerties(d), net = new TinyNet([2, 8, 1], { hidden: "tanh", seed: 5, opt: { name: "adam", lr: 0.05 } });
  for (let e = 0; e < 150; e++) net.step(D.X, D.Y);
  return { D, net, acc: net.accuracy(D.X, D.Y) };
}
const DS2 = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6], ACC2 = DS2.map(d => trainQ(d).acc);
const S2 = { d: 4, cur: null };
const F2 = fig("cv2", w => (stacked(w, 260, 2, 28) ? 580 : 300), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 260), { D, net } = S2.cur;
  {
    const p = P[0], B = { l: p.x + 36, t: p.y + 30, w: p.w - 46, h: p.h - 70 }, xr = [-2.5, 10], yr = [-2.5, 4.5];
    drawField(ctx, c, B, xr, yr, (x, y) => net.probs([x, y]), { alpha: 0.35 });
    const A = axes(ctx, c, B, xr, yr, { xt: [0, 2, 4, 6, 8, 10], yt: [-2, 0, 2, 4], grid: false });
    panelTitle(ctx, c, tr(`두 무리, 중심 거리 d = ${fx(S2.d, 1)}`, `Two groups, centre distance d = ${fx(S2.d, 1)}`), B.l, p.y + 14);
    drawPoints(ctx, c, A, D.X, D.Y, { r: 3 });
  }
  {
    const p = P[1], B = { l: p.x + 44, t: p.y + 30, w: p.w - 56, h: p.h - 70 };
    const A = axes(ctx, c, B, [0, 6.5], [0.4, 1.02], { xt: [0, 1, 2, 3, 4, 5, 6], yt: [[0.5, "50%"], [0.75, "75%"], [1, "100%"]], xlabel: tr("거리 d", "distance d") });
    panelTitle(ctx, c, tr("거리에 따른 accuracy", "Accuracy vs distance"), B.l, p.y + 14);
    // 점선 = data가 정하는 한계 Φ(d/2) (2026-12-24) / dashed = the ceiling Φ(d/2) set by the data (2026-12-24)
    line(ctx, curve(A, d => Phi4(d / 2), [0, 6.5], 130), c.ok, 1.8, [6, 4]);
    line(ctx, DS2.map((d, i) => [A.X(d), A.Y(ACC2[i])]), c.sig, 2);
    DS2.forEach((d, i) => dot(ctx, A.X(d), A.Y(ACC2[i]), 3, c.sig));
    dot(ctx, A.X(S2.d), A.Y(S2.cur.acc), 6.5, c.miss, c.bg);
    line(ctx, [[A.X(2.3), A.Y(0.57)], [A.X(2.8), A.Y(0.57)]], c.sig, 2);
    txtBg(ctx, c, tr("network (2-8-1)의 accuracy", "network (2-8-1) accuracy"), A.X(2.9), A.Y(0.57) + 4, { color: c.sig, size: 11, w: "600" });
    line(ctx, [[A.X(2.3), A.Y(0.49)], [A.X(2.8), A.Y(0.49)]], c.ok, 1.8, [6, 4]);
    txtBg(ctx, c, tr("한계 Φ(d/2)", "ceiling Φ(d/2)"), A.X(2.9), A.Y(0.49) + 4, { color: c.ok, size: 11, w: "600" });
  }
});
function upd2() {
  S2.cur = trainQ(S2.d); paint(F2);
  $("r2").textContent = tr(
    `d = ${fx(S2.d, 1)}: network 2-8-1, Adam 150 epoch → accuracy ${Math.round(S2.cur.acc * 100)}%   (한계 Φ(d/2) = Φ(${fx(S2.d / 2, 2)}) ≈ ${fx(Phi4(S2.d / 2) * 100, 1)}%)\n${S2.d <= 1.5 ? "두 무리가 겹친다: 새 data까지 다 맞히는 경계는 없다" : S2.d >= 4 ? "두 무리가 멀다: 거의 다 맞힌다" : "조금 겹친다: 경계 근처 점은 틀린다"}`,
    `d = ${fx(S2.d, 1)}: network 2-8-1, Adam 150 epochs → accuracy ${Math.round(S2.cur.acc * 100)}%   (ceiling Φ(d/2) = Φ(${fx(S2.d / 2, 2)}) ≈ ${fx(Phi4(S2.d / 2) * 100, 1)}%)\n${S2.d <= 1.5 ? "the groups overlap: no boundary gets all new points right" : S2.d >= 4 ? "the groups are far apart: almost all correct" : "they overlap a little: points near the boundary are wrong"}`);
}
bindRange("i2d", "o2d", v => fx(v, 1), v => { S2.d = v; upd2(); });

/* ================= 3절 / Section 3 ================= */
// learning rate 실험: PyTorch로 미리 돌린 결과(점 = seed 5개) + 고른 learning rate를 지금 browser에서 한 번
// Learning-rate experiment: results precomputed in PyTorch (dots = 5 seeds) + one live run in the browser at the chosen rate
const LR3 = D4.lrExp, QD = qwerties(4);
const S3 = { i: 14, live: null };
function live3() {
  const lr = LR3.lrs[S3.i], net = new TinyNet([2, 16, 1], { hidden: "relu", seed: 2, opt: { name: "sgd", lr } }), hist = [];
  for (let e = 0; e < 1000; e++) { const L = net.step(QD.X, QD.Y); hist.push(isFinite(L) ? L : NaN); }
  S3.live = { hist, acc: net.accuracy(QD.X, QD.Y) };
}
const F3 = fig("cv3", w => (stacked(w, 260, 2, 28) ? 580 : 300), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 260);
  {
    const p = P[0], B = { l: p.x + 44, t: p.y + 30, w: p.w - 56, h: p.h - 76 }, lx = v => Math.log10(v);
    const A = axes(ctx, c, B, [-3.1, 0.6], [0.4, 1.02], { xt: [[-3, "0.001"], [-2, "0.01"], [-1, "0.1"], [0, "1"]], yt: [[0.5, "50%"], [0.75, "75%"], [1, "100%"]], xlabel: "learning rate (log)" });
    panelTitle(ctx, c, tr("PyTorch 실험: 1000 epoch 뒤 accuracy", "PyTorch experiment: accuracy after 1000 epochs"), B.l, p.y + 14);
    const mean = LR3.acc.map(r => meanOf(r));
    line(ctx, LR3.lrs.map((v, i) => [A.X(lx(v)), A.Y(mean[i])]), c.sig, 2);
    LR3.acc.forEach((row, i) => row.forEach((a, k) => dot(ctx, A.X(lx(LR3.lrs[i])) + (k - 2) * 1.6, A.Y(a), 2.4, c.muted)));
    const x = A.X(lx(LR3.lrs[S3.i]));
    line(ctx, [[x, B.t], [x, B.t + B.h]], c.miss, 1.4, [4, 3]);
    dot(ctx, x, A.Y(mean[S3.i]), 6, c.miss, c.bg);
  }
  {
    const p = P[1], B = { l: p.x + 44, t: p.y + 30, w: p.w - 56, h: p.h - 76 }, H = S3.live.hist, top = Math.max(0.8, ...H.filter(isFinite).slice(0, 5));
    const A = axes(ctx, c, B, [0, 1000], [0, top], { xt: [0, 250, 500, 750, 1000], yt: ticksR(0, top, 4), xlabel: "epoch" });
    panelTitle(ctx, c, tr(`이 page에서 한 번 학습: lr ≈ ${sci(LR3.lrs[S3.i])}의 loss`, `One run on this page: loss at lr ≈ ${sci(LR3.lrs[S3.i])}`), B.l, p.y + 14);
    clipBox(ctx, B); line(ctx, H.map((v, i) => [A.X(i), A.Y(isFinite(v) ? v : top)]), c.fa, 1.8); ctx.restore();
  }
});
function upd3() {
  live3(); paint(F3);
  const lr = LR3.lrs[S3.i], m = meanOf(LR3.acc[S3.i]), L = S3.live.hist[S3.live.hist.length - 1];
  $("r3").textContent = tr(
    `lr ≈ ${sci(lr)}: PyTorch seed 5개의 평균 accuracy ${Math.round(m * 100)}%   (${LR3.acc[S3.i].map(a => Math.round(a * 100) + "%").join(", ")})\n이 page에서 한 번: 1000 epoch 뒤 loss ${isFinite(L) ? fx(L, 3) : "∞"}, accuracy ${Math.round(S3.live.acc * 100)}%\n→ ${lr < 0.005 ? "너무 작다: 1000 epoch로는 덜 배웠다" : lr > 1.5 ? "크다: 아직 되지만 조금 흔들린다" : "넓은 범위에서 잘 된다"}`,
    `lr ≈ ${sci(lr)}: mean accuracy over 5 PyTorch seeds ${Math.round(m * 100)}%   (${LR3.acc[S3.i].map(a => Math.round(a * 100) + "%").join(", ")})\none run on this page: loss ${isFinite(L) ? fx(L, 3) : "∞"} after 1000 epochs, accuracy ${Math.round(S3.live.acc * 100)}%\n→ ${lr < 0.005 ? "too small: 1000 epochs are not enough" : lr > 1.5 ? "large: still works but shakes a little" : "works well over a wide range"}`);
}
bindRange("i3lr", "o3lr", v => sci(LR3.lrs[v]), v => { S3.i = v; upd3(); });

/* ================= 4절 / Section 4 ================= */
// linear layer 두 개 = matrix 하나: W = W₂W₁을 칸마다 계산하는 animation
// Two linear layers = one matrix: animation computing W = W₂W₁ cell by cell
const W14 = [[1, 0.5], [-0.5, 1]], B14 = [0.2, 0], W24 = [[0.8, -0.6], [0.6, 0.8]], B24 = [0, 0.1];
const W4 = matMul(W24, W14);
const S4 = { k: 4, timer: 0 };
const F4a = fig("cv4a", w => (w >= 600 ? 140 : 210), (ctx, w, h, c) => {
  const wide = w >= 600, k = S4.k, cur = k < 4 ? [Math.floor(k / 2), k % 2] : null;
  const y0 = 46, cw = 52;
  let x = 16;
  panelTitle(ctx, c, tr("W₂ · W₁ = W (linear layer 두 개를 matrix 하나로)", "W₂ · W₁ = W (two linear layers as one matrix)"), 16, 18);
  const m2 = drawMat(ctx, c, W24, x, y0, { label: "W₂", col: c.sig, cw, hl: (i) => cur && i === cur[0] ? c.sigwash : false });
  x += m2.w + 26; txt(ctx, "·", x - 13, y0 + 30, { color: c.muted, size: 18, align: "center", w: "700" });
  const m1 = drawMat(ctx, c, W14, x, y0, { label: "W₁", col: c.ok, cw, hl: (i, j) => cur && j === cur[1] ? c.okwash : false });
  x += m1.w + 26; txt(ctx, "=", x - 13, y0 + 30, { color: c.muted, size: 18, align: "center", w: "700" });
  drawMat(ctx, c, W4.map((r, i) => r.map((v, j) => (i * 2 + j <= k - (k < 4 ? 0 : 1) || k >= 4 ? v : "?"))), x, y0, { label: "W", col: c.miss, cw, hl: (i, j) => cur && i === cur[0] && j === cur[1] ? c.sigwash : false });
  const tx = wide ? x + 2 * cw + 30 : 16, ty = wide ? y0 + 6 : y0 + 100;
  if (cur) {
    const [i, j] = cur;
    txt(ctx, `W[${i + 1},${j + 1}] = ${fx(W24[i][0], 1)}×${paren(W14[0][j], 1)} + ${paren(W24[i][1], 1)}×${paren(W14[1][j], 1)} = ${fx(W4[i][j], 2)}`, tx, ty + 14, { color: c.ink, size: 12, mono: true });
  } else txt(ctx, tr("bias도 하나로: b = W₂b₁ + b₂ = (0.16, 0.22)", "the biases merge too: b = W₂b₁ + b₂ = (0.16, 0.22)"), tx, ty + 14, { color: c.ink, size: 12 });
  txt(ctx, tr("→ layer가 둘이어도 하는 일은 W·x + b 하나와 같다", "→ two layers do no more than a single W·x + b"), tx, ty + 40, { color: c.muted, size: 12 });
});
$("b4play").addEventListener("click", () => { S4.k = 0; paint(F4a); runSteps(S4, 4, () => { S4.k++; paint(F4a); }, 900); });

// 격자 휘기: 입력 격자 → layer 1(W₁x + b₁, activation) → layer 2(W₂h + b₂). activation이 없으면 선은 곧은 채로 남는다
// Bending a grid: input grid → layer 1 (W₁x + b₁, activation) → layer 2 (W₂h + b₂). Without an activation the lines stay straight
const S4b = { act: "none" };
const actF = v => (S4b.act === "relu" ? Math.max(0, v) : S4b.act === "tanh" ? Math.tanh(v) : v);
const lay1 = p => { const z = matVec(W14, p).map((v, i) => actF(v + B14[i])); return z; };
const lay2 = p => matVec(W24, lay1(p)).map((v, i) => v + B24[i]);
// matrix 하나로 한 번에: W·x + b, b = W₂b₁ + b₂ = (0.16, 0.22) / in one step with a single matrix: W·x + b, b = W₂b₁ + b₂ = (0.16, 0.22)
const B4 = matVec(W24, B14).map((v, i) => v + B24[i]);
const one4 = p => matVec(W4, p).map((v, i) => v + B4[i]);
const F4b = fig("cv4b", w => (w >= 600 ? Math.round((w - 40) / 3) + 40 : 3 * Math.min(w - 40, 260) + 110), (ctx, w, h, c) => {
  const wide = w >= 600, side = wide ? (w - 40) / 3 - 14 : Math.min(w - 40, 260);
  const maps = [[p => p, tr("입력", "input")], [lay1, tr("layer 1 뒤", "after layer 1")], [lay2, tr("layer 2 뒤 · 주황 점선 = W·x + b 한 번", "after layer 2 · orange dashes = one W·x + b")]];
  const lines = []; for (let k = -6; k <= 6; k++) { const v = k / 4, a = [], b = []; for (let t = 0; t <= 40; t++) { const u = -1.5 + 3 * t / 40; a.push([v, u]); b.push([u, v]); } lines.push([a, k], [b, k]); }
  const pts = [[1, 0.5], [-1, -0.8], [0.6, -1.1]];
  maps.forEach(([f, name], m) => {
    const x0 = wide ? 20 + m * (side + 21) : 20, y0 = wide ? 26 : 26 + m * (side + 36), B = { l: x0, t: y0, w: side, h: side };
    rrect(ctx, x0, y0, side, side, 6, c.bg, c.line);
    const all = lines.flatMap(([L]) => L.map(f)), xs = all.map(p => p[0]), ys = all.map(p => p[1]);
    const lo = Math.min(...xs, ...ys, -0.2), hi = Math.max(...xs, ...ys, 0.2), pad = (hi - lo) * 0.08;
    const X = v => x0 + (v - lo + pad) / (hi - lo + 2 * pad) * side, Y = v => y0 + side - (v - lo + pad) / (hi - lo + 2 * pad) * side;
    line(ctx, [[X(0), y0 + 4], [X(0), y0 + side - 4]], c.line, 1); line(ctx, [[x0 + 4, Y(0)], [x0 + side - 4, Y(0)]], c.line, 1);
    lines.forEach(([L, k], i) => line(ctx, L.map(f).map(p => [X(p[0]), Y(p[1])]), i % 2 ? c.sig : c.ok, k === 0 ? 2 : 1.1));
    pts.forEach((p, i) => { const q = f(p); dot(ctx, X(q[0]), Y(q[1]), 5, [c.fa, c.miss, c.vio][i], c.bg); });
    // 출력 칸: matrix 하나 (W = W₂W₁, b = W₂b₁ + b₂)로 한 번에 보낸 격자를 주황 점선으로 겹친다 (2026-12-24)
    // Output panel: overlay, as orange dashes, the grid sent in one step by a single matrix (W = W₂W₁, b = W₂b₁ + b₂) (2026-12-24)
    if (m === 2) {
      clipBox(ctx, B);
      lines.forEach(([L, k]) => { if (Math.abs(k) % 2 === 0) line(ctx, L.map(one4).map(p => [X(p[0]), Y(p[1])]), c.miss, 1.3, [5, 4]); });
      pts.forEach(p => { const q = one4(p); dot(ctx, X(q[0]), Y(q[1]), 8, null, c.miss); });
      ctx.restore();
    }
    txt(ctx, name, x0, y0 - 8, { color: c.ink, size: 12, w: "600" });
    if (m < 2 && wide) arrowS(ctx, x0 + side + 4, y0 + side / 2, x0 + side + 18, y0 + side / 2, c.muted, 1.4, 6);
  });
});
function upd4b() {
  paint(F4b);
  $("r4b").textContent = S4b.act === "none" ? tr("activation 없음: 출력 격자도 곧은 평행선이고, 주황 점선 (W·x + b 한 번)과 정확히 겹친다\n→ 두 layer = matrix 하나. 늘이고 돌리기만 했다", "no activation: the output grid is still straight parallel lines and lies exactly on the orange dashes (one W·x + b)\n→ two layers = one matrix; they only stretched and turned")
    : S4b.act === "relu" ? tr("ReLU: 음수를 0으로 → 격자의 음수 쪽이 축 위로 납작하게 눌린다. 출력이 주황 점선 (W·x + b 한 번)에서 벗어난다\n→ 더는 matrix 하나로 쓸 수 없다. 이렇게 꺾인 면을 다음 layer가 나누면 꺾인 경계가 된다", "ReLU: negatives become 0 → the negative side of the grid is flattened onto the axes. The output leaves the orange dashes (one W·x + b)\n→ no single matrix can do this any more. The next layer splits this bent sheet, which gives boundaries with corners")
    : tr("tanh: 바깥쪽을 −1~1로 누른다 → 격자가 휘고, 주황 점선 (W·x + b 한 번)에서 벗어난다\n→ 더는 matrix 하나로 쓸 수 없다", "tanh: squeezes the outside into −1 to 1 → the grid bends and leaves the orange dashes (one W·x + b)\n→ no single matrix can do this any more");
}
bindSeg("g4act", v => { S4b.act = v; upd4b(); });

/* ================= 5절 / Section 5 ================= */
// iris 3 class: 꽃잎 길이·너비로 학습. 그림을 누르면 그 자리의 softmax 확률
// Iris, 3 classes: trained on petal length and width. Click the figure for the softmax probabilities at that spot
const IR = D4.iris, IN = D4.irisNorm, IX = IR.map(r => [(r[0] - IN.mu[0]) / IN.sd[0], (r[1] - IN.mu[1]) / IN.sd[1]]), IY = IR.map(r => r[2]);
const NAMES5 = ["setosa", "versicolor", "virginica"];
const norm5 = (pl, pw) => [(pl - IN.mu[0]) / IN.sd[0], (pw - IN.mu[1]) / IN.sd[1]];
const S5 = { net: null, ep: 0, hist: [], probe: [4.8, 1.6], timer: 0, lay: null };
function new5() { S5.net = new TinyNet([2, 8, 3], { hidden: "tanh", seed: 9, opt: { name: "adam", lr: 0.02 } }); S5.ep = 0; S5.hist = [S5.net.loss(IX, IY)]; }
const F5 = fig("cv5", w => (stacked(w, 270, 2, 28) ? 600 : 310), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 270), net = S5.net;
  const p = P[0], B = { l: p.x + 40, t: p.y + 30, w: p.w - 50, h: p.h - 74 }, xr = [0.5, 7.5], yr = [-0.1, 2.8];
  S5.lay = { B, xr, yr };
  drawField(ctx, c, B, xr, yr, (x, y) => net.probs(norm5(x, y)), { alpha: 0.38 });
  const A = axes(ctx, c, B, xr, yr, { xt: [1, 2, 3, 4, 5, 6, 7], yt: [0, 0.5, 1, 1.5, 2, 2.5], grid: false, xlabel: tr("꽃잎 길이 (cm)", "petal length (cm)") });
  panelTitle(ctx, c, tr("iris 150송이: 꽃잎 길이 × 너비", "Iris, 150 flowers: petal length × width"), B.l, p.y + 14);
  drawPoints(ctx, c, A, IR.map(r => [r[0], r[1]]), IY, { r: 3.2 });
  const [px, py] = S5.probe; line(ctx, [[A.X(px) - 9, A.Y(py)], [A.X(px) + 9, A.Y(py)]], c.ink, 2); line(ctx, [[A.X(px), A.Y(py) - 9], [A.X(px), A.Y(py) + 9]], c.ink, 2);
  const q = P[1], C = { l: q.x + 20, t: q.y + 40, w: q.w - 30, h: q.h - 90 }, pr = net.probs(norm5(px, py)), cols = classColors(c);
  panelTitle(ctx, c, tr(`+ 자리의 softmax 출력 (길이 ${fx(px, 1)}, 너비 ${fx(py, 1)})`, `Softmax output at + (length ${fx(px, 1)}, width ${fx(py, 1)})`), C.l, q.y + 14);
  const bh = Math.min(40, C.h / 3 - 14);
  pr.forEach((v, k) => {
    const y = C.t + k * (bh + 22);
    txt(ctx, NAMES5[k], C.l, y + bh / 2 + 4, { color: cols[k], size: 12, w: "700" });
    const x0 = C.l + 86, W = C.w - 140;
    ctx.fillStyle = c.wash; ctx.fillRect(x0, y, W, bh); ctx.fillStyle = cols[k]; ctx.fillRect(x0, y, W * v, bh);
    txt(ctx, fx(v, 3), x0 + W + 8, y + bh / 2 + 4, { color: c.ink, size: 12, mono: true });
  });
  txt(ctx, tr("세 막대의 합 = 1 (softmax)", "the three bars add up to 1 (softmax)"), C.l, C.t + 3 * (bh + 22) + 6, { color: c.muted, size: 11 });
});
function upd5() {
  paint(F5);
  const acc = S5.net.accuracy(IX, IY), pr = S5.net.probs(norm5(...S5.probe)), k = pr.indexOf(Math.max(...pr));
  $("r5").textContent = tr(
    `epoch ${S5.ep}: loss ${fx(S5.hist[S5.hist.length - 1], 3)}, accuracy ${Math.round(acc * 100)}%   network 2-8-3 (출력 3개 = class 3개)\n+ 자리 예측: ${NAMES5[k]} (${Math.round(pr[k] * 100)}%)`,
    `epoch ${S5.ep}: loss ${fx(S5.hist[S5.hist.length - 1], 3)}, accuracy ${Math.round(acc * 100)}%   network 2-8-3 (3 outputs = 3 classes)\nprediction at +: ${NAMES5[k]} (${Math.round(pr[k] * 100)}%)`);
  $("b5run").textContent = S5.timer ? tr("멈춤", "Pause") : tr("학습", "Train");
}
$("b5run").addEventListener("click", () => {
  if (S5.timer) { stopRun(S5); upd5(); return; }
  runSteps(S5, 60, () => { for (let i = 0; i < 5; i++) { S5.hist.push(S5.net.step(IX, IY)); S5.ep++; } upd5(); if (S5.ep >= 300) return false; }, 60, upd5); upd5();
});
$("b5reset").addEventListener("click", () => { stopRun(S5); new5(); upd5(); });
dragOn(F5, (px, py) => { const L = S5.lay; return L && px >= L.B.l && px <= L.B.l + L.B.w && py >= L.B.t && py <= L.B.t + L.B.h ? 1 : null; }, (k, px, py) => {
  const L = S5.lay; S5.probe = [clamp(L.xr[0] + (px - L.B.l) / L.B.w * (L.xr[1] - L.xr[0]), 0.6, 7.4), clamp(L.yr[1] - (py - L.B.t) / L.B.h * (L.yr[1] - L.yr[0]), 0, 2.7)]; upd5();
});

/* ================= 6절 / Section 6 ================= */
// parameter 계산기: layer마다 (입력 × 출력 + 출력)
// Parameter counter: per layer (inputs × outputs + outputs)
const S6 = { d: 2, w: 16, out: 3 };
const sizes6 = () => [2, ...Array(S6.d).fill(S6.w), S6.out];
const F6a = fig("cv6a", 250, (ctx, w, h, c) => {
  const sz = sizes6(), L = sz.length, B = { l: 40, t: 30, w: w - 80, h: 130 };
  const show = sz.map(n => Math.min(n, 8));
  const pos = drawNet(ctx, c, show, B, { r: 7, showVals: false });
  sz.forEach((n, l) => {
    const x = pos[l][0][0];
    txt(ctx, String(n), x, B.t - 10, { color: c.ink, size: 11.5, w: "700", align: "center", mono: true });
    if (n > 8) txt(ctx, "⋮", x, B.t + B.h + 8, { color: c.muted, size: 13, align: "center" });
    if (l > 0) {
      const p = sz[l - 1] * n + n, xm = (pos[l - 1][0][0] + x) / 2;
      const bw = Math.min(68, B.w / (L - 1) - 6);
      rrect(ctx, xm - bw / 2, B.t + B.h + 22, bw, 40, 6, c.wash, c.line);
      txt(ctx, `${sz[l - 1]}×${n}+${n}`, xm, B.t + B.h + 38, { color: c.muted, size: 10, align: "center", mono: true });
      txt(ctx, commas(p), xm, B.t + B.h + 55, { color: c.ink, size: 12, align: "center", mono: true, w: "700" });
    }
  });
  const tot = sz.slice(1).reduce((s, n, l) => s + sz[l] * n + n, 0);
  txt(ctx, tr(`합계 parameter ${commas(tot)}개`, `total ${commas(tot)} parameters`), w / 2, h - 10, { color: c.miss, size: 13, w: "700", align: "center" });
});
function upd6a() {
  paint(F6a);
  const sz = sizes6(), parts = sz.slice(1).map((n, l) => `${sz[l]}×${n} + ${n} = ${sz[l] * n + n}`), tot = sz.slice(1).reduce((s, n, l) => s + sz[l] * n + n, 0);
  $("r6a").textContent = tr(`network ${sz.join("-")}\nlayer마다 (입력 × 출력 weight) + (출력 bias): ${parts.join(",  ")}\n합계 = ${commas(tot)}`,
    `network ${sz.join("-")}\nper layer (inputs × outputs weights) + (outputs biases): ${parts.join(",  ")}\ntotal = ${commas(tot)}`);
  paint(F6b);
}
bindRange("i6d", "o6d", v => String(v), v => { S6.d = v; upd6a(); });
bindRange("i6w", "o6w", v => String(v), v => { S6.w = v; upd6a(); });
bindSeg("g6o", v => { S6.out = +v; upd6a(); });
// depth × breadth: 미리 돌린 spiral 실험의 시험 accuracy (seed 3개 평균)
// Depth × breadth: test accuracy of the precomputed spiral experiment (mean of 3 seeds)
const DB = D4.depthBreadth, SP = D4.spiral, S6b = { lay: null };
const F6b = fig("cv6b", w => (w >= 600 ? 300 : 560), (ctx, w, h, c) => {
  const wide = w >= 600, side = wide ? Math.min(260, w * 0.33) : Math.min(w - 40, 260);
  const A0 = { l: 20, t: 30, w: side, h: side }, R = [-1.4, 1.4];
  panelTitle(ctx, c, tr("spiral data (300개)", "Spiral data (300 points)"), A0.l, 18);
  rrect(ctx, A0.l, A0.t, side, side, 6, c.bg, c.line);
  const A = { X: v => A0.l + (v - R[0]) / (R[1] - R[0]) * side, Y: v => A0.t + side - (v - R[0]) / (R[1] - R[0]) * side };
  drawPoints(ctx, c, A, SP.X, SP.Y, { r: 2.6 });
  const gx = wide ? A0.l + side + 70 : 70, gy = wide ? 40 : A0.t + side + 50, cw = Math.min(64, (w - gx - 20) / 5), ch = wide ? Math.min(46, (h - 70) / 5) : 40;
  S6b.lay = { gx, gy, cw, ch };
  panelTitle(ctx, c, tr("test accuracy: 깊이 × 너비", "Test accuracy: depth × width"), gx, gy - 22);
  const ok = rgb(c.ok), fa = rgb(c.fa), bg = rgb(c.bg);
  DB.grid.forEach((row, i) => row.forEach((cell, j) => {
    const t = clamp((cell.acc - 0.5) / 0.5, 0, 1), col = t > 0.5 ? mixRGB(bg, ok, (t - 0.5) * 2 * 0.8) : mixRGB(bg, fa, (0.5 - t) * 2 * 0.6);
    const x = gx + j * cw, y = gy + i * ch, cur = DB.depths[i] === S6.d && DB.widths[j] === S6.w;
    ctx.fillStyle = cssRGB(col); ctx.fillRect(x + 1, y + 1, cw - 2, ch - 2);
    if (cur) { ctx.strokeStyle = c.ink; ctx.lineWidth = 2.4; ctx.strokeRect(x + 2, y + 2, cw - 4, ch - 4); }
    txt(ctx, Math.round(cell.acc * 100) + "%", x + cw / 2, y + ch / 2 + 1, { color: c.ink, size: 11.5, align: "center", mono: true, w: "700" });
    txt(ctx, commas(cell.params), x + cw / 2, y + ch / 2 + 14, { color: c.ink, size: 9.5, align: "center", mono: true });
  }));
  DB.widths.forEach((v, j) => txt(ctx, String(v), gx + j * cw + cw / 2, gy - 6, { color: c.muted, size: 11, align: "center", mono: true }));
  DB.depths.forEach((v, i) => txt(ctx, String(v), gx - 8, gy + i * ch + ch / 2 + 4, { color: c.muted, size: 11, align: "right", mono: true }));
  txt(ctx, tr("너비 (layer마다 neuron) →", "width (neurons per layer) →"), gx + 2.5 * cw, gy + 5 * ch + 18, { color: c.muted, size: 11, align: "center" });
  ctx.save(); ctx.translate(gx - 34, gy + 2.5 * ch); ctx.rotate(-Math.PI / 2); txt(ctx, tr("깊이 (hidden layer 수) →", "depth (hidden layers) →"), 0, 0, { color: c.muted, size: 11, align: "center" }); ctx.restore();
});
// 칸을 누르면 그 network를 계산기에 (spiral은 2 class라 출력 1개)
// Clicking a cell loads that network into the counter (spiral has 2 classes, so 1 output)
dragOn(F6b, (px, py) => { const L = S6b.lay; if (!L) return null; const j = Math.floor((px - L.gx) / L.cw), i = Math.floor((py - L.gy) / L.ch); return i >= 0 && i < 5 && j >= 0 && j < 5 ? [i, j] : null; }, (k) => {
  const [i, j] = k; S6.d = DB.depths[i]; S6.w = DB.widths[j]; S6.out = 1;
  document.querySelectorAll("#g6o button[data-v]").forEach(b => b.setAttribute("aria-pressed", b.dataset.v === "1" ? "true" : "false"));
  setRange("i6d", S6.d, 0); setRange("i6w", S6.w, 0); $("o6d").textContent = S6.d; $("o6w").textContent = S6.w; upd6a();
});

/* ================= 8절 / Section 8 ================= */
// 학습된 iris network의 weight를 그대로 본다: 숫자는 다 보이지만 뜻은 바로 안 보인다
// Look straight at the trained iris network's weights: every number is visible, the meaning is not
const NET8 = new TinyNet([2, 8, 3], { hidden: "tanh", seed: 9, opt: { name: "adam", lr: 0.02 } });
for (let e = 0; e < 300; e++) NET8.step(IX, IY);
const F8 = fig("cv8", w => (w >= 640 ? 260 : 520), (ctx, w, h, c) => {
  const wide = w >= 640, NB = wide ? { l: 50, t: 34, w: w * 0.4 - 70, h: h - 60 } : { l: 50, t: 34, w: w - 100, h: 220 };
  panelTitle(ctx, c, tr("학습된 2-8-3 network (선 = weight)", "The trained 2-8-3 network (lines = weights)"), 16, 18);
  const pos = drawNet(ctx, c, [2, 8, 3], NB, { r: 8, W: NET8.W, wScale: 0.9, showVals: false });
  [tr("길이", "length"), tr("너비", "width")].forEach((s, i) => txt(ctx, s, pos[0][i][0] - 12, pos[0][i][1] + 4, { color: c.muted, size: 11, align: "right" }));
  NAMES5.forEach((s, i) => txt(ctx, s, pos[2][i][0] + 12, pos[2][i][1] + 4, { color: classColors(c)[i], size: 11, w: "700" }));
  const mx = wide ? w * 0.47 : 16, my = wide ? 46 : NB.t + NB.h + 50, cell = wide ? Math.min(26, (w - mx - 40) / 12) : Math.min(24, (w - 40) / 12);
  const heat = (M, x, y, name) => {
    const rows = M.length, cols = M[0].length, mxv = Math.max(...M.flat().map(Math.abs));
    M.forEach((r, i) => r.forEach((v, j) => { ctx.fillStyle = cssRGB(mixRGB(rgb(c.bg), rgb(v >= 0 ? c.sig : c.fa), Math.abs(v) / mxv)); ctx.fillRect(x + j * cell, y + i * cell, cell - 1, cell - 1); }));
    txt(ctx, `${name} (${rows}×${cols})`, x, y - 6, { color: c.ink, size: 11.5, w: "600" });
  };
  heat(NET8.W[0], mx, my, "W₁");
  heat(NET8.W[1], mx + 3 * cell + 30, my, "W₂");
  txt(ctx, tr("파랑 = 양수, 빨강 = 음수, 진할수록 크다", "blue = positive, red = negative, darker = larger"), mx, my + 8 * cell + 22, { color: c.muted, size: 11 });
});
function upd8() {
  paint(F8);
  const n = NET8.nParams(), w1 = NET8.W[0].map(r => "(" + r.map(v => fx(v, 2)).join(", ") + ")").slice(0, 3).join(" ");
  $("r8").textContent = tr(`parameter ${n}개 (W₁ 16 + b₁ 8 + W₂ 24 + b₂ 3), accuracy ${Math.round(NET8.accuracy(IX, IY) * 100)}%\nW₁의 첫 세 행: ${w1} …\n→ 숫자는 다 보이지만 이 표만으로는 "hidden neuron 3번은 무엇을 보나?"에 바로 답할 수 없다 (아래 그림처럼 따로 그려 봐야 보인다)`,
    `${n} parameters (W₁ 16 + b₁ 8 + W₂ 24 + b₂ 3), accuracy ${Math.round(NET8.accuracy(IX, IY) * 100)}%\nfirst three rows of W₁: ${w1} …\n→ every number is visible, but this table alone gives no direct answer to "what does hidden neuron 3 look for?" (it shows only when drawn separately, as below)`);
}

/* ================= 1절 둘째 그림: r² = 직선이 줄인 퍼짐의 몫 (2026-12-24) =================
   Section 1, second figure: r² = the share of the spread the line removes (2026-12-24)
   같은 data (seed 4, 점 60개), noise 0.5로 고정. 직선 ŷ = ȳ + t·w*(x − x̄): t = 0이면 평평한 선 (x를 안 씀), t = 1이면 가장 잘 맞는 직선 (least squares)
   Same data (seed 4, 60 points), noise fixed at 0.5. Line ŷ = ȳ + t·w*(x − x̄): t = 0 is the flat line (ignores x), t = 1 the best line (least squares) */
const S1b = { m: 1, t: 0, raf: 0 };
function fit1b() {
  const y = X1.map((x, i) => S1b.m * x + 0.5 * E1[i]), mx = meanOf(X1), my = meanOf(y);
  let sxy = 0, sxx = 0; X1.forEach((x, i) => { sxy += (x - mx) * (y[i] - my); sxx += (x - mx) ** 2; });
  const w = sxy / sxx, slope = S1b.t * w, icpt = my - slope * mx, yh = X1.map(x => slope * x + icpt);
  const varY = meanOf(y.map(v => (v - my) ** 2)), mse = meanOf(y.map((v, i) => (v - yh[i]) ** 2));
  return { y, my, w, slope, icpt, yh, varY, mse };
}
const F1b = fig("cv1b", w => (stacked(w, 300, 2, 28) ? 560 : 290), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 300), R = fit1b();
  {
    const p = P[0], B = { l: p.x + 40, t: p.y + 30, w: p.w - 52, h: p.h - 76 };
    const A = axes(ctx, c, B, [-3, 3], [-6, 6], { xt: [-3, -2, -1, 0, 1, 2, 3], yt: [-6, -3, 0, 3, 6], xlabel: "x" });
    panelTitle(ctx, c, S1b.t < 1e-9 ? tr("평평한 선 ŷ = ȳ (x를 안 쓴다)", "Flat line ŷ = ȳ (ignores x)") : tr("직선 ŷ = w·x + b", "Line ŷ = w·x + b"), B.l, p.y + 14);
    clipBox(ctx, B);
    line(ctx, [[B.l, A.Y(R.my)], [B.l + B.w, A.Y(R.my)]], c.muted, 1.2, [6, 4]);
    // 남은 오차 = 점에서 직선까지 세로 거리 / leftover error = vertical distance from each point to the line
    X1.forEach((x, i) => line(ctx, [[A.X(x), A.Y(R.y[i])], [A.X(x), A.Y(R.yh[i])]], c.fa, 1.1));
    line(ctx, [[A.X(-3), A.Y(-3 * R.slope + R.icpt)], [A.X(3), A.Y(3 * R.slope + R.icpt)]], c.sig, 2.6);
    X1.forEach((x, i) => dot(ctx, A.X(x), A.Y(R.y[i]), 3.2, c.miss));
    ctx.restore();
    txtBg(ctx, c, tr("회색 점선 = 평균 ȳ, 빨간 선 = 남은 오차", "grey dashes = mean ȳ, red = leftover error"), B.l + 6, B.t + 13, { color: c.muted, size: 11 });
  }
  {
    const p = P[1], bx = p.x + 12, bw = p.w - 24, top = Math.max(1.2, R.varY) * 1.08, X = v => bx + v / top * bw, by = p.y + 66, bh = 30;
    panelTitle(ctx, c, tr("y의 퍼짐: Var(y) = 설명한 몫 + 남은 오차", "Spread of y: Var(y) = explained + leftover"), bx, p.y + 14);
    txt(ctx, `Var(y) ≈ ${fx(R.varY, 3)}`, bx, by - 10, { color: c.ink, size: 12, w: "700", mono: true });
    rrect(ctx, bx, by, X(R.varY) - bx, bh, 4, c.wash, c.line);
    ctx.fillStyle = c.fa; ctx.globalAlpha = 0.75; ctx.fillRect(bx, by, X(R.mse) - bx, bh);
    ctx.fillStyle = c.ok; ctx.fillRect(X(R.mse), by, X(R.varY) - X(R.mse), bh); ctx.globalAlpha = 1;
    // 눈금 (모든 m에서 같은 크기, 1.3까지) / ticks (same scale for every m up to 1.3)
    ticksR(0, top, 4).forEach(v => { line(ctx, [[X(v), by + bh + 2], [X(v), by + bh + 6]], c.muted, 1); txt(ctx, fmtNum(v), X(v), by + bh + 18, { color: c.muted, size: 10, align: "center", mono: true }); });
    const r2 = R.varY > 0 ? 1 - R.mse / R.varY : 0;
    txt(ctx, tr(`빨강 = 남은 오차 MSE ≈ ${fx(R.mse, 3)}`, `red = leftover error MSE ≈ ${fx(R.mse, 3)}`), bx, by + bh + 44, { color: c.fa, size: 12, w: "700" });
    txt(ctx, tr(`초록 = 직선이 설명한 몫 ≈ ${fx(R.varY - R.mse, 3)}`, `green = part the line explains ≈ ${fx(R.varY - R.mse, 3)}`), bx, by + bh + 64, { color: c.ok, size: 12, w: "700" });
    txt(ctx, `r² = ${tr("초록", "green")} ÷ Var(y) ≈ ${fx(Math.max(0, r2), 2)}`, bx, by + bh + 94, { color: c.ink, size: 13, w: "700" });
    txt(ctx, `r = √(r²) ≈ ${fx(Math.sqrt(Math.max(0, r2)), 2)}`, bx, by + bh + 116, { color: c.ink, size: 13, w: "700", mono: true });
  }
});
function upd1b() {
  paint(F1b);
  const R = fit1b(), r2 = Math.max(0, 1 - R.mse / R.varY);
  const head = tr(`진짜 slope m = ${fx(S1b.m, 1)}, noise 0.5`, `true slope m = ${fx(S1b.m, 1)}, noise 0.5`);
  const cur = S1b.t < 1e-9 ? tr(`평평한 선 ŷ = ȳ = ${fx(R.my)}: MSE = Var(y) ≈ ${fx(R.varY, 3)}, 설명한 몫 0 → r² = 0`, `flat line ŷ = ȳ = ${fx(R.my)}: MSE = Var(y) ≈ ${fx(R.varY, 3)}, explained part 0 → r² = 0`)
    : tr(`직선 ŷ ≈ ${fx(R.slope)}·x + ${paren(R.icpt)}: MSE ≈ ${fx(R.mse, 3)}, 설명한 몫 ≈ ${fx(R.varY, 3)} − ${fx(R.mse, 3)} = ${fx(R.varY - R.mse, 3)} → r² ≈ ${fx(r2, 2)}, r ≈ ${fx(Math.sqrt(r2), 2)}`, `line ŷ ≈ ${fx(R.slope)}·x + ${paren(R.icpt)}: MSE ≈ ${fx(R.mse, 3)}, explained ≈ ${fx(R.varY, 3)} − ${fx(R.mse, 3)} = ${fx(R.varY - R.mse, 3)} → r² ≈ ${fx(r2, 2)}, r ≈ ${fx(Math.sqrt(r2), 2)}`);
  const note = S1b.t < 1 ? tr("→ '직선 돌리기'를 누르면 직선이 x를 쓰기 시작하고 빨간 선이 짧아진다", "→ press 'Turn the line': it starts using x and the red lines get shorter")
    : r2 < 0.25 ? tr("→ 직선이 줄인 몫이 거의 없다: x로 y를 거의 설명하지 못한다 (MSE는 m = 1과 같은데도)", "→ the line removes almost nothing: x barely explains y (even though the MSE equals the m = 1 case)")
    : tr("→ 퍼짐의 대부분을 직선이 줄였다: x가 y를 잘 설명한다", "→ the line removes most of the spread: x explains y well");
  $("r1b").textContent = `${head}\n${cur}\n${note}`;
  $("b1b").textContent = S1b.raf ? tr("멈춤", "Pause") : tr("직선 돌리기", "Turn the line");
}
function stop1b() { cancelAnimationFrame(S1b.raf); S1b.raf = 0; }
$("b1b").addEventListener("click", () => {
  if (S1b.raf) { stop1b(); upd1b(); return; }
  if (S1b.t >= 1) S1b.t = 0;
  if (reduceMotion) { S1b.t = 1; upd1b(); return; }
  const t0 = performance.now() - S1b.t * 1600;
  const tick = now => { S1b.t = Math.min(1, (now - t0) / 1600); if (S1b.t < 1) { S1b.raf = requestAnimationFrame(tick); upd1b(); } else { S1b.raf = 0; upd1b(); } };
  S1b.raf = requestAnimationFrame(tick); upd1b();
});
$("b1bflat").addEventListener("click", () => { stop1b(); S1b.t = 0; upd1b(); });
bindRange("i1bm", "o1bm", v => fx(v, 1), v => { S1b.m = v; upd1b(); });

/* ================= 4절 셋째 그림: 경계 — activation 없이 vs ReLU (2026-12-24) =================
   Section 4, third figure: the boundary without an activation vs with ReLU (2026-12-24)
   같은 2-8-8-1 network (parameter 105개), 같은 seed, Adam. 다른 것은 hidden layer의 activation뿐
   The same 2-8-8-1 network (105 parameters), same seed, Adam. Only the hidden activation differs */
const D4c = makeData("circles", 200, makeRng(41), 0.08);
const S4c = { nets: null, ep: 0, timer: 0 };
function reset4c() {
  stopRun(S4c);
  S4c.nets = ["linear", "relu"].map(hd => new TinyNet([2, 8, 8, 1], { hidden: hd, seed: 3, opt: { name: "adam", lr: 0.03 } }));
  S4c.ep = 0; upd4c();
}
const F4c = fig("cv4c", w => (stacked(w, 240, 2, 24) ? 600 : 310), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 24, 240), R = [-1.45, 1.45];
  S4c.nets.forEach((net, k) => {
    const p = P[k], side = Math.min(p.w - 30, p.h - 50), B = { l: p.x + Math.max(6, (p.w - side) / 2), t: p.y + 30, w: side, h: side };
    drawField(ctx, c, B, R, R, (x, y) => net.probs([x, y]), { alpha: 0.4 });
    const A = axes(ctx, c, B, R, R, { xt: [], yt: [], grid: false });
    clipBox(ctx, B); drawPoints(ctx, c, A, D4c.X, D4c.Y, { r: 3 }); ctx.restore();
    panelTitle(ctx, c, k ? tr("ReLU (2-8-8-1)", "ReLU (2-8-8-1)") : tr("activation 없음 (2-8-8-1)", "no activation (2-8-8-1)"), B.l, p.y + 16);
    txtBg(ctx, c, `accuracy ${Math.round(net.accuracy(D4c.X, D4c.Y) * 100)}%`, B.l + 6, B.t + B.h - 8, { color: c.ink, size: 12, w: "700" });
  });
});
function upd4c() {
  paint(F4c);
  const a = S4c.nets.map(n => Math.round(n.accuracy(D4c.X, D4c.Y) * 100));
  $("r4c").textContent = tr(`epoch ${S4c.ep}   (점 200개: 안쪽 원 · 바깥 고리, network 2-8-8-1 둘 다 parameter ${S4c.nets[0].nParams()}개)\nactivation 없음: accuracy ${a[0]}%   ReLU: accuracy ${a[1]}%\n→ ${S4c.ep ? "왼쪽 경계는 layer가 셋이어도 직선 하나다. 원 안과 밖을 직선 하나로는 나눌 수 없다" : "'둘 다 학습'을 누른다"}`,
    `epoch ${S4c.ep}   (200 points: inner disc · outer ring; both networks 2-8-8-1 with ${S4c.nets[0].nParams()} parameters)\nno activation: accuracy ${a[0]}%   ReLU: accuracy ${a[1]}%\n→ ${S4c.ep ? "the left boundary is one straight line even with three layers; no straight line separates inside from outside" : "press 'Train both'"}`);
  $("b4crun").textContent = S4c.timer ? tr("멈춤", "Pause") : tr("둘 다 학습", "Train both");
}
$("b4crun").addEventListener("click", () => {
  if (S4c.timer) { stopRun(S4c); upd4c(); return; }
  if (S4c.ep >= 300) reset4c();
  runSteps(S4c, 40, () => { for (let i = 0; i < 10; i++) S4c.nets.forEach(n => n.step(D4c.X, D4c.Y)); S4c.ep += 10; upd4c(); if (S4c.ep >= 300) return false; }, 50, upd4c); upd4c();
});
$("b4creset").addEventListener("click", reset4c);

/* ================= 5절 둘째 그림: softmax와 cross-entropy 계산기 (2026-12-24) =================
   Section 5, second figure: a softmax and cross-entropy calculator (2026-12-24)
   점수 z₁, z₂, z₃ → e^z → 합으로 나누기 → 확률 p. loss = −ln(정답 class의 p)
   Scores z₁, z₂, z₃ → e^z → divide by the sum → probabilities p. loss = −ln(p of the correct class) */
const S5b = { z: [2, 1, 0.1], y: 0 };
const F5b = fig("cv5b", w => (stacked(w, 280, 2, 28) ? 560 : 280), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 280), e = S5b.z.map(Math.exp), S = e[0] + e[1] + e[2], p = e.map(v => v / S), cols = classColors(c);
  {
    const q = P[0], x0 = q.x + 8, nameW = 82, zW = Math.max(60, (q.w - nameW - 16) * 0.34), zc = x0 + nameW + zW / 2, ex = x0 + nameW + zW + 10, px0 = ex + 64, pw = Math.max(40, q.x + q.w - px0 - 64);
    panelTitle(ctx, c, tr("점수 z → e^z → 확률 p", "Score z → e^z → probability p"), x0, q.y + 14);
    txt(ctx, "z", zc, q.y + 36, { color: c.muted, size: 11, align: "center", w: "600" });
    txt(ctx, "e^z", ex + 24, q.y + 36, { color: c.muted, size: 11, align: "center", w: "600" });
    txt(ctx, tr("p = e^z ÷ 합", "p = e^z ÷ sum"), px0, q.y + 36, { color: c.muted, size: 11, w: "600" });
    const rowH = Math.min(52, (q.h - 100) / 3);
    NAMES5.forEach((nm, k) => {
      const y = q.y + 50 + k * rowH, bh = Math.min(22, rowH - 12);
      if (k === S5b.y) rrect(ctx, x0 - 4, y - 4, q.w - 12, bh + 8, 6, null, c.ink, 1.6);
      txt(ctx, nm, x0 + 2, y + bh / 2 + 4, { color: cols[k], size: 12, w: "700" });
      line(ctx, [[zc, y - 2], [zc, y + bh + 2]], c.muted, 1);
      const zl = S5b.z[k] / 3 * (zW / 2);
      ctx.fillStyle = cols[k]; ctx.globalAlpha = 0.75; ctx.fillRect(Math.min(zc, zc + zl), y, Math.abs(zl), bh); ctx.globalAlpha = 1;
      txt(ctx, fx(S5b.z[k], 1), zc + (zl >= 0 ? -4 : 4), y + bh / 2 + 4, { color: c.ink, size: 11, mono: true, align: zl >= 0 ? "right" : "left" });
      txt(ctx, fx(e[k], 3), ex + 24, y + bh / 2 + 4, { color: c.ink, size: 11.5, mono: true, align: "center" });
      ctx.fillStyle = c.wash; ctx.fillRect(px0, y, pw, bh); ctx.fillStyle = cols[k]; ctx.fillRect(px0, y, pw * p[k], bh);
      txt(ctx, fx(p[k], 3), px0 + pw + 6, y + bh / 2 + 4, { color: c.ink, size: 11.5, mono: true, w: k === S5b.y ? "700" : "400" });
    });
    const yb = q.y + 50 + 3 * rowH + 8;
    txt(ctx, tr(`합 = ${fx(e[0], 3)} + ${fx(e[1], 3)} + ${fx(e[2], 3)} ≈ ${fx(S, 2)}`, `sum = ${fx(e[0], 3)} + ${fx(e[1], 3)} + ${fx(e[2], 3)} ≈ ${fx(S, 2)}`), x0, yb, { color: c.ink, size: 11.5, mono: true });
    txt(ctx, tr("세 p의 합 = 1, 테두리 = 정답 class", "the three p add up to 1; outlined = correct class"), x0, yb + 18, { color: c.muted, size: 11 });
  }
  {
    const q = P[1], B = { l: q.x + 44, t: q.y + 30, w: q.w - 56, h: q.h - 76 }, pc = p[S5b.y], L = -Math.log(pc);
    const A = axes(ctx, c, B, [0, 1], [0, 4.6], { xt: [0, 0.25, 0.5, 0.75, 1], yt: [0, 1, 2, 3, 4], xlabel: tr("정답 class의 확률 p", "probability p of the correct class") });
    panelTitle(ctx, c, tr("loss = −ln p (cross-entropy)", "loss = −ln p (cross-entropy)"), B.l, q.y + 14);
    clipBox(ctx, B); line(ctx, curve(A, v => -Math.log(Math.max(v, 1e-6)), [0.01, 1], 200), c.fa, 2); ctx.restore();
    line(ctx, [[A.X(pc), A.Y(0)], [A.X(pc), A.Y(Math.min(L, 4.6))]], c.miss, 1.2, [4, 3]);
    dot(ctx, A.X(pc), A.Y(Math.min(L, 4.6)), 6, c.miss, c.bg);
    // 글자 폭을 재서 점의 오른쪽에 안 들어가면 왼쪽에 쓴다 / measure the label; if it does not fit right of the dot, put it on the left
    const lab = `p = ${fx(pc, 3)}, loss = ${fx(L, 3)}`, lw = textW(ctx, lab, 12, "700", true), dx = A.X(pc), dy = A.Y(Math.min(L, 4.6));
    const lx = dx + 10 + lw <= B.l + B.w - 4 ? dx + 10 : Math.max(B.l + 4, dx - 10 - lw);
    txtBg(ctx, c, lab, lx, clamp(dy - 10, B.t + 30, B.t + B.h - 30), { color: c.miss, size: 12, w: "700", mono: true });
    txtBg(ctx, c, tr("p → 1이면 loss → 0", "p → 1 gives loss → 0"), B.l + B.w - 6, B.t + 14, { color: c.muted, size: 11, align: "right" });
  }
});
function upd5b() {
  paint(F5b);
  const e = S5b.z.map(Math.exp), S = e[0] + e[1] + e[2], p = e.map(v => v / S), k = p.indexOf(Math.max(...p)), L = -Math.log(p[S5b.y]);
  const zs = S5b.z.map(v => fx(v, 1)).join(", "), ps = p.map(v => fx(v, 3)).join(", ");
  $("r5b").textContent = tr(`z = (${zs}) → e^z ≈ (${e.map(v => fx(v, 3)).join(", ")}), 합 ≈ ${fx(S, 2)}\np ≈ (${ps}), 답 = ${NAMES5[k]} (가장 큰 p)\n정답 ${NAMES5[S5b.y]}: p ≈ ${fx(p[S5b.y], 3)}, loss = −ln p ≈ ${fx(L, 3)}${k === S5b.y ? "" : "  → 답이 틀렸고 loss가 크다"}`,
    `z = (${zs}) → e^z ≈ (${e.map(v => fx(v, 3)).join(", ")}), sum ≈ ${fx(S, 2)}\np ≈ (${ps}), answer = ${NAMES5[k]} (largest p)\ncorrect ${NAMES5[S5b.y]}: p ≈ ${fx(p[S5b.y], 3)}, loss = −ln p ≈ ${fx(L, 3)}${k === S5b.y ? "" : "  → the answer is wrong and the loss is large"}`);
}
[0, 1, 2].forEach(k => bindRange(`i5z${k + 1}`, `o5z${k + 1}`, v => fx(v, 1), v => { S5b.z[k] = v; upd5b(); }));
bindSeg("g5y", v => { S5b.y = +v; upd5b(); });

/* ================= 7절: forward 따라가기 — 두 가지 쓰기, 같은 계산 (2026-12-24) =================
   Section 7: follow the forward pass — two ways of writing, one calculation (2026-12-24)
   2-16-16-3 network (ReLU, seed 7)에 꽃 4송이 (5절의 iris, 표준화한 꽃잎 길이·너비)를 한 batch로 넣는다
   Feed four flowers (section 5's iris, standardised petal length and width) as one batch through a 2-16-16-3 network (ReLU, seed 7) */
const NET7 = new TinyNet([2, 16, 16, 3], { hidden: "relu", seed: 7 }), PICK7 = [0, 50, 100, 70];
// 단계마다 (4 × n) 값: 0 입력, 1 Linear, 2 ReLU, 3 Linear, 4 ReLU, 5 Linear / values (4 × n) per step: 0 input, 1 Linear, 2 ReLU, 3 Linear, 4 ReLU, 5 Linear
const VALS7 = (() => {
  const out = [[], [], [], [], [], []];
  PICK7.forEach(i => { const f = NET7.forward(IX[i]); out[0].push(IX[i]); out[1].push(f.zs[0]); out[2].push(f.as[1]); out[3].push(f.zs[1]); out[4].push(f.as[2]); out[5].push(f.zs[2]); });
  return out;
})();
const STEP7 = [
  { box: "x", n: 2, par: 0, seq: null, cls: [0, "x"] },
  { box: "Linear(2, 16)", n: 16, par: 2 * 16 + 16, seq: [1, "nn.Linear(2, 16)"], cls: [1, "self.fc1(x)"] },
  { box: "ReLU", n: 16, par: 0, seq: [1, "nn.ReLU()"], cls: [1, "torch.relu(self.fc1(x))"] },
  { box: "Linear(16, 16)", n: 16, par: 16 * 16 + 16, seq: [2, "nn.Linear(16, 16)"], cls: [2, "self.fc2(x)"] },
  { box: "ReLU", n: 16, par: 0, seq: [2, "nn.ReLU()"], cls: [2, "torch.relu(self.fc2(x))"] },
  { box: "Linear(16, 3)", n: 3, par: 16 * 3 + 3, seq: [3, "nn.Linear(16, 3)"], cls: [3, "self.out(x)"] }
];
const CODE7 = {
  seq: ["net = nn.Sequential(", "    nn.Linear(2, 16), nn.ReLU(),", "    nn.Linear(16, 16), nn.ReLU(),", "    nn.Linear(16, 3))"],
  cls: ["def forward(self, x):", "    x = torch.relu(self.fc1(x))", "    x = torch.relu(self.fc2(x))", "    return self.out(x)"]
};
const S7 = { k: 0, timer: 0 };
// code 한 덩어리를 그리고 지금 단계의 부분을 칠한다 / draw one code listing and shade the part for the current step
function code7(ctx, c, lines, hl, x, y, wd, title) {
  const lh = 19, H = lines.length * lh + 34;
  rrect(ctx, x, y, wd, H, 6, c.wash, c.line);
  txt(ctx, title, x + 10, y + 17, { color: c.muted, size: 11, w: "600" });
  lines.forEach((s, i) => {
    const yy = y + 34 + i * lh;
    if (hl && hl[0] === i) {
      const at = s.indexOf(hl[1]);
      if (at >= 0) { const x0 = x + 10 + textW(ctx, s.slice(0, at), 11.5, "400", true), ww = textW(ctx, hl[1], 11.5, "400", true); ctx.fillStyle = c.sigwash; ctx.fillRect(x0 - 2, yy - 13, ww + 4, 18); line(ctx, [[x0, yy + 4], [x0 + ww, yy + 4]], c.sig, 2); }
    }
    txt(ctx, s, x + 10, yy, { color: c.ink, size: 11.5, mono: true });
  });
  return H;
}
const F7 = fig("cv7", w => (w >= 700 ? 306 : 690), (ctx, w, h, c) => {
  const wide = w >= 700, k = S7.k, n = STEP7.length;
  panelTitle(ctx, c, tr("꽃 4송이를 한 batch로: 단계마다 모양 (batch, 숫자 수)", "Four flowers as one batch: the shape (batch, numbers) after each step"), 12, 18);
  // 위 (또는 왼쪽): 단계 상자와 값 격자 / top (or left): step boxes and value grids
  const colW = wide ? (w - 24) / n : 0, rowH = wide ? 0 : 62;
  STEP7.forEach((st, i) => {
    const on = i <= k, cur = i === k;
    const bx = wide ? 12 + i * colW + 4 : 12, by = wide ? 34 : 34 + i * rowH, bw = wide ? colW - 8 : 128, bh = 30;
    ctx.save(); ctx.globalAlpha = on ? 1 : 0.3;
    rrect(ctx, bx, by, bw, bh, 6, cur ? c.sigwash : c.bg, cur ? c.sig : c.line, cur ? 2 : 1.2);
    txt(ctx, st.box, bx + bw / 2, by + 19, { color: c.ink, size: 11.5, mono: true, align: "center", w: cur ? "700" : "400" });
    if (wide && i < n - 1) arrowS(ctx, bx + bw + 1, by + bh / 2, bx + bw + 7, by + bh / 2, c.muted, 1.2, 4);
    // 값 격자: 4행 × n열, 파랑 = 양수, 빨강 = 음수, 빈 칸 = 0 / value grid: 4 rows × n columns, blue = positive, red = negative, blank = 0
    const V = VALS7[i], cell = wide ? Math.min(7, (bw - 4) / 16) : 7, gx = wide ? bx + (bw - st.n * cell) / 2 : bx + bw + 14, gy = wide ? by + bh + 10 : by + 2;
    const mx = Math.max(1e-9, ...V.flat().map(Math.abs));
    V.forEach((row, r) => row.forEach((v, j) => { ctx.fillStyle = Math.abs(v) < 1e-12 ? c.bg : cssRGB(mixRGB(rgb(c.bg), rgb(v > 0 ? c.sig : c.fa), 0.25 + 0.75 * Math.min(1, Math.abs(v) / mx))); ctx.fillRect(gx + j * cell, gy + r * cell, cell - 1, cell - 1); }));
    ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.strokeRect(gx - 0.5, gy - 0.5, st.n * cell, 4 * cell);
    const sx = wide ? bx + bw / 2 : gx + 16 * cell + 12, sy = wide ? gy + 4 * cell + 16 : by + 14;
    txt(ctx, `(4, ${st.n})`, sx, sy, { color: c.ink, size: 11.5, mono: true, align: wide ? "center" : "left", w: "700" });
    txt(ctx, st.par ? tr(`parameter ${st.par}`, `${st.par} parameters`) : tr("parameter 0", "0 parameters"), sx, sy + 16, { color: st.par ? c.miss : c.muted, size: 11, align: wide ? "center" : "left" });
    ctx.restore();
  });
  // 아래: 두 가지 code, 같은 단계를 칠한다 / below: the two code listings, same step shaded
  const st = STEP7[k], cy = wide ? 160 : 34 + n * rowH + 10;
  const cw = wide ? (w - 36) / 2 : w - 24;
  const h1 = code7(ctx, c, CODE7.seq, st.seq, 12, cy, cw, tr("1) Sequential", "1) Sequential"));
  code7(ctx, c, CODE7.cls, st.cls, wide ? 24 + cw : 12, wide ? cy : cy + h1 + 10, cw, tr("2) class의 forward", "2) the class's forward"));
  const done = STEP7.slice(0, k + 1).reduce((s, v) => s + v.par, 0);
  txt(ctx, tr(`지금까지 parameter ${done} / 전체 371`, `parameters so far ${done} / total 371`), 12, h - 10, { color: c.miss, size: 12.5, w: "700" });
});
function upd7() {
  paint(F7);
  const st = STEP7[S7.k], done = STEP7.slice(0, S7.k + 1).reduce((s, v) => s + v.par, 0);
  const what = [
    tr("입력 x: 꽃 4송이 × (길이, 너비) → 모양 (4, 2). 첫째 수 4 = batch (한 번에 넣는 sample 수). weight는 학습 전 처음 값", "input x: 4 flowers × (length, width) → shape (4, 2). The first number, 4, is the batch (samples fed at once). The weights are the untrained starting values"),
    tr("nn.Linear(2, 16) = self.fc1: 꽃마다 W·x + b → (4, 16). weight 2×16 + bias 16 = 48", "nn.Linear(2, 16) = self.fc1: W·x + b for each flower → (4, 16). weight 2×16 + bias 16 = 48"),
    tr("nn.ReLU() = torch.relu: 음수 칸 (빨강)이 0 (빈 칸)이 된다. 모양은 그대로, parameter 없음", "nn.ReLU() = torch.relu: negative cells (red) become 0 (blank). Same shape, no parameters"),
    tr("nn.Linear(16, 16) = self.fc2: (4, 16) → (4, 16). 16×16 + 16 = 272", "nn.Linear(16, 16) = self.fc2: (4, 16) → (4, 16). 16×16 + 16 = 272"),
    tr("nn.ReLU() = torch.relu: 다시 음수를 0으로", "nn.ReLU() = torch.relu: negatives to 0 again"),
    tr("nn.Linear(16, 3) = self.out: (4, 3) = 꽃마다 class 점수 3개 (softmax 전). 16×3 + 3 = 51", "nn.Linear(16, 3) = self.out: (4, 3) = three class scores per flower (before softmax). 16×3 + 3 = 51")
  ][S7.k];
  $("r7").textContent = tr(`${S7.k}단계 / 5: ${what}\n지금까지 parameter ${done} (전체 48 + 272 + 51 = 371). 두 code는 같은 줄을 같은 순서로 지난다`,
    `step ${S7.k} / 5: ${what}\nparameters so far ${done} (total 48 + 272 + 51 = 371). Both listings pass the same pieces in the same order`);
  $("b7step").textContent = S7.k >= STEP7.length - 1 ? tr("처음으로", "Back to start") : tr("forward 한 걸음", "One forward step");
}
$("b7step").addEventListener("click", () => { stopRun(S7); S7.k = S7.k >= STEP7.length - 1 ? 0 : S7.k + 1; upd7(); });
$("b7play").addEventListener("click", () => { S7.k = 0; upd7(); runSteps(S7, STEP7.length - 1, () => { S7.k++; upd7(); }, 900); });

/* ================= 8절 둘째 그림: hidden neuron 하나씩 보기 (2026-12-24) =================
   Section 8, second figure: look at one hidden neuron at a time (2026-12-24)
   NET8 (5절과 같은 2-8-3, seed 9, 300 epoch)의 hidden neuron k: h = tanh(w·x + b). x = 표준화한 (길이, 너비)
   Hidden neuron k of NET8 (the same 2-8-3 as section 5, seed 9, 300 epochs): h = tanh(w·x + b), x = standardised (length, width) */
const S8b = { k: 2 };
const F8b = fig("cv8b", w => (stacked(w, 300, 2, 28) ? 600 : 300), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 300), k = S8b.k, wk = NET8.W[0][k], bk = NET8.b[0][k];
  {
    const p = P[0], B = { l: p.x + 40, t: p.y + 30, w: p.w - 50, h: p.h - 74 }, xr = [0.5, 7.5], yr = [-0.1, 2.8];
    const cell = 4, nx = Math.max(2, Math.round(B.w / cell)), ny = Math.max(2, Math.round(B.h / cell));
    const off = document.createElement("canvas"); off.width = nx; off.height = ny;
    const ox = off.getContext("2d"), img = ox.createImageData(nx, ny), bg = rgb(c.bg), pos = rgb(c.sig), neg = rgb(c.fa);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const xv = norm5(xr[0] + (i + 0.5) / nx * (xr[1] - xr[0]), yr[1] - (j + 0.5) / ny * (yr[1] - yr[0])), hv = Math.tanh(wk[0] * xv[0] + wk[1] * xv[1] + bk);
      const v = mixRGB(bg, hv > 0 ? pos : neg, 0.6 * Math.abs(hv)), q = (j * nx + i) * 4;
      img.data[q] = v[0]; img.data[q + 1] = v[1]; img.data[q + 2] = v[2]; img.data[q + 3] = 255;
    }
    ox.putImageData(img, 0, 0); ctx.save(); ctx.imageSmoothingEnabled = true; ctx.drawImage(off, B.l, B.t, B.w, B.h); ctx.restore();
    const A = axes(ctx, c, B, xr, yr, { xt: [1, 2, 3, 4, 5, 6, 7], yt: [0, 0.5, 1, 1.5, 2, 2.5], grid: false, xlabel: tr("꽃잎 길이 (cm)", "petal length (cm)") });
    panelTitle(ctx, c, tr(`hidden neuron ${k + 1}: h = tanh(w·x + b)`, `hidden neuron ${k + 1}: h = tanh(w·x + b)`), B.l, p.y + 14);
    clipBox(ctx, B);
    // h = 0인 직선: 길이 축을 따라 촘촘히 계산해 이어 그린다 / the line h = 0, traced densely along the length axis
    const zero = [];
    for (let i = 0; i <= 200; i++) { const pl = xr[0] + (xr[1] - xr[0]) * i / 200, u = (pl - IN.mu[0]) / IN.sd[0]; if (Math.abs(wk[1]) > 1e-9) zero.push([A.X(pl), A.Y((-(wk[0] * u + bk) / wk[1]) * IN.sd[1] + IN.mu[1])]); }
    if (zero.length) line(ctx, zero, c.ink, 1.6, [6, 4]);
    drawPoints(ctx, c, A, IR.map(r => [r[0], r[1]]), IY, { r: 3 });
    ctx.restore();
    txtBg(ctx, c, tr("파랑 h > 0, 빨강 h < 0, 점선 h = 0", "blue h > 0, red h < 0, dashes h = 0"), B.l + 6, B.t + 13, { color: c.muted, size: 11 });
  }
  {
    const q = P[1], C = { l: q.x + 20, t: q.y + 44, w: q.w - 30 }, out = NET8.W[1].map(r => r[k]), mx = Math.max(1, ...NET8.W[1].flat().map(Math.abs)), cols = classColors(c);
    panelTitle(ctx, c, tr(`neuron ${k + 1} → 출력 class weight`, `neuron ${k + 1} → output class weights`), C.l, q.y + 14);
    const zc = C.l + 96 + (C.w - 150) / 2, half = (C.w - 150) / 2;
    line(ctx, [[zc, C.t - 6], [zc, C.t + 3 * 38]], c.muted, 1);
    out.forEach((v, j) => {
      const y = C.t + j * 38;
      txt(ctx, NAMES5[j], C.l, y + 15, { color: cols[j], size: 12, w: "700" });
      const L = v / mx * half; ctx.fillStyle = v >= 0 ? c.sig : c.fa; ctx.globalAlpha = 0.8; ctx.fillRect(Math.min(zc, zc + L), y, Math.abs(L), 22); ctx.globalAlpha = 1;
      txt(ctx, (v >= 0 ? "+" : "") + fx(v, 2), zc + half + 8, y + 15, { color: c.ink, size: 11.5, mono: true });
    });
    const ty = C.t + 3 * 38 + 16;
    txt(ctx, tr(`입력 weight w = (${fx(wk[0], 2)}, ${fx(wk[1], 2)})`, `input weights w = (${fx(wk[0], 2)}, ${fx(wk[1], 2)})`), C.l, ty, { color: c.ink, size: 11.5, mono: true });
    txt(ctx, `bias b = ${fx(bk, 2)}`, C.l, ty + 18, { color: c.ink, size: 11.5, mono: true });
    txt(ctx, tr("양수 weight: h > 0 쪽이 그 class 점수를 올린다", "positive weight: the h > 0 side raises that score"), C.l, ty + 42, { color: c.muted, size: 11 });
    txt(ctx, tr("답 = neuron 8개의 h를 이 weight로 섞은 것", "answer = the 8 neurons' h mixed by these weights"), C.l, ty + 60, { color: c.muted, size: 11 });
  }
});
function upd8b() {
  paint(F8b);
  const k = S8b.k, out = NET8.W[1].map(r => r[k]), big = out.indexOf(Math.max(...out));
  $("r8b").textContent = tr(`hidden neuron ${k + 1}: 직선 하나 (점선)를 경계로 h가 −1 쪽과 +1 쪽으로 갈린다\n출력 weight: setosa ${fx(out[0], 2)}, versicolor ${fx(out[1], 2)}, virginica ${fx(out[2], 2)} → h > 0이면 ${NAMES5[big]} 점수를 가장 많이 올린다\n→ 하나씩은 "직선 하나로 가르기"로 읽힌다. 답은 이런 neuron 8개를 섞은 것이라 한눈에 읽기 어렵다`,
    `hidden neuron ${k + 1}: one straight line (dashes) splits h into a −1 side and a +1 side\noutput weights: setosa ${fx(out[0], 2)}, versicolor ${fx(out[1], 2)}, virginica ${fx(out[2], 2)} → h > 0 raises ${NAMES5[big]}'s score the most\n→ one at a time, each reads as "split by one straight line"; the answer mixes eight of them, which is hard to read at a glance`);
}
bindSeg("g8n", v => { S8b.k = +v; upd8b(); });

// 처음 그리기
// First paint
upd1(); upd1b(); upd2(); upd3(); paint(F4a); upd4b(); reset4c(); new5(); upd5(); upd5b(); upd6a(); upd7(); upd8(); upd8b();
repaintAll();
