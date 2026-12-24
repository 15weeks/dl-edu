/* 3장 그림과 조작. 한글판(ch03-neural-networks-KR.html)과 영어판(ch03-neural-networks.html)이 같이 쓴다. 공통 도구는 assets/dlfig.js
   Chapter 3 figures and interactions, shared by the Korean and English pages. Shared helpers live in assets/dlfig.js */
"use strict";

const sigm = z => 1 / (1 + Math.exp(-z));
// 소수 d자리로 쓰고 끝의 0을 지운다 (정확한 값을 "="로 쓸 때)
// Write with d decimals and drop trailing zeros (for exact values after "=")
const ft = (v, d) => fx(v, d).replace(/(\.\d*?)0+$/, "$1").replace(/\.$/, "");

/* ================= 2절 / Section 2 ================= */
// neuron 하나: 입력 × weight를 더하고(Σ) activation을 지나 출력
// One neuron: inputs × weights are summed (Σ), then pass through the activation to the output
const S2 = { x: [1, 2], w: [0.5, -0.25], b: 0.5, act: "sig" };
const F2 = fig("cv2", 250, (ctx, w, h, c) => {
  const z = S2.w[0] * S2.x[0] + S2.w[1] * S2.x[1] + S2.b, a = S2.act === "sig" ? sigm(z) : z > 0 ? 1 : 0;
  const xi = Math.max(34, w * 0.07), xs = w * 0.42, xa = w * 0.64, xo = w - Math.max(40, w * 0.08), yc = 132, ys = [70, 194];
  ys.forEach((y, i) => {
    const wv = S2.w[i], col = wv >= 0 ? c.sig : c.fa;
    line(ctx, [[xi + 20, y], [xs - 28, yc]], col, 1 + Math.min(5, Math.abs(wv) * 3));
    txtBg(ctx, c, `w${SUB(i + 1)} = ${fx(wv)}`, (xi + xs) / 2, (y + yc) / 2 + (i ? 16 : -8), { color: col, size: 12, w: "700", align: "center" });
    dot(ctx, xi, y, 20, c.bg, c.ink); txt(ctx, fx(S2.x[i], 1), xi, y + 4, { color: c.ink, size: 12, mono: true, align: "center", w: "600" });
    txt(ctx, `x${SUB(i + 1)}`, xi, y - 26, { color: c.muted, size: 11.5, align: "center" });
  });
  line(ctx, [[xs, 40], [xs, yc - 28]], c.vio, 1.6, [4, 3]);
  txtBg(ctx, c, `+ b = ${fx(S2.b)}`, xs, 34, { color: c.vio, size: 12, w: "700", align: "center" });
  dot(ctx, xs, yc, 28, c.wash, c.ink); txt(ctx, "Σ", xs, yc - 4, { color: c.ink, size: 17, align: "center", w: "700" });
  txtBg(ctx, c, `z = ${ft(z, 3)}`, xs, yc + 46, { color: c.ink, size: 11.5, mono: true, align: "center", w: "600" });
  arrowS(ctx, xs + 30, yc, xa - 50, yc, c.muted, 1.6, 7);
  // activation 상자: 작은 그래프 위에 z의 위치
  // Activation box: where z sits on a small plot
  const bw = 96, bh = 76, bx = xa - bw / 2, by = yc - bh / 2;
  rrect(ctx, bx, by, bw, bh, 8, c.surface || c.bg, c.ink);
  const X = v => bx + 8 + (v + 4) / 8 * (bw - 16), Y = v => by + bh - 10 - v * (bh - 24);
  line(ctx, [[bx + 6, Y(0)], [bx + bw - 6, Y(0)]], c.line, 1);
  const pts = []; for (let i = 0; i <= 60; i++) { const v = -4 + 8 * i / 60; pts.push([X(v), Y(S2.act === "sig" ? sigm(v) : v > 0 ? 1 : 0)]); }
  line(ctx, pts, c.ok, 2);
  const zc = clamp(z, -4, 4); dot(ctx, X(zc), Y(a), 4.5, c.miss);
  txt(ctx, S2.act === "sig" ? "sigmoid" : "step", xa, by - 6, { color: c.ok, size: 11.5, w: "700", align: "center" });
  arrowS(ctx, xa + bw / 2 + 2, yc, xo - 26, yc, c.muted, 1.6, 7);
  dot(ctx, xo, yc, 24, c.okwash, c.ok); txt(ctx, fx(a, S2.act === "sig" ? 3 : 0), xo, yc + 4, { color: c.ink, size: 12, mono: true, align: "center", w: "700" });
  txt(ctx, "ŷ", xo, yc - 30, { color: c.muted, size: 12, align: "center" });
});
function upd2() {
  paint(F2);
  const [x1, x2] = S2.x, [w1, w2] = S2.w, z = w1 * x1 + w2 * x2 + S2.b, a = S2.act === "sig" ? sigm(z) : z > 0 ? 1 : 0;
  $("r2").textContent = tr(
    `z = w₁x₁ + w₂x₂ + b = ${fx(w1)} × ${paren(x1, 1)} + ${paren(w2)} × ${paren(x2, 1)} + ${paren(S2.b)} = ${ft(z, 3)}\nŷ = ${S2.act === "sig" ? `σ(${ft(z, 3)}) = 1 ÷ (1 + e^${-z < 0 ? "(" + ft(-z, 3) + ")" : ft(-z, 3)}) ≈ ${fx(a, 3)}` : `step(${ft(z, 3)}) = ${a}  (z > 0이면 1, 아니면 0)`}`,
    `z = w₁x₁ + w₂x₂ + b = ${fx(w1)} × ${paren(x1, 1)} + ${paren(w2)} × ${paren(x2, 1)} + ${paren(S2.b)} = ${ft(z, 3)}\nŷ = ${S2.act === "sig" ? `σ(${ft(z, 3)}) = 1 ÷ (1 + e^${-z < 0 ? "(" + ft(-z, 3) + ")" : ft(-z, 3)}) ≈ ${fx(a, 3)}` : `step(${ft(z, 3)}) = ${a}  (1 if z > 0, else 0)`}`);
}
bindRange("i2x1", "o2x1", v => fx(v, 1), v => { S2.x[0] = v; upd2(); });
bindRange("i2x2", "o2x2", v => fx(v, 1), v => { S2.x[1] = v; upd2(); });
bindRange("i2w1", "o2w1", v => fx(v), v => { S2.w[0] = v; upd2(); });
bindRange("i2w2", "o2w2", v => fx(v), v => { S2.w[1] = v; upd2(); });
bindRange("i2b", "o2b", v => fx(v), v => { S2.b = v; upd2(); });
bindSeg("g2a", v => { S2.act = v; upd2(); });

/* ================= 3절 / Section 3 ================= */
// perceptron 경계선: w 화살표 끝을 끌면 선이 돈다. 선은 언제나 w에 수직
// Perceptron boundary: drag the tip of the w arrow to turn the line. The line is always perpendicular to w
const DATA3 = { blobs: makeData("blobs", 60, makeRng(11), 0.11), xor: makeData("xor", 60, makeRng(12), 0.06) };
const S3 = { d: "blobs", w: [0.4, -1], b: 0.2, timer: 0, idx: 0, pick: -1, ups: 0, lay: null };
const pred3 = p => (S3.w[0] * p[0] + S3.w[1] * p[1] + S3.b > 0 ? 1 : 0);
const F3 = fig("cv3", w => Math.round(clamp(w * 0.62, 260, 400)), (ctx, w, h, c) => {
  const B = { l: 36, t: 12, w: w - 50, h: h - 42 }, R = equalRange(B, 1.7);
  S3.lay = { B, R };
  const D = DATA3[S3.d], A0 = { X: v => B.l + (v - R.xr[0]) / (R.xr[1] - R.xr[0]) * B.w, Y: v => B.t + B.h - (v - R.yr[0]) / (R.yr[1] - R.yr[0]) * B.h };
  drawField(ctx, c, B, R.xr, R.yr, (x, y) => { const p = sigm(6 * (S3.w[0] * x + S3.w[1] * y + S3.b)); return [1 - p, p]; }, { alpha: 0.3 });
  const A = axes(ctx, c, B, R.xr, R.yr, { xt: intTicks(R.xr), yt: [-1, 0, 1], grid: false, xlabel: "" });
  clipBox(ctx, B);
  // 경계선 w₁x + w₂y + b = 0
  // Boundary w₁x + w₂y + b = 0
  const [w1, w2] = S3.w, n2 = w1 * w1 + w2 * w2;
  if (n2 > 1e-9) {
    const fx0 = -S3.b * w1 / n2, fy0 = -S3.b * w2 / n2, dx = -w2, dy = w1, L = 10;
    line(ctx, [[A.X(fx0 - dx * L), A.Y(fy0 - dy * L)], [A.X(fx0 + dx * L), A.Y(fy0 + dy * L)]], c.ink, 2.2);
  }
  ctx.restore();
  drawPoints(ctx, c, A, D.X, D.Y);
  D.X.forEach((p, i) => { if (pred3(p) !== D.Y[i]) dot(ctx, A.X(p[0]), A.Y(p[1]), 7.5, null, c.fa); });
  if (S3.pick >= 0) dot(ctx, A.X(D.X[S3.pick][0]), A.Y(D.X[S3.pick][1]), 11, null, c.ink);
  arrow(ctx, A.X(0), A.Y(0), A.X(w1), A.Y(w2), c.vio, 2.6);
  dot(ctx, A.X(w1), A.Y(w2), 7, c.vio, c.bg);
  txtBg(ctx, c, "w", A.X(w1) + 10, A.Y(w2) - 8, { color: c.vio, size: 13, w: "700" });
  txtBg(ctx, c, tr("보라 점을 끌어 w를 바꾼다", "drag the violet dot to change w"), B.l + 6, B.t + 14, { color: c.vio, size: 11, w: "600" });
});
function errs3() { const D = DATA3[S3.d]; return D.X.reduce((s, p, i) => s + (pred3(p) !== D.Y[i] ? 1 : 0), 0); }
function upd3(note) {
  paint(F3);
  const e = errs3(), [w1, w2] = S3.w;
  $("r3").textContent = tr(
    `경계선: ${fx(w1)}·x₁ + ${paren(w2)}·x₂ + ${paren(S3.b)} = 0   (w = (${fx(w1)}, ${fx(w2)})에 수직)\n틀린 점 (빨간 테두리): ${e}개 / ${DATA3[S3.d].X.length}개   perceptron 고침: ${S3.ups}번${note ? "\n→ " + note : ""}`,
    `boundary: ${fx(w1)}·x₁ + ${paren(w2)}·x₂ + ${paren(S3.b)} = 0   (perpendicular to w = (${fx(w1)}, ${fx(w2)}))\nwrong points (red ring): ${e} of ${DATA3[S3.d].X.length}   perceptron updates: ${S3.ups}${note ? "\n→ " + note : ""}`);
}
function reset3() { stopRun(S3); S3.w = [0.4, -1]; S3.b = 0.2; S3.idx = 0; S3.pick = -1; S3.ups = 0; setRange("i3b", S3.b); upd3(); }
// perceptron 학습 규칙: 틀린 점을 만나면 w ← w + η(y − ŷ)x, b ← b + η(y − ŷ)
// Perceptron learning rule: on a wrong point, w ← w + η(y − ŷ)x, b ← b + η(y − ŷ)
function learn3() {
  const D = DATA3[S3.d], n = D.X.length; let clean = 0;
  runSteps(S3, 400, () => {
    for (let k = 0; k < n; k++) {
      const i = (S3.idx + k) % n, p = D.X[i], e = D.Y[i] - pred3(p);
      if (e !== 0) {
        S3.w = [S3.w[0] + 0.3 * e * p[0], S3.w[1] + 0.3 * e * p[1]]; S3.b += 0.3 * e; S3.ups++;
        S3.idx = (i + 1) % n; S3.pick = i; setRange("i3b", clamp(S3.b, -2, 2)); upd3(); return S3.ups < 60;
      }
    }
    S3.pick = -1; upd3(tr("틀린 점이 없다: 직선 하나로 나뉜다", "no wrong points: one straight line separates them")); return false;
  }, 260, () => { if (errs3() > 0) upd3(tr("60번 고쳐도 틀린 점이 남는다: 이 data는 직선 하나로 나눌 수 없다 (XOR). 그래서 layer를 쌓는다", "still wrong after 60 updates: no single straight line separates this data (XOR). That is why we stack layers")); });
}
bindRange("i3b", "o3b", v => fx(v), v => { stopRun(S3); S3.b = v; upd3(); });
bindSeg("g3d", v => { S3.d = v; reset3(); });
$("b3learn").addEventListener("click", learn3);
$("b3reset").addEventListener("click", reset3);
dragOn(F3, (px, py) => {
  const L = S3.lay; if (!L) return null;
  const x = L.R.xr[0] + (px - L.B.l) / L.B.w * (L.R.xr[1] - L.R.xr[0]), y = L.R.yr[1] - (py - L.B.t) / L.B.h * (L.R.yr[1] - L.R.yr[0]);
  return Math.hypot(x - S3.w[0], y - S3.w[1]) < 0.35 ? 1 : null;
}, (k, px, py) => {
  const L = S3.lay; stopRun(S3);
  S3.w = [L.R.xr[0] + (px - L.B.l) / L.B.w * (L.R.xr[1] - L.R.xr[0]), L.R.yr[1] - (py - L.B.t) / L.B.h * (L.R.yr[1] - L.R.yr[0])].map(v => Math.round(clamp(v, -1.6, 1.6) * 20) / 20);
  S3.pick = -1; upd3();
});

/* ================= 4절, 6절 / Sections 4 and 6 ================= */
// 2-2-1 network: x → h = σ(W₁x + b₁) → ŷ = σ(W₂h + b₂). 4절은 앞으로, 6절은 거꾸로
// 2-2-1 network: x → h = σ(W₁x + b₁) → ŷ = σ(W₂h + b₂). Section 4 goes forward, section 6 goes backward
const NET = { x: [1, 0.5], y: 1, W1: [[0.4, -0.6], [0.7, 0.2]], b1: [0.1, -0.3], W2: [[0.9, -0.5]], b2: [0.2] };
(function () {
  const N = NET;
  N.z1 = N.W1.map((r, j) => r[0] * N.x[0] + r[1] * N.x[1] + N.b1[j]); N.h = N.z1.map(sigm);
  N.z2 = [N.W2[0][0] * N.h[0] + N.W2[0][1] * N.h[1] + N.b2[0]]; N.yh = N.z2.map(sigm);
  N.L = -Math.log(N.yh[0]); N.d2 = [N.yh[0] - N.y];
  N.gW2 = [N.h.map(v => N.d2[0] * v)]; N.back = [N.W2[0][0] * N.d2[0], N.W2[0][1] * N.d2[0]];
  N.sp = N.h.map(v => v * (1 - v)); N.d1 = N.back.map((v, j) => v * N.sp[j]);
  N.gW1 = N.d1.map(d => N.x.map(v => d * v));
})();
// 망 그림과 그 단계의 matrix 계산을 함께 그린다
// Draw the network and that step's matrix arithmetic together
function netPanel(ctx, c, w, h, o) {
  const wide = w >= 640, NB = wide ? { l: 44, t: 30, w: w * 0.42 - 60, h: h - 60 } : { l: 44, t: 30, w: w - 90, h: 190 };
  const pos = drawNet(ctx, c, [2, 2, 1], NB, { r: 25, W: [NET.W1, NET.W2], wScale: 2.2, vals: o.vals, dp: 2, valSize: 10.5, hl: o.hl, fill: o.fill });
  [["x₁", 0, 0], ["x₂", 0, 1], ["h₁", 1, 0], ["h₂", 1, 1], ["ŷ", 2, 0]].forEach(([s, l, i]) => txt(ctx, s, pos[l][i][0], pos[l][i][1] - 31, { color: c.muted, size: 11.5, align: "center" }));
  if (o.edgeLab) o.edgeLab(pos);
  const mx = wide ? w * 0.46 : 20, my = wide ? 40 : NB.t + NB.h + 40;
  if (o.mats) o.mats(mx, my);
  if (o.title) panelTitle(ctx, c, o.title, 12, 16);
}
const S4 = { k: 0, timer: 0 };
const STEPS4 = 4;
const F4 = fig("cv4", w => (w >= 640 ? 270 : 420), (ctx, w, h, c) => {
  const k = S4.k, N = NET;
  const vals = [N.x, k >= 2 ? N.h : k >= 1 ? N.z1 : [null, null], k >= 4 ? N.yh : k >= 3 ? N.z2 : [null]];
  netPanel(ctx, c, w, h, {
    vals: vals.map(v => v.map(u => (u === null ? "" : u))), valSize: 10,
    hl: (l, j, i) => (k === 0 ? null : (k <= 2 && l === 1) || (k >= 3 && l === 2)),
    fill: (l, i) => (l === 1 && k >= 1 && k <= 2) || (l === 2 && k >= 3) ? c.sigwash : c.bg,
    edgeLab: pos => {
      const y = pos[0][1][1] + 44;
      if (k >= 1) { arrowS(ctx, pos[0][0][0] + 8, y, pos[1][0][0] - 8, y, c.ok, 2, 8); txtBg(ctx, c, "W₁", (pos[0][0][0] + pos[1][0][0]) / 2, y - 6, { color: c.ok, size: 11, w: "700", align: "center" }); }
      if (k >= 3) { arrowS(ctx, pos[1][0][0] + 8, y, pos[2][0][0] - 8, y, c.ok, 2, 8); txtBg(ctx, c, "W₂", (pos[1][0][0] + pos[2][0][0]) / 2, y - 6, { color: c.ok, size: 11, w: "700", align: "center" }); }
    },
    title: [tr("0. 입력 x", "0. Input x"), tr("1. z₁ = W₁x + b₁", "1. z₁ = W₁x + b₁"), tr("2. h = σ(z₁)", "2. h = σ(z₁)"), tr("3. z₂ = W₂h + b₂", "3. z₂ = W₂h + b₂"), tr("4. ŷ = σ(z₂)", "4. ŷ = σ(z₂)")][k],
    mats: (x, y) => {
      const op = (s, xx) => txt(ctx, s, xx, y + 30, { color: c.muted, size: 15, align: "center", w: "600" });
      if (k === 0) { const m = drawMat(ctx, c, N.x.map(v => [v]), x, y, { label: "x (2×1)", col: c.ink }); txt(ctx, tr("입력 2개 = shape (2, 1)", "two inputs = shape (2, 1)"), x + m.w + 16, y + 30, { color: c.muted, size: 11.5 }); }
      if (k === 1 || k === 2) {
        let xx = x; xx += drawMat(ctx, c, N.W1, xx, y, { label: "W₁ (2×2)", col: c.sig }).w + 24; op("·", xx - 12);
        xx += drawMat(ctx, c, N.x.map(v => [v]), xx, y, { label: "x (2×1)" }).w + 24; op("+", xx - 12);
        xx += drawMat(ctx, c, N.b1.map(v => [v]), xx, y, { label: "b₁ (2×1)", col: c.vio }).w + 24; op("=", xx - 12);
        xx += drawMat(ctx, c, N.z1.map(v => [v]), xx, y, { label: "z₁ (2×1)", col: c.ink, hl: () => k === 1 }).w + 30;
        if (k === 2) { op("σ→", xx - 12); drawMat(ctx, c, N.h.map(v => [v]), xx + 12, y, { label: "h (2×1)", col: c.ok, hl: () => true, dp: 4 }); }
      }
      if (k === 3 || k === 4) {
        let xx = x; xx += drawMat(ctx, c, N.W2, xx, y + 12, { label: "W₂ (1×2)", col: c.sig }).w + 24; op("·", xx - 12);
        xx += drawMat(ctx, c, N.h.map(v => [v]), xx, y, { label: "h (2×1)", dp: 4 }).w + 24; op("+", xx - 12);
        xx += drawMat(ctx, c, [N.b2], xx, y + 12, { label: "b₂", col: c.vio }).w + 24; op("=", xx - 12);
        xx += drawMat(ctx, c, [N.z2], xx, y + 12, { label: "z₂ (1×1)", hl: () => k === 3, dp: 4 }).w + 30;
        if (k === 4) { op("σ→", xx - 12); drawMat(ctx, c, [N.yh], xx + 12, y + 12, { label: "ŷ", col: c.ok, hl: () => true, dp: 4 }); }
      }
    }
  });
});
function upd4() {
  paint(F4);
  const N = NET, k = S4.k;
  const lines = [
    tr(`x = (${N.x.join(", ")}), 정답 y = 1`, `x = (${N.x.join(", ")}), answer y = 1`),
    `z₁ = (0.4·1 − 0.6·0.5 + 0.1, 0.7·1 + 0.2·0.5 − 0.3) = (${fx(N.z1[0])}, ${fx(N.z1[1])})`,
    `h = σ(z₁) = (σ(${fx(N.z1[0])}), σ(${fx(N.z1[1])})) ≈ (${fx(N.h[0], 4)}, ${fx(N.h[1], 4)})`,
    `z₂ ≈ 0.9 × ${fx(N.h[0], 4)} − 0.5 × ${fx(N.h[1], 4)} + 0.2 ≈ ${fx(N.z2[0], 4)}`,
    tr(`ŷ = σ(z₂) ≈ σ(${fx(N.z2[0], 4)}) ≈ ${fx(N.yh[0], 4)}  → 정답 1에 약 59% 확신`, `ŷ = σ(z₂) ≈ σ(${fx(N.z2[0], 4)}) ≈ ${fx(N.yh[0], 4)}  → about 59% sure of the answer 1`)
  ];
  $("r4").textContent = lines.slice(0, k + 1).join("\n");
  $("b4next").disabled = k >= STEPS4;
}
$("b4next").addEventListener("click", () => { stopRun(S4); if (S4.k < STEPS4) { S4.k++; upd4(); } });
$("b4reset").addEventListener("click", () => { stopRun(S4); S4.k = 0; upd4(); });
$("b4play").addEventListener("click", () => { S4.k = 0; upd4(); runSteps(S4, STEPS4, () => { S4.k++; upd4(); }, 1100); });

/* ================= 5절 / Section 5 ================= */
// 왼쪽 = BCE loss 곡선 두 개 (정답 1, 정답 0). 오른쪽 = sample 4개의 loss와 그 평균(cost)
// Left = the two BCE loss curves (answer 1, answer 0). Right = the loss of four samples and their mean (cost)
const S5 = { p: 0.5947, y: 1 };
const OTHERS5 = [[0, 0.2], [1, 0.9], [0, 0.7]];
const bce = (y, p) => -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
const F5 = fig("cv5", w => (stacked(w, 280, 2, 28) ? 560 : 290), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 280);
  {
    const p = P[0], B = { l: p.x + 40, t: p.y + 30, w: p.w - 52, h: p.h - 76 };
    const A = axes(ctx, c, B, [0, 1], [0, 4.6], { xt: [0, 0.25, 0.5, 0.75, 1], yt: [0, 1, 2, 3, 4], xlabel: tr("예측 ŷ", "prediction ŷ") });
    panelTitle(ctx, c, tr("한 sample의 loss (BCE)", "Loss of one sample (BCE)"), B.l, p.y + 14);
    clipBox(ctx, B);
    line(ctx, curve(A, q => -Math.log(q), [0.008, 1]), c.sig, S5.y === 1 ? 2.8 : 1.4);
    line(ctx, curve(A, q => -Math.log(1 - q), [0, 0.992]), c.miss, S5.y === 0 ? 2.8 : 1.4);
    ctx.restore();
    txtBg(ctx, c, tr("정답 1: −ln ŷ", "answer 1: −ln ŷ"), A.X(0.06), A.Y(3.9), { color: c.sig, size: 11.5, w: "700" });
    txtBg(ctx, c, tr("정답 0: −ln(1 − ŷ)", "answer 0: −ln(1 − ŷ)"), A.X(0.94), A.Y(3.9), { color: c.miss, size: 11.5, w: "700", align: "right" });
    const L = bce(S5.y, S5.p);
    dot(ctx, A.X(S5.p), A.Y(Math.min(L, 4.6)), 6.5, S5.y ? c.sig : c.miss, c.bg);
    line(ctx, [[A.X(S5.p), A.Y(0)], [A.X(S5.p), A.Y(Math.min(L, 4.6))]], c.muted, 1, [3, 3]);
    line(ctx, [[A.X(S5.y), B.t + B.h - 4], [A.X(S5.p), B.t + B.h - 4]], c.fa, 4);
    txtBg(ctx, c, tr(`error ŷ − y ≈ ${fx(S5.p - S5.y)}`, `error ŷ − y ≈ ${fx(S5.p - S5.y)}`), (A.X(S5.y) + A.X(S5.p)) / 2, B.t + B.h - 12, { color: c.fa, size: 11, w: "700", align: "center" });
  }
  {
    const p = P[1], B = { l: p.x + 40, t: p.y + 30, w: p.w - 52, h: p.h - 76 }, S = [[S5.y, S5.p], ...OTHERS5], L = S.map(([y, q]) => bce(y, q)), cost = L.reduce((a, b) => a + b, 0) / L.length;
    const top = Math.max(2, Math.max(...L) * 1.15);
    const A = axes(ctx, c, B, [0, 4], [0, top], { xt: [], yt: ticksR(0, top, 4) });
    panelTitle(ctx, c, tr("sample 4개의 loss와 cost(평균)", "Loss of 4 samples and the cost (mean)"), B.l, p.y + 14);
    const bw = B.w / 4 * 0.55;
    S.forEach(([y, q], i) => {
      const x = A.X(i + 0.5), yy = A.Y(L[i]);
      ctx.fillStyle = y ? c.sig : c.miss; ctx.globalAlpha = i === 0 ? 0.95 : 0.55; ctx.fillRect(x - bw / 2, yy, bw, B.t + B.h - yy); ctx.globalAlpha = 1;
      txt(ctx, fx(L[i], 2), x, yy - 5, { color: c.ink, size: 10.5, mono: true, align: "center" });
      txt(ctx, `y=${y}, ŷ=${fx(q, 2)}`, x, B.t + B.h + 14, { color: i === 0 ? c.ink : c.muted, size: 10, align: "center", mono: true });
    });
    line(ctx, [[B.l, A.Y(cost)], [B.l + B.w, A.Y(cost)]], c.ok, 2, [6, 4]);
    txtBg(ctx, c, `cost ≈ ${fx(cost, 3)}`, B.l + B.w / 2, A.Y(cost) - 6, { color: c.ok, size: 11.5, w: "700", align: "center" });
  }
});
function upd5() {
  paint(F5);
  const S = [[S5.y, S5.p], ...OTHERS5], L = S.map(([y, q]) => bce(y, q)), cost = L.reduce((a, b) => a + b, 0) / 4;
  $("r5").textContent = tr(
    `error = ŷ − y = ${ft(S5.p, 4)} − ${S5.y} = ${ft(S5.p - S5.y, 4)}\nloss (이 sample) = ${S5.y ? `−ln ${ft(S5.p, 4)}` : `−ln(1 − ${ft(S5.p, 4)})`} ≈ ${fx(L[0], 3)}\ncost (sample 4개 평균) ≈ (${L.map(v => fx(v, 3)).join(" + ")}) ÷ 4 ≈ ${fx(cost, 3)}`,
    `error = ŷ − y = ${ft(S5.p, 4)} − ${S5.y} = ${ft(S5.p - S5.y, 4)}\nloss (this sample) = ${S5.y ? `−ln ${ft(S5.p, 4)}` : `−ln(1 − ${ft(S5.p, 4)})`} ≈ ${fx(L[0], 3)}\ncost (mean of 4 samples) ≈ (${L.map(v => fx(v, 3)).join(" + ")}) ÷ 4 ≈ ${fx(cost, 3)}`);
}
bindRange("i5p", "o5p", v => fx(v, 3), v => { S5.p = v; upd5(); });
bindSeg("g5y", v => { S5.y = +v; upd5(); });

/* ================= 6절 / Section 6 ================= */
const S6 = { k: 0, timer: 0 };
const STEPS6 = 4;
const F6 = fig("cv6", w => (w >= 640 ? 270 : 420), (ctx, w, h, c) => {
  const k = S6.k, N = NET;
  const vals = [N.x, k >= 3 ? N.d1.map(v => fx(v, 3)) : N.h, k >= 1 ? [fx(N.d2[0], 3)] : N.yh];
  netPanel(ctx, c, w, h, {
    vals: vals.map(v => v.map(u => (typeof u === "number" ? fx(u, 2) : u))), valSize: 9.5,
    hl: (l, j, i) => (k === 0 ? null : (k <= 2 && l === 2) || (k >= 3 && l === 1)),
    fill: (l, i) => (l === 2 && k >= 1) || (l === 1 && k >= 3) ? c.okwash : c.bg,
    title: [tr("0. forward 결과 ŷ ≈ 0.595, 정답 y = 1", "0. Forward result ŷ ≈ 0.595, answer y = 1"), tr("1. 출력의 δ₂ = ŷ − y", "1. Output δ₂ = ŷ − y"), tr("2. ∂L/∂W₂ = δ₂ · hᵀ", "2. ∂L/∂W₂ = δ₂ · hᵀ"), tr("3. 거꾸로: δ₁ = (W₂ᵀδ₂) ⊙ σ′(z₁)", "3. Going back: δ₁ = (W₂ᵀδ₂) ⊙ σ′(z₁)"), tr("4. ∂L/∂W₁ = δ₁ · xᵀ", "4. ∂L/∂W₁ = δ₁ · xᵀ")][k],
    edgeLab: pos => {
      const y = pos[0][1][1] + 44;
      if (k >= 1) { arrowS(ctx, pos[2][0][0] - 8, y, pos[1][0][0] + 8, y, c.fa, 2, 8); txtBg(ctx, c, "δ₂", (pos[1][0][0] + pos[2][0][0]) / 2, y - 6, { color: c.fa, size: 11, w: "700", align: "center" }); }
      if (k >= 3) { arrowS(ctx, pos[1][0][0] - 8, y, pos[0][0][0] + 8, y, c.fa, 2, 8); txtBg(ctx, c, "δ₁", (pos[0][0][0] + pos[1][0][0]) / 2, y - 6, { color: c.fa, size: 11, w: "700", align: "center" }); }
    },
    mats: (x, y) => {
      const op = (s, xx, yy = y + 30) => txt(ctx, s, xx, yy, { color: c.muted, size: 15, align: "center", w: "600" });
      if (k === 0) [tr("loss L = −ln 0.5947 ≈ 0.520", "loss L = −ln 0.5947 ≈ 0.520"), tr("이 loss를 줄이려면 weight를 어느 쪽으로", "Which way should each weight move"), tr("고쳐야 하나? 출력에서 거꾸로 계산한다.", "to lower it? Work back from the output.")].forEach((s, i) => txt(ctx, s, x, y + 16 + i * 20, { color: i ? c.muted : c.ink, size: 12, w: i ? "400" : "600" }));
      if (k === 1) { let xx = x; xx += drawMat(ctx, c, [N.yh], xx, y + 12, { label: "ŷ", dp: 4 }).w + 24; op("−", xx - 12, y + 42); xx += drawMat(ctx, c, [[1]], xx, y + 12, { label: "y", dp: 0 }).w + 24; op("=", xx - 12, y + 42); drawMat(ctx, c, [N.d2], xx, y + 12, { label: "δ₂", col: c.fa, hl: () => c.okwash, dp: 4 }); }
      if (k === 2) { let xx = x; xx += drawMat(ctx, c, [N.d2], xx, y + 12, { label: "δ₂ (1×1)", col: c.fa, dp: 4 }).w + 24; op("·", xx - 12, y + 42); xx += drawMat(ctx, c, [N.h], xx, y + 12, { label: "hᵀ (1×2)", dp: 4 }).w + 24; op("=", xx - 12, y + 42); drawMat(ctx, c, N.gW2, xx, y + 12, { label: "∂L/∂W₂ (1×2)", col: c.fa, hl: () => c.okwash, dp: 4, cw: 58 }); }
      if (k === 3) {
        let xx = x; xx += drawMat(ctx, c, N.back.map(v => [v]), xx, y, { label: "W₂ᵀδ₂", dp: 4, cw: 58 }).w + 24; op("⊙", xx - 12);
        xx += drawMat(ctx, c, N.sp.map(v => [v]), xx, y, { label: "σ′(z₁) = h(1−h)", dp: 4, cw: 58 }).w + 24; op("=", xx - 12);
        drawMat(ctx, c, N.d1.map(v => [v]), xx, y, { label: "δ₁ (2×1)", col: c.fa, hl: () => c.okwash, dp: 4, cw: 58 });
      }
      if (k === 4) {
        let xx = x; xx += drawMat(ctx, c, N.d1.map(v => [v]), xx, y, { label: "δ₁ (2×1)", col: c.fa, dp: 4, cw: 58 }).w + 24; op("·", xx - 12);
        xx += drawMat(ctx, c, [N.x], xx, y + 12, { label: "xᵀ (1×2)", dp: 1 }).w + 24; op("=", xx - 12);
        drawMat(ctx, c, N.gW1, xx, y, { label: "∂L/∂W₁ (2×2)", col: c.fa, hl: () => c.okwash, dp: 4, cw: 58 });
      }
    }
  });
});
function upd6() {
  paint(F6);
  const N = NET, k = S6.k;
  const lines = [
    `L = −ln ŷ ≈ −ln ${fx(N.yh[0], 4)} ≈ ${fx(N.L, 4)}`,
    tr(`δ₂ = ŷ − y ≈ ${fx(N.yh[0], 4)} − 1 = ${fx(N.d2[0], 4)}   (음수 → ŷ를 키워야 한다)`, `δ₂ = ŷ − y ≈ ${fx(N.yh[0], 4)} − 1 = ${fx(N.d2[0], 4)}   (negative → ŷ should go up)`),
    `∂L/∂W₂ = δ₂ · hᵀ ≈ ${fx(N.d2[0], 4)} × (${fx(N.h[0], 4)}, ${fx(N.h[1], 4)}) ≈ (${fx(N.gW2[0][0], 4)}, ${fx(N.gW2[0][1], 4)})`,
    `δ₁ = (W₂ᵀδ₂) ⊙ h(1 − h) ≈ (${fx(N.back[0], 4)}, ${fx(N.back[1], 4)}) ⊙ (${fx(N.sp[0], 4)}, ${fx(N.sp[1], 4)}) ≈ (${fx(N.d1[0], 4)}, ${fx(N.d1[1], 4)})`,
    `∂L/∂W₁ = δ₁ · xᵀ ≈ [[${fx(N.gW1[0][0], 4)}, ${fx(N.gW1[0][1], 4)}], [${fx(N.gW1[1][0], 4)}, ${fx(N.gW1[1][1], 4)}]]`
  ];
  $("r6").textContent = lines.slice(0, k + 1).join("\n");
  $("b6next").disabled = k >= STEPS6;
}
$("b6next").addEventListener("click", () => { stopRun(S6); if (S6.k < STEPS6) { S6.k++; upd6(); } });
$("b6reset").addEventListener("click", () => { stopRun(S6); S6.k = 0; upd6(); });
$("b6play").addEventListener("click", () => { S6.k = 0; upd6(); runSteps(S6, STEPS6, () => { S6.k++; upd6(); }, 1300); });

/* ================= 7절 / Section 7 ================= */
// browser 안에서 학습: 왼쪽 = 경계 (점선 = hidden neuron 하나하나의 선), 오른쪽 = epoch마다 cost J (점 120개 loss의 평균)
// Training in the browser: left = the boundary (dashed = each hidden neuron's own line), right = the cost J at each epoch (mean loss of the 120 points)
const DATA7 = { blobs: makeData("blobs", 120, makeRng(21), 0.08), xor: makeData("xor", 120, makeRng(21), 0.08), circles: makeData("circles", 120, makeRng(21), 0.08) };
const S7 = { d: "xor", h: 4, eta: 1.5, lines: true, timer: 0, net: null, hist: [], ep: 0 };
function new7() { S7.net = new TinyNet([2, S7.h, 1], { hidden: "sigmoid", seed: 3, opt: { name: "sgd", lr: S7.eta } }); S7.hist = [S7.net.loss(DATA7[S7.d].X, DATA7[S7.d].Y)]; S7.ep = 0; }
const F7 = fig("cv7", w => (w >= 640 ? 330 : 640), (ctx, w, h, c) => {
  const wide = w >= 640, side = wide ? Math.min(h - 40, w * 0.52) : Math.min(w - 50, 330);
  const B = { l: 36, t: 24, w: side, h: side }, R = { xr: [-1.6, 1.6], yr: [-1.6, 1.6] }, D = DATA7[S7.d], net = S7.net;
  drawField(ctx, c, B, R.xr, R.yr, (x, y) => net.probs([x, y]), { alpha: 0.4 });
  const A = axes(ctx, c, B, R.xr, R.yr, { xt: [-1, 0, 1], yt: [-1, 0, 1], grid: false });
  panelTitle(ctx, c, tr(`경계 (hidden neuron ${S7.h}개)`, `Boundary (${S7.h} hidden neurons)`), B.l, 14);
  if (S7.lines) {
    clipBox(ctx, B);
    net.W[0].forEach((r, j) => {
      const [a, b] = r, cc = net.b[0][j], n2 = a * a + b * b; if (n2 < 1e-9) return;
      const fx0 = -cc * a / n2, fy0 = -cc * b / n2, L = 10;
      line(ctx, [[A.X(fx0 + b * L), A.Y(fy0 - a * L)], [A.X(fx0 - b * L), A.Y(fy0 + a * L)]], c.ink, 1.2, [5, 4]);
    });
    ctx.restore();
  }
  drawPoints(ctx, c, A, D.X, D.Y, { r: 3.2 });
  const C = wide ? { l: B.l + B.w + 64, t: 24, w: w - (B.l + B.w + 64) - 14, h: side } : { l: 44, t: B.t + B.h + 50, w: w - 58, h: h - (B.t + B.h + 50) - 40 };
  const n = Math.max(100, S7.hist.length), top = Math.max(0.8, ...S7.hist) * 1.05;
  const A2 = axes(ctx, c, C, [0, n], [0, top], { xt: ticksR(0, n, 4), yt: ticksR(0, top, 4), xlabel: "epoch" });
  panelTitle(ctx, c, tr("epoch마다 cost J (120개 loss 평균)", "Cost J per epoch (mean of 120 losses)"), C.l, C.t - 10);
  line(ctx, S7.hist.map((v, i) => [A2.X(i), A2.Y(v)]), c.fa, 2);
});
function upd7() {
  paint(F7);
  const D = DATA7[S7.d], net = S7.net, L = S7.hist[S7.hist.length - 1], acc = net.accuracy(D.X, D.Y);
  $("r7").textContent = tr(
    `epoch ${S7.ep}: cost J ${fx(L, 3)}, accuracy ${Math.round(acc * 100)}%\nnetwork 2-${S7.h}-1, parameter ${4 * S7.h + 1}개 (W₁ ${2 * S7.h} + b₁ ${S7.h} + W₂ ${S7.h} + b₂ 1), η = ${fx(S7.eta)}`,
    `epoch ${S7.ep}: cost J ${fx(L, 3)}, accuracy ${Math.round(acc * 100)}%\nnetwork 2-${S7.h}-1, ${4 * S7.h + 1} parameters (W₁ ${2 * S7.h} + b₁ ${S7.h} + W₂ ${S7.h} + b₂ 1), η = ${fx(S7.eta)}`);
  $("b7run").textContent = S7.timer ? tr("멈춤", "Pause") : tr("학습", "Train");
}
function train7(n) { const D = DATA7[S7.d]; for (let i = 0; i < n; i++) { S7.hist.push(S7.net.step(D.X, D.Y)); S7.ep++; } S7.hist[S7.hist.length - 1] = S7.net.loss(D.X, D.Y); }
function reset7() { stopRun(S7); new7(); upd7(); }
$("b7run").addEventListener("click", () => {
  if (S7.timer) { stopRun(S7); upd7(); return; }
  runSteps(S7, 300, () => { train7(10); upd7(); if (S7.ep >= 3000) return false; }, 40, upd7); upd7();
});
$("b7ep").addEventListener("click", () => { stopRun(S7); train7(100); upd7(); });
$("b7reset").addEventListener("click", reset7);
bindSeg("g7d", v => { S7.d = v; reset7(); });
bindSeg("g7l", v => { S7.lines = v === "on"; paint(F7); });
bindRange("i7h", "o7h", v => String(v), v => { S7.h = v; reset7(); });
bindRange("i7e", "o7e", v => fx(v, 1), v => { S7.eta = v; S7.net.opt.lr = v; upd7(); });

/* ================= 공통: 2-2-1 network의 forward와 gradient (2026-12-24) =================
   Shared: forward pass and gradients of the 2-2-1 network for any parameters (2026-12-24)
   P = { W1, b1, W2, b2 } (NET과 같은 모양 / same shape as NET). 입력 x와 정답 y는 NET의 것 / input x and answer y come from NET */
const copy221 = P => ({ W1: P.W1.map(r => r.slice()), b1: P.b1.slice(), W2: P.W2.map(r => r.slice()), b2: P.b2.slice() });
function fwd221(P) {
  const z1 = P.W1.map((r, j) => r[0] * NET.x[0] + r[1] * NET.x[1] + P.b1[j]), h = z1.map(sigm);
  const z2 = P.W2[0][0] * h[0] + P.W2[0][1] * h[1] + P.b2[0], yh = sigm(z2);
  return { z1, h, z2, yh, L: bce(NET.y, yh) };
}
// backprop: δ₂ = ŷ − y, δ₁ = (W₂ᵀδ₂) ⊙ h(1 − h), weight의 gradient = δ × 들어온 입력
// Backprop: δ₂ = ŷ − y, δ₁ = (W₂ᵀδ₂) ⊙ h(1 − h), a weight's gradient = δ × its incoming input
function grad221(P) {
  const f = fwd221(P), d2 = f.yh - NET.y, sp = f.h.map(v => v * (1 - v)), d1 = sp.map((s, j) => P.W2[0][j] * d2 * s);
  return { f, d2, sp, d1, W1: d1.map(d => NET.x.map(v => d * v)), b1: d1.slice(), W2: [f.h.map(v => d2 * v)], b2: [d2] };
}
const G0 = grad221(NET);
// 숫자 쓰기: 정확한 값은 "=", 반올림한 값은 "≈" / exact values get "=", rounded ones "≈"
const pft = (v, d = 3) => (v < 0 ? "(" + ft(v, d) + ")" : ft(v, d));
const eqv = (v, d = 4) => (Math.abs(v - +v.toFixed(d)) < 1e-12 ? "= " + ft(v, d) : "≈ " + fx(v, d));
// 원 안의 번호 (그림과 readout을 잇는다) / circled numbers that tie the figure to the readout
const CIRC = ["①", "②", "③", "④", "⑤"];
function badge(ctx, c, k, x, y, col) { dot(ctx, x, y, 9, c.bg, col); txt(ctx, String(k + 1), x, y + 4, { color: col, size: 11, w: "700", align: "center" }); }

/* ================= 3절 둘째 그림: z를 높이로 보기 (2026-12-24) =================
   Section 3, second figure: z as a height (2026-12-24)
   w = (0.4, −1), b = 0.2 (3절 그림의 시작 선). 평면의 점 q마다 z = w·q + b. 같은 z의 점들은 경계선과 평행한 직선 위에 있다
   w = (0.4, −1), b = 0.2 (the start line of section 3's figure). Each point q has z = w·q + b; points with equal z lie on lines parallel to the boundary */
const W3B = [0.4, -1], B3B = 0.2, P3B = [0, 0.2], NW3B = W3B[0] ** 2 + W3B[1] ** 2;
const z3b = q => W3B[0] * q[0] + W3B[1] * q[1] + B3B;
const S3b = { q: [0.2, -0.3], walk: "w", t: 0.5, timer: 0, lay: null };
const F3b = fig("cv3b", w => (w >= 640 ? 330 : 664), (ctx, w, h, c) => {
  const wide = w >= 640;
  const B = wide ? { l: 34, t: 28, w: Math.round(w * 0.58) - 34, h: h - 58 } : { l: 34, t: 28, w: w - 46, h: 330 };
  const R = equalRange(B, 1.3);
  S3b.lay = { B, R };
  drawField(ctx, c, B, R.xr, R.yr, (x, y) => { const p = sigm(4 * z3b([x, y])); return [1 - p, p]; }, { alpha: 0.32 });
  const A = axes(ctx, c, B, R.xr, R.yr, { xt: intTicks(R.xr), yt: [-1, 0, 1], grid: false });
  txt(ctx, "x₁", B.l + B.w - 4, B.t + B.h - 6, { color: c.muted, size: 11, align: "right" });
  txt(ctx, "x₂", B.l + 6, B.t + 12, { color: c.muted, size: 11 });
  // 같은 z의 선: z = v ⇔ 선 위의 점 f_v = (v − b)·w/‖w‖², 방향 d = (−w₂, w₁)
  // Level lines: z = v ⇔ points f_v + s·d with f_v = (v − b)·w/‖w‖² and direction d = (−w₂, w₁)
  const d = [-W3B[1], W3B[0]];
  clipBox(ctx, B);
  [-1, -0.5, 0, 0.5, 1].forEach(v => {
    const f = [(v - B3B) * W3B[0] / NW3B, (v - B3B) * W3B[1] / NW3B], L = 8;
    line(ctx, [[A.X(f[0] - d[0] * L), A.Y(f[1] - d[1] * L)], [A.X(f[0] + d[0] * L), A.Y(f[1] + d[1] * L)]], v === 0 ? c.ink : c.muted, v === 0 ? 2.4 : 1.1, v === 0 ? null : [5, 4]);
  });
  if (S3b.walk === "w") line(ctx, [[A.X(P3B[0]), A.Y(P3B[1])], [A.X(S3b.q[0]), A.Y(S3b.q[1])]], c.vio, 2.4, [3, 3]);
  ctx.restore();
  // 선 이름은 그림 오른쪽 위 가장자리 쪽에 / level labels near the top-right edge of the plot
  [-1, -0.5, 0, 0.5, 1].forEach(v => {
    const f = [(v - B3B) * W3B[0] / NW3B, (v - B3B) * W3B[1] / NW3B];
    const s = Math.min((R.xr[1] - 0.12 - f[0]) / d[0], (R.yr[1] - 0.12 - f[1]) / d[1]);
    const x = A.X(f[0] + d[0] * s), y = A.Y(f[1] + d[1] * s);
    if (y > B.t + B.h - 8) return;
    txtBg(ctx, c, v === 0 ? tr("z = 0 (경계선)", "z = 0 (boundary)") : `z = ${ft(v, 1)}`, x, y + 4, { color: v === 0 ? c.ink : c.muted, size: 11, w: v === 0 ? "700" : "600", align: "right" });
  });
  arrow(ctx, A.X(P3B[0]), A.Y(P3B[1]), A.X(P3B[0] + W3B[0]), A.Y(P3B[1] + W3B[1]), c.vio, 2.4);
  // w 이름은 화살 끝의 왼쪽 아래: q가 끝에 와도 가리지 않게 / w label left-below the tip, so q at the tip does not hide it
  txtBg(ctx, c, "w", A.X(P3B[0] + W3B[0]) - 8, A.Y(P3B[1] + W3B[1]) + 14, { color: c.vio, size: 13, w: "700", align: "right" });
  dot(ctx, A.X(P3B[0]), A.Y(P3B[1]), 4.5, c.ink);
  txtBg(ctx, c, "p", A.X(P3B[0]) - 10, A.Y(P3B[1]) - 6, { color: c.ink, size: 12, w: "700", align: "right" });
  const z = z3b(S3b.q), qx = A.X(S3b.q[0]), qy = A.Y(S3b.q[1]);
  dot(ctx, qx, qy, 7.5, Math.abs(z) < 1e-9 ? c.bg : z > 0 ? c.miss : c.sig, c.ink);
  // 경계선 위의 q는 이름을 선 위 왼쪽에 (선이 오른쪽 위로 가므로 겹치지 않고, 오른쪽 가장자리의 선 이름도 피한다). 왼쪽 끝 가까이면 오른쪽 아래
  // a q on the boundary gets its label above-left (clear of the rising line and of the line names at the right edge); near the left edge, below-right
  const onLine = Math.abs(z) < 1e-9, qlab = `q: z = ${ft(z, 3)}`;
  if (onLine && qx - 112 > B.l) txtBg(ctx, c, qlab, qx - 12, Math.max(qy - 12, B.t + 14), { color: c.ink, size: 12, w: "700", mono: true, align: "right" });
  else txtBg(ctx, c, qlab, clamp(qx + 12, B.l + 4, B.l + B.w - 96), clamp(onLine ? qy + 20 : qy - 10, B.t + 14, B.t + B.h - 6), { color: c.ink, size: 12, w: "700", mono: true });
  txtBg(ctx, c, tr("점 q를 끌어 옮긴다", "drag the point q"), B.l + 6, B.t + B.h - 8, { color: c.muted, size: 11 });
  // 오른쪽 (또는 아래): z 계산과 z 눈금 / right (or below): the z sum and a z ruler
  const px = wide ? B.l + B.w + 36 : 14, py = wide ? B.t - 6 : B.t + B.h + 44, pw = w - px - 12;
  panelTitle(ctx, c, "z = 0.4·x₁ + (−1)·x₂ + 0.2", px, py + 8);
  const [x1, x2] = S3b.q, rows = [[`0.4 × ${pft(x1)}`, ft(0.4 * x1, 3)], [`(−1) × ${pft(x2)}`, ft(-x2, 3)], ["+ b", "0.2"]];
  rows.forEach(([a, b], i) => {
    txt(ctx, a, px + 6, py + 36 + i * 21, { color: c.ink, size: 12, mono: true });
    txt(ctx, b, px + Math.min(pw, 250) - 6, py + 36 + i * 21, { color: c.ink, size: 12, mono: true, align: "right" });
  });
  line(ctx, [[px + 4, py + 92], [px + Math.min(pw, 250) - 4, py + 92]], c.line, 1);
  const zc = Math.abs(z) < 1e-9 ? c.ink : z > 0 ? c.miss : c.sig;
  txt(ctx, "z", px + 6, py + 112, { color: zc, size: 13, mono: true, w: "700" });
  txt(ctx, ft(z, 3), px + Math.min(pw, 250) - 6, py + 112, { color: zc, size: 13, mono: true, w: "700", align: "right" });
  // z 눈금: 왼쪽 반 = ŷ = 0 쪽, 오른쪽 반 = ŷ = 1 쪽 / z ruler: left half = ŷ = 0 side, right half = ŷ = 1 side
  const rx = px + 8, rw = Math.min(pw, 250) - 16, ry = py + 146, Z = v => rx + (v + 1.5) / 3 * rw;
  ctx.save(); ctx.globalAlpha = 0.35; ctx.fillStyle = c.sig; ctx.fillRect(rx, ry - 8, rw / 2, 16); ctx.fillStyle = c.miss; ctx.fillRect(rx + rw / 2, ry - 8, rw / 2, 16); ctx.restore();
  [-1, -0.5, 0, 0.5, 1].forEach(v => { line(ctx, [[Z(v), ry - 8], [Z(v), ry + 12]], v === 0 ? c.ink : c.muted, v === 0 ? 2 : 1); txt(ctx, ft(v, 1), Z(v), ry + 26, { color: c.muted, size: 10.5, mono: true, align: "center" }); });
  const zm = Z(clamp(z, -1.5, 1.5));
  ctx.save(); ctx.fillStyle = c.ink; ctx.beginPath(); ctx.moveTo(zm, ry - 10); ctx.lineTo(zm - 6, ry - 20); ctx.lineTo(zm + 6, ry - 20); ctx.closePath(); ctx.fill(); ctx.restore();
  txt(ctx, tr("ŷ = 0 쪽", "ŷ = 0 side"), rx, ry + 44, { color: c.sig, size: 11, w: "600" });
  txt(ctx, tr("ŷ = 1 쪽", "ŷ = 1 side"), rx + rw, ry + 44, { color: c.miss, size: 11, w: "600", align: "right" });
  const note = S3b.walk === "w" ? tr(`q = p + t·w, t = ${ft(S3b.t, 2)}`, `q = p + t·w, t = ${ft(S3b.t, 2)}`) : S3b.walk === "line" ? tr("q가 경계선을 따라간다", "q walks along the boundary") : "";
  const note2 = S3b.walk === "w" ? `z = t × ‖w‖² = ${ft(S3b.t, 2)} × 1.16 = ${ft(z, 3)}` : S3b.walk === "line" ? tr("z는 계속 0", "z stays 0") : "";
  txt(ctx, note, px + 6, ry + 74, { color: c.vio, size: 12, w: "600" });
  txt(ctx, note2, px + 6, ry + 94, { color: c.vio, size: 12, mono: true });
});
function upd3b() {
  paint(F3b);
  const [x1, x2] = S3b.q, z = z3b(S3b.q), zs = ft(z, 3);
  const side = Math.abs(z) < 1e-9 ? tr("경계선 위 (ŷ가 바뀌는 곳)", "on the boundary (where ŷ switches)") : z > 0 ? tr("z > 0 쪽: ŷ = 1", "z > 0 side: ŷ = 1") : tr("z < 0 쪽: ŷ = 0", "z < 0 side: ŷ = 0");
  const l1 = `q = (${ft(x1, 3)}, ${ft(x2, 3)}):  z = 0.4 × ${pft(x1)} + (−1) × ${pft(x2)} + 0.2 = ${zs}  → ${side}`;
  const l2 = S3b.walk === "w" ? tr(`\nq = p + t·w (t = ${ft(S3b.t, 2)}):  z = t × ‖w‖² = ${ft(S3b.t, 2)} × 1.16 = ${zs}  → w 방향으로 갈수록 z가 고르게 커진다`, `\nq = p + t·w (t = ${ft(S3b.t, 2)}):  z = t × ‖w‖² = ${ft(S3b.t, 2)} × 1.16 = ${zs}  → moving along w, z grows evenly`)
    : S3b.walk === "line" ? tr("\nq가 경계선을 따라간다: z는 계속 0 → 선 방향으로는 z가 바뀌지 않는다 = 선은 w에 수직", "\nq walks along the boundary: z stays 0 → z does not change along the line = the line is perpendicular to w") : "";
  $("r3b").textContent = l1 + l2;
}
function walk3b(kind) {
  stopRun(S3b); S3b.walk = kind;
  const N = kind === "w" ? 40 : 30;
  const at = i => {
    if (kind === "w") { S3b.t = -1 + 2 * i / N; return [P3B[0] + S3b.t * W3B[0], P3B[1] + S3b.t * W3B[1]]; }
    // x: (보이는 왼쪽 끝, 많아야 −1.8) → 1.2 (오른쪽 위 선 이름을 피함) / x: (visible left edge, at most −1.8) → 1.2 (clear of the top-right line label)
    const x0 = Math.max(-1.8, S3b.lay ? S3b.lay.R.xr[0] + 0.15 : -1.8), x = x0 + (1.2 - x0) * i / N; return [x, 0.4 * x + 0.2];
  };
  let i = 0; S3b.q = at(0); upd3b();
  runSteps(S3b, N, () => { i++; S3b.q = at(i); upd3b(); }, 70);
}
$("b3bline").addEventListener("click", () => walk3b("line"));
$("b3bw").addEventListener("click", () => walk3b("w"));
$("b3breset").addEventListener("click", () => { stopRun(S3b); S3b.q = [0.2, -0.3]; S3b.walk = "w"; S3b.t = 0.5; upd3b(); });
dragOn(F3b, (px, py) => {
  const L = S3b.lay; if (!L) return null;
  return px >= L.B.l && px <= L.B.l + L.B.w && py >= L.B.t && py <= L.B.t + L.B.h ? 1 : null;
}, (k, px, py) => {
  const L = S3b.lay; stopRun(S3b); S3b.walk = "";
  const x = L.R.xr[0] + (px - L.B.l) / L.B.w * (L.R.xr[1] - L.R.xr[0]), y = L.R.yr[1] - (py - L.B.t) / L.B.h * (L.R.yr[1] - L.R.yr[0]);
  S3b.q = [clamp(Math.round(x * 20) / 20, L.R.xr[0], L.R.xr[1]), clamp(Math.round(y * 20) / 20, L.R.yr[0], L.R.yr[1])];
  upd3b();
});

/* ================= 6절 첫 그림: 길 하나를 따라 거꾸로 = chain rule (2026-12-24) =================
   Section 6, first figure: back along one path = the chain rule (2026-12-24)
   weight 하나의 gradient = L에서 그 weight까지 거꾸로 가며 만나는 변화율의 곱
   One weight's gradient = the product of the rates of change met on the way back from L to that weight */
const CH6B = {
  w21: { res: "∂L/∂w₂₁", f: [
    { at: ["n", 2, 0], sym: "∂L/∂z₂ = δ₂ = ŷ − y", v: G0.d2, m: tr("출력에서 시작", "start at the output") },
    { at: ["e", 2, 0, 0], sym: "∂z₂/∂w₂₁ = h₁", v: G0.f.h[0], m: tr("이 weight에 들어온 입력을 곱한다", "multiply by the input that came through this weight") }] },
  w112: { res: "∂L/∂(W₁)₁₂", f: [
    { at: ["n", 2, 0], sym: "∂L/∂z₂ = δ₂ = ŷ − y", v: G0.d2, m: tr("출력에서 시작", "start at the output") },
    { at: ["e", 2, 0, 0], sym: "∂z₂/∂h₁ = w₂₁", v: NET.W2[0][0], m: tr("weight를 거꾸로 지난다: 그 weight를 곱한다", "back through a weight: multiply by that weight") },
    { at: ["n", 1, 0], sym: "∂h₁/∂z₁,₁ = h₁(1 − h₁)", v: G0.sp[0], m: tr("sigmoid를 거꾸로 지난다: σ′를 곱한다", "back through the sigmoid: multiply by σ′") },
    { at: ["e", 1, 0, 1], sym: "∂z₁,₁/∂(W₁)₁₂ = x₂", v: NET.x[1], m: tr("이 weight에 들어온 입력을 곱한다", "multiply by the input that came through this weight") }] }
};
const S6b = { tgt: "w21", k: 0, timer: 0 };
const prod6b = (F, k) => F.slice(0, k).reduce((s, o) => s * o.v, 1);
const F6b = fig("cv6b", w => (w >= 640 ? 300 : 500), (ctx, w, h, c) => {
  const wide = w >= 640, T = CH6B[S6b.tgt], k = S6b.k, n = T.f.length;
  const NB = wide ? { l: 42, t: 52, w: Math.round(w * 0.32) - 42, h: h - 100 } : { l: 42, t: 52, w: w - 160, h: 170 };
  panelTitle(ctx, c, tr(`${T.res}: L에서 이 weight까지 거꾸로`, `${T.res}: from L back to this weight`), 12, 18);
  const onPath = (l, j, i) => T.f.some(o => o.at[0] === "e" && o.at[1] === l && o.at[2] === j && o.at[3] === i);
  const pos = drawNet(ctx, c, [2, 2, 1], NB, { r: 21, W: [NET.W1, NET.W2], wScale: 2.2, vals: [NET.x, G0.f.h, [G0.f.yh]], dp: 2, valSize: 10.5, hl: (l, j, i) => (k > 0 && !onPath(l, j, i) ? false : null) });
  [["x₁", 0, 0], ["x₂", 0, 1], ["h₁", 1, 0], ["h₂", 1, 1], ["ŷ", 2, 0]].forEach(([s, l, i]) => txt(ctx, s, pos[l][i][0], pos[l][i][1] - 27, { color: c.muted, size: 11.5, align: "center" }));
  // ŷ 오른쪽의 L 상자 / the L box right of ŷ
  const yp = pos[2][0], lx = yp[0] + 40;
  arrowS(ctx, yp[0] + 22, yp[1], lx - 2, yp[1], c.muted, 1.4, 6);
  rrect(ctx, lx, yp[1] - 16, 66, 32, 6, k > 0 ? c.okwash : c.wash, c.ok);
  txt(ctx, `L ≈ ${fx(G0.f.L, 3)}`, lx + 33, yp[1] + 4, { color: c.ink, size: 11, mono: true, align: "center", w: "600" });
  // 지나온 길: 빨간 선 + 거꾸로 화살표, 번호 / the path walked so far: red line, backward arrow, numbers
  T.f.slice(0, k).forEach((o, q) => {
    if (o.at[0] === "e") {
      const [, l, j, i] = o.at, a = pos[l - 1][i], b = pos[l][j], mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2, ux = (a[0] - b[0]), uy = (a[1] - b[1]), un = Math.hypot(ux, uy);
      // 원 가장자리에서 멈춰 neuron 안의 숫자를 가리지 않는다 / stop at the circle edges so the numbers inside stay readable
      line(ctx, [[b[0] + ux / un * 22, b[1] + uy / un * 22], [a[0] - ux / un * 22, a[1] - uy / un * 22]], c.fa, 4);
      arrowS(ctx, mx - ux / un * 10, my - uy / un * 10, mx + ux / un * 10, my + uy / un * 10, c.fa, 4, 11);
      badge(ctx, c, q, mx - uy / un * 16, my + ux / un * 16, c.fa);
    } else {
      const [, l, i] = o.at, p = pos[l][i];
      ctx.save(); ctx.strokeStyle = c.fa; ctx.lineWidth = 3.5; ctx.beginPath(); ctx.arc(p[0], p[1], 25, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
      badge(ctx, c, q, p[0] + 20, p[1] + 26, c.fa);
    }
  });
  // 오른쪽 (또는 아래): 곱하는 것들의 표 / right (or below): the table of factors
  const x0 = wide ? Math.max(Math.round(w * 0.46), lx + 86) : 12, y0 = wide ? 44 : NB.t + NB.h + 52, pw = w - x0 - 8, rh = 40;
  txt(ctx, tr("곱하는 것 (chain rule)", "factors (chain rule)"), x0 + 4, y0, { color: c.muted, size: 11, w: "600" });
  txt(ctx, tr("누적 곱", "running product"), x0 + pw - 4, y0, { color: c.muted, size: 11, w: "600", align: "right" });
  line(ctx, [[x0, y0 + 7], [x0 + pw, y0 + 7]], c.line, 1);
  T.f.forEach((o, q) => {
    const y = y0 + 26 + q * rh, on = q < k;
    ctx.save(); ctx.globalAlpha = on ? 1 : 0.35;
    badge(ctx, c, q, x0 + 12, y - 4, on ? c.fa : c.muted);
    txt(ctx, `${q ? "× " : ""}${o.sym} ${on ? eqv(o.v) : "= ?"}`, x0 + 28, y, { color: c.ink, size: 12, w: "600" });
    txt(ctx, o.m, x0 + 28, y + 16, { color: c.muted, size: 10.5 });
    if (on) txt(ctx, fx(prod6b(T.f, q + 1), 4), x0 + pw - 4, y, { color: c.fa, size: 12.5, mono: true, w: "700", align: "right" });
    ctx.restore();
  });
  const yr = y0 + 26 + n * rh + 4;
  line(ctx, [[x0, yr - 14], [x0 + pw, yr - 14]], c.line, 1);
  txt(ctx, k >= n ? `= ${T.res} ≈ ${fx(prod6b(T.f, n), 4)}` : `= ${T.res} = ?`, x0 + 28, yr + 4, { color: k >= n ? c.fa : c.muted, size: 13, w: "700" });
});
function upd6b() {
  paint(F6b);
  const T = CH6B[S6b.tgt], k = S6b.k, n = T.f.length;
  const lines = T.f.slice(0, k).map((o, q) => `${CIRC[q]} ${q ? "× " : ""}${o.sym} ${eqv(o.v)}   → ${tr("누적", "running")} ${fx(prod6b(T.f, q + 1), 4)}`);
  const head = tr(`L ≈ ${fx(G0.f.L, 4)}에서 시작해 ${T.res}까지 ${n}칸을 거꾸로 간다.`, `Start at L ≈ ${fx(G0.f.L, 4)} and go ${n} steps back to ${T.res}.`);
  const tail = k >= n ? tr(`\n→ ${T.res} ≈ ${fx(prod6b(T.f, n), 4)}: 6절 예제, 8절 PyTorch 출력과 같은 값`, `\n→ ${T.res} ≈ ${fx(prod6b(T.f, n), 4)}: the same value as the section 6 example and the section 8 PyTorch output`) : "";
  $("r6b").textContent = head + (lines.length ? "\n" + lines.join("\n") : "") + tail;
  $("b6bnext").disabled = k >= n;
}
$("b6bnext").addEventListener("click", () => { stopRun(S6b); if (S6b.k < CH6B[S6b.tgt].f.length) { S6b.k++; upd6b(); } });
$("b6breset").addEventListener("click", () => { stopRun(S6b); S6b.k = 0; upd6b(); });
$("b6bplay").addEventListener("click", () => { S6b.k = 0; upd6b(); runSteps(S6b, CH6B[S6b.tgt].f.length, () => { S6b.k++; upd6b(); }, 1000); });
bindSeg("g6bt", v => { stopRun(S6b); S6b.tgt = v; S6b.k = 0; upd6b(); });

/* ================= 6절 셋째 그림: gradient 확인 = weight를 조금 바꿔 보기 (2026-12-24) =================
   Section 6, third figure: checking a gradient by nudging one parameter (2026-12-24)
   parameter 하나에 Δ를 더해 forward를 다시 한다. 실제 L과, 직선 estimate L₀ + gradient × Δ를 비교
   Add Δ to one parameter and run the forward pass again; compare the real L with the straight-line estimate L₀ + gradient × Δ */
const NUDGE6 = {
  w21: { sym: "w₂₁", get: P => P.W2[0][0], set: (P, v) => { P.W2[0][0] = v; }, g: G0.W2[0][0], edge: [2, 0, 0] },
  w112: { sym: "(W₁)₁₂", get: P => P.W1[0][1], set: (P, v) => { P.W1[0][1] = v; }, g: G0.W1[0][1], edge: [1, 0, 1] },
  b2: { sym: "b₂", get: P => P.b2[0], set: (P, v) => { P.b2[0] = v; }, g: G0.b2[0], node: [2, 0] }
};
const S6c = { p: "w21", d: 0.1 };
function L6c(key, d) { const P = copy221(NET), o = NUDGE6[key]; o.set(P, o.get(P) + d); return fwd221(P).L; }
const F6c = fig("cv6c", w => (w >= 640 ? 290 : 520), (ctx, w, h, c) => {
  const wide = w >= 640, o = NUDGE6[S6c.p], d = S6c.d, L0 = G0.f.L;
  const NB = wide ? { l: 40, t: 56, w: Math.round(w * 0.3) - 52, h: h - 110 } : { l: 40, t: 56, w: w - 100, h: 150 };
  panelTitle(ctx, c, tr(`${o.sym}만 Δ만큼 바꾼다`, `Change only ${o.sym}, by Δ`), 12, 18);
  const pos = drawNet(ctx, c, [2, 2, 1], NB, { r: 18, W: [NET.W1, NET.W2], wScale: 2, vals: [NET.x, [null, null], [null]], dp: 1, valSize: 10,
    hl: (l, j, i) => (o.edge ? (o.edge[0] === l && o.edge[1] === j && o.edge[2] === i ? true : false) : false) });
  const v0 = o.get(NET), lab = `${o.sym} = ${ft(v0, 3)} ${d < 0 ? "−" : "+"} ${ft(Math.abs(d), 3)} = ${ft(v0 + d, 3)}`;
  // 바꾼 값의 식은 network 위쪽 빈 줄에 (neuron 원과 겹치지 않게) / the changed value goes on the free row above the network (clear of the circles)
  let cx;
  if (o.edge) { const [l, j, i] = o.edge, a = pos[l - 1][i], b = pos[l][j]; cx = (a[0] + b[0]) / 2; }
  else { const p = pos[2][0]; cx = p[0]; ctx.save(); ctx.strokeStyle = c.miss; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(p[0], p[1], 22, 0, 2 * Math.PI); ctx.stroke(); ctx.restore(); }
  txtBg(ctx, c, lab, clamp(cx, NB.l + 70, NB.l + NB.w), NB.t - 4, { color: c.miss, size: 11.5, w: "700", align: "center" });
  // L(Δ) 곡선과 tangent / the curve L(Δ) and its tangent
  const B = wide ? { l: Math.round(w * 0.36) + 44, t: 36, w: w - Math.round(w * 0.36) - 60, h: h - 82 } : { l: 52, t: NB.t + NB.h + 62, w: w - 68, h: h - (NB.t + NB.h + 62) - 46 };
  let mx = 0; for (let i = 0; i <= 80; i++) mx = Math.max(mx, L6c(S6c.p, -2 + i / 20));
  const top = Math.ceil(mx * 1.12 * 5) / 5;
  const A = axes(ctx, c, B, [-2, 2], [0, top], { xt: [-2, -1, 0, 1, 2], yt: ticksR(0, top, 4), xlabel: tr(`Δ (${o.sym}에 더한 값)`, `Δ (added to ${o.sym})`) });
  txt(ctx, "L", B.l - 30, B.t - 6, { color: c.muted, size: 11.5 });
  clipBox(ctx, B);
  line(ctx, curve(A, t => L6c(S6c.p, t), [-2, 2], 160), c.sig, 2.6);
  line(ctx, curve(A, t => L0 + o.g * t, [-2, 2], 2), c.fa, 1.8, [6, 4]);
  ctx.restore();
  const Lr = L6c(S6c.p, d), Le = L0 + o.g * d;
  line(ctx, [[A.X(d), A.Y(clamp(Lr, 0, top))], [A.X(d), A.Y(clamp(Le, 0, top))]], c.ink, 1.4, [2, 3]);
  line(ctx, [[A.X(0), A.Y(L0)], [A.X(d), A.Y(L0)]], c.muted, 1, [2, 3]);
  dot(ctx, A.X(0), A.Y(L0), 4.5, c.ink);
  if (Le >= 0 && Le <= top) dot(ctx, A.X(d), A.Y(Le), 5, c.bg, c.fa);
  dot(ctx, A.X(d), A.Y(clamp(Lr, 0, top)), 5.5, c.sig, c.bg);
  txtBg(ctx, c, tr("실제 L (forward를 다시)", "real L (forward again)"), B.l + B.w - 4, B.t + 14, { color: c.sig, size: 11.5, w: "700", align: "right" });
  txtBg(ctx, c, tr(`직선 estimate: L₀ + (${fx(o.g, 4)}) × Δ`, `straight line: L₀ + (${fx(o.g, 4)}) × Δ`), B.l + B.w - 4, B.t + 32, { color: c.fa, size: 11.5, w: "700", align: "right" });
});
function upd6c() {
  paint(F6c);
  const o = NUDGE6[S6c.p], d = S6c.d, L0 = G0.f.L, Lr = L6c(S6c.p, d), v0 = o.get(NET);
  const small = Math.abs(d) <= 0.2;
  $("r6c").textContent = tr(
    `${o.sym} = ${ft(v0, 3)} ${d < 0 ? "−" : "+"} ${ft(Math.abs(d), 3)} = ${ft(v0 + d, 3)}\n실제: L ≈ ${fx(L0, 4)} → ${fx(Lr, 4)}  (변화 ${fx(Lr - L0, 4)})\ngradient estimate: ∂L/∂${o.sym} × Δ ≈ ${fx(o.g, 4)} × ${pft(d)} ≈ ${fx(o.g * d, 4)}\n→ ${d === 0 ? "Δ = 0: 지금 자리" : small ? "Δ가 작으면 둘이 거의 같다: gradient = 지금 자리에서 L의 slope" : "Δ가 크면 곡선이 직선에서 멀어진다: gradient는 지금 자리의 slope일 뿐이다"}`,
    `${o.sym} = ${ft(v0, 3)} ${d < 0 ? "−" : "+"} ${ft(Math.abs(d), 3)} = ${ft(v0 + d, 3)}\nreal: L ≈ ${fx(L0, 4)} → ${fx(Lr, 4)}  (change ${fx(Lr - L0, 4)})\ngradient estimate: ∂L/∂${o.sym} × Δ ≈ ${fx(o.g, 4)} × ${pft(d)} ≈ ${fx(o.g * d, 4)}\n→ ${d === 0 ? "Δ = 0: where we are now" : small ? "for a small Δ the two almost agree: the gradient = the slope of L right here" : "for a large Δ the curve leaves the line: the gradient is only the slope right here"}`);
}
bindSeg("g6cp", v => { S6c.p = v; upd6c(); });
bindRange("i6cd", "o6cd", v => ft(v, 2), v => { S6c.d = v; upd6c(); });

/* ================= 7절 첫 그림: 같은 sample로 한 바퀴씩 (2026-12-24) =================
   Section 7, first figure: one loop at a time on the same sample (2026-12-24)
   forward → loss → backprop → 고치기 (η = 0.5). 9개 모두 고치기와 W₂만 고치기를 비교
   forward → loss → backprop → update (η = 0.5); compare updating all 9 parameters with updating only W₂ */
const ETA7B = 0.5, MAX7B = 40;
function step221(P, mode) {
  const g = grad221(P), up = (A, G) => A.map((r, j) => (Array.isArray(r) ? r.map((v, i) => v - ETA7B * G[j][i]) : r - ETA7B * G[j]));
  P.W2 = up(P.W2, g.W2);
  if (mode === "all") { P.b2 = up(P.b2, g.b2); P.W1 = up(P.W1, g.W1); P.b1 = up(P.b1, g.b1); }
  return g;
}
const TRAJ7B = {};
["all", "w2"].forEach(m => { const P = copy221(NET), t = [fwd221(P)]; for (let i = 0; i < MAX7B; i++) { step221(P, m); t.push(fwd221(P)); } TRAJ7B[m] = t.map(f => [f.yh, f.L]); });
const S7b = { mode: "all", P: null, cyc: 0, phase: 0, cur: null, timer: 0 };
function plan7b() { const g = grad221(S7b.P), old = S7b.P.W2[0][0]; S7b.cur = { g, old, nw: old - ETA7B * g.W2[0][0] }; }
const F7b = fig("cv7b", w => (w >= 640 ? 300 : 560), (ctx, w, h, c) => {
  const wide = w >= 640, cur = S7b.cur, f = cur.g.f, ph = S7b.phase;
  const D = wide ? { x: 12, y: 30, w: Math.round(w * 0.46) - 24, h: h - 48 } : { x: 12, y: 30, w: w - 24, h: 220 };
  const bw = Math.min(170, (D.w - 56) / 2), bh = 56;
  const boxes = [
    [D.x, D.y, tr("① forward", "① forward"), `ŷ ≈ ${fx(f.yh, 4)}`],
    [D.x + D.w - bw, D.y, tr("② loss", "② loss"), `L ≈ ${fx(f.L, 4)}`],
    [D.x + D.w - bw, D.y + D.h - bh, tr("③ backprop", "③ backprop"), `∂L/∂w₂₁ ≈ ${fx(cur.g.W2[0][0], 4)}`],
    [D.x, D.y + D.h - bh, tr(`④ 고치기 (η = ${ETA7B})`, `④ update (η = ${ETA7B})`), `w₂₁: ${fx(cur.old, 3)} → ${fx(cur.nw, 3)}`]
  ];
  panelTitle(ctx, c, tr(`한 바퀴 = 네 단계 (${S7b.mode === "all" ? "9개 모두 고친다" : "W₂ 2개만 고친다"})`, `One loop = four stages (${S7b.mode === "all" ? "update all 9" : "update only the 2 in W₂"})`), 12, 18);
  const cx = [D.x + bw, D.x + D.w - bw / 2, D.x + D.w - bw, D.x + bw / 2];
  arrowS(ctx, D.x + bw + 4, D.y + bh / 2, D.x + D.w - bw - 6, D.y + bh / 2, c.muted, 1.6, 7);
  arrowS(ctx, cx[1], D.y + bh + 4, cx[1], D.y + D.h - bh - 6, c.muted, 1.6, 7);
  arrowS(ctx, D.x + D.w - bw - 4, D.y + D.h - bh / 2, D.x + bw + 6, D.y + D.h - bh / 2, c.fa, 1.6, 7);
  arrowS(ctx, cx[3], D.y + D.h - bh - 4, cx[3], D.y + bh + 6, c.muted, 1.6, 7);
  boxes.forEach(([x, y, t, v], i) => {
    const on = ph === i + 1, done = ph > i + 1 || ph === 0;
    rrect(ctx, x, y, bw, bh, 8, on ? (i === 2 ? c.okwash : c.sigwash) : c.bg, on ? (i === 2 ? c.ok : c.sig) : c.line, on ? 2.4 : 1.2);
    txt(ctx, t, x + 10, y + 21, { color: c.ink, size: 12, w: "700" });
    ctx.save(); ctx.globalAlpha = on || done ? 1 : 0.35;
    txt(ctx, v, x + 10, y + 42, { color: i === 2 ? c.fa : c.ink, size: 11.5, mono: true });
    ctx.restore();
  });
  txt(ctx, tr(`바퀴 ${S7b.cyc}`, `loop ${S7b.cyc}`), D.x + D.w / 2, D.y + D.h / 2 + 6, { color: c.ink, size: 16, w: "700", align: "center" });
  // 오른쪽 (또는 아래): 바퀴마다 ŷ와 L / right (or below): ŷ and L per loop
  const C = wide ? { l: Math.round(w * 0.46) + 40, t: 40, w: w - Math.round(w * 0.46) - 56, h: h - 86 } : { l: 44, t: D.y + D.h + 62, w: w - 60, h: h - (D.y + D.h + 62) - 44 };
  const n = Math.max(10, S7b.cyc), other = S7b.mode === "all" ? "w2" : "all";
  const A = axes(ctx, c, C, [0, n], [0, 1], { xt: ticksR(0, n, 5), yt: [0, 0.25, 0.5, 0.75, 1], xlabel: tr("바퀴 (고친 횟수)", "loops (updates so far)") });
  panelTitle(ctx, c, tr("바퀴마다 ŷ (파랑)와 L (빨강)", "ŷ (blue) and L (red) per loop"), C.l, C.t - 12);
  const T = TRAJ7B[S7b.mode].slice(0, S7b.cyc + 1), O = TRAJ7B[other].slice(0, S7b.cyc + 1);
  ctx.save(); ctx.globalAlpha = 0.45;
  line(ctx, O.map((v, i) => [A.X(i), A.Y(v[0])]), c.sig, 1.4, [4, 4]); line(ctx, O.map((v, i) => [A.X(i), A.Y(v[1])]), c.fa, 1.4, [4, 4]);
  ctx.restore();
  line(ctx, T.map((v, i) => [A.X(i), A.Y(v[0])]), c.sig, 2.4); line(ctx, T.map((v, i) => [A.X(i), A.Y(v[1])]), c.fa, 2.4);
  T.forEach((v, i) => { dot(ctx, A.X(i), A.Y(v[0]), 2.8, c.sig); dot(ctx, A.X(i), A.Y(v[1]), 2.8, c.fa); });
  const last = T[T.length - 1];
  txtBg(ctx, c, `ŷ ${fx(last[0], 3)}`, A.X(S7b.cyc) + (S7b.cyc > n * 0.8 ? -6 : 6), A.Y(last[0]) - 8, { color: c.sig, size: 11.5, w: "700", align: S7b.cyc > n * 0.8 ? "right" : "left" });
  txtBg(ctx, c, `L ${fx(last[1], 3)}`, A.X(S7b.cyc) + (S7b.cyc > n * 0.8 ? -6 : 6), A.Y(last[1]) + 18, { color: c.fa, size: 11.5, w: "700", align: S7b.cyc > n * 0.8 ? "right" : "left" });
  txt(ctx, tr(`점선 = ${other === "w2" ? "W₂만 고칠 때" : "9개 모두 고칠 때"}`, `dashed = ${other === "w2" ? "updating only W₂" : "updating all 9"}`), C.l + 8, C.t + 16, { color: c.muted, size: 11 });   // 왼쪽 위: 곡선 끝 이름과 겹치지 않게 / top-left, clear of the curve-end labels
});
function upd7b() {
  paint(F7b);
  const T = TRAJ7B[S7b.mode], k = S7b.cyc, who = S7b.mode === "all" ? tr("9개 모두 고침", "all 9 updated") : tr("W₂ 2개만 고침", "only the 2 in W₂ updated");
  $("r7b").textContent = k === 0 ? tr(`바퀴 0 (처음): ŷ ≈ ${fx(T[0][0], 4)}, L ≈ ${fx(T[0][1], 4)}. '한 바퀴'를 누르면 네 단계를 차례로 지난다.`, `Loop 0 (start): ŷ ≈ ${fx(T[0][0], 4)}, L ≈ ${fx(T[0][1], 4)}. Press 'One loop' to go through the four stages in turn.`)
    : tr(`바퀴 ${k}: ŷ ${fx(T[k - 1][0], 4)} → ${fx(T[k][0], 4)}, L ${fx(T[k - 1][1], 4)} → ${fx(T[k][1], 4)}  (${who}, η = ${ETA7B})\n처음부터: ŷ ${fx(T[0][0], 4)} → ${fx(T[k][0], 4)}, L ${fx(T[0][1], 4)} → ${fx(T[k][1], 4)}`,
      `Loop ${k}: ŷ ${fx(T[k - 1][0], 4)} → ${fx(T[k][0], 4)}, L ${fx(T[k - 1][1], 4)} → ${fx(T[k][1], 4)}  (${who}, η = ${ETA7B})\nSince the start: ŷ ${fx(T[0][0], 4)} → ${fx(T[k][0], 4)}, L ${fx(T[0][1], 4)} → ${fx(T[k][1], 4)}`);
  $("b7bone").disabled = $("b7bten").disabled = k >= MAX7B;
}
function reset7b() { stopRun(S7b); S7b.P = copy221(NET); S7b.cyc = 0; S7b.phase = 0; plan7b(); upd7b(); }
function finish7b() { step221(S7b.P, S7b.mode); S7b.cyc++; }
$("b7bone").addEventListener("click", () => {
  if (S7b.cyc >= MAX7B) return;
  stopRun(S7b); if (S7b.phase > 0 && S7b.phase < 4) { finish7b(); }
  plan7b(); S7b.phase = 0;
  runSteps(S7b, 4, () => { S7b.phase++; if (S7b.phase === 4) finish7b(); upd7b(); }, 600);
});
$("b7bten").addEventListener("click", () => {
  stopRun(S7b); if (S7b.phase > 0 && S7b.phase < 4) finish7b();
  for (let i = 0; i < 10 && S7b.cyc < MAX7B; i++) { plan7b(); finish7b(); }
  S7b.phase = 4; upd7b();
});
$("b7breset").addEventListener("click", reset7b);
bindSeg("g7bm", v => { S7b.mode = v; reset7b(); });

// 처음 그리기
// First paint
upd2(); upd3(); upd3b(); upd4(); upd5(); upd6b(); upd6(); upd6c(); new7(); upd7(); reset7b();
repaintAll();
