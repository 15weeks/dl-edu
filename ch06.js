/* 6장 그림과 조작. 한글판(ch06-activation-loss-normalization-KR.html)과 영어판(ch06-activation-loss-normalization.html)이 같이 쓴다
   Chapter 6 figures and interactions, shared by the Korean and English pages
   wine data는 assets/data/ch06_data.js (tools/ch06_numbers.py가 만든다)
   The wine data live in assets/data/ch06_data.js (made by tools/ch06_numbers.py) */
"use strict";

/* ================= 1절 / Section 1 ================= */
// activation 탐색기: 왼쪽 = f(z), 오른쪽 = gradient f′(z). 회색 = 다른 함수들
// Activation explorer: left = f(z), right = slope f′(z). Grey = the other functions
const ACTS = { sigmoid: "sigmoid", tanh: "tanh", relu: "ReLU", leaky: "LeakyReLU(0.1)", elu: "ELU", gelu: "GELU" };
const S1 = { k: "sigmoid", z: 1 };
const dAct = (k, z) => ACT[k].d(z, ACT[k].f(z));
const F1 = fig("cv1", w => (stacked(w, 260, 2, 28) ? 560 : 290), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 260), zr = [-4, 4];
  [[tr("f(z)", "f(z)"), (k, z) => ACT[k].f(z), [-1.6, 4.2], [-1, 0, 1, 2, 3, 4]], [tr("gradient f′(z)", "slope f′(z)"), dAct, [-0.3, 1.3], [0, 0.25, 0.5, 1]]].forEach(([name, F, yr, yt], k) => {
    const p = P[k], B = { l: p.x + 40, t: p.y + 30, w: p.w - 52, h: p.h - 76 };
    const A = axes(ctx, c, B, zr, yr, { xt: [-4, -2, 0, 2, 4], yt, xlabel: "z" });
    panelTitle(ctx, c, `${ACTS[S1.k]}: ${name}`, B.l, p.y + 14);
    clipBox(ctx, B);
    line(ctx, [[B.l, A.Y(0)], [B.l + B.w, A.Y(0)]], c.muted, 1);
    Object.keys(ACTS).forEach(a => { if (a !== S1.k) line(ctx, curve(A, z => F(a, z), zr, 200), c.line, 1.4); });
    line(ctx, curve(A, z => F(S1.k, z), zr, 300), k ? c.ok : c.sig, 2.8);
    ctx.restore();
    dot(ctx, A.X(S1.z), A.Y(F(S1.k, S1.z)), 6, c.miss, c.bg);
    if (k === 1 && S1.k === "sigmoid") { line(ctx, [[B.l, A.Y(0.25)], [B.l + B.w, A.Y(0.25)]], c.fa, 1.2, [5, 4]); txtBg(ctx, c, tr("최대 0.25", "max 0.25"), B.l + B.w - 4, A.Y(0.25) - 5, { color: c.fa, size: 11, w: "700", align: "right" }); }
  });
});
const NOTE1 = {
  sigmoid: [tr("출력 0~1. gradient 최대 0.25 → layer가 깊으면 gradient가 사라진다", "output 0–1. Slope at most 0.25 → gradients vanish in deep networks"), "nn.Sigmoid()"],
  tanh: [tr("출력 −1~1, 0을 가운데로. 양 끝에서 gradient가 0에 가깝다", "output −1 to 1, centred on 0. Slope near 0 at both ends"), "nn.Tanh()"],
  relu: [tr("z > 0이면 gradient 1 (사라지지 않음). z < 0이면 0 → 모든 입력에서 z < 0이 되면 gradient가 늘 0이라 weight가 다시 바뀌지 않는다 (계속 꺼진 neuron, dead ReLU)", "slope 1 for z > 0 (does not vanish). 0 for z < 0 → if z < 0 for every input, the gradient is always 0 and the weights never change again (a neuron that stays off, dead ReLU)"), "nn.ReLU()"],
  leaky: [tr("z < 0에서도 gradient 0.1 (PyTorch 기본은 0.01): 꺼지지 않는다", "slope 0.1 even for z < 0 (PyTorch's default is 0.01): never dies"), "nn.LeakyReLU(0.1)"],
  elu: [tr("z < 0에서 부드럽게 −1로 간다", "goes smoothly to −1 for z < 0"), "nn.ELU()"],
  gelu: [tr("ReLU를 매끄럽게 한 모양. Transformer(14장)의 기본", "a smooth ReLU. The default in Transformers (chapter 14)"), "nn.GELU()"]
};
function upd1() {
  paint(F1);
  const k = S1.k, z = S1.z;
  $("r1").textContent = tr(`${ACTS[k]}: f(${fx(z)}) ≈ ${fx(ACT[k].f(z), 4)}, gradient f′(${fx(z)}) ≈ ${fx(dAct(k, z), 4)}   PyTorch: ${NOTE1[k][1]}\n→ ${NOTE1[k][0]}`,
    `${ACTS[k]}: f(${fx(z)}) ≈ ${fx(ACT[k].f(z), 4)}, slope f′(${fx(z)}) ≈ ${fx(dAct(k, z), 4)}   PyTorch: ${NOTE1[k][1]}\n→ ${NOTE1[k][0]}`);
}
bindSeg("g1f", v => { S1.k = v; upd1(); });
bindRange("i1z", "o1z", v => fx(v, 1), v => { S1.z = v; upd1(); });

/* ================= 2절 / Section 2 ================= */
// hidden layer 10개짜리 network에서 layer마다 gradient 크기 (log 눈금). 지금 browser에서 계산
// Gradient size per layer in a network with 10 hidden layers (log scale). Computed live in the browser
const R2 = makeRng(3), X2 = Array.from({ length: 32 }, () => Array.from({ length: 16 }, () => R2.n())), Y2 = X2.map((_, i) => i % 2);
const S2 = { a: "sigmoid", seed: 4, m: null };
function comp2() {
  const net = new TinyNet([16, ...Array(10).fill(32), 1], { hidden: S2.a, seed: S2.seed, init: S2.a === "relu" ? "kaiming" : "xavier" });
  const { gW } = net.grads(X2, Y2, false);
  S2.m = gW.map(W => { const f = W.flat(); return f.reduce((s, v) => s + Math.abs(v), 0) / f.length; });
}
const F2 = fig("cv2", 290, (ctx, w, h, c) => {
  const B = { l: 56, t: 30, w: w - 70, h: h - 80 }, n = S2.m.length, cw = B.w / n;
  const A = axes(ctx, c, B, [0, n], [-9, 0], { xt: [], yt: [[-8, "10⁻⁸"], [-6, "10⁻⁶"], [-4, "10⁻⁴"], [-2, "0.01"], [0, "1"]] });
  panelTitle(ctx, c, tr(`layer마다 |∂L/∂W|의 평균 (${S2.a}, hidden layer 10개 × neuron 32)`, `Mean |∂L/∂W| per layer (${S2.a}, 10 hidden layers × 32 neurons)`), B.l, 16);
  S2.m.forEach((v, i) => {
    const x = B.l + i * cw + cw * 0.18, y = A.Y(clamp(Math.log10(v), -9, 0)), bad = v < 1e-4;
    ctx.fillStyle = bad ? c.fa : c.ok; ctx.globalAlpha = 0.8; ctx.fillRect(x, y, cw * 0.64, B.t + B.h - y); ctx.globalAlpha = 1;
    txt(ctx, i < n - 1 ? String(i + 1) : tr("출력", "out"), x + cw * 0.32, B.t + B.h + 15, { color: c.muted, size: 11, align: "center", mono: i < n - 1 });
    if (cw > 36) txt(ctx, sci(v), x + cw * 0.32, y - 5, { color: bad ? c.fa : c.ok, size: 9.5, align: "center", mono: true });
  });
  txt(ctx, tr("layer 번호 (1 = 입력 쪽)", "layer (1 = input side)"), B.l + B.w / 2, B.t + B.h + 33, { color: c.muted, size: 11.5, align: "center" });
});
function upd2() {
  comp2(); paint(F2);
  const m = S2.m, r = m[0] / m[m.length - 2];
  $("r2").textContent = tr(`layer 1 / layer 10 gradient 크기 비 ≈ ${sci(r)}\n→ ${r < 1e-3 ? "layer 1은 거의 배우지 못한다 (sigmoid의 gradient ≤ 0.25가 10번 곱해졌다)" : "layer마다 비슷하다: 입력 쪽 layer도 배운다"}`,
    `ratio of gradient size, layer 1 / layer 10 ≈ ${sci(r)}\n→ ${r < 1e-3 ? "layer 1 barely learns (the sigmoid's slope ≤ 0.25 was multiplied ten times)" : "about the same at every layer: the input-side layers learn too"}`);
}
bindSeg("g2a", v => { S2.a = v; upd2(); });
$("b2seed").addEventListener("click", () => { S2.seed++; upd2(); });

/* ================= 3절 / Section 3 ================= */
// 정답 y = 1. 왼쪽 = loss, 오른쪽 = z에 대한 gradient의 크기. MSE는 크게 틀릴 때 gradient가 사라진다
// Answer y = 1. Left = loss, right = size of the slope with respect to z. MSE's slope vanishes exactly when it is very wrong
const S3 = { p: 0.01 };
const mse3 = p => (1 - p) ** 2, bce3 = p => -Math.log(p), gm3 = p => 2 * (1 - p) * p * (1 - p), gb3 = p => 1 - p;
const F3 = fig("cv3", w => (stacked(w, 260, 2, 28) ? 560 : 290), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 260), pr = [0.001, 1];
  [[tr("loss (정답 y = 1)", "Loss (answer y = 1)"), mse3, bce3, [0, 5], [0, 1, 2, 3, 4, 5]], [tr("|gradient| = 고치는 힘", "|slope| = how hard it pushes"), gm3, gb3, [0, 1.05], [0, 0.25, 0.5, 0.75, 1]]].forEach(([name, fm, fb, yr, yt], k) => {
    const p = P[k], B = { l: p.x + 40, t: p.y + 30, w: p.w - 52, h: p.h - 76 };
    const A = axes(ctx, c, B, [0, 1], yr, { xt: [0, 0.25, 0.5, 0.75, 1], yt, xlabel: tr("정답에 준 확률 p", "probability p given to the answer") });
    panelTitle(ctx, c, name, B.l, p.y + 14);
    clipBox(ctx, B);
    line(ctx, curve(A, fm, pr, 300), c.miss, 2.4); line(ctx, curve(A, fb, pr, 300), c.sig, 2.4);
    ctx.restore();
    dot(ctx, A.X(S3.p), A.Y(Math.min(fm(S3.p), yr[1])), 5.5, c.miss, c.bg); dot(ctx, A.X(S3.p), A.Y(Math.min(fb(S3.p), yr[1])), 5.5, c.sig, c.bg);
    txtBg(ctx, c, "MSE", A.X(0.75), A.Y(Math.min(fm(0.75), yr[1])) - 10, { color: c.miss, size: 12, w: "700", align: "center" });
    txtBg(ctx, c, tr("cross-entropy", "cross-entropy"), A.X(k ? 0.3 : 0.14), A.Y(Math.min(fb(k ? 0.3 : 0.14), yr[1])) - 10, { color: c.sig, size: 12, w: "700" });
  });
});
function upd3() {
  paint(F3);
  const p = S3.p;
  $("r3").textContent = tr(`p = ${fx(p, 3)} (정답 1에 ${fx(p * 100, 1)}%):\nMSE ≈ ${fx(mse3(p), 4)}, 고치는 힘 |∂L/∂z| ≈ ${fx(gm3(p), 4)}\ncross-entropy ≈ ${fx(bce3(p), 4)}, 고치는 힘 |∂L/∂z| = ${fx(gb3(p), 4)}   (${fx(gb3(p) / Math.max(gm3(p), 1e-9), 1)}배)`,
    `p = ${fx(p, 3)} (${fx(p * 100, 1)}% on the answer 1):\nMSE ≈ ${fx(mse3(p), 4)}, push |∂L/∂z| ≈ ${fx(gm3(p), 4)}\ncross-entropy ≈ ${fx(bce3(p), 4)}, push |∂L/∂z| = ${fx(gb3(p), 4)}   (${fx(gb3(p) / Math.max(gm3(p), 1e-9), 1)}×)`);
}
bindRange("i3p", "o3p", v => fx(v, 3), v => { S3.p = v; upd3(); });

/* ================= 5절 / Section 5 ================= */
// feature 크기가 다르면 loss 등고선이 길쭉하다. z-score로 맞추면 둥글어져 GD가 곧게 간다
// Features of different sizes stretch the loss contours. z-scoring rounds them and GD goes straight
const R5 = makeRng(6), X5 = [], Y5 = [];
for (let i = 0; i < 100; i++) { const a = R5.n(), b = 5 * R5.n(); X5.push([a, b]); Y5.push(a + 0.2 * b + 0.3 * R5.n()); }
function moments(X, Y) {
  const n = X.length, mx = [0, 1].map(j => meanOf(X.map(r => r[j]))), my = meanOf(Y);
  const Xc = X.map(r => [r[0] - mx[0], r[1] - mx[1]]), Yc = Y.map(v => v - my);
  const S = [0, 1].map(i => [0, 1].map(j => Xc.reduce((s, r) => s + r[i] * r[j], 0) / n)), b = [0, 1].map(i => Xc.reduce((s, r, k) => s + r[i] * Yc[k], 0) / n), cc = Yc.reduce((s, v) => s + v * v, 0) / n;
  return { S, b, cc };
}
const SD5 = [0, 1].map(j => sdOf(X5.map(r => r[j])));
const MOM = { raw: moments(X5, Y5), z: moments(X5.map(r => [r[0] / SD5[0], r[1] / SD5[1]]), Y5) };
const lossQ = (M, w) => w[0] * (M.S[0][0] * w[0] + M.S[0][1] * w[1]) + w[1] * (M.S[1][0] * w[0] + M.S[1][1] * w[1]) - 2 * (M.b[0] * w[0] + M.b[1] * w[1]) + M.cc;
const gradQ = (M, w) => [2 * (M.S[0][0] * w[0] + M.S[0][1] * w[1] - M.b[0]), 2 * (M.S[1][0] * w[0] + M.S[1][1] * w[1] - M.b[1])];
const lamMax = M => { const a = M.S[0][0], d = M.S[1][1], b = M.S[0][1]; return (a + d) / 2 + Math.sqrt(((a - d) / 2) ** 2 + b * b); };
const wStar = M => { const a = M.S[0][0], b = M.S[0][1], d = M.S[1][1], det = a * d - b * b; return [(d * M.b[0] - b * M.b[1]) / det, (a * M.b[1] - b * M.b[0]) / det]; };
const S5 = { f: 0.5 };
function path5(M, n = 30) { const lr = S5.f * 2 / (2 * lamMax(M)), P = [[-1, -0.8]]; for (let i = 0; i < n; i++) { const w = P[P.length - 1], g = gradQ(M, w); P.push([w[0] - lr * g[0], w[1] - lr * g[1]]); } return { P, lr }; }
function stepsTo(M) { const lr = S5.f * 2 / (2 * lamMax(M)), ws = wStar(M), d0 = Math.hypot(-1 - ws[0], -0.8 - ws[1]); let w = [-1, -0.8]; for (let i = 1; i <= 5000; i++) { const g = gradQ(M, w); w = [w[0] - lr * g[0], w[1] - lr * g[1]]; if (Math.hypot(w[0] - ws[0], w[1] - ws[1]) < 0.01 * d0) return i; } return 5000; }
const F5 = fig("cv5", w => (stacked(w, 260, 2, 24) ? 620 : 320), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 24, 260);
  [["raw", tr("원래 단위 (x₂가 x₁보다 5배 크다)", "Original units (x₂ is 5× larger than x₁)")], ["z", tr("z-score 뒤 (둘 다 standard deviation 1)", "After z-score (both have SD 1)")]].forEach(([k, name], i) => {
    const p = P[i], side = Math.min(p.w - 40, p.h - 56), B = { l: p.x + 34, t: p.y + 28, w: side, h: side }, M = MOM[k], ws = wStar(M);
    const R = { xr: [-1.6, 2.2], yr: [-1.6, 2.2] };
    contour(ctx, c, B, (a, b) => Math.sqrt(lossQ(M, [a, b])), R.xr, R.yr, "norm" + k);
    const A = axes(ctx, c, B, R.xr, R.yr, { xt: [-1, 0, 1, 2], yt: [-1, 0, 1, 2], grid: false });
    panelTitle(ctx, c, name, B.l, p.y + 16);
    const { P: path } = path5(M);
    clipBox(ctx, B); line(ctx, path.map(v => [A.X(v[0]), A.Y(v[1])]), c.miss, 2); path.forEach(v => dot(ctx, A.X(v[0]), A.Y(v[1]), 2.4, c.miss)); ctx.restore();
    dot(ctx, A.X(ws[0]), A.Y(ws[1]), 5.5, c.ok, c.bg); dot(ctx, A.X(-1), A.Y(-0.8), 5, c.ink);
    txt(ctx, "w₁", B.l + B.w - 4, B.t + B.h - 6, { color: c.muted, size: 11, align: "right" }); txt(ctx, "w₂", B.l + 6, B.t + 12, { color: c.muted, size: 11 });
  });
});
function upd5() {
  paint(F5);
  const r = MOM.raw, z = MOM.z, cr = lamMax(r) / (r.S[0][0] + r.S[1][1] - lamMax(r)), cz = lamMax(z) / (z.S[0][0] + z.S[1][1] - lamMax(z));
  $("r5").textContent = tr(`그림의 길 = 처음 30걸음, η = 발산하지 않는 가장 큰 η의 ${Math.round(S5.f * 100)}%\n원래 단위: 등고선 길이 비 ${fx(Math.sqrt(cr), 1)} : 1, w*까지 1% 안으로 ${stepsTo(r)}걸음\nz-score 뒤: 등고선 길이 비 ${fx(Math.sqrt(cz), 1)} : 1, w*까지 1% 안으로 ${stepsTo(z)}걸음${S5.f > 0.5 ? "\n→ 50%를 넘으면 가파른 방향에서 넘쳐 지그재그가 생긴다: z-score 쪽은 걸음이 늘고, 원래 단위 쪽은 완만한 방향이 빨라져 걸음이 준다" : ""}`,
    `path drawn = the first 30 steps, η = ${Math.round(S5.f * 100)}% of the largest stable value\noriginal units: contour axis ratio ${fx(Math.sqrt(cr), 1)} : 1, ${stepsTo(r)} steps to get within 1% of w*\nafter z-score: contour axis ratio ${fx(Math.sqrt(cz), 1)} : 1, ${stepsTo(z)} steps to get within 1% of w*${S5.f > 0.5 ? "\n→ above 50% the steps overshoot in the steep direction and zigzag: the z-score case needs more steps, while the original-units case speeds up along the gentle direction and needs fewer" : ""}`);
}
bindRange("i5f", "o5f", v => Math.round(v * 100) + "%", v => { S5.f = v; upd5(); });

/* ================= 6절 / Section 6 ================= */
// batch normalization: batch 16개의 평균·variance로 맞추고 γ, β로 다시 늘이고 옮긴다
// Batch normalization: normalise with the 16-sample batch's mean and variance, then stretch and shift with γ, β
const S6 = { x: [], gamma: 1, beta: 0, t: 1, timer: 0, rm: 0, rv: 1, nb: 0, rng: makeRng(21) };
function batch6() { const mu = 3 + S6.rng.n() * 0.6, sd = 2 * (1 + S6.rng.n() * 0.15); S6.x = Array.from({ length: 16 }, () => mu + sd * S6.rng.n()); const m = meanOf(S6.x), v = meanOf(S6.x.map(a => (a - m) ** 2)); S6.rm = 0.9 * S6.rm + 0.1 * m; S6.rv = 0.9 * S6.rv + 0.1 * v; S6.nb++; }
const bnStats = () => { const m = meanOf(S6.x), v = meanOf(S6.x.map(a => (a - m) ** 2)); return { m, v, sd: Math.sqrt(v + 1e-5) }; };
const F6 = fig("cv6", 300, (ctx, w, h, c) => {
  const B = { l: 130, t: 30, w: w - 150 }, xr = [-6, 10], X = v => B.l + (v - xr[0]) / (xr[1] - xr[0]) * B.w, { m, sd } = bnStats(), e = S6.t;
  const rows = [[tr("입력 x", "input x"), v => v, c.sig], [tr("x̂ = (x − μ)/σ", "normalised x̂ = (x − μ)/σ"), v => (v - m) / sd, c.ok], [tr("출력 γx̂ + β", "output γx̂ + β"), v => S6.gamma * (v - m) / sd + S6.beta, c.miss]];
  rows.forEach(([name, f, col], r) => {
    const y = B.t + 30 + r * 82;
    txt(ctx, name, 12, y + 4, { color: col, size: 11.5, w: "700" });
    line(ctx, [[X(xr[0]), y], [X(xr[1]), y]], c.muted, 1);
    for (let t = -6; t <= 10; t += 2) { line(ctx, [[X(t), y - 3], [X(t), y + 3]], c.muted, 1); txt(ctx, String(t), X(t), y + 16, { color: c.muted, size: 10, mono: true, align: "center" }); }
    const vals = S6.x.map(v => (r === 0 ? v : rows[0][1](v) + (f(v) - rows[0][1](v)) * e));
    vals.forEach((v, i) => dot(ctx, X(clamp(v, xr[0], xr[1])), y - 10 - (i % 3) * 5, 4, col, c.bg));
    const mm = meanOf(vals), ss = sdOf(vals);
    line(ctx, [[X(mm), y - 30], [X(mm), y + 4]], col, 2);
    line(ctx, [[X(mm - ss), y - 26], [X(mm + ss), y - 26]], col, 1.4, [3, 2]);
    txtBg(ctx, c, `μ ${fx(mm, 2)}, σ ${fx(ss, 2)}`, X(mm) + 6, y - 32, { color: col, size: 10.5, w: "600", mono: true });
  });
});
function upd6() {
  paint(F6);
  const { m, v } = bnStats();
  $("r6").textContent = tr(`batch ${S6.nb}: μ_B ≈ ${fx(m)}, σ_B² ≈ ${fx(v)} → x̂의 평균 0, standard deviation 1 → γ = ${fx(S6.gamma)}, β = ${fx(S6.beta)}로 출력의 평균 ${fx(S6.beta)}, standard deviation ${fx(Math.abs(S6.gamma))}\n평가(eval)에 쓸 running 평균 ${fx(S6.rm)}, running variance ${fx(S6.rv)} (0과 1에서 시작해 batch마다 0.9 × 이전 + 0.1 × 이번)`,
    `batch ${S6.nb}: μ_B ≈ ${fx(m)}, σ_B² ≈ ${fx(v)} → x̂ has mean 0, SD 1 → with γ = ${fx(S6.gamma)}, β = ${fx(S6.beta)} the output has mean ${fx(S6.beta)}, SD ${fx(Math.abs(S6.gamma))}\nrunning mean ${fx(S6.rm)}, running variance ${fx(S6.rv)} for evaluation (they start at 0 and 1; each batch: 0.9 × old + 0.1 × this batch)`);
}
$("b6next").addEventListener("click", () => { batch6(); S6.t = 0; upd6(); runSteps(S6, 12, () => { S6.t = Math.min(1, S6.t + 1 / 12); paint(F6); }, 50, upd6); });
bindRange("i6g", "o6g", v => fx(v, 1), v => { S6.gamma = v; upd6(); });
bindRange("i6b", "o6b", v => fx(v, 1), v => { S6.beta = v; upd6(); });

/* ================= 7절 / Section 7 ================= */
// wine quality: feature 11개의 크기와, normalization 없이 / z-score로 학습한 시험 accuracy
// Wine quality: the sizes of the 11 features, and test accuracy trained without / with z-scoring
const WN = CH06_WINE, TES = new Set(WN.test), TRI = WN.X.map((_, i) => i).filter(i => !TES.has(i)), TEI = WN.test;
const MU7 = WN.names.map((_, j) => meanOf(TRI.map(i => WN.X[i][j]))), SDV7 = WN.names.map((_, j) => sdOf(TRI.map(i => WN.X[i][j])));
const DATA7 = [false, true].map(norm => { const f = x => (norm ? x.map((v, j) => (v - MU7[j]) / SDV7[j]) : x); return { Xt: TRI.map(i => f(WN.X[i])), Yt: TRI.map(i => WN.Y[i]), Xe: TEI.map(i => f(WN.X[i])), Ye: TEI.map(i => WN.Y[i]) }; });
const S7 = { nets: null, hist: [[], []], ep: 0, timer: 0 };
function reset7() { stopRun(S7); S7.nets = [0, 1].map(() => new TinyNet([11, 16, 1], { hidden: "relu", seed: 1, init: "kaiming", opt: { name: "sgd", lr: 0.01 } })); S7.hist = [[], []]; S7.ep = 0; upd7(); }
const F7 = fig("cv7", w => (stacked(w, 280, 2, 28) ? 640 : 330), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 280);
  {
    const p = P[0], B = { l: p.x + 128, t: p.y + 30, w: p.w - 140, h: p.h - 60 }, n = 11, rh = B.h / n;
    panelTitle(ctx, c, tr("feature 11개의 standard deviation (log 눈금)", "Standard deviation of the 11 features (log scale)"), p.x + 8, p.y + 14);
    const X = v => B.l + (Math.log10(v) + 3.2) / 5 * B.w;
    [-3, -2, -1, 0, 1].forEach(e => { line(ctx, [[X(10 ** e), B.t], [X(10 ** e), B.t + B.h]], c.line, 1); txt(ctx, e === 0 ? "1" : "10" + SUP(e), X(10 ** e), B.t + B.h + 13, { color: c.muted, size: 10, align: "center", mono: true }); });
    SDV7.forEach((s, j) => {
      const y = B.t + j * rh;
      txt(ctx, WN.names[j], B.l - 6, y + rh / 2 + 4, { color: c.ink, size: 10.5, align: "right" });
      ctx.fillStyle = c.miss; ctx.globalAlpha = 0.75; ctx.fillRect(B.l, y + rh * 0.2, X(s) - B.l, rh * 0.6); ctx.globalAlpha = 1;
    });
    line(ctx, [[X(1), B.t], [X(1), B.t + B.h]], c.ok, 2.4);
    txtBg(ctx, c, tr("z-score 뒤 = 모두 1", "after z-score = all 1"), X(1) + 5, B.t + 10, { color: c.ok, size: 11, w: "700" });
  }
  {
    const p = P[1], B = { l: p.x + 44, t: p.y + 30, w: p.w - 56, h: p.h - 76 };
    const A = axes(ctx, c, B, [0, 60], [0.45, 0.8], { xt: [0, 20, 40, 60], yt: [[0.5, "50%"], [0.6, "60%"], [0.7, "70%"], [0.8, "80%"]], xlabel: "epoch" });
    panelTitle(ctx, c, tr("시험 accuracy (320개)", "Test accuracy (320 wines)"), B.l, p.y + 14);
    [[S7.hist[0], c.miss, tr("원래 단위", "original units")], [S7.hist[1], c.ok, "z-score"]].forEach(([H, col, name], k) => {
      if (H.length) { clipBox(ctx, B); line(ctx, H.map((v, i) => [A.X(i + 1), A.Y(v)]), col, 2.2); ctx.restore(); txtBg(ctx, c, `${name} ${Math.round(H[H.length - 1] * 100)}%`, A.X(H.length), A.Y(H[H.length - 1]) + (k ? -10 : 18), { color: col, size: 11.5, w: "700", align: H.length > 40 ? "right" : "left" }); }
    });
  }
});
function upd7() {
  paint(F7);
  const a = S7.hist.map(H => (H.length ? Math.round(H[H.length - 1] * 100) + "%" : "–"));
  $("r7").textContent = tr(`epoch ${S7.ep} (network 11-16-1, SGD η 0.01, batch 32, 학습 1279개 · 시험 320개)\n원래 단위: 시험 ${a[0]}   z-score: 시험 ${a[1]}\n→ 큰 feature(total sulfur dioxide, standard deviation 33)가 작은 feature(density, 0.002)를 덮어 버린다. z-score로 맞추면 모든 feature가 고르게 배운다`,
    `epoch ${S7.ep} (network 11-16-1, SGD η 0.01, batch 32, 1279 training · 320 test wines)\noriginal units: test ${a[0]}   z-score: test ${a[1]}\n→ a large feature (total sulfur dioxide, SD 33) drowns out a small one (density, 0.002). With z-scoring every feature gets a fair say`);
  $("b7run").textContent = S7.timer ? tr("멈춤", "Pause") : tr("둘 다 학습", "Train both");
}
$("b7run").addEventListener("click", () => {
  if (S7.timer) { stopRun(S7); upd7(); return; }
  runSteps(S7, 30, () => { for (let r = 0; r < 2; r++) { S7.nets.forEach((n, k) => { n.epoch(DATA7[k].Xt, DATA7[k].Yt, 32); }); S7.ep++; S7.nets.forEach((n, k) => S7.hist[k].push(n.accuracy(DATA7[k].Xe, DATA7[k].Ye))); } upd7(); if (S7.ep >= 60) return false; }, 30, upd7); upd7();
});
$("b7reset").addEventListener("click", reset7);

/* ================= 2절 둘째 그림: hidden layer 10개를 sigmoid와 ReLU로 학습 (2026-12-24) =================
   Section 2, second figure: train 10 hidden layers with sigmoid and with ReLU (2026-12-24)
   두 원 data 200점, network 2-16×10-1, SGD η 0.1, batch 20, seed 1. 이 browser에서 학습한다
   Two rings, 200 points, network 2-16×10-1, SGD η 0.1, batch 20, seed 1. Trained live in this browser */
const D2b = makeData("circles", 200, makeRng(7), 0.1), EP2b = 60;
const S2b = { nets: null, W0: null, hist: [[], []], ep: 0, timer: 0 };
function reset2b() {
  stopRun(S2b);
  S2b.nets = ["sigmoid", "relu"].map(a => new TinyNet([2, ...Array(10).fill(16), 1], { hidden: a, seed: 1, init: a === "relu" ? "kaiming" : "xavier", opt: { name: "sgd", lr: 0.1 } }));
  S2b.W0 = S2b.nets.map(n => n.W[0].map(r => r.slice()));
  S2b.hist = S2b.nets.map(n => [n.loss(D2b.X, D2b.Y)]); S2b.ep = 0; upd2b();
}
// layer 1 weight가 처음 값에서 바뀐 크기의 평균
// Mean size of the change of the layer-1 weights since the start
const dW2b = k => { const W = S2b.nets[k].W[0], W0 = S2b.W0[k]; let s = 0, n = 0; W.forEach((r, j) => r.forEach((v, i) => { s += Math.abs(v - W0[j][i]); n++; })); return s / n; };
const F2b = fig("cv2b", w => (stacked(w, 200, 3, 16) ? 900 : 300), (ctx, w, h, c) => {
  const P = panels(w, h, 3, 16, 200), col = [c.miss, c.ok], nm = ["sigmoid", "ReLU"];
  {
    const p = P[0], B = { l: p.x + 38, t: p.y + 30, w: p.w - 46, h: p.h - 72 };
    const A = axes(ctx, c, B, [0, EP2b], [0, 1], { xt: [0, 20, 40, 60], yt: [0, 0.25, 0.5, 0.75, 1], xlabel: "epoch" });
    panelTitle(ctx, c, tr("학습 loss (BCE)", "Training loss (BCE)"), B.l, p.y + 14);
    line(ctx, [[B.l, A.Y(Math.LN2)], [B.l + B.w, A.Y(Math.LN2)]], c.muted, 1.2, [5, 4]);
    txtBg(ctx, c, tr("ln 2 ≈ 0.693 (모든 점에 p = 0.5)", "ln 2 ≈ 0.693 (p = 0.5 for every point)"), B.l + B.w - 4, A.Y(Math.LN2) + 17, { color: c.muted, size: 10.5, align: "right" });
    S2b.hist.forEach((H, k) => {
      clipBox(ctx, B); line(ctx, H.map((v, i) => [A.X(i), A.Y(Math.min(v, 1))]), col[k], 2.2); ctx.restore();
      const v = H[H.length - 1], x = A.X(H.length - 1);
      txtBg(ctx, c, `${nm[k]} ${fx(v, 3)}`, Math.min(x + 4, B.l + B.w - 4), A.Y(Math.min(v, 1)) - 7, { color: col[k], size: 11.5, w: "700", align: x + 90 > B.l + B.w ? "right" : "left" });
    });
  }
  [0, 1].forEach(k => {
    const p = P[k + 1], side = Math.min(p.w - 12, p.h - 64), B = { l: p.x + (p.w - side) / 2, t: p.y + 40, w: side, h: side }, xr = [-1.45, 1.45];
    const net = S2b.nets[k], acc = Math.round(net.accuracy(D2b.X, D2b.Y) * 100);
    panelTitle(ctx, c, tr(`${nm[k]} network의 답`, `What the ${nm[k]} network says`), p.x + 4, p.y + 14);
    txt(ctx, `accuracy ${acc}%`, p.x + 4, p.y + 31, { color: col[k], size: 11.5, w: "700" });
    drawField(ctx, c, B, xr, xr, (x, y) => net.probs([x, y]), { cell: 6 });
    const A = { X: v => B.l + (v - xr[0]) / (xr[1] - xr[0]) * B.w, Y: v => B.t + B.h - (v - xr[0]) / (xr[1] - xr[0]) * B.h };
    drawPoints(ctx, c, A, D2b.X, D2b.Y, { r: 2.6 });
    ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.strokeRect(B.l + 0.5, B.t + 0.5, B.w - 1, B.h - 1);
  });
});
function upd2b() {
  paint(F2b);
  const L = S2b.hist.map(H => H[H.length - 1]), acc = S2b.nets.map(n => Math.round(n.accuracy(D2b.X, D2b.Y) * 100)), done = S2b.ep >= EP2b;
  $("r2b").textContent = tr(`epoch ${S2b.ep}/${EP2b} (두 원 data 200점, hidden layer 10개 × neuron 16, SGD η 0.1)\nsigmoid: loss ${fx(L[0], 4)}, accuracy ${acc[0]}%, layer 1 weight가 바뀐 크기 ${S2b.ep ? sci(dW2b(0)) : "0"}\nReLU:    loss ${fx(L[1], 4)}, accuracy ${acc[1]}%, layer 1 weight가 바뀐 크기 ${S2b.ep ? sci(dW2b(1)) : "0"}${done ? "\n→ sigmoid: 입력 쪽 layer가 거의 바뀌지 않아 모든 점에 p ≈ 0.5라고 답한다 (loss ≈ ln 2). ReLU: 두 원을 가른다" : ""}`,
    `epoch ${S2b.ep}/${EP2b} (two rings, 200 points, 10 hidden layers × 16 neurons, SGD η 0.1)\nsigmoid: loss ${fx(L[0], 4)}, accuracy ${acc[0]}%, change in layer-1 weights ${S2b.ep ? sci(dW2b(0)) : "0"}\nReLU:    loss ${fx(L[1], 4)}, accuracy ${acc[1]}%, change in layer-1 weights ${S2b.ep ? sci(dW2b(1)) : "0"}${done ? "\n→ sigmoid: the input-side layers barely change, so it answers p ≈ 0.5 for every point (loss ≈ ln 2). ReLU: separates the two rings" : ""}`);
  $("b2brun").textContent = S2b.timer ? tr("멈춤", "Pause") : tr("둘 다 학습", "Train both");
}
$("b2brun").addEventListener("click", () => {
  if (S2b.timer) { stopRun(S2b); upd2b(); return; }
  if (S2b.ep >= EP2b) reset2b();
  runSteps(S2b, EP2b, () => {
    for (let r = 0; r < 2 && S2b.ep < EP2b; r++) { S2b.nets.forEach((n, k) => { n.epoch(D2b.X, D2b.Y, 20); S2b.hist[k].push(n.loss(D2b.X, D2b.Y)); }); S2b.ep++; }
    upd2b(); if (S2b.ep >= EP2b) return false;
  }, 40, upd2b);
  upd2b();
});
$("b2breset").addEventListener("click", reset2b);

/* ================= 3절 둘째 그림: 같은 틀린 예측을 GD로 고치기, MSE vs cross-entropy (2026-12-24) =================
   Section 3, second figure: fixing the same wrong prediction with GD, MSE vs cross-entropy (2026-12-24)
   sample 하나, 정답 y = 1, p = σ(z). z만 고친다: z ← z − η ∂L/∂z, η = 1. MSE: ∂L/∂z = −2(1 − p)²p, cross-entropy: ∂L/∂z = p − 1
   One sample, answer y = 1, p = σ(z). Only z is updated: z ← z − η ∂L/∂z, η = 1. MSE: ∂L/∂z = −2(1 − p)²p; cross-entropy: ∂L/∂z = p − 1 */
const N3b = 80, sg = z => 1 / (1 + Math.exp(-z));
const S3b = { p0: 0.01, k: 0, timer: 0, T: null };
// 두 loss의 z 경로 (80걸음). gm3, gb3 = 3절 위의 |∂L/∂z|
// z paths for both losses (80 steps). gm3, gb3 = |∂L/∂z| from section 3 above
function traj3b() {
  S3b.T = [gm3, gb3].map(g => { let z = Math.log(S3b.p0 / (1 - S3b.p0)); const out = [z]; for (let i = 0; i < N3b; i++) { z += 1 * g(sg(z)); out.push(z); } return out; });
  S3b.cross = S3b.T.map(T => T.findIndex(z => sg(z) > 0.5));
}
const F3b = fig("cv3b", w => (stacked(w, 260, 2, 28) ? 580 : 300), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 260), col = [c.miss, c.sig], nm = ["MSE", "cross-entropy"], k = S3b.k;
  {
    const p = P[0], B = { l: p.x + 38, t: p.y + 44, w: p.w - 48, h: p.h - 90 }, zr = [-6, 6];
    const A = axes(ctx, c, B, zr, [0, 1], { xt: [-6, -3, 0, 3, 6], yt: [0, 0.5, 1], xlabel: tr("z (sigmoid에 넣는 점수)", "z (score fed to the sigmoid)") });
    panelTitle(ctx, c, tr(`p = σ(z) 위의 두 공 (걸음 ${k})`, `Two balls on p = σ(z) (step ${k})`), B.l, p.y + 14);
    line(ctx, curve(A, sg, zr, 240), c.muted, 2);
    line(ctx, [[B.l, A.Y(0.5)], [B.l + B.w, A.Y(0.5)]], c.line, 1.2, [5, 4]);
    [0, 1].forEach(j => {
      const T = S3b.T[j];
      for (let i = 0; i < k; i += 1) { const z = clamp(T[i], zr[0], zr[1]); dot(ctx, A.X(z), A.Y(sg(T[i])), 1.8, col[j]); }
      const z = T[k];
      if (j === 0) dot(ctx, A.X(clamp(z, zr[0], zr[1])), A.Y(sg(z)), 8, null, col[j]); else dot(ctx, A.X(clamp(z, zr[0], zr[1])), A.Y(sg(z)), 5, col[j], c.bg);
    });
    txt(ctx, "○ MSE", B.l, p.y + 31, { color: col[0], size: 11.5, w: "700" });
    txt(ctx, "● cross-entropy", B.l + 58, p.y + 31, { color: col[1], size: 11.5, w: "700" });
  }
  {
    const p = P[1], B = { l: p.x + 38, t: p.y + 44, w: p.w - 48, h: p.h - 90 };
    const A = axes(ctx, c, B, [0, N3b], [0, 1], { xt: [0, 20, 40, 60, 80], yt: [0, 0.5, 1], xlabel: tr("GD 걸음 (η = 1)", "GD step (η = 1)") });
    const cr = [1, 0].map(j => (S3b.cross[j] >= 0 && S3b.cross[j] <= k ? tr(`${nm[j]} ${S3b.cross[j]}걸음`, `${nm[j]} ${S3b.cross[j]} steps`) : tr(`${nm[j]} 아직`, `${nm[j]} not yet`)));
    txt(ctx, tr(`p > 0.5까지: ${cr.join(", ")}`, `steps to p > 0.5: ${cr.join(", ")}`), B.l, p.y + 31, { color: c.ink, size: 11.5, w: "600" });
    panelTitle(ctx, c, tr("정답에 준 확률 p", "Probability p given to the answer"), B.l, p.y + 14);
    line(ctx, [[B.l, A.Y(0.5)], [B.l + B.w, A.Y(0.5)]], c.line, 1.2, [5, 4]);
    [0, 1].forEach(j => {
      const T = S3b.T[j], m = S3b.cross[j];
      line(ctx, T.slice(0, k + 1).map((z, i) => [A.X(i), A.Y(sg(z))]), col[j], 2.4);
      if (m >= 0 && m <= k) { line(ctx, [[A.X(m), A.Y(sg(T[m]))], [A.X(m), B.t + B.h]], col[j], 1.2, [3, 3]); dot(ctx, A.X(m), A.Y(sg(T[m])), 5, col[j], c.bg); }
    });
  }
});
function upd3b() {
  paint(F3b);
  const k = S3b.k, ps = S3b.T.map(T => sg(T[k])), g = [gm3(ps[0]), gb3(ps[1])], m = S3b.cross;
  const tail = (j, ko) => (m[j] >= 0 && m[j] <= k ? (ko ? `, p > 0.5까지 ${m[j]}걸음` : `, p > 0.5 after ${m[j]} steps`) : "");
  $("r3b").textContent = tr(`걸음 ${k}/${N3b} (η = 1, 처음 p = ${S3b.p0})\nMSE:           p = ${fx(ps[0], 3)}, 이번 힘 |∂L/∂z| = ${fx(g[0], 4)}${tail(0, 1)}\ncross-entropy: p = ${fx(ps[1], 3)}, 이번 힘 |∂L/∂z| = ${fx(g[1], 4)}${tail(1, 1)}${k >= N3b ? (S3b.p0 < 0.05 ? "\n→ 크게 틀린 곳에서 MSE는 힘이 거의 0이라 오래 기어간다" : "\n→ 조금만 틀리면 두 loss가 비슷하게 간다. MSE가 느린 것은 크게 틀렸을 때다") : ""}`,
    `step ${k}/${N3b} (η = 1, starting p = ${S3b.p0})\nMSE:           p = ${fx(ps[0], 3)}, push now |∂L/∂z| = ${fx(g[0], 4)}${tail(0, 0)}\ncross-entropy: p = ${fx(ps[1], 3)}, push now |∂L/∂z| = ${fx(g[1], 4)}${tail(1, 0)}${k >= N3b ? (S3b.p0 < 0.05 ? "\n→ where it is badly wrong, MSE's push is nearly 0, so it crawls for a long time" : "\n→ when only a little wrong, the two losses move alike. MSE is slow only when badly wrong") : ""}`);
  $("b3brun").textContent = S3b.timer ? tr("멈춤", "Pause") : tr("GD 80걸음", "80 GD steps");
}
$("b3brun").addEventListener("click", () => {
  if (S3b.timer) { stopRun(S3b); upd3b(); return; }
  if (S3b.k >= N3b) S3b.k = 0;
  runSteps(S3b, N3b, () => { S3b.k++; upd3b(); if (S3b.k >= N3b) return false; }, 70, upd3b);
  upd3b();
});
$("b3breset").addEventListener("click", () => { stopRun(S3b); S3b.k = 0; upd3b(); });
bindSeg("g3b", v => { stopRun(S3b); S3b.p0 = +v; S3b.k = 0; traj3b(); upd3b(); });

/* ================= 4절 그림: 마지막 layer → logit z → loss 함수 (안에서 sigmoid·softmax) → L (2026-12-24) =================
   Section 4 figure: last layer → logit z → loss function (sigmoid or softmax inside) → L (2026-12-24)
   숫자는 아래 code와 같은 예: K class z = [2, 1, 0] 정답 0, 2 class z = 0.5 정답 1. regression ŷ = 2.5 정답 3, multi-label z = [2, −1, 0.5] 정답 [1, 0, 1]
   The same examples as the code below: K classes z = [2, 1, 0] answer 0; 2 classes z = 0.5 answer 1; regression ŷ = 2.5 answer 3; multi-label z = [2, −1, 0.5] answers [1, 0, 1] */
const T4b = { reg: { z: [2.5], y: [3] }, bin: { z: [0.5], y: [1] }, multi: { z: [2, 1, 0], y: [0] }, ml: { z: [2, -1, 0.5], y: [1, 0, 1] } };
const S4b = { t: "multi", stage: 3, timer: 0 };
function info4b(t) {
  const d = T4b[t], z = d.z, f3 = a => "[" + a.map(v => fx(v, 3)).join(", ") + "]";
  if (t === "reg") return { title: tr("regression (숫자 하나)", "Regression (one number)"), name: "nn.MSELoss()", inside: [tr("① activation 없음", "① no activation"), `② (ŷ − y)² = (${fx(z[0], 1)} − ${d.y[0]})²`], L: (z[0] - d.y[0]) ** 2, pred: tr(`ŷ = z = ${fx(z[0], 1)} 그대로 쓴다`, `ŷ = z = ${fx(z[0], 1)}, used as it is`), ans: tr(`정답 y = ${d.y[0]}`, `answer y = ${d.y[0]}`) };
  if (t === "bin") { const p = sg(z[0]); return { title: tr("2 class", "Two classes"), name: "nn.BCEWithLogitsLoss()", inside: [`① p = σ(z) = ${fx(p, 3)}`, `② −ln p = −ln ${fx(p, 3)}`], L: -Math.log(p), pred: `torch.sigmoid(z) = ${fx(p, 3)} > 0.5 → class 1`, ans: tr("정답 y = 1", "answer y = 1") }; }
  if (t === "multi") { const p = softmaxV(z); return { title: tr("K class (하나만 정답, K = 3)", "K classes (one correct, K = 3)"), name: "nn.CrossEntropyLoss()", inside: [`① softmax(z) = ${f3(p)}`, tr(`② −ln(정답 class의 확률) = −ln ${fx(p[0], 3)}`, `② −ln(probability of the answer) = −ln ${fx(p[0], 3)}`)], L: -Math.log(p[0]), pred: tr(`torch.softmax(z, 1) → 가장 큰 것 = class 0`, `torch.softmax(z, 1) → largest = class 0`), ans: tr("정답 class 0", "answer class 0") }; }
  const p = z.map(sg), l = p.map((v, i) => -Math.log(d.y[i] ? v : 1 - v));
  return { title: tr("label 3개, 각각 예/아니오", "Three labels, each yes/no"), name: "nn.BCEWithLogitsLoss()", inside: [`① σ(z) = ${f3(p)}`, tr(`② label마다 BCE ${f3(l)} → 평균`, `② BCE per label ${f3(l)} → mean`)], L: meanOf(l), pred: `torch.sigmoid(z) > 0.5 → [${p.map(v => (v > 0.5 ? 1 : 0)).join(", ")}]`, ans: tr("정답 [1, 0, 1]", "answers [1, 0, 1]") };
}
const F4b = fig("cv4b", w => (w >= 700 ? 262 : 430), (ctx, w, h, c) => {
  const I = info4b(S4b.t), z = T4b[S4b.t].z, st = S4b.stage, wide = w >= 700, K = z.length;
  panelTitle(ctx, c, tr(`문제: ${I.title}`, `Task: ${I.title}`), 8, 18);
  // 상자 하나: 지난 단계면 진하게, 아직이면 흐리게 / one box: solid once its stage is reached, faint before
  const box = (x, y, bw, bh, on, col, dash) => { ctx.save(); ctx.globalAlpha = on ? 1 : 0.35; if (dash) ctx.setLineDash([5, 3]); rrect(ctx, x, y, bw, bh, 8, c.bg, col, on ? 1.8 : 1.2); ctx.restore(); };
  // 칸에 맞게 글자 크기를 줄인다 / shrink the font until the text fits its box
  const fit = (s, maxW, size) => { let sz = size; while (sz > 8.5 && textW(ctx, s, sz, "400", true) > maxW) sz -= 0.5; return sz; };
  const zs = z.map((v, i) => (K === 1 ? `z = ${fx(v, 2)}` : `z${SUB(i + 1)} = ${fx(v, 2)}`));
  if (wide) {
    const y0 = 34, bh = 126, gap = 30, wl = 116, wz = 120, wo = 104, wls = w - 16 - wl - wz - wo - 3 * gap;
    const xl = 8, xz = xl + wl + gap, xs = xz + wz + gap, xo = xs + wls + gap, my = y0 + bh / 2;
    box(xl, y0, wl, bh, true, c.sig);
    txt(ctx, tr("마지막 layer", "last layer"), xl + wl / 2, y0 + 18, { color: c.ink, size: 12, w: "600", align: "center" });
    z.forEach((_, i) => dot(ctx, xl + wl / 2, y0 + 56 + (i - (K - 1) / 2) * 22, 8, c.sigwash, c.sig));
    txt(ctx, tr(`neuron ${K}개`, `${K} neuron${K > 1 ? "s" : ""}`), xl + wl / 2, y0 + bh - 22, { color: c.muted, size: 11, align: "center" });
    txt(ctx, tr("activation 없음", "no activation"), xl + wl / 2, y0 + bh - 7, { color: c.sig, size: 11, w: "700", align: "center" });
    arrowS(ctx, xl + wl + 4, my, xz - 4, my, st >= 1 ? c.ink : c.line, 1.6, 7);
    box(xz, y0, wz, bh, st >= 1, c.sig);
    txt(ctx, "logit z", xz + wz / 2, y0 + 18, { color: c.ink, size: 12, w: "600", align: "center" });
    zs.forEach((s, i) => txt(ctx, st >= 1 ? s : "…", xz + wz / 2, y0 + 48 + i * 20 + (K === 1 ? 14 : 0), { color: c.ink, size: 12, mono: true, align: "center" }));
    txt(ctx, I.ans, xz + wz / 2, y0 + bh - 10, { color: c.muted, size: 11, align: "center" });
    arrowS(ctx, xz + wz + 4, my, xs - 4, my, st >= 2 ? c.ink : c.line, 1.6, 7);
    box(xs, y0, wls, bh, st >= 2, c.miss, true);
    txt(ctx, I.name, xs + 12, y0 + 20, { color: c.miss, size: 12.5, w: "700", mono: true });
    txt(ctx, tr("loss 함수 안에서 하는 일:", "what happens inside the loss:"), xs + 12, y0 + 42, { color: c.muted, size: 11 });
    I.inside.forEach((s, i) => { ctx.save(); ctx.globalAlpha = st >= 2 ? 1 : 0.3; txt(ctx, s, xs + 12, y0 + 66 + i * 24, { color: c.ink, size: fit(s, wls - 22, 11.5), mono: true }); ctx.restore(); });
    arrowS(ctx, xs + wls + 4, my, xo - 4, my, st >= 3 ? c.ink : c.line, 1.6, 7);
    box(xo, y0, wo, bh, st >= 3, c.ok);
    txt(ctx, "loss L", xo + wo / 2, y0 + 18, { color: c.ink, size: 12, w: "600", align: "center" });
    txt(ctx, st >= 3 ? fx(I.L, 4) : "…", xo + wo / 2, my + 8, { color: c.ok, size: 17, w: "700", mono: true, align: "center" });
    // 예측할 때만 쓰는 길 (loss 밖) / the path used only for predictions (outside the loss)
    const py = y0 + bh + 26, pw = xo + wo - xz;
    arrowS(ctx, xz + wz / 2, y0 + bh + 2, xz + wz / 2, py - 2, st >= 3 ? c.muted : c.line, 1.4, 6);
    ctx.save(); ctx.globalAlpha = st >= 3 ? 1 : 0.35; rrect(ctx, xz, py, pw, 48, 8, c.wash, c.line); ctx.restore();
    txt(ctx, tr("예측할 때만 (학습 loss와 따로):", "Only for predictions (separate from the training loss):"), xz + 12, py + 19, { color: c.muted, size: 11 });
    ctx.save(); ctx.globalAlpha = st >= 3 ? 1 : 0.3; txt(ctx, I.pred, xz + 12, py + 38, { color: c.ink, size: fit(I.pred, pw - 22, 11.5), mono: true }); ctx.restore();
  } else {
    const x0 = 8, bw = w - 16, gap = 22, hs = [52, 56, 82, 44];
    let y = 32; const ys = hs.map(hh => { const v = y; y += hh + gap; return v; });
    box(x0, ys[0], bw, hs[0], true, c.sig);
    txt(ctx, tr("마지막 layer", "last layer"), x0 + 10, ys[0] + 20, { color: c.ink, size: 12, w: "600" });
    txt(ctx, tr(`neuron ${K}개, activation 없음`, `${K} neuron${K > 1 ? "s" : ""}, no activation`), x0 + 10, ys[0] + 39, { color: c.sig, size: 11, w: "700" });
    z.forEach((_, i) => dot(ctx, x0 + bw - 22 - i * 24, ys[0] + hs[0] / 2, 8, c.sigwash, c.sig));
    const down = (k, on) => arrowS(ctx, w / 2, ys[k] + hs[k] + 3, w / 2, ys[k + 1] - 3, on ? c.ink : c.line, 1.6, 7);
    down(0, st >= 1);
    box(x0, ys[1], bw, hs[1], st >= 1, c.sig);
    txt(ctx, "logit z", x0 + 10, ys[1] + 20, { color: c.ink, size: 12, w: "600" });
    txt(ctx, st >= 1 ? zs.join("   ") : "…", x0 + 10, ys[1] + 40, { color: c.ink, size: fit(zs.join("   "), bw - 20, 11.5), mono: true });
    txt(ctx, I.ans, x0 + bw - 10, ys[1] + 20, { color: c.muted, size: 11, align: "right" });
    down(1, st >= 2);
    box(x0, ys[2], bw, hs[2], st >= 2, c.miss, true);
    txt(ctx, I.name, x0 + 10, ys[2] + 20, { color: c.miss, size: 12, w: "700", mono: true });
    I.inside.forEach((s, i) => { ctx.save(); ctx.globalAlpha = st >= 2 ? 1 : 0.3; txt(ctx, s, x0 + 10, ys[2] + 44 + i * 22, { color: c.ink, size: fit(s, bw - 20, 11), mono: true }); ctx.restore(); });
    down(2, st >= 3);
    box(x0, ys[3], bw, hs[3], st >= 3, c.ok);
    txt(ctx, "loss L", x0 + 10, ys[3] + 27, { color: c.ink, size: 12, w: "600" });
    txt(ctx, st >= 3 ? fx(I.L, 4) : "…", x0 + bw - 12, ys[3] + 29, { color: c.ok, size: 16, w: "700", mono: true, align: "right" });
    const py = ys[3] + hs[3] + 16;
    ctx.save(); ctx.globalAlpha = st >= 3 ? 1 : 0.35; rrect(ctx, x0, py, bw, 50, 8, c.wash, c.line); ctx.restore();
    txt(ctx, tr("예측할 때만 (학습 loss와 따로):", "Only for predictions (separate from the loss):"), x0 + 10, py + 19, { color: c.muted, size: 11 });
    ctx.save(); ctx.globalAlpha = st >= 3 ? 1 : 0.3; txt(ctx, I.pred, x0 + 10, py + 39, { color: c.ink, size: fit(I.pred, bw - 20, 11), mono: true }); ctx.restore();
  }
});
function upd4b() {
  paint(F4b);
  const I = info4b(S4b.t), st = S4b.stage;
  const ko = [`마지막 layer가 점수 z를 낸다 (activation 없음).`, `logit z: ${T4b[S4b.t].z.map(v => fx(v, 1)).join(", ")} → loss 함수에 그대로 넣는다.`, `${I.name}이 안에서 ${I.inside.join(", ")}.`, `L = ${fx(I.L, 4)}. 예측할 때는 따로: ${I.pred}`];
  const en = [`The last layer outputs the score z (no activation).`, `logit z: ${T4b[S4b.t].z.map(v => fx(v, 1)).join(", ")} → goes straight into the loss.`, `Inside ${I.name}: ${I.inside.join(", ")}.`, `L = ${fx(I.L, 4)}. For predictions, separately: ${I.pred}`];
  $("r4b").textContent = tr(ko.slice(0, st + 1).join("\n"), en.slice(0, st + 1).join("\n"));
  $("b4bplay").textContent = S4b.timer ? tr("멈춤", "Pause") : tr("forward 보내기", "Send forward");
}
$("b4bplay").addEventListener("click", () => {
  if (S4b.timer) { stopRun(S4b); upd4b(); return; }
  S4b.stage = 0; upd4b();
  runSteps(S4b, 3, () => { S4b.stage++; upd4b(); }, 700, upd4b);
  upd4b();
});
bindSeg("g4b", v => { stopRun(S4b); S4b.t = v; S4b.stage = 3; upd4b(); });

/* ================= 4절 Advanced 그림: |z|가 아주 크면 float32 sigmoid가 0이 된다 (2026-12-24) =================
   Section 4 Advanced figure: for very large |z| the float32 sigmoid becomes 0 (2026-12-24)
   정답 y = 1. BCELoss(sigmoid(z)): σ(z)를 float32로 먼저 계산, 0이면 ln 0 대신 −100으로 자른다 → loss 100. BCEWithLogitsLoss(z) = ln(1 + e⁻ᶻ)를 안정된 꼴로
   Answer y = 1. BCELoss(sigmoid(z)): σ(z) first, in float32; when it is 0, ln 0 is cut at −100 → loss 100. BCEWithLogitsLoss(z) = ln(1 + e⁻ᶻ) in a stable form */
const sig32 = z => Math.fround(1 / (1 + Math.fround(Math.exp(-z))));
const bceRaw = z => { const p = sig32(z); return p > 0 ? Math.min(100, -Math.log(p)) : 100; };
const bceLogit = z => Math.max(-z, 0) + Math.log1p(Math.exp(-Math.abs(z)));
const Z32 = -Math.log(3.4028234663852886e38);   // 이보다 작은 z에서 e⁻ᶻ가 float32 최대를 넘는다 / below this z, e⁻ᶻ exceeds the float32 maximum
const S4c = { z: -120 };
const F4c = fig("cv4c", w => (w >= 560 ? 280 : 320), (ctx, w, h, c) => {
  const B = { l: 46, t: 34, w: w - 60, h: h - 80 }, zr = [-140, 10];
  const A = axes(ctx, c, B, zr, [0, 150], { xt: [-140, -120, -100, -80, -60, -40, -20, 0].filter(v => w >= 560 || v % 40 === 0), yt: [0, 50, 100, 150], xlabel: tr("logit z (정답 y = 1)", "logit z (answer y = 1)") });
  panelTitle(ctx, c, tr("loss: 두 가지로 계산", "Loss computed two ways"), B.l, 16);
  line(ctx, [[A.X(Z32), B.t], [A.X(Z32), B.t + B.h]], c.muted, 1.2, [4, 3]);
  txtBg(ctx, c, tr(`z < ${fx(Z32, 1)}: float32 σ(z) = 0`, `z < ${fx(Z32, 1)}: float32 σ(z) = 0`), A.X(Z32) + 5, B.t + 14, { color: c.muted, size: 10.5, w: "600" });
  clipBox(ctx, B);
  line(ctx, curve(A, bceLogit, zr, 600), c.ok, 2.6);
  line(ctx, curve(A, bceRaw, zr, 1200), c.miss, 2.2, [7, 4]);
  ctx.restore();
  dot(ctx, A.X(S4c.z), A.Y(bceLogit(S4c.z)), 5.5, c.ok, c.bg); dot(ctx, A.X(S4c.z), A.Y(bceRaw(S4c.z)), 5.5, c.miss, c.bg);
  const lx = B.l + B.w - 6, ly = B.t + 34;
  txt(ctx, tr("— BCEWithLogitsLoss(z): 맞는 값", "— BCEWithLogitsLoss(z): right value"), lx, ly, { color: c.ok, size: 11, w: "700", align: "right" });
  txt(ctx, tr("- - BCELoss(torch.sigmoid(z))", "- - BCELoss(torch.sigmoid(z))"), lx, ly + 16, { color: c.miss, size: 11, w: "700", align: "right" });
});
function upd4c() {
  paint(F4c);
  const z = S4c.z, p = sig32(z), r = bceRaw(z), g = bceLogit(z);
  const ez = "e" + SUP(Math.round(-z)), why = p === 0 ? tr(`${ez} ≈ ${sci(Math.exp(-z))} > float32 최대 3.4×10³⁸ → ∞ → 1/(1 + ∞) = 0`, `${ez} ≈ ${sci(Math.exp(-z))} > float32 maximum 3.4×10³⁸ → ∞ → 1/(1 + ∞) = 0`) : "";
  $("r4c").textContent = tr(`z = ${fx(z, 0)}: float32 torch.sigmoid(z) = ${p === 0 ? "0" : sci(p)}${why ? "  (" + why + ")" : ""}\nBCELoss(sigmoid(z)) = ${fx(r, r < 10 ? 4 : 1)}${p === 0 ? "  ← ln 0 대신 −100으로 잘라 낸 값 (틀림)" : ""}\nBCEWithLogitsLoss(z) = ${fx(g, g < 10 ? 4 : 1)}  ← ln(1 + ${ez}), 맞는 값`,
    `z = ${fx(z, 0)}: float32 torch.sigmoid(z) = ${p === 0 ? "0" : sci(p)}${why ? "  (" + why + ")" : ""}\nBCELoss(sigmoid(z)) = ${fx(r, r < 10 ? 4 : 1)}${p === 0 ? "  ← ln 0 cut off at −100 (wrong)" : ""}\nBCEWithLogitsLoss(z) = ${fx(g, g < 10 ? 4 : 1)}  ← ln(1 + ${ez}), the right value`);
}
bindRange("i4cz", "o4cz", v => fx(v, 0), v => { S4c.z = v; upd4c(); });

/* ================= 5절 둘째 그림: z-score (또는 min-max)를 두 단계로 (2026-12-24) =================
   Section 5, second figure: z-score (or min-max) in two steps (2026-12-24)
   아래 등고선 그림과 같은 data X5 (100점, x₂가 x₁보다 5배 크다). 단계 0 원래 → 1 빼기 → 2 나누기. 눈금은 data에 맞춰 같이 줄어든다
   The same data X5 as the contour figure below (100 points, x₂ 5× larger than x₁). Stage 0 original → 1 subtract → 2 divide. The axis zooms with the data */
const ST5 = [0, 1].map(j => { const v = X5.map(r => r[j]); return { mu: meanOf(v), sd: sdOf(v), lo: Math.min(...v), hi: Math.max(...v) }; });
const JIT5 = (() => { const r = makeRng(51); return X5.map(() => r.u() * 2 - 1); })();
const S5b = { mode: "z", stage: 0, from: 0, t: 1, timer: 0 };
function val5b(v, j, s) { const S = ST5[j], z = S5b.mode === "z"; if (s === 0) return v; const a = v - (z ? S.mu : S.lo); return s === 1 ? a : a / (z ? S.sd : S.hi - S.lo); }
const F5b = fig("cv5b", w => (w >= 560 ? 250 : 270), (ctx, w, h, c) => {
  const e = S5b.t < 1 ? 0.5 - 0.5 * Math.cos(Math.PI * S5b.t) : 1, zmode = S5b.mode === "z";
  const V = [0, 1].map(j => X5.map(r => { const a = val5b(r[j], j, S5b.from), b = val5b(r[j], j, S5b.stage); return a + (b - a) * e; }));
  const all = V[0].concat(V[1]), lo0 = Math.min(...all), hi0 = Math.max(...all), pad = (hi0 - lo0) * 0.08 || 0.1, xr = [lo0 - pad, hi0 + pad];
  const wide = w >= 560, lw = wide ? 150 : 40, B = { l: lw, t: wide ? 48 : 66, w: w - lw - 16, h: h - (wide ? 96 : 110) };
  const X = v => B.l + (v - xr[0]) / (xr[1] - xr[0]) * B.w, rows = [B.t + B.h * 0.27, B.t + B.h * 0.77], col = [c.sig, c.miss];
  const stepName = zmode ? [tr("원래 값 x", "original x"), tr("① x − μ (평균 빼기)", "① x − μ (subtract the mean)"), tr("② (x − μ) ÷ σ (z-score)", "② (x − μ) ÷ σ (z-score)")] : [tr("원래 값 x", "original x"), tr("① x − min", "① x − min"), tr("② (x − min) ÷ (max − min)", "② (x − min) ÷ (max − min)")];
  panelTitle(ctx, c, tr(`feature마다 값 100개, 같은 눈금: ${stepName[S5b.t < 1 ? S5b.from : S5b.stage]}`, `100 values per feature, one shared axis: ${stepName[S5b.t < 1 ? S5b.from : S5b.stage]}`), 8, 18);
  ticksR(xr[0], xr[1], w >= 560 ? 8 : 5).forEach(v => { line(ctx, [[X(v), B.t - 6], [X(v), B.t + B.h]], c.line, 1); txt(ctx, fmtNum(v), X(v), B.t + B.h + 15, { color: c.muted, size: 10.5, mono: true, align: "center" }); });
  if (xr[0] < 0 && xr[1] > 0) line(ctx, [[X(0), B.t - 6], [X(0), B.t + B.h]], c.muted, 1.4);
  [0, 1].forEach(j => {
    const y = rows[j], v = V[j], m = meanOf(v), s = sdOf(v), mn = Math.min(...v), mx = Math.max(...v);
    txt(ctx, j ? "x₂" : "x₁", 10, y + 5, { color: col[j], size: 15, w: "700" });
    const stat = zmode ? `μ ${fx(m, 2)}  σ ${fx(s, 2)}` : `${fx(mn, 2)} ~ ${fx(mx, 2)}`;
    if (wide) txt(ctx, stat, 34, y + 4, { color: col[j], size: 11.5, w: "600", mono: true }); else txt(ctx, stat, B.l, y - 30, { color: col[j], size: 11, w: "600", mono: true });
    v.forEach((a, i) => { ctx.globalAlpha = 0.7; dot(ctx, X(a), y + JIT5[i] * 10, 2.6, col[j]); ctx.globalAlpha = 1; });
    if (zmode) {
      line(ctx, [[X(m), y - 18], [X(m), y + 16]], c.ink, 2);
      line(ctx, [[X(m - s), y - 22], [X(m + s), y - 22]], col[j], 1.6, [4, 3]);
      [m - s, m + s].forEach(q => line(ctx, [[X(q), y - 26], [X(q), y - 18]], col[j], 1.6));
    } else {
      line(ctx, [[X(mn), y - 22], [X(mx), y - 22]], col[j], 1.6, [4, 3]);
      [mn, mx].forEach(q => line(ctx, [[X(q), y - 26], [X(q), y - 18]], col[j], 1.6));
    }
  });
  txt(ctx, zmode ? tr("세로선 = 평균 μ, 점선 = μ ± σ", "vertical line = mean μ, dashed = μ ± σ") : tr("점선 = 가장 작은 값 ~ 가장 큰 값", "dashed = smallest to largest value"), w >= 560 ? B.l + B.w : 8, w >= 560 ? 18 : 35, { color: c.muted, size: 10.5, align: w >= 560 ? "right" : "left" });
});
function upd5b() {
  paint(F5b);
  const s = S5b.stage, zmode = S5b.mode === "z", A = ST5[0], Bq = ST5[1];
  const ko = zmode ? [`원래 값: x₁ 평균 ${fx(A.mu)}, standard deviation ${fx(A.sd)} · x₂ 평균 ${fx(Bq.mu)}, standard deviation ${fx(Bq.sd)}\n→ x₂가 x₁보다 약 ${fx(Bq.sd / A.sd, 1)}배 넓게 퍼져 있다`,
    `① x − μ: 두 feature 모두 평균 0. 퍼짐 (standard deviation ${fx(A.sd)}, ${fx(Bq.sd)})은 그대로`,
    `② (x − μ) ÷ σ: 두 feature 모두 평균 0, standard deviation 1 → 크기가 같아졌다 (아래 등고선 그림의 z-score 쪽: 둥근 골짜기)`]
    : [`원래 값: x₁ ${fx(A.lo)} ~ ${fx(A.hi)}, x₂ ${fx(Bq.lo)} ~ ${fx(Bq.hi)}`, `① x − min: 가장 작은 값이 0 (x₁ 0 ~ ${fx(A.hi - A.lo)}, x₂ 0 ~ ${fx(Bq.hi - Bq.lo)})`, `② ÷ (max − min): 두 feature 모두 0 ~ 1`];
  const en = zmode ? [`original: x₁ mean ${fx(A.mu)}, standard deviation ${fx(A.sd)} · x₂ mean ${fx(Bq.mu)}, standard deviation ${fx(Bq.sd)}\n→ x₂ spreads about ${fx(Bq.sd / A.sd, 1)} times wider than x₁`,
    `① x − μ: both features now have mean 0. The spread (standard deviation ${fx(A.sd)}, ${fx(Bq.sd)}) is unchanged`,
    `② (x − μ) ÷ σ: both features have mean 0 and standard deviation 1 → the same size (contour figure below, z-score side: a round valley)`]
    : [`original: x₁ ${fx(A.lo)} to ${fx(A.hi)}, x₂ ${fx(Bq.lo)} to ${fx(Bq.hi)}`, `① x − min: the smallest value becomes 0 (x₁ 0 to ${fx(A.hi - A.lo)}, x₂ 0 to ${fx(Bq.hi - Bq.lo)})`, `② ÷ (max − min): both features now run 0 to 1`];
  $("r5b").textContent = tr(ko[s], en[s]);
  const nextKo = zmode ? ["① 평균 빼기", "② standard deviation으로 나누기", "처음으로"] : ["① min 빼기", "② (max − min)으로 나누기", "처음으로"];
  const nextEn = zmode ? ["① Subtract the mean", "② Divide by the standard deviation", "Back to the start"] : ["① Subtract the min", "② Divide by (max − min)", "Back to the start"];
  $("b5bstep").textContent = tr(nextKo[s], nextEn[s]);
}
function go5b(to) {
  stopRun(S5b);
  S5b.from = S5b.stage; S5b.stage = to; S5b.t = 0;
  if (reduceMotion) { S5b.t = 1; upd5b(); return; }
  // 20칸 × 40 ms = 0.8초 동안 옮긴다 / move over 20 frames × 40 ms = 0.8 s
  runSteps(S5b, 20, () => { S5b.t = Math.min(1, S5b.t + 1 / 20); paint(F5b); if (S5b.t >= 1) return false; }, 40, () => { S5b.t = 1; upd5b(); });
  upd5b();
}
$("b5bstep").addEventListener("click", () => go5b((S5b.stage + 1) % 3));
bindSeg("g5b", v => { stopRun(S5b); S5b.mode = v; S5b.stage = 0; S5b.from = 0; S5b.t = 1; upd5b(); });

// 처음 그리기
// First paint
upd1(); upd2(); upd3(); upd5(); batch6(); upd6(); reset7();
reset2b(); traj3b(); upd3b(); upd4b(); upd4c(); upd5b();
repaintAll();
