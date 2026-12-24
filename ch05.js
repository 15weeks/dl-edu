/* 5장 그림과 조작. 한글판(ch05-overfitting-regularization-KR.html)과 영어판(ch05-overfitting-regularization.html)이 같이 쓴다
   Chapter 5 figures and interactions, shared by the Korean and English pages
   다항식 계산은 tools/ch05_numbers.py와 같다 (같은 숫자가 나온다)
   The polynomial maths matches tools/ch05_numbers.py (same numbers) */
"use strict";

/* ================= 다항식 regression 도구 / Polynomial regression tools ================= */
// data: x는 −1~1 고르게, y = 0.8 sin(πx) + 0.25·noise. 학습 15개(seed 8), 시험 200개(seed 9)
// Data: x uniform in −1..1, y = 0.8 sin(πx) + 0.25·noise. 15 training points (seed 8), 200 test points (seed 9)
const truth = x => 0.8 * Math.sin(Math.PI * x);
function makePoly(seed, n) { const r = makeRng(seed), X = [], Y = []; for (let i = 0; i < n; i++) { const x = r.u() * 2 - 1; X.push(x); Y.push(truth(x) + 0.25 * r.n()); } return { X, Y }; }
const TRN = makePoly(8, 15), TST = makePoly(9, 200);
// Legendre 다항식 P₀..P_d (−1~1에서 숫자가 안정적이다)
// Legendre polynomials P₀..P_d (numerically stable on −1..1)
function leg(x, d) { const P = [1, x]; for (let k = 1; k < d; k++) P.push(((2 * k + 1) * x * P[k] - k * P[k - 1]) / (k + 1)); return P.slice(0, d + 1); }
function solve(A, b) {
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = c + 1; r < n; r++) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) { let s = M[r][n]; for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]; x[r] = s / M[r][r]; }
  return x;
}
// least squares + ridge: (ΦᵀΦ + λI′)c = Φᵀy (상수항 c₀는 벌하지 않는다)
// Least squares + ridge: (ΦᵀΦ + λI′)c = Φᵀy (the constant c₀ is not penalised)
function fitPoly(X, Y, d, lam = 0) {
  const F = X.map(x => leg(x, d)), A = Array.from({ length: d + 1 }, (_, i) => Array.from({ length: d + 1 }, (_, j) => F.reduce((s, r) => s + r[i] * r[j], 0) + (i === j ? (i ? lam : 0) + 1e-10 : 0)));
  return solve(A, Array.from({ length: d + 1 }, (_, i) => F.reduce((s, r, k) => s + r[i] * Y[k], 0)));
}
const evalPoly = (c, x) => leg(x, c.length - 1).reduce((s, v, i) => s + v * c[i], 0);
const msePoly = (c, D) => meanOf(D.X.map((x, i) => (evalPoly(c, x) - D.Y[i]) ** 2));
const lg = v => Math.log10(Math.max(v, 1e-12));
const MSE_TICKS = [[-3, "0.001"], [-2, "0.01"], [-1, "0.1"], [0, "1"], [1, "10"], [2, "100"]];
// 왼쪽 = data와 맞춘 곡선, 오른쪽 = 오차 곡선. 두 그림(1절, 5절)이 같이 쓴다
// Left = data and fitted curve, right = error curves. Shared by the figures in sections 1 and 5
function polyPanel(ctx, c, p, coef, title) {
  const B = { l: p.x + 40, t: p.y + 30, w: p.w - 52, h: p.h - 76 };
  const A = axes(ctx, c, B, [-1.05, 1.05], [-2, 2], { xt: [-1, -0.5, 0, 0.5, 1], yt: [-2, -1, 0, 1, 2], xlabel: "x" });
  panelTitle(ctx, c, title, B.l, p.y + 14);
  clipBox(ctx, B);
  TST.X.forEach((x, i) => { ctx.globalAlpha = 0.35; dot(ctx, A.X(x), A.Y(TST.Y[i]), 2.2, c.miss); ctx.globalAlpha = 1; });
  line(ctx, curve(A, truth, [-1.05, 1.05]), c.muted, 1.4, [6, 4]);
  line(ctx, curve(A, x => clamp(evalPoly(coef, x), -50, 50), [-1.05, 1.05], 400), c.fa, 2.4);
  TRN.X.forEach((x, i) => dot(ctx, A.X(x), A.Y(TRN.Y[i]), 4.5, c.sig, c.bg));
  ctx.restore();
  txtBg(ctx, c, tr("● 학습 15개  · 시험 200개  -- 진짜 함수", "● 15 training  · 200 test  -- true function"), B.l + 6, B.t + 13, { color: c.muted, size: 11 });
}
function errPanel(ctx, c, p, xs, tr_, te_, cur, o) {
  const B = { l: p.x + 48, t: p.y + 30, w: p.w - 60, h: p.h - 76 };
  const A = axes(ctx, c, B, o.xr, [-3.3, 2.3], { xt: o.xt, yt: MSE_TICKS, xlabel: o.xlabel });
  panelTitle(ctx, c, o.title, B.l, p.y + 14);
  clipBox(ctx, B);
  [[tr_, c.sig], [te_, c.miss]].forEach(([v, col]) => { line(ctx, xs.map((x, i) => [A.X(x), A.Y(clamp(lg(v[i]), -3.5, 2.5))]), col, 2); xs.forEach((x, i) => dot(ctx, A.X(x), A.Y(clamp(lg(v[i]), -3.5, 2.5)), 2.6, col)); });
  ctx.restore();
  const x = A.X(xs[cur]); line(ctx, [[x, B.t], [x, B.t + B.h]], c.ink, 1.2, [4, 3]);
  const lab = o.labels || [tr("학습 오차", "training error"), tr("시험 오차", "test error")];
  txtBg(ctx, c, lab[0], B.l + 6, B.t + B.h - 8, { color: c.sig, size: 11.5, w: "700" });
  txtBg(ctx, c, lab[1], B.l + 6, B.t + 14, { color: c.miss, size: 11.5, w: "700" });
  if (te_[cur] > 200) txtBg(ctx, c, "↑ " + sci(te_[cur]), x + 5, B.t + 14, { color: c.miss, size: 11, w: "700", mono: true });
}

/* ================= 1절 / Section 1 ================= */
const DEG = Array.from({ length: 15 }, (_, d) => d), FITS = DEG.map(d => fitPoly(TRN.X, TRN.Y, d));
const TR1 = FITS.map(cf => msePoly(cf, TRN)), TE1 = FITS.map(cf => msePoly(cf, TST));
const S1 = { d: 3 };
const F1 = fig("cv1", w => (stacked(w, 270, 2, 28) ? 580 : 300), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 270);
  polyPanel(ctx, c, P[0], FITS[S1.d], tr(`degree ${S1.d} 다항식`, `Degree-${S1.d} polynomial`));
  errPanel(ctx, c, P[1], DEG, TR1, TE1, S1.d, { xr: [-0.5, 14.5], xt: [0, 2, 4, 6, 8, 10, 12, 14], xlabel: tr("다항식 degree (복잡도)", "polynomial degree (complexity)"), title: tr("degree마다 오차 (log 눈금)", "Error per degree (log scale)") });
});
function upd1() {
  paint(F1);
  const d = S1.d, a = TR1[d], b = TE1[d];
  const st = a > 0.05 ? tr("너무 단순: 학습 오차도 크다 (underfitting)", "too simple: even the training error is large (underfitting)") : b > 1 ? tr("학습 점은 거의 다 지나가지만 그 사이에서 날뛴다 (overfitting)", "passes almost every training point but goes wild in between (overfitting)") : tr("두 오차가 모두 작다: 처음 보는 data에서도 잘 맞힌다", "both errors are small: it generalises well");
  $("r1").textContent = tr(`degree ${d}: parameter ${d + 1}개, 학습 MSE ${fx(a, 4)}, 시험 MSE ${sci(b)}\n→ ${st}`, `degree ${d}: ${d + 1} parameters, training MSE ${fx(a, 4)}, test MSE ${sci(b)}\n→ ${st}`);
}
bindRange("i1d", "o1d", v => String(v), v => { S1.d = v; upd1(); });

/* ================= 2절 / Section 2 ================= */
// 100개를 섞어 train / dev / test로 나눈다
// Shuffle 100 items and split them into train / dev / test
const S2 = { tr: 70, dev: 15, seed: 3 };
const F2 = fig("cv2", w => (w >= 560 ? 230 : 400), (ctx, w, h, c) => {
  const wide = w >= 560, cell = wide ? Math.min(19, (w * 0.45) / 10) : Math.min(22, (w - 40) / 10), te = 100 - S2.tr - S2.dev;
  const order = shuffled(100, makeRng(S2.seed)), role = new Array(100);
  order.forEach((idx, pos) => { role[idx] = pos < S2.tr ? 0 : pos < S2.tr + S2.dev ? 1 : 2; });
  const cols = [c.sig, c.ok, c.miss], x0 = 16, y0 = 30;
  panelTitle(ctx, c, tr("data 100개 (칸 하나 = sample 하나)", "100 samples (one cell = one sample)"), x0, 16);
  for (let i = 0; i < 100; i++) { ctx.fillStyle = cols[role[i]]; ctx.globalAlpha = 0.85; ctx.fillRect(x0 + (i % 10) * cell, y0 + Math.floor(i / 10) * cell, cell - 2, cell - 2); ctx.globalAlpha = 1; }
  const lx = wide ? x0 + 10 * cell + 30 : x0, ly = wide ? y0 + 4 : y0 + 10 * cell + 20;
  const rows = [[0, `train ${S2.tr}%`, tr("weight를 학습한다 (매 epoch)", "learns the weights (every epoch)")], [1, `dev ${S2.dev}%`, tr("설정(learning rate, degree …)을 고른다", "chooses settings (learning rate, degree …)")], [2, `test ${te}%`, tr("마지막에 딱 한 번: 새 data에서의 성적", "once, at the very end: the score on new data")]];
  rows.forEach(([k, a, b], i) => {
    const y = ly + i * 48;
    ctx.fillStyle = cols[k]; ctx.fillRect(lx, y, 16, 16);
    txt(ctx, a, lx + 24, y + 13, { color: c.ink, size: 13, w: "700" });
    txt(ctx, b, lx + 24, y + 31, { color: c.muted, size: 11.5 });
  });
});
function upd2() {
  paint(F2);
  const te = 100 - S2.tr - S2.dev;
  $("r2").textContent = tr(`train ${S2.tr}개 · dev ${S2.dev}개 · test ${te}개 (무작위로 섞은 뒤 나눈다)\n→ test로 설정을 고르면 test도 "본 data"가 된다. 그래서 고르는 일은 dev로만 한다`,
    `train ${S2.tr} · dev ${S2.dev} · test ${te} (shuffled at random, then split)\n→ choosing settings with the test set turns it into "seen data". So choosing is done on dev only`);
}
// train + dev가 95%를 넘어 줄였으면 slider와 글자도 실제로 쓴 값으로 되돌린다
// When train + dev would pass 95% and was cut back, move the slider and its label to the value actually used
function sync2() { [["i2tr", "o2tr", S2.tr], ["i2dev", "o2dev", S2.dev]].forEach(([i, o, v]) => { $(i).value = v; $(o).textContent = v + "%"; }); }
bindRange("i2tr", "o2tr", v => v + "%", v => { S2.tr = Math.min(v, 95 - S2.dev); sync2(); upd2(); });
bindRange("i2dev", "o2dev", v => v + "%", v => { S2.dev = Math.min(v, 95 - S2.tr); sync2(); upd2(); });
$("b2shuffle").addEventListener("click", () => { S2.seed += 1; upd2(); });

/* ================= 3절 / Section 3 ================= */
// k-fold: 학습 15개를 k개 fold로. fold 하나씩 돌아가며 검증, 나머지로 학습. degree마다 검증 오차의 평균
// k-fold: split the 15 training points into k groups. Each group takes a turn as validation while the rest train. Mean validation error per degree
const ORDER3 = shuffled(15, makeRng(5));
function cvErr(d, k) {
  const errs = [];
  for (let f = 0; f < k; f++) {
    const val = ORDER3.filter((_, i) => i % k === f), trn = [...Array(15).keys()].filter(i => !val.includes(i));
    const cf = fitPoly(trn.map(i => TRN.X[i]), trn.map(i => TRN.Y[i]), d);
    errs.push(meanOf(val.map(i => (evalPoly(cf, TRN.X[i]) - TRN.Y[i]) ** 2)));
  }
  return meanOf(errs);
}
const S3 = { k: 5, f: -1, timer: 0, cv: null };
const DEG3 = Array.from({ length: 11 }, (_, d) => d);
function comp3() { S3.cv = DEG3.map(d => cvErr(d, S3.k)); }
const F3 = fig("cv3", w => (stacked(w, 270, 2, 28) ? 640 : 330), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 270), k = S3.k;
  {
    const p = P[0], rowH = Math.min(22, (p.h - 70) / k), cw = Math.min(24, (p.w - 90) / 15), x0 = p.x + 64, y0 = p.y + 34;
    panelTitle(ctx, c, tr(`${k}-fold: 줄 하나 = 한 번의 학습`, `${k}-fold: one row = one training run`), p.x + 8, p.y + 14);
    for (let f = 0; f < k; f++) {
      const y = y0 + f * rowH, on = S3.f === -1 || S3.f === f;
      txt(ctx, tr(`${f + 1}번째`, `run ${f + 1}`), x0 - 8, y + rowH / 2 + 4, { color: on ? c.ink : c.muted, size: 11, align: "right" });
      ORDER3.forEach((idx, pos) => { const val = pos % k === f; ctx.globalAlpha = on ? 0.9 : 0.25; ctx.fillStyle = val ? c.ok : c.sig; ctx.fillRect(x0 + pos * cw, y + 2, cw - 2, rowH - 4); ctx.globalAlpha = 1; });
    }
    const yl = y0 + k * rowH + 18;
    ctx.fillStyle = c.sig; ctx.fillRect(x0, yl - 10, 12, 12); txt(ctx, tr("학습", "train"), x0 + 18, yl, { color: c.ink, size: 11.5 });
    ctx.fillStyle = c.ok; ctx.fillRect(x0 + 80, yl - 10, 12, 12); txt(ctx, tr("검증 (돌아가며)", "validation (takes turns)"), x0 + 98, yl, { color: c.ink, size: 11.5 });
  }
  {
    const best = S3.cv.indexOf(Math.min(...S3.cv)), te = DEG3.map(d => TE1[d]);
    errPanel(ctx, c, P[1], DEG3, S3.cv, te, best, { xr: [-0.5, 10.5], xt: [0, 2, 4, 6, 8, 10], xlabel: tr("다항식 degree", "polynomial degree"), title: tr("k-fold 검증 오차 vs 진짜 시험 오차", "k-fold validation error vs true test error"), labels: [tr("검증 오차 (k-fold 평균)", "validation error (k-fold mean)"), tr("시험 오차 (200개)", "test error (200 points)")] });
  }
});
function upd3() {
  comp3(); paint(F3);
  const best = S3.cv.indexOf(Math.min(...S3.cv)), tbest = DEG3.reduce((b, d) => (TE1[d] < TE1[b] ? d : b), 0);
  $("r3").textContent = tr(`k = ${S3.k}: 검증 오차가 가장 작은 degree = ${best} (검증 MSE ${fx(S3.cv[best], 3)})\n참고: 시험 data 200개로 본 가장 좋은 degree = ${tbest} (시험 MSE ${fx(TE1[tbest], 3)}), 고른 degree의 시험 MSE ≈ ${fx(TE1[best], 3)}\n→ ${TE1[best] <= 1.1 * TE1[tbest] ? "학습 data만으로 고른 degree가 시험에서도 가장 좋은 degree와 거의 같다" : "가장 좋은 degree보다 시험 오차가 크지만, underfitting과 폭발은 피했다"}. ${S3.k === 15 ? "k = 15는 하나씩 빼 보기 (leave-one-out)" : ""}`,
    `k = ${S3.k}: degree with the smallest validation error = ${best} (validation MSE ${fx(S3.cv[best], 3)})\nfor reference: the best degree on the 200 test points = ${tbest} (test MSE ${fx(TE1[tbest], 3)}); test MSE of the chosen degree ≈ ${fx(TE1[best], 3)}\n→ ${TE1[best] <= 1.1 * TE1[tbest] ? "a degree chosen from the training data alone is almost as good on the test data as the best one" : "the test error is above the best degree's, but underfitting and the blow-up are avoided"}. ${S3.k === 15 ? "k = 15 is leave-one-out" : ""}`);
}
bindRange("i3k", "o3k", v => String(v), v => { stopRun(S3); S3.k = v; S3.f = -1; upd3(); });
$("b3play").addEventListener("click", () => { S3.f = 0; paint(F3); runSteps(S3, S3.k, () => { S3.f++; if (S3.f >= S3.k) { S3.f = -1; } paint(F3); }, 700); });

/* ================= 5절 / Section 5 ================= */
// degree 14 + ridge: λ가 크면 coefficient가 작아지고 곡선이 얌전해진다
// Degree 14 + ridge: a larger λ shrinks the coefficients and calms the curve
// 첫 칸 λ = 10⁻¹⁰ = fitPoly의 안정용 값만 (1절의 degree 14와 같은 fit), 그다음 10⁻⁶ … 10
// First stop λ = 10⁻¹⁰ = fitPoly's stabiliser only (the same fit as section 1's degree 14), then 10⁻⁶ … 10
const LAMS = [-10, ...Array.from({ length: 29 }, (_, i) => -6 + i * 0.25)], FIT5 = LAMS.map(l => fitPoly(TRN.X, TRN.Y, 14, l === -10 ? 0 : 10 ** l));
const TR5 = FIT5.map(cf => msePoly(cf, TRN)), TE5 = FIT5.map(cf => msePoly(cf, TST)), IBEST5 = TE5.indexOf(Math.min(...TE5));
// λ 글자: 10의 거듭제곱이면 "=", 반올림한 값이면 "≈"
// λ text: "=" for an exact power of 10, "≈" for a rounded value
const lamS = i => (Number.isInteger(LAMS[i]) ? "λ = " : "λ ≈ ") + sci(10 ** LAMS[i]);
const S5 = { i: 21 };
const F5 = fig("cv5", w => (stacked(w, 270, 2, 28) ? 580 : 300), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 270);
  polyPanel(ctx, c, P[0], FIT5[S5.i], tr(`degree 14, ${lamS(S5.i)}`, `Degree 14, ${lamS(S5.i)}`));
  // 10⁻¹⁰ 칸은 10⁻⁶ 왼쪽 한 칸(x = −7)에 그린다 / the 10⁻¹⁰ stop is drawn one step left of 10⁻⁶ (x = −7)
  errPanel(ctx, c, P[1], LAMS.map(l => Math.max(l, -7)), TR5, TE5, S5.i, { xr: [-7.4, 1.3], xt: [[-7, "10⁻¹⁰"], [-6, "10⁻⁶"], [-4, "10⁻⁴"], [-2, "0.01"], [0, "1"]], xlabel: tr("λ (log 눈금)", "λ (log scale)"), title: tr("λ마다 오차", "Error per λ") });
});
function upd5() {
  paint(F5);
  const i = S5.i, cf = FIT5[i], big = Math.max(...cf.slice(1).map(Math.abs));
  // 시험 MSE < 0.15면 알맞다. 아니면 가장 좋은 λ보다 왼쪽이면 너무 작고, 오른쪽이면 너무 크다
  // Test MSE < 0.15 is about right; otherwise left of the best λ is too small, right of it too large
  const st = TE5[i] < 0.15 ? tr("알맞다: degree 14인데도 얌전하다", "about right: calm even at degree 14") : i < IBEST5 ? tr("λ가 너무 작다: coefficient가 커져 곡선이 날뛴다", "λ too small: big coefficients make the curve go wild") : tr("λ가 너무 크다: 곡선이 납작해져 data를 못 따라간다", "λ too large: the curve flattens and misses the data");
  $("r5").textContent = tr(`${lamS(i)}: 학습 MSE ${fx(TR5[i], 4)}, 시험 MSE ${sci(TE5[i])}, 가장 큰 coefficient |c| ≈ ${sci(big)}\n→ ${st}`,
    `${lamS(i)}: training MSE ${fx(TR5[i], 4)}, test MSE ${sci(TE5[i])}, largest coefficient |c| ≈ ${sci(big)}\n→ ${st}`);
}
bindRange("i5l", "o5l", v => sci(10 ** LAMS[v]), v => { S5.i = v; upd5(); paint(F5b); });

/* ================= 7절 / Section 7 ================= */
// dropout 그림: 학습 step마다 hidden neuron을 무작위로 끈다
// Dropout picture: each training step switches off random hidden neurons
const S7a = { p: 0.5, mask: null, timer: 0, step: 0, rng: makeRng(17) };
function newMask() { S7a.mask = [8, 8].map(n => Array.from({ length: n }, () => S7a.rng.u() >= S7a.p)); S7a.step++; if (S7a.hist) S7a.hist.push(S7a.mask[0][0] ? 1 / (1 - S7a.p) : 0); }
const F7a = fig("cv7a", 230, (ctx, w, h, c) => {
  const B = { l: 60, t: 34, w: w - 120, h: h - 60 };
  panelTitle(ctx, c, tr(`학습 step ${S7a.step}: 꺼진 neuron (회색 ×)은 이번 step에서 없는 셈`, `Training step ${S7a.step}: switched-off neurons (grey ×) do not exist for this step`), 12, 18);
  const on = (l, i) => l === 0 || l === 3 || S7a.mask[l - 1][i];
  const pos = drawNet(ctx, c, [2, 8, 8, 1], B, { r: 9, showVals: false, hl: (l, j, i) => (on(l, j) && on(l - 1, i) ? null : false), nodeOn: on });
  pos.forEach((col, l) => col.forEach(([x, y], i) => { if (!on(l, i)) { line(ctx, [[x - 6, y - 6], [x + 6, y + 6]], c.muted, 2); line(ctx, [[x - 6, y + 6], [x + 6, y - 6]], c.muted, 2); } }));
});
$("b7a").addEventListener("click", () => runSteps(S7a, 12, () => { newMask(); paint(F7a); upd7a(); }, 500));
bindRange("i7p", "o7p", v => fx(v, 1), v => { S7a.p = v; S7a.hist = []; S7a.step = 0; newMask(); paint(F7a); upd7a(); S7.p = v; reset7(); });
// 같은 network 둘을 나란히 학습: 왼쪽 dropout 없음, 오른쪽 dropout p
// Train two identical networks side by side: left without dropout, right with dropout p
const TR7 = makeData("moons", 60, makeRng(31), 0.25), TE7 = makeData("moons", 400, makeRng(32), 0.25);
const S7 = { p: 0.5, nets: null, ep: 0, timer: 0 };
function reset7() {
  stopRun(S7);
  S7.nets = [0, S7.p].map(p => new TinyNet([2, 24, 24, 1], { hidden: "relu", seed: 1, opt: { name: "adam", lr: 0.01, drop: p } }));
  S7.ep = 0; upd7();
}
const F7b = fig("cv7b", w => (stacked(w, 240, 2, 24) ? 600 : 310), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 24, 240), R = [-2.1, 2.1];
  S7.nets.forEach((net, k) => {
    const p = P[k], side = Math.min(p.w - 30, p.h - 50), B = { l: p.x + 24, t: p.y + 30, w: side, h: side };
    drawField(ctx, c, B, R, R, (x, y) => net.probs([x, y]), { alpha: 0.4 });
    const A = axes(ctx, c, B, R, R, { xt: [], yt: [], grid: false });
    clipBox(ctx, B);
    ctx.globalAlpha = 0.28; drawPoints(ctx, c, A, TE7.X, TE7.Y, { r: 2 }); ctx.globalAlpha = 1;
    drawPoints(ctx, c, A, TR7.X, TR7.Y, { r: 3.6 });
    ctx.restore();
    panelTitle(ctx, c, k ? tr(`dropout p = ${fx(S7.p, 1)}`, `dropout p = ${fx(S7.p, 1)}`) : tr("dropout 없음", "no dropout"), B.l, p.y + 16);
    txtBg(ctx, c, tr(`학습 ${Math.round(net.accuracy(TR7.X, TR7.Y) * 100)}% · 시험 ${Math.round(net.accuracy(TE7.X, TE7.Y) * 100)}%`, `train ${Math.round(net.accuracy(TR7.X, TR7.Y) * 100)}% · test ${Math.round(net.accuracy(TE7.X, TE7.Y) * 100)}%`), B.l + 6, B.t + B.h - 8, { color: c.ink, size: 12, w: "700" });
  });
});
function upd7() {
  paint(F7b);
  const a = S7.nets.map(n => [n.accuracy(TR7.X, TR7.Y), n.accuracy(TE7.X, TE7.Y)]);
  $("r7").textContent = tr(`epoch ${S7.ep}  (network 2-24-24-1, Adam, 학습 60개 · 시험 400개)\ndropout 없음: 학습 ${Math.round(a[0][0] * 100)}%, 시험 ${Math.round(a[0][1] * 100)}%, 차이 ${Math.round((a[0][0] - a[0][1]) * 100)}%p\ndropout ${fx(S7.p, 1)}: 학습 ${Math.round(a[1][0] * 100)}%, 시험 ${Math.round(a[1][1] * 100)}%, 차이 ${Math.round((a[1][0] - a[1][1]) * 100)}%p`,
    `epoch ${S7.ep}  (network 2-24-24-1, Adam, 60 training · 400 test points)\nno dropout: train ${Math.round(a[0][0] * 100)}%, test ${Math.round(a[0][1] * 100)}%, gap ${Math.round((a[0][0] - a[0][1]) * 100)} points\ndropout ${fx(S7.p, 1)}: train ${Math.round(a[1][0] * 100)}%, test ${Math.round(a[1][1] * 100)}%, gap ${Math.round((a[1][0] - a[1][1]) * 100)} points`);
  $("b7run").textContent = S7.timer ? tr("멈춤", "Pause") : tr("둘 다 학습", "Train both");
}
$("b7run").addEventListener("click", () => {
  if (S7.timer) { stopRun(S7); upd7(); return; }
  runSteps(S7, 50, () => { for (let i = 0; i < 10; i++) S7.nets.forEach(n => n.step(TR7.X, TR7.Y)); S7.ep += 10; upd7(); if (S7.ep >= 500) return false; }, 40, upd7); upd7();
});
$("b7reset").addEventListener("click", reset7);

/* ================= 8절 / Section 8 ================= */
// L1과 L2: loss L(w) = ½(w − w*)ᵀA(w − w*)에 벌을 더한 해. L1은 모서리에서 만나 w₂ = 0을 만든다
// L1 and L2: the minimiser of L(w) = ½(w − w*)ᵀA(w − w*) plus a penalty. L1 meets at a corner and makes w₂ = 0
const A8 = [[1, 0.4], [0.4, 0.5]], WS = [2, 0.6];
const loss8 = (x, y) => { const d = [x - WS[0], y - WS[1]]; return 0.5 * (d[0] * (A8[0][0] * d[0] + A8[0][1] * d[1]) + d[1] * (A8[1][0] * d[0] + A8[1][1] * d[1])); };
function l2sol(lam) { const M = [[A8[0][0] + lam, A8[0][1]], [A8[1][0], A8[1][1] + lam]], r = matVec(A8, WS); return solve(M, r); }
function l1sol(lam) {
  let w = WS.slice(); const t = 1 / 1.22;
  for (let k = 0; k < 3000; k++) { const g = matVec(A8, [w[0] - WS[0], w[1] - WS[1]]); w = w.map((v, i) => { const u = v - t * g[i]; return Math.sign(u) * Math.max(Math.abs(u) - t * lam, 0); }); }
  return w;
}
const LAM8 = Array.from({ length: 61 }, (_, i) => i * 0.025), P2 = LAM8.map(l2sol), P1 = LAM8.map(l1sol);
const S8 = { lam: 0.5 };
const F8 = fig("cv8", w => (stacked(w, 260, 2, 24) ? 620 : 320), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 24, 260), R = [-0.6, 2.6], w1 = l1sol(S8.lam), w2 = l2sol(S8.lam);
  [[tr("L2 (ridge): 원", "L2 (ridge): circle"), w2, P2, "l2"], [tr("L1 (lasso): 마름모", "L1 (lasso): diamond"), w1, P1, "l1"]].forEach(([name, sol, path, kind], k) => {
    const p = P[k], side = Math.min(p.w - 40, p.h - 56), B = { l: p.x + 34, t: p.y + 28, w: side, h: side };
    contour(ctx, c, B, loss8, R, R, "l1l2");
    const A = axes(ctx, c, B, R, R, { xt: [0, 1, 2], yt: [0, 1, 2], grid: false });
    panelTitle(ctx, c, name, B.l, p.y + 16);
    line(ctx, [[A.X(0), B.t], [A.X(0), B.t + B.h]], c.muted, 1); line(ctx, [[B.l, A.Y(0)], [B.l + B.w, A.Y(0)]], c.muted, 1);
    // 해의 크기와 같은 원·마름모
    // Circle or diamond with the same size as the solution
    clipBox(ctx, B); ctx.save(); ctx.beginPath();
    if (kind === "l2") { const r = Math.hypot(...sol); ctx.ellipse(A.X(0), A.Y(0), A.X(r) - A.X(0), A.X(r) - A.X(0), 0, 0, 2 * Math.PI); }
    else { const r = Math.abs(sol[0]) + Math.abs(sol[1]); ctx.moveTo(A.X(r), A.Y(0)); ctx.lineTo(A.X(0), A.Y(r)); ctx.lineTo(A.X(-r), A.Y(0)); ctx.lineTo(A.X(0), A.Y(-r)); ctx.closePath(); }
    ctx.fillStyle = c.okwash; ctx.globalAlpha = 0.55; ctx.fill(); ctx.globalAlpha = 1; ctx.strokeStyle = c.ok; ctx.lineWidth = 2; ctx.stroke(); ctx.restore(); ctx.restore();
    line(ctx, path.map(v => [A.X(v[0]), A.Y(v[1])]), c.miss, 1.6, [4, 3]);
    dot(ctx, A.X(WS[0]), A.Y(WS[1]), 5, c.ink);
    txtBg(ctx, c, "w*", A.X(WS[0]) + 8, A.Y(WS[1]) - 6, { color: c.ink, size: 11.5, w: "700" });
    dot(ctx, A.X(sol[0]), A.Y(sol[1]), 6.5, c.miss, c.bg);
    txt(ctx, "w₁", B.l + B.w - 4, A.Y(0) - 6, { color: c.muted, size: 11, align: "right" }); txt(ctx, "w₂", A.X(0) + 6, B.t + 12, { color: c.muted, size: 11 });
  });
});
function upd8() {
  paint(F8);
  const a = l2sol(S8.lam), b = l1sol(S8.lam);
  $("r8").textContent = tr(`λ = ${fx(S8.lam)}:  L2 해 w ≈ (${fx(a[0], 3)}, ${fx(a[1], 3)})   L1 해 w ≈ (${fx(b[0], 3)}, ${fx(b[1], 3)})\n→ ${Math.abs(b[1]) < 1e-9 ? "L1: w₂가 정확히 0. 마름모의 모서리(축 위)에서 등고선과 만났다" : "L1: 아직 w₂ ≠ 0. λ ≥ 0.34이면 w₂ = 0이 된다"}. L2는 둘 다 줄지만 0이 되지는 않는다`,
    `λ = ${fx(S8.lam)}:  L2 solution w ≈ (${fx(a[0], 3)}, ${fx(a[1], 3)})   L1 solution w ≈ (${fx(b[0], 3)}, ${fx(b[1], 3)})\n→ ${Math.abs(b[1]) < 1e-9 ? "L1: w₂ is exactly 0. The contours met the diamond at a corner (on an axis)" : "L1: w₂ ≠ 0 so far. From λ ≥ 0.34 on, w₂ = 0"}. L2 shrinks both but never makes them 0`);
}
bindRange("i8l", "o8l", v => fx(v), v => { S8.lam = v; upd8(); });

/* ================= 1절 한눈에: 세 model에 처음 보는 점을 넣는다 (2026-12-24) =================
   Section 1 at a glance: drop unseen points onto three models (2026-12-24) */
const DEG1B = [1, 3, 14], S1b = { n: 0, timer: 0 };
const te1b = (d, n) => meanOf(TST.X.slice(0, n).map((x, i) => (evalPoly(FITS[d], x) - TST.Y[i]) ** 2));
const F1b = fig("cv1b", w => (stacked(w, 200, 3, 16) ? 930 : 310), (ctx, w, h, c) => {
  const P = panels(w, h, 3, 16, 200);
  DEG1B.forEach((d, k) => {
    const p = P[k], B = { l: p.x + 30, t: p.y + 62, w: p.w - 38, h: p.h - 86 };
    const A = axes(ctx, c, B, [-1.05, 1.05], [-2, 2], { xt: [-1, 0, 1], yt: [-2, 0, 2], xlabel: "x" });
    const name = [tr("너무 단순", "too simple"), tr("알맞다", "about right"), tr("너무 복잡", "too complex")][k];
    panelTitle(ctx, c, `degree ${d} · ${name}`, p.x + 4, p.y + 14);
    txt(ctx, tr(`학습 점 15개 MSE ${fx(TR1[d], 3)}`, `15 training points: MSE ${fx(TR1[d], 3)}`), p.x + 4, p.y + 32, { color: c.sig, size: 11.5, w: "600" });
    txt(ctx, S1b.n ? tr(`새 점 ${S1b.n}개 MSE ${sci(te1b(d, S1b.n))}`, `${S1b.n} new points: MSE ${sci(te1b(d, S1b.n))}`) : tr("새 점: 아직 없음", "new points: none yet"), p.x + 4, p.y + 49, { color: c.miss, size: 11.5, w: "600" });
    clipBox(ctx, B);
    line(ctx, curve(A, truth, [-1.05, 1.05]), c.muted, 1.2, [6, 4]);
    line(ctx, curve(A, x => clamp(evalPoly(FITS[d], x), -50, 50), [-1.05, 1.05], 400), c.fa, 2.2);
    // 새 점과 그 오차 (곡선까지의 세로 선). 읽기 쉽게 40개까지만 그린다
    // New points and their errors (vertical line to the curve); at most 40 drawn so the plot stays readable
    for (let i = 0; i < Math.min(S1b.n, 40); i++) {
      const x = TST.X[i], y = TST.Y[i], yh = clamp(evalPoly(FITS[d], x), -50, 50);
      line(ctx, [[A.X(x), A.Y(y)], [A.X(x), A.Y(yh)]], c.miss, 1.3);
      dot(ctx, A.X(x), A.Y(y), 3, c.miss);
    }
    TRN.X.forEach((x, i) => dot(ctx, A.X(x), A.Y(TRN.Y[i]), 3.8, c.sig, c.bg));
    ctx.restore();
  });
});
function upd1b() {
  paint(F1b);
  const n = S1b.n;
  $("r1b").textContent = n ? tr(`처음 보는 점 ${n}개${n > 40 ? " (그림에는 40개만)" : ""}: degree 1 MSE ${sci(te1b(1, n))}, degree 3 MSE ${sci(te1b(3, n))}, degree 14 MSE ${sci(te1b(14, n))}\n→ 학습 오차가 가장 작은 degree 14 (${fx(TR1[14], 3)})가 새 점에서는 가장 크게 틀린다`,
    `${n} unseen points${n > 40 ? " (only 40 drawn)" : ""}: degree 1 MSE ${sci(te1b(1, n))}, degree 3 MSE ${sci(te1b(3, n))}, degree 14 MSE ${sci(te1b(14, n))}\n→ degree 14, with the smallest training error (${fx(TR1[14], 3)}), is the most wrong on new points`)
    : tr("학습 점(파랑)만 있다. 학습 오차로는 degree 14가 가장 좋아 보인다.", "Only the training points (blue) so far. By training error, degree 14 looks best.");
  $("b1b").textContent = S1b.timer ? tr("멈춤", "Pause") : tr("새 점 넣기", "Add new points");
}
$("b1b").addEventListener("click", () => {
  if (S1b.timer) { stopRun(S1b); upd1b(); return; }
  if (S1b.n >= 40) S1b.n = 0;
  runSteps(S1b, 40, () => { S1b.n++; upd1b(); if (S1b.n >= 40) return false; }, 160, upd1b); upd1b();
});
$("b1ball").addEventListener("click", () => { stopRun(S1b); S1b.n = 200; upd1b(); });
$("b1breset").addEventListener("click", () => { stopRun(S1b); S1b.n = 0; upd1b(); });

/* ================= 2절 둘째 그림: test로 1등을 고르면 점수가 부풀려진다 (2026-12-24) =================
   Section 2, second figure: picking the winner with test inflates its score (2026-12-24)
   실력이 모두 70%인 model 20개를 test 50문제로 잰다 (문제마다 확률 0.7로 맞힘). 1등을 새 문제 1000개로 다시 잰다
   20 models, all with true skill 70%, are scored on 50 test questions (each answered right with probability 0.7); the winner is re-measured on 1000 new questions */
const S2b = { seed: 55, stage: 0 };
function sim2b() {
  const r = makeRng(S2b.seed), score = n => { let k = 0; for (let i = 0; i < n; i++) if (r.u() < 0.7) k++; return k / n; };
  const acc = Array.from({ length: 20 }, () => score(50));
  const best = acc.indexOf(Math.max(...acc));
  return { acc, best, fresh: score(1000) };
}
let R2b = sim2b();
const F2b = fig("cv2b", w => (w >= 560 ? 280 : 320), (ctx, w, h, c) => {
  const B = { l: 52, t: 34, w: w - 70, h: h - 74 };
  const A = axes(ctx, c, B, [0, 21], [0.4, 1.0], { xt: [[1, "1"], [5, "5"], [10, "10"], [15, "15"], [20, "20"]], yt: [[0.4, "40%"], [0.6, "60%"], [0.8, "80%"], [1.0, "100%"]], xlabel: tr("model 번호", "model number") });
  panelTitle(ctx, c, tr("test 50문제로 잰 점수 (막대)", "Scores on 50 test questions (bars)"), B.l, 18);
  const bw = Math.max(4, (A.X(1) - A.X(0)) * 0.7);
  R2b.acc.forEach((a, i) => {
    const x = A.X(i + 1), win = S2b.stage >= 1 && i === R2b.best;
    ctx.fillStyle = win ? c.miss : c.sig; ctx.globalAlpha = win ? 1 : 0.55;
    ctx.fillRect(x - bw / 2, A.Y(a), bw, A.Y(0.4) - A.Y(a)); ctx.globalAlpha = 1;
  });
  line(ctx, [[B.l, A.Y(0.7)], [B.l + B.w, A.Y(0.7)]], c.ink, 1.4, [6, 4]);
  // 점선의 뜻은 그림 위쪽 빈 곳에 견본과 함께 / the dashed line's meaning goes in the empty top area with a sample
  line(ctx, [[B.l + 8, A.Y(0.965)], [B.l + 36, A.Y(0.965)]], c.ink, 1.4, [6, 4]);
  txt(ctx, tr("실제 실력 70% (20개 모두 같다)", "true skill 70% (the same for all 20)"), B.l + 42, A.Y(0.965) + 4, { color: c.ink, size: 11.5, w: "600" });
  if (S2b.stage >= 1) {
    const x = A.X(R2b.best + 1), a = R2b.acc[R2b.best];
    txtBg(ctx, c, tr(`1등 ${Math.round(a * 100)}%`, `winner ${Math.round(a * 100)}%`), clamp(x - 30, B.l, B.l + B.w - 80), A.Y(a) - 8, { color: c.miss, size: 12, w: "700" });
  }
  if (S2b.stage >= 2) {
    const x = A.X(R2b.best + 1), y = A.Y(R2b.fresh);
    line(ctx, [[x, A.Y(R2b.acc[R2b.best]) + 4], [x, y - 7]], c.miss, 1.6, [3, 3]);
    dot(ctx, x, y, 6, c.bg, c.miss);
    txtBg(ctx, c, tr(`새 data 1000문제: ${fx(R2b.fresh * 100, 1)}%`, `1000 new questions: ${fx(R2b.fresh * 100, 1)}%`), clamp(x + 10, B.l, B.l + B.w - 170), y + 22, { color: c.miss, size: 12, w: "700" });
  }
});
function upd2b() {
  paint(F2b);
  const lo = Math.min(...R2b.acc), hi = Math.max(...R2b.acc);
  const s0 = tr(`test 50문제로 잰 점수: 가장 낮은 것 ${Math.round(lo * 100)}% ~ 가장 높은 것 ${Math.round(hi * 100)}%. 실력은 모두 70%인데 운으로 흩어진다.`, `Scores on 50 test questions: lowest ${Math.round(lo * 100)}%, highest ${Math.round(hi * 100)}%. All have skill 70%; luck spreads them out.`);
  const s1 = S2b.stage >= 1 ? tr(`\n1등 = model ${R2b.best + 1} (${Math.round(hi * 100)}%).`, `\nWinner = model ${R2b.best + 1} (${Math.round(hi * 100)}%).`) : "";
  const s2 = S2b.stage >= 2 ? tr(` 새 data 1000문제로 다시 재면 ${fx(R2b.fresh * 100, 1)}%.\n→ test로 고른 1등의 점수에는 운이 보태져 있다. 그래서 고르기는 dev로 한다.`, ` Re-measured on 1000 new questions: ${fx(R2b.fresh * 100, 1)}%.\n→ The test score of a winner picked with test includes luck. So choosing is done with dev.`) : "";
  $("r2b").textContent = s0 + s1 + s2;
  $("b2b").textContent = S2b.stage === 0 ? tr("1등 고르기", "Pick the winner") : S2b.stage === 1 ? tr("새 data로 다시 재기", "Re-measure on new data") : tr("처음 그림으로", "Back to the start");
}
$("b2b").addEventListener("click", () => { S2b.stage = (S2b.stage + 1) % 3; upd2b(); });
$("b2bnew").addEventListener("click", () => { S2b.seed += 1; S2b.stage = 0; R2b = sim2b(); upd2b(); });

/* ================= 4절: random_split과 DataLoader (2026-12-24) =================
   Section 4: random_split and DataLoader (2026-12-24)
   100개를 섞어 70/15/15로 나누고, train 70개를 epoch마다 다시 섞어 16개씩 batch로 꺼낸다. 칸은 epoch 사이에 미끄러져 옮겨 간다
   Shuffle 100 items into 70/15/15, then reshuffle the 70 training items each epoch and hand them out 16 at a time; cells slide between epochs */
const SPLIT4 = shuffled(100, makeRng(4)), TRAIN4 = SPLIT4.slice(0, 70).sort((a, b) => a - b);
const S4 = { ep: 1, order: shuffled(70, makeRng(401)), prev: null, t: 1, raf: 0 };
function slot4(order) { const pos = new Array(70); order.forEach((k, j) => { pos[k] = [Math.floor(j / 16), j % 16]; }); return pos; }
const F4 = fig("cv4", w => (w >= 640 ? 270 : Math.round(296 + 5 * (Math.min(30, (w - 76) / 16) + 12))), (ctx, w, h, c) => {
  const wide = w >= 640, role = new Array(100);
  SPLIT4.forEach((idx, pos) => { role[idx] = pos < 70 ? 0 : pos < 85 ? 1 : 2; });
  const cols = [c.sig, c.ok, c.miss];
  // 왼쪽 (또는 위): Dataset 100 → random_split / left (or top): Dataset 100 → random_split
  const g = wide ? Math.min(17, (w * 0.28) / 10) : Math.min(17, (w - 40) / 10), gx = 12, gy = 40;
  panelTitle(ctx, c, tr("① Dataset 100 → random_split", "① Dataset 100 → random_split"), gx, 18);
  for (let i = 0; i < 100; i++) { ctx.fillStyle = cols[role[i]]; ctx.globalAlpha = 0.8; ctx.fillRect(gx + (i % 10) * g, gy + Math.floor(i / 10) * g, g - 2, g - 2); ctx.globalAlpha = 1; }
  const ly = gy + 10 * g + 16;
  [[0, "train 70"], [1, "dev 15"], [2, "test 15"]].forEach(([k, s], i) => { ctx.fillStyle = cols[k]; ctx.fillRect(gx + i * 70, ly - 10, 11, 11); txt(ctx, s, gx + i * 70 + 15, ly, { color: c.ink, size: 11.5 }); });
  // 오른쪽 (또는 아래): DataLoader의 batch / right (or bottom): the DataLoader's batches
  const bx = wide ? gx + 10 * g + 56 : 12, by = wide ? 40 : ly + 44, cw = Math.min(30, (w - bx - 64) / 16), rh = cw + 12;
  if (wide) arrowS(ctx, gx + 10 * g + 10, gy + 5 * g, bx - 10, gy + 5 * g, c.muted, 1.6, 6);
  panelTitle(ctx, c, tr(`② DataLoader(train, batch_size=16, shuffle=True) · epoch ${S4.ep}`, `② DataLoader(train, batch_size=16, shuffle=True) · epoch ${S4.ep}`), bx, by - 22);
  const now = slot4(S4.order), was = S4.prev ? slot4(S4.prev) : now, t = S4.t, e = t < 1 ? 0.5 - 0.5 * Math.cos(Math.PI * t) : 1;
  for (let b = 0; b < 5; b++) {
    txt(ctx, `batch ${b + 1}`, bx + 56, by + b * rh + cw * 0.68, { color: c.muted, size: 11, align: "right" });
    txt(ctx, tr(b < 4 ? "16개" : "6개", b < 4 ? "16" : "6"), bx + 60 + (b < 4 ? 16 : 6) * cw + 6, by + b * rh + cw * 0.68, { color: c.muted, size: 11 });
  }
  for (let k = 0; k < 70; k++) {
    const [r0, c0] = was[k], [r1, c1] = now[k];
    const x = bx + 60 + (c0 + (c1 - c0) * e) * cw, y = by + (r0 + (r1 - r0) * e) * rh;
    ctx.fillStyle = c.sigwash; ctx.fillRect(x, y, cw - 2, cw - 2); ctx.strokeStyle = c.sig; ctx.lineWidth = 1; ctx.strokeRect(x + 0.5, y + 0.5, cw - 3, cw - 3);
    txt(ctx, String(k + 1), x + (cw - 2) / 2, y + cw * 0.64, { color: c.ink, size: Math.min(11, cw * 0.42), align: "center", mono: true });
  }
});
function upd4() {
  paint(F4);
  const firsts = [0, 1, 2, 3, 4].map(b => S4.order.slice(b * 16, b * 16 + 3).map(k => k + 1).join(", ") + " …");
  $("r4").textContent = tr(`epoch ${S4.ep}: batch 1 = [${firsts[0]}], batch 2 = [${firsts[1]}] (칸 숫자 = train sample 번호 1~70)\n70 = 16 × 4 + 6 → batch 5개, 마지막 batch는 6개. epoch마다 섞는 순서만 바뀐다.`,
    `epoch ${S4.ep}: batch 1 = [${firsts[0]}], batch 2 = [${firsts[1]}] (cell number = training sample 1–70)\n70 = 16 × 4 + 6 → 5 batches, the last one holds 6. Only the shuffled order changes from epoch to epoch.`);
}
$("b4epoch").addEventListener("click", () => {
  cancelAnimationFrame(S4.raf);
  S4.prev = S4.order; S4.order = shuffled(70, makeRng(401 + S4.ep * 13)); S4.ep++; S4.t = 0;
  if (reduceMotion) { S4.t = 1; upd4(); return; }
  const t0 = performance.now();
  const tick = now => { S4.t = Math.min(1, (now - t0) / 700); paint(F4); if (S4.t < 1) S4.raf = requestAnimationFrame(tick); else upd4(); };
  S4.raf = requestAnimationFrame(tick); upd4();
});

/* ================= 5절 둘째 그림: coefficient 크기와 J 안의 몫 (2026-12-24) =================
   Section 5, second figure: coefficient sizes and the shares inside J (2026-12-24)
   fitPoly가 줄이는 값 = Σ(ŷ − y)² (학습 15개) + λ Σ_{k≥1} c_k² (상수항 c₀는 벌하지 않는다)
   What fitPoly minimises = Σ(ŷ − y)² (15 training points) + λ Σ_{k≥1} c_k² (the constant c₀ is not penalised) */
const F5b = fig("cv5b", w => (stacked(w, 270, 2, 28) ? 500 : 250), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 270), i = S5.i, cf = FIT5[i], lam = LAMS[i] === -10 ? 1e-10 : 10 ** LAMS[i];
  {
    const p = P[0], B = { l: p.x + 48, t: p.y + 30, w: p.w - 58, h: p.h - 70 };
    const A = axes(ctx, c, B, [0.3, 14.7], [-4, 4], { xt: [[1, "1"], [4, "4"], [7, "7"], [10, "10"], [14, "14"]], yt: [[-4, "10⁻⁴"], [-2, "0.01"], [0, "1"], [2, "100"], [4, "10⁴"]], xlabel: tr("coefficient 번호 k", "coefficient number k") });
    panelTitle(ctx, c, tr("coefficient 크기 |cₖ| (log 눈금)", "Coefficient size |cₖ| (log scale)"), B.l, p.y + 14);
    const bw = (A.X(1) - A.X(0)) * 0.62;
    for (let k = 1; k <= 14; k++) {
      const v = clamp(Math.log10(Math.max(Math.abs(cf[k]), 1e-6)), -4, 4);
      ctx.fillStyle = c.fa; ctx.globalAlpha = 0.75; ctx.fillRect(A.X(k) - bw / 2, A.Y(v), bw, A.Y(-4) - A.Y(v)); ctx.globalAlpha = 1;
    }
  }
  {
    const p = P[1], data = TRN.X.reduce((s, x, k) => s + (evalPoly(cf, x) - TRN.Y[k]) ** 2, 0), pen = lam * cf.slice(1).reduce((s, v) => s + v * v, 0), J = data + pen;
    const bx = p.x + 12, bw = p.w - 24, by = p.y + 70, bh = 34;
    panelTitle(ctx, c, tr("저울: J = data 항 + λ × penalty 항", "The balance: J = data term + λ × penalty term"), bx, p.y + 14);
    txt(ctx, `J ≈ ${sci(J)}`, bx, p.y + 40, { color: c.ink, size: 12, w: "700", mono: true });
    const f = J > 0 ? data / J : 1;
    rrect(ctx, bx, by, bw, bh, 6, c.wash, c.line);
    ctx.fillStyle = c.sig; ctx.globalAlpha = 0.8; ctx.fillRect(bx, by, bw * f, bh); ctx.fillStyle = c.miss; ctx.fillRect(bx + bw * f, by, bw * (1 - f), bh); ctx.globalAlpha = 1;
    txt(ctx, tr(`data 항 Σ(ŷ − y)² ≈ ${sci(data)}  (${Math.round(f * 100)}%)`, `data term Σ(ŷ − y)² ≈ ${sci(data)}  (${Math.round(f * 100)}%)`), bx, by + bh + 20, { color: c.sig, size: 11.5, w: "700" });
    txt(ctx, tr(`penalty 항 λΣc² ≈ ${sci(pen)}  (${100 - Math.round(f * 100)}%)`, `penalty term λΣc² ≈ ${sci(pen)}  (${100 - Math.round(f * 100)}%)`), bx, by + bh + 40, { color: c.miss, size: 11.5, w: "700" });
    txt(ctx, tr("λ가 크면 penalty를 줄이려고 coefficient를 줄인다 → data 항이 커진다", "A large λ shrinks the coefficients to cut the penalty → the data term grows"), bx, by + bh + 64, { color: c.muted, size: 11 });
  }
});

/* ================= 6절: train() / eval() 스위치 (2026-12-24) =================
   Section 6: the train() / eval() switch (2026-12-24)
   network 2-6-6-1 (ReLU, 출력 sigmoid), 같은 입력 x = (1, 0.5). train mode면 hidden neuron을 확률 0.5로 끄고 남은 것 ×2
   Network 2-6-6-1 (ReLU, sigmoid output), the same input x = (1, 0.5). In train mode each hidden neuron is off with probability 0.5 and survivors ×2 */
const NET6 = (() => { const r = makeRng(61), M = (o, i) => Array.from({ length: o }, () => Array.from({ length: i }, () => r.n() * 0.5)); return { W1: M(6, 2), W2: M(6, 6), W3: M(1, 6), b1: [0.2, 0.1, 0.3, 0.1, 0.2, 0.1], b2: [0.1, 0.2, 0.1, 0.3, 0.1, 0.2] }; })();
const S6 = { mode: "train", rng: makeRng(66), mask: null, hist: [] };
function fwd6() {
  const x = [1, 0.5], p = 0.5, relu = v => Math.max(0, v);
  const m = S6.mode === "train" ? [0, 1].map(() => Array.from({ length: 6 }, () => S6.rng.u() >= p)) : [Array(6).fill(true), Array(6).fill(true)];
  const sc = S6.mode === "train" ? 1 / (1 - p) : 1;
  const h1 = matVec(NET6.W1, x).map((v, i) => (m[0][i] ? relu(v + NET6.b1[i]) * sc : 0));
  const h2 = matVec(NET6.W2, h1).map((v, i) => (m[1][i] ? relu(v + NET6.b2[i]) * sc : 0));
  const y = 1 / (1 + Math.exp(-matVec(NET6.W3, h2)[0]));
  S6.mask = m; S6.hist.push([S6.mode, y]); if (S6.hist.length > 6) S6.hist.shift();
}
const F6 = fig("cv6", w => (w >= 560 ? 250 : 480), (ctx, w, h, c) => {
  const wide = w >= 560, nw = wide ? w * 0.56 : w - 24, nh = wide ? h - 50 : 230;
  const B = { l: 36, t: 34, w: nw - 60, h: nh - 20 };
  panelTitle(ctx, c, S6.mode === "train" ? tr("model.train(): 꺼진 neuron (회색 ×)은 이번 forward에 없는 셈, 남은 것 ×2", "model.train(): off neurons (grey ×) are absent this pass, survivors ×2") : tr("model.eval(): 모든 neuron이 켜져 있다, 곱하기 없음", "model.eval(): every neuron on, no scaling"), 12, 18);
  const on = (l, i) => l === 0 || l === 3 || !S6.mask || S6.mask[l - 1][i];
  const pos = drawNet(ctx, c, [2, 6, 6, 1], B, { r: 9, showVals: false, hl: (l, j, i) => (on(l, j) && on(l - 1, i) ? null : false), nodeOn: on });
  pos.forEach((col, l) => col.forEach(([x, y], i) => { if (!on(l, i)) { line(ctx, [[x - 6, y - 6], [x + 6, y + 6]], c.muted, 2); line(ctx, [[x - 6, y + 6], [x + 6, y - 6]], c.muted, 2); } }));
  txt(ctx, "x = (1, 0.5)", B.l - 24, B.t + B.h + 16, { color: c.muted, size: 11 });
  // 오른쪽 (또는 아래): 출력 기록 / right (or below): output record
  const hx = wide ? nw + 10 : 16, hy = wide ? 40 : nh + 76;
  panelTitle(ctx, c, tr("forward 기록 (같은 입력)", "Forward record (same input)"), hx, hy - 12);
  S6.hist.forEach(([md, y], k) => {
    const yy = hy + 12 + k * 26;
    rrect(ctx, hx, yy - 14, 196, 22, 5, md === "train" ? c.sigwash : c.okwash, md === "train" ? c.sig : c.ok);
    txt(ctx, `${k + 1}. ${md === "train" ? "train()" : "eval()"}  ŷ = ${fx(y, 3)}`, hx + 8, yy + 1, { color: c.ink, size: 12, mono: true });
  });
});
function upd6() {
  paint(F6);
  const tr_ = S6.hist.filter(v => v[0] === "train").map(v => fx(v[1], 3)), ev = S6.hist.filter(v => v[0] === "eval").map(v => fx(v[1], 3));
  $("r6").textContent = tr(`train() 기록: ${tr_.length ? tr_.join(", ") : "없음"}\neval() 기록: ${ev.length ? ev.join(", ") : "없음"}\n→ train()은 forward마다 ŷ가 바뀌고, eval()은 늘 같다. 성적은 eval()로 잰다.`,
    `train() record: ${tr_.length ? tr_.join(", ") : "none"}\neval() record: ${ev.length ? ev.join(", ") : "none"}\n→ In train() ŷ changes every pass; in eval() it never does. Scores are measured in eval().`);
}
bindSeg("g6", v => { S6.mode = v; fwd6(); upd6(); });
$("b6").addEventListener("click", () => { fwd6(); upd6(); });

/* ================= 7절: neuron 하나의 h̃ 평균 (2026-12-24) / Section 7: the running mean of one neuron's h̃ (2026-12-24) ================= */
S7a.hist = [];
function upd7a() {
  const v = S7a.hist, m = v.length ? meanOf(v) : 0;
  $("r7a").textContent = v.length ? tr(`첫 hidden neuron (h = 1이라 하자)의 h̃: ${v.slice(-10).map(x => fx(x, 2)).join(", ")}${v.length > 10 ? " …" : ""}\n지금까지 ${v.length} step의 평균 ${fx(m, 2)} → step이 쌓일수록 h = 1에 가까워진다`,
    `h̃ of the first hidden neuron (say h = 1): ${v.slice(-10).map(x => fx(x, 2)).join(", ")}${v.length > 10 ? " …" : ""}\nmean over ${v.length} steps so far ${fx(m, 2)} → it approaches h = 1 as steps add up`)
    : tr("버튼을 누르면 학습 step마다 꺼지는 neuron이 바뀐다.", "Press the button: the switched-off neurons change at every training step.");
}

// 처음 그리기
// First paint
upd1(); upd1b(); upd2(); upd2b(); upd3(); upd4(); upd5(); paint(F5b); fwd6(); upd6(); newMask(); paint(F7a); upd7a(); reset7(); upd8();
repaintAll();
