/* 12장 그림과 조작. 한글판(ch12-transfer-style-KR.html)과 영어판(ch12-transfer-style.html)이 같이 쓴다
   Chapter 12 figures and interactions, shared by the Korean and English pages
   실험 결과와 style transfer 그림은 assets/data/ch12_data.js (tools/ch12_numbers.py, ch12_style.py, ch12_cifar.py가 만든다)
   Experiment results and style-transfer pictures live in assets/data/ch12_data.js (made by tools/ch12_numbers.py, ch12_style.py and ch12_cifar.py) */
"use strict";

const D12 = CH12_DATA;
// 반올림 오차 없이 소수 첫째 자리 % (0.8035 → 80.4%)
// Percent to one decimal without float rounding slips (0.8035 → 80.4%)
const pct = v => (Math.round(v * 1000 + 1e-6) / 10).toFixed(1) + "%";
// 막대 그림 공통: items = [[이름, 값, 색, 아래 작은 글]]
// Shared bar chart: items = [[name, value, colour, small note below]]
function bars(ctx, c, B, items, yr, o = {}) {
  const A = axes(ctx, c, B, [0, items.length], yr, { xt: [], yt: ticksR(yr[0], yr[1], 4).map(v => [v, Math.round(v * 100) + "%"]) });
  const bw = B.w / items.length;
  items.forEach(([name, v, col, note, sd], k) => {
    const x = B.l + k * bw + bw * 0.18, wd = bw * 0.64, y = A.Y(v);
    ctx.fillStyle = col; ctx.globalAlpha = o.hl === undefined || o.hl === k ? 0.85 : 0.35; ctx.fillRect(x, y, wd, B.t + B.h - y); ctx.globalAlpha = 1;
    if (o.hl === k) { ctx.strokeStyle = c.ink; ctx.lineWidth = 2; ctx.strokeRect(x - 1, y - 1, wd + 2, B.t + B.h - y + 1); }
    if (sd) line(ctx, [[x + wd / 2, A.Y(v - sd)], [x + wd / 2, A.Y(v + sd)]], c.ink, 1.4);
    txt(ctx, pct(v), x + wd / 2, y - (sd ? A.Y(v) - A.Y(v + sd) + 6 : 6), { color: c.ink, size: 11, mono: true, align: "center", w: "600" });
    name.split("\n").forEach((s, j) => txt(ctx, s, x + wd / 2, B.t + B.h + 15 + j * 13, { color: c.ink, size: 10.5, align: "center" }));
    if (note) txt(ctx, note, x + wd / 2, B.t + B.h + 15 + name.split("\n").length * 13, { color: c.vio, size: 10, mono: true, align: "center" });
  });
  return A;
}

/* ================= 2절 / Section 2 ================= */
// layer별 freeze 스위치: source data로 학습한 값(또는 무작위)에서 시작해 target data 500장으로 다시 학습 (3번 평균)
// Per-layer freeze switches: start from source-trained values (or random) and retrain on 500 target images (mean of 3 runs)
const S2 = { dir: "mnist_fmnist", init: "pre", f1: 0, f2: 0 };
const PC = [208, 3216, 7850];
const key2 = (init, f1, f2) => `${init}${f1}${f2}`;
const F2 = fig("cv2", w => (w >= 700 ? 330 : 640), (ctx, w, h, c) => {
  const wide = w >= 700, T = D12.transfer[S2.dir], [src, dst] = S2.dir === "mnist_fmnist" ? ["MNIST", "FMNIST"] : ["FMNIST", "MNIST"];
  // 왼쪽: network 그림과 스위치 상태
  // Left: the network and the switch states
  const blocks = [["conv1", "5×5 × 8", S2.f1, PC[0]], ["conv2", "5×5 × 16", S2.f2, PC[1]], ["head", "Linear 784→10", 0, PC[2]]], bw = wide ? 92 : (w - 60) / 3, x0 = 16, y0 = 52;
  panelTitle(ctx, c, tr(`${src}로 배운 body → ${dst} 500장`, `body learned on ${src} → 500 ${dst} images`), x0, 18);
  blocks.forEach(([name, sub, fr, p], k) => {
    const x = x0 + k * (bw + 12), isHead = k === 2, col = isHead ? c.miss : fr ? c.sig : c.ok;
    rrect(ctx, x, y0, bw, 96, 8, fr ? c.sigwash : isHead ? c.wash : c.okwash, col, 1.6);
    txt(ctx, name, x + bw / 2, y0 + 24, { color: c.ink, size: 12.5, w: "700", align: "center" });
    txt(ctx, sub, x + bw / 2, y0 + 42, { color: c.muted, size: 10.5, mono: true, align: "center" });
    txt(ctx, isHead ? tr("새로, 학습", "new, trained") : fr ? tr("🔒 freeze", "🔒 frozen") : tr("학습", "trained"), x + bw / 2, y0 + 64, { color: col, size: 12, w: "700", align: "center" });
    txt(ctx, isHead ? tr("무작위 시작", "random start") : S2.init === "pre" ? tr(`${src} 값으로 시작`, `starts from ${src}`) : tr("무작위 시작", "random start"), x + bw / 2, y0 + 82, { color: c.muted, size: 10, align: "center" });
    txt(ctx, `${commas(p)} p`, x + bw / 2, y0 + 112, { color: c.vio, size: 10.5, mono: true, align: "center" });
    if (k < 2) arrowS(ctx, x + bw + 1, y0 + 48, x + bw + 11, y0 + 48, c.muted, 1.3, 5);
  });
  // 오른쪽: 8가지 조합의 시험 accuracy (지금 고른 것 강조)
  // Right: test accuracy of all 8 combinations (the current one highlighted)
  const order = [];
  ["pre", "rand"].forEach(init => [[0, 0], [0, 1], [1, 0], [1, 1]].forEach(([a, b]) => order.push([init, a, b])));
  const mark = v => (v ? "●" : "○");
  const items = order.map(([init, a, b]) => [`${mark(a)}${mark(b)}`, T[key2(init, a, b)][0], init === "pre" ? c.ok : c.muted, null, T[key2(init, a, b)][1]]);
  const B = wide ? { l: x0 + 3 * (bw + 12) + 50, t: 40, w: w - (x0 + 3 * (bw + 12) + 50) - 14, h: h - 110 } : { l: 52, t: y0 + 170, w: w - 66, h: h - y0 - 250 };
  const lo = S2.dir === "mnist_fmnist" ? 0.6 : 0.8;
  const A = bars(ctx, c, B, items, [lo, 1], { hl: order.findIndex(([i, a, b]) => i === S2.init && a === S2.f1 && b === S2.f2) });
  line(ctx, [[B.l, A.Y(T.full)], [B.l + B.w, A.Y(T.full)]], c.fa, 1.4, [5, 4]);
  txtBg(ctx, c, tr(`${dst} 60,000장 전부로 학습: ${pct(T.full)}`, `trained on all 60,000 ${dst}: ${pct(T.full)}`), B.l + B.w - 4, A.Y(T.full) - 6, { color: c.fa, size: 11, w: "600", align: "right" });
  txt(ctx, tr(`${src} 값으로 시작`, `start from ${src}`), B.l + B.w / 4, B.t + B.h + 44, { color: c.ok, size: 11, w: "700", align: "center" });
  txt(ctx, tr("무작위로 시작", "random start"), B.l + 3 * B.w / 4, B.t + B.h + 44, { color: c.muted, size: 11, w: "700", align: "center" });
  txt(ctx, tr("● freeze  ○ 학습 (layer 1, layer 2)", "● frozen  ○ trained (layer 1, layer 2)"), B.l, B.t - 12, { color: c.muted, size: 10.5 });
  // 막대 위 선과 세로축 시작 알림 (세로축이 0에서 시작하지 않는다)
  // Notes on the lines above the bars and on where the vertical axis starts (not at 0)
  [tr("막대 위 선 = 3번의 standard deviation", "line on a bar = SD of the 3 runs"), tr(`세로축은 ${Math.round(lo * 100)}%에서 시작`, `vertical axis starts at ${Math.round(lo * 100)}%`)]
    .forEach((s, j) => txt(ctx, s, x0, y0 + 130 + j * 15, { color: c.muted, size: 10.5 }));
});
function upd2() {
  paint(F2);
  const T = D12.transfer[S2.dir], k = key2(S2.init, S2.f1, S2.f2), [m, sd] = T[k], tp = (S2.f1 ? 0 : PC[0]) + (S2.f2 ? 0 : PC[1]) + PC[2];
  const base = T.rand00[0];
  $("r2").textContent = tr(`시험 accuracy ${pct(m)} ± ${(sd * 100).toFixed(1)}%p (3번의 평균 ± standard deviation), 학습하는 parameter ${commas(tp)}개\n무작위로 시작해 모두 학습한 경우(${pct(base)})보다 ${m >= base ? "+" : "−"}${Math.abs((m - base) * 100).toFixed(1)}%p`,
    `test accuracy ${pct(m)} ± ${(sd * 100).toFixed(1)} points (mean ± SD of 3 runs), ${commas(tp)} trained parameters\n${m >= base ? "+" : "−"}${Math.abs((m - base) * 100).toFixed(1)} points vs a random start with every layer trained (${pct(base)})`);
}
bindSeg("g2d", v => { S2.dir = v; upd2(); });
bindSeg("g2i", v => { S2.init = v; upd2(); });
bindSeg("g2a", v => { S2.f1 = +v; upd2(); });
bindSeg("g2b", v => { S2.f2 = +v; upd2(); });

/* ================= 3절 / Section 3 ================= */
// residual connection: layer 30개를 거꾸로 지나는 gradient의 크기 (너비 32, tanh, 무작위 weight 5번 평균)
// Residual connections: size of the gradient travelling back through 30 layers (width 32, tanh, mean of 5 random weight draws)
const S3 = { s: 0.5 };
function gradNorms(s, residual, L = 30, n = 32, reps = 5) {
  const acc = new Array(L + 1).fill(0);
  for (let rep = 0; rep < reps; rep++) {
    const r = makeRng(11 + rep), Ws = [], hs = [], ds = [];
    let h = Array.from({ length: n }, () => r.n());
    for (let l = 0; l < L; l++) {
      const W = Array.from({ length: n }, () => Array.from({ length: n }, () => r.n() * s / Math.sqrt(n))), a = matVec(W, h).map(Math.tanh);
      Ws.push(W); hs.push(h); ds.push(a.map(v => 1 - v * v)); h = residual ? h.map((v, i) => v + a[i]) : a;
    }
    let g = new Array(n).fill(1); acc[L] += Math.log10(Math.hypot(...g));
    for (let l = L - 1; l >= 0; l--) {
      const gd = g.map((v, i) => v * ds[l][i]), back = Ws[l][0].map((_, j) => Ws[l].reduce((t, row, i) => t + row[j] * gd[i], 0));
      g = residual ? back.map((v, j) => v + g[j]) : back; acc[l] += Math.log10(Math.max(1e-30, Math.hypot(...g)));
    }
  }
  return acc.map(v => v / reps);
}
const F3 = fig("cv3", 280, (ctx, w, h, c) => {
  const P = gradNorms(S3.s, false), R = gradNorms(S3.s, true), lo = Math.min(-8, Math.floor(Math.min(...P, ...R))), hi = Math.max(2, Math.ceil(Math.max(...P, ...R)));
  const B = { l: 58, t: 30, w: w - 76, h: h - 74 }, A = axes(ctx, c, B, [0, 30], [lo, hi], { xt: [0, 5, 10, 15, 20, 25, 30], yt: intTicks([lo, hi]).filter(v => v % 2 === 0).map(v => [v, v === 0 ? "1" : "10" + SUP(v)]), xlabel: tr("layer (0 = 입력 쪽, 30 = 출력 쪽)", "layer (0 = input side, 30 = output side)") });
  panelTitle(ctx, c, tr("gradient 크기 ‖∂L/∂h‖ (log)", "gradient size ‖∂L/∂h‖ (log)"), B.l, 16);
  line(ctx, P.map((v, l) => [A.X(l), A.Y(v)]), c.fa, 2.2); line(ctx, R.map((v, l) => [A.X(l), A.Y(v)]), c.ok, 2.2);
  txtBg(ctx, c, tr("보통 layer: h ← tanh(Wh)", "plain: h ← tanh(Wh)"), A.X(4), A.Y(P[4]) + 18, { color: c.fa, size: 11.5, w: "700" });
  txtBg(ctx, c, tr("residual: h ← h + tanh(Wh)", "residual: h ← h + tanh(Wh)"), A.X(4), A.Y(R[4]) - 10, { color: c.ok, size: 11.5, w: "700" });
});
// 배수(log10 값 v)를 유효숫자 2자리로: 5.28 → 5.3, 5.8e-10 → 5.8×10⁻¹⁰
// A factor (log10 value v) to 2 significant figures: 5.28 → 5.3, 5.8e-10 → 5.8×10⁻¹⁰
function fX(v) {
  if (v >= -2 && v < 3) return String(Number(Math.pow(10, v).toPrecision(2)));
  let e = Math.floor(v), m = Number(Math.pow(10, v - e).toPrecision(2));
  if (m >= 10) { m = 1; e += 1; }
  return `${m.toFixed(1)}×10${SUP(e)}`;
}
function upd3() {
  paint(F3);
  const P = gradNorms(S3.s, false), R = gradNorms(S3.s, true), f = fX;
  $("r3").textContent = tr(`weight standard deviation ${fx(S3.s, 2)}/√32 (1/√32 = 9장의 Xavier 값). 출력 쪽(layer 30)에서 입력 쪽(layer 0)까지 오면 gradient가: 보통 layer 약 ×${f(P[0] - P[30])}, residual 약 ×${f(R[0] - R[30])}\n보통 layer는 standard deviation에 따라 gradient가 사라지거나 커진다. residual은 shortcut(h + …)이 gradient를 1배 그대로 넘겨 주는 길이 늘 있어 0으로 줄어들기 어렵다. 대신 커질 수는 있다 (slider를 키워 보라).`,
    `weight SD ${fx(S3.s, 2)}/√32 (1/√32 = the Xavier value of chapter 9). From the output side (layer 30) back to the input side (layer 0) the gradient changes by: plain about ×${f(P[0] - P[30])}, residual about ×${f(R[0] - R[30])}\nIn plain layers the gradient vanishes or grows depending on the SD. With residuals the shortcut (h + …) always offers a path that passes the gradient on unchanged (×1), so it hardly shrinks to 0. It can grow, though (try a larger slider value).`);
}
bindRange("i3s", "o3s", v => fx(v, 2), v => { S3.s = v; upd3(); });

/* ================= 4절 / Section 4 ================= */
// CIFAR10 5,000장: 처음부터 vs ImageNet으로 학습한 network 빌리기
// CIFAR10 with 5,000 images: from scratch vs borrowing ImageNet-trained networks
const F4 = fig("cv4", 290, (ctx, w, h, c) => {
  const C = D12.cifar;
  if (!C) { txt(ctx, tr("결과 없음", "no results"), 16, 40, { color: c.fa, size: 12.5 }); return; }
  const items = [[tr("작은 CNN\n처음부터", "small CNN\nfrom scratch"), C.scratch.acc, c.muted, `${commas(C.scratch.trained)} p`],
    [tr("ResNet-18\nbody freeze", "ResNet-18\nbody frozen"), C.resnet_frozen.acc, c.sig, `${commas(C.resnet_frozen.trained)} p`],
    [tr("ResNet-18\n전체 fine-tune", "ResNet-18\nfine-tuned"), C.resnet_tune.acc, c.ok, `${commas(C.resnet_tune.trained)} p`],
    [tr("VGG-16\nbody freeze", "VGG-16\nbody frozen"), C.vgg_frozen.acc, c.vio, `${commas(C.vgg_frozen.trained)} p`]];
  panelTitle(ctx, c, tr(`CIFAR10 학습 ${commas(C.n_train)}장 → 시험 ${commas(C.n_test)}장 accuracy (보라 = 학습한 parameter 수)`, `CIFAR10: ${commas(C.n_train)} training → accuracy on ${commas(C.n_test)} test images (violet = trained parameters)`), 16, 16);
  bars(ctx, c, { l: 52, t: 36, w: w - 66, h: h - 100 }, items, [0, 1]);
});

/* ================= 5절 / Section 5 ================= */
// autoencoder pretraining: FMNIST 500장의 accuracy (3번 평균)
// Autoencoder pretraining: accuracy with 500 FMNIST images (mean of 3 runs)
const F5 = fig("cv5", 270, (ctx, w, h, c) => {
  const P = D12.aepre, M = D12.transfer.mnist_fmnist.pre00;
  const items = [[tr("무작위로\n시작", "random\nstart"), P.rand[0], c.muted, null, P.rand[1]], [tr("AE body\nfreeze", "AE body\nfrozen"), P.ae_frozen[0], c.sig, null, P.ae_frozen[1]],
    [tr("AE body\nfine-tune", "AE body\nfine-tuned"), P.ae_tune[0], c.ok, null, P.ae_tune[1]], [tr("MNIST 분류로\n배운 body", "body from\nMNIST classes"), M[0], c.vio, null, M[1]]];
  panelTitle(ctx, c, tr("FMNIST label 500장으로 학습한 시험 accuracy (막대 위 선 = standard deviation)", "Test accuracy after training on 500 labelled FMNIST images (line = SD)"), 16, 16);
  bars(ctx, c, { l: 52, t: 36, w: w - 66, h: h - 86 }, items, [0.7, 0.85]);
  txt(ctx, tr("세로축은 70%에서 시작", "vertical axis starts at 70%"), w - 14, 31, { color: c.muted, size: 10, align: "right" });
});

/* ================= 6절 / Section 6 ================= */
// Gram matrix: feature map 3장(4×4)의 칸을 누르면 켜고 끈다. 처음 모습 = 본문 예제 (각 map의 첫 줄 4칸). G_ij = 두 feature map이 같이 켜진 정도
// Gram matrix: click cells of the three 4×4 feature maps to switch them. Start = the worked example in the text (first row of 4 cells of each map). G_ij = how much two maps are on together
const F6INIT = [[1, 0, 1, 0], [1, 1, 0, 0], [0, 1, 0, 1]].map(r => [...r, ...new Array(12).fill(0)]);
const S6 = { F: F6INIT.map(r => [...r]), lay: null, seed: 1 };
const gram6 = F => F.map(a => F.map(b => a.reduce((s, v, k) => s + v * b[k], 0)));
const F6 = fig("cv6", w => (w >= 640 ? 230 : 440), (ctx, w, h, c) => {
  const wide = w >= 640, cell = wide ? 22 : Math.min(22, (w - 60) / 13), cols = [c.sig, c.miss, c.ok], G = gram6(S6.F), y0 = 40;
  S6.lay = { cell, xs: [], y0 };
  S6.F.forEach((m, k) => {
    const x = 16 + k * (4 * cell + 24); S6.lay.xs.push(x);
    txt(ctx, tr(`feature map ${k + 1}`, `feature map ${k + 1}`), x, y0 - 10, { color: cols[k], size: 12, w: "700" });
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
      const v = m[i * 4 + j]; ctx.fillStyle = v ? cols[k] : c.bg; ctx.globalAlpha = v ? 0.75 : 1; ctx.fillRect(x + j * cell, y0 + i * cell, cell, cell); ctx.globalAlpha = 1;
      ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.strokeRect(x + j * cell + 0.5, y0 + i * cell + 0.5, cell - 1, cell - 1);
    }
  });
  const gx = wide ? 16 + 3 * (4 * cell + 24) + 50 : 16, gy = wide ? y0 : y0 + 4 * cell + 60, gc = 44;
  if (wide) txt(ctx, "→", gx - 30, y0 + 2 * cell + 6, { color: c.muted, size: 18, align: "center" });
  txt(ctx, tr("Gram matrix G = F Fᵀ", "Gram matrix G = F Fᵀ"), gx, gy - 10, { color: c.ink, size: 12.5, w: "700" });
  for (let i = 0; i < 3; i++) {
    txt(ctx, String(i + 1), gx - 8, gy + i * gc + gc / 2 + 4, { color: cols[i], size: 11, w: "700", align: "right" });
    txt(ctx, String(i + 1), gx + i * gc + gc / 2, gy + 3 * gc + 14, { color: cols[i], size: 11, w: "700", align: "center" });
  }
  gridNums(ctx, c, G.flat(), 3, 3, gx, gy, gc, { max: 4 });
});
// 숫자가 적힌 칸 그림 (11장과 같은 모양)
// Grid of numbered cells (same look as chapter 11)
function gridNums(ctx, c, M, n, m, x, y, cell, o = {}) {
  const bg = rgb(c.bg), mx = o.max || Math.max(1e-9, ...M.map(Math.abs));
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
    const v = M[i * m + j], X = x + j * cell, Y = y + i * cell;
    ctx.fillStyle = cssRGB(mixRGB(bg, rgb(c.vio), Math.min(1, Math.abs(v) / mx) * 0.6)); ctx.fillRect(X, Y, cell, cell);
    ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.strokeRect(X + 0.5, Y + 0.5, cell - 1, cell - 1);
    txt(ctx, String(v), X + cell / 2, Y + cell / 2 + 5, { color: c.ink, size: 14, mono: true, align: "center", w: "600" });
  }
}
function upd6() {
  paint(F6);
  const G = gram6(S6.F);
  $("r6").textContent = tr(`칸을 누르면 켜지고 꺼진다 (처음 모습은 위 예제: 첫 줄 4칸). G₁₂ = ${G[0][1]}: feature map 1과 2가 같은 칸에서 같이 켜진 칸 수. G₁₁ = ${G[0][0]}: feature map 1이 켜진 칸 수.\n"자리 섞기"는 세 feature map의 칸을 똑같이 섞는다: 그림은 달라져도 G는 그대로다. Gram matrix는 "어디에"를 버리고 "무엇이 무엇과 같이"만 남긴다 → style.`,
    `Click a cell to switch it on or off (the start is the example above: the first row of 4 cells). G₁₂ = ${G[0][1]}: cells where feature maps 1 and 2 are on together. G₁₁ = ${G[0][0]}: cells where feature map 1 is on.\n"Shuffle positions" moves the cells of all three maps the same way: the pictures change but G stays the same. The Gram matrix drops "where" and keeps only "what goes with what" → style.`);
}
F6.cv.addEventListener("click", ev => {
  const L = S6.lay; if (!L) return; const r = F6.cv.getBoundingClientRect(), px = ev.clientX - r.left, py = ev.clientY - r.top;
  L.xs.forEach((x, k) => { const j = Math.floor((px - x) / L.cell), i = Math.floor((py - L.y0) / L.cell); if (i >= 0 && i < 4 && j >= 0 && j < 4) { S6.F[k][i * 4 + j] ^= 1; upd6(); } });
});
$("b6shuf").addEventListener("click", () => { const p = shuffled(16, makeRng(S6.seed++)); S6.F = S6.F.map(m => p.map(q => m[q])); upd6(); });
$("b6reset").addEventListener("click", () => { S6.F = F6INIT.map(r => [...r]); upd6(); });

/* ================= 7절 / Section 7 ================= */
// style transfer 결과: 내용 그림 + style 그림 → 결과 (β에 따라), 그리고 반복에 따른 변화
// Style-transfer results: content + style → result (by β), and how it changes over the iterations
const ST = D12.style, IMG = {};
const loadImg = (k, b64) => { const im = new Image(); im.onload = () => { paint(F7); paint(F7b); }; im.src = "data:image/png;base64," + b64; IMG[k] = im; };
loadImg("content", ST.content); ST.styles.forEach((s, i) => loadImg("style" + i, s)); ST.out.forEach((row, i) => row.forEach((s, j) => loadImg(`out${i}_${j}`, s)));
Object.entries(ST.snaps).forEach(([it, s]) => loadImg("snap" + it, s));
const S7 = { s: 0, b: 2 };
const putImg = (ctx, c, im, x, y, sz, label, col) => {
  if (im && im.complete && im.naturalWidth) { ctx.imageSmoothingEnabled = true; ctx.drawImage(im, x, y, sz, sz); }
  ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.strokeRect(x - 0.5, y - 0.5, sz + 1, sz + 1);
  txt(ctx, label, x + sz / 2, y + sz + 16, { color: col || c.ink, size: 11.5, align: "center", w: "600" });
};
const F7 = fig("cv7", w => (w >= 640 ? 230 : 420), (ctx, w, h, c) => {
  const wide = w >= 640, sz = wide ? Math.min(170, (w - 120) / 3) : Math.min(150, (w - 50) / 2), y0 = 14;
  const pos = wide ? [[16, y0], [16 + sz + 40, y0], [16 + 2 * sz + 100, y0]] : [[16, y0], [16 + sz + 18, y0], [16 + (sz + 18) / 2, y0 + sz + 40]];
  putImg(ctx, c, IMG.content, pos[0][0], pos[0][1], sz, tr("내용 (content)", "content"), c.sig);
  putImg(ctx, c, IMG["style" + S7.s], pos[1][0], pos[1][1], sz, tr("무늬 (style)", "style"), c.miss);
  putImg(ctx, c, IMG[`out${S7.s}_${S7.b}`], pos[2][0], pos[2][1], sz, tr(`결과 (β = 10${SUP(Math.log10(ST.beta[S7.b]))})`, `result (β = 10${SUP(Math.log10(ST.beta[S7.b]))})`), c.ok);
  if (wide) { txt(ctx, "+", pos[0][0] + sz + 20, y0 + sz / 2 + 6, { color: c.muted, size: 20, align: "center" }); arrowS(ctx, pos[1][0] + sz + 14, y0 + sz / 2, pos[2][0] - 14, y0 + sz / 2, c.muted, 1.6, 7); }
});
// 띠 높이: 제목 한 줄 + 그림 줄 수 (넓으면 한 줄에 6장, 좁으면 3장)
// Strip height: one title line + rows of pictures (6 per row when wide, 3 when narrow)
const NS7 = Object.keys(ST.snaps).length, per7 = w => (w >= 640 ? NS7 : 3), sz7 = w => Math.min(120, (w - 32 - (per7(w) - 1) * 12) / per7(w));
const F7b = fig("cv7b", w => 16 + Math.ceil(NS7 / per7(w)) * (sz7(w) + 34), (ctx, w, h, c) => {
  const its = Object.keys(ST.snaps).map(Number).sort((a, b) => a - b), per = per7(w), sz = sz7(w);
  panelTitle(ctx, c, tr(`색유리, β = 10${SUP(5)}: 반복 0 → 300 (x는 c에서 시작)`, `stained glass, β = 10${SUP(5)}: iteration 0 → 300 (x starts from c)`), 16, 16);
  its.forEach((it, k) => putImg(ctx, c, IMG["snap" + it], 16 + (k % per) * (sz + 12), 28 + Math.floor(k / per) * (sz + 34), sz, tr(`반복 ${it}`, `iteration ${it}`), c.muted));
});
function upd7() {
  paint(F7); paint(F7b);
  $("r7").textContent = tr(`β = 10${SUP(Math.log10(ST.beta[S7.b]))}: β가 클수록 style loss를 더 중요하게 본다 → 무늬가 짙어지고 내용은 흐려진다. 결과 그림은 network가 아니라 pixel을 gradient descent로 고친 것이다 (VGG-16 weight는 그대로).`,
    `β = 10${SUP(Math.log10(ST.beta[S7.b]))}: a larger β weighs the style loss more → the pattern gets stronger and the content fainter. The result is made by changing the pixels with gradient descent, not the network (VGG-16's weights stay fixed).`);
}
bindSeg("g7s", v => { S7.s = +v; upd7(); });
bindRange("i7b", "o7b", v => "10" + SUP(Math.log10(ST.beta[v])), v => { S7.b = v; upd7(); });

/* ================= 공통: 세 network의 layer 목록과 parameter 수 (2026-12-24) =================
   Shared: layer lists and parameter counts of the three networks (2026-12-24)
   parameter 수는 구조에서 직접 센다 (학습된 weight를 내려받지 않는다). conv = k·k·(입력 channel)·(출력 channel) + bias,
   fc = (입력 수)·(출력 수) + bias. ResNet-18의 conv는 bias가 없고, 뒤에 channel마다 숫자 2개인 batch norm이 붙는다.
   합계가 assets/data/ch12_data.js의 famous (torchvision으로 센 값)와 같은지 tools/upgrade_checks/ch12.py가 확인한다
   Parameter counts come straight from the structure (no trained weights are downloaded). conv = k·k·(in channels)·(out channels) + bias,
   fc = (inputs)·(outputs) + bias. ResNet-18's convs have no bias and are followed by a batch norm with 2 numbers per channel.
   tools/upgrade_checks/ch12.py checks that the totals equal "famous" in assets/data/ch12_data.js (counted with torchvision) */
const fcP = (i, o) => i * o + o;
const RES18 = (() => {
  const L = [{ n: "conv1", g: 0, kind: "conv", ci: 3, co: 64, k: 7 }];
  [[64, 64], [64, 128], [128, 256], [256, 512]].forEach(([ci, co], s) => {
    for (let b = 0; b < 2; b++) {
      L.push({ n: `layer${s + 1}.${b} conv1`, g: s + 1, kind: "conv", ci: b ? co : ci, co, k: 3 });
      L.push({ n: `layer${s + 1}.${b} conv2`, g: s + 1, kind: "conv", ci: co, co, k: 3 });
      if (!b && ci !== co) L.push({ n: `layer${s + 1}.0 shortcut`, g: s + 1, kind: "short", ci, co, k: 1 });
    }
  });
  L.forEach(l => { l.bn = true; l.p = l.k * l.k * l.ci * l.co + 2 * l.co; });
  return L;
})();
const ARCH = (() => {
  const cv = (n, ci, co, k) => ({ n, kind: "conv", ci, co, k, p: k * k * ci * co + co });
  const fc = (n, ci, co, inNote) => ({ n, kind: "fc", ci, co, inNote, p: fcP(ci, co) });
  const ch = [64, 64, 128, 128, 256, 256, 256, 512, 512, 512, 512, 512, 512], vn = ["1_1", "1_2", "2_1", "2_2", "3_1", "3_2", "3_3", "4_1", "4_2", "4_3", "5_1", "5_2", "5_3"];
  return {
    AlexNet: [cv("conv1", 3, 64, 11), cv("conv2", 64, 192, 5), cv("conv3", 192, 384, 3), cv("conv4", 384, 256, 3), cv("conv5", 256, 256, 3),
      fc("fc6", 9216, 4096, "256 × 6 × 6"), fc("fc7", 4096, 4096), fc("fc8", 4096, 1000)],
    "VGG-16": ch.map((co, i) => cv("conv" + vn[i], i ? ch[i - 1] : 3, co, 3)).concat([fc("fc6", 25088, 4096, "512 × 7 × 7"), fc("fc7", 4096, 4096), fc("fc8", 4096, 1000)]),
    "ResNet-18": RES18.concat([fc("fc", 512, 1000, "512")])
  };
})();
const sumP = L => L.reduce((s, l) => s + l.p, 0);
// 백분율: 0.1% 미만은 두 자리, 아니면 한 자리 / percent: two decimals below 0.1%, else one
const share = (a, b) => { const v = 100 * a / b; return (v < 0.1 ? v.toFixed(2) : v.toFixed(1)) + "%"; };

/* ================= 1절: 얼마나 빌리나, ResNet-18 묶음 다섯 개 (2026-12-24) =================
   Section 1: how much to borrow, ResNet-18 in five groups (2026-12-24)
   네 경우 (내 data가 적은가/많은가 × 처음 data와 비슷한가/다른가)마다 묶음을 얼리거나 (f) 학습하거나 (t) 빼낸다 (x). head는 늘 새로 (class 10개)
   For each of the four cases (little/much data × similar/different from the first data) each group is frozen (f), trained (t) or removed (x). The head is always new (10 classes) */
const GRP1 = [0, 1, 2, 3, 4].map(g => ({ n: g ? `layer${g}` : "stem", p: sumP(RES18.filter(l => l.g === g)), ch: [64, 64, 128, 256, 512][g] }));
const BODY18 = sumP(GRP1), HEAD10 = fcP(512, 10), HEADCUT = fcP(128, 10), ALL10 = BODY18 + HEAD10;
const CASE1 = { fs: { st: "fffff", head: HEAD10 }, fd: { st: "fffxx", head: HEADCUT }, ms: { st: "ttttt", head: HEAD10 }, md: { st: "ttttt", head: HEAD10 } };
const S1 = { c: "fs" };
const trained1 = C => GRP1.reduce((s, b, g) => s + (C.st[g] === "t" ? b.p : 0), 0) + C.head;
const F1 = fig("cv1", w => (w >= 600 ? 204 : 324), (ctx, w, h, c) => {
  const wide = w >= 600, C = CASE1[S1.c];
  panelTitle(ctx, c, tr("ResNet-18 (ImageNet으로 학습한 weight) → 내 문제 (class 10개)", "ResNet-18 (weights trained on ImageNet) → my problem (10 classes)"), 12, 18);
  const sees = [tr("경계, 색", "edges, colour"), tr("경계의 조합", "edge combos"), "texture", tr("물체의 부분", "object parts"), tr("물체 모양", "object shapes")];
  const items = GRP1.map((b, g) => ({ name: b.n, sub: sees[g], p: b.p, st: C.st[g] })).concat([{ name: "head", sub: C.st[3] === "x" ? "Linear 128→10" : "Linear 512→10", p: C.head, st: "n" }]);
  const per = wide ? 6 : 3, gap = wide ? 10 : 8, bw = (w - 24 - (per - 1) * gap) / per, bh = 92, rowH = bh + 26;
  items.forEach((it, k) => {
    const x = 12 + (k % per) * (bw + gap), y = 32 + Math.floor(k / per) * rowH;
    const col = { f: c.sig, t: c.ok, x: c.muted, n: c.miss }[it.st], fill = { f: c.sigwash, t: c.okwash, x: c.bg, n: c.wash }[it.st];
    ctx.save(); if (it.st === "x") ctx.setLineDash([4, 3]); rrect(ctx, x, y, bw, bh, 8, fill, col, 1.6); ctx.restore();
    const cx = x + bw / 2, dim = it.st === "x" ? c.muted : c.ink;
    txt(ctx, it.name, cx, y + 20, { color: dim, size: 12.5, w: "700", align: "center" });
    txt(ctx, it.sub, cx, y + 37, { color: c.muted, size: 10.5, align: "center" });
    txt(ctx, { f: tr("🔒 freeze", "🔒 frozen"), t: tr("학습", "trained"), x: tr("빼냄", "removed"), n: tr("새로, 학습", "new, trained") }[it.st], cx, y + 58, { color: col, size: 12, w: "700", align: "center" });
    txt(ctx, commas(it.p), cx, y + 78, { color: it.st === "x" ? c.muted : c.vio, size: 10.5, mono: true, align: "center" });
    if (k < items.length - 1 && (k % per) < per - 1) arrowS(ctx, x + bw + 1, y + bh / 2, x + bw + gap - 1, y + bh / 2, c.muted, 1.2, 4);
  });
  // 아래 막대: network 전체를 묶음마다 parameter 수에 비례한 길이로. 학습하는 몫만 진하게
  // Bottom bar: the whole network, each group as long as its parameter count; only the trained share is solid
  const rows = Math.ceil(items.length / per), by = 32 + (rows - 1) * rowH + bh + 14, bx = 12, bW = w - 24, bH = 16;
  let x = bx;
  items.forEach(it => {
    const wd = bW * it.p / ALL10;
    if (it.st === "x") { ctx.save(); ctx.setLineDash([3, 2]); ctx.strokeStyle = c.muted; ctx.strokeRect(x + 0.5, by + 0.5, Math.max(1, wd - 1), bH - 1); ctx.restore(); }
    else { ctx.fillStyle = { f: c.sigwash, t: c.ok, n: c.miss }[it.st]; ctx.globalAlpha = it.st === "f" ? 1 : 0.85; ctx.fillRect(x, by, wd, bH); ctx.globalAlpha = 1; }
    x += wd;
    // 묶음 사이 경계선 / boundary line between groups
    if (wd > 3) { ctx.fillStyle = it.st === "t" ? c.bg : c.sig; ctx.fillRect(x - 1, by, 1.5, bH); }
  });
  ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.strokeRect(bx + 0.5, by + 0.5, bW - 1, bH - 1);
  const x4 = bx + bW * (ALL10 - GRP1[4].p - C.head) / ALL10;
  if (C.st[4] !== "x") txt(ctx, `layer4 ${share(GRP1[4].p, ALL10)}`, x4 + 6, by + 12, { color: C.st[4] === "t" ? c.bg : c.sig, size: 10.5, w: "600" });
  const T = trained1(C);
  txt(ctx, tr(`막대 = 전체 ${commas(ALL10)}개 (ResNet-18 body + head 10 class), 길이 ∝ parameter 수`, `bar = all ${commas(ALL10)} (ResNet-18 body + 10-class head), length ∝ parameters`), bx, by + bH + 16, { color: c.muted, size: 10.5 });
  txt(ctx, tr(`학습하는 parameter ${commas(T)}개 = 전체의 ${share(T, ALL10)}`, `trained parameters ${commas(T)} = ${share(T, ALL10)} of all`), bx, by + bH + 34, { color: c.ink, size: 11.5, w: "600" });
});
function upd1() {
  paint(F1);
  const C = CASE1[S1.c], T = trained1(C);
  const msg = {
    fs: tr(`data 적고 비슷함 → body 전체 (다섯 묶음)를 얼리고 새 head만 학습한다.\n학습하는 parameter = head 512 × 10 + 10 = ${commas(T)}개, 전체 ${commas(ALL10)}개의 ${share(T, ALL10)}. label이 몇백 장이어도 된다.`,
      `Little data, similar → freeze the whole body (all five groups) and train only the new head.\nTrained parameters = head 512 × 10 + 10 = ${commas(T)}, ${share(T, ALL10)} of all ${commas(ALL10)}. A few hundred labels are enough.`),
    fd: tr(`data 적고 다름 → 앞쪽 묶음 (stem, layer1, layer2)만 빌려 얼린다. 뒤쪽 layer3, layer4는 처음 data (ImageNet 사진)의 물체에 맞춰져 있어서 빼낸다.\nlayer2의 출력 128 channel을 channel마다 평균 → 숫자 128개 → 새 head 128 × 10 + 10 = ${commas(T)}개만 학습.`,
      `Little data, different → borrow and freeze only the early groups (stem, layer1, layer2). The late layer3 and layer4 are tuned to the objects of the first data (ImageNet photos), so they are removed.\nLayer2's 128 output channels are averaged per channel → 128 numbers → only the new head, 128 × 10 + 10 = ${commas(T)} parameters, is trained.`),
    ms: tr(`data 많고 비슷함 → 빌린 weight에서 시작해 전체를 fine-tune (작은 learning rate). 학습하는 parameter ${commas(T)}개 모두.\nlabel이 많으니 parameter를 다 학습해도 overfitting 걱정이 적다 (5장).`,
      `Much data, similar → start from the borrowed weights and fine-tune everything (small learning rate). All ${commas(T)} parameters are trained.\nWith many labels, training every parameter carries little risk of overfitting (chapter 5).`),
    md: tr(`data 많고 다름 → 처음부터 (무작위 weight에서) 학습해도 된다. 그래도 빌린 weight에서 시작하면 대개 더 빨리 좋아진다. 학습하는 parameter ${commas(T)}개 모두.`,
      `Much data, different → training from scratch (random weights) is possible. Starting from the borrowed weights still usually gets good faster. All ${commas(T)} parameters are trained.`)
  }[S1.c];
  $("r1").textContent = msg;
}
bindSeg("g1c", v => { S1.c = v; upd1(); });

/* ================= 3절 둘째 그림: parameter는 어디에 있나 (2026-12-24) =================
   Section 3, second figure: where the parameters are (2026-12-24)
   막대 하나 = weight가 있는 layer 하나 (높이 = parameter 수). 고른 layer의 계산식을 읽기 칸에 쓴다
   One bar = one layer with weights (height = parameter count). The readout gives the formula of the chosen layer */
const S3b = { net: "VGG-16", i: 13, lay: null };
const big3 = L => L.reduce((b, l, i) => (l.p > L[b].p ? i : b), 0);
const F3b = fig("cv3b", w => (w >= 600 ? 300 : 330), (ctx, w, h, c) => {
  const L = ARCH[S3b.net], tot = sumP(L), conv = sumP(L.filter(l => l.kind !== "fc")), mx = Math.max(...L.map(l => l.p));
  panelTitle(ctx, c, tr(`${S3b.net}: parameter ${commas(tot)}개`, `${S3b.net}: ${commas(tot)} parameters`), 12, 18);
  // 위 띠: conv 몫과 fc 몫 / top strip: conv share and fc share
  const sx = 12, sw = w - 24, sy = 30, fw = sw * conv / tot;
  ctx.fillStyle = c.sig; ctx.globalAlpha = 0.8; ctx.fillRect(sx, sy, fw, 14); ctx.fillStyle = c.miss; ctx.fillRect(sx + fw, sy, sw - fw, 14); ctx.globalAlpha = 1;
  const lc = `conv ${share(conv, tot)}`, lf = `fc ${share(tot - conv, tot)}`;
  txt(ctx, lc, sx, sy + 28, { color: c.sig, size: 11, w: "700" });
  txt(ctx, lf, sx + sw, sy + 28, { color: c.miss, size: 11, w: "700", align: "right" });
  // y축 끝과 눈금 간격: VGG-16 110M (25M), AlexNet 40M (10M), ResNet-18 2.5M (0.5M)
  // y-axis top and tick step: VGG-16 110M (25M), AlexNet 40M (10M), ResNet-18 2.5M (0.5M)
  const u = mx > 2e7 ? 1e7 : 5e5, top = Math.ceil(mx / u) * u, ystep = (top > 6e7 ? 2.5e7 : top > 2e7 ? 1e7 : top > 4e6 ? 1e6 : 5e5) / 1e6;
  const B = { l: 52, t: 84, w: w - 66, h: h - 126 };
  const yt = []; for (let k = 0; k * ystep <= top / 1e6 + 1e-9; k++) yt.push([k * ystep * 1e6, +(k * ystep).toFixed(1) + "M"]);
  const A = axes(ctx, c, B, [0, L.length], [0, top], { yt, xt: [] });
  const bw = B.w / L.length;
  S3b.lay = { B, bw, n: L.length };
  L.forEach((l, i) => {
    const x = B.l + i * bw + bw * 0.15, wd = Math.max(2, bw * 0.7), y = A.Y(l.p), col = l.kind === "fc" ? c.miss : l.kind === "short" ? c.muted : c.sig;
    ctx.fillStyle = col; ctx.globalAlpha = i === S3b.i ? 0.95 : 0.6; ctx.fillRect(x, y, wd, Math.max(1, B.t + B.h - y)); ctx.globalAlpha = 1;
    if (i === S3b.i) { ctx.strokeStyle = c.ink; ctx.lineWidth = 2; ctx.strokeRect(x - 1.5, Math.min(y, B.t + B.h - 3) - 1.5, wd + 3, Math.max(4, B.t + B.h - y) + 3); }
    if (l.kind === "fc" || bw >= 34) txt(ctx, l.kind === "fc" ? l.n : String(i + 1), x + wd / 2, B.t + B.h + 14, { color: l.kind === "fc" ? c.miss : c.muted, size: 10, mono: true, align: "center" });
  });
  const sel = L[S3b.i], xs = B.l + S3b.i * bw + bw / 2, ys = A.Y(sel.p) - 8, lab = `${sel.n}: ${commas(sel.p)}`;
  const lw = textW(ctx, lab, 11, "700") + 8;
  txtBg(ctx, c, lab, clamp(xs - lw / 2, B.l + 2, B.l + B.w - lw), Math.max(B.t + 10, ys), { color: c.ink, size: 11, w: "700" });
  txt(ctx, tr("가로: layer 순서 (입력 → 출력)", "across: layer order (input → output)"), B.l + B.w, B.t + B.h + 30, { color: c.muted, size: 10.5, align: "right" });
});
function formula3(l) {
  if (l.kind === "fc") return tr(`fc, 입력 ${commas(l.ci)}${l.inNote && l.inNote !== String(l.ci) ? ` (= ${l.inNote})` : ""} → 출력 ${commas(l.co)}: ${commas(l.ci)} × ${commas(l.co)} + ${commas(l.co)} = ${commas(l.p)}`,
    `fc, ${commas(l.ci)} inputs${l.inNote && l.inNote !== String(l.ci) ? ` (= ${l.inNote})` : ""} → ${commas(l.co)} outputs: ${commas(l.ci)} × ${commas(l.co)} + ${commas(l.co)} = ${commas(l.p)}`);
  const kk = `${l.k} × ${l.k} × ${l.ci} × ${l.co}`;
  if (l.bn) return tr(`${l.kind === "short" ? "shortcut " : ""}${l.k}×${l.k} conv, ${l.ci} → ${l.co} channel, bias 없음: ${kk} = ${commas(l.k * l.k * l.ci * l.co)}\n+ 뒤의 batch norm (channel마다 크기를 맞추는 숫자 2개) 2 × ${l.co} = ${commas(2 * l.co)} → 합 ${commas(l.p)}`,
    `${l.kind === "short" ? "shortcut " : ""}${l.k}×${l.k} conv, ${l.ci} → ${l.co} channels, no bias: ${kk} = ${commas(l.k * l.k * l.ci * l.co)}\n+ the batch norm after it (2 numbers per channel that rescale it) 2 × ${l.co} = ${commas(2 * l.co)} → total ${commas(l.p)}`);
  return tr(`${l.k}×${l.k} conv, ${l.ci} → ${l.co} channel: ${kk} + ${l.co} (bias) = ${commas(l.p)}`, `${l.k}×${l.k} conv, ${l.ci} → ${l.co} channels: ${kk} + ${l.co} (bias) = ${commas(l.p)}`);
}
function upd3b() {
  const L = ARCH[S3b.net], el = $("i3l");
  el.max = L.length; el.value = S3b.i + 1; $("o3l").textContent = L[S3b.i].n;
  paint(F3b);
  const l = L[S3b.i], tot = sumP(L);
  $("r3b").textContent = tr(`layer ${S3b.i + 1} / ${L.length} = ${l.n}. ${formula3(l)}개 (전체의 ${share(l.p, tot)})`,
    `layer ${S3b.i + 1} of ${L.length} = ${l.n}. ${formula3(l)} parameters (${share(l.p, tot)} of all)`);
}
bindSeg("g3n", v => { S3b.net = v; S3b.i = big3(ARCH[v]); upd3b(); });
bindRange("i3l", "o3l", v => ARCH[S3b.net][Math.min(v, ARCH[S3b.net].length) - 1].n, v => { S3b.i = Math.min(v, ARCH[S3b.net].length) - 1; upd3b(); });
F3b.cv.addEventListener("click", ev => {
  const Q = S3b.lay; if (!Q) return; const r = F3b.cv.getBoundingClientRect(), i = Math.floor((ev.clientX - r.left - Q.B.l) / Q.bw);
  if (i >= 0 && i < Q.n) { S3b.i = i; upd3b(); }
});

/* ================= 4절 둘째 그림: 입력 크기에 따라 feature map이 얼마나 작아지나 (2026-12-24) =================
   Section 4, second figure: how small the feature maps get for each input size (2026-12-24)
   11장 3절의 출력 크기 공식 O = ⌊(N + 2P − K)/S⌋ + 1을 ResNet-18의 stride 2 다섯 곳에 차례로 쓴다
   Apply chapter 11's output-size formula O = ⌊(N + 2P − K)/S⌋ + 1 at ResNet-18's five stride-2 places in turn */
const S4b = { n: 224 };
const out4 = (n, k, s, p) => Math.floor((n + 2 * p - k) / s) + 1;
function sizes4(n) {
  const a = out4(n, 7, 2, 3), b = out4(a, 3, 2, 1), l2 = out4(b, 3, 2, 1), l3 = out4(l2, 3, 2, 1), l4 = out4(l3, 3, 2, 1);
  return [n, a, b, b, l2, l3, l4];
}
const ST4 = [["입력", "input", 3], ["conv1", "conv1", 64], ["max pool", "max pool", 64], ["layer1", "layer1", 64], ["layer2", "layer2", 128], ["layer3", "layer3", 256], ["layer4", "layer4", 512]];
const F4b = fig("cv4b", w => (w >= 640 ? 206 : 484), (ctx, w, h, c) => {
  const wide = w >= 640, S = sizes4(S4b.n);
  panelTitle(ctx, c, tr(`ResNet-18에 ${S4b.n}×${S4b.n} 사진을 넣으면`, `A ${S4b.n}×${S4b.n} picture into ResNet-18`), 12, 18);
  const n = ST4.length, per = wide ? n : 4, cw = wide ? (w - 24 - 150) / n : (w - 24) / per, maxS = Math.min(wide ? 86 : 74, cw - 14), rowH = maxS + 62;
  S.forEach((s, i) => {
    const col = i % per, row = Math.floor(i / per), cx = 12 + col * cw + cw / 2, y0 = 34 + row * rowH, side = Math.max(2, maxS * s / 224);
    const x = cx - side / 2, y = y0 + (maxS - side) / 2;
    ctx.fillStyle = i ? c.sigwash : c.okwash; ctx.fillRect(x, y, side, side);
    ctx.strokeStyle = i ? c.sig : c.ok; ctx.lineWidth = 1.2; ctx.strokeRect(x + 0.5, y + 0.5, side - 1, side - 1);
    txt(ctx, `${s}×${s}`, cx, y0 + maxS + 16, { color: c.ink, size: 11.5, mono: true, w: "600", align: "center" });
    txt(ctx, tr(ST4[i][0], ST4[i][1]), cx, y0 + maxS + 31, { color: c.muted, size: 10.5, align: "center" });
    txt(ctx, i ? tr(`${ST4[i][2]} channel`, `${ST4[i][2]} channels`) : tr("RGB 3 channel", "RGB, 3 channels"), cx, y0 + maxS + 45, { color: c.muted, size: 10, align: "center" });
    if (i < n - 1 && col < per - 1) arrowS(ctx, cx + maxS / 2 + 2, y0 + maxS / 2, cx + cw - maxS / 2 - 2, y0 + maxS / 2, c.muted, 1.2, 4);
  });
  // 마지막 feature map을 크게: 칸 하나 = "자리" 하나 / the last feature map enlarged: its cells are the "positions"
  const m = S[S.length - 1], zs = wide ? 112 : 96, zx = wide ? w - 12 - 140 : 12, zy = wide ? 34 : 34 + 2 * rowH + 14;
  const zt = tr(`layer4 출력 ${m}×${m} = ${m * m}칸`, `layer4 output ${m}×${m} = ${m * m} cell${m > 1 ? "s" : ""}`);
  txt(ctx, zt, Math.min(zx, w - 6 - textW(ctx, zt, 11.5, "700")), zy - 4, { color: c.vio, size: 11.5, w: "700" });
  const cell = zs / m;
  for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) {
    ctx.fillStyle = c.vio; ctx.globalAlpha = 0.12 + 0.5 * ((i + j) % 2); ctx.fillRect(zx + j * cell, zy + 6 + i * cell, cell, cell); ctx.globalAlpha = 1;
  }
  ctx.strokeStyle = c.vio; ctx.lineWidth = 1.2; ctx.strokeRect(zx + 0.5, zy + 6.5, zs - 1, zs - 1);
  txt(ctx, tr("칸마다 channel 512개", "512 channels per cell"), zx, zy + zs + 22, { color: c.muted, size: 10.5 });
  txt(ctx, tr("→ 칸 평균 → 숫자 512개 → fc", "→ mean over cells → 512 → fc"), zx, zy + zs + 36, { color: c.muted, size: 10.5 });
});
function upd4b() {
  paint(F4b);
  const S = sizes4(S4b.n), n = S4b.n, a = S[1];
  $("r4b").textContent = tr(`${n} → conv1 (K 7, S 2, P 3): ⌊(${n} + 6 − 7)/2⌋ + 1 = ${a} → max pool → ${S[2]} → layer1 ${S[3]} → layer2 ${S[4]} → layer3 ${S[5]} → layer4 ${S[6]}\nstride 2가 다섯 번이라 가로·세로가 약 2⁵ = 32분의 1이 된다. ${n === 32 ? "32×32 그대로면 마지막이 1×1, 한 칸뿐이다. 사진 속 물체도 network가 ImageNet (224×224 사진)에서 본 물체보다 pixel 수로 훨씬 작다. 그래서 키워서 넣는다." : n === 112 ? "112×112는 fine-tune의 계산을 줄이려고 쓴 크기: 마지막이 4×4." : "ImageNet 학습 때와 같은 224×224: 마지막이 7×7, network가 배울 때 본 크기다."}`,
    `${n} → conv1 (K 7, S 2, P 3): ⌊(${n} + 6 − 7)/2⌋ + 1 = ${a} → max pool → ${S[2]} → layer1 ${S[3]} → layer2 ${S[4]} → layer3 ${S[5]} → layer4 ${S[6]}\nFive stride-2 steps shrink width and height by about 2⁵ = 32. ${n === 32 ? "At 32×32 as it is, the end is 1×1, a single cell. The objects in the picture are also far smaller, in pixels, than the objects the network saw on ImageNet (224×224 pictures). So the pictures are enlarged first." : n === 112 ? "112×112 is the size used for fine-tuning to save compute: the end is 4×4." : "224×224, the size used for ImageNet training: the end is 7×7, the scale the network learned at."}`);
}
bindSeg("g4s", v => { S4b.n = +v; upd4b(); });

// 처음 그리기
// First paint
upd1(); upd2(); upd3(); upd3b(); paint(F4); upd4b(); paint(F5); upd6(); upd7();
repaintAll();
