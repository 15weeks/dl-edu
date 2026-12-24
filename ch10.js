/* 10장 그림과 조작. 한글판(ch10-autoencoders-KR.html)과 영어판(ch10-autoencoders.html)이 같이 쓴다
   Chapter 10 figures and interactions, shared by the Korean and English pages
   학습한 autoencoder weight와 결과는 assets/data/ch10_data.js (tools/ch10_numbers.py가 만든다)
   The trained autoencoder weights and results live in assets/data/ch10_data.js (made by tools/ch10_numbers.py) */
"use strict";

const D10 = CH10_DATA;
const b64bytes = s => Uint8Array.from(atob(s), ch => ch.charCodeAt(0));
function deq(d) { const q = new Int8Array(b64bytes(d.q).buffer), [r, c] = d.shape; return Array.from({ length: r }, (_, i) => Array.from({ length: c }, (_, j) => q[i * c + j] * d.s)); }
const layers = P => P.map(L => ({ W: deq(L.W), b: L.b }));
const lin = (L, x) => L.W.map((row, j) => row.reduce((s, w, i) => s + w * x[i], L.b[j]));
const relu = v => v.map(a => (a > 0 ? a : 0)), sigv = v => v.map(a => 1 / (1 + Math.exp(-a)));
const ENC = layers(D10.dae.enc), DEC = layers(D10.dae.dec), DEC2 = layers(D10.latent.dec);
const encode = x => relu(lin(ENC[1], relu(lin(ENC[0], x))));
const decode = z => sigv(lin(DEC[1], relu(lin(DEC[0], z))));
const decode2 = z => sigv(lin(DEC2[1], relu(lin(DEC2[0], z))));
const SX = b64bytes(D10.samples.x), SY = D10.samples.y, SZ = D10.samples.z, NS = SY.length;
const samp = i => Array.from(SX.subarray(i * 196, (i + 1) * 196), v => v / 255);
const mseOf = (a, b) => meanOf(a.map((v, i) => (v - b[i]) ** 2));
// 숫자 10개의 색 (밝은 화면, 어두운 화면 따로)
// Colours for the 10 digits (separately for light and dark screens)
const HUE10 = [210, 25, 140, 0, 270, 45, 180, 330, 95, 300];
const digitCol = (c, d) => { const dark = rgb(c.bg).reduce((s, v) => s + v, 0) < 380; return `hsl(${HUE10[d]}, ${dark ? 60 : 65}%, ${dark ? 66 : 42}%)`; };

/* ================= 1절 / Section 1 ================= */
// 원래 숫자, 16개 숫자로 줄인 code, 다시 푼 숫자
// The original digit, the code shrunk to 16 numbers, and the rebuilt digit
const S1 = { start: 0 };
const F1 = fig("cv1", w => (w >= 640 ? 300 : 600), (ctx, w, h, c) => {
  const n = w >= 640 ? 6 : 3, rowsets = w >= 640 ? 1 : 2, LM = 86, colW = (w - LM - 6) / n, cell = Math.min(6.5, (colW - 14) / 14);
  for (let set = 0; set < rowsets; set++) for (let k = 0; k < n; k++) {
    const i = (S1.start + set * n + k) % NS, x = samp(i), z = encode(x), r = decode(z), x0 = LM + k * colW + (colW - 14 * cell) / 2, y0 = 26 + set * 290;
    drawImg(ctx, c, x, 14, 14, x0, y0, cell);
    const bw = 14 * cell / 16, zmax = Math.max(1e-6, ...z), by = y0 + 14 * cell + 14, bh = 40;
    z.forEach((v, j) => { const hh = v / zmax * bh; ctx.fillStyle = c.vio; ctx.globalAlpha = 0.75; ctx.fillRect(x0 + j * bw + 0.5, by + bh - hh, bw - 1, hh); ctx.globalAlpha = 1; });
    ctx.strokeStyle = c.line; ctx.strokeRect(x0 - 0.5, by - 0.5, 14 * cell + 1, bh + 1);
    drawImg(ctx, c, r, 14, 14, x0, by + bh + 14, cell);
    txt(ctx, `MSE ${fx(mseOf(x, r), 3)}`, x0 + 7 * cell, by + bh + 14 + 14 * cell + 15, { color: c.muted, size: 10.5, mono: true, align: "center" });
    if (k === 0) {
      txt(ctx, tr("원래 (196)", "original (196)"), x0 - 6, y0 + 7 * cell, { color: c.ink, size: 10.5, align: "right" });
      txt(ctx, tr("code (16)", "code (16)"), x0 - 6, by + bh / 2 + 4, { color: c.vio, size: 10.5, align: "right", w: "700" });
      txt(ctx, tr("복원 (196)", "rebuilt (196)"), x0 - 6, by + bh + 14 + 7 * cell, { color: c.ink, size: 10.5, align: "right" });
    }
  }
});
function upd1() { paint(F1); $("r1").textContent = tr(`숫자 196개 → code 16개(보라 막대) → 다시 196개. 시험 10,000장 평균 복원 오차 MSE ${D10.dae.mse} (pixel 0~1).\nnetwork 196-64-16-64-196, parameter 27,476개. 정답 label 없이 깨끗한 원래 그림을 정답으로 학습했다 (이 network는 2절의 denoising 학습도 함께 했다).`,
  `196 numbers → a 16-number code (violet bars) → 196 again. Mean rebuild error over 10,000 test images: MSE ${D10.dae.mse} (pixels 0–1).\nNetwork 196-64-16-64-196, 27,476 parameters. Trained with no labels, the clean original as the target (this network also had the denoising training of section 2).`); }
$("b1next").addEventListener("click", () => { S1.start = (S1.start + 7) % NS; upd1(); });

/* ================= 2절 / Section 2 ================= */
// noise 넣기: 같은 noise 무늬에 크기만 바꾼다
// Adding noise: one fixed noise pattern, only its size changes
const S2 = { s: 0.4, i: 9 };
const NOISE = (() => { const r = makeRng(77); return Array.from({ length: NS }, () => Array.from({ length: 196 }, () => r.n())); })();
const noisy2 = () => samp(S2.i).map((v, j) => clamp(v + S2.s * NOISE[S2.i][j], 0, 1));
const F2 = fig("cv2", w => (w >= 560 ? 200 : 420), (ctx, w, h, c) => {
  const wide = w >= 560, cell = wide ? Math.min(9, (w - 120) / 42) : Math.min(9, (w - 40) / 28), x = samp(S2.i), xn = noisy2(), r = decode(encode(xn));
  [[xn, tr(`noise 넣은 입력 (크기 ${fx(S2.s, 2)})`, `noisy input (size ${fx(S2.s, 2)})`)], [r, tr("autoencoder 출력", "autoencoder output")], [x, tr("원래 (정답)", "original (target)")]].forEach(([img, name], k) => {
    const x0 = wide ? 16 + k * (14 * cell + 50) : 16 + (k % 2) * (14 * cell + 30), y0 = wide ? 30 : 30 + Math.floor(k / 2) * (14 * cell + 40);
    panelTitle(ctx, c, name, x0, y0 - 10); drawImg(ctx, c, img, 14, 14, x0, y0, cell);
    if (wide && k === 0) arrowS(ctx, x0 + 14 * cell + 10, y0 + 7 * cell, x0 + 14 * cell + 40, y0 + 7 * cell, c.muted, 1.6, 7);
  });
});
function upd2() {
  paint(F2);
  const x = samp(S2.i), xn = noisy2(), r = decode(encode(xn));
  $("r2").textContent = tr(`noise 넣은 입력과 원래의 MSE ${fx(mseOf(xn, x), 4)} → autoencoder 출력과 원래의 MSE ${fx(mseOf(r, x), 4)}`, `MSE of the noisy input vs the original ${fx(mseOf(xn, x), 4)} → MSE of the autoencoder output vs the original ${fx(mseOf(r, x), 4)}`);
}
bindRange("i2s", "o2s", v => fx(v, 2), v => { S2.s = v; upd2(); });
$("b2next").addEventListener("click", () => { S2.i = (S2.i + 5) % NS; upd2(); });

/* ================= 3절 / Section 3 ================= */
// bottleneck 크기 1~64: 복원 오차와 복원 모습 (PyTorch로 미리 학습)
// Bottleneck size 1 to 64: rebuild error and rebuilt pictures (trained in advance in PyTorch)
const BN = D10.bottleneck, BO = b64bytes(BN.orig), BR = BN.recs.map(b64bytes);
// 고른 k (BN.sizes의 번호)를 곡선과 격자에서 함께 표시한다 (2026-12-24)
// The chosen k (an index into BN.sizes) is marked on both the curve and the grid (2026-12-24)
const S3 = { k: 4, timer: 0 };
const F3 = fig("cv3", w => (w >= 640 ? 300 : 560), (ctx, w, h, c) => {
  const wide = w >= 640, B = wide ? { l: 52, t: 30, w: w * 0.38 - 60, h: h - 74 } : { l: 52, t: 30, w: w - 66, h: 200 }, lx = Math.log2;
  const A = axes(ctx, c, B, [-0.3, 6.3], [0, 0.045], { xt: BN.sizes.map(s => [lx(s), String(s)]), yt: [0, 0.01, 0.02, 0.03, 0.04], xlabel: tr("bottleneck unit 수 k", "bottleneck units k") });
  panelTitle(ctx, c, tr("복원 오차 (MSE)", "Rebuild error (MSE)"), B.l, 16);
  const kx = A.X(lx(BN.sizes[S3.k])), ky = A.Y(BN.mse[S3.k]);
  line(ctx, [[kx, B.t], [kx, B.t + B.h]], c.miss, 1.3, [4, 3]);
  line(ctx, BN.sizes.map((s, i) => [A.X(lx(s)), A.Y(BN.mse[i])]), c.fa, 2.2); BN.sizes.forEach((s, i) => dot(ctx, A.X(lx(s)), A.Y(BN.mse[i]), 3.2, c.fa));
  dot(ctx, kx, ky, 6, c.bg, c.miss);
  txtBg(ctx, c, `k = ${BN.sizes[S3.k]}: ${fx(BN.mse[S3.k], 4)}`, clamp(kx + 10, B.l + 4, B.l + B.w - 96), ky > B.t + 34 ? ky - 16 : ky + 22, { color: c.miss, size: 11.5, w: "700", mono: true });
  const gx = wide ? w * 0.38 + 20 : 16, gy = wide ? 52 : B.t + B.h + 84, cols = BN.sizes.length + 1, cell = Math.min(4.6, (w - gx - 20) / cols / 15.5);
  panelTitle(ctx, c, tr("복원 모습 (열 = bottleneck 크기 k)", "Rebuilt digits (column = bottleneck size k)"), gx, gy - 30);
  txt(ctx, tr("원래", "orig."), gx + 7 * cell, gy - 8, { color: c.ink, size: 10.5, align: "center", w: "700" });
  BN.sizes.forEach((s, k) => txt(ctx, String(s), gx + (k + 1) * 15.5 * cell + 7 * cell, gy - 8, { color: k === S3.k ? c.miss : c.muted, size: 10.5, align: "center", mono: true, w: k === S3.k ? "700" : "400" }));
  rrect(ctx, gx + (S3.k + 1) * 15.5 * cell - 4, gy - 4, 14 * cell + 8, 3 * (14 * cell + 10) - 2, 5, null, c.miss, 1.8);
  for (let r = 0; r < 3; r++) {
    const y = gy + r * (14 * cell + 10);
    drawImg(ctx, c, Array.from(BO.subarray(r * 196, (r + 1) * 196), v => v / 255), 14, 14, gx, y, cell);
    BR.forEach((R, k) => drawImg(ctx, c, Array.from(R.subarray(r * 196, (r + 1) * 196), v => v / 255), 14, 14, gx + (k + 1) * 15.5 * cell, y, cell));
  }
});
function upd3() {
  paint(F3);
  const i = S3.k, k = BN.sizes[i], m = BN.mse[i], prev = i > 0 ? BN.mse[i - 1] : null;
  document.querySelectorAll("#g3 button[data-v]").forEach(b => b.setAttribute("aria-pressed", +b.dataset.v === i ? "true" : "false"));
  const ratio = String(196 / k);
  $("r3").textContent = tr(`k = ${k}: 그림 196 pixel을 숫자 ${k}개로 줄인다 (196 ÷ ${k} = ${ratio}배). 시험 MSE ${fx(m, 5)}.\n${prev === null ? "code 값 하나로는 어느 숫자인지도 다 담기 어렵다 → 흐릿한 '평균 숫자'에 가깝다." : `k = ${BN.sizes[i - 1]} → ${k} (두 배): 오차가 ${fx(prev - m, 5)} 줄었다.${i >= 5 ? " 두 배로 늘려도 조금밖에 안 준다." : ""}`}`,
    `k = ${k}: the 196-pixel picture is squeezed into ${k} number${k > 1 ? "s" : ""} (196 ÷ ${k} = ${ratio} times smaller). Test MSE ${fx(m, 5)}.\n${prev === null ? "One number can hardly even say which digit it is → close to a blurry 'average digit'." : `k = ${BN.sizes[i - 1]} → ${k} (doubled): the error fell by ${fx(prev - m, 5)}.${i >= 5 ? " Doubling now helps only a little." : ""}`}`);
}
bindSeg("g3", v => { stopRun(S3); S3.k = +v; upd3(); });
$("b3play").addEventListener("click", () => { S3.k = 0; upd3(); runSteps(S3, BN.sizes.length - 1, () => { S3.k++; upd3(); }, 750); });

/* ================= 4절 / Section 4 ================= */
// 가린 부분 복원: 몇 줄을 가리고 넣으면 나머지를 보고 채운다
// Restoring a hidden part: hide some rows, and the network fills them in from the rest
const S4 = { r0: 5, hgt: 4, i: 37 };
const occl = () => samp(S4.i).map((v, j) => { const row = Math.floor(j / 14); return row >= S4.r0 && row < S4.r0 + S4.hgt ? 0 : v; });
const F4 = fig("cv4", w => (w >= 560 ? 200 : 420), (ctx, w, h, c) => {
  const wide = w >= 560, cell = wide ? Math.min(9, (w - 120) / 42) : Math.min(9, (w - 40) / 28), x = samp(S4.i), xo = occl(), r = decode(encode(xo));
  [[xo, tr("가린 입력", "input with rows hidden")], [r, tr("autoencoder 출력", "autoencoder output")], [x, tr("원래", "original")]].forEach(([img, name], k) => {
    const x0 = wide ? 16 + k * (14 * cell + 50) : 16 + (k % 2) * (14 * cell + 30), y0 = wide ? 30 : 30 + Math.floor(k / 2) * (14 * cell + 40);
    panelTitle(ctx, c, name, x0, y0 - 10); drawImg(ctx, c, img, 14, 14, x0, y0, cell);
    if (k === 0) { ctx.save(); ctx.strokeStyle = c.fa; ctx.lineWidth = 1.6; ctx.setLineDash([4, 3]); ctx.strokeRect(x0, y0 + S4.r0 * cell, 14 * cell, S4.hgt * cell); ctx.restore(); }
    if (wide && k === 0) arrowS(ctx, x0 + 14 * cell + 10, y0 + 7 * cell, x0 + 14 * cell + 40, y0 + 7 * cell, c.muted, 1.6, 7);
  });
});
function upd4() {
  paint(F4);
  const x = samp(S4.i), xo = occl(), r = decode(encode(xo));
  $("r4").textContent = tr(`${S4.r0 + 1}~${Math.min(14, S4.r0 + S4.hgt)}째 줄을 가림: 가린 입력의 MSE ${fx(mseOf(xo, x), 4)} → 복원 ${fx(mseOf(r, x), 4)}`, `rows ${S4.r0 + 1}–${Math.min(14, S4.r0 + S4.hgt)} hidden: MSE of the hidden input ${fx(mseOf(xo, x), 4)} → restored ${fx(mseOf(r, x), 4)}`);
}
bindRange("i4r", "o4r", v => String(v + 1), v => { S4.r0 = v; upd4(); });
bindRange("i4h", "o4h", v => String(v), v => { S4.hgt = v; upd4(); });
$("b4next").addEventListener("click", () => { S4.i = (S4.i + 5) % NS; upd4(); });

/* ================= 5절 / Section 5 ================= */
// latent 공간: code 2개짜리 autoencoder. 시험 숫자 1000개의 자리, 누르면 그 자리를 decoder가 그린다
// Latent space: an autoencoder with a 2-number code. Where 1000 test digits land; click anywhere and the decoder draws that spot
// 보이는 범위 = 1~99 percentile (멀리 떨어진 몇 점 때문에 무리가 한쪽에 몰리지 않게)
// Visible range = 1st to 99th percentile (so a few far-off points do not squeeze the groups into a corner)
const LT = D10.latent, pct = (a, q) => { const b = [...a].sort((u, v) => u - v); return b[Math.round(q * (b.length - 1))]; };
const ZX0 = pct(LT.z.map(p => p[0]), 0.01), ZX1 = pct(LT.z.map(p => p[0]), 0.99), ZY0 = pct(LT.z.map(p => p[1]), 0.01), ZY1 = pct(LT.z.map(p => p[1]), 0.99);
const PX = 0.06 * (ZX1 - ZX0), PY = 0.06 * (ZY1 - ZY0);
const centre = d => { const pts = LT.z.filter((_, i) => LT.y[i] === d); return [meanOf(pts.map(p => p[0])), meanOf(pts.map(p => p[1]))]; };
const S5 = { z: centre(0), lay: null };
function latentMap(ctx, c, B, extra) {
  rrect(ctx, B.l, B.t, B.w, B.h, 6, c.bg, c.line);
  const X = v => B.l + (v - ZX0 + PX) / (ZX1 - ZX0 + 2 * PX) * B.w, Y = v => B.t + B.h - (v - ZY0 + PY) / (ZY1 - ZY0 + 2 * PY) * B.h;
  clipBox(ctx, B);
  LT.z.forEach((p, i) => { ctx.globalAlpha = 0.7; dot(ctx, X(p[0]), Y(p[1]), 2.4, digitCol(c, LT.y[i])); }); ctx.globalAlpha = 1;
  for (let d = 0; d < 10; d++) { const [mx, my] = centre(d); txtBg(ctx, c, String(d), X(mx), Y(my) + 5, { color: digitCol(c, d), size: 14, w: "700", align: "center" }); }
  if (extra) extra(X, Y);
  ctx.restore();
  return { X, Y, inv: (px, py) => [ZX0 - PX + (px - B.l) / B.w * (ZX1 - ZX0 + 2 * PX), ZY0 - PY + (B.t + B.h - py) / B.h * (ZY1 - ZY0 + 2 * PY)] };
}
const F5 = fig("cv5", w => (w >= 600 ? 340 : 600), (ctx, w, h, c) => {
  const wide = w >= 600, side = wide ? h - 40 : Math.min(w - 32, 360), B = { l: 16, t: 28, w: side, h: side };
  panelTitle(ctx, c, tr("latent 공간: 시험 숫자 1000개의 code (z₁, z₂)", "Latent space: codes (z₁, z₂) of 1000 test digits"), B.l, 16);
  const M = latentMap(ctx, c, B, (X, Y) => { const px = X(S5.z[0]), py = Y(S5.z[1]); line(ctx, [[px - 9, py], [px + 9, py]], c.ink, 2.2); line(ctx, [[px, py - 9], [px, py + 9]], c.ink, 2.2); });
  S5.lay = { B, inv: M.inv };
  const cell = wide ? Math.min(12, (w - side - 70) / 14) : 10, x0 = wide ? B.l + side + 40 : 16, y0 = wide ? 60 : B.t + side + 40;
  panelTitle(ctx, c, tr(`+ 자리를 decoder가 그린 것`, `what the decoder draws at +`), x0, y0 - 12);
  drawImg(ctx, c, decode2(S5.z), 14, 14, x0, y0, cell);
  txt(ctx, `z ≈ (${fx(S5.z[0], 1)}, ${fx(S5.z[1], 1)})`, x0, y0 + 14 * cell + 18, { color: c.muted, size: 11.5, mono: true });
});
// + 자리에서 가장 가까운 시험 code의 숫자 (보이는 네모를 0~1로 맞춘 거리로 잰다) (2026-12-24)
// The digit of the test code nearest to + (distance measured with the visible square scaled to 0–1) (2026-12-24)
function nearest5(z) {
  const sx = ZX1 - ZX0 + 2 * PX, sy = ZY1 - ZY0 + 2 * PY; let best = 0, bd = Infinity;
  LT.z.forEach((p, i) => { const d = ((p[0] - z[0]) / sx) ** 2 + ((p[1] - z[1]) / sy) ** 2; if (d < bd) { bd = d; best = i; } });
  return { d: LT.y[best], dist: Math.sqrt(bd) };
}
function upd5() {
  paint(F5);
  const nb = nearest5(S5.z), far = nb.dist > 0.05;
  $("r5").textContent = tr(`z ≈ (${fx(S5.z[0], 2)}, ${fx(S5.z[1], 2)}): 숫자 2개만으로 196 pixel 그림 하나를 그린다.\n가장 가까운 시험 그림의 code: 숫자 ${nb.d}${far ? " (그래도 멀다: 학습 때 code가 없던 빈 곳)" : ""}. 같은 숫자는 모여 있고, 무리 사이를 지나면 그림이 서서히 바뀐다.`,
    `z ≈ (${fx(S5.z[0], 2)}, ${fx(S5.z[1], 2)}): two numbers are enough to draw a 196-pixel picture.\nNearest test picture's code: digit ${nb.d}${far ? " (still far away: an empty spot where no training code landed)" : ""}. Digits of the same kind gather together, and moving between groups changes the picture gradually.`);
}
dragOn(F5, (px, py) => { const L = S5.lay; return L && px >= L.B.l && px <= L.B.l + L.B.w && py >= L.B.t && py <= L.B.t + L.B.h ? 1 : null; }, (k, px, py) => { S5.z = S5.lay.inv(px, py); upd5(); });

/* ================= 7절 / Section 7 ================= */
// latent 공간에서 두 숫자 사이를 곧게 걸으며 decoder로 그린다. 무작위 점은 빈 곳일 수 있다
// Walk in a straight line between two digits in latent space and draw with the decoder. A random point may land in an empty region
const S7 = { a: 4, b: 28, rand: null, seed: 3 };
const F7 = fig("cv7", w => (w >= 600 ? 300 : 520), (ctx, w, h, c) => {
  const wide = w >= 600, side = wide ? 240 : Math.min(w - 32, 260), B = { l: 16, t: 28, w: side, h: side }, za = SZ[S7.a], zb = SZ[S7.b];
  panelTitle(ctx, c, tr("latent 공간의 직선", "A straight line in latent space"), B.l, 16);
  latentMap(ctx, c, B, (X, Y) => {
    line(ctx, [[X(za[0]), Y(za[1])], [X(zb[0]), Y(zb[1])]], c.ink, 2.2); dot(ctx, X(za[0]), Y(za[1]), 6, c.ink, c.bg); dot(ctx, X(zb[0]), Y(zb[1]), 6, c.ink, c.bg);
    if (S7.rand) S7.rand.forEach(z => { line(ctx, [[X(z[0]) - 5, Y(z[1]) - 5], [X(z[0]) + 5, Y(z[1]) + 5]], c.fa, 2); line(ctx, [[X(z[0]) - 5, Y(z[1]) + 5], [X(z[0]) + 5, Y(z[1]) - 5]], c.fa, 2); });
  });
  const x0 = wide ? B.l + side + 30 : 16, y0 = wide ? 50 : B.t + side + 40, n = 9, cell = Math.min(5.5, (w - x0 - 20) / n / 15.5);
  panelTitle(ctx, c, tr(`${SY[S7.a]}에서 ${SY[S7.b]}까지 그림 9장 (t = 0, 1/8, …, 1)`, `From ${SY[S7.a]} to ${SY[S7.b]}: 9 pictures (t = 0, 1/8, …, 1)`), x0, y0 - 12);
  for (let k = 0; k < n; k++) { const t = k / (n - 1), z = [za[0] + (zb[0] - za[0]) * t, za[1] + (zb[1] - za[1]) * t]; drawImg(ctx, c, decode2(z), 14, 14, x0 + k * 15.5 * cell, y0, cell); }
  if (S7.rand) {
    panelTitle(ctx, c, tr("무작위 점 (빨간 ×)을 decoder로", "Random points (red ×) through the decoder"), x0, y0 + 14 * cell + 40);
    S7.rand.forEach((z, k) => drawImg(ctx, c, decode2(z), 14, 14, x0 + k * 15.5 * cell, y0 + 14 * cell + 52, cell));
  }
});
function upd7() { paint(F7); $("r7").textContent = tr(`A = 숫자 ${SY[S7.a]}, B = 숫자 ${SY[S7.b]}. 직선 위의 점을 decoder에 넣으면 한 숫자가 다른 숫자로 서서히 바뀐다.${S7.rand ? "\n무작위 점: 어디에 떨어지든 decoder는 그림을 그린다. 무리 사이에서는 다른 숫자나 섞인 모양이, 무리 바깥에서는 획이 지나치게 굵은 모양이 나오기도 한다. 보통 autoencoder는 latent의 어디에서 뽑아야 하는지 정해 두지 않는다 (15장 VAE가 정한다)." : ""}`, `A = digit ${SY[S7.a]}, B = digit ${SY[S7.b]}. Feeding points along the line to the decoder morphs one digit gradually into the other.${S7.rand ? "\nRandom points: wherever a point lands, the decoder draws something. Between groups it may draw another digit or a blend; outside the groups, strokes that are far too thick. A plain autoencoder never says where in latent space to sample (the VAE of chapter 15 does)." : ""}`); }
$("b7a").addEventListener("click", () => { S7.a = (S7.a + 5) % NS; upd7(); });
$("b7b").addEventListener("click", () => { S7.b = (S7.b + 7) % NS; upd7(); });
$("b7r").addEventListener("click", () => { const r = makeRng(S7.seed++); S7.rand = Array.from({ length: 6 }, () => [ZX0 + r.u() * (ZX1 - ZX0), ZY0 + r.u() * (ZY1 - ZY0)]); upd7(); });

/* ================= 1절 둘째 그림: 한 그림이 196-64-16-64-196을 지나간다 (2026-12-24) =================
   Section 1, second figure: one picture passes through 196-64-16-64-196 (2026-12-24)
   칸 하나 = 값 하나 (진할수록 큼). 숨은 layer를 8×8, 4×4로 늘어놓은 것은 그리기 위한 배치일 뿐 뜻은 없다
   One cell = one value (darker = larger). Laying the hidden units out as 8×8 and 4×4 is only for drawing and carries no meaning */
const S1b = { i: 13, step: 5, timer: 0 };
function pass1b(i) {
  const x = samp(i), h1 = relu(lin(ENC[0], x)), z = relu(lin(ENC[1], h1)), h2 = relu(lin(DEC[0], z)), r = sigv(lin(DEC[1], h2));
  return { x, h1, z, h2, r, err: r.map((v, j) => (v - x[j]) ** 2) };
}
// 배치: 넓으면 다섯 덩어리 + 오차 지도가 한 줄, 좁으면 오차 지도만 아래 줄
// Layout: wide = five blocks + error map in one row; narrow = the error map moves to a second row
function lay1b(w) {
  const wide = w >= 640, N = [14, 8, 4, 8, 14];
  const c = wide ? Math.min(9, (w - 24 - 4 * 34 - 56) / 62) : Math.min(8, (w - 24 - 4 * 22) / 48);
  const G = wide ? Math.min(70, (w - 24 - 62 * c - 56) / 4) : Math.min(40, (w - 24 - 48 * c) / 4);
  const total = 48 * c + 4 * G + (wide ? 56 + 14 * c : 0), x0 = Math.max(12, (w - total) / 2), mid = 46 + 7 * c;
  let x = x0; const bx = N.map(n => { const v = x; x += n * c + G; return v; });
  const ex = wide ? bx[4] + 14 * c + 56 : x0 + 34 * c, ey = wide ? mid - 7 * c : mid + 7 * c + 62;
  return { wide, c, N, bx, mid, ex, ey, h: wide ? mid + 7 * c + 34 : ey + 14 * c + 30 };
}
const F1b = fig("cv1b", w => lay1b(w).h, (ctx, w, h, c) => {
  const L = lay1b(w), P = pass1b(S1b.i), V = [P.x, P.h1, P.z, P.h2, P.r], cs = L.c;
  const names = [[tr("① 입력 x", "① input x"), "196"], [tr("② encoder", "② encoder"), "64"], [tr("③ code z", "③ code z"), "16"], [tr("④ decoder", "④ decoder"), "64"], [tr("⑤ 출력 x̂", "⑤ output x̂"), "196"]];
  // 깔때기: 덩어리 사이를 잇는 사다리꼴 (지나간 곳만 진하게)
  // The funnel: trapezoids joining the blocks (darker once the picture has passed)
  for (let k = 0; k < 4; k++) {
    const a = L.bx[k] + L.N[k] * cs, b = L.bx[k + 1], ha = L.N[k] * cs / 2, hb = L.N[k + 1] * cs / 2;
    ctx.save(); ctx.globalAlpha = S1b.step > k ? 0.9 : 0.35; ctx.fillStyle = k < 2 ? c.sigwash : c.okwash;
    ctx.beginPath(); ctx.moveTo(a, L.mid - ha); ctx.lineTo(b, L.mid - hb); ctx.lineTo(b, L.mid + hb); ctx.lineTo(a, L.mid + ha); ctx.closePath(); ctx.fill(); ctx.restore();
  }
  txt(ctx, tr("encoder: 줄이기", "encoder: shrink"), (L.bx[0] + 14 * cs + L.bx[2]) / 2, L.mid + 7 * cs + 22, { color: c.sig, size: 11, align: "center", w: "600" });
  txt(ctx, tr("decoder: 풀기", "decoder: unpack"), (L.bx[2] + 4 * cs + L.bx[4]) / 2, L.mid + 7 * cs + 22, { color: c.ok, size: 11, align: "center", w: "600" });
  V.forEach((vals, k) => {
    const n = L.N[k], x0 = L.bx[k], y0 = L.mid - n * cs / 2, on = S1b.step >= k, cx = x0 + n * cs / 2;
    txt(ctx, names[k][0], cx, L.mid - 7 * cs - 24, { color: on ? c.ink : c.muted, size: 11, align: "center", w: "700" });
    txt(ctx, names[k][1], cx, L.mid - 7 * cs - 10, { color: c.muted, size: 10.5, align: "center", mono: true });
    if (!on) { ctx.save(); ctx.setLineDash([4, 3]); rrect(ctx, x0, y0, n * cs, n * cs, 3, c.bg, c.line); ctx.restore(); return; }
    if (n === 14) { drawImg(ctx, c, vals, 14, 14, x0, y0, cs); return; }
    const mx = Math.max(1e-9, ...vals), bg = rgb(c.bg), vio = rgb(c.vio);
    vals.forEach((v, j) => { ctx.fillStyle = cssRGB(mixRGB(bg, vio, clamp(v / mx, 0, 1))); ctx.fillRect(x0 + (j % n) * cs + 0.5, y0 + Math.floor(j / n) * cs + 0.5, cs - 1, cs - 1); });
    ctx.strokeStyle = c.vio; ctx.lineWidth = 1; ctx.strokeRect(x0 - 0.5, y0 - 0.5, n * cs + 1, n * cs + 1);
  });
  // ⑥ 오차 지도: pixel마다 (x̂ − x)², 0 ~ 0.25 (차이 0.5)를 흰색 ~ 빨강으로
  // ⑥ Error map: (x̂ − x)² per pixel, 0 to 0.25 (a difference of 0.5) drawn white to red
  const on6 = S1b.step >= 5, ecx = L.ex + 7 * cs;
  txt(ctx, tr("⑥ 오차 (x̂ − x)²", "⑥ error (x̂ − x)²"), ecx, L.ey - 24, { color: on6 ? c.fa : c.muted, size: 11, align: "center", w: "700" });
  txt(ctx, tr("pixel마다", "per pixel"), ecx, L.ey - 10, { color: c.muted, size: 10.5, align: "center" });
  if (on6) {
    const bg = rgb(c.bg), red = rgb(c.fa);
    P.err.forEach((e, j) => { ctx.fillStyle = cssRGB(mixRGB(bg, red, clamp(e / 0.25, 0, 1))); ctx.fillRect(L.ex + (j % 14) * cs, L.ey + Math.floor(j / 14) * cs, Math.ceil(cs), Math.ceil(cs)); });
    ctx.strokeStyle = c.line; ctx.strokeRect(L.ex - 0.5, L.ey - 0.5, 14 * cs + 1, 14 * cs + 1);
    txt(ctx, `MSE ${fx(meanOf(P.err), 4)}`, ecx, L.ey + 14 * cs + 18, { color: c.fa, size: 11.5, align: "center", mono: true, w: "700" });
  } else { ctx.save(); ctx.setLineDash([4, 3]); rrect(ctx, L.ex, L.ey, 14 * cs, 14 * cs, 3, c.bg, c.line); ctx.restore(); }
  if (!L.wide) txt(ctx, tr("빨갈수록 많이 틀린 pixel", "redder = more wrong"), L.ex + 14 * cs + 14, L.ey + 7 * cs + 4, { color: c.muted, size: 11 });
});
function upd1b() {
  paint(F1b);
  const P = pass1b(S1b.i), nz = a => a.filter(v => v > 0).length, s = S1b.step;
  const zs = P.z.map(v => fx(v, 1)).join(", ");
  const L = [
    tr(`① 입력 x: 숫자 ${SY[S1b.i]} 그림, pixel 196개 (값 0~1).`, `① input x: a picture of digit ${SY[S1b.i]}, 196 pixels (values 0–1).`),
    tr(`② encoder layer: unit 64개 = ReLU(weight × 입력의 합 + bias). 0보다 큰 unit ${nz(P.h1)}개.`, `② encoder layer: 64 units = ReLU(sum of weight × input + bias). ${nz(P.h1)} units above 0.`),
    tr(`③ code z: 숫자 16개 (가장 좁은 곳) = (${zs}). 그림 한 장이 이 16개에 담긴다.`, `③ code z: 16 numbers (the narrowest point) = (${zs}). The whole picture is held in these 16.`),
    tr(`④ decoder layer: 다시 unit 64개로 늘린다. 0보다 큰 unit ${nz(P.h2)}개.`, `④ decoder layer: back up to 64 units. ${nz(P.h2)} units above 0.`),
    tr(`⑤ 출력 x̂: pixel 196개, sigmoid로 0~1.`, `⑤ output x̂: 196 pixels, squeezed to 0–1 by a sigmoid.`),
    tr(`⑥ 오차: pixel마다 (x̂ − x)²를 196칸 평균 → 이 그림의 MSE ${fx(meanOf(P.err), 4)}. 학습은 이 값을 줄인다.`, `⑥ error: (x̂ − x)² per pixel, averaged over the 196 cells → this picture's MSE ${fx(meanOf(P.err), 4)}. Training lowers this value.`)
  ];
  $("r1b").textContent = L.slice(0, s + 1).join("\n") + (s < 5 ? tr("\n(지나가는 중 …)", "\n(passing through …)") : "");
}
$("b1bplay").addEventListener("click", () => { S1b.step = 0; upd1b(); runSteps(S1b, 5, () => { S1b.step++; upd1b(); }, 650); });
$("b1bnext").addEventListener("click", () => { stopRun(S1b); S1b.i = (S1b.i + 3) % NS; S1b.step = 5; upd1b(); });

/* ================= 2절 첫 그림: 학습 쌍 하나 만들기 (2026-12-24) =================
   Section 2, first figure: building one training pair (2026-12-24)
   tools/ch10_numbers.py의 corrupt()와 같은 순서: s ~ 0~0.6에서 고르게 → x + sε → clip → 절반은 r0 (1~11째 줄)부터 2~5줄을 0으로
   Same order as corrupt() in tools/ch10_numbers.py: s uniform on 0–0.6 → x + sε → clip → for half of the pictures, 2–5 rows from row r0 (1st–11th) set to 0 */
const S2b = { n: 7, step: 4, timer: 0 };
function pair2b(n) {
  const r = makeRng(900 + n), i = Math.floor(r.u() * NS), s = 0.6 * r.u(), eps = Array.from({ length: 196 }, () => r.n());
  const use = r.u() < 0.5, r0 = Math.floor(r.u() * 11), hh = 2 + Math.floor(r.u() * 4);
  const x = samp(i), sn = eps.map(e => s * e), xc = x.map((v, j) => clamp(v + sn[j], 0, 1));
  const xt = xc.map((v, j) => { const row = Math.floor(j / 14); return use && row >= r0 && row < r0 + hh ? 0 : v; });
  return { i, s, use, r0, hh, x, sn, xc, xt, out: decode(encode(xt)) };
}
let P2b = pair2b(S2b.n);
const F2b = fig("cv2b", w => (w >= 640 ? 196 : 380), (ctx, w, h, c) => {
  const wide = w >= 640, cs = wide ? Math.min(7.5, (w - 24 - 5 * 30) / 84) : Math.min(8, (w - 24 - 2 * 40) / 42), G = wide ? (w - 24 - 84 * cs) / 5 : 40, P = P2b;
  const items = [
    [P.x, tr("① 원래 x", "① original x"), {}], [P.sn, tr(`② noise sε (s = ${fx(P.s, 2)})`, `② noise sε (s = ${fx(P.s, 2)})`), { div: true, max: 1 }],
    [P.xc, tr("③ clip(x + sε)", "③ clip(x + sε)"), {}], [P.xt, P.use ? tr(`④ ${P.hh}줄 지움 = 입력 x̃`, `④ ${P.hh} rows erased = input x̃`) : tr("④ 그대로 = 입력 x̃", "④ unchanged = input x̃"), {}],
    [P.out, tr("⑤ network 출력", "⑤ network output"), {}], [P.x, tr("정답 = 깨끗한 x", "target = clean x"), {}]];
  items.forEach(([img, name, o], k) => {
    const col = wide ? k : k % 3, row = wide ? 0 : Math.floor(k / 3), x0 = 12 + col * (14 * cs + G), y0 = 30 + row * (14 * cs + 62), on = k === 5 || S2b.step >= k;
    txt(ctx, name, x0 + 7 * cs, y0 - 10, { color: k === 5 ? c.ok : on ? c.ink : c.muted, size: 11, align: "center", w: "700" });
    if (on) drawImg(ctx, c, img, 14, 14, x0, y0, cs, o); else { ctx.save(); ctx.setLineDash([4, 3]); rrect(ctx, x0, y0, 14 * cs, 14 * cs, 3, c.bg, c.line); ctx.restore(); }
    if (on && k === 3 && P.use) { ctx.save(); ctx.strokeStyle = c.fa; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]); ctx.strokeRect(x0, y0 + P.r0 * cs, 14 * cs, P.hh * cs); ctx.restore(); }
    if (on && (k === 3 || k === 4)) txt(ctx, tr(`정답과 MSE ${fx(mseOf(img, P.x), 4)}`, `MSE vs target ${fx(mseOf(img, P.x), 4)}`), x0 + 7 * cs, y0 + 14 * cs + 16, { color: k === 4 ? c.ok : c.fa, size: 10.5, align: "center", mono: true });
    if (wide && k < 4 && S2b.step > k) arrowS(ctx, x0 + 14 * cs + 6, y0 + 7 * cs, x0 + 14 * cs + G - 6, y0 + 7 * cs, c.muted, 1.4, 6);
    if (wide && k === 4) txt(ctx, "≈ ?", x0 + 14 * cs + G / 2, y0 + 7 * cs + 5, { color: c.ok, size: 13, align: "center", w: "700" });
  });
});
function upd2b() {
  paint(F2b);
  const P = P2b;
  const er = P.use ? tr(`${P.r0 + 1}~${P.r0 + P.hh}째 줄 (${P.hh}줄)을 0으로 지움`, `rows ${P.r0 + 1}–${P.r0 + P.hh} (${P.hh} rows) set to 0`) : tr("줄은 지우지 않음 (그림의 절반만 지운다)", "no rows erased (only half of the pictures get erased)");
  const worse = mseOf(P.out, P.x) > mseOf(P.xt, P.x);
  $("r2b").textContent = tr(`이번 학습 쌍: 숫자 ${SY[P.i]}, s = ${fx(P.s, 2)} (0~0.6에서 무작위), ${er}.\n입력 x̃와 정답 x의 MSE ${fx(mseOf(P.xt, P.x), 4)} → network 출력과 정답의 MSE ${fx(mseOf(P.out, P.x), 4)}. 학습은 이 둘째 오차를 줄이도록 weight를 고친다.${worse ? "\n이번에는 출력의 오차가 더 크다. 입력이 조금만 망가졌을 때 생기는 일이다: 출력은 code 16개로 다시 그린 그림이라 조금 흐리고, 그 흐림의 오차가 입력의 망가짐보다 크다." : ""}`,
    `This training pair: digit ${SY[P.i]}, s = ${fx(P.s, 2)} (random on 0–0.6), ${er}.\nMSE of input x̃ vs target x ${fx(mseOf(P.xt, P.x), 4)} → MSE of the network output vs target ${fx(mseOf(P.out, P.x), 4)}. Training adjusts the weights to lower this second error.${worse ? "\nThis time the output's error is larger. This happens when the input is only slightly spoiled: the output, redrawn from 16 numbers, is a little blurry, and that blur costs more than the input's damage." : ""}`);
}
$("b2bplay").addEventListener("click", () => { S2b.n++; P2b = pair2b(S2b.n); S2b.step = 0; upd2b(); runSteps(S2b, 4, () => { S2b.step++; upd2b(); }, 650); });

/* ================= 7절 둘째 그림: latent의 어디에서 뽑나 (2026-12-24) =================
   Section 7, second figure: where in latent space to sample (2026-12-24)
   빈 곳 = 둘레 (반지름 = 보이는 네모 폭의 5%) 안에 시험 code가 3개 미만인 자리. 네모는 5절 지도와 같다
   Empty spot = fewer than 3 test codes within a radius of 5% of the visible square's width. The square is the same as in the section 5 map */
const R7 = 0.05, GAP7 = 3, S7b = { rule: "box", seed: 1, pts: null, count: {} };
const SX7 = ZX1 - ZX0 + 2 * PX, SY7 = ZY1 - ZY0 + 2 * PY;
// 실제 숫자 40장의 pixel 값 합 평균 (빈 곳 그림의 굵기와 비교) / mean pixel sum of the 40 real digits (compared with the empty-spot pictures)
const INK7 = meanOf(Array.from({ length: NS }, (_, i) => samp(i).reduce((a, v) => a + v, 0)));
const near7 = z => LT.z.reduce((n, p) => n + (((p[0] - z[0]) / SX7) ** 2 + ((p[1] - z[1]) / SY7) ** 2 < R7 * R7 ? 1 : 0), 0);
// 규칙 box = 보이는 네모 안 아무 곳 (고르게), near = 시험 code 하나를 골라 네모 폭의 2%만큼 무작위로 옮긴 자리
// Rule box = anywhere in the visible square (uniform); near = pick one test code and move it randomly by 2% of the square's width
function sample7(rule, r) {
  if (rule === "box") return [ZX0 - PX + r.u() * SX7, ZY0 - PY + r.u() * SY7];
  const p = LT.z[Math.floor(r.u() * LT.z.length)];
  return [p[0] + 0.02 * SX7 * r.n(), p[1] + 0.02 * SY7 * r.n()];
}
function draw7b() { const r = makeRng(7100 + S7b.seed * 2 + (S7b.rule === "box" ? 0 : 1)); S7b.pts = Array.from({ length: 12 }, () => { const z = sample7(S7b.rule, r); return { z, gap: near7(z) < GAP7 }; }); }
const F7b = fig("cv7b", w => (w >= 600 ? 300 : 560), (ctx, w, h, c) => {
  const wide = w >= 600, side = wide ? 240 : Math.min(w - 32, 260), B = { l: 16, t: 28, w: side, h: side };
  panelTitle(ctx, c, S7b.rule === "box" ? tr("① 네모 안 아무 곳", "① anywhere in the square") : tr("② code 무리 근처", "② near the code clusters"), B.l, 16);
  latentMap(ctx, c, B, (X, Y) => (S7b.pts || []).forEach(p => {
    const px = X(p.z[0]), py = Y(p.z[1]);
    if (p.gap) { line(ctx, [[px - 5, py - 5], [px + 5, py + 5]], c.fa, 2.4); line(ctx, [[px - 5, py + 5], [px + 5, py - 5]], c.fa, 2.4); }
    else dot(ctx, px, py, 5, null, c.ink);
  }));
  const x0 = wide ? B.l + side + 30 : 16, y0 = wide ? 56 : B.t + side + 50, cell = Math.min(6, (w - x0 - 16) / 6 / 17), stepX = 17 * cell, stepY = 14 * cell + 34;
  panelTitle(ctx, c, tr("뽑은 점 12개를 decoder로 (빨간 테두리 = 빈 곳)", "12 sampled points through the decoder (red frame = empty spot)"), x0, y0 - 22);
  (S7b.pts || []).forEach((p, k) => {
    const gx = x0 + (k % 6) * stepX, gy = y0 + Math.floor(k / 6) * stepY;
    drawImg(ctx, c, decode2(p.z), 14, 14, gx, gy, cell);
    if (p.gap) { ctx.save(); ctx.strokeStyle = c.fa; ctx.lineWidth = 2; ctx.strokeRect(gx - 2.5, gy - 2.5, 14 * cell + 5, 14 * cell + 5); ctx.restore(); }
    txt(ctx, p.gap ? tr("빈 곳", "empty") : tr("무리 위", "on data"), gx + 7 * cell, gy + 14 * cell + 15, { color: p.gap ? c.fa : c.muted, size: 10.5, align: "center", w: p.gap ? "700" : "400" });
  });
});
function upd7b() {
  paint(F7b);
  const g = (S7b.pts || []).filter(p => p.gap).length, cnt = S7b.count[S7b.rule];
  const head = S7b.rule === "box" ? tr("규칙 ①: 보이는 네모 안 아무 곳에서 고르게 뽑는다 (보통 autoencoder처럼 정해 둔 모양이 없을 때).", "Rule ①: sample uniformly anywhere in the visible square (as with a plain autoencoder, when there is no agreed shape).")
    : tr("규칙 ②: 시험 code 하나를 골라 네모 폭의 2%만큼 무작위로 옮긴다 (code가 놓인 모양을 알 때).", "Rule ②: pick one test code and move it randomly by 2% of the square's width (when the shape of the codes is known).");
  const tail = S7b.rule === "box" ? tr("빈 곳 (빨간 ×)은 학습 때 code가 하나도 없던 자리다. 거기서 decoder가 그린 그림은 학습 그림을 닮는다는 보장이 없다 (이 network에서는 획이 지나치게 굵어지기 쉽다).", "Empty spots (red ×) are places where no training code ever landed. What the decoder draws there need not resemble the training pictures (with this network the strokes tend to come out far too thick).")
    : tr("거의 늘 무리 위라 학습 그림과 비슷한 그림이 나온다. 15장 VAE는 code가 놓일 모양을 종 모양으로 정해 두고 그 모양 전체에서 뽑는다.", "Almost always on a cluster, so the pictures resemble the training pictures. The VAE of chapter 15 fixes the codes' shape to a bell and samples from the whole shape.");
  $("r7b").textContent = head + "\n" + tr(`12개 중 빈 곳 ${g}개. `, `${g} of 12 in empty spots. `) + tail
    + (cnt !== undefined ? tr(`\n1000개로 세면: 빈 곳 ${cnt.n}개 (${fx(cnt.n / 10, 1)}%).${cnt.gapInk !== null ? ` 빈 곳 그림의 pixel 값 합은 평균 ${fx(cnt.gapInk, 1)}, 실제 숫자 40장은 ${fx(INK7, 1)} → 획이 더 굵다.` : ""}`,
      `\nCounted over 1000 samples: ${cnt.n} in empty spots (${fx(cnt.n / 10, 1)}%).${cnt.gapInk !== null ? ` Sum of pixel values in the empty-spot pictures: mean ${fx(cnt.gapInk, 1)}, versus ${fx(INK7, 1)} for the 40 real digits → thicker strokes.` : ""}`) : "")
    + tr("\n빈 곳 = 둘레 (반지름 = 네모 폭의 5%) 안에 시험 code가 3개 미만인 자리.", "\nEmpty spot = fewer than 3 test codes within a radius of 5% of the square's width.");
}
bindSeg("g7b", v => { S7b.rule = v; draw7b(); upd7b(); });
$("b7bdraw").addEventListener("click", () => { S7b.seed++; draw7b(); upd7b(); });
$("b7bcount").addEventListener("click", () => {
  const r = makeRng(7000 + (S7b.rule === "box" ? 0 : 1)); let n = 0, ink = 0;
  for (let k = 0; k < 1000; k++) { const z = sample7(S7b.rule, r); if (near7(z) < GAP7) { n++; ink += decode2(z).reduce((a, v) => a + v, 0); } }
  S7b.count[S7b.rule] = { n, gapInk: n >= 20 ? ink / n : null }; upd7b();
});

// 처음 그리기
// First paint
upd1(); upd1b(); upd2b(); upd2(); upd3(); upd4(); upd5(); upd7(); draw7b(); upd7b();
repaintAll();
