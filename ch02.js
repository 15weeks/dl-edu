/* 2장 그림과 조작. 한글판(ch02-gradient-descent-KR.html)과 영어판(ch02-gradient-descent.html)이 같이 쓴다. 글자는 tr(한글, 영어)
   Chapter 2 figures and interactions, shared by the Korean and English pages. Text goes through tr(Korean, English) */
"use strict";

// 자주 쓰는 짧은 도구
// Small shared helpers
const $ = id => document.getElementById(id);
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
function fx(v, d = 2) { let s = (+v).toFixed(d); if (/^-0(\.0*)?$/.test(s)) s = s.slice(1); return s.replace("-", "−"); }
const paren = (v, d = 2) => (v < 0 ? "(" + fx(v, d) + ")" : fx(v, d));
// 보이는 자리수에서 정확하면 "=", 반올림한 값이면 "≈"
// "=" when the value is exact at the printed precision, "≈" when it is rounded
const isEx = (v, d = 2) => Math.abs(v - Number((+v).toFixed(d))) < 1e-9;
const eqv = (v, d = 2) => (isEx(v, d) ? "= " : "≈ ") + fx(v, d);
const rel = (vs, d = 2) => (vs.every(v => isEx(v, d)) ? "=" : "≈");
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const SUP = n => String(n).replace(/./g, ch => "⁰¹²³⁴⁵⁶⁷⁸⁹"["0123456789".indexOf(ch)] || (ch === "-" ? "⁻" : ch));
function sci(v) {
  const a = Math.abs(v); if (a === 0) return "0";
  if (a >= 1e4 || a < 1e-3) { const e = Math.floor(Math.log10(a)); return fx(v / 10 ** e, 1) + "×10" + SUP(e); }
  return a >= 100 ? fx(v, 0) : a >= 1 ? fx(v, 2) : fx(v, 4);
}
function txtBg(ctx, c, s, x, y, o = {}) {
  ctx.save(); ctx.font = (o.w || "400") + " " + (o.size || 11.5) + "px " + (o.mono ? FM : FS);
  const wd = ctx.measureText(s).width, x0 = o.align === "right" ? x - wd : o.align === "center" ? x - wd / 2 : x;
  ctx.fillStyle = c.bg; ctx.globalAlpha = 0.9; ctx.fillRect(x0 - 3, y - (o.size || 11.5) + 1, wd + 6, (o.size || 11.5) + 5); ctx.restore();
  txt(ctx, s, x, y, o);
}
function panelTitle(ctx, c, s, x, y) { txt(ctx, s, x, y, { color: c.ink, w: "600", size: 12.5 }); }
// 함수 곡선의 점들
// Points along a function curve
function curve(A, f, xr, n = 240) { const p = []; for (let i = 0; i <= n; i++) { const x = xr[0] + (xr[1] - xr[0]) * i / n; p.push([A.X(x), A.Y(f(x))]); } return p; }
// 작은 화살표 (머리가 작다)
// Small arrow with a small head
function arrowS(ctx, x0, y0, x1, y1, color, width = 1.4, head = 5) {
  line(ctx, [[x0, y0], [x1, y1]], color, width);
  const a = Math.atan2(y1 - y0, x1 - x0);
  ctx.save(); ctx.fillStyle = color; ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x1 - head * Math.cos(a - 0.45), y1 - head * Math.sin(a - 0.45)); ctx.lineTo(x1 - head * Math.cos(a + 0.45), y1 - head * Math.sin(a + 0.45)); ctx.closePath(); ctx.fill(); ctx.restore();
}
// 걸음을 차례로 보여 주는 timer (움직임 줄이기 설정이면 한 번에)
// Timer that plays steps one after another (all at once with reduced motion)
function stopRun(S) { clearInterval(S.timer); S.timer = 0; }
function runSteps(S, n, step, ms = 140, done) {
  stopRun(S); let k = 0;
  if (reduceMotion) { while (k++ < n && step() !== false); if (done) done(); return; }
  S.timer = setInterval(() => { if (k++ >= n || step() === false) { stopRun(S); if (done) done(); } }, ms);
}
function setRange(id, v, d = 2) { const el = $(id); el.value = v; const o = $(id.replace(/^i/, "o")); if (o) o.textContent = fx(v, d); }

// 2D 함수의 등고선 그림: 낮을수록 진한 파랑, 띠의 경계 = 등고선. 같은 조건이면 다시 계산하지 않는다
// Contour picture of a 2D function: lower = deeper blue, band edges = contour lines. Cached for identical inputs
function rgb(hex) { let h = hex.trim().replace("#", ""); if (h.length === 3) h = h.split("").map(ch => ch + ch).join(""); const n = parseInt(h, 16); return [n >> 16 & 255, n >> 8 & 255, n & 255]; }
const contourCache = new Map();
function contour(ctx, c, B, f, xr, yr, key, levels = 13) {
  const cell = 2, nx = Math.max(2, Math.round(B.w / cell)), ny = Math.max(2, Math.round(B.h / cell));
  const k = [key, nx, ny, xr, yr, c.bg, c.sig].join("|");
  let off = contourCache.get(k);
  if (!off) {
    const v = new Float32Array(nx * ny); let lo = Infinity, hi = -Infinity;
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const z = f(xr[0] + (i + 0.5) / nx * (xr[1] - xr[0]), yr[1] - (j + 0.5) / ny * (yr[1] - yr[0]));
      v[j * nx + i] = z; if (z < lo) lo = z; if (z > hi) hi = z;
    }
    const top = Math.sqrt(hi - lo) || 1, band = new Int16Array(nx * ny);
    for (let i = 0; i < v.length; i++) band[i] = Math.min(levels - 1, Math.floor(Math.sqrt(v[i] - lo) / top * levels));
    off = document.createElement("canvas"); off.width = nx; off.height = ny;
    const ox = off.getContext("2d"), img = ox.createImageData(nx, ny), b0 = rgb(c.bg), b1 = rgb(c.sig), lc = rgb(c.muted);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const q = j * nx + i, L = band[q], edge = (i < nx - 1 && band[q + 1] !== L) || (j < ny - 1 && band[q + nx] !== L);
      const a = edge ? 0.5 : 0.07 + 0.5 * (1 - L / (levels - 1)), to = edge ? lc : b1;
      for (let ch = 0; ch < 3; ch++) img.data[q * 4 + ch] = Math.round(b0[ch] + (to[ch] - b0[ch]) * a);
      img.data[q * 4 + 3] = 255;
    }
    ox.putImageData(img, 0, 0);
    if (contourCache.size > 40) contourCache.clear();
    contourCache.set(k, off);
  }
  ctx.save(); ctx.imageSmoothingEnabled = false; ctx.drawImage(off, B.l, B.t, B.w, B.h); ctx.restore();
}
// 같은 비율(1 단위 = 같은 pixel)의 2D 좌표 범위
// 2D range with equal scale on both axes
function equalRange(B, yHalf, cx = 0) { const xh = yHalf * B.w / B.h; return { xr: [cx - xh, cx + xh], yr: [-yHalf, yHalf] }; }
function intTicks(r) { const out = []; for (let v = Math.ceil(r[0]); v <= Math.floor(r[1]); v++) out.push(v); return out; }

/* ================= 1절 / Section 1 ================= */
// 점 4개에 직선 y = w x 맞추기. 왼쪽 = data와 직선과 오차, 오른쪽 = loss 곡선 L(w)
// Fit the line y = w x to four points. Left = data, line and errors; right = the loss curve L(w)
const X1 = [1, 2, 3, 4], Y1 = [2.1, 3.9, 6.2, 7.8], ETA1 = 0.03, W1BEST = 1.99;
const S1 = { w: 1, hist: [], timer: 0 };
const loss1 = w => X1.reduce((s, x, i) => s + (w * x - Y1[i]) ** 2, 0) / X1.length;
const grad1 = w => X1.reduce((s, x, i) => s + 2 * (w * x - Y1[i]) * x, 0) / X1.length;
const F1 = fig("cv1", w => (stacked(w, 260, 2, 28) ? 580 : 300), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 260);
  {
    const p = P[0], B = { l: p.x + 40, t: p.y + 30, w: p.w - 52, h: p.h - 76 };
    const A = axes(ctx, c, B, [0, 4.6], [0, 11], { xt: [0, 1, 2, 3, 4], yt: [0, 2, 4, 6, 8, 10], xlabel: "x" });
    panelTitle(ctx, c, tr("data와 직선 ŷ = w·x", "Data and the line ŷ = w·x"), B.l, p.y + 14);
    clipBox(ctx, B);
    X1.forEach((x, i) => {
      const yh = S1.w * x, side = Math.abs(A.Y(Y1[i]) - A.Y(yh));
      ctx.fillStyle = c.fa; ctx.globalAlpha = 0.1; ctx.fillRect(A.X(x) - side, Math.min(A.Y(Y1[i]), A.Y(yh)), side, side); ctx.globalAlpha = 1;
      line(ctx, [[A.X(x), A.Y(Y1[i])], [A.X(x), A.Y(yh)]], c.fa, 2.2);
    });
    line(ctx, [[A.X(0), A.Y(0)], [A.X(4.6), A.Y(4.6 * S1.w)]], c.sig, 2.4);
    ctx.restore();
    X1.forEach((x, i) => dot(ctx, A.X(x), A.Y(Y1[i]), 5, c.ink));
    txtBg(ctx, c, tr("● 정답 y   빨강 = 오차   연한 사각형 = 오차²", "● answer y   red = error   pale square = error²"), B.l + 6, B.t + 13, { color: c.fa, size: 11, w: "600" });
    txtBg(ctx, c, `w ${eqv(S1.w)}`, A.X(4.4), clamp(A.Y(4.4 * S1.w) + (S1.w > 2.2 ? 16 : -8), B.t + 30, B.t + B.h - 6), { color: c.sig, size: 12, w: "700", align: "right" });
  }
  {
    const p = P[1], B = { l: p.x + 40, t: p.y + 30, w: p.w - 52, h: p.h - 76 };
    const A = axes(ctx, c, B, [0, 4], [0, 32], { xt: [0, 1, 2, 3, 4], yt: [0, 10, 20, 30], xlabel: "w" });
    panelTitle(ctx, c, tr("loss L(w): w마다 오차²의 평균", "Loss L(w): mean error² for each w"), B.l, p.y + 14);
    clipBox(ctx, B);
    line(ctx, curve(A, loss1, [0, 4]), c.sig, 2.2);
    const w0 = S1.w, L0 = loss1(w0), g = grad1(w0), dw = 0.4;
    line(ctx, [[A.X(w0 - dw), A.Y(L0 - g * dw)], [A.X(w0 + dw), A.Y(L0 + g * dw)]], c.ok, 2.2);
    ctx.restore();
    S1.hist.forEach(v => dot(ctx, A.X(v), A.Y(loss1(v)), 3.5, null, c.muted));
    dot(ctx, A.X(W1BEST), A.Y(loss1(W1BEST)), 3, c.muted);
    line(ctx, [[A.X(W1BEST), A.Y(4.2)], [A.X(W1BEST), A.Y(0.6)]], c.muted, 1, [3, 3]);
    txt(ctx, tr("가장 낮은 곳 w = 1.99", "lowest at w = 1.99"), A.X(W1BEST), A.Y(5), { color: c.muted, size: 10.5, align: "center" });
    dot(ctx, A.X(w0), A.Y(L0), 6.5, c.miss);
    txtBg(ctx, c, tr(`gradient ${fx(g)}`, `slope ${fx(g)}`), A.X(w0) + (w0 < 2.6 ? 12 : -12), A.Y(L0) - 8, { color: c.ok, size: 11.5, w: "600", align: w0 < 2.6 ? "left" : "right" });
    const wn = clamp(w0 - ETA1 * g, 0, 4), ya = B.t + 14;
    if (Math.abs(A.X(wn) - A.X(w0)) > 8) {
      arrow(ctx, A.X(w0), ya, A.X(wn), ya, c.ok, 2);
      txtBg(ctx, c, tr("다음 w", "next w"), A.X(wn) + (wn > w0 ? 6 : -6), ya + 4, { color: c.ok, size: 11, w: "600", align: wn > w0 ? "left" : "right" });
    }
  }
});
function upd1() {
  paint(F1);
  const w = S1.w, yh = X1.map(x => w * x), e = yh.map((v, i) => v - Y1[i]), sq = e.map(v => v * v), L = loss1(w), g = grad1(w), wn = w - ETA1 * g;
  const dir = Math.abs(g) < 0.05 ? tr("거의 0 → 바닥에 왔다", "almost 0 → we are at the bottom") : g < 0 ? tr("음수 → w를 키우면 loss가 준다", "negative → making w larger lowers the loss") : tr("양수 → w를 줄이면 loss가 준다", "positive → making w smaller lowers the loss");
  $("r1").textContent = tr(
    `w ${eqv(w)} → 예측 ŷ ${rel(yh)} ${yh.map(v => fx(v)).join(", ")}\n오차 ŷ − y ${rel(e)} ${e.map(v => fx(v)).join(", ")}\nloss = 평균(오차²) ${rel(sq)} (${sq.map(v => fx(v)).join(" + ")}) ÷ 4 ${eqv(L, 3)}\ngradient dL/dw ${eqv(g)} (${dir})\n다음 w ${rel([w, g])} ${fx(w)} − ${ETA1} × ${paren(g)} ${eqv(wn)}   (지금까지 ${S1.hist.length} 걸음)`,
    `w ${eqv(w)} → predictions ŷ ${rel(yh)} ${yh.map(v => fx(v)).join(", ")}\nerrors ŷ − y ${rel(e)} ${e.map(v => fx(v)).join(", ")}\nloss = mean(error²) ${rel(sq)} (${sq.map(v => fx(v)).join(" + ")}) ÷ 4 ${eqv(L, 3)}\nslope dL/dw ${eqv(g)} (${dir})\nnext w ${rel([w, g])} ${fx(w)} − ${ETA1} × ${paren(g)} ${eqv(wn)}   (${S1.hist.length} steps so far)`);
}
function step1() { S1.hist.push(S1.w); S1.w = clamp(S1.w - ETA1 * grad1(S1.w), 0, 4); setRange("i1w", S1.w); upd1(); }
bindRange("i1w", "o1w", v => fx(v), v => { stopRun(S1); S1.w = v; S1.hist = []; upd1(); });
$("b1step").addEventListener("click", () => { stopRun(S1); step1(); });
$("b1run").addEventListener("click", () => runSteps(S1, 10, step1, 280));
$("b1reset").addEventListener("click", () => { stopRun(S1); S1.w = 1; S1.hist = []; setRange("i1w", 1); upd1(); });

/* ================= 2절 / Section 2 ================= */
// 위 = 함수 f, 아래 = 그 gradient f′. 위의 tangent line gradient가 아래 그래프의 높이가 된다
// Top = the function f, bottom = its slope f′. The tangent slope on top becomes the height below
const FN2 = {
  x2: { f: x => x * x, d: x => 2 * x, nm: ["x²", "2x"], yr: [-1, 5], yt: [0, 2, 4], dr: [-5, 5], dt: [-4, -2, 0, 2, 4], ex: x => `2 × ${paren(x)}` },
  x3: { f: x => x ** 3, d: x => 3 * x * x, nm: ["x³", "3x²"], yr: [-11, 11], yt: [-10, -5, 0, 5, 10], dr: [-1.5, 15], dt: [0, 5, 10, 15], ex: x => `3 × ${paren(x)}²` },
  cub: { f: x => x ** 3 - 3 * x, d: x => 3 * x * x - 3, nm: ["x³ − 3x", "3x² − 3"], yr: [-4.6, 4.6], yt: [-4, -2, 0, 2, 4], dr: [-4, 12], dt: [-3, 0, 3, 6, 9, 12], ex: x => `3 × ${paren(x)}² − 3` }
};
const S2 = { k: "x3", x: 1, tr: null, timer: 0 };
const F2 = fig("cv2", 420, (ctx, w, h, c) => {
  const F = FN2[S2.k], xr = [-2.2, 2.2], x = S2.x;
  const B1 = { l: 44, t: 26, w: w - 60, h: 158 }, B2 = { l: 44, t: 240, w: w - 60, h: 140 };
  const A1 = axes(ctx, c, B1, xr, F.yr, { xt: [-2, -1, 0, 1, 2], yt: F.yt });
  panelTitle(ctx, c, `f(x) = ${F.nm[0]}`, B1.l, 16);
  clipBox(ctx, B1);
  line(ctx, [[B1.l, A1.Y(0)], [B1.l + B1.w, A1.Y(0)]], c.muted, 1);
  line(ctx, curve(A1, F.f, xr), c.sig, 2.4);
  const fx0 = F.f(x), m = F.d(x), dx = 0.55;
  line(ctx, [[A1.X(x - dx), A1.Y(fx0 - m * dx)], [A1.X(x + dx), A1.Y(fx0 + m * dx)]], c.ok, 2.6);
  ctx.restore();
  dot(ctx, A1.X(x), A1.Y(fx0), 5.5, c.ok);
  txt(ctx, tr(`초록 tangent line의 gradient ${eqv(m)}`, `slope of the green tangent ${eqv(m)}`), B1.l + B1.w, 16, { color: c.ok, size: 11.5, w: "700", align: "right" });
  const A2 = axes(ctx, c, B2, xr, F.dr, { xt: [-2, -1, 0, 1, 2], yt: F.dt, xlabel: "x" });
  panelTitle(ctx, c, tr(`f′(x) = ${F.nm[1]}: 위 그래프의 gradient`, `f′(x) = ${F.nm[1]}: the slope of the graph above`), B2.l, B2.t - 12);
  clipBox(ctx, B2);
  if (F.dr[0] < -2) {
    ctx.fillStyle = c.okwash; ctx.fillRect(B2.l, A2.Y(0), B2.w, B2.t + B2.h - A2.Y(0));
    line(ctx, [[B2.l, A2.Y(0)], [B2.l + B2.w, A2.Y(0)]], c.muted, 1);
  }
  const xEnd = S2.tr === null ? xr[1] : S2.tr;
  if (xEnd > xr[0]) line(ctx, curve(A2, F.d, [xr[0], xEnd], 200), c.ok, 2.4);
  ctx.restore();
  if (F.dr[0] < -2) {
    txt(ctx, tr("+ 오르막", "+ uphill"), B2.l + 6, A2.Y(0) - 6, { color: c.fa, size: 11, w: "600" });
    txt(ctx, tr("− 내리막", "− downhill"), B2.l + 6, A2.Y(0) + 15, { color: c.ok, size: 11, w: "600" });
  }
  line(ctx, [[A1.X(x), A1.Y(clamp(fx0, F.yr[0], F.yr[1]))], [A2.X(x), A2.Y(clamp(m, F.dr[0], F.dr[1]))]], c.muted, 1.2, [4, 4]);
  if (m >= F.dr[0] && m <= F.dr[1]) dot(ctx, A2.X(x), A2.Y(m), 5.5, c.ok);
});
function upd2() {
  paint(F2);
  const F = FN2[S2.k], x = S2.x, m = F.d(x);
  const dir = Math.abs(m) < 0.005 ? (S2.k === "x3" ? tr("평평 → 하지만 바닥도 꼭대기도 아니다 (양쪽이 모두 오르막: 잠깐 평평한 곳)", "flat → but neither a bottom nor a top (uphill on both sides: just a flat spot)") : tr("평평 → 바닥 또는 꼭대기", "flat → a bottom or a top")) : m > 0 ? tr("오르막 (x를 늘리면 f가 는다)", "uphill (f grows as x grows)") : tr("내리막 (x를 늘리면 f가 준다)", "downhill (f shrinks as x grows)");
  $("r2").textContent = tr(
    `f(x) = ${F.nm[0]} → f′(x) = ${F.nm[1]}   (규칙: xⁿ → n·xⁿ⁻¹)\nx = ${fx(x)}: f ${eqv(F.f(x))}, gradient f′ = ${F.ex(x)} ${eqv(m)} → ${dir}`,
    `f(x) = ${F.nm[0]} → f′(x) = ${F.nm[1]}   (rule: xⁿ → n·xⁿ⁻¹)\nx = ${fx(x)}: f ${eqv(F.f(x))}, slope f′ = ${F.ex(x)} ${eqv(m)} → ${dir}`);
}
bindSeg("g2f", v => { S2.k = v; S2.tr = null; stopRun(S2); upd2(); });
bindRange("i2x", "o2x", v => fx(v), v => { stopRun(S2); S2.tr = null; S2.x = v; upd2(); });
$("b2trace").addEventListener("click", () => {
  S2.tr = -2.2; S2.x = -2.2;
  runSteps(S2, 88, () => { S2.tr = Math.min(2.2, S2.tr + 0.05); S2.x = S2.tr; setRange("i2x", S2.x); upd2(); }, 45, () => { S2.tr = null; upd2(); });
});

/* ================= 3절 / Section 3 ================= */
// 곡선을 f′의 부호로 칠한다: 초록 = 내리막(f′ < 0), 빨강 = 오르막(f′ > 0). f′ = 0인 곳이 바닥이나 꼭대기
// Colour the curve by the sign of f′: green = downhill (f′ < 0), red = uphill (f′ > 0). Where f′ = 0 is a bottom or a top
const FN3 = {
  a: { f: x => x * x - 4 * x + 5, d: x => 2 * x - 4, xr: [-0.6, 4.6], yr: [0, 10.5], xt: [0, 1, 2, 3, 4], yt: [0, 2, 4, 6, 8, 10], z: [2], nm: ["x² − 4x + 5", "2x − 4"], x0: 3.5 },
  b: { f: x => x ** 3 - 3 * x, d: x => 3 * x * x - 3, xr: [-2.3, 2.3], yr: [-4.8, 4.8], xt: [-2, -1, 0, 1, 2], yt: [-4, -2, 0, 2, 4], z: [-1, 1], nm: ["x³ − 3x", "3x² − 3"], x0: 1.8 },
  c: { f: x => x ** 4 / 4 - x * x, d: x => x ** 3 - 2 * x, xr: [-2.3, 2.3], yr: [-1.6, 2.2], xt: [-2, -1, 0, 1, 2], yt: [-1, 0, 1, 2], z: [-Math.SQRT2, 0, Math.SQRT2], nm: ["x⁴/4 − x²", "x³ − 2x"], x0: 1.9 }
};
const S3 = { k: "a", x: 3.5 };
const kind3 = (F, z) => (F.d(z - 0.01) < 0 && F.d(z + 0.01) > 0 ? "min" : F.d(z - 0.01) > 0 && F.d(z + 0.01) < 0 ? "max" : "flat");
const F3 = fig("cv3", 350, (ctx, w, h, c) => {
  const F = FN3[S3.k], B = { l: 44, t: 26, w: w - 60, h: h - 112 };
  const A = axes(ctx, c, B, F.xr, F.yr, { xt: F.xt, yt: F.yt });
  panelTitle(ctx, c, `f(x) = ${F.nm[0]}`, B.l, 16);
  clipBox(ctx, B);
  const n = 300; let run = [], sgn = 0;
  for (let i = 0; i <= n; i++) {
    const x = F.xr[0] + (F.xr[1] - F.xr[0]) * i / n, s = F.d(x) < 0 ? -1 : 1, p = [A.X(x), A.Y(F.f(x))];
    if (s !== sgn && run.length) { run.push(p); line(ctx, run, sgn < 0 ? c.ok : c.fa, 2.6); run = []; }
    sgn = s; run.push(p);
  }
  line(ctx, run, sgn < 0 ? c.ok : c.fa, 2.6);
  const x = S3.x, m = F.d(x), y = F.f(x), dx = (F.xr[1] - F.xr[0]) * 0.1;
  line(ctx, [[A.X(x - dx), A.Y(y - m * dx)], [A.X(x + dx), A.Y(y + m * dx)]], c.ink, 1.4, [5, 4]);
  ctx.restore();
  F.z.forEach(z => {
    const k = kind3(F, z), X = A.X(z), Y = A.Y(F.f(z));
    if (k === "min") { dot(ctx, X, Y, 6.5, c.ok); txtBg(ctx, c, tr("바닥: f′ = 0", "bottom: f′ = 0"), X, Y + 20, { color: c.ok, size: 11.5, w: "700", align: "center" }); }
    else if (k === "max") { dot(ctx, X, Y, 6.5, c.bg, c.fa); txtBg(ctx, c, tr("꼭대기: f′ = 0", "top: f′ = 0"), X, Y - 12, { color: c.fa, size: 11.5, w: "700", align: "center" }); }
  });
  dot(ctx, A.X(x), A.Y(y), 5, c.ink);
  // f′ 부호 띠
  // Sign strip of f′
  const sy = B.t + B.h + 40, sh = 18;
  txt(ctx, tr("f′ 부호", "sign of f′"), B.l - 4, sy - 6, { color: c.muted, size: 11, w: "600" });
  const cuts = [F.xr[0], ...F.z, F.xr[1]];
  for (let i = 0; i < cuts.length - 1; i++) {
    const a = cuts[i], b = cuts[i + 1], neg = F.d((a + b) / 2) < 0;
    ctx.fillStyle = neg ? c.okwash : c.wash; ctx.fillRect(A.X(a), sy, A.X(b) - A.X(a), sh);
    ctx.strokeStyle = neg ? c.ok : c.fa; ctx.lineWidth = 1; ctx.strokeRect(A.X(a) + 0.5, sy + 0.5, A.X(b) - A.X(a) - 1, sh - 1);
    if (A.X(b) - A.X(a) > 70) txt(ctx, neg ? tr("− 내리막", "− downhill") : tr("+ 오르막", "+ uphill"), (A.X(a) + A.X(b)) / 2, sy + 13, { color: neg ? c.ok : c.fa, size: 11, w: "600", align: "center" });
    else txt(ctx, neg ? "−" : "+", (A.X(a) + A.X(b)) / 2, sy + 13, { color: neg ? c.ok : c.fa, size: 12, w: "700", align: "center" });
  }
  F.z.forEach(z => txt(ctx, "0", A.X(z), sy + sh + 13, { color: c.ink, size: 11, mono: true, align: "center" }));
  arrowS(ctx, A.X(x), sy - 12, A.X(x), sy - 2, c.ink, 1.4);
});
function upd3() {
  paint(F3);
  const F = FN3[S3.k], x = S3.x, m = F.d(x);
  const where = F.z.map(z => { const k = kind3(F, z); return `x ${eqv(z)} (${k === "min" ? tr("바닥", "bottom") : k === "max" ? tr("꼭대기", "top") : tr("평평", "flat")}, f ${eqv(F.f(z))})`; }).join(", ");
  const dir = Math.abs(m) < 0.02 ? tr("거의 0 → 평평한 곳", "almost 0 → a flat spot") : m > 0 ? tr("양수 → 오르막. 더 낮은 곳은 왼쪽", "positive → uphill. Lower ground is to the left") : tr("음수 → 내리막. 더 낮은 곳은 오른쪽", "negative → downhill. Lower ground is to the right");
  $("r3").textContent = tr(
    `f′(x) = ${F.nm[1]}\nx = ${fx(x)}: f′ ${eqv(m)} → ${dir}\nf′ = 0인 곳: ${where}`,
    `f′(x) = ${F.nm[1]}\nx = ${fx(x)}: f′ ${eqv(m)} → ${dir}\nwhere f′ = 0: ${where}`);
}
bindSeg("g3f", v => {
  S3.k = v; const F = FN3[v], el = $("i3x");
  el.min = F.xr[0] + 0.1; el.max = F.xr[1] - 0.1; S3.x = F.x0; setRange("i3x", F.x0); upd3();
});
bindRange("i3x", "o3x", v => fx(v), v => { S3.x = v; upd3(); });

/* ================= 4절 / Section 4 ================= */
// chain rule: 같은 눈금의 자 세 개. x의 작은 변화 dx가 u에서 3배, y에서 다시 2u배가 된다
// Chain rule: three rulers with the same scale. A small change dx becomes 3 times larger in u, then 2u times larger in y
const S4b = { x: 1, d: 0.1, timer: 0 };
const F4b = fig("cv4b", 290, (ctx, w, h, c) => {
  const x = S4b.x, dx = S4b.d, u = 3 * x + 1, du = 3 * dx, y = u * u, dy = (u + du) ** 2 - y;
  const lab = Math.min(118, w * 0.28), x0 = lab + 26, W = w - x0 - 16, ppu = Math.min(150, 0.72 * W / dy);
  const rows = [
    { nm: "x", v: x, d: dx, col: c.sig, dn: "dx" },
    { nm: "u = 3x + 1", v: u, d: du, col: c.ok, dn: "du" },
    { nm: "y = u²", v: y, d: dy, col: c.miss, dn: "dy" }
  ];
  const Y = [52, 148, 244], st = niceStepC(W / ppu / 5);
  rows.forEach((r, i) => {
    const y0 = Y[i], left = r.v - 18 / ppu, px = v => x0 + (v - left) * ppu;
    txt(ctx, r.nm, 8, y0 + 4, { color: r.col, size: 12.5, w: "700" });
    line(ctx, [[x0, y0], [x0 + W, y0]], c.muted, 1.2);
    for (let t = Math.ceil(left / st) * st; px(t) <= x0 + W; t += st) {
      line(ctx, [[px(t), y0 - 4], [px(t), y0 + 4]], c.muted, 1);
      txt(ctx, fmtTick(t, st), px(t), y0 + 18, { color: c.muted, size: 10, mono: true, align: "center" });
    }
    ctx.save(); ctx.globalAlpha = 0.3; ctx.fillStyle = r.col; ctx.fillRect(px(r.v), y0 - 9, r.d * ppu, 18); ctx.restore();
    ctx.strokeStyle = r.col; ctx.lineWidth = 2; ctx.strokeRect(px(r.v), y0 - 9, r.d * ppu, 18);
    txtBg(ctx, c, `${r.dn} ${eqv(r.d)}`, px(r.v) + Math.max(r.d * ppu, 0) + 8, y0 - 12, { color: r.col, size: 11.5, w: "700" });
    r.px = px;
  });
  for (let i = 0; i < 2; i++) {
    const a = rows[i], b = rows[i + 1];
    line(ctx, [[a.px(a.v), Y[i] + 9], [b.px(b.v), Y[i + 1] - 9]], c.muted, 1, [3, 3]);
    line(ctx, [[a.px(a.v + a.d), Y[i] + 9], [b.px(b.v + b.d), Y[i + 1] - 9]], c.muted, 1, [3, 3]);
    const m = i === 0 ? tr("× 3  (du/dx)", "× 3  (du/dx)") : tr(`× 2u = × ${fx(2 * u, 1)}  (dy/du)`, `× 2u = × ${fx(2 * u, 1)}  (dy/du)`);
    txtBg(ctx, c, m, 8, (Y[i] + Y[i + 1]) / 2 + 4, { color: i === 0 ? c.ok : c.miss, size: 12, w: "700" });
  }
});
function niceStepC(raw) { const p = 10 ** Math.floor(Math.log10(raw)), m = raw / p; return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p; }
function fmtTick(t, st) { const d = Math.max(0, -Math.floor(Math.log10(st) + 1e-9)); return fx(t, d); }
function upd4b() {
  paint(F4b);
  const x = S4b.x, dx = S4b.d, u = 3 * x + 1, du = 3 * dx, y = u * u, dy = (u + du) ** 2 - y;
  $("r4b").textContent = tr(
    `x: ${fx(x)} → ${fx(x + dx)}   dx = ${fx(dx)}\nu: ${fx(u)} → ${fx(u + du)}   du = 3 × dx = ${fx(du)}\ny: ${fx(y)} → ${fx(y + dy)}   dy ${eqv(dy)} ≈ 2u × du = ${fx(2 * u)} × ${fx(du)} ${eqv(2 * u * du)}\ndy/dx ≈ ${fx(dy)} ÷ ${fx(dx)} ${isEx(dy) && isEx(dy / dx, 1) ? "=" : "≈"} ${fx(dy / dx, 1)}. dx → 0이면 정확히 3 × ${fx(2 * u)} = ${fx(6 * u)} (배율끼리 곱한다)`,
    `x: ${fx(x)} → ${fx(x + dx)}   dx = ${fx(dx)}\nu: ${fx(u)} → ${fx(u + du)}   du = 3 × dx = ${fx(du)}\ny: ${fx(y)} → ${fx(y + dy)}   dy ${eqv(dy)} ≈ 2u × du = ${fx(2 * u)} × ${fx(du)} ${eqv(2 * u * du)}\ndy/dx ≈ ${fx(dy)} ÷ ${fx(dx)} ${isEx(dy) && isEx(dy / dx, 1) ? "=" : "≈"} ${fx(dy / dx, 1)}. As dx → 0 it is exactly 3 × ${fx(2 * u)} = ${fx(6 * u)} (the stretch factors multiply)`);
}
bindRange("i4bx", "o4bx", v => fx(v), v => { stopRun(S4b); S4b.x = v; upd4b(); });
bindRange("i4bd", "o4bd", v => fx(v), v => { S4b.d = v; upd4b(); });
$("b4bplay").addEventListener("click", () => {
  S4b.x = 0; runSteps(S4b, 30, () => { S4b.x = Math.min(1.5, S4b.x + 0.05); setRange("i4bx", S4b.x); upd4b(); }, 90);
});

/* ================= 5절 / Section 5 ================= */
// 1D gradient descent: 공이 f(x) = (x − 2)² + 1 위를 한 걸음씩 내려간다. 오른쪽 = 걸음마다 loss
// 1D gradient descent: a ball steps down f(x) = (x − 2)² + 1. Right = the loss at each step
const f5 = x => (x - 2) ** 2 + 1, d5 = x => 2 * (x - 2);
const S5 = { x: 5, eta: 0.1, hist: [], timer: 0, lay: null };
const F5 = fig("cv5", w => (w < 620 ? 560 : 320), (ctx, w, h, c) => {
  const wide = w >= 620, P = wide ? [{ x: 0, y: 0, w: w * 0.64, h }, { x: w * 0.64 + 22, y: 0, w: w * 0.36 - 22, h }] : [{ x: 0, y: 0, w, h: 320 }, { x: 0, y: 330, w, h: 230 }];
  const p = P[0], B = { l: p.x + 40, t: p.y + 30, w: p.w - 52, h: p.h - 78 }, xr = [-1.5, 6.5];
  const A = axes(ctx, c, B, xr, [0, 22], { xt: [-1, 0, 1, 2, 3, 4, 5, 6], yt: [0, 5, 10, 15, 20], xlabel: "x" });
  S5.lay = { B, xr };
  panelTitle(ctx, c, tr("loss f(x) = (x − 2)² + 1 위의 공", "A ball on the loss f(x) = (x − 2)² + 1"), B.l, p.y + 14);
  clipBox(ctx, B);
  line(ctx, curve(A, f5, xr), c.sig, 2.4);
  const pts = [...S5.hist, S5.x];
  for (let i = 1; i < pts.length; i++) line(ctx, [[A.X(pts[i - 1]), A.Y(f5(pts[i - 1]))], [A.X(pts[i]), A.Y(f5(pts[i]))]], c.miss, 1.4, [4, 3]);
  const x = S5.x, m = d5(x), dx = 0.7;
  line(ctx, [[A.X(x - dx), A.Y(f5(x) - m * dx)], [A.X(x + dx), A.Y(f5(x) + m * dx)]], c.ok, 2.4);
  ctx.restore();
  S5.hist.forEach((v, i) => dot(ctx, A.X(v), A.Y(f5(v)), 4, c.bg, c.miss));
  dot(ctx, A.X(x), A.Y(f5(x)), 8, c.miss);
  txtBg(ctx, c, tr(`gradient f′ ${eqv(m)}`, `slope f′ ${eqv(m)}`), A.X(x) + (x > 2 ? -14 : 14), A.Y(f5(x)) - 10, { color: c.ok, size: 12, w: "700", align: x > 2 ? "right" : "left" });
  const xn = x - S5.eta * m, ya = B.t + B.h - 14;
  if (Math.abs(A.X(xn) - A.X(x)) > 6) {
    arrow(ctx, A.X(x), ya, A.X(clamp(xn, xr[0], xr[1])), ya, c.ok, 2.4);
    txtBg(ctx, c, tr(`한 걸음 = η × f′ ${eqv(S5.eta * m)}`, `one step = η × f′ ${eqv(S5.eta * m)}`), (A.X(x) + A.X(clamp(xn, xr[0], xr[1]))) / 2, ya - 8, { color: c.ok, size: 11.5, w: "600", align: "center" });
  }
  txt(ctx, tr("공을 끌어서 시작점을 바꾼다", "drag the ball to change the start"), B.l + 6, B.t + 12, { color: c.muted, size: 11 });
  // 걸음마다 loss
  // Loss at each step
  const q = P[1], C = { l: q.x + 36, t: q.y + 30, w: q.w - 46, h: q.h - 78 }, n = Math.max(10, pts.length);
  const L = pts.map(f5), top = Math.max(10, ...L.filter(isFinite)) * 1.05;
  const A2 = axes(ctx, c, C, [-0.5, n - 0.5], [0, top], { xt: [0, 5, 10, 15, 20, 25, 30].filter(v => v < n), yt: [0, 5, 10, 15, 20].filter(v => v <= top), xlabel: tr("걸음", "step") });
  panelTitle(ctx, c, tr("걸음마다 loss", "Loss at each step"), C.l, q.y + 14);
  const bw = Math.max(2, C.w / n * 0.7);
  L.forEach((v, i) => { const y = A2.Y(Math.min(v, top)); ctx.fillStyle = i === L.length - 1 ? c.miss : c.sig; ctx.globalAlpha = i === L.length - 1 ? 1 : 0.55; ctx.fillRect(A2.X(i) - bw / 2, y, bw, C.t + C.h - y); ctx.globalAlpha = 1; });
  line(ctx, [[C.l, A2.Y(1)], [C.l + C.w, A2.Y(1)]], c.ok, 1.2, [4, 3]);
  txtBg(ctx, c, tr("가장 낮은 loss = 1", "lowest loss = 1"), C.l + C.w - 2, A2.Y(1) - 5, { color: c.ok, size: 10.5, align: "right" });
});
function upd5() {
  paint(F5);
  const x = S5.x, m = d5(x), e = S5.eta, xn = x - e * m;
  const side = Math.abs(m) < 1e-6 ? tr("gradient 0 → 멈춘다", "slope 0 → it stops") : m > 0 ? tr("gradient가 양수 → 왼쪽으로", "positive slope → move left") : tr("gradient가 음수 → 오른쪽으로", "negative slope → move right");
  $("r5").textContent = tr(
    `x ${eqv(x)}, gradient f′(x) ${rel([x])} 2 × (${fx(x)} − 2) ${eqv(m)}\n한 걸음 = η × f′ ${rel([m])} ${fx(e)} × ${paren(m)} ${eqv(e * m)}   (${side})\n새 x ${rel([x, e * m])} ${fx(x)} − ${paren(e * m)} ${eqv(xn)}, loss ${fx(f5(x))} → ${fx(f5(xn))}   (지금까지 ${S5.hist.length} 걸음)`,
    `x ${eqv(x)}, slope f′(x) ${rel([x])} 2 × (${fx(x)} − 2) ${eqv(m)}\none step = η × f′ ${rel([m])} ${fx(e)} × ${paren(m)} ${eqv(e * m)}   (${side})\nnew x ${rel([x, e * m])} ${fx(x)} − ${paren(e * m)} ${eqv(xn)}, loss ${fx(f5(x))} → ${fx(f5(xn))}   (${S5.hist.length} steps so far)`);
}
function step5() { if (S5.hist.length >= 30) return false; S5.hist.push(S5.x); S5.x = S5.x - S5.eta * d5(S5.x); upd5(); }
bindRange("i5e", "o5e", v => fx(v), v => { S5.eta = v; upd5(); });
$("b5step").addEventListener("click", () => { stopRun(S5); step5(); });
$("b5run").addEventListener("click", () => runSteps(S5, 10, step5, 260));
$("b5reset").addEventListener("click", () => { stopRun(S5); S5.x = 5; S5.hist = []; upd5(); });
dragOn(F5, (px, py) => { const L = S5.lay; return L && px >= L.B.l && px <= L.B.l + L.B.w && py >= L.B.t && py <= L.B.t + L.B.h ? 1 : null; }, (k, px) => {
  const L = S5.lay; stopRun(S5);
  S5.x = Math.round(clamp(L.xr[0] + (px - L.B.l) / L.B.w * (L.xr[1] - L.xr[0]), -1.2, 6.2) * 10) / 10; S5.hist = []; upd5();
});

/* ================= 6절 / Section 6 ================= */
// learning rate 네 개를 나란히: 너무 작다, 알맞다, 지그재그, divergence
// Four learning rates side by side: too small, about right, zigzag, divergence
const ETAS6 = [[0.02, "slow"], [0.2, "good"], [0.9, "zig"], [1.05, "div"]];
const F6a = fig("cv6a", w => (w >= 720 ? 220 : 440), (ctx, w, h, c) => {
  const cols = w >= 720 ? 4 : 2, gap = 14, cw = (w - (cols - 1) * gap) / cols, chh = 220, xr = [-3, 7];
  ETAS6.forEach(([eta, kind], i) => {
    const px = (i % cols) * (cw + gap), py = Math.floor(i / cols) * chh;
    const B = { l: px + 28, t: py + 46, w: cw - 36, h: chh - 84 };
    const A = axes(ctx, c, B, xr, [0, 27], { xt: [-2, 2, 6], yt: [0, 25], grid: false });
    const col = kind === "good" ? c.ok : kind === "div" ? c.fa : c.miss;
    const name = { slow: tr("너무 작다: 느리다", "too small: slow"), good: tr("알맞다", "about right"), zig: tr("크다: 지그재그", "large: zigzag"), div: tr("너무 크다: divergence", "too large: diverges") }[kind];
    txt(ctx, `η = ${eta}`, px + 4, py + 14, { color: c.ink, size: 12.5, w: "700", mono: true });
    txt(ctx, name, px + 4, py + 31, { color: col, size: 12, w: "700" });
    clipBox(ctx, B);
    line(ctx, curve(A, f5, xr, 120), c.sig, 1.8);
    let x = 5; const pts = [[A.X(x), A.Y(f5(x))]];
    for (let k = 0; k < 10; k++) { x -= eta * d5(x); pts.push([A.X(x), A.Y(f5(x))]); }
    line(ctx, pts, col, 1.4);
    pts.forEach((p, k) => { ctx.globalAlpha = 0.35 + 0.65 * k / 10; dot(ctx, p[0], p[1], k ? 3 : 4.5, col); ctx.globalAlpha = 1; });
    ctx.restore();
    txt(ctx, tr(`10걸음 뒤 x ${eqv(x)}`, `after 10 steps x ${eqv(x)}`), B.l, B.t + B.h + 30, { color: c.muted, size: 11, mono: false });
    if (Math.abs(x) > 7) txt(ctx, tr("→ 그림 밖으로", "→ off the chart"), px + cw - 4, py + 31, { color: c.fa, size: 11, w: "600", align: "right" });
  });
});
// 걸음마다 x (고정 learning rate)
// x at each step (fixed learning rate)
const S6 = { eta: 0.9 };
function path6() { const xs = [5]; for (let t = 0; t < 30; t++) { const x = xs[t]; xs.push(Math.abs(x) > 1e6 ? x : x - S6.eta * d5(x)); } return xs; }
const F6b = fig("cv6b", 290, (ctx, w, h, c) => {
  const B = { l: 44, t: 28, w: w - 60, h: h - 72 };
  const A = axes(ctx, c, B, [0, 30], [-4, 8], { xt: [0, 5, 10, 15, 20, 25, 30], yt: [-4, -2, 0, 2, 4, 6, 8], xlabel: tr("걸음 t", "step t") });
  panelTitle(ctx, c, tr("걸음마다 x (시작 x = 5)", "x at each step (start x = 5)"), B.l, 16);
  clipBox(ctx, B);
  line(ctx, [[B.l, A.Y(2)], [B.l + B.w, A.Y(2)]], c.ok, 1.6, [6, 4]);
  const xs = path6();
  line(ctx, xs.map((v, t) => [A.X(t), A.Y(clamp(v, -50, 50))]), c.miss, 2);
  xs.forEach((v, t) => { if (v > -4.5 && v < 8.5) dot(ctx, A.X(t), A.Y(v), 3, c.miss); });
  ctx.restore();
  txtBg(ctx, c, tr("바닥 x = 2", "bottom x = 2"), B.l + B.w - 4, A.Y(2) - 6, { color: c.ok, size: 11.5, w: "600", align: "right" });
});
function upd6() {
  paint(F6b);
  const e = S6.eta, k = 1 - 2 * e, xs = path6(), last = xs[30];
  const state = Math.abs(Math.abs(k) - 1) < 1e-9 ? tr("|배율| = 1 → 거리가 그대로: 바닥을 사이에 두고 영원히 왔다 갔다", "|factor| = 1 → the distance stays the same: it bounces across the bottom forever")
    : Math.abs(k) > 1 ? tr("|배율| > 1 → 거리가 커진다: divergence", "|factor| > 1 → the distance grows: divergence")
    : k < 0 ? tr("음수 → 바닥을 넘나들며(지그재그) 줄어든다", "negative → it jumps across the bottom (zigzag) while shrinking")
    : k > 0.9 ? tr("1에 가깝다 → 아주 천천히 줄어든다", "close to 1 → it shrinks very slowly") : tr("0과 1 사이 → 한쪽에서 꾸준히 줄어든다 (부호가 안 바뀜)", "between 0 and 1 → it shrinks steadily from one side (no sign change)");
  const far = v => (Math.abs(v) > 1e5 ? tr(": 아주 멀리 (divergence)", ": very far away (diverged)") : " " + eqv(v, 3));
  $("r6").textContent = tr(
    `η = ${fx(e)} → 걸음마다 바닥까지 거리 × (1 − 2η) = × ${paren(k)}\n${state}\n10걸음 뒤 x${far(xs[10])}, 30걸음 뒤 x${far(last)}`,
    `η = ${fx(e)} → each step multiplies the distance to the bottom by (1 − 2η) = ${paren(k)}\n${state}\nafter 10 steps x${far(xs[10])}; after 30 steps x${far(last)}`);
}
bindRange("i6e", "o6e", v => fx(v), v => { S6.eta = v; upd6(); });

/* ================= 7절 / Section 7 ================= */
// 골짜기가 두 개인 loss. 아래 띠 = 시작점 지도 (그곳에서 출발하면 어느 골짜기에 도착하나)
// A loss with two valleys. Strip below = map of starting points (which valley you end up in from there)
const f7 = x => x ** 4 / 4 - x * x + x / 4, d7 = x => x ** 3 - 2 * x + 0.25;
const G7 = -1.4730, L7 = 1.3470, XR7 = [-2.4, 2.4];
const S7 = { eta: 0.05, x0: 0.5, balls: [0.5], timer: 0, map: null, lay: null };
const rng7 = makeRng(newSeed());
function end7(x, eta) { for (let i = 0; i < 400; i++) { x -= eta * d7(x); if (!isFinite(x) || Math.abs(x) > 50) return NaN; } return x; }
const cls7 = e => (Math.abs(e - G7) < 0.05 ? "g" : Math.abs(e - L7) < 0.05 ? "l" : "x");
function map7() { const n = 240, m = []; for (let i = 0; i < n; i++) { const x = XR7[0] + (XR7[1] - XR7[0]) * (i + 0.5) / n; m.push(cls7(end7(x, S7.eta))); } S7.map = m; }
const F7a = fig("cv7a", 340, (ctx, w, h, c) => {
  const B = { l: 44, t: 26, w: w - 60, h: h - 108 };
  const A = axes(ctx, c, B, XR7, [-2.3, 3.3], { xt: [-2, -1, 0, 1, 2], yt: [-2, -1, 0, 1, 2, 3] });
  S7.lay = { B };
  panelTitle(ctx, c, "f(x) = x⁴/4 − x² + x/4", B.l, 16);
  clipBox(ctx, B);
  line(ctx, curve(A, f7, XR7), c.sig, 2.4);
  ctx.restore();
  dot(ctx, A.X(G7), A.Y(f7(G7)), 6, c.ok); dot(ctx, A.X(L7), A.Y(f7(L7)), 6, c.miss);
  txtBg(ctx, c, tr("가장 낮은 바닥 (global minimum)", "lowest valley (global minimum)"), A.X(G7), A.Y(f7(G7)) + 20, { color: c.ok, size: 11.5, w: "700", align: "center" });
  txtBg(ctx, c, tr("옆 골짜기 (local minimum)", "side valley (local minimum)"), A.X(L7), A.Y(f7(L7)) + 20, { color: c.miss, size: 11.5, w: "700", align: "center" });
  S7.balls.forEach(x => { if (isFinite(x) && x > XR7[0] && x < XR7[1]) dot(ctx, A.X(x), A.Y(f7(x)), 5.5, c.ink, c.bg); });
  if (!S7.map) map7();
  const sy = B.t + B.h + 40, sh = 16, cw = B.w / S7.map.length;
  txt(ctx, tr("시작점 지도: 이 x에서 출발하면 어디에 도착하나 (누르면 그곳에서 출발)", "Start map: where you end up when you start at this x (click to start there)"), B.l, sy - 8, { color: c.muted, size: 11 });
  S7.map.forEach((k, i) => { ctx.fillStyle = k === "g" ? c.ok : k === "l" ? c.miss : c.line; ctx.globalAlpha = 0.8; ctx.fillRect(B.l + i * cw, sy, cw + 0.6, sh); ctx.globalAlpha = 1; });
  arrowS(ctx, A.X(S7.x0), sy + sh + 14, A.X(S7.x0), sy + sh + 2, c.ink, 1.6);
});
function upd7() {
  paint(F7a);
  const e = end7(S7.x0, S7.eta), k = cls7(e), frac = S7.map ? S7.map.filter(v => v === "l").length / S7.map.length : 0;
  const res = k === "g" ? tr("global minimum (가장 낮은 바닥)에 도착", "reached the global minimum (the lowest valley)") : k === "l" ? tr(`local minimum에 갇혔다 (가장 낮은 바닥은 x ≈ ${fx(G7)}, loss ${fx(f7(G7))})`, `trapped in the local minimum (the lowest valley is at x ≈ ${fx(G7)}, loss ${fx(f7(G7))})`) : tr("바닥에 닿지 못했다 (튀어 나감)", "did not settle in a valley (bounced away)");
  $("r7").textContent = tr(
    `시작 x = ${fx(S7.x0)} → 도착 x ${isFinite(e) ? eqv(e) : "= ∞"}${isFinite(e) ? `, loss ${fx(f7(e))}` : ""}\n→ ${res}\nη = ${fx(S7.eta)}일 때 시작점의 ${Math.round(frac * 100)}%가 local minimum으로 간다`,
    `start x = ${fx(S7.x0)} → end x ${isFinite(e) ? eqv(e) : "= ∞"}${isFinite(e) ? `, loss ${fx(f7(e))}` : ""}\n→ ${res}\nwith η = ${fx(S7.eta)}, ${Math.round(frac * 100)}% of starting points end in the local minimum`);
}
function roll7(starts) {
  S7.balls = starts.slice();
  runSteps(S7, 120, () => { S7.balls = S7.balls.map(x => (isFinite(x) && Math.abs(x) < 50 ? x - S7.eta * d7(x) : NaN)); paint(F7a); }, 40, upd7);
}
bindRange("i7e", "o7e", v => fx(v), v => { stopRun(S7); S7.eta = v; map7(); S7.balls = [S7.x0]; upd7(); });
$("b7roll").addEventListener("click", () => roll7([S7.x0]));
$("b7rand").addEventListener("click", () => roll7(Array.from({ length: 20 }, () => XR7[0] + 0.1 + rng7.u() * (XR7[1] - XR7[0] - 0.2))));
dragOn(F7a, (px, py) => { const L = S7.lay; return L && px >= L.B.l && px <= L.B.l + L.B.w ? 1 : null; }, (k, px) => {
  const L = S7.lay; S7.x0 = Math.round(clamp(XR7[0] + (px - L.B.l) / L.B.w * (XR7[1] - XR7[0]), -2.3, 2.3) * 100) / 100;
  stopRun(S7); S7.balls = [S7.x0]; upd7();
});
F7a.cv.addEventListener("pointerup", () => { if (!S7.timer) roll7([S7.x0]); });

// saddle point: f(x, y) = x² + y⁴/4 − y²/2. (0, 0)에서 gradient 0이지만 바닥이 아니다
// Saddle point: f(x, y) = x² + y⁴/4 − y²/2. The slope is 0 at (0, 0), but it is not a bottom
const f7b = (x, y) => x * x + y ** 4 / 4 - y * y / 2, g7b = (x, y) => [2 * x, y ** 3 - y];
const S7b = { p0: [1.5, 0], path: [[1.5, 0]], timer: 0, lay: null };
const F7b = fig("cv7b", w => Math.round(clamp(w * 0.55, 230, 360)) + 36, (ctx, w, h, c) => {
  const B = { l: 40, t: 12, w: w - 54, h: h - 44 }, R = equalRange(B, 1.6);
  S7b.lay = { B, R };
  contour(ctx, c, B, f7b, R.xr, R.yr, "saddle");
  const A = axes(ctx, c, B, R.xr, R.yr, { xt: intTicks(R.xr), yt: [-1, 0, 1], grid: false });
  const P = S7b.path;
  clipBox(ctx, B);
  line(ctx, P.map(p => [A.X(p[0]), A.Y(p[1])]), c.miss, 2.2);
  ctx.restore();
  [[0, 1], [0, -1]].forEach(p => dot(ctx, A.X(p[0]), A.Y(p[1]), 5.5, c.ok));
  txtBg(ctx, c, tr("바닥", "bottom"), A.X(0) + 10, A.Y(1) + 4, { color: c.ok, size: 11.5, w: "700" });
  txtBg(ctx, c, tr("바닥", "bottom"), A.X(0) + 10, A.Y(-1) + 4, { color: c.ok, size: 11.5, w: "700" });
  const s = 6, X0 = A.X(0), Y0 = A.Y(0);
  line(ctx, [[X0 - s, Y0 - s], [X0 + s, Y0 + s]], c.fa, 2.4); line(ctx, [[X0 - s, Y0 + s], [X0 + s, Y0 - s]], c.fa, 2.4);
  txtBg(ctx, c, "saddle point", X0 - 10, Y0 - 10, { color: c.fa, size: 11.5, w: "700", align: "right" });
  dot(ctx, A.X(P[0][0]), A.Y(P[0][1]), 5, c.ink);
  const e = P[P.length - 1]; dot(ctx, A.X(e[0]), A.Y(e[1]), 5.5, c.miss, c.bg);
});
function upd7b() {
  paint(F7b);
  const P = S7b.path, e = P[P.length - 1], n = P.length - 1, g = g7b(...e), gm = Math.hypot(...g);
  const near = P.findIndex(p => Math.hypot(p[0], p[1]) < 0.15), out = P.findIndex((p, i) => i > near && near >= 0 && Math.abs(p[1]) > 0.5);
  const stuck = gm < 1e-3 && Math.abs(e[1]) < 0.05;
  const msg = stuck ? tr("saddle point에 멈췄다: gradient는 (0, 0)인데 바닥이 아니다 (y 쪽으로는 더 내려갈 수 있다)", "stopped at the saddle point: the slope is (0, 0), but it is not a bottom (going along y would still go down)")
    : Math.abs(Math.abs(e[1]) - 1) < 0.02 && Math.abs(e[0]) < 0.02 ? (near >= 0 && out > near ? tr(`바닥에 도착. saddle point 근처에서 ${out - near} 걸음 동안 거의 멈춰 있었다`, `reached a bottom, after crawling near the saddle point for ${out - near} steps`) : tr("바닥에 도착", "reached a bottom")) : tr("아직 가는 중", "still on the way");
  $("r7b").textContent = tr(
    `시작 (${fx(P[0][0])}, ${fx(P[0][1], 3)}) → ${n} 걸음 뒤 (${fx(e[0])}, ${fx(e[1], 3)}), loss ${fx(f7b(...e), 3)}\n→ ${msg}`,
    `start (${fx(P[0][0])}, ${fx(P[0][1], 3)}) → after ${n} steps (${fx(e[0])}, ${fx(e[1], 3)}), loss ${fx(f7b(...e), 3)}\n→ ${msg}`);
}
function roll7b(p0) {
  S7b.p0 = p0; S7b.path = [p0.slice()];
  runSteps(S7b, 100, () => {
    for (let r = 0; r < 3; r++) { const [x, y] = S7b.path[S7b.path.length - 1], g = g7b(x, y); S7b.path.push([x - 0.1 * g[0], y - 0.1 * g[1]]); }
    upd7b();
  }, 30);
}
$("b7s0").addEventListener("click", () => roll7b([1.5, 0]));
$("b7s1").addEventListener("click", () => roll7b([1.5, 0.001]));
dragOn(F7b, (px, py) => 1, (k, px, py) => {
  const L = S7b.lay; if (!L) return;
  const x = L.R.xr[0] + (px - L.B.l) / L.B.w * (L.R.xr[1] - L.R.xr[0]), y = L.R.yr[1] - (py - L.B.t) / L.B.h * (L.R.yr[1] - L.R.yr[0]);
  stopRun(S7b); S7b.p0 = [clamp(x, L.R.xr[0], L.R.xr[1]), clamp(y, -1.6, 1.6)]; S7b.path = [S7b.p0.slice()]; upd7b();
});
F7b.cv.addEventListener("pointerup", () => { if (!S7b.timer) roll7b(S7b.p0); });

/* ================= 8절 / Section 8 ================= */
// 2D gradient descent: 등고선 위에서 gradient 화살표와 걷는 경로. 작은 회색 화살표 = 그 자리의 내리막 방향
// 2D gradient descent: the gradient arrow and the path on a contour map. Small grey arrows = the downhill direction at each spot
const S8 = { k: 3, eta: 0.1, p0: [2, 1], dir: -1, path: [], timer: 0, lay: null };
const f8 = (x, y) => x * x + S8.k * y * y, g8 = (x, y) => [2 * x, 2 * S8.k * y];
const F8 = fig("cv8", w => Math.round(clamp(w * 0.58, 250, 400)) + 30, (ctx, w, h, c) => {
  const B = { l: 36, t: 12, w: w - 50, h: h - 42 }, R = equalRange(B, 2.2);
  S8.lay = { B, R };
  contour(ctx, c, B, f8, R.xr, R.yr, "bowl" + S8.k);
  const A = axes(ctx, c, B, R.xr, R.yr, { xt: intTicks(R.xr), yt: [-2, -1, 0, 1, 2], grid: false });
  // 내리막(또는 오르막) 방향 화살표 밭
  // Field of downhill (or uphill) arrows
  const sp = 44;
  for (let px = B.l + sp / 2; px < B.l + B.w; px += sp) for (let py = B.t + sp / 2; py < B.t + B.h; py += sp) {
    const x = R.xr[0] + (px - B.l) / B.w * (R.xr[1] - R.xr[0]), y = R.yr[1] - (py - B.t) / B.h * (R.yr[1] - R.yr[0]), g = g8(x, y), m = Math.hypot(...g);
    if (m < 1e-6) continue;
    const ux = S8.dir * g[0] / m, uy = S8.dir * g[1] / m;
    ctx.globalAlpha = 0.55; arrowS(ctx, px - ux * 7, py + uy * 7, px + ux * 7, py - uy * 7, c.muted, 1.2, 4); ctx.globalAlpha = 1;
  }
  const P = S8.path;
  clipBox(ctx, B);
  line(ctx, P.map(p => [A.X(p[0]), A.Y(p[1])]), c.miss, 2.2);
  P.forEach(p => dot(ctx, A.X(p[0]), A.Y(p[1]), 2.6, c.miss));
  ctx.restore();
  // 시작점의 gradient와 두 component
  // Gradient at the start and its two components
  const [x0, y0] = S8.p0, g = g8(x0, y0), gm = Math.hypot(...g), sc = gm > 0 ? Math.min(0.2, 1.3 / gm) : 0;
  const X0 = A.X(x0), Y0 = A.Y(y0), gx = A.X(x0 + g[0] * sc) - X0, gy = A.Y(y0 + g[1] * sc) - Y0;
  if (gm > 1e-6) {
    arrowS(ctx, X0, Y0, X0 + gx, Y0, c.sig, 2, 7);
    arrowS(ctx, X0 + gx, Y0, X0 + gx, Y0 + gy, c.vio, 2, 7);
    arrowS(ctx, X0, Y0, X0 + gx, Y0 + gy, c.fa, 2.6, 9);
    txtBg(ctx, c, `∂f/∂x = ${fx(g[0], 1)}`, X0 + gx / 2, Y0 + (gy < 0 ? 16 : -8), { color: c.sig, size: 11.5, w: "700", align: "center" });
    const right = gx >= 0 ? X0 + gx + 96 < B.l + B.w : X0 + gx - 96 < B.l;
    txtBg(ctx, c, `∂f/∂y = ${fx(g[1], 1)}`, X0 + gx + (right ? 8 : -8), Y0 + gy / 2 + 4, { color: c.vio, size: 11.5, w: "700", align: right ? "left" : "right" });
    txtBg(ctx, c, "∇f", X0 + gx * 0.55 - (gx >= 0 ? 12 : -12), Y0 + gy * 0.55 - 6, { color: c.fa, size: 13, w: "700", align: gx >= 0 ? "right" : "left" });
  }
  dot(ctx, X0, Y0, 5.5, c.ink);
  txtBg(ctx, c, tr("누르면 그 자리에서 출발", "click to start there"), B.l + 6, B.t + B.h - 6, { color: c.ink, size: 11 });
});
function upd8() {
  paint(F8);
  const [x, y] = S8.p0, g = g8(x, y), e = S8.eta, s = S8.dir, n = [x + s * e * g[0], y + s * e * g[1]], P = S8.path, last = P[P.length - 1];
  const far = Math.hypot(...last) > 50;
  $("r8").textContent = tr(
    `시작 (${fx(x)}, ${fx(y)}), loss f = ${paren(x)}² + ${fx(S8.k, 1)} × ${paren(y)}² ${eqv(f8(x, y))}\n∇f = (2x, 2·${fx(S8.k, 1)}·y) ${rel(g)} (${fx(g[0])}, ${fx(g[1])}) → 가장 가파른 오르막 방향 (빨강)\n한 걸음 = ${s < 0 ? "−" : "+"}η∇f ${rel([s * e * g[0], s * e * g[1]])} (${fx(s * e * g[0])}, ${fx(s * e * g[1])}) → (${fx(n[0])}, ${fx(n[1])}), loss ${fx(f8(...n))}\n${P.length - 1} 걸음 뒤 ${far ? "아주 멀리 (divergence)" : `(${fx(last[0])}, ${fx(last[1])}), loss ${fx(f8(...last))}`}`,
    `start (${fx(x)}, ${fx(y)}), loss f = ${paren(x)}² + ${fx(S8.k, 1)} × ${paren(y)}² ${eqv(f8(x, y))}\n∇f = (2x, 2·${fx(S8.k, 1)}·y) ${rel(g)} (${fx(g[0])}, ${fx(g[1])}) → the steepest uphill direction (red)\none step = ${s < 0 ? "−" : "+"}η∇f ${rel([s * e * g[0], s * e * g[1]])} (${fx(s * e * g[0])}, ${fx(s * e * g[1])}) → (${fx(n[0])}, ${fx(n[1])}), loss ${fx(f8(...n))}\nafter ${P.length - 1} steps ${far ? "very far away (diverged)" : `(${fx(last[0])}, ${fx(last[1])}), loss ${fx(f8(...last))}`}`);
}
function roll8() {
  S8.path = [S8.p0.slice()];
  runSteps(S8, 40, () => {
    const [x, y] = S8.path[S8.path.length - 1]; if (Math.hypot(x, y) > 50) return false;
    const g = g8(x, y); S8.path.push([x + S8.dir * S8.eta * g[0], y + S8.dir * S8.eta * g[1]]); upd8();
  }, 70, upd8);
}
bindRange("i8k", "o8k", v => fx(v, 1), v => { S8.k = v; roll8(); });
bindRange("i8e", "o8e", v => fx(v), v => { S8.eta = v; roll8(); });
bindSeg("g8d", v => { S8.dir = +v; roll8(); });
$("b8run").addEventListener("click", roll8);
dragOn(F8, () => 1, (k, px, py) => {
  const L = S8.lay; if (!L) return;
  S8.p0 = [L.R.xr[0] + (px - L.B.l) / L.B.w * (L.R.xr[1] - L.R.xr[0]), L.R.yr[1] - (py - L.B.t) / L.B.h * (L.R.yr[1] - L.R.yr[0])].map(v => Math.round(v * 10) / 10);
  stopRun(S8); S8.path = [S8.p0.slice()]; upd8();
});
F8.cv.addEventListener("pointerup", () => { if (!S8.timer) roll8(); });

/* ================= 9절 / Section 9 ================= */
// layer 10개를 거꾸로 지나며 gradient에 layer마다 a가 곱해진다. 막대 = 각 layer가 받는 gradient (log 눈금)
// Going back through 10 layers multiplies the gradient by a at each layer. Bars = the gradient each layer receives (log scale)
const S9 = { a: 0.25, shown: 11, timer: 0 };
const F9 = fig("cv9", 320, (ctx, w, h, c) => {
  const B = { l: 52, t: 40, w: w - 64, h: h - 104 }, n = 11, cw = B.w / n;
  const A = axes(ctx, c, B, [0, n], [-7, 2], { xt: [], yt: [[-6, "10⁻⁶"], [-4, "10⁻⁴"], [-2, "0.01"], [0, "1"], [2, "100"]] });
  panelTitle(ctx, c, tr("각 layer가 받는 gradient의 크기 (세로는 log 눈금: 한 칸 = 100배)", "Size of the gradient each layer receives (log scale: one grid line = ×100)"), B.l, 16);
  arrowS(ctx, B.l + B.w - 6, B.t - 10, B.l + 6, B.t - 10, c.muted, 1.4, 6);
  txtBg(ctx, c, tr(`backpropagation: layer를 지날 때마다 × ${fx(S9.a)}`, `backprop: × ${fx(S9.a)} at every layer`), B.l + B.w / 2, B.t - 6, { color: c.muted, size: 11.5, w: "600", align: "center" });
  for (let k = 0; k < n; k++) {
    const v = S9.a ** k, lg = Math.log10(v), xc = B.l + (n - 1 - k + 0.5) * cw, bw = Math.min(34, cw * 0.62);
    const lab = k === 0 ? tr("출력", "out") : String(n - k);
    txt(ctx, lab, xc, B.t + B.h + 16, { color: c.muted, size: 11, align: "center", mono: k > 0 });
    if (k >= S9.shown) continue;
    const yTop = A.Y(clamp(lg, -7, 2)), bad = v < 1e-2 || v > 10, col = bad ? c.fa : c.ok;
    ctx.fillStyle = col; ctx.globalAlpha = 0.75; ctx.fillRect(xc - bw / 2, Math.min(yTop, A.Y(-7)), bw, Math.abs(A.Y(-7) - yTop)); ctx.globalAlpha = 1;
    if (cw > 44 || k === 0 || k === n - 1) txt(ctx, sci(v), xc, Math.max(B.t + 10, yTop - 5), { color: col, size: 10, mono: true, align: "center" });
  }
  txt(ctx, tr("layer 번호 (layer 1 = 입력 쪽)", "layer (layer 1 = the input side)"), B.l + B.w / 2, B.t + B.h + 34, { color: c.muted, size: 11.5, align: "center" });
});
function upd9() {
  paint(F9);
  const a = S9.a, v = a ** 10;
  const st = v < 1e-2 ? tr("거의 0 → layer 1은 거의 배우지 못한다 (vanishing gradient)", "almost 0 → layer 1 barely learns (vanishing gradient)")
    : v > 10 ? tr("너무 크다 → layer 1의 걸음이 너무 커서 튄다 (exploding gradient)", "far too large → layer 1 takes huge jumps (exploding gradient)")
    : v >= 0.5 && v <= 2 ? tr("1에 가깝다 → 모든 layer가 비슷하게 배운다", "close to 1 → every layer learns at a similar pace")
    : v < 1 ? tr(`줄어든다 → layer 1의 gradient는 출력 쪽의 약 1/${Math.round(1 / v)}`, `shrinking → layer 1 gets about 1/${Math.round(1 / v)} of the output's gradient`)
    : tr(`커진다 → layer 1의 gradient는 출력 쪽의 약 ${fx(v, 1)}배`, `growing → layer 1 gets about ${fx(v, 1)} times the output's gradient`);
  const rr = Math.abs(a - 1) < 1e-9 ? "=" : "≈";
  $("r9").textContent = tr(
    `layer마다 × ${fx(a)}${Math.abs(a - 0.25) < 1e-9 ? " (sigmoid의 gradient는 최대 0.25)" : ""}\nlayer 1이 받는 gradient = ${fx(a)}¹⁰ ${rr} ${sci(v)}\n→ ${st}`,
    `× ${fx(a)} at every layer${Math.abs(a - 0.25) < 1e-9 ? " (the slope of a sigmoid is at most 0.25)" : ""}\ngradient reaching layer 1 = ${fx(a)}¹⁰ ${rr} ${sci(v)}\n→ ${st}`);
}
bindRange("i9a", "o9a", v => fx(v), v => { stopRun(S9); S9.a = v; S9.shown = 11; upd9(); });
bindSeg("g9p", v => { stopRun(S9); S9.a = +v; S9.shown = 11; setRange("i9a", S9.a); upd9(); });
$("b9play").addEventListener("click", () => { S9.shown = 0; upd9(); runSteps(S9, 11, () => { S9.shown++; paint(F9); }, 220); });

/* ================= 새 그림 (2026-12-24) / New figures (2026-12-24) ================= */
// 둥근 상자, 끝의 0을 지운 숫자 ("=" 또는 "≈"와 함께)
// Rounded box, numbers with trailing zeros removed (with "=" or "≈")
function rrect(ctx, x, y, w, h, r, fill, stroke, lw = 1.2) {
  ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r); ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
  if (fill) { ctx.fillStyle = fill; ctx.fill(); } if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke(); }
}
const trimN = (v, d = 4) => fx(v, d).replace(/(\.\d*?)0+$/, "$1").replace(/\.$/, "");
const eqT = (v, d = 4) => (isEx(v, d) ? "= " : "≈ ") + trimN(v, d);
const parT = (v, d = 4) => (v < 0 ? "(" + trimN(v, d) + ")" : trimN(v, d));
function textW(ctx, s, size = 11.5, w = "400", mono = false) { ctx.save(); ctx.font = w + " " + size + "px " + (mono ? FM : FS); const v = ctx.measureText(s).width; ctx.restore(); return v; }
// 0 → 1 시간 animation (움직임 줄이기 설정이면 바로 끝)
// 0 → 1 timed animation (jumps to the end with reduced motion)
function animate(S, key, to, ms, onFrame, done) {
  cancelAnimationFrame(S.raf);
  if (reduceMotion) { S[key] = to; onFrame(); if (done) done(); return; }
  const from = S[key], t0 = performance.now();
  const tick = now => { const k = clamp((now - t0) / ms, 0, 1); S[key] = from + (to - from) * k; onFrame(); if (k < 1) S.raf = requestAnimationFrame(tick); else if (done) done(); };
  S.raf = requestAnimationFrame(tick);
}

/* ---- 2절 둘째 그림: 두 점을 잇는 직선이 tangent line이 된다 (h → 0) ----
   Section 2, second figure: the line through two points becomes the tangent line (h → 0)
   f(x) = x³, x = 2. (2, 8)과 (2 + h, f(2 + h))를 잇는 직선의 gradient = (f(2 + h) − 8) / h = 12 + 6h + h² → h → 0이면 12
   f(x) = x³ at x = 2. Slope of the line through (2, 8) and (2 + h, f(2 + h)) = (f(2 + h) − 8) / h = 12 + 6h + h² → 12 as h → 0 */
const H2b = [1, 0.5, 0.2, 0.1, 0.05, 0.01, 0.001];
const S2b = { i: 0, timer: 0 };
const f2b = x => x ** 3, sec2b = hh => (f2b(2 + hh) - 8) / hh;
const F2b = fig("cv2b", w => (stacked(w, 250, 2, 28) ? 620 : 320), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 250), hh = H2b[S2b.i], m = sec2b(hh);
  {
    const p = P[0], B = { l: p.x + 40, t: p.y + 48, w: p.w - 50, h: p.h - 92 }, xr = [0.9, 3.3];
    const A = axes(ctx, c, B, xr, [0, 30], { xt: [1, 2, 3], yt: [0, 10, 20, 30], xlabel: "x" });
    panelTitle(ctx, c, tr("f(x) = x³, x = 2에서", "f(x) = x³ at x = 2"), B.l, p.y + 14);
    txt(ctx, tr(`주황 gradient = 세로 ÷ 가로 = ${trimN(f2b(2 + hh) - 8, 9)} ÷ ${hh}`, `orange slope = rise ÷ run = ${trimN(f2b(2 + hh) - 8, 9)} ÷ ${hh}`), B.l, p.y + 32, { color: c.miss, size: 11.5, w: "600" });
    clipBox(ctx, B);
    line(ctx, curve(A, f2b, xr), c.sig, 2.4);
    const L = (s, x) => 8 + s * (x - 2);
    line(ctx, [[A.X(xr[0]), A.Y(L(12, xr[0]))], [A.X(xr[1]), A.Y(L(12, xr[1]))]], c.ok, 1.8, [6, 4]);
    line(ctx, [[A.X(xr[0]), A.Y(L(m, xr[0]))], [A.X(xr[1]), A.Y(L(m, xr[1]))]], c.miss, 2.2);
    const x1 = 2 + hh, y1 = f2b(x1);
    line(ctx, [[A.X(2), A.Y(8)], [A.X(x1), A.Y(8)]], c.ink, 1.3, [4, 3]);
    line(ctx, [[A.X(x1), A.Y(8)], [A.X(x1), A.Y(y1)]], c.ink, 1.3, [4, 3]);
    ctx.restore();
    dot(ctx, A.X(2), A.Y(8), 5.5, c.ink);
    dot(ctx, A.X(x1), A.Y(y1), 5, c.miss);
    if (A.X(x1) - A.X(2) > 26) {
      txtBg(ctx, c, `h = ${hh}`, (A.X(2) + A.X(x1)) / 2, A.Y(8) + 16, { color: c.ink, size: 11.5, w: "600", align: "center" });
      const rs = trimN(y1 - 8, 9), right = A.X(x1) + 8 + textW(ctx, rs, 11.5, "600") < B.l + B.w;
      txtBg(ctx, c, rs, A.X(x1) + (right ? 6 : -6), (A.Y(8) + A.Y(y1)) / 2 + 4, { color: c.ink, size: 11.5, w: "600", align: right ? "left" : "right" });
    } else txtBg(ctx, c, tr("h가 아주 작아 두 점이 거의 겹친다", "h is tiny: the two points almost coincide"), A.X(2) + 10, A.Y(8) + 18, { color: c.ink, size: 11, w: "600" });
    // 범례: 그림 오른쪽 아래의 빈 곳 / legend in the empty lower-right corner
    const lx = B.l + B.w - 6, ly = B.t + B.h - 26;
    txt(ctx, tr("— 두 점을 잇는 직선", "— line through the two points"), lx, ly, { color: c.miss, size: 11, w: "600", align: "right" });
    txt(ctx, tr("- - tangent line (gradient 12)", "- - tangent line (slope 12)"), lx, ly + 15, { color: c.ok, size: 11, w: "600", align: "right" });
  }
  {
    const p = P[1], B = { l: p.x + 44, t: p.y + 48, w: p.w - 56, h: p.h - 92 };
    const A = axes(ctx, c, B, [0.25, -3.25], [11, 20], { xt: [[0, "1"], [-1, "0.1"], [-2, "0.01"], [-3, "0.001"]], yt: [12, 14, 16, 18, 20], xlabel: tr("h (오른쪽일수록 작다, log 눈금)", "h (smaller to the right, log scale)") });
    panelTitle(ctx, c, tr("주황 직선의 gradient", "Slope of the orange line"), B.l, p.y + 14);
    txt(ctx, tr("h → 0이면 12 (tangent line의 gradient)", "as h → 0 it goes to 12 (the tangent's slope)"), B.l, p.y + 32, { color: c.ok, size: 11.5, w: "600" });
    line(ctx, [[B.l, A.Y(12)], [B.l + B.w, A.Y(12)]], c.ok, 1.6, [6, 4]);
    txtBg(ctx, c, "f′(2) = 3 × 2² = 12", B.l + B.w - 4, A.Y(12) - 7, { color: c.ok, size: 11, w: "600", align: "right" });
    const pts = H2b.map(v => [A.X(Math.log10(v)), A.Y(sec2b(v))]);
    if (S2b.i > 0) line(ctx, pts.slice(0, S2b.i + 1), c.miss, 1.4);
    H2b.forEach((v, k) => dot(ctx, pts[k][0], pts[k][1], k === S2b.i ? 6 : 3.5, k <= S2b.i ? c.miss : c.bg, c.miss));
    const q = pts[S2b.i], s = trimN(m, 6), right = q[0] + 10 + textW(ctx, s, 12, "700") < B.l + B.w;
    txtBg(ctx, c, s, q[0] + (right ? 10 : -10), q[1] - 8, { color: c.miss, size: 12, w: "700", align: right ? "left" : "right" });
  }
});
function upd2b() {
  paint(F2b);
  const hh = H2b[S2b.i], y1 = f2b(2 + hh), m = sec2b(hh);
  $("i2bh").value = S2b.i; $("o2bh").textContent = String(hh);
  $("r2b").textContent = tr(
    `h = ${hh}: gradient = (f(2 + h) − f(2)) ÷ h = (${trimN(y1, 9)} − 8) ÷ ${hh} = ${trimN(m, 6)}\n규칙으로 구한 tangent line의 gradient f′(2) = 3 × 2² = 12. 차이 ${trimN(m - 12, 6)} → h를 줄일수록 0에 가까워진다`,
    `h = ${hh}: slope = (f(2 + h) − f(2)) ÷ h = (${trimN(y1, 9)} − 8) ÷ ${hh} = ${trimN(m, 6)}\nThe tangent's slope from the rule is f′(2) = 3 × 2² = 12. The gap ${trimN(m - 12, 6)} shrinks towards 0 as h shrinks`);
}
bindRange("i2bh", "o2bh", v => String(H2b[v]), v => { stopRun(S2b); S2b.i = v; upd2b(); });
$("b2bplay").addEventListener("click", () => { S2b.i = 0; upd2b(); runSteps(S2b, H2b.length - 1, () => { S2b.i++; upd2b(); }, 650); });

/* ---- 4절 둘째 그림: 계산 그래프로 보는 chain rule. 앞으로 = 작은 변화가 흘러가며 커진다, 뒤로 = 배율을 곱해 온다 ----
   Section 4, second figure: the chain rule as a computation graph. Forward = a small change grows as it flows; backward = the factors are multiplied on the way back
   y = u², u = 3x + 1. 앞으로: dx = 0.1 → du = 3 dx → dy = (u + du)² − u². 뒤로: dy/dy = 1 → × 2u → × 3 = dy/dx
   y = u², u = 3x + 1. Forward: dx = 0.1 → du = 3 dx → dy = (u + du)² − u². Backward: dy/dy = 1 → × 2u → × 3 = dy/dx */
const S4c = { x: 1, mode: "fwd", t: 2, raf: 0 };
const F4c = fig("cv4c", w => (w >= 560 ? 240 : 234), (ctx, w, h, c) => {
  const x = S4c.x, dx = 0.1, u = 3 * x + 1, du = 3 * dx, y = u * u, dy = (u + du) ** 2 - y, fwd = S4c.mode === "fwd", t = S4c.t;
  const r = w >= 560 ? 26 : 21, cy = 86, N = [10 + r, w / 2, w - 10 - r], pc = fwd ? c.miss : c.fa;
  panelTitle(ctx, c, fwd ? tr("앞으로: x를 0.1 밀면 그 변화가 함수를 지날 때마다 커진다", "Forward: nudge x by 0.1; the change grows at each function") : tr("뒤로 (backprop): y에서 1로 시작해 배율을 곱하며 x로 온다", "Backward (backprop): start with 1 at y, multiply back to x"), 8, 18);
  const boxes = [{ a: 0, b: 1, f: "u = 3x + 1", d: "du/dx = 3", col: c.ok }, { a: 1, b: 2, f: "y = u²", d: `dy/du = 2u = ${fx(2 * u)}`, col: c.miss }];
  const geo = bx => { const x0 = N[bx.a] + r + 2, x1 = N[bx.b] - r - 2, mx = (x0 + x1) / 2; return { x0, x1, mx, bw: Math.min(150, x1 - x0 - 16), bh: 40 }; };
  boxes.forEach(bx => {
    const { x0, x1, mx, bw } = geo(bx);
    line(ctx, [[x0, cy], [mx - bw / 2, cy]], fwd ? c.muted : c.fa, 1.5);
    line(ctx, [[mx + bw / 2, cy], [x1, cy]], fwd ? c.muted : c.fa, 1.5);
    if (fwd) arrowS(ctx, x1 - 12, cy, x1, cy, c.muted, 1.5, 7); else arrowS(ctx, x0 + 12, cy, x0, cy, c.fa, 1.5, 7);
  });
  // 움직이는 점 (상자 뒤로 지나간다): 앞으로는 x → y, 뒤로는 y → x / moving pulse (passes behind the boxes): x → y forward, y → x backward
  if (t < 2) {
    const k = clamp(Math.floor(t), 0, 1), fr = clamp(t - k, 0, 1), a = fwd ? N[k] : N[2 - k], b = fwd ? N[k + 1] : N[1 - k];
    dot(ctx, a + (b - a) * fr, cy, 7, pc, c.bg);
  }
  boxes.forEach(bx => {
    const { mx, bw, bh } = geo(bx);
    rrect(ctx, mx - bw / 2, cy - bh / 2, bw, bh, 7, c.bg, bx.col, 1.6);
    txt(ctx, bx.f, mx, cy - 3, { color: c.ink, size: 12, w: "600", align: "center" });
    txt(ctx, bx.d, mx, cy + 13, { color: bx.col, size: 11, w: "700", align: "center" });
  });
  ["x", "u", "y"].forEach((nm, i) => { dot(ctx, N[i], cy, r, c.bg, c.ink); txt(ctx, nm, N[i], cy + 6, { color: [c.sig, c.ok, c.miss][i], size: 17, w: "700", align: "center" }); });
  // 각 node 아래의 숫자와 막대 (지나간 node만) / numbers and bars under each node (only nodes already reached)
  const lines = fwd ? [
    [["dx = 0.10", c.sig], [`x: ${fx(x)} → ${fx(x + dx)}`, c.muted]],
    [[`du = 3 × 0.10 = ${fx(du)}`, c.ok], [`u: ${fx(u)} → ${fx(u + du)}`, c.muted]],
    [[`dy ${eqv(dy)}`, c.miss], [`≈ 2u × du ${eqv(2 * u * du)}`, c.miss], [`y: ${fx(y)} → ${fx(y + dy)}`, c.muted]]
  ] : [
    [["dy/dx", c.sig], [`= ${fx(2 * u)} × 3 = ${fx(6 * u)}`, c.sig]],
    [["dy/du", c.ok], [`= 1 × ${fx(2 * u)} = ${fx(2 * u)}`, c.ok]],
    [["dy/dy = 1", c.fa], [tr("(출발)", "(start)"), c.muted]]
  ];
  const reach = i => (fwd ? i <= t + 1e-9 : 2 - i <= t + 1e-9);
  const vals = fwd ? [dx, du, dy] : [6 * u, 2 * u, 1], top = fwd ? 3.4 : 33, maxW = w / 3 - 24;
  lines.forEach((L, i) => {
    if (!reach(i)) return;
    const al = i === 0 ? "left" : i === 2 ? "right" : "center", ax = i === 0 ? 8 : i === 2 ? w - 8 : N[1];
    L.forEach(([s, col2], j) => txt(ctx, s, ax, cy + r + 22 + j * 16, { color: col2, size: 11.5, w: j === 0 ? "700" : "400", align: al }));
    const bw = clamp(vals[i] / top * maxW, 2, maxW), by = cy + r + 70, bx0 = al === "left" ? ax : al === "right" ? ax - bw : ax - bw / 2;
    ctx.save(); ctx.globalAlpha = 0.35; ctx.fillStyle = [c.sig, c.ok, c.miss][i]; ctx.fillRect(bx0, by, bw, 12); ctx.restore();
    ctx.strokeStyle = [c.sig, c.ok, c.miss][i]; ctx.lineWidth = 1.2; ctx.strokeRect(bx0 + 0.5, by + 0.5, bw - 1, 11);
  });
  txt(ctx, fwd ? tr("막대 = 그 자리의 변화 크기", "bar = size of the change at that node") : tr("막대 = 그 자리까지 곱한 배율", "bar = factor multiplied so far"), w / 2, h - 8, { color: c.muted, size: 11, align: "center" });
});
function upd4c() {
  paint(F4c);
  const x = S4c.x, u = 3 * x + 1, dy = (u + 0.3) ** 2 - u * u, rr = dy / 0.1;
  $("r4c").textContent = S4c.mode === "fwd" ? tr(
    `x = ${fx(x)}에서 dx = 0.10 밀기: du = 3 × 0.10 = 0.30 → dy ${eqv(dy)} (≈ 2u × du = ${fx(2 * u)} × 0.30 ${eqv(0.6 * u)})\n배율 dy ÷ dx ${eqv(rr, 1)}. dx → 0이면 정확히 dy/du × du/dx = ${fx(2 * u)} × 3 = ${fx(6 * u)}`,
    `At x = ${fx(x)}, nudge dx = 0.10: du = 3 × 0.10 = 0.30 → dy ${eqv(dy)} (≈ 2u × du = ${fx(2 * u)} × 0.30 ${eqv(0.6 * u)})\nratio dy ÷ dx ${eqv(rr, 1)}. As dx → 0 it is exactly dy/du × du/dx = ${fx(2 * u)} × 3 = ${fx(6 * u)}`)
    : tr(
    `뒤로: dy/dy = 1 → × dy/du (2u = ${fx(2 * u)}) → ${fx(2 * u)} → × du/dx (3) → dy/dx = ${fx(6 * u)}\n앞으로 밀어서 잰 배율과 같은 값. 3장의 backprop은 이 곱셈을 출력에서 입력 쪽으로 layer마다 한다`,
    `Backward: dy/dy = 1 → × dy/du (2u = ${fx(2 * u)}) → ${fx(2 * u)} → × du/dx (3) → dy/dx = ${fx(6 * u)}\nThe same factor the forward nudge measured. Backprop in chapter 3 does this multiplication layer by layer, from the output back to the input`);
}
function play4c() { S4c.t = 0; animate(S4c, "t", 2, 1800, () => paint(F4c), upd4c); upd4c(); }
bindSeg("g4c", v => { S4c.mode = v; play4c(); });
bindRange("i4cx", "o4cx", v => fx(v), v => { cancelAnimationFrame(S4c.raf); S4c.x = v; S4c.t = 2; upd4c(); });
$("b4cplay").addEventListener("click", play4c);

/* ---- 5절 둘째 그림: 한 걸음을 세 단계로 (① gradient 재기 ② 걸음 계산 ③ 옮기기) ----
   Section 5, second figure: one step in three stages (① measure the gradient ② work out the step ③ move)
   f(x) = (x − 2)² + 1, η = 0.1. ①에서 tangent line의 "오른쪽으로 1, 위로 f′" 삼각형, ②에서 −η·f′ 화살표, ③에서 공이 옮겨 간다
   f(x) = (x − 2)² + 1, η = 0.1. ① shows the tangent's "1 to the right, f′ up" triangle, ② the −η·f′ arrow, ③ the ball moving */
const S5b = { x0: 5, x: 5, from: 5, phase: 0, hist: [], t: 1, raf: 0, eta: 0.1 };
const F5b = fig("cv5b", w => (w >= 640 ? 330 : 600), (ctx, w, h, c) => {
  const wide = w >= 640, P = wide ? [{ x: 0, y: 0, w: w * 0.56, h }, { x: w * 0.56 + 22, y: 0, w: w * 0.44 - 22, h }] : [{ x: 0, y: 0, w, h: 330 }, { x: 0, y: 344, w, h: 256 }];
  const p = P[0], B = { l: p.x + 40, t: p.y + 30, w: p.w - 52, h: p.h - 78 }, xr = [-1.5, 6.5], eta = S5b.eta;
  const A = axes(ctx, c, B, xr, [0, 22], { xt: [-1, 0, 1, 2, 3, 4, 5, 6], yt: [0, 5, 10, 15, 20], xlabel: "x" });
  panelTitle(ctx, c, tr("f(x) = (x − 2)² + 1,  η = 0.1", "f(x) = (x − 2)² + 1,  η = 0.1"), B.l, p.y + 14);
  const ph = S5b.phase, xc = ph === 3 ? S5b.from : S5b.x, g = d5(xc), xn = xc - eta * g;
  const e = S5b.t < 1 ? 0.5 - 0.5 * Math.cos(Math.PI * S5b.t) : 1, xb = ph === 3 ? S5b.from + (S5b.x - S5b.from) * e : S5b.x;
  clipBox(ctx, B);
  line(ctx, curve(A, f5, xr), c.sig, 2.4);
  if (ph >= 1) {
    const yc = f5(xc);
    line(ctx, [[A.X(xc - 1.2), A.Y(yc - 1.2 * g)], [A.X(xc + 1.6), A.Y(yc + 1.6 * g)]], c.ok, 1.8);
    line(ctx, [[A.X(xc), A.Y(yc)], [A.X(xc + 1), A.Y(yc)]], c.ink, 1.3, [4, 3]);
    line(ctx, [[A.X(xc + 1), A.Y(yc)], [A.X(xc + 1), A.Y(yc + g)]], c.ok, 2.6);
  }
  ctx.restore();
  S5b.hist.forEach(v => dot(ctx, A.X(v), A.Y(f5(v)), 3.5, c.bg, c.miss));
  // 화살표는 공 바로 위에 (아래쪽 삼각형·곡선과 안 겹치게) / arrows just above the ball (clear of the triangle and curve below)
  const ya = Math.max(B.t + 34, A.Y(f5(xc)) - 34);
  if (ph >= 1) {
    const yc = f5(xc), right = g >= 0;
    txtBg(ctx, c, tr("1 오른쪽", "1 right"), A.X(xc + 0.5), A.Y(yc) + (g >= 0 ? 15 : -7), { color: c.ink, size: 11, align: "center" });
    const gs = `f′ = ${trimN(g, 4)}`, room = A.X(xc + 1) + 8 + textW(ctx, gs, 12, "700") < B.l + B.w;
    txtBg(ctx, c, gs, A.X(xc + 1) + (room ? 7 : -7), A.Y(yc + g / 2) + 4, { color: c.ok, size: 12, w: "700", align: room ? "left" : "right" });
    // gradient의 부호 = 오르막 방향 (빨강, 길이는 고정) / sign of the gradient = uphill direction (red, fixed length)
    if (Math.abs(g) > 1e-9) {
      const X0 = A.X(xc), s = right ? 1 : -1;
      arrowS(ctx, X0, ya - 22, X0 + s * 40, ya - 22, c.fa, 2, 7);
      txtBg(ctx, c, tr(`gradient ${g > 0 ? "+" : "−"}: 오르막 쪽`, `gradient ${g > 0 ? "+" : "−"}: uphill side`), X0 - s * 6, ya - 18, { color: c.fa, size: 11, w: "600", align: right ? "right" : "left" });
    }
  }
  if (ph >= 2) {
    const X0 = A.X(xc), X1 = A.X(clamp(xn, xr[0], xr[1]));
    if (Math.abs(X1 - X0) > 6) arrowS(ctx, X0, ya, X1, ya, c.ok, 2.6, 8);
    txtBg(ctx, c, `−η × f′ ${eqT(-eta * g)}`, X1 + (xn < xc ? -6 : 6), ya + 4, { color: c.ok, size: 11.5, w: "700", align: xn < xc ? "right" : "left" });
  }
  dot(ctx, A.X(xb), A.Y(f5(xb)), 8, c.miss);
  // 계산판: 세 단계의 계산, 지금 단계를 강조 / arithmetic panel: the three stages, current one highlighted
  const q = P[1], bx = q.x + 4, bw = q.w - 8;
  panelTitle(ctx, c, tr(`한 걸음의 계산 (${S5b.hist.length + (ph === 3 ? 0 : 1)}번째 걸음)`, `Working out one step (step ${S5b.hist.length + (ph === 3 ? 0 : 1)})`), bx, q.y + 14);
  const rows = [
    [tr("① gradient 재기", "① Measure the gradient"), `f′(${trimN(xc)}) = 2 × (${trimN(xc)} − 2) ${eqT(g)}`, c.ok],
    [tr("② 걸음 = gradient의 반대로 η배", "② Step = η times the gradient, reversed"), `−η × f′ = −0.1 × ${parT(g)} ${eqT(-eta * g)}`, c.ok],
    [tr("③ 옮기기", "③ Move"), `x = ${trimN(xc)} + ${parT(-eta * g)} ${eqT(xn)}`, c.miss]
  ];
  rows.forEach(([hd, body, col2], k) => {
    const y0 = q.y + 30 + k * 52, on = ph >= k + 1, cur = ph === k + 1;
    rrect(ctx, bx, y0, bw, 46, 7, cur ? (k === 2 ? c.sigwash : c.okwash) : c.wash, cur ? col2 : c.line, cur ? 1.6 : 1);
    txt(ctx, hd, bx + 10, y0 + 17, { color: on ? col2 : c.muted, size: 12, w: "700" });
    txt(ctx, on ? body : "…", bx + 10, y0 + 36, { color: on ? c.ink : c.muted, size: 12, mono: true });
  });
  const fy = q.y + 30 + 3 * 52 + 8;
  if (ph >= 3) txt(ctx, `loss f: ${fx(f5(S5b.from))} → ${fx(f5(S5b.x))}`, bx + 10, fy + 6, { color: c.miss, size: 12, w: "700", mono: true });
  const path = [...S5b.hist, ph === 3 ? S5b.x : null].filter(v => v !== null).map(v => trimN(v, 2));
  if (path.length > 1 || S5b.hist.length) {
    const s = tr("지나온 x: ", "x so far: ") + path.slice(-6).join(" → ");
    txt(ctx, s, bx + 10, fy + 28, { color: c.muted, size: 11.5 });
  }
});
function upd5b() {
  paint(F5b);
  const ph = S5b.phase, xc = ph === 3 ? S5b.from : S5b.x, g = d5(xc), st = -S5b.eta * g, xn = xc + st;
  const up = g > 0 ? tr("오른쪽", "right") : tr("왼쪽", "left"), down = g > 0 ? tr("왼쪽", "left") : tr("오른쪽", "right");
  const msg = [
    tr(`공은 x = ${trimN(xc)}. 다음 버튼을 누르면 ① gradient를 잰다.`, `The ball is at x = ${trimN(xc)}. Press Next to ① measure the gradient.`),
    tr(`① gradient f′(${trimN(xc)}) ${eqT(g)}: tangent line이 오른쪽으로 1 갈 때 ${trimN(Math.abs(g))} ${g >= 0 ? "올라간다" : "내려간다"} → 오르막은 ${up}, 더 낮은 곳은 ${down}.`, `① gradient f′(${trimN(xc)}) ${eqT(g)}: the tangent goes ${g >= 0 ? "up" : "down"} ${trimN(Math.abs(g))} for 1 to the right → uphill is to the ${up}, lower ground to the ${down}.`),
    tr(`② 걸음 = −η × f′ = −0.1 × ${parT(g)} ${eqT(st)}: gradient의 반대쪽 (${down})으로, gradient의 0.1배만큼.`, `② step = −η × f′ = −0.1 × ${parT(g)} ${eqT(st)}: the opposite way to the gradient (${down}), 0.1 times its size.`),
    tr(`③ x: ${trimN(xc)} → ${trimN(xn)}, loss f: ${fx(f5(xc))} → ${fx(f5(xn))}. 다음 버튼을 누르면 새 자리에서 ①부터 다시 (지금까지 ${S5b.hist.length} 걸음).`, `③ x: ${trimN(xc)} → ${trimN(xn)}, loss f: ${fx(f5(xc))} → ${fx(f5(xn))}. Press Next to start again at ① from the new spot (${S5b.hist.length} steps so far).`)
  ][ph];
  $("r5b").textContent = msg;
  $("b5bnext").textContent = [tr("다음: ① gradient 재기", "Next: ① measure the gradient"), tr("다음: ② 걸음 계산", "Next: ② work out the step"), tr("다음: ③ 옮기기", "Next: ③ move"), tr("다음: ① gradient 재기", "Next: ① measure the gradient")][ph];
}
function next5b() {
  cancelAnimationFrame(S5b.raf);
  if (S5b.phase === 3) { S5b.t = 1; S5b.phase = 1; upd5b(); return; }
  if (S5b.phase < 2) { S5b.phase++; upd5b(); return; }
  if (S5b.hist.length >= 12) return;
  S5b.from = S5b.x; S5b.x = S5b.x - S5b.eta * d5(S5b.x); S5b.hist.push(S5b.from); S5b.phase = 3; S5b.t = 0;
  animate(S5b, "t", 1, 700, () => paint(F5b), upd5b); upd5b();
}
function reset5b() { cancelAnimationFrame(S5b.raf); S5b.x = S5b.from = S5b.x0; S5b.phase = 0; S5b.hist = []; S5b.t = 1; upd5b(); }
$("b5bnext").addEventListener("click", next5b);
$("b5breset").addEventListener("click", reset5b);
bindSeg("g5b", v => { S5b.x0 = +v; reset5b(); });

/* ---- 8절 둘째 그림: partial derivative = 한 변수를 고정하고 자른 곡선의 gradient ----
   Section 8, second figure: a partial derivative = the slope of the curve cut with one variable held fixed
   f = x² + 3y² (8절 예제, k = 3). 가로선 y = y₀를 따라 자르면 f(x, y₀), 그 gradient = ∂f/∂x = 2x. 세로선 x = x₀이면 f(x₀, y), gradient = ∂f/∂y = 6y
   f = x² + 3y² (section 8 example, k = 3). Cutting along y = y₀ gives f(x, y₀) with slope ∂f/∂x = 2x; along x = x₀ gives f(x₀, y) with slope ∂f/∂y = 6y */
const S8b = { p: [2, 1], lay: null };
const f8b = (x, y) => x * x + 3 * y * y;
const F8b = fig("cv8b", w => (w >= 680 ? 290 : Math.round(w * 0.55) + 262), (ctx, w, h, c) => {
  const wide = w >= 680, gap = 18;
  const mp = wide ? { x: 0, y: 0, w: w * 0.36, h } : { x: 0, y: 0, w, h: Math.round(w * 0.55) };
  const sw = wide ? (w - mp.w - 2 * gap) / 2 : (w - gap) / 2, sy = wide ? 0 : mp.h + 12, sh = wide ? h : h - mp.h - 12;
  const Q = [{ x: wide ? mp.w + gap : 0, y: sy, w: sw, h: sh }, { x: wide ? mp.w + 2 * gap + sw : sw + gap, y: sy, w: sw, h: sh }];
  const [x0, y0] = S8b.p;
  // 지도 / map
  const B = { l: mp.x + 30, t: mp.y + 24, w: mp.w - 40, h: mp.h - 50 }, R = equalRange(B, 2.3);
  S8b.lay = { B, R };
  panelTitle(ctx, c, tr("f = x² + 3y² 지도 (점을 끈다)", "Map of f = x² + 3y² (drag the dot)"), B.l, mp.y + 14);
  contour(ctx, c, B, f8b, R.xr, R.yr, "slice3");
  const A = axes(ctx, c, B, R.xr, R.yr, { xt: intTicks(R.xr), yt: [-2, -1, 0, 1, 2], grid: false });
  clipBox(ctx, B);
  line(ctx, [[B.l, A.Y(y0)], [B.l + B.w, A.Y(y0)]], c.sig, 2.2);
  line(ctx, [[A.X(x0), B.t], [A.X(x0), B.t + B.h]], c.vio, 2.2);
  ctx.restore();
  txtBg(ctx, c, `y = ${fx(y0, 1)}`, B.l + 6, A.Y(y0) + (y0 > 1.6 ? 16 : -6), { color: c.sig, size: 11.5, w: "700" });
  const vr = A.X(x0) + 70 < B.l + B.w;
  txtBg(ctx, c, `x = ${fx(x0, 1)}`, A.X(x0) + (vr ? 6 : -6), B.t + 14, { color: c.vio, size: 11.5, w: "700", align: vr ? "left" : "right" });
  // ∇f 방향 화살표 (길이는 고정, 이름은 지도 안에) / ∇f direction arrow (fixed length, label kept inside the map)
  const gx = 2 * x0, gy = 6 * y0, gm = Math.hypot(gx, gy);
  let gl = null;
  if (gm > 1e-9) {
    const ux = gx / gm, uy = gy / gm, X0 = A.X(x0), Y0 = A.Y(y0), Xt = X0 + ux * 36, Yt = Y0 - uy * 36;
    arrowS(ctx, X0, Y0, Xt, Yt, c.fa, 2.4, 8);
    gl = [(ux >= 0 ? clamp(Xt + 6, B.l + 4, B.l + B.w - 24) : clamp(Xt - 6, B.l + 24, B.l + B.w - 4)), clamp(Yt + 4, B.t + 32, B.t + B.h - 6), ux >= 0 ? "left" : "right"];
  }
  dot(ctx, A.X(x0), A.Y(y0), 6, c.ink, c.bg);
  if (gl) txtBg(ctx, c, "∇f", gl[0], gl[1], { color: c.fa, size: 12.5, w: "700", align: gl[2] });
  // 두 단면 / the two slices
  const sl = [
    { q: Q[0], f: v => f8b(v, y0), at: x0, m: 2 * x0, col: c.sig, ttl: tr(`y = ${fx(y0, 1)}로 고정, x만 바꾼다`, `y fixed at ${fx(y0, 1)}, only x moves`), lab: `∂f/∂x = 2x = ${fx(2 * x0, 1)}`, ax: "x" },
    { q: Q[1], f: v => f8b(x0, v), at: y0, m: 6 * y0, col: c.vio, ttl: tr(`x = ${fx(x0, 1)}로 고정, y만 바꾼다`, `x fixed at ${fx(x0, 1)}, only y moves`), lab: `∂f/∂y = 6y = ${fx(6 * y0, 1)}`, ax: "y" }
  ];
  sl.forEach(S => {
    const C = { l: S.q.x + 32, t: S.q.y + 48, w: S.q.w - 42, h: S.q.h - 86 }, xr = [-2.6, 2.6];
    const A2 = axes(ctx, c, C, xr, [0, 24], { xt: [-2, -1, 0, 1, 2], yt: [0, 10, 20], xlabel: S.ax });
    txt(ctx, S.ttl, C.l - 28, S.q.y + 14, { color: c.ink, size: 12, w: "600" });
    txt(ctx, S.lab, C.l - 28, S.q.y + 32, { color: S.col, size: 12, w: "700" });
    clipBox(ctx, C);
    line(ctx, curve(A2, S.f, xr, 160), S.col, 2.2);
    const fy = S.f(S.at);
    line(ctx, [[A2.X(S.at - 0.9), A2.Y(fy - 0.9 * S.m)], [A2.X(S.at + 0.9), A2.Y(fy + 0.9 * S.m)]], c.ink, 1.8, [5, 3]);
    ctx.restore();
    dot(ctx, A2.X(S.at), A2.Y(fy), 5.5, c.ink, c.bg);
  });
});
function upd8b() {
  paint(F8b);
  const [x, y] = S8b.p, f = f8b(x, y);
  $("r8b").textContent = tr(
    `점 (${fx(x, 1)}, ${fx(y, 1)}): f = ${paren(x, 1)}² + 3 × ${paren(y, 1)}² ${eqv(f)}\n파랑: y를 ${fx(y, 1)}로 고정하고 x만 바꾼 곡선 → 그 gradient ∂f/∂x = 2x = ${fx(2 * x, 1)}\n보라: x를 ${fx(x, 1)}로 고정하고 y만 바꾼 곡선 → 그 gradient ∂f/∂y = 6y = ${fx(6 * y, 1)}\n→ ∇f = (${fx(2 * x, 1)}, ${fx(6 * y, 1)})`,
    `point (${fx(x, 1)}, ${fx(y, 1)}): f = ${paren(x, 1)}² + 3 × ${paren(y, 1)}² ${eqv(f)}\nblue: hold y at ${fx(y, 1)} and move only x → its slope ∂f/∂x = 2x = ${fx(2 * x, 1)}\nviolet: hold x at ${fx(x, 1)} and move only y → its slope ∂f/∂y = 6y = ${fx(6 * y, 1)}\n→ ∇f = (${fx(2 * x, 1)}, ${fx(6 * y, 1)})`);
}
dragOn(F8b, (px, py) => { const L = S8b.lay; return L && px >= L.B.l && px <= L.B.l + L.B.w && py >= L.B.t && py <= L.B.t + L.B.h ? 1 : null; }, (k, px, py) => {
  const L = S8b.lay, x = L.R.xr[0] + (px - L.B.l) / L.B.w * (L.R.xr[1] - L.R.xr[0]), y = L.R.yr[1] - (py - L.B.t) / L.B.h * (L.R.yr[1] - L.R.yr[0]);
  S8b.p = [clamp(Math.round(x * 10) / 10, -2.2, 2.2), clamp(Math.round(y * 10) / 10, -2, 2)]; upd8b();
});

// 처음 그리기
// First paint
upd1(); upd2(); upd2b(); upd3(); upd4b(); upd4c(); upd5(); upd5b(); paint(F6a); upd6(); map7(); upd7(); roll7b([1.5, 0]); roll8(); upd8b(); upd9();
repaintAll();
