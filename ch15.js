/* 15장 그림과 조작. 한글판(ch15-gan-diffusion-KR.html)과 영어판(ch15-gan-diffusion.html)이 같이 쓴다
   Chapter 15 figures and interactions, shared by the Korean and English pages
   GAN·diffusion 학습 결과는 assets/data/ch15_data.js (tools/ch15_gan.py, ch15_diffusion.py가 만든다)
   GAN and diffusion training results live in assets/data/ch15_data.js (made by tools/ch15_gan.py and ch15_diffusion.py) */
"use strict";

const D15 = CH15_DATA;
const IMG = {};
const loadImg = (k, b64, figsToPaint) => { const im = new Image(); im.onload = () => figsToPaint().forEach(f => f && paint(f)); im.src = "data:image/png;base64," + b64; IMG[k] = im; };
const putImg = (ctx, c, im, x, y, wd, ht) => { if (im && im.complete && im.naturalWidth) { ctx.imageSmoothingEnabled = false; ctx.drawImage(im, x, y, wd, ht); ctx.imageSmoothingEnabled = true; } ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.strokeRect(x - 0.5, y - 0.5, wd + 1, ht + 1); };
const npdf = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));

/* ================= ᾱ 아래첨자 도구 (2026-12-24) / ᾱ subscript helpers (2026-12-24) =================
   dl.js의 기호 규칙은 ᾱ (U+1FB1)를 모른다 → canvas 글 (txtA)과 readout (setRead)에서 ᾱ_t의 t를 아래첨자로 그린다
   The symbol rule in dl.js does not know ᾱ (U+1FB1) → draw the t of ᾱ_t as a subscript in canvas text (txtA) and readouts (setRead) */
const AB_RX = /ᾱ_(\{[^{}]+\}|[A-Za-z0-9]+)/g;
// txt()와 같은 규칙으로 글 폭을 잰다 / measure text width with the same rules as txt()
function runsW(ctx, s, size, w, fam) {
  let tot = 0; ctx.save();
  symRuns(s).forEach(r => { const sm = r.k === "sub" || r.k === "subit" || r.k === "sup"; ctx.font = (r.k === "it" || r.k === "subit" ? "italic " : "") + w + " " + (sm ? size * 0.72 : size) + "px " + fam; tot += ctx.measureText(r.t).width; });
  ctx.restore(); return tot;
}
function txtA(ctx, s, x, y, o = {}) {
  s = String(s); if (!s.includes("ᾱ_")) { txt(ctx, s, x, y, o); return; }
  const size = o.size || 11.5, w = o.w || "400", fam = o.mono ? FM : FS, parts = [];
  let pos = 0, m; AB_RX.lastIndex = 0;
  while ((m = AB_RX.exec(s))) { if (m.index > pos) parts.push([s.slice(pos, m.index), 0]); parts.push(["α", 2], [m[1].replace(/^\{|\}$/g, ""), 1]); pos = m.index + m[0].length; }
  if (pos < s.length) parts.push([s.slice(pos), 0]);
  const subFont = t => (/^[A-Za-z]$/.test(t) ? "italic " : "") + w + " " + size * 0.72 + "px " + fam;
  const wd = p => { if (p[1] !== 1) return runsW(ctx, p[0], size, w, fam); ctx.save(); ctx.font = subFont(p[0]); const v = ctx.measureText(p[0]).width; ctx.restore(); return v; };
  const ws = parts.map(wd), tot = ws.reduce((a, b) => a + b, 0), al = o.align || "left";
  let cx = al === "center" ? x - tot / 2 : al === "right" ? x - tot : x;
  parts.forEach((p, i) => {
    if (p[1] === 1) { ctx.save(); ctx.font = subFont(p[0]); ctx.fillStyle = o.color || "#000"; ctx.textAlign = "left"; ctx.fillText(p[0], cx, y + size * 0.28); ctx.restore(); }
    else txt(ctx, p[0], cx, y, { ...o, align: "left" });
    // ᾱ 글꼴이 없는 경우가 있어 α 위에 막대를 직접 긋는다 / some fonts lack ᾱ, so draw the bar over α by hand
    if (p[1] === 2) { ctx.save(); ctx.strokeStyle = o.color || "#000"; ctx.lineWidth = Math.max(1, size * 0.08); ctx.beginPath(); ctx.moveTo(cx + ws[i] * 0.1, y - size * 0.72); ctx.lineTo(cx + ws[i] * 0.9, y - size * 0.72); ctx.stroke(); ctx.restore(); }
    cx += ws[i];
  });
}
// readout 글: ᾱ_t → ᾱ<sub>t</sub> (나머지 x_t 같은 기호는 dl.js가 바꾼다) / readout text: ᾱ_t → ᾱ<sub>t</sub> (dl.js handles the other symbols such as x_t)
function setRead(id, s) {
  const esc = String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  $(id).innerHTML = esc.replace(AB_RX, (m0, sub) => { const t = sub.replace(/^\{|\}$/g, ""); return "ᾱ<sub>" + (/^[A-Za-z]$/.test(t) ? "<i>" + t + "</i>" : t) + "</sub>"; });
}

/* ================= 1절 / Section 1 ================= */
// 생성 model = distribution을 배우고 거기서 뽑기. 예: 키의 distribution(평균 170, standard deviation 7)에서 새 사람 20명
// Generative model = learn a distribution, then sample from it. Example: 20 new people from a height distribution (mean 170, SD 7)
const S1 = { seed: 3, pts: [] };
const draw1 = () => { const r = makeRng(S1.seed); S1.pts = Array.from({ length: 20 }, () => 170 + 7 * r.n()); };
const F1 = fig("cv1", 230, (ctx, w, h, c) => {
  const B = { l: 44, t: 30, w: w - 60, h: h - 74 }, A = axes(ctx, c, B, [145, 195], [0, 0.065], { xt: [150, 160, 170, 180, 190], yt: [], xlabel: tr("키 (cm)", "height (cm)") });
  ctx.fillStyle = c.sigwash; ctx.beginPath(); ctx.moveTo(A.X(145), A.Y(0)); for (let x = 145; x <= 195; x += 0.5) ctx.lineTo(A.X(x), A.Y(npdf(x, 170, 7))); ctx.lineTo(A.X(195), A.Y(0)); ctx.closePath(); ctx.fill();
  line(ctx, curve(A, x => npdf(x, 170, 7), [145, 195]), c.sig, 2);
  S1.pts.forEach((v, k) => dot(ctx, A.X(v), A.Y(0) - 8 - (k % 4) * 9, 4.5, c.miss, c.bg));
  panelTitle(ctx, c, tr("배운 distribution p(x) (파랑)에서 새로 뽑은 20명 (주황 점)", "20 new people (orange dots) drawn from the learned distribution p(x) (blue)"), B.l, 16);
});
function upd1() { paint(F1); const m = meanOf(S1.pts), s = sdOf(S1.pts); $("r1").textContent = tr(`뽑은 20명: 평균 ${fx(m, 1)} cm, standard deviation ${fx(s, 1)} cm. 누를 때마다 다른 사람이 나오지만 모두 "그럴듯한 키"다.\n그림이라면 x가 784칸(28×28)이라 p(x)를 식으로 쓸 수 없다: 그래서 network가 distribution을 배운다.`, `The 20 drawn: mean ${fx(m, 1)} cm, SD ${fx(s, 1)} cm. Each click gives different people, but all "plausible heights".\nFor a picture x has 784 cells (28×28), so p(x) cannot be written as a formula: a network has to learn the distribution.`); }
$("b1draw").addEventListener("click", () => { S1.seed++; draw1(); upd1(); });

/* ================= 2절 / Section 2 ================= */
// 1D GAN: data distribution(회색), G가 만든 것의 histogram(주황), D(x) = "진짜일 확률"(파랑)
// 1-D GAN: data distribution (grey), histogram of what G makes (orange), D(x) = "probability it is real" (blue)
const G1 = D15.gan1d, S2 = { d: "one", k: 0, timer: 0 };
const pdf2 = x => (S2.d === "one" ? npdf(x, 2, 0.5) : 0.5 * npdf(x, -2, 0.4) + 0.5 * npdf(x, 2, 0.4));
const F2 = fig("cv2", 280, (ctx, w, h, c) => {
  const s = G1[S2.d][S2.k], B = { l: 44, t: 30, w: w - 88, h: h - 74 }, A = axes(ctx, c, B, [-5, 5], [0, 1.1], { xt: [-4, -2, 0, 2, 4], yt: [0, 0.5, 1], xlabel: "x" });
  ctx.fillStyle = c.line; ctx.globalAlpha = 0.6; ctx.beginPath(); ctx.moveTo(A.X(-5), A.Y(0)); for (let x = -5; x <= 5; x += 0.05) ctx.lineTo(A.X(x), A.Y(pdf2(x))); ctx.lineTo(A.X(5), A.Y(0)); ctx.closePath(); ctx.fill(); ctx.globalAlpha = 1;
  s.hist.forEach((v, k) => { const x0 = A.X(-5 + k * 0.2), x1 = A.X(-5 + (k + 1) * 0.2); ctx.fillStyle = c.miss; ctx.globalAlpha = 0.7; ctx.fillRect(x0 + 0.5, A.Y(Math.min(1.1, v)), x1 - x0 - 1, A.Y(0) - A.Y(Math.min(1.1, v))); ctx.globalAlpha = 1; });
  line(ctx, s.d.map((v, k) => [A.X(-5 + k * 0.1), A.Y(v)]), c.sig, 2.4);
  line(ctx, [[B.l, A.Y(0.5)], [B.l + B.w, A.Y(0.5)]], c.sig, 1, [3, 4]);
  txt(ctx, "D(x)", B.l + B.w + 6, A.Y(s.d[s.d.length - 1]) + 4, { color: c.sig, size: 11.5, w: "700" });
  panelTitle(ctx, c, tr(`학습 ${s.step}번: 회색 = 진짜 data, 주황 = G가 만든 것, 파랑 = D(x)`, `step ${s.step}: grey = real data, orange = what G makes, blue = D(x)`), B.l, 16);
});
function upd2() {
  paint(F2); setRange("i2s", S2.k, 0); $("o2s").textContent = String(G1[S2.d][S2.k].step);
  const s = G1[S2.d][S2.k], last = G1[S2.d][G1[S2.d].length - 1];
  $("r2").textContent = tr(`G가 만든 것: 평균 ${fx(s.mean, 2)}, standard deviation ${fx(s.sd, 2)} (진짜: ${S2.d === "one" ? "평균 2, standard deviation 0.5" : "−2와 2에 peak 둘, 각 standard deviation 0.4"}).\nD가 0.5 근처로 평평해지면 D가 더 이상 진짜와 가짜를 가르지 못한다는 뜻 = G가 잘 흉내 낸다.` + (S2.d === "two" ? ` 마지막(3000번) G: 평균 ${fx(last.mean, 2)}, standard deviation ${fx(last.sd, 2)}.` : ""),
    `What G makes: mean ${fx(s.mean, 2)}, SD ${fx(s.sd, 2)} (real: ${S2.d === "one" ? "mean 2, SD 0.5" : "two peaks at −2 and 2, each SD 0.4"}).\nWhen D flattens near 0.5 it can no longer tell real from fake = G imitates well.` + (S2.d === "two" ? ` At the end (step 3000) G: mean ${fx(last.mean, 2)}, SD ${fx(last.sd, 2)}.` : ""));
}
bindSeg("g2d", v => { stopRun(S2); S2.d = v; upd2(); });
bindRange("i2s", null, v => v, v => { stopRun(S2); S2.k = v; upd2(); });
$("b2play").addEventListener("click", () => { S2.k = 0; upd2(); runSteps(S2, G1[S2.d].length - 1, () => { S2.k++; upd2(); }, 160); });

/* ================= 3절 / Section 3 ================= */
// 그림 GAN: 고정한 z 64개로 만든 8×8 격자, epoch마다
// Image GANs: 8×8 grids made from 64 fixed z, at chosen epochs
const GN = D15.gans, S3 = { m: "mnist_cnn", e: 2 };
Object.entries(GN).forEach(([k, v]) => Object.entries(v.png).forEach(([ep, b]) => loadImg(`${k}_${ep}`, b, () => [F3])));
const F3 = fig("cv3", w => Math.min(w, 420) + 40, (ctx, w, h, c) => {
  const eps = Object.keys(GN[S3.m].png).sort((a, b) => a - b), ep = eps[S3.e], sz = Math.min(w - 32, 400);
  panelTitle(ctx, c, tr(`${{ mnist_lin: "MNIST, linear GAN", mnist_cnn: "MNIST, CNN GAN", fmnist_cnn: "FMNIST, CNN GAN", cifar_cnn: "CIFAR10, CNN GAN" }[S3.m]} — epoch ${ep}`, `${{ mnist_lin: "MNIST, linear GAN", mnist_cnn: "MNIST, CNN GAN", fmnist_cnn: "FMNIST, CNN GAN", cifar_cnn: "CIFAR10, CNN GAN" }[S3.m]} — epoch ${ep}`), 16, 18);
  putImg(ctx, c, IMG[`${S3.m}_${ep}`], 16, 30, sz, sz);
});
function upd3() {
  const eps = Object.keys(GN[S3.m].png).sort((a, b) => a - b); S3.e = Math.min(S3.e, eps.length - 1);
  document.querySelectorAll("#g3e button").forEach((b, k) => { b.textContent = tr(`epoch ${eps[k]}`, `epoch ${eps[k]}`); });
  paint(F3);
  $("r3").textContent = tr(`G parameter ${commas(GN[S3.m].G)}개, D parameter ${commas(GN[S3.m].D)}개. 같은 z 64개로 그렸으니 epoch마다 같은 자리의 그림이 어떻게 바뀌는지 볼 수 있다.`, `G has ${commas(GN[S3.m].G)} parameters, D ${commas(GN[S3.m].D)}. The same 64 z are used, so you can follow how the picture in each spot changes from epoch to epoch.`);
}
bindSeg("g3m", v => { S3.m = v; upd3(); });
bindSeg("g3e", v => { S3.e = +v; upd3(); });

/* ================= 4절 / Section 4 ================= */
// forward process를 진짜 숫자에: x_t = √ᾱ_t x₀ + √(1−ᾱ_t) ε (ε는 고정)
// The forward process on a real digit: x_t = √ᾱ_t x₀ + √(1−ᾱ_t) ε (ε fixed)
const TT = 1000, BETA = Array.from({ length: TT }, (_, i) => 1e-4 + (0.02 - 1e-4) * i / (TT - 1)), ABAR = []; BETA.reduce((p, b, i) => (ABAR[i] = p * (1 - b)), 1);
const ab = t => (t <= 0 ? 1 : ABAR[t - 1]);
const REAL = Uint8Array.from(atob(D15.real), ch => ch.charCodeAt(0)), EPS = (() => { const r = makeRng(5); return Array.from({ length: 784 }, () => r.n()); })();
const S4 = { t: 250, i: 0, k: 0, timer: 0 };
const F4 = fig("cv4", w => (w >= 640 ? 180 : 420), (ctx, w, h, c) => {
  const x0 = Array.from(REAL.subarray(S4.i * 784, (S4.i + 1) * 784), v => v / 127.5 - 1), ts = [0, 50, 100, 250, 500, 750, 1000], per = w >= 640 ? 7 : 4, cell = Math.min(4, (w - 32 - (per - 1) * 12) / per / 28);
  ts.forEach((t, k) => {
    const a = ab(t), img = x0.map((v, j) => (Math.sqrt(a) * v + Math.sqrt(1 - a) * EPS[j] + 1) / 2), x = 16 + (k % per) * (28 * cell + 12), y = 30 + Math.floor(k / per) * (28 * cell + 40);
    drawImg(ctx, c, img.map(v => clamp(v, 0, 1)), 28, 28, x, y, cell);
    txt(ctx, `t = ${t}`, x + 14 * cell, y + 28 * cell + 15, { color: t === S4.t ? c.miss : c.muted, size: 11, mono: true, align: "center", w: t === S4.t ? "700" : "400" });
  });
  panelTitle(ctx, c, tr("진짜 숫자에 noise를 조금씩 더하기 (같은 ε)", "Adding noise to a real digit, a little at a time (the same ε)"), 16, 16);
});
const F4s = fig("cv4s", w => (w >= 640 ? 200 : 400), (ctx, w, h, c) => {
  const x0 = Array.from(REAL.subarray(S4.i * 784, (S4.i + 1) * 784), v => v / 127.5 - 1), a = ab(S4.t), cell = Math.min(6, (w - 60) / 56);
  const img = x0.map((v, j) => clamp((Math.sqrt(a) * v + Math.sqrt(1 - a) * EPS[j] + 1) / 2, 0, 1));
  panelTitle(ctx, c, `x₀`, 16, 16); drawImg(ctx, c, x0.map(v => (v + 1) / 2), 28, 28, 16, 26, cell);
  const x1 = w >= 640 ? 16 + 28 * cell + 40 : 16, y1 = w >= 640 ? 26 : 26 + 28 * cell + 30;
  panelTitle(ctx, c, `x_t (t = ${S4.t})`, x1, y1 - 10); drawImg(ctx, c, img, 28, 28, x1, y1, cell);
});
function upd4() { paint(F4); paint(F4s); const a = ab(S4.t); setRead("r4", tr(`t = ${S4.t}: ᾱ_t ≈ ${fx(a, 4)} → x_t ≈ ${fx(Math.sqrt(a), 3)} · x₀ + ${fx(Math.sqrt(1 - a), 3)} · ε. 원래 그림의 비율 √ᾱ_t가 1에서 0으로 줄고, noise의 비율이 0에서 1로 는다.`, `t = ${S4.t}: ᾱ_t ≈ ${fx(a, 4)} → x_t ≈ ${fx(Math.sqrt(a), 3)} · x₀ + ${fx(Math.sqrt(1 - a), 3)} · ε. The picture's share √ᾱ_t falls from 1 to 0 while the noise's share rises from 0 to 1.`)); }
bindRange("i4t", "o4t", v => String(v), v => { S4.t = v; upd4(); paint(F5); });
$("b4next").addEventListener("click", () => { S4.i = (S4.i + 1) % 4; upd4(); });
// 2D 점 구름: 앞으로(퍼지기) 그리고 거꾸로(network로 되돌리기)
// 2-D point cloud: forward (spreading out) and reverse (brought back by the network)
const DF = D15.diff2d, ORDER = [...DF.keep.map(t => ["fwd", t]), ...DF.keep.slice().reverse().slice(1).map(t => ["rev", t])], S4b = { k: 0, timer: 0 };
const F4b = fig("cv4b", 300, (ctx, w, h, c) => {
  const [dir, t] = ORDER[S4b.k], P = (dir === "fwd" ? DF.fwd : DF.rev)[String(t)], side = Math.min(h - 40, w - 32), B = { l: 16, t: 30, w: side, h: side }, X = v => B.l + (v + 2) / 4 * B.w, Y = v => B.t + B.h - (v + 2) / 4 * B.h;
  rrect(ctx, B.l, B.t, B.w, B.h, 6, c.bg, c.line); clipBox(ctx, B);
  ctx.fillStyle = dir === "fwd" ? c.sig : c.miss; ctx.globalAlpha = 0.6; P.forEach(p => { ctx.fillRect(X(p[0]) - 1.5, Y(p[1]) - 1.5, 3, 3); }); ctx.globalAlpha = 1; ctx.restore();
  panelTitle(ctx, c, dir === "fwd" ? tr(`앞으로: t = ${t} (noise 더하기)`, `forward: t = ${t} (adding noise)`) : tr(`거꾸로: t = ${t} (network가 noise를 빼기)`, `reverse: t = ${t} (the network removes noise)`), B.l, 16);
  // 오른쪽: 진행 막대 / right: progress bar
  if (w - side > 150) {
    const bx = B.l + side + 30, bw = w - bx - 20; ORDER.forEach(([d, tt], k) => { ctx.fillStyle = k === S4b.k ? (d === "fwd" ? c.sig : c.miss) : c.line; ctx.fillRect(bx + k * bw / ORDER.length, B.t + B.h / 2, bw / ORDER.length - 2, 10); });
    txt(ctx, tr("data → noise", "data → noise"), bx, B.t + B.h / 2 - 8, { color: c.sig, size: 11 }); txt(ctx, tr("→ 다시 data", "→ data again"), bx + bw, B.t + B.h / 2 - 8, { color: c.miss, size: 11, align: "right" });
  }
});
function upd4b() { paint(F4b); const [dir, t] = ORDER[S4b.k]; $("r4b").textContent = dir === "fwd" ? tr(`소용돌이 모양(swiss roll)으로 놓인 점 800개에 noise를 더한다. 이 2D 예는 T = ${DF.T}걸음으로 짧게 (한 걸음의 noise를 크게) 했다. t = ${DF.T}이면 원래 점이 남은 몫 ᾱ ≈ 0.0056이라 거의 normal distribution 덩어리다.`, `Noise is added to 800 points laid out in a spiral (a swiss roll). This 2-D example is short, T = ${DF.T} steps (more noise per step). At t = ${DF.T} the share of the original points left is ᾱ ≈ 0.0056, so it is almost a normal-distribution blob.`) : tr(`새 noise 800개에서 출발해 학습한 network로 ${DF.T}걸음 되돌린다: 원래 data를 본 적 없는 새 점들이 roll 모양에 모인다.`, `Starting from 800 fresh noise points, the trained network steps back ${DF.T} times: new points, never seen in the data, gather into the roll shape.`); }
$("b4bplay").addEventListener("click", () => { S4b.k = 0; upd4b(); runSteps(S4b, ORDER.length - 1, () => { S4b.k++; upd4b(); }, 600); });
$("b4bstep").addEventListener("click", () => { stopRun(S4b); S4b.k = (S4b.k + 1) % ORDER.length; upd4b(); });

/* ================= 5절 / Section 5 ================= */
// noise schedule: β_t (일정한 폭으로 증가), ᾱ_t, √ᾱ_t, √(1−ᾱ_t)
// Noise schedule: β_t (rising in a line), ᾱ_t, √ᾱ_t, √(1−ᾱ_t)
const F5 = fig("cv5", 260, (ctx, w, h, c) => {
  const B = { l: 44, t: 30, w: w - 120, h: h - 74 }, A = axes(ctx, c, B, [0, 1000], [0, 1], { xt: [0, 250, 500, 750, 1000], yt: [0, 0.5, 1], xlabel: "t" });
  const pts = f => Array.from({ length: 201 }, (_, k) => { const t = k * 5; return [A.X(t), A.Y(f(t))]; });
  line(ctx, pts(t => Math.sqrt(ab(t))), c.sig, 2.2); line(ctx, pts(t => Math.sqrt(1 - ab(t))), c.fa, 2.2); line(ctx, pts(t => ab(t)), c.ok, 1.6, [6, 3]); line(ctx, pts(t => (t ? BETA[t - 1] : 0) / 0.02), c.muted, 1.4, [2, 3]);
  line(ctx, [[A.X(S4.t), B.t], [A.X(S4.t), B.t + B.h]], c.ink, 1, [3, 3]);
  [["√(1−ᾱ_t)", A.Y(1) + 4, c.fa], ["β_t ÷ 0.02", A.Y(1) + 18, c.muted], ["√ᾱ_t", A.Y(0) - 16, c.sig], ["ᾱ_t", A.Y(0) - 2, c.ok]].forEach(([lab, y, col]) => txtA(ctx, lab, B.l + B.w + 8, y, { color: col, size: 11, w: "700" }));
  panelTitle(ctx, c, tr("T = 1000, β: 0.0001 → 0.02 (일정한 폭으로 증가). 점선 세로줄 = 4절 slider의 t", "T = 1000, β: 0.0001 → 0.02 (linear). Vertical dashes = t from the section 4 slider"), B.l, 16);
});

/* ================= 7절 / Section 7 ================= */
// sampling: 순수한 noise(t = 1000)에서 숫자(t = 0)까지 1000걸음, 그 중간 모습
// Sampling: 1000 steps from pure noise (t = 1000) to digits (t = 0), with snapshots on the way
const DD = D15.ddpm, SN = Object.keys(DD.uncond).map(Number).sort((a, b) => b - a), S7 = { k: SN.length - 1, timer: 0 };
SN.forEach(t => loadImg("u" + t, DD.uncond[String(t)], () => [F7]));
const F7 = fig("cv7", w => (w >= 640 ? 260 : 470), (ctx, w, h, c) => {
  const wide = w >= 640, sz = wide ? 200 : Math.min(w - 32, 260), t = SN[S7.k];
  panelTitle(ctx, c, tr(`t = ${t}`, `t = ${t}`), 16, 18); putImg(ctx, c, IMG["u" + t], 16, 30, sz, sz);
  const sx = wide ? 16 + sz + 30 : 16, sy = wide ? 30 : 30 + sz + 30, n = SN.length, cs = Math.min(64, (w - sx - 16) / n - 6);
  SN.forEach((tt, k) => { putImg(ctx, c, IMG["u" + tt], sx + k * (cs + 6), sy, cs, cs); txt(ctx, String(tt), sx + k * (cs + 6) + cs / 2, sy + cs + 14, { color: k === S7.k ? c.miss : c.muted, size: 10, mono: true, align: "center", w: k === S7.k ? "700" : "400" }); });
});
function upd7() { paint(F7); $("o7k").textContent = String(SN[S7.k]); $("r7").textContent = tr(`조건 없이(class를 지운 채) 16장. t = ${SN[S7.k]}. 큰 t에서는 모양의 윤곽이, 작은 t에서는 획의 세부가 정해진다. U-Net parameter ${commas(DD.params)}개, MNIST 12 epoch.\n조건이 없으면 숫자처럼 보이지 않는 것(B·A 모양)도 섞인다: 8절처럼 조건을 주면 훨씬 낫다.`, `16 samples without a condition (class dropped). t = ${SN[S7.k]}. At large t the rough shape is decided, at small t the stroke details. U-Net with ${commas(DD.params)} parameters, MNIST, 12 epochs.\nWithout a condition some come out not digit-like (B- or A-shapes): with a condition, as in section 8, it does much better.`); }
bindRange("i7k", null, v => v, v => { stopRun(S7); S7.k = v; upd7(); });
$("b7play").addEventListener("click", () => { S7.k = 0; setRange("i7k", 0, 0); upd7(); runSteps(S7, SN.length - 1, () => { S7.k++; setRange("i7k", S7.k, 0); upd7(); }, 500); });

/* ================= 8절 / Section 8 ================= */
// classifier-free guidance: w = 0, 1, 3에서 숫자 0~9 (줄마다 4장)
// Classifier-free guidance: digits 0–9 at w = 0, 1, 3 (4 per row)
const GD = DD.guid, S8 = { w: 0 };
GD.png.forEach((b, k) => loadImg("g" + k, b, () => [F8]));
const F8 = fig("cv8", 330, (ctx, w, h, c) => {
  const wd = Math.min(112, (w - 92) / 3), ht = wd * 2.5;
  GD.w.forEach((wv, k) => { const x = 16 + k * (wd + 30); if (x + wd > w) return; txt(ctx, `w = ${wv}`, x + wd / 2, 18, { color: k === S8.w ? c.miss : c.ink, size: 12, w: "700", align: "center" }); putImg(ctx, c, IMG["g" + k], x, 28, wd, ht); if (k === S8.w) { ctx.strokeStyle = c.miss; ctx.lineWidth = 2.4; ctx.strokeRect(x - 3, 25, wd + 6, ht + 6); } txt(ctx, tr(`맞음 ${Math.round(GD.hit[k] * 100)}%`, `on target ${Math.round(GD.hit[k] * 100)}%`), x + wd / 2, 28 + ht + 16, { color: c.ok, size: 11, w: "700", align: "center" }); });
});
function upd8() { paint(F8); $("r8").textContent = tr(`w = ${GD.w[S8.w]}: 숫자마다 50장씩 500장 중 ${Math.round(GD.hit[S8.w] * 1000) / 10}%가 요청한 숫자로 읽혔다 (판정: 시험 accuracy ${(GD.judge * 100).toFixed(1)}%인 작은 CNN). 줄 = 0부터 9까지.\nw가 클수록 조건을 더 강하게 따르고, 대신 다양함이 줄어든다.`, `w = ${GD.w[S8.w]}: of 500 samples (50 per digit), ${Math.round(GD.hit[S8.w] * 1000) / 10}% were read as the requested digit (judged by a small CNN with ${(GD.judge * 100).toFixed(1)}% test accuracy). Rows = 0 to 9.\nThe larger w, the more strictly the condition is followed, at the cost of variety.`); }
bindSeg("g8w", v => { S8.w = +v; upd8(); });

/* ================= 2절 둘째 그림: 2D GAN 게임, 한 걸음씩 (2026-12-24) =================
   Section 2, second figure: the 2-D GAN game, one step at a time (2026-12-24)
   진짜 = 기울어진 타원 모양의 점 200개 (가운데 (1, 0.5), 퍼짐 0.5 × 0.2, 30° 기울임). G(z) = A z + b (z = 2D normal noise 200개, 고정)
   D(x) = sigmoid(w · [1, x₁, x₂, x₁², x₂², x₁x₂]) → D의 경계는 타원이 될 수 있다
   한 round = D 5걸음 (learning rate 0.5, weight decay 0.02) + G 1걸음 (learning rate 0.1). G는 −log D(G(z))를 줄인다
   Real = 200 points in a tilted ellipse (centre (1, 0.5), spread 0.5 × 0.2, tilted 30°). G(z) = A z + b (z = 200 fixed 2-D normal noises)
   D(x) = sigmoid(w · [1, x₁, x₂, x₁², x₂², x₁x₂]) → D's boundary can be an ellipse
   One round = 5 D steps (learning rate 0.5, weight decay 0.02) + 1 G step (learning rate 0.1). G minimises −log D(G(z)) */
const R2G = (() => { const r = makeRng(151), co = Math.cos(Math.PI / 6), si = Math.sin(Math.PI / 6); return Array.from({ length: 200 }, () => { const a = 0.5 * r.n(), b = 0.2 * r.n(); return [1 + co * a - si * b, 0.5 + si * a + co * b]; }); })();
const Z2G = (() => { const r = makeRng(152); return Array.from({ length: 200 }, () => [r.n(), r.n()]); })();
const phi2 = x => [1, x[0], x[1], x[0] * x[0], x[1] * x[1], x[0] * x[1]];
const D2 = (w, x) => 1 / (1 + Math.exp(-phi2(x).reduce((s, v, i) => s + v * w[i], 0)));
const S2g = { timer: 0 };
function reset2g() { stopRun(S2g); Object.assign(S2g, { w: [0, 0, 0, 0, 0, 0], A: [[0.3, 0], [0, 0.3]], b: [-1.2, -0.8], nd: 0, ng: 0, last: "", hist: [] }); S2g.st = stats2(); S2g.hist.push([0, S2g.st.dr, S2g.st.df]); }
const fakes2 = () => Z2G.map(z => [S2g.A[0][0] * z[0] + S2g.A[0][1] * z[1] + S2g.b[0], S2g.A[1][0] * z[0] + S2g.A[1][1] * z[1] + S2g.b[1]]);
// D 한 걸음: log D(진짜) + log(1 − D(가짜))를 키운다 / one D step: raise log D(real) + log(1 − D(fake))
function dStep2() {
  const F = fakes2(), g = [0, 0, 0, 0, 0, 0], N = R2G.length;
  R2G.forEach(x => { const d = D2(S2g.w, x); phi2(x).forEach((p, i) => { g[i] += (1 - d) * p / N; }); });
  F.forEach(x => { const d = D2(S2g.w, x); phi2(x).forEach((p, i) => { g[i] -= d * p / N; }); });
  S2g.w = S2g.w.map((w, i) => w + 0.5 * (g[i] - 0.02 * w)); S2g.nd++;
}
// G가 점 x를 미는 방향 = log D(x)의 gradient / the direction G pushes a point x = gradient of log D(x)
const push2 = (w, x) => { const q = 1 - D2(w, x); return [q * (w[1] + 2 * w[3] * x[0] + w[5] * x[1]), q * (w[2] + 2 * w[4] * x[1] + w[5] * x[0])]; };
// G 한 걸음: log D(G(z))를 키운다 (= −log D(G(z))를 줄인다) / one G step: raise log D(G(z)) (= lower −log D(G(z)))
function gStep2() {
  const F = fakes2(), N = F.length, gA = [[0, 0], [0, 0]], gb = [0, 0];
  F.forEach((x, k) => { const gx = push2(S2g.w, x), z = Z2G[k]; for (let i = 0; i < 2; i++) { gb[i] += gx[i] / N; for (let j = 0; j < 2; j++) gA[i][j] += gx[i] * z[j] / N; } });
  S2g.A = S2g.A.map((r, i) => r.map((v, j) => v + 0.1 * gA[i][j])); S2g.b = S2g.b.map((v, i) => v + 0.1 * gb[i]); S2g.ng++;
}
function stats2() {
  const F = fakes2(), w = S2g.w, dR = R2G.map(x => D2(w, x)), dF = F.map(x => D2(w, x));
  return { F, dr: meanOf(dR), df: meanOf(dF), LD: -(meanOf(dR.map(Math.log)) + meanOf(dF.map(v => Math.log(1 - v)))), LG: -meanOf(dF.map(Math.log)),
    m: [0, 1].map(i => meanOf(F.map(x => x[i]))), sd: [0, 1].map(i => sdOf(F.map(x => x[i]))) };
}
const REAL2 = { m: [0, 1].map(i => meanOf(R2G.map(x => x[i]))), sd: [0, 1].map(i => sdOf(R2G.map(x => x[i]))) };
function act2(kind) {
  if (kind === "d") for (let k = 0; k < 5; k++) dStep2(); else gStep2();
  S2g.last = kind; S2g.st = stats2(); S2g.hist.push([S2g.ng, S2g.st.dr, S2g.st.df]);
}
const XR2 = [-2.4, 2.6], YR2 = [-1.9, 2.1];
const F2g = fig("cv2g", w => (stacked(w, 300, 2, 24) ? 640 : 330), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 24, 300), st = S2g.st;
  {
    // 왼쪽: D(x) 바탕 + 두 점 구름 + G가 미는 방향 / left: D(x) background + both point clouds + where G pushes
    const p = P[0], bw = Math.min(p.w - 34, (p.h - 56) * 5 / 4), B = { l: p.x + 28, t: p.y + 30, w: bw, h: bw * 4 / 5 };
    panelTitle(ctx, c, tr("D(x) (바탕)와 두 점 구름", "D(x) (background) and the two point clouds"), p.x + 4, p.y + 14);
    drawField(ctx, c, B, XR2, YR2, (x, y) => { const d = D2(S2g.w, [x, y]); return [d, 1 - d]; }, { cell: 5, alpha: 0.5 });
    const A = axes(ctx, c, B, XR2, YR2, { xt: [-2, -1, 0, 1, 2], yt: [-1, 0, 1, 2], grid: false });
    clipBox(ctx, B);
    ctx.globalAlpha = 0.7; R2G.forEach(x => dot(ctx, A.X(x[0]), A.Y(x[1]), 2.3, c.ink)); ctx.globalAlpha = 1;
    st.F.forEach(x => dot(ctx, A.X(x[0]), A.Y(x[1]), 2.8, c.miss, c.bg));
    if (S2g.nd) st.F.forEach((x, k) => {
      if (k % 17) return;
      const g = push2(S2g.w, x), n = Math.hypot(g[0], g[1]); if (n < 1e-6) return;
      const L = Math.min(34, n * 40), x0 = A.X(x[0]), y0 = A.Y(x[1]);
      if (L > 4) arrowS(ctx, x0, y0, x0 + g[0] / n * L, y0 - g[1] / n * L, c.ink, 1.4, 5);
    });
    ctx.restore();
    ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.strokeRect(B.l, B.t, B.w, B.h);
    txtBg(ctx, c, tr("● 진짜 200", "● real 200"), B.l + 6, B.t + 15, { color: c.ink, size: 11, w: "700" });
    txtBg(ctx, c, tr("● G가 만든 200", "● 200 made by G"), B.l + 6, B.t + 31, { color: c.miss, size: 11, w: "700" });
    txtBg(ctx, c, tr("파랑 = D가 '진짜', 주황 = '가짜'", "blue = D says 'real', orange = 'fake'"), B.l + B.w - 6, B.t + B.h - 8, { color: c.muted, size: 10.5, align: "right" });
  }
  {
    // 오른쪽: D(진짜)와 D(가짜)의 평균이 걸음마다 어떻게 바뀌나 / right: mean D(real) and D(fake) over the steps
    const p = P[1], B = { l: p.x + 40, t: p.y + 30, w: p.w - 52, h: p.h - 76 }, xm = Math.max(150, S2g.ng);
    panelTitle(ctx, c, tr("D가 내는 값의 평균", "Mean of D's output"), p.x + 4, p.y + 14);
    const A = axes(ctx, c, B, [0, xm], [0, 1], { xt: [0, 50, 100, 150].filter(v => v <= xm), yt: [0, 0.5, 1], xlabel: tr("G 걸음 수 (= round 수)", "G steps (= rounds)") });
    line(ctx, [[B.l, A.Y(0.5)], [B.l + B.w, A.Y(0.5)]], c.muted, 1, [4, 4]);
    txtBg(ctx, c, tr("0.5 = 구별 못 함", "0.5 = cannot tell"), B.l + B.w - 4, A.Y(0.5) + 16, { color: c.muted, size: 10.5, align: "right" });
    line(ctx, S2g.hist.map(v => [A.X(v[0]), A.Y(v[1])]), c.sig, 2);
    line(ctx, S2g.hist.map(v => [A.X(v[0]), A.Y(v[2])]), c.miss, 2);
    const last = S2g.hist[S2g.hist.length - 1];
    dot(ctx, A.X(last[0]), A.Y(last[1]), 3.5, c.sig); dot(ctx, A.X(last[0]), A.Y(last[2]), 3.5, c.miss);
    txtBg(ctx, c, tr(`D(진짜) ${fx(last[1], 2)}`, `D(real) ${fx(last[1], 2)}`), B.l + 6, B.t + 14, { color: c.sig, size: 11.5, w: "700" });
    txtBg(ctx, c, tr(`D(가짜) ${fx(last[2], 2)}`, `D(fake) ${fx(last[2], 2)}`), B.l + 6, B.t + B.h - 8, { color: c.miss, size: 11.5, w: "700" });
  }
});
function upd2g() {
  paint(F2g);
  const s = S2g.st, f = v => fx(v, 2);
  const hint = S2g.ng > 100 && Math.abs(s.dr - 0.5) < 0.01 && Math.abs(s.df - 0.5) < 0.01 ? tr("→ D(x) ≈ 0.5: D가 더 이상 가려내지 못한다. G의 구름이 진짜 구름의 가운데와 퍼짐을 닮았다.", "→ D(x) ≈ 0.5: D can no longer tell them apart. G's cloud has the centre and spread of the real one.")
    : S2g.last === "d" ? tr("→ D가 배웠다: 진짜 쪽 바탕은 파래지고 가짜 쪽은 주황이 된다 (D(진짜) ↑, D(가짜) ↓).", "→ D learned: the background turns blue on the real side and orange on the fake side (D(real) ↑, D(fake) ↓).")
    : S2g.last === "g" ? tr("→ G가 배웠다: 주황 점이 화살표 쪽 (D가 '진짜'라 하는 쪽)으로 옮겨 갔다 (D(가짜) ↑).", "→ G learned: the orange points moved along the arrows, towards where D says 'real' (D(fake) ↑).")
    : tr("→ 처음: D는 아무것도 모른다 (어디서나 0.5). G의 구름은 진짜와 떨어져 있다.", "→ Start: D knows nothing (0.5 everywhere). G's cloud is far from the real one.");
  $("r2g").textContent = tr(`D ${S2g.nd}걸음, G ${S2g.ng}걸음: D(진짜) 평균 ${f(s.dr)}, D(가짜) 평균 ${f(s.df)}. D loss ${fx(s.LD, 3)}, G loss ${fx(s.LG, 3)}\nG의 구름: 가운데 (${f(s.m[0])}, ${f(s.m[1])}), 퍼짐 (${f(s.sd[0])}, ${f(s.sd[1])}) · 진짜: (${f(REAL2.m[0])}, ${f(REAL2.m[1])}), (${f(REAL2.sd[0])}, ${f(REAL2.sd[1])})\n${hint}`,
    `D ${S2g.nd} steps, G ${S2g.ng} steps: mean D(real) ${f(s.dr)}, mean D(fake) ${f(s.df)}. D loss ${fx(s.LD, 3)}, G loss ${fx(s.LG, 3)}\nG's cloud: centre (${f(s.m[0])}, ${f(s.m[1])}), spread (${f(s.sd[0])}, ${f(s.sd[1])}) · real: (${f(REAL2.m[0])}, ${f(REAL2.m[1])}), (${f(REAL2.sd[0])}, ${f(REAL2.sd[1])})\n${hint}`);
  $("b2gplay").textContent = S2g.timer ? tr("멈춤", "Pause") : tr("▶ 150 round 재생", "▶ Play 150 rounds");
}
$("b2gd").addEventListener("click", () => { stopRun(S2g); act2("d"); upd2g(); });
$("b2gg").addEventListener("click", () => { stopRun(S2g); act2("g"); upd2g(); });
$("b2gplay").addEventListener("click", () => {
  if (S2g.timer) { stopRun(S2g); upd2g(); return; }
  const end = S2g.ng + 150;
  runSteps(S2g, 150, () => { act2("d"); act2("g"); upd2g(); if (S2g.ng >= end) return false; }, 60, upd2g); upd2g();
});
$("b2greset").addEventListener("click", () => { reset2g(); upd2g(); });

/* ================= 4절 둘째 그림: pixel 하나에 noise 섞기 (2026-12-24) =================
   Section 4, second figure: mixing noise into one pixel (2026-12-24)
   x₀ = 1 (흰 pixel), 처음 ε = −0.5 (예제와 같다). x_t = √ᾱ_t·x₀ + √(1−ᾱ_t)·ε가 t에 따라 x₀에서 ε로 옮겨 간다
   x₀ = 1 (white pixel), ε = −0.5 at first (as in the worked example). x_t = √ᾱ_t·x₀ + √(1−ᾱ_t)·ε moves from x₀ to ε as t grows */
const S4p = { t: 100, eps: -0.5, seed: 0 };
const F4p = fig("cv4p", 330, (ctx, w, h, c) => {
  const a = ab(S4p.t), sa = Math.sqrt(a), sn = Math.sqrt(1 - a), xt = sa + sn * S4p.eps;
  panelTitle(ctx, c, tr("같은 ε로 t만 바꾸면: x_t가 x₀ = 1에서 ε로 옮겨 간다", "Same ε, only t changes: x_t moves from x₀ = 1 to ε"), 16, 16);
  // 위: t에 따른 x_t / top: x_t against t
  const B = { l: 44, t: 30, w: w - 130, h: 106 }, A = axes(ctx, c, B, [0, 1000], [-2.2, 2.2], { xt: [0, 250, 500, 750, 1000], yt: [-2, -1, 0, 1, 2], xlabel: "t" });
  line(ctx, [[B.l, A.Y(1)], [B.l + B.w, A.Y(1)]], c.sig, 1.2, [5, 4]); line(ctx, [[B.l, A.Y(S4p.eps)], [B.l + B.w, A.Y(S4p.eps)]], c.fa, 1.2, [5, 4]);
  line(ctx, Array.from({ length: 201 }, (_, k) => { const t = 5 * k, q = ab(t); return [A.X(t), A.Y(Math.sqrt(q) + Math.sqrt(1 - q) * S4p.eps)]; }), c.miss, 2.4);
  line(ctx, [[A.X(S4p.t), B.t], [A.X(S4p.t), B.t + B.h]], c.ink, 1, [3, 3]); dot(ctx, A.X(S4p.t), A.Y(xt), 5, c.miss, c.bg);
  // 두 오른쪽 이름이 가까우면 14 px 떼어 놓는다 / keep the two right-hand labels 14 px apart when they are close
  let y1 = A.Y(1) + 4, ye = A.Y(S4p.eps) + 4;
  if (Math.abs(y1 - ye) < 14) { const m = (y1 + ye) / 2; if (S4p.eps > 1) { ye = m - 7; y1 = m + 7; } else { y1 = m - 7; ye = m + 7; } }
  txt(ctx, "x₀ = 1", B.l + B.w + 8, y1, { color: c.sig, size: 11.5, w: "700" });
  txt(ctx, `ε = ${fx(S4p.eps, 2)}`, B.l + B.w + 8, ye, { color: c.fa, size: 11.5, w: "700" });
  // 끝 가까이에서는 x_t 이름을 점 왼쪽에 / near the end the x_t label goes left of the dot
  const lft = S4p.t > 900;
  txt(ctx, "x_t", A.X(S4p.t) + (lft ? -8 : 8), A.Y(xt) - 8, { color: c.miss, size: 11.5, w: "700", align: lft ? "right" : "left" });
  // 가운데: 수직선 위에 두 몫을 화살표로 더한다 / middle: the two parts added as arrows on a number line
  const L = { l: 44, w: w - 130 }, y0 = 222, X = v => L.l + (v + 2) / 4 * L.w;
  txtA(ctx, tr("x_t = √ᾱ_t · x₀ + √(1−ᾱ_t) · ε (수직선 위에서 더하기)", "x_t = √ᾱ_t · x₀ + √(1−ᾱ_t) · ε (added on a number line)"), 16, 184, { color: c.ink, size: 12, w: "600" });
  line(ctx, [[X(-2), y0], [X(2), y0]], c.muted, 1.2);
  [-2, -1, 0, 1, 2].forEach(v => { line(ctx, [[X(v), y0 - 4], [X(v), y0 + 4]], c.muted, 1); txt(ctx, String(v).replace("-", "−"), X(v), y0 + 17, { color: c.muted, size: 10.5, mono: true, align: "center" }); });
  if (Math.abs(X(sa) - X(0)) > 4) arrowS(ctx, X(0), y0 - 9, X(sa), y0 - 9, c.sig, 2.4, 6);
  if (Math.abs(X(xt) - X(sa)) > 4) arrowS(ctx, X(sa), y0 + 9, X(xt), y0 + 9, c.fa, 2.4, 6);
  dot(ctx, X(xt), y0, 5.5, c.miss, c.bg);
  // 위아래로 겹치지 않게 두 값 글자를 다른 높이에 / the two value labels at different heights so they never overlap
  txtA(ctx, `√ᾱ_t·x₀ = ${fx(sa, 3)}`, clamp(X(sa / 2), L.l + 60, L.l + L.w - 60), y0 - 18, { color: c.sig, size: 11.5, w: "700", align: "center" });
  txtA(ctx, `√(1−ᾱ_t)·ε = ${fx(sn * S4p.eps, 3)}`, clamp(X(sa + sn * S4p.eps / 2), L.l + 70, L.l + L.w - 70), y0 + 32, { color: c.fa, size: 11.5, w: "700", align: "center" });
  txt(ctx, `x_t = ${fx(xt, 3)}`, L.l + L.w + 8, y0 + 4, { color: c.miss, size: 11.5, w: "700" });
  // 아래: 남은 몫 막대 (ᾱ_t + (1 − ᾱ_t) = 1) / bottom: the share bar (ᾱ_t + (1 − ᾱ_t) = 1)
  const by = 276, bw = L.w + 86;
  ctx.globalAlpha = 0.8; ctx.fillStyle = c.sig; ctx.fillRect(16, by, bw * a, 16); ctx.fillStyle = c.fa; ctx.fillRect(16 + bw * a, by, bw * (1 - a), 16); ctx.globalAlpha = 1;
  ctx.strokeStyle = c.line; ctx.strokeRect(16, by, bw, 16);
  txtA(ctx, tr(`원래 그림이 남은 몫 ᾱ_t = ${fx(a, 4)}`, `share of the picture left ᾱ_t = ${fx(a, 4)}`), 16, by + 34, { color: c.sig, size: 11.5, w: "700" });
  txtA(ctx, tr(`noise 몫 1 − ᾱ_t = ${fx(1 - a, 4)}`, `noise share 1 − ᾱ_t = ${fx(1 - a, 4)}`), 16 + bw, by + 34, { color: c.fa, size: 11.5, w: "700", align: "right" });
});
function upd4p() {
  paint(F4p);
  const a = ab(S4p.t), xt = Math.sqrt(a) + Math.sqrt(1 - a) * S4p.eps;
  setRead("r4p", tr(`t = ${S4p.t}: ᾱ_t ≈ ${fx(a, 4)} → x_t = ${fx(Math.sqrt(a), 3)} × 1 + ${fx(Math.sqrt(1 - a), 3)} × (${fx(S4p.eps, 2)}) ≈ ${fx(xt, 3)}\nt = 0이면 x_t = x₀ = 1, t = 1000이면 x_t ≈ ε. 그 사이에서는 두 몫 (ᾱ_t와 1 − ᾱ_t, 합 = 1)만 바뀐다.`,
    `t = ${S4p.t}: ᾱ_t ≈ ${fx(a, 4)} → x_t = ${fx(Math.sqrt(a), 3)} × 1 + ${fx(Math.sqrt(1 - a), 3)} × (${fx(S4p.eps, 2)}) ≈ ${fx(xt, 3)}\nAt t = 0, x_t = x₀ = 1; at t = 1000, x_t ≈ ε. In between only the two shares (ᾱ_t and 1 − ᾱ_t, sum = 1) change.`));
}
bindRange("i4p", "o4p", v => String(v), v => { S4p.t = v; upd4p(); });
$("b4pnew").addEventListener("click", () => { S4p.seed++; S4p.eps = Math.round(clamp(makeRng(40 + S4p.seed).n(), -1.9, 1.9) * 100) / 100; upd4p(); });
$("b4preset").addEventListener("click", () => { S4p.eps = -0.5; upd4p(); });

/* ================= 6절 ~ 8절의 작은 예: pixel 하나짜리 그림 (2026-12-24) =================
   Toy example for sections 6–8: one-pixel pictures (2026-12-24)
   - 6·7절: x₀ = −1 (검정) 또는 +1 (흰색). 흰색의 비율 pw
   - 8절: 두 class A = 𝒩(−1, 0.5²), B = 𝒩(+1, 0.5²)
   x_t를 보고 섞인 ε를 짐작할 때 MSE가 가장 작은 답 = 그 x_t에서 ε들의 평균. 이 data는 단순해서 식으로 계산된다:
   network ε_θ를 끝까지 잘 학습했을 때의 짐작으로 쓴다
   - Sections 6–7: x₀ = −1 (black) or +1 (white), white share pw
   - Section 8: two classes A = 𝒩(−1, 0.5²), B = 𝒩(+1, 0.5²)
   The guess with the smallest MSE given x_t = the mean of ε at that x_t. For this simple data it has a formula,
   used as the guess of a network ε_θ trained to the end */
function epsBest(x, t, pw = 0.5) { const a = ab(t), m = Math.tanh(Math.sqrt(a) * x / (1 - a) + 0.5 * Math.log(pw / (1 - pw))); return (x - Math.sqrt(a) * m) / Math.sqrt(1 - a); }
function epsGauss(x, t, mus) {
  const a = ab(t), s = Math.sqrt(1 - a), v = a * 0.25 + 1 - a, lw = mus.map(mu => -((x - Math.sqrt(a) * mu) ** 2) / (2 * v)), mx = Math.max(...lw);
  let num = 0, den = 0; mus.forEach((mu, k) => { const wk = Math.exp(lw[k] - mx); den += wk; num += wk * s * (x - Math.sqrt(a) * mu) / v; });
  return num / den;
}
// 7절의 한 걸음 되돌리기 (z는 t > 1에서만) / one reverse step of section 7 (z only for t > 1)
const revStep = (x, t, e, z) => { const b = BETA[t - 1]; return (x - b / Math.sqrt(1 - ab(t)) * e) / Math.sqrt(1 - b) + (t > 1 ? Math.sqrt(b) * z : 0); };

/* ================= 6절: network가 배우는 것 = 점들에 맞춘 곡선 (2026-12-24) =================
   Section 6: what the network learns = a curve fitted to the points (2026-12-24)
   학습 예 300개 (x₀, ε)는 고정. slider t를 바꾸면 x_t = √ᾱ_t·x₀ + √(1−ᾱ_t)·ε만 다시 계산한다
   300 fixed training examples (x₀, ε). Moving the t slider only recomputes x_t = √ᾱ_t·x₀ + √(1−ᾱ_t)·ε */
const S6r = { t: 250, seed: 0, data: null, curve: null };
function data6r() { const r = makeRng(600 + S6r.seed); S6r.data = Array.from({ length: 300 }, () => { const x0 = r.u() < 0.5 ? -1 : 1; return [x0, r.n()]; }); S6r.curve = null; }
const xt6 = (d, t) => Math.sqrt(ab(t)) * d[0] + Math.sqrt(1 - ab(t)) * d[1];
const mse6 = t => meanOf(S6r.data.map(d => (d[1] - epsBest(xt6(d, t), t)) ** 2));
const curve6 = () => S6r.curve || (S6r.curve = Array.from({ length: 100 }, (_, k) => [10 * (k + 1), mse6(10 * (k + 1))]));
const F6r = fig("cv6r", w => (stacked(w, 300, 2, 28) ? 620 : 310), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 300), t = S6r.t;
  {
    const p = P[0], B = { l: p.x + 44, t: p.y + 30, w: p.w - 56, h: p.h - 76 };
    panelTitle(ctx, c, tr(`t = ${t}: 학습 예 300개와 MSE가 가장 작은 짐작`, `t = ${t}: 300 training examples and the smallest-MSE guess`), p.x + 4, p.y + 14);
    const A = axes(ctx, c, B, [-4, 4], [-3.5, 3.5], { xt: [-4, -2, 0, 2, 4], yt: [-3, 0, 3], xlabel: tr("x_t (network가 보는 값)", "x_t (what the network sees)") });
    clipBox(ctx, B);
    S6r.data.forEach(d => { ctx.globalAlpha = 0.55; dot(ctx, A.X(xt6(d, t)), A.Y(d[1]), 2.4, d[0] > 0 ? c.sig : c.fa); ctx.globalAlpha = 1; });
    line(ctx, curve(A, x => epsBest(x, t), [-4, 4], 400), c.ok, 2.8);
    ctx.restore();
    // 범례는 비어 있는 왼쪽 위에 / the legend sits in the empty top-left corner
    txtBg(ctx, c, tr("● x₀ = +1 (흰)", "● x₀ = +1 (white)"), B.l + 6, B.t + 14, { color: c.sig, size: 11, w: "700" });
    txtBg(ctx, c, tr("● x₀ = −1 (검정)", "● x₀ = −1 (black)"), B.l + 6, B.t + 30, { color: c.fa, size: 11, w: "700" });
    txtBg(ctx, c, tr("— 그 x_t에서 ε의 평균", "— mean of ε at that x_t"), B.l + 6, B.t + 46, { color: c.ok, size: 11, w: "700" });
    txtBg(ctx, c, tr("세로 = 맞혀야 할 ε", "vertical = the ε to guess"), B.l + B.w - 6, B.t + B.h - 8, { color: c.muted, size: 10.5, align: "right" });
  }
  {
    const p = P[1], B = { l: p.x + 44, t: p.y + 30, w: p.w - 56, h: p.h - 76 }, cv = curve6();
    panelTitle(ctx, c, tr("t마다 가장 작은 MSE (300개에서)", "Smallest MSE at each t (on the 300)"), p.x + 4, p.y + 14);
    const A = axes(ctx, c, B, [0, 1000], [0, 1.1], { xt: [0, 250, 500, 750, 1000], yt: [0, 0.5, 1], xlabel: "t" });
    const m0 = meanOf(S6r.data.map(d => d[1] * d[1]));
    line(ctx, [[B.l, A.Y(m0)], [B.l + B.w, A.Y(m0)]], c.muted, 1.2, [5, 4]);
    txtBg(ctx, c, tr(`ε̂ = 0이라 짐작하면 ${fx(m0, 2)}`, `guess ε̂ = 0: ${fx(m0, 2)}`), B.l + B.w - 4, A.Y(m0) - 6, { color: c.muted, size: 10.5, align: "right" });
    line(ctx, cv.map(v => [A.X(v[0]), A.Y(v[1])]), c.ok, 2.4);
    line(ctx, [[A.X(t), B.t], [A.X(t), B.t + B.h]], c.ink, 1, [3, 3]); dot(ctx, A.X(t), A.Y(mse6(t)), 4.5, c.ok, c.bg);
  }
});
function upd6r() {
  paint(F6r);
  const t = S6r.t, a = ab(t), m = mse6(t), m0 = meanOf(S6r.data.map(d => d[1] * d[1])), cv = curve6(), top = cv.reduce((b, v) => (v[1] > b[1] ? v : b));
  const hint = t <= 60 ? tr("점이 두 줄로 갈라진다: x_t만 봐도 x₀가 −1인지 +1인지 알아 ε를 거의 정확히 맞힌다.", "The points split into two lines: x_t alone tells whether x₀ was −1 or +1, so ε is guessed almost exactly.")
    : t >= 600 ? tr("점이 한 줄 (ε ≈ x_t): 원래 그림이 거의 남지 않아 x_t 자체가 ε에 가깝다.", "The points form one line (ε ≈ x_t): almost nothing of the picture is left, so x_t is nearly ε itself.")
    : tr("두 줄이 겹친다: 겹친 곳에서는 x₀를 알 수 없어 평균으로 짐작한다. 가장 어려운 구간.", "The two lines overlap: where they do, x₀ cannot be known, so the guess is an average. The hardest range.");
  setRead("r6r", tr(`t = ${t} (남은 몫 ᾱ_t ≈ ${fx(a, 3)}): 초록 곡선의 MSE ${fx(m, 3)}, ε̂ = 0이라는 짐작의 MSE ${fx(m0, 3)}. 가장 어려운 t ≈ ${top[0]} (MSE ${fx(top[1], 3)})\n${hint}`,
    `t = ${t} (share left ᾱ_t ≈ ${fx(a, 3)}): MSE of the green curve ${fx(m, 3)}, MSE of the guess ε̂ = 0 ${fx(m0, 3)}. Hardest t ≈ ${top[0]} (MSE ${fx(top[1], 3)})\n${hint}`));
}
bindRange("i6r", "o6r", v => String(v), v => { S6r.t = v; upd6r(); });
$("b6rnew").addEventListener("click", () => { S6r.seed++; data6r(); upd6r(); });

/* ================= 7절: noise에서 pixel 값으로 가는 길 (2026-12-24) =================
   Section 7: the paths from noise to pixel values (2026-12-24)
   sample 400개를 x_T ~ 𝒩(0, 1)에서 1000걸음 되돌린다. 짐작 = 6절의 초록 곡선 (흰 비율 pw). 그 중 30개의 길을 그린다
   400 samples step back 1000 times from x_T ~ 𝒩(0, 1). The guess = section 6's green curve (white share pw). 30 of the paths are drawn */
const S7p = { pw: 0.5, seed: 0, k: 101, timer: 0, res: null };
function sim7p() {
  const r = makeRng(700 + S7p.seed + (S7p.pw === 0.8 ? 50 : 0));
  let xs = Array.from({ length: 400 }, () => r.n());
  const paths = xs.slice(0, 30).map(v => [v]);
  for (let t = TT; t >= 1; t--) {
    xs = xs.map(x => revStep(x, t, epsBest(x, t, S7p.pw), t > 1 ? r.n() : 0));
    if ((t - 1) % 10 === 0) paths.forEach((p, i) => p.push(xs[i]));
  }
  S7p.res = { xs, paths, white: xs.filter(v => v > 0).length, near: xs.filter(v => Math.abs(Math.abs(v) - 1) < 0.01).length };
}
const F7p = fig("cv7p", w => (w >= 560 ? 300 : 440), (ctx, w, h, c) => {
  const wide = w >= 560, R = S7p.res, B = { l: 44, t: 30, w: wide ? w - 230 : w - 70, h: wide ? h - 76 : 220 };
  panelTitle(ctx, c, tr("sample 30개의 길: noise (왼쪽) → pixel 값 (오른쪽)", "30 sample paths: noise (left) → pixel value (right)"), 16, 16);
  const A = axes(ctx, c, B, [1000, 0], [-3.5, 3.5], { xt: [1000, 750, 500, 250, 0], yt: [-3, -1, 0, 1, 3], xlabel: tr("t (1000 → 0, 되돌리는 방향)", "t (1000 → 0, the reverse direction)") });
  [[1, c.sig], [-1, c.fa]].forEach(([v, col]) => line(ctx, [[B.l, A.Y(v)], [B.l + B.w, A.Y(v)]], col, 1, [5, 4]));
  clipBox(ctx, B);
  R.paths.forEach(p => { const end = p[p.length - 1]; ctx.globalAlpha = 0.6; line(ctx, p.slice(0, S7p.k).map((v, j) => [A.X(1000 - 10 * j), A.Y(v)]), end > 0 ? c.sig : c.fa, 1.3); ctx.globalAlpha = 1; });
  ctx.restore();
  txtBg(ctx, c, tr("+1 = 흰", "+1 = white"), B.l + B.w - 4, A.Y(1) - 6, { color: c.sig, size: 11, w: "700", align: "right" });
  txtBg(ctx, c, tr("−1 = 검정", "−1 = black"), B.l + B.w - 4, A.Y(-1) + 16, { color: c.fa, size: 11, w: "700", align: "right" });
  // 오른쪽 (또는 아래): 끝난 400개의 비율 vs data의 비율 / right (or below): share of the 400 finished samples vs the data's share
  const bx = wide ? B.l + B.w + 40 : 16, by = wide ? B.t : B.t + B.h + 50, bw = wide ? w - bx - 16 : w - 32;
  panelTitle(ctx, c, tr("흰 (+1)의 비율", "Share of white (+1)"), bx, by + 4);
  const done = S7p.k >= 101;
  [[tr("data", "data"), S7p.pw, c.muted], [tr("sample 400", "400 samples"), done ? R.white / 400 : null, c.sig]].forEach(([lab, v, col], i) => {
    const y = by + 22 + i * 44;
    txt(ctx, lab, bx, y + 10, { color: c.ink, size: 11.5 });
    rrect(ctx, bx, y + 16, bw, 14, 4, c.wash, c.line);
    if (v !== null) { ctx.fillStyle = col; ctx.globalAlpha = 0.85; ctx.fillRect(bx, y + 16, bw * v, 14); ctx.globalAlpha = 1; txt(ctx, `${fx(v * 100, 1)}%`, bx + bw, y + 10, { color: col, size: 11.5, w: "700", align: "right" }); }
    else txt(ctx, "…", bx + bw, y + 10, { color: c.muted, size: 11.5, align: "right" });
  });
});
function upd7p() {
  paint(F7p);
  const R = S7p.res, t = Math.max(0, 1000 - 10 * (S7p.k - 1));
  $("r7p").textContent = S7p.k < 101 ? tr(`t = ${t}까지 되돌렸다. 처음 (t = 1000)에는 모두 그냥 noise다.`, `Stepped back to t = ${t}. At the start (t = 1000) all of them are plain noise.`)
    : tr(`끝 (t = 0): sample 400개 중 흰 (+1) ${R.white}개 (${fx(R.white / 4, 1)}%), 검정 (−1) ${400 - R.white}개. data의 흰 비율 ${S7p.pw * 100}%와 비슷하다.\n${R.near}개가 ±1에서 0.01 안에 끝났다. 큰 t에서는 길이 이리저리 흔들리고, t가 작아지면 +1이나 −1 쪽으로 정해진다.`,
      `End (t = 0): of 400 samples, ${R.white} white (+1) (${fx(R.white / 4, 1)}%) and ${400 - R.white} black (−1). Close to the data's white share of ${S7p.pw * 100}%.\n${R.near} ended within 0.01 of ±1. At large t the paths wander; as t gets small each one settles on +1 or −1.`);
  $("b7pplay").textContent = S7p.timer ? tr("멈춤", "Pause") : tr("▶ 처음부터 재생", "▶ Play from the start");
}
bindSeg("g7p", v => { stopRun(S7p); S7p.pw = +v; sim7p(); S7p.k = 101; upd7p(); });
$("b7pplay").addEventListener("click", () => {
  if (S7p.timer) { stopRun(S7p); upd7p(); return; }
  S7p.k = 1; runSteps(S7p, 50, () => { S7p.k = Math.min(101, S7p.k + 2); upd7p(); if (S7p.k >= 101) return false; }, 60, upd7p); upd7p();
});
$("b7pnew").addEventListener("click", () => { stopRun(S7p); S7p.seed++; sim7p(); S7p.k = 101; upd7p(); });

/* ================= 8절: guidance w를 작은 예에서 (2026-12-24) =================
   Section 8: guidance w on the toy example (2026-12-24)
   class B를 요청. ε̃ = (1 + w)·ε(x_t, t, B) − w·ε(x_t, t, 조건 없음). 같은 seed (같은 시작 noise, 같은 z)로 w만 바꾼다
   Class B is requested. ε̃ = (1 + w)·ε(x_t, t, B) − w·ε(x_t, t, no condition). The same seed (same start noise, same z), only w changes */
const W8T = [0, 1, 3], S8t = { k: 0, seed: 0, cache: {} };
function sim8t(w) {
  const key = w + ":" + S8t.seed; if (S8t.cache[key]) return S8t.cache[key];
  const r = makeRng(800 + S8t.seed);
  let xs = Array.from({ length: 1000 }, () => r.n());
  for (let t = TT; t >= 1; t--) xs = xs.map(x => revStep(x, t, (1 + w) * epsGauss(x, t, [1]) - w * epsGauss(x, t, [-1, 1]), t > 1 ? r.n() : 0));
  const res = { xs, hit: xs.filter(v => v > 0).length / xs.length, m: meanOf(xs), sd: sdOf(xs) };
  return (S8t.cache[key] = res);
}
const F8t = fig("cv8t", 280, (ctx, w, h, c) => {
  const wv = W8T[S8t.k], R = sim8t(wv), B = { l: 44, t: 30, w: w - 60, h: h - 76 };
  panelTitle(ctx, c, tr(`class B를 요청, w = ${wv}: sample 1000개의 histogram`, `Class B requested, w = ${wv}: histogram of 1000 samples`), 16, 16);
  const A = axes(ctx, c, B, [-3, 3.5], [0, 1.3], { xt: [-3, -2, -1, 0, 1, 2, 3], yt: [0, 0.5, 1], xlabel: "x" });
  ctx.fillStyle = c.sigwash; ctx.fillRect(A.X(0), B.t, A.X(3.5) - A.X(0), B.h);
  const cnt = new Array(65).fill(0); R.xs.forEach(v => { const k = Math.floor((v + 3) / 0.1); if (k >= 0 && k < 65) cnt[k]++; });
  cnt.forEach((n, k) => { const d = n / (R.xs.length * 0.1), x0 = A.X(-3 + 0.1 * k), x1 = A.X(-2.9 + 0.1 * k); ctx.fillStyle = c.miss; ctx.globalAlpha = 0.75; ctx.fillRect(x0 + 0.5, A.Y(Math.min(1.3, d)), x1 - x0 - 1, A.Y(0) - A.Y(Math.min(1.3, d))); ctx.globalAlpha = 1; });
  line(ctx, curve(A, x => npdf(x, -1, 0.5), [-3, 3.5]), c.fa, 1.6, [5, 4]);
  line(ctx, curve(A, x => npdf(x, 1, 0.5), [-3, 3.5]), c.sig, 1.6, [5, 4]);
  line(ctx, [[A.X(0), B.t], [A.X(0), B.t + B.h]], c.ink, 1.2);
  txtBg(ctx, c, tr("class A (평균 −1)", "class A (mean −1)"), A.X(-1), A.Y(0.86), { color: c.fa, size: 11, w: "700", align: "center" });
  txtBg(ctx, c, tr("class B (평균 +1)", "class B (mean +1)"), A.X(1.9), A.Y(1.12), { color: c.sig, size: 11, w: "700", align: "center" });
  txtBg(ctx, c, tr(`0보다 큼 (B로 보임) ${fx(R.hit * 100, 1)}%`, `above 0 (looks like B) ${fx(R.hit * 100, 1)}%`), A.X(3.4), B.t + B.h - 8, { color: c.sig, size: 11.5, w: "700", align: "right" });
});
function upd8t() {
  paint(F8t);
  const R = sim8t(W8T[S8t.k]);
  $("r8t").textContent = tr(`w = ${W8T[S8t.k]}: B를 요청한 1000개 중 0보다 큰 것 (B로 보임) ${fx(R.hit * 100, 1)}%, 평균 ${fx(R.m, 2)}, standard deviation ${fx(R.sd, 2)} (진짜 B: 평균 1, standard deviation 0.5)\n→ w가 클수록 A 쪽 (0보다 왼쪽)에 떨어지는 실수가 줄고, A에서 먼 쪽으로 밀리며, 퍼짐 (다양함)도 준다.`,
    `w = ${W8T[S8t.k]}: of 1000 samples requesting B, ${fx(R.hit * 100, 1)}% are above 0 (look like B); mean ${fx(R.m, 2)}, standard deviation ${fx(R.sd, 2)} (real B: mean 1, standard deviation 0.5)\n→ The larger w, the fewer mistakes on the A side (left of 0); samples are pushed away from A and the spread (variety) shrinks.`);
}
bindSeg("g8t", v => { S8t.k = +v; upd8t(); });
$("b8tnew").addEventListener("click", () => { S8t.seed++; upd8t(); });

// 처음 그리기
// First paint
draw1(); upd1(); upd2(); reset2g(); upd2g(); upd3(); upd4(); upd4p(); upd4b(); paint(F5); data6r(); upd6r(); upd7(); sim7p(); upd7p(); upd8(); upd8t();
repaintAll();
