/* 13장 그림과 조작. 한글판(ch13-rnn-KR.html)과 영어판(ch13-rnn.html)이 같이 쓴다
   Chapter 13 figures and interactions, shared by the Korean and English pages
   실험 결과와 글자 LSTM weight는 assets/data/ch13_data.js (tools/ch13_numbers.py가 만든다)
   Experiment results and the character-LSTM weights live in assets/data/ch13_data.js (made by tools/ch13_numbers.py) */
"use strict";

const D13 = CH13_DATA;
const b64bytes = s => Uint8Array.from(atob(s), ch => ch.charCodeAt(0));
function deq(d) { const q = new Int8Array(b64bytes(d.q).buffer), [r, c] = d.shape; return Array.from({ length: r }, (_, i) => Array.from({ length: c }, (_, j) => q[i * c + j] * d.s)); }
const sigm = v => 1 / (1 + Math.exp(-v));

/* ================= 1절 / Section 1 ================= */
// 순서 섞기: 값은 같고(histogram 그대로) 순서만 다르면 신호가 사라진다
// Shuffling: same values (same histogram), different order, and the signal is gone
const SER = Array.from({ length: 60 }, (_, t) => Math.sin(t * 0.32) + 0.5 * Math.sin(t * 0.11 + 1));
const S1 = { s: SER.slice(), shuf: false };
const F1 = fig("cv1", w => (w >= 600 ? 220 : 400), (ctx, w, h, c) => {
  const wide = w >= 600, B = wide ? { l: 40, t: 30, w: w * 0.62 - 50, h: h - 64 } : { l: 40, t: 30, w: w - 56, h: 170 };
  const A = axes(ctx, c, B, [0, 59], [-1.7, 1.7], { xt: [0, 20, 40, 59].map(v => [v, String(v)]), yt: [-1, 0, 1], xlabel: tr("시간 t", "time t") });
  panelTitle(ctx, c, S1.shuf ? tr("순서를 섞은 것", "order shuffled") : tr("원래 순서", "original order"), B.l, 16);
  line(ctx, S1.s.map((v, t) => [A.X(t), A.Y(v)]), S1.shuf ? c.fa : c.sig, 2); S1.s.forEach((v, t) => dot(ctx, A.X(t), A.Y(v), 2.4, S1.shuf ? c.fa : c.sig));
  // 오른쪽: 값의 histogram (섞어도 같다)
  // Right: histogram of the values (unchanged by shuffling)
  const H = wide ? { l: w * 0.62 + 40, t: 30, w: w * 0.38 - 56, h: h - 64 } : { l: 40, t: B.t + B.h + 70, w: w - 56, h: 120 }, bins = new Array(10).fill(0);
  S1.s.forEach(v => bins[clamp(Math.floor((v + 1.6) / 3.2 * 10), 0, 9)]++);
  const A2 = axes(ctx, c, H, [-1.6, 1.6], [0, Math.max(...bins) + 1], { xt: [-1, 0, 1], yt: [], xlabel: tr("값", "value") });
  panelTitle(ctx, c, tr("값의 distribution (섞어도 같다)", "distribution of values (same after shuffling)"), H.l, H.t - 14);
  bins.forEach((n, k) => { const x0 = A2.X(-1.6 + k * 0.32), x1 = A2.X(-1.6 + (k + 1) * 0.32); ctx.fillStyle = c.vio; ctx.globalAlpha = 0.6; ctx.fillRect(x0 + 1, A2.Y(n), x1 - x0 - 2, A2.Y(0) - A2.Y(n)); ctx.globalAlpha = 1; });
});
function upd1() { paint(F1); $("r1").textContent = S1.shuf ? tr("값 60개는 그대로인데 다음 값을 짐작할 수 없게 되었다. 정보는 값이 아니라 순서에 있었다.", "The same 60 values, but the next value can no longer be guessed. The information was in the order, not in the values.") : tr("다음 값은 지금까지의 흐름을 보면 짐작할 수 있다. 같은 값들의 순서만 섞어 보자.", "The next value can be guessed from the flow so far. Now shuffle the order of the same values."); }
$("b1shuf").addEventListener("click", () => { S1.s = shuffled(60, makeRng(newSeed())).map(i => SER[i]); S1.shuf = true; upd1(); });
$("b1back").addEventListener("click", () => { S1.s = SER.slice(); S1.shuf = false; upd1(); });

/* ================= 2절 / Section 2 ================= */
// 펼친 RNN: 숫자 하나짜리 hidden state h_t = tanh(w_x x_t + w_h h_{t−1})
// The unrolled RNN: a one-number hidden state h_t = tanh(w_x x_t + w_h h_{t−1})
const S2 = { x: [1, 0, 0, 1, 0, 0, 0, 0], wx: 0.5, wh: 0.8, n: 4, lay: null, timer: 0 };
const run2 = () => { const hs = []; let h = 0; S2.x.forEach(x => { h = Math.tanh(S2.wx * x + S2.wh * h); hs.push(h); }); return hs; };
const F2 = fig("cv2", w => (w >= 640 ? 330 : 420), (ctx, w, h, c) => {
  const T = S2.x.length, hs = run2(), cw = (w - 40) / T, bs = Math.min(54, cw - 14), y0 = 60;
  S2.lay = { cw, y0, bs };
  txt(ctx, tr("x (누르면 0 ↔ 1)", "x (click: 0 ↔ 1)"), 16, 18, { color: c.sig, size: 11.5, w: "700" });
  for (let t = 0; t < T; t++) {
    const cx = 20 + t * cw + cw / 2, on = t < S2.n, hc = on ? (hs[t] >= 0 ? c.sig : c.fa) : c.line;
    // 입력 칸 / input cell
    rrect(ctx, cx - 14, 26, 28, 24, 5, S2.x[t] ? c.sigwash : c.bg, c.sig, 1.2); txt(ctx, String(S2.x[t]), cx, 43, { color: c.ink, size: 13, mono: true, align: "center", w: "700" });
    arrowS(ctx, cx, 52, cx, y0 - 2, c.muted, 1.2, 5);
    // hidden 상자 / hidden box
    ctx.fillStyle = on ? cssRGB(mixRGB(rgb(c.bg), rgb(hc), Math.min(1, Math.abs(hs[t])) * 0.7)) : c.bg; ctx.fillRect(cx - bs / 2, y0, bs, bs);
    ctx.strokeStyle = t === S2.n - 1 ? c.miss : c.ink; ctx.lineWidth = t === S2.n - 1 ? 2.6 : 1.2; ctx.strokeRect(cx - bs / 2, y0, bs, bs);
    txt(ctx, `h${SUB(t + 1)}`, cx, y0 + 16, { color: c.muted, size: 10.5, align: "center" });
    if (on) txt(ctx, fx(hs[t], 3), cx, y0 + bs / 2 + 12, { color: c.ink, size: bs > 44 ? 12 : 10, mono: true, align: "center", w: "700" });
    if (t < T - 1) arrowS(ctx, cx + bs / 2 + 1, y0 + bs / 2, cx + cw - bs / 2 - 2, y0 + bs / 2, t < S2.n - 1 ? c.ok : c.line, 1.6, 6);
  }
  txt(ctx, `× w_h = ${fx(S2.wh, 2)}`, 20 + cw, y0 + bs + 16, { color: c.ok, size: 11, mono: true, align: "center" });
  // 아래: h_t 곡선
  // Below: the h_t curve
  const B = { l: 40, t: y0 + bs + 44, w: w - 56, h: h - (y0 + bs + 44) - 30 };
  const A = axes(ctx, c, B, [0.5, T + 0.5], [-1, 1], { xt: Array.from({ length: T }, (_, t) => [t + 1, String(t + 1)]), yt: [-1, 0, 1], grid: true });
  line(ctx, hs.slice(0, S2.n).map((v, t) => [A.X(t + 1), A.Y(v)]), c.miss, 2); hs.slice(0, S2.n).forEach((v, t) => dot(ctx, A.X(t + 1), A.Y(v), 3.2, c.miss));
  txt(ctx, "h_t", B.l + 6, B.t - 6, { color: c.miss, size: 11, w: "700" });
});
function upd2() {
  paint(F2);
  const hs = run2(), t = S2.n - 1, hp = t ? hs[t - 1] : 0;
  $("r2").textContent = tr(`h${SUB(t)} ${t ? "≈ " + fx(hp, 4) : "= 0"} → h${SUB(t + 1)} = tanh(${fx(S2.wx, 2)} × ${S2.x[t]} + ${fx(S2.wh, 2)} × h${SUB(t)}) ≈ tanh(${fx(S2.wx * S2.x[t] + S2.wh * hp, 4)}) ≈ ${fx(hs[t], 4)}\n같은 w_x, w_h를 모든 칸에서 쓴다. w_h가 0이면 앞을 잊고, 1에 가까우면 오래 기억한다.`,
    `h${SUB(t)} ${t ? "≈ " + fx(hp, 4) : "= 0"} → h${SUB(t + 1)} = tanh(${fx(S2.wx, 2)} × ${S2.x[t]} + ${fx(S2.wh, 2)} × h${SUB(t)}) ≈ tanh(${fx(S2.wx * S2.x[t] + S2.wh * hp, 4)}) ≈ ${fx(hs[t], 4)}\nThe same w_x and w_h are used at every step. With w_h at 0 it forgets the past; near 1 it remembers long.`);
}
F2.cv.addEventListener("click", ev => {
  const L = S2.lay; if (!L) return; const r = F2.cv.getBoundingClientRect(), px = ev.clientX - r.left, py = ev.clientY - r.top;
  if (py < 24 || py > 52) return; const t = Math.floor((px - 20) / L.cw); if (t >= 0 && t < S2.x.length) { S2.x[t] ^= 1; upd2(); }
});
bindRange("i2x", "o2x", v => fx(v, 2), v => { S2.wx = v; upd2(); });
bindRange("i2h", "o2h", v => fx(v, 2), v => { S2.wh = v; upd2(); });
$("b2step").addEventListener("click", () => { stopRun(S2); S2.n = S2.n >= S2.x.length ? 1 : S2.n + 1; upd2(); });
$("b2play").addEventListener("click", () => { S2.n = 1; upd2(); runSteps(S2, S2.x.length - 1, () => { S2.n++; upd2(); }, 450); });

/* ================= 3절 / Section 3 ================= */
// nn.RNN의 shape: 입력 (N, L, H_in) → 출력 (N, L, H), h_n (layer 수, N, H)
// Shapes of nn.RNN: input (N, L, H_in) → output (N, L, H), h_n (layers, N, H)
const S3 = { N: 3, L: 5, Hin: 8, H: 16, nl: 2, bf: true };
const pRNN = (k, Hin, H, nl) => { let s = 0; for (let l = 0; l < nl; l++) s += k * (H * (l ? H : Hin) + H * H + 2 * H); return s; };
// tensor 그림 (2026-12-24): 앞 sheet = 둘째·셋째 축 (행, 열의 칸), 뒤로 쌓인 sheet 수 = 첫째 축. 축마다 이름과 크기
// Tensor picture (2026-12-24): the front sheet = 2nd and 3rd axes (rows and columns of cells), the number of stacked sheets = 1st axis. Each axis carries its name and size
function tensor3(ctx, c, x, y, dims, names, col, title, desc, cell) {
  const [a, b, d] = dims, wd = d * cell, ht = b * cell, off = Math.min(7, 42 / a);
  for (let k = a - 1; k >= 0; k--) {
    const sx = x + k * off, sy = y - k * off;
    ctx.fillStyle = k ? c.bg : c.wash; ctx.fillRect(sx, sy, wd, ht);
    if (!k && cell >= 4) { ctx.save(); ctx.globalAlpha = 0.45; for (let i = 1; i < d; i++) line(ctx, [[sx + i * cell, sy], [sx + i * cell, sy + ht]], col, 0.6); for (let j = 1; j < b; j++) line(ctx, [[sx, sy + j * cell], [sx + wd, sy + j * cell]], col, 0.6); ctx.restore(); }
    ctx.strokeStyle = col; ctx.lineWidth = k ? 1 : 1.4; ctx.strokeRect(sx + 0.5, sy + 0.5, wd, ht);
  }
  txt(ctx, title, x, y - (a - 1) * off - 12, { color: col, size: 12, w: "700" });
  // 축 이름: 왼쪽 = 둘째 축, 아래 = 셋째 축, 오른쪽 위 대각선 = 첫째 축 / axis names: left = 2nd, below = 3rd, top-right diagonal = 1st
  txt(ctx, `${names[1]} = ${b}`, x - 6, y + ht / 2 + 4, { color: c.ink, size: 11, align: "right" });
  txt(ctx, `${names[2]} = ${d}`, x + wd / 2, y + ht + 15, { color: c.ink, size: 11, align: "center" });
  txt(ctx, `${names[0]} = ${a}`, x + wd + (a - 1) * off + 5, y - (a - 1) * off / 2 + 4, { color: c.ink, size: 11 });
  txt(ctx, `(${dims.join(", ")})`, x, y + ht + 34, { color: col, size: 12, mono: true, w: "700" });
  txt(ctx, desc, x, y + ht + 50, { color: c.muted, size: 10.5 });
}
// batch_first 스위치 (2026-12-24): False면 입력과 출력의 앞 두 축 (batch, 길이)이 바뀐다. h_n은 그대로
// batch_first switch (2026-12-24): with False the first two axes (batch, length) of input and output swap; h_n is unchanged
const F3 = fig("cv3", w => (w >= 700 ? 230 : 640), (ctx, w, h, c) => {
  const { N, L, Hin, H, nl, bf } = S3, wide = w >= 700;
  const nN = "N", nL = "L", nIn = "H_in", nH = "H", nl_ = tr("layer", "layers");
  const items = [
    { dims: bf ? [N, L, Hin] : [L, N, Hin], names: bf ? [nN, nL, nIn] : [nL, nN, nIn], col: c.sig, title: tr("입력 x", "input x"), desc: tr("모든 칸의 입력", "the input at every step") },
    { dims: bf ? [N, L, H] : [L, N, H], names: bf ? [nN, nL, nH] : [nL, nN, nH], col: c.ok, title: tr("출력 y", "output y"), desc: tr("모든 칸의 h (마지막 layer)", "h at every step (last layer)") },
    { dims: [nl, N, H], names: [nl_, nN, nH], col: c.miss, title: "h_n", desc: tr("layer마다 마지막 칸의 h", "each layer's h at the last step") }
  ];
  const colW = wide ? (w - 20) / 3 : w - 20, rowH = wide ? h : h / 3, offOf = a => Math.min(7, 42 / a);
  // 세 tensor가 같은 칸 크기를 쓴다 (크기를 바로 비교할 수 있게) / all three tensors share one cell size (so sizes compare directly)
  const cell = Math.max(2, Math.min(14, ...items.map(({ dims: [a, b, d] }) => Math.min((colW - 70 - 56 - (a - 1) * offOf(a)) / d, (rowH - 110 - (a - 1) * offOf(a)) / b))));
  const tall = Math.max(...items.map(({ dims: [a, b] }) => (a - 1) * offOf(a) + b * cell));
  items.forEach((it, k) => {
    const [a, b] = it.dims, off = offOf(a), x0 = 10 + (wide ? k * colW : 0), y0 = wide ? 0 : k * rowH;
    const top = y0 + 30 + Math.max(0, (rowH - 110 - tall) / 2), x = x0 + 62, y = top + (wide ? tall - b * cell : (a - 1) * off);
    tensor3(ctx, c, x, y, it.dims, it.names, it.col, it.title, it.desc, cell);
    if (wide && k === 1) txt(ctx, `→ nn.RNN × ${nl} →`, x0 + 4, y - (a - 1) * off - 12, { color: c.muted, size: 11, align: "center" });
  });
});
function upd3() {
  paint(F3);
  const { N, L, Hin, H, nl, bf } = S3;
  const sh = bf ? tr(`batch_first=True: 입력 (${N}, ${L}, ${Hin}) → 출력 (${N}, ${L}, ${H}), h_n (${nl}, ${N}, ${H})`, `batch_first=True: input (${N}, ${L}, ${Hin}) → output (${N}, ${L}, ${H}), h_n (${nl}, ${N}, ${H})`)
    : tr(`batch_first=False: 입력 (${L}, ${N}, ${Hin}) → 출력 (${L}, ${N}, ${H}), h_n (${nl}, ${N}, ${H}) ← h_n은 batch_first와 상관없다`, `batch_first=False: input (${L}, ${N}, ${Hin}) → output (${L}, ${N}, ${H}), h_n (${nl}, ${N}, ${H}) ← h_n ignores batch_first`);
  $("r3").textContent = sh + "\n" + tr(`parameter 수 (입력 ${Hin}, hidden ${H}, layer ${nl}개): RNN ${commas(pRNN(1, Hin, H, nl))}. 한 layer = H·H_in + H·H + 2H, 둘째 layer부터는 H_in = H. 길이 L과 batch N은 parameter 수를 바꾸지 않는다.`,
    `parameters (input ${Hin}, hidden ${H}, ${nl} layer${nl > 1 ? "s" : ""}): RNN ${commas(pRNN(1, Hin, H, nl))}. One layer = H·H_in + H·H + 2H; from the second layer on, H_in = H. The length L and batch N do not change the parameter count.`);
}
[["i3N", "N"], ["i3L", "L"], ["i3i", "Hin"], ["i3H", "H"], ["i3n", "nl"]].forEach(([id, k]) => bindRange(id, id.replace(/^i/, "o"), v => String(v), v => { S3[k] = v; upd3(); }));
bindSeg("g3bf", v => { S3.bf = v === "1"; upd3(); });

/* ================= 4절 / Section 4 ================= */
// sine 이어 그리기(extrapolation): t = 0~199로 학습, 그 뒤 150칸은 예측을 다음 칸의 입력으로 다시 넣어 이어 그린다
// Sine extrapolation: trained on t = 0–199; the next 150 steps are drawn by feeding each prediction back as the next input
// 저장된 pred[i]는 t = 199 + i의 예측이다 (첫 예측은 진짜 입력 t = 0~198로 만든 t = 199). 진짜 값과 같은 t끼리 비교한다 (2026-12-24 고침: 전에는 한 칸 밀려 그렸다)
// The stored pred[i] is the prediction for t = 199 + i (the first one is t = 199, made from the true inputs t = 0–198). It is compared with the true value at the same t (fixed 2026-12-24: it used to be drawn one step late)
const SN = D13.sine, S4 = { H: "4" }, T4 = 199;
const rmse4 = (H, i0 = 0, i1 = 150) => Math.sqrt(meanOf(SN.runs[H].pred.slice(i0, i1).map((v, i) => (v - SN.true[T4 + i0 + i]) ** 2)));
const F4 = fig("cv4", w => (w >= 560 ? 270 : 300), (ctx, w, h, c) => {
  const R = SN.runs[S4.H], B = { l: 40, t: 48, w: w - 56, h: h - 88 }, A = axes(ctx, c, B, [120, 350], [-1.6, 1.6], { xt: [150, 199, 250, 300, 348], yt: [-1, 0, 1], xlabel: tr("시간 t", "time t") });
  ctx.fillStyle = c.sigwash; ctx.globalAlpha = 0.6; ctx.fillRect(A.X(120), B.t, A.X(T4) - A.X(120), B.h); ctx.globalAlpha = 1;
  txt(ctx, tr("학습 구간 (~199)", "training (–199)"), A.X(124), B.t + 14, { color: c.sig, size: 11, w: "700" });
  txt(ctx, tr("t = 199부터: 예측을 다음 입력으로", "from t = 199: each prediction is the next input"), A.X(T4) + 4, B.t + 14, { color: c.miss, size: 11, w: "700" });
  line(ctx, SN.true.slice(120).map((v, i) => [A.X(120 + i), A.Y(v)]), c.muted, 1.4, [5, 4]);
  line(ctx, R.pred.map((v, i) => [A.X(T4 + i), A.Y(v)]), c.miss, 2.2);
  panelTitle(ctx, c, tr(`점선 = 진짜 sin(0.3t), 주황 = hidden ${S4.H}개 RNN`, `dashed = true sin(0.3t), orange = RNN with hidden ${S4.H}`), B.l, 16);
  txt(ctx, tr(`RMSE: 앞 50칸 ${sci(rmse4(S4.H, 0, 50))} → 뒤 50칸 ${sci(rmse4(S4.H, 100, 150))}`, `RMSE: first 50 steps ${sci(rmse4(S4.H, 0, 50))} → last 50 steps ${sci(rmse4(S4.H, 100, 150))}`), B.l, 34, { color: c.muted, size: 11 });
});
function upd4() {
  paint(F4); const R = SN.runs[S4.H];
  $("r4").textContent = tr(`hidden ${S4.H}개 (parameter ${R.params}개): 150칸 (t = 199~348)의 RMSE ${sci(rmse4(S4.H))}, 앞 50칸 ${sci(rmse4(S4.H, 0, 50))} → 뒤 50칸 ${sci(rmse4(S4.H, 100, 150))}\n` + (S4.H === "1" ? "hidden이 1개면 진동을 만들 수 없다: 흔들리려면 상태가 적어도 2개 (위치와 속도처럼) 있어야 한다." : S4.H === "2" ? "처음에는 겹치다가 peak가 점점 어긋난다: 예측을 다시 입력으로 넣으니 작은 오차가 쌓인다." : "150칸 내내 진짜와 거의 겹친다. 그래도 뒤 50칸의 오차가 앞 50칸보다 크다: 오차가 조금씩 쌓인다."),
    `hidden ${S4.H} (${R.params} parameters): RMSE over the 150 steps (t = 199–348) ${sci(rmse4(S4.H))}, first 50 steps ${sci(rmse4(S4.H, 0, 50))} → last 50 steps ${sci(rmse4(S4.H, 100, 150))}\n` + (S4.H === "1" ? "With 1 hidden unit it cannot oscillate: swinging needs at least 2 states (like position and velocity)." : S4.H === "2" ? "It overlaps at first, then the peaks drift away: feeding predictions back as inputs piles up small errors." : "It stays almost on the true curve for all 150 steps. Still, the last 50 steps have a larger error than the first 50: errors pile up a little."));
}
bindSeg("g4h", v => { S4.H = v; upd4(); });

/* ================= 5절 / Section 5 ================= */
// 글자 단위 LSTM: 글자 embedding의 2D 지도와 browser 안에서 글 만들기
// Character-level LSTM: a 2-D map of the character embeddings, and generating text in the browser
const CH = D13.char, VOC = CH.voc, EMB = deq(CH.emb), WIH = deq(CH.Wih), WHH = deq(CH.Whh), WO = deq(CH.Wo), HID = 64;
const S5 = { temp: 0.8, seed: 1 };
function generate(n, temp, seed) {
  const r = makeRng(seed); let h = new Array(HID).fill(0), cc = new Array(HID).fill(0), k = VOC.indexOf("l"), s = "l";
  for (let step = 0; step < n; step++) {
    const x = EMB[k], z = CH.b.map((b, j) => b + WIH[j].reduce((t, w, i) => t + w * x[i], 0) + WHH[j].reduce((t, w, i) => t + w * h[i], 0));
    // PyTorch LSTM gate 순서: i, f, g, o
    // PyTorch LSTM gate order: i, f, g, o
    cc = cc.map((v, j) => sigm(z[HID + j]) * v + sigm(z[j]) * Math.tanh(z[2 * HID + j]));
    h = cc.map((v, j) => sigm(z[3 * HID + j]) * Math.tanh(v));
    const lo = CH.bo.map((b, q) => (b + WO[q].reduce((t, w, i) => t + w * h[i], 0)) / temp), p = softmaxV(lo);
    let u = r.u(); k = p.findIndex(v => (u -= v) < 0); if (k < 0) k = p.length - 1; s += VOC[k];
  }
  return s;
}
const VOW = "aeiou";
const F5 = fig("cv5", w => (w >= 600 ? 300 : 340), (ctx, w, h, c) => {
  const P = CH.emb2d, xs = P.map(p => p[0]), ys = P.map(p => p[1]), pad = 0.15, x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const B = { l: 20, t: 44, w: w - 40, h: h - 64 }, X = v => B.l + (v - x0 + pad * (x1 - x0)) / ((1 + 2 * pad) * (x1 - x0)) * B.w, Y = v => B.t + B.h - (v - y0 + pad * (y1 - y0)) / ((1 + 2 * pad) * (y1 - y0)) * B.h;
  rrect(ctx, B.l, B.t, B.w, B.h, 6, c.bg, c.line);
  panelTitle(ctx, c, tr(`글자 ${VOC.length}개의 embedding (8개 숫자 → 2개, PCA)`, `Embeddings of the ${VOC.length} characters (8 numbers → 2, PCA)`), B.l, 16);
  txt(ctx, tr("파랑 = 모음, 회색 = 자음, 주황 = 띄어쓰기·문장부호", "blue = vowels, grey = consonants, orange = space and punctuation"), B.l, 34, { color: c.muted, size: 11 });
  // 글자 자리가 거의 같으면 (예: d와 g) 뒤 글자를 옆으로 비킨다. 점은 진짜 자리 (2026-12-24)
  // When two characters sit almost on top of each other (e.g. d and g), the later label steps aside; the dot marks the true spot (2026-12-24)
  const placed = [];
  [...VOC].forEach((ch, k) => {
    const col = VOW.includes(ch) ? c.sig : /[a-z]/.test(ch) ? c.muted : c.miss, px = X(P[k][0]), py = Y(P[k][1]);
    let lx = px, ly = py + 5;
    for (let tries = 0; tries < 6 && placed.some(([qx, qy]) => Math.abs(qx - lx) < 12 && Math.abs(qy - ly) < 14); tries++) lx += (tries % 2 ? -1 : 1) * 12 * (tries + 1);
    placed.push([lx, ly]);
    if (lx !== px) { line(ctx, [[px, py], [lx, ly - 5]], c.line, 1); dot(ctx, px, py, 2, col); }
    txtBg(ctx, c, ch === " " ? "␣" : ch, lx, ly, { color: col, size: 15, w: "700", align: "center", mono: true });
  });
});
function upd5() {
  paint(F5);
  $("r5").textContent = tr(`temperature T = ${fx(S5.temp, 2)}에서 만든 200글자 (browser 안의 LSTM):\n`, `200 characters generated at temperature T = ${fx(S5.temp, 2)} (the LSTM in the browser):\n`) + generate(200, S5.temp, S5.seed);
}
bindRange("i5t", "o5t", v => fx(v, 2), v => { S5.temp = v; upd5(); });
$("b5gen").addEventListener("click", () => { S5.seed++; upd5(); });
// 학습 단계별로 만든 글 (Python, temperature 0.8)
// Text generated at each training stage (Python, temperature 0.8)
$("t5").innerHTML = Object.entries(CH.snaps).map(([st, v]) => `<tr><td class="num">${st}</td><td class="num">${v.loss.toFixed(3)}</td><td><code>${v.text.slice(0, 110).replace(/&/g, "&amp;").replace(/</g, "&lt;")}…</code></td></tr>`).join("");

/* ================= 6절 / Section 6 ================= */
// LSTM gate slider: 2칸째에 +1, 14칸째에 −1을 넣었을 때 cell 상태 c_t와 출력 h_t
// LSTM gate sliders: cell state c_t and output h_t when +1 goes in at step 2 and −1 at step 14
const S6 = { f: 0.9, i: 1, o: 1 };
const G6 = t => (t === 2 ? 1 : t === 14 ? -1 : 0);
const F6 = fig("cv6", 260, (ctx, w, h, c) => {
  const T = 30, cs = [], hs = []; let cc = 0;
  for (let t = 1; t <= T; t++) { cc = S6.f * cc + S6.i * G6(t); cs.push(cc); hs.push(S6.o * Math.tanh(cc)); }
  const B = { l: 44, t: 30, w: w - 60, h: h - 70 }, A = axes(ctx, c, B, [0.5, T + 0.5], [-1.6, 1.6], { xt: [1, 5, 10, 15, 20, 25, 30], yt: [-1, 0, 1], xlabel: tr("시간 t", "time t") });
  [2, 14].forEach(t => { line(ctx, [[A.X(t), B.t], [A.X(t), B.t + B.h]], c.line, 1, [3, 3]); txt(ctx, t === 2 ? tr("+1 넣음", "+1 in") : tr("−1 넣음", "−1 in"), A.X(t) + 4, B.t + 12, { color: c.muted, size: 10.5 }); });
  line(ctx, cs.map((v, t) => [A.X(t + 1), A.Y(v)]), c.sig, 2.2); line(ctx, hs.map((v, t) => [A.X(t + 1), A.Y(v)]), c.miss, 2, [6, 3]);
  panelTitle(ctx, c, tr("파랑 = cell 상태 c_t (기억), 주황 점선 = 출력 h_t", "blue = cell state c_t (memory), orange dashed = output h_t"), B.l, 16);
});
function upd6() {
  paint(F6);
  const half = S6.f > 0 && S6.f < 1 ? Math.log(0.5) / Math.log(S6.f) : null;
  $("r6").textContent = tr(`forget ${fx(S6.f, 2)}, input ${fx(S6.i, 2)}, output ${fx(S6.o, 2)}. ` + (S6.f >= 1 ? "forget = 1: 한 번 넣은 것을 영원히 기억한다." : S6.f <= 0 ? "forget = 0: 바로 잊는다." : `기억이 반으로 줄어드는 데 ${fx(half, 1)}칸 (f^k = 0.5).`) + "\ninput은 새것을 얼마나 넣을지, output은 기억을 얼마나 내보일지. 진짜 LSTM에서는 세 gate가 숫자가 아니라 입력과 h로 그때그때 계산된다.",
    `forget ${fx(S6.f, 2)}, input ${fx(S6.i, 2)}, output ${fx(S6.o, 2)}. ` + (S6.f >= 1 ? "forget = 1: what goes in is remembered forever." : S6.f <= 0 ? "forget = 0: forgotten at once." : `Memory halves after ${fx(half, 1)} steps (f^k = 0.5).`) + "\nInput sets how much new goes in, output how much of the memory is shown. In a real LSTM the three gates are not fixed numbers but computed at every step from the input and h.");
}
bindRange("i6f", "o6f", v => fx(v, 2), v => { S6.f = v; upd6(); });
bindRange("i6i", "o6i", v => fx(v, 2), v => { S6.i = v; upd6(); });
bindRange("i6o", "o6o", v => fx(v, 2), v => { S6.o = v; upd6(); });

/* ================= 7절 / Section 7 ================= */
// 거리에 따른 gradient (학습 전), 긴 기억 실험 (학습 뒤)
// Gradient against distance (before training), and the long-memory experiment (after training)
const GR = D13.grads, MEM = D13.memory;
const F7 = fig("cv7", 270, (ctx, w, h, c) => {
  const B = { l: 58, t: 30, w: w - 76, h: h - 74 }, A = axes(ctx, c, B, [0, 99], [-26, 1], { xt: [0, 20, 40, 60, 80, 99], yt: [0, -5, -10, -15, -20, -25].map(v => [v, v ? "10" + SUP(v) : "1"]), xlabel: tr("거리 (몇 칸 앞의 입력인가)", "distance (how many steps back the input is)") });
  panelTitle(ctx, c, tr("입력을 조금 바꿀 때 마지막 출력이 변하는 정도 (gradient, log, 학습 전)", "How much an input moves the last output (gradient, log, before training)"), B.l, 16);
  [[GR.RNN, c.fa, "RNN"], [GR.LSTM, c.sig, tr("LSTM (기본값)", "LSTM (default)")], [GR.LSTM_f3, c.ok, tr("LSTM, forget bias 3", "LSTM, forget bias 3")]].forEach(([g, col, lab], k) => {
    line(ctx, g.map((v, d) => [A.X(d), A.Y(Math.max(-26, v))]), col, 2.2);
    txtBg(ctx, c, lab, A.X(k === 2 ? 70 : 30 + 22 * k), A.Y(Math.max(-26, g[k === 2 ? 70 : 30 + 22 * k])) + (k === 2 ? -10 : 16), { color: col, size: 11.5, w: "700" });
  });
});
const F7b = fig("cv7b", 260, (ctx, w, h, c) => {
  const B = { l: 52, t: 30, w: w - 70, h: h - 74 }, n = MEM.T.length, A = axes(ctx, c, B, [-0.5, n - 0.5], [0.4, 1.02], { xt: MEM.T.map((T, k) => [k, String(T)]), yt: [[0.5, "50%"], [0.75, "75%"], [1, "100%"]], xlabel: tr("기억해야 하는 거리 D", "distance to remember, D") });
  line(ctx, [[B.l, A.Y(0.5)], [B.l + B.w, A.Y(0.5)]], c.muted, 1, [4, 4]); txt(ctx, tr("찍기 (50%)", "guessing (50%)"), B.l + B.w - 4, A.Y(0.5) - 5, { color: c.muted, size: 10.5, align: "right" });
  panelTitle(ctx, c, tr("첫 값 기억하기: seed 3개의 시험 accuracy (점) — 2,000번 학습", "Recall the first bit: test accuracy, 3 seeds (dots), 2,000 steps"), B.l, 16);
  [["RNN", c.fa, -0.2], ["LSTM", c.sig, 0], ["LSTM_f3", c.ok, 0.2]].forEach(([k, col, dx]) => MEM[k].forEach((accs, i) => accs.forEach(a => dot(ctx, A.X(i + dx), A.Y(a), 4, col, c.bg))));
  [["RNN", c.fa], [tr("LSTM (forget bias 1)", "LSTM (forget bias 1)"), c.sig], ["LSTM (forget bias 3)", c.ok]].forEach(([lab, col], k) => { const y = A.Y(0.8) + k * 16; dot(ctx, B.l + 12, y, 4, col); txt(ctx, lab, B.l + 22, y + 4, { color: col, size: 11, w: "600" }); });
});

/* ================= 1절 둘째 그림: 길이가 바뀔 때 FFN과 RNN (2026-12-24) =================
   Section 1, second figure: FFN vs RNN when the length changes (2026-12-24)
   FFN = 입력 칸 6개 (칸마다 다른 weight). RNN = 같은 상자 (W_x, W_h, b)를 L번. 값 = 1절 첫 그림의 곡선 SER, h = 2절의 숫자 하나짜리 RNN (w_x 0.5, w_h 0.8)
   FFN = 6 input slots (a different weight per slot). RNN = the same box (W_x, W_h, b) L times. Values = section 1's curve SER, h = section 2's one-number RNN (w_x 0.5, w_h 0.8) */
const FFN_IN = 6, S1b = { L: 9, n: 9, timer: 0 };
const pFFN = L => L * 4 + 4, P_RNN4 = 4 + 16 + 4;   // hidden 4: FFN 첫 layer L×4 + 4, RNN W_x 4 + W_h 16 + b 4 / hidden 4: FFN first layer L×4 + 4; RNN W_x 4 + W_h 16 + b 4
const F1b = fig("cv1b", w => (w >= 560 ? 300 : 310), (ctx, w, h, c) => {
  const L = S1b.L, n = Math.max(L, FFN_IN), base = w >= 560 ? 84 : 56, cw = Math.min(58, (w - base - 10) / n), bs = Math.min(40, cw - 5), x0 = Math.max(base, Math.min((w - 12 * cw) / 2, w - 10 - n * cw));
  const cx = k => x0 + k * cw + cw / 2, slotCol = [c.sig, c.ok, c.miss, c.fa, c.vio, c.muted];
  // 값 칸 = 작은 막대 / value cell = a small bar
  const cell = (k, y, on) => {
    const v = SER[k], bh = Math.abs(v) / 1.6 * 12;
    rrect(ctx, cx(k) - bs / 2, y, bs, 28, 4, on ? c.bg : c.wash, on ? c.ink : c.line, 1);
    ctx.fillStyle = on ? c.sig : c.line; ctx.fillRect(cx(k) - 3, v >= 0 ? y + 14 - bh : y + 14, 6, bh);
  };
  const lab = (s, y) => txt(ctx, s, x0 - 8, y, { color: c.muted, size: 11, align: "right" });
  // ① FFN
  panelTitle(ctx, c, tr(`① FFN: 입력 칸 ${FFN_IN}개로 정해져 있다 (칸마다 다른 weight)`, `① FFN: a fixed ${FFN_IN} input slots (a different weight per slot)`), 10, 16);
  lab("x", 46); lab(tr("입력 칸", "slots"), 99);
  for (let k = 0; k < n; k++) {
    if (k < L) cell(k, 28, k < FFN_IN);
    if (k < FFN_IN) {
      rrect(ctx, cx(k) - bs / 2, 82, bs, 26, 5, k < L ? c.bg : c.wash, slotCol[k], 1.6);
      txt(ctx, k < L ? `w${SUB(k + 1)}` : "0", cx(k), 99, { color: k < L ? slotCol[k] : c.muted, size: 11, align: "center", mono: true, w: "700" });
      if (k < L) arrowS(ctx, cx(k), 58, cx(k), 80, c.muted, 1.2, 5);
    } else if (k < L) {
      // 들어갈 칸이 없다 / no slot to go into
      line(ctx, [[cx(k) - 6, 88], [cx(k) + 6, 102]], c.fa, 2); line(ctx, [[cx(k) - 6, 102], [cx(k) + 6, 88]], c.fa, 2);
    }
  }
  if (L > FFN_IN) txt(ctx, tr(`x${SUB(FFN_IN + 1)}~x${SUB(L)}: 들어갈 칸이 없다`, `x${SUB(FFN_IN + 1)}–x${SUB(L)}: no slot`), cx(FFN_IN) - bs / 2, 126, { color: c.fa, size: 11, w: "600" });
  if (L < FFN_IN) txt(ctx, tr(`빈 칸 ${FFN_IN - L}개에는 0을 넣는다`, `${FFN_IN - L} empty slot${FFN_IN - L > 1 ? "s get" : " gets"} 0`), cx(L) - bs / 2, 126, { color: c.muted, size: 11, w: "600" });
  // ② RNN
  const y2 = 152, hs = []; let hh = 0;
  for (let k = 0; k < L; k++) { hh = Math.tanh(0.5 * SER[k] + 0.8 * hh); hs.push(hh); }
  panelTitle(ctx, c, tr("② RNN: 같은 상자 하나를 칸마다 다시 쓴다", "② RNN: one box, reused at every step"), 10, y2);
  lab("x", y2 + 30); lab("h", y2 + 64 + bs / 2);
  for (let k = 0; k < L; k++) {
    const on = k < S1b.n, by = y2 + 60;
    cell(k, y2 + 12, true);
    arrowS(ctx, cx(k), y2 + 42, cx(k), by - 2, c.muted, 1.2, 5);
    ctx.fillStyle = on ? cssRGB(mixRGB(rgb(c.bg), rgb(hs[k] >= 0 ? c.sig : c.fa), Math.min(1, Math.abs(hs[k])) * 0.7)) : c.bg;
    ctx.fillRect(cx(k) - bs / 2, by, bs, bs); ctx.strokeStyle = c.ok; ctx.lineWidth = k === S1b.n - 1 ? 2.6 : 1.4; ctx.strokeRect(cx(k) - bs / 2, by, bs, bs);
    if (on && bs >= 30) txt(ctx, fx(hs[k], 2), cx(k), by + bs / 2 + 4, { color: c.ink, size: 10.5, mono: true, align: "center", w: "600" });
    if (k < L - 1) arrowS(ctx, cx(k) + bs / 2 + 1, by + bs / 2, cx(k + 1) - bs / 2 - 1, by + bs / 2, k < S1b.n - 1 ? c.ok : c.line, 1.4, 5);
  }
  txt(ctx, tr(`초록 상자 ${L}개 = 모두 같은 W_x, W_h, b`, `${L} green boxes = all the same W_x, W_h, b`), x0, y2 + 60 + bs + 20, { color: c.ok, size: 11, w: "600" });
});
function upd1b() {
  paint(F1b);
  const L = S1b.L, d = L - FFN_IN;
  const a = d > 0 ? tr(`길이 ${L}: FFN에는 ${d}칸이 들어갈 자리가 없다 → 버리거나, 입력 ${L}칸짜리 FFN을 새로 만들어 다시 학습해야 한다.`, `Length ${L}: ${d} step${d > 1 ? "s have" : " has"} no slot in the FFN → drop ${d > 1 ? "them" : "it"}, or build and retrain a new FFN with ${L} inputs.`)
    : d < 0 ? tr(`길이 ${L}: FFN의 빈 ${-d}칸에 0을 넣는다 (진짜 값 0과 구별되지 않는다).`, `Length ${L}: the FFN's ${-d} empty slot${-d > 1 ? "s get" : " gets"} 0 (indistinguishable from a real 0).`)
    : tr(`길이 ${L}: FFN의 칸 수와 딱 맞는 유일한 길이다.`, `Length ${L}: the only length that fits the FFN exactly.`);
  $("r1b").textContent = a + tr(` RNN은 같은 상자를 ${L}번 쓴다.\nweight 수 (hidden 4): 입력 ${L}칸 FFN의 첫 layer = ${L} × 4 + 4 = ${pFFN(L)}개 (길이마다 다르다). RNN = W_x 4 + W_h 16 + b 4 = ${P_RNN4}개 (길이와 상관없다).`,
    ` The RNN uses the same box ${L} times.\nWeights (hidden 4): first layer of an FFN with ${L} inputs = ${L} × 4 + 4 = ${pFFN(L)} (changes with the length). RNN = W_x 4 + W_h 16 + b 4 = ${P_RNN4} (independent of the length).`);
}
bindRange("i1bL", "o1bL", v => String(v), v => { stopRun(S1b); S1b.L = v; S1b.n = v; upd1b(); });
$("b1bread").addEventListener("click", () => { S1b.n = 0; upd1b(); runSteps(S1b, S1b.L, () => { S1b.n++; upd1b(); }, 320); });

/* ================= 4절 첫 그림: 주기 3 무늬, 앞 값만 보는 FFN vs h를 들고 가는 RNN (2026-12-24) =================
   Section 4, first figure: the period-3 pattern, an FFN that sees only the previous value vs an RNN that carries h (2026-12-24)
   RNN = 2절의 식, 손으로 고른 w_x = 2, w_h = 0.8, b = 0. h < 0.57이면 "다음은 1"
   RNN = section 2's formula with hand-picked w_x = 2, w_h = 0.8, b = 0. "Next is 1" when h < 0.57 */
const P3 = Array.from({ length: 120 }, (_, i) => (i % 3 === 0 ? 1 : 0)), P3W = { wx: 2, wh: 0.8, th: 0.57 };
const P3H = (() => { let h = 0; return P3.map(x => (h = Math.tanh(P3W.wx * x + P3W.wh * h))); })();
// i번째 값 (0부터)을 읽은 뒤 i+1번째를 맞힌다. FFN: 앞 값이 1이면 다음은 늘 0, 0이면 0과 1이 반반이라 0으로 답한다
// After reading value i (from 0), guess value i+1. FFN: after a 1 the next is always 0; after a 0 it is 0 or 1 half the time, so it answers 0
const g4R = i => (P3H[i] < P3W.th ? 1 : 0), g4F = () => 0;
const W4 = 12, S4b = { n: W4, all: false, timer: 0 };
function tally4(i0, i1) { let r = 0, f = 0; for (let i = i0; i < i1; i++) { if (g4R(i) === P3[i + 1]) r++; if (g4F(i) === P3[i + 1]) f++; } return { r, f, n: i1 - i0 }; }
const F4b = fig("cv4b", w => (w >= 560 ? 290 : 310), (ctx, w, h, c) => {
  const x0 = w >= 560 ? 78 : 60, cw = (w - x0 - 10) / W4, bs = Math.min(30, cw - 4), cx = i => x0 + i * cw + cw / 2, n = S4b.all ? W4 : S4b.n;
  const nw = w < 640;   // 좁은 화면은 짧은 글 / shorter text on narrow screens
  panelTitle(ctx, c, nw ? tr("다음 값 맞히기: FFN vs RNN", "Guess the next value: FFN vs RNN") : tr("다음 값 맞히기: 앞 값만 보는 FFN vs h를 들고 가는 RNN", "Guess the next value: an FFN seeing only the previous value vs an RNN carrying h"), 10, 16);
  txt(ctx, nw ? tr("RNN: w_x = 2, w_h = 0.8, b = 0. h < 0.57이면 \"다음은 1\"", "RNN: w_x = 2, w_h = 0.8, b = 0. h < 0.57 → \"next is 1\"") : tr("RNN = 2절의 식, 손으로 고른 w_x = 2, w_h = 0.8, b = 0. h가 점선 (0.57) 아래면 \"다음은 1\"", "RNN = section 2's formula, hand-picked w_x = 2, w_h = 0.8, b = 0. h below the dashed line (0.57) → \"next is 1\""), 10, 33, { color: c.muted, size: 11 });
  const lab = (s, y) => txt(ctx, s, x0 - 8, y, { color: c.muted, size: 11, align: "right" });
  lab("x_t", 62); lab("h_t", 134); lab(tr("RNN 답", "RNN"), 226); lab(tr("FFN 답", "FFN"), 258);
  for (let i = 0; i < W4; i++) {
    const on = i < n;
    rrect(ctx, cx(i) - bs / 2, 46, bs, 24, 4, on ? (P3[i] ? c.sigwash : c.bg) : c.wash, on ? c.sig : c.line, i === n - 1 && !S4b.all ? 2.4 : 1);
    if (on) txt(ctx, String(P3[i]), cx(i), 63, { color: c.ink, size: 12.5, mono: true, align: "center", w: "700" });
  }
  // h 그림: 되풀이되는 세 값 (방금 1, 0 하나, 0 둘) / h plot: three levels (just saw 1, one 0, two 0s)
  const B = { l: x0, t: 84, w: w - x0 - 10, h: 100 }, Y = v => B.t + B.h - (v - 0.35) / (1.14 - 0.35) * B.h;
  rrect(ctx, B.l, B.t, B.w, B.h, 4, null, c.line, 1);
  line(ctx, [[B.l, Y(P3W.th)], [B.l + B.w, Y(P3W.th)]], c.miss, 1.4, [5, 4]);
  const pts = []; for (let i = 0; i < n; i++) pts.push([cx(i), Y(P3H[i])]);
  if (pts.length > 1) line(ctx, pts, c.line, 1);
  txtBg(ctx, c, "0.57", B.l + B.w - 4, Y(P3W.th) - 4, { color: c.miss, size: 10, align: "right", mono: true });
  // 점선 아래 점은 글을 점 밑에 (선과 겹치지 않게) / labels of dots below the dashed line go under the dot (clear of the line)
  pts.forEach(([x, y], i) => { const lo = P3H[i] < P3W.th; dot(ctx, x, y, 4, lo ? c.miss : c.sig, c.bg); if (cw >= 28) txt(ctx, fx(P3H[i], 2), x, lo ? y + 14 : y - 8, { color: c.ink, size: cw >= 36 ? 10 : 9, align: "center", mono: true }); });
  // 답 칸: j번째 값에 대한 답을 그 값 아래에. 아직 안 나온 다음 값의 답은 점선 테두리
  // Answer cells: the guess for value j sits under value j; the guess for the not-yet-shown next value has a dashed border
  for (let j = 1; j < W4 && j <= n; j++) {
    const pend = j === n, rows = [[g4R(j - 1), 212], [g4F(j - 1), 244]];
    rows.forEach(([gv, y]) => {
      const ok = gv === P3[j], col = pend ? c.muted : ok ? c.ok : c.fa;
      ctx.save(); if (pend) ctx.setLineDash([3, 3]);
      rrect(ctx, cx(j) - bs / 2, y, bs, 22, 4, pend ? c.bg : ok ? c.okwash : c.bg, col, 1.4); ctx.restore();
      txt(ctx, String(gv), cx(j), y + 16, { color: pend ? c.muted : c.ink, size: 12, mono: true, align: "center", w: "700" });
      if (!pend && bs >= 22) txt(ctx, ok ? "✓" : "✗", cx(j) + bs / 2 - 1, y + 9, { color: col, size: 10, w: "700", align: "right" });
    });
  }
  if (n < W4) txt(ctx, tr("점선 = 아직 안 나온 다음 값의 답", "dashed = guess for the next, not-yet-shown value"), x0, 284, { color: c.muted, size: 10.5 });
});
function upd4b() {
  paint(F4b);
  if (S4b.all) {
    const t = tally4(3, 119);
    $("r4b").textContent = tr(`120칸 모두 (처음 3개 예측을 뺀 ${t.n}칸, 결과 1과 같은 셈): RNN ${t.r}/${t.n} = ${fx(100 * t.r / t.n, 1)}%, FFN ${t.f}/${t.n} ≈ ${fx(100 * t.f / t.n, 1)}%\n두 번째 주기부터 h는 ${fx(P3H[3], 2)} (방금 1), ${fx(P3H[4], 2)} (0 하나), ${fx(P3H[5], 2)} (0 둘)를 되풀이한다. h 하나가 "1 뒤로 몇 칸 왔나"를 들고 있다.`,
      `All 120 steps (${t.n} steps after dropping the first 3 guesses, counted as in result 1): RNN ${t.r}/${t.n} = ${fx(100 * t.r / t.n, 1)}%, FFN ${t.f}/${t.n} ≈ ${fx(100 * t.f / t.n, 1)}%\nFrom the second period on, h repeats ${fx(P3H[3], 2)} (just saw 1), ${fx(P3H[4], 2)} (one 0), ${fx(P3H[5], 2)} (two 0s). One number h carries "how many steps since the last 1".`);
  } else {
    const i = S4b.n - 1, hv = P3H[i], lev = hv >= 0.8 ? tr("방금 1", "just saw a 1") : hv >= P3W.th ? tr("1 뒤로 0 하나", "one 0 since the 1") : tr("1 뒤로 0 둘", "two 0s since the 1"), t = tally4(0, i);
    $("r4b").textContent = tr(`x${SUB(i + 1)} = ${P3[i]}, h${SUB(i + 1)} ≈ ${fx(hv, 3)} (${lev}) → RNN: 다음은 ${g4R(i)}. FFN: 앞 값이 ${P3[i]} → ${P3[i] ? "다음은 늘 0" : "다음이 0인지 1인지 반반이라 0이라 답한다"}.\n` + (i ? `지금까지 맞힌 수 (값 2~${i + 1}): RNN ${t.r}/${t.n}, FFN ${t.f}/${t.n}` : "한 칸을 눌러 다음 값을 보자."),
      `x${SUB(i + 1)} = ${P3[i]}, h${SUB(i + 1)} ≈ ${fx(hv, 3)} (${lev}) → RNN: next is ${g4R(i)}. FFN: the previous value is ${P3[i]} → ${P3[i] ? "the next is always 0" : "the next is 0 or 1 half the time, so it answers 0"}.\n` + (i ? `Right so far (values 2–${i + 1}): RNN ${t.r}/${t.n}, FFN ${t.f}/${t.n}` : "Press One step to see the next value."));
  }
}
$("b4bstep").addEventListener("click", () => { stopRun(S4b); S4b.all = false; S4b.n = S4b.n >= W4 ? 1 : S4b.n + 1; upd4b(); });
$("b4bplay").addEventListener("click", () => { S4b.all = false; S4b.n = 1; upd4b(); runSteps(S4b, W4 - 1, () => { S4b.n++; upd4b(); }, 600); });
$("b4ball").addEventListener("click", () => { stopRun(S4b); S4b.all = true; upd4b(); });

/* ================= 5절 둘째 그림: embedding = 표에서 행 꺼내기 (2026-12-24) =================
   Section 5, second figure: embedding = picking a row from a table (2026-12-24)
   E = 학습된 글자 LSTM의 nn.Embedding(24, 8) weight (assets/data, int8로 저장). 글자 → 번호 k → E[k] (8개)
   E = the trained character LSTM's nn.Embedding(24, 8) weight (assets/data, stored as int8). character → number k → E[k] (8 numbers) */
const WORD5 = "lorem ipsum", S5b = { k: 0, timer: 0 }, EMAX = Math.max(...EMB.flat().map(Math.abs));
const F5b = fig("cv5b", w => (w >= 700 ? 330 : 470), (ctx, w, h, c) => {
  const wide = w >= 700, q = WORD5[S5b.k], k = VOC.indexOf(q), e = EMB[k], show = s => (s === " " ? "␣" : s);
  const cw = Math.min(28, ((wide ? w * 0.36 : w) - 24) / WORD5.length);
  // ① 글자 → 번호 (+ one-hot) / ① character → number (+ one-hot)
  panelTitle(ctx, c, tr("① 글자 → 번호", "① character → number"), 12, 16);
  [...WORD5].forEach((s, i) => { const x = 12 + i * cw, on = i === S5b.k; rrect(ctx, x, 26, cw - 3, 26, 4, on ? c.sigwash : c.bg, on ? c.sig : c.line, on ? 2 : 1); txt(ctx, show(s), x + (cw - 3) / 2, 44, { color: c.ink, size: 13, mono: true, align: "center", w: "700" }); });
  txt(ctx, `'${show(q)}' → ${tr("번호", "number")} ${k}`, 12, 76, { color: c.sig, size: 13, mono: true, w: "700" });
  const oc = Math.min(11, ((wide ? w * 0.36 : w) - 24) / VOC.length);
  txt(ctx, tr(`one-hot: ${VOC.length}칸 중 ${k}번만 1`, `one-hot: only slot ${k} of ${VOC.length} is 1`), 12, 98, { color: c.muted, size: 11 });
  for (let i = 0; i < VOC.length; i++) { ctx.fillStyle = i === k ? c.sig : c.bg; ctx.fillRect(12 + i * oc, 106, oc - 1, 12); ctx.strokeStyle = c.line; ctx.lineWidth = 0.8; ctx.strokeRect(12 + i * oc + 0.5, 106.5, oc - 2, 11); }
  // ② 표 E (24 × 8) / ② table E (24 × 8)
  const rh = wide ? (h - 56) / VOC.length : 11, ec = wide ? 18 : 16, tx = wide ? Math.round(w * 0.36) + 34 : 34, ty = wide ? 36 : 154;
  panelTitle(ctx, c, wide ? tr(`② 표 E (${VOC.length} × 8, 학습된 값)`, `② table E (${VOC.length} × 8, learned values)`) : tr(`② 표 E (${VOC.length} × 8)`, `② table E (${VOC.length} × 8)`), tx - 22, ty - 14);
  for (let r = 0; r < VOC.length; r++) {
    txt(ctx, show(VOC[r]), tx - 6, ty + r * rh + rh * 0.8, { color: r === k ? c.miss : c.muted, size: Math.min(10, rh), mono: true, align: "right", w: r === k ? "700" : "400" });
    for (let j = 0; j < 8; j++) { const v = EMB[r][j]; ctx.fillStyle = cssRGB(mixRGB(rgb(c.bg), rgb(v >= 0 ? c.sig : c.fa), Math.min(1, Math.abs(v) / EMAX))); ctx.fillRect(tx + j * ec, ty + r * rh, ec - 1, rh - 1); }
  }
  ctx.strokeStyle = c.miss; ctx.lineWidth = 2; ctx.strokeRect(tx - 1, ty + k * rh - 1, 8 * ec + 1, rh + 1);
  // ③ 꺼낸 행 = vector e_k / ③ the picked row = vector e_k
  const vx = tx + 8 * ec + (wide ? 56 : 34), vw = w - vx - 14, vy = ty + 4, bh = wide ? 26 : 30, mid = vx + vw / 2;
  arrowS(ctx, tx + 8 * ec + 4, ty + k * rh + rh / 2, vx - 6, clamp(ty + k * rh + rh / 2, vy, vy + 8 * bh), c.miss, 1.6, 6);
  panelTitle(ctx, c, tr(`③ e = E[${k}] (8개)`, `③ e = E[${k}] (8 numbers)`), vx, ty - 14);
  line(ctx, [[mid, vy - 4], [mid, vy + 8 * bh]], c.line, 1);
  e.forEach((v, j) => { const bw = v / EMAX * (vw / 2 - 30); ctx.fillStyle = v >= 0 ? c.sig : c.fa; ctx.globalAlpha = 0.8; ctx.fillRect(Math.min(mid, mid + bw), vy + j * bh + 4, Math.abs(bw), bh - 10); ctx.globalAlpha = 1; txt(ctx, fx(v, 2), v >= 0 ? mid + bw + 4 : mid + bw - 4, vy + j * bh + bh / 2 + 4, { color: c.ink, size: 10.5, mono: true, align: v >= 0 ? "left" : "right" }); });
  txt(ctx, tr("→ RNN 상자의 입력 x_t", "→ the RNN box's input x_t"), vx, vy + 8 * bh + 18, { color: c.miss, size: 11.5, w: "600" });
});
function upd5b() {
  paint(F5b);
  const q = WORD5[S5b.k], k = VOC.indexOf(q), m = VOC.indexOf("m"), show = s => (s === " " ? "␣" : s);
  $("r5b").textContent = tr(`'${show(q)}' → 번호 ${k} → E[${k}] = (${EMB[k].map(v => fx(v, 2)).join(", ")})\n같은 글자는 늘 같은 행: 'm'은 lorem과 ipsum에 두 번 나오지만 두 번 다 E[${m}]. nn.Embedding이 하는 일은 이 행 꺼내기뿐이고, E의 ${VOC.length * 8}개 숫자는 학습으로 고친다.`,
    `'${show(q)}' → number ${k} → E[${k}] = (${EMB[k].map(v => fx(v, 2)).join(", ")})\nThe same character always gets the same row: 'm' appears twice (lorem, ipsum) and both times it is E[${m}]. All nn.Embedding does is pick this row; the ${VOC.length * 8} numbers of E are tuned by training.`);
}
$("b5bstep").addEventListener("click", () => { stopRun(S5b); S5b.k = (S5b.k + 1) % WORD5.length; upd5b(); });
$("b5bplay").addEventListener("click", () => { S5b.k = 0; upd5b(); runSteps(S5b, WORD5.length - 1, () => { S5b.k++; upd5b(); }, 700); });

/* ================= 7절 첫 그림: gradient를 마지막 칸에서 거꾸로 따라가기 (2026-12-24) =================
   Section 7, first figure: following the gradient backwards from the last step (2026-12-24)
   숫자 하나짜리 RNN (w_x = 0.5, 입력 1, 0, 0, 1, …, 30칸 = 2절의 입력을 이어 간 것). ∂h_T/∂x_t = w_x (1 − h_t²) × Π_{k>t} w_h (1 − h_k²)
   One-number RNN (w_x = 0.5, inputs 1, 0, 0, 1, …, 30 steps = section 2's inputs continued). ∂h_T/∂x_t = w_x (1 − h_t²) × Π_{k>t} w_h (1 − h_k²) */
const T7 = 30, X7 = Array.from({ length: T7 }, (_, i) => (i % 3 === 0 ? 1 : 0)), S7a = { wh: 0.8, d: 29, timer: 0 };
function run7a(wh) {
  const H = []; let h = 0; X7.forEach(x => { h = Math.tanh(0.5 * x + wh * h); H.push(h); });
  // fac[t] = ∂h_t/∂h_{t−1} = w_h (1 − h_t²) (0부터 센 index) / fac[t] = ∂h_t/∂h_{t−1} = w_h (1 − h_t²) (0-based index)
  const fac = H.map(v => wh * (1 - v * v)), g = new Array(T7); let acc = 1;
  for (let t = T7 - 1; t >= 0; t--) { g[t] = 0.5 * (1 - H[t] ** 2) * acc; acc *= fac[t]; }
  return { H, fac, g };
}
const F7a = fig("cv7a", w => (w >= 560 ? 300 : 320), (ctx, w, h, c) => {
  const R = run7a(S7a.wh), d = S7a.d, tc = T7 - 1 - d, x0 = 50, B = { l: x0, t: 78, w: w - x0 - 12, h: h - 78 - 46 }, cw = B.w / T7;
  panelTitle(ctx, c, tr("h₃₀이 입력 x_t에 얼마나 민감한가: 마지막 칸에서 거꾸로", "How sensitive is h₃₀ to each input x_t: backwards from the last step"), 10, 16);
  txt(ctx, tr(`2절의 RNN: w_x = 0.5, w_h = ${fx(S7a.wh, 2)}, 입력 1, 0, 0, 1, 0, 0, … (30칸)`, `Section 2's RNN: w_x = 0.5, w_h = ${fx(S7a.wh, 2)}, inputs 1, 0, 0, 1, 0, 0, … (30 steps)`), 10, 33, { color: c.muted, size: 11 });
  const A = axes(ctx, c, B, [0, T7], [-18, 0], { xt: [[0.5, "1"], [9.5, "10"], [19.5, "20"], [29.5, "30"]], yt: [0, -6, -12, -18].map(v => [v, v ? "10" + SUP(v) : "1"]), xlabel: tr("입력 위치 t (오른쪽 끝 = 마지막 칸)", "input position t (right end = the last step)") });
  for (let t = 0; t < T7; t++) {
    const x = A.X(t + 0.5), on = t >= tc;
    ctx.fillStyle = X7[t] ? c.sigwash : c.bg; ctx.fillRect(x - cw / 2 + 1, 46, cw - 2, 18);
    ctx.strokeStyle = on ? c.miss : c.line; ctx.lineWidth = on ? 1.4 : 1; ctx.strokeRect(x - cw / 2 + 1.5, 46.5, cw - 3, 17);
    if (cw >= 11) txt(ctx, String(X7[t]), x, 59, { color: c.ink, size: 10, mono: true, align: "center" });
    if (on) {
      const v = Math.max(-18, Math.log10(R.g[t])), y = A.Y(v);
      ctx.fillStyle = t === tc ? c.miss : c.fa; ctx.globalAlpha = t === tc ? 1 : 0.5; ctx.fillRect(x - cw * 0.36, y, cw * 0.72, A.Y(-18) - y); ctx.globalAlpha = 1;
      // 10⁻¹⁸보다 작아 막대가 없는 칸은 바닥에 ▼ 표시 / steps below 10⁻¹⁸ (no bar) get a ▼ at the floor
      if (Math.log10(R.g[t]) < -18) txt(ctx, "▼", x, A.Y(-18) - 3, { color: t === tc ? c.miss : c.fa, size: 9, align: "center" });
    }
  }
  // 글 밑에 들어가는 막대 중 가장 높은 것 위에 쓴다 / write the label above the tallest drawn bar beneath it
  const lx = clamp(A.X(tc + 0.5), B.l + 50, B.l + B.w - 50); let ty = A.Y(Math.max(-18, Math.log10(R.g[tc])));
  for (let t = tc; t < T7; t++) if (Math.abs(A.X(t + 0.5) - lx) < 56) ty = Math.min(ty, A.Y(Math.max(-18, Math.log10(R.g[t]))));
  txtBg(ctx, c, `x${SUB(tc + 1)}: ${sci(R.g[tc])}`, lx, Math.max(B.t - 2, ty - 8), { color: c.miss, size: 11.5, w: "700", align: "center", mono: true });
});
function upd7a() {
  paint(F7a);
  const R = run7a(S7a.wh), d = S7a.d, t = T7 - 1 - d, last = R.g[T7 - 1], mx = Math.max(...R.fac.slice(1));
  const a = d === 0 ? tr(`거리 0 (x₃₀): ∂h₃₀/∂x₃₀ = w_x (1 − h₃₀²) = 0.5 × (1 − ${fx(R.H[t], 3)}²) ≈ ${sci(last)}`, `Distance 0 (x₃₀): ∂h₃₀/∂x₃₀ = w_x (1 − h₃₀²) = 0.5 × (1 − ${fx(R.H[t], 3)}²) ≈ ${sci(last)}`)
    : tr(`거리 ${d} (x${SUB(t + 1)}): 방금 곱한 수 w_h (1 − h${SUB(t + 2)}²) = ${fx(S7a.wh, 2)} × (1 − ${fx(R.H[t + 1], 3)}²) ≈ ${fx(R.fac[t + 1], 3)}. 곱한 수 ${d}개 → ∂h₃₀/∂x${SUB(t + 1)} ≈ ${sci(R.g[t])} = x₃₀의 ${sci(R.g[t] / last)}배`,
      `Distance ${d} (x${SUB(t + 1)}): just multiplied by w_h (1 − h${SUB(t + 2)}²) = ${fx(S7a.wh, 2)} × (1 − ${fx(R.H[t + 1], 3)}²) ≈ ${fx(R.fac[t + 1], 3)}. ${d} factor${d > 1 ? "s" : ""} so far → ∂h₃₀/∂x${SUB(t + 1)} ≈ ${sci(R.g[t])} = ${sci(R.g[t] / last)} × that of x₃₀`);
  const b = tr(`이 입력에서 곱하는 수 w_h (1 − h²)는 모두 1보다 작다 (가장 큰 것 ${fx(mx, 2)}).` + (S7a.wh > 1 ? " w_h가 1보다 커도 h가 ±1 쪽으로 가서 (1 − h²)가 작아진다." : ""),
    `Every factor w_h (1 − h²) for this input is below 1 (largest ${fx(mx, 2)}).` + (S7a.wh > 1 ? " Even with w_h above 1, h moves toward ±1 and (1 − h²) gets small." : ""));
  $("r7a").textContent = a + "\n" + b;
  $("b7astep").textContent = d >= T7 - 1 ? tr("x₃₀으로 돌아가기", "Back to x₃₀") : tr("한 칸 거슬러", "One step back");
}
bindRange("i7ah", "o7ah", v => fx(v, 2), v => { S7a.wh = v; upd7a(); });
$("b7astep").addEventListener("click", () => { stopRun(S7a); S7a.d = S7a.d >= T7 - 1 ? 0 : S7a.d + 1; upd7a(); });
$("b7aplay").addEventListener("click", () => { S7a.d = 0; upd7a(); runSteps(S7a, T7 - 1, () => { S7a.d++; upd7a(); }, 180); });

/* ================= 7절 둘째 그림: PyTorch RNN의 gradient와 기억 실험, RNN만 (2026-12-24) =================
   Section 7, second figure: the PyTorch RNN's gradient and the memory experiment, RNN only (2026-12-24)
   ① GR.RNN = log10 gradient (hidden 32, 학습 전), ② MEM.RNN = 첫 값 기억하기 (hidden 16, 2,000번 학습), 둘 다 assets/data
   ① GR.RNN = log10 gradient (hidden 32, untrained), ② MEM.RNN = recall the first bit (hidden 16, 2,000 steps), both from assets/data */
const S7r = { D: 40 };
const F7r = fig("cv7r", w => (stacked(w, 300, 2, 28) ? 580 : 290), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 300), D = S7r.D, k = MEM.T.indexOf(D), G = GR.RNN;
  {
    const p = P[0], B = { l: p.x + 52, t: p.y + 48, w: p.w - 62, h: p.h - 94 };
    const A = axes(ctx, c, B, [0, 99], [-26, 1], { xt: [0, 20, 40, 60, 80, 99], yt: [0, -5, -10, -15, -20, -25].map(v => [v, v ? "10" + SUP(v) : "1"]), xlabel: tr("거리 d (몇 칸 앞의 입력)", "distance d (steps back)") });
    panelTitle(ctx, c, tr("① gradient: hidden 32, 학습 전", "① Gradient: hidden 32, untrained"), p.x + 4, p.y + 16);
    txt(ctx, tr("d칸 앞 입력을 조금 바꿀 때 마지막 출력이 변하는 정도", "how much the last output moves when the input d steps back is nudged"), p.x + 4, p.y + 33, { color: c.muted, size: 10.5 });
    line(ctx, G.map((v, i) => [A.X(i), A.Y(Math.max(-26, v))]), c.fa, 2);
    line(ctx, [[A.X(D), B.t], [A.X(D), B.t + B.h]], c.miss, 1.2, [4, 3]); dot(ctx, A.X(D), A.Y(G[D]), 5, c.miss, c.bg);
    txtBg(ctx, c, `d = ${D}: ${sci(10 ** G[D])}`, clamp(A.X(D) + 8, B.l + 4, B.l + B.w - 116), A.Y(G[D]) - 9, { color: c.miss, size: 11.5, w: "700" });
  }
  {
    const p = P[1], B = { l: p.x + 46, t: p.y + 48, w: p.w - 56, h: p.h - 94 }, n = MEM.T.length;
    const A = axes(ctx, c, B, [-0.5, n - 0.5], [0.4, 1.04], { xt: MEM.T.map((T, i) => [i, String(T)]), yt: [[0.5, "50%"], [0.75, "75%"], [1, "100%"]], xlabel: tr("기억해야 하는 거리 D", "distance to remember, D") });
    panelTitle(ctx, c, tr("② 첫 값 기억하기: hidden 16, 학습 뒤", "② Recall the first bit: hidden 16, trained"), p.x + 4, p.y + 16);
    txt(ctx, tr("점 = seed 3개의 시험 accuracy, 점선 = 찍기 (50%)", "dots = test accuracy of 3 seeds, dashed = guessing (50%)"), p.x + 4, p.y + 33, { color: c.muted, size: 10.5 });
    ctx.fillStyle = c.sigwash; ctx.globalAlpha = 0.7; ctx.fillRect(A.X(k - 0.42), B.t, A.X(k + 0.42) - A.X(k - 0.42), B.h); ctx.globalAlpha = 1;
    line(ctx, [[B.l, A.Y(0.5)], [B.l + B.w, A.Y(0.5)]], c.muted, 1, [4, 4]);
    MEM.RNN.forEach((accs, i) => accs.forEach((a, j) => dot(ctx, A.X(i + (j - 1) * 0.16), A.Y(a), 4.5, a > 0.9 ? c.ok : c.fa, c.bg)));
    const ok = MEM.RNN[k].filter(a => a > 0.9).length;
    txtBg(ctx, c, tr(`성공 ${ok}/3`, `${ok}/3 succeed`), A.X(k), A.Y(0.74), { color: ok === 3 ? c.ok : c.fa, size: 12, w: "700", align: "center" });
  }
});
function upd7r() {
  paint(F7r);
  const D = S7r.D, k = MEM.T.indexOf(D), accs = MEM.RNN[k], ok = accs.filter(a => a > 0.9).length, G = GR.RNN;
  const pc = accs.map(a => fx(a * 100, 1) + "%").join(", ");
  $("r7r").textContent = tr(`D = ${D}: ① ${D}칸 앞 입력의 gradient ≈ ${sci(10 ** G[D])} (거리 0: ${sci(10 ** G[0])}) ② 첫 값을 ${D}칸 뒤에 맞히기: seed 3개의 시험 accuracy ${pc} → 성공 (90% 넘음) ${ok}/3\n`, `D = ${D}: ① gradient of the input ${D} steps back ≈ ${sci(10 ** G[D])} (distance 0: ${sci(10 ** G[0])}) ② recall the first bit ${D} steps later: test accuracy of 3 seeds ${pc} → ${ok}/3 succeed (above 90%)\n`)
    + (ok === 3 ? tr("가까운 입력은 gradient가 커서 학습이 쓰는 법을 쉽게 찾는다.", "A nearby input has a large gradient, so training easily finds how to use it.")
      : ok > 0 ? tr("seed에 따라 되기도 하고 안 되기도 한다: 먼 입력의 gradient가 작아 학습이 불안하다.", "It works for some seeds and not others: the distant input's gradient is small, so training is unreliable.")
        : tr("gradient가 거의 0이라 학습이 첫 값을 쓰는 법을 찾지 못하고 찍는다.", "The gradient is almost 0, so training never finds how to use the first bit and the model guesses."));
}
bindSeg("g7r", v => { S7r.D = +v; upd7r(); });

// 처음 그리기
// First paint
upd1(); upd1b(); upd2(); upd3(); upd4b(); upd4(); upd5(); upd5b(); upd6(); upd7a(); upd7r(); paint(F7); paint(F7b);
repaintAll();
