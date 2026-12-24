/* 9장 그림과 조작. 한글판(ch09-metrics-weights-KR.html)과 영어판(ch09-metrics-weights.html)이 같이 쓴다
   Chapter 9 figures and interactions, shared by the Korean and English pages */
"use strict";

/* ================= 1~2절 / Sections 1-2 ================= */
// 점수 distribution 두 개(negative, positive)와 threshold. threshold보다 크면 "positive"라고 답한다
// Two score distributions (negative, positive) and a threshold. Scores above it are called "positive"
const R1 = makeRng(19), NEG = Array.from({ length: 500 }, () => -1 + R1.n()), POS = Array.from({ length: 500 }, () => 1 + R1.n());
const S1 = { t: 0 };
function cm(t, pos = POS, neg = NEG) { const TP = pos.filter(s => s > t).length, FN = pos.length - TP, FP = neg.filter(s => s > t).length, TN = neg.length - FP; return { TP, FN, FP, TN }; }
function metrics(m) {
  const n = m.TP + m.FN + m.FP + m.TN, acc = (m.TP + m.TN) / n, prec = m.TP + m.FP ? m.TP / (m.TP + m.FP) : 0, rec = m.TP + m.FN ? m.TP / (m.TP + m.FN) : 0;
  return { acc, prec, rec, f1: prec + rec ? 2 * prec * rec / (prec + rec) : 0 };
}
function hist(vals, lo, hi, nb) { const h = new Array(nb).fill(0); vals.forEach(v => { const k = Math.floor((v - lo) / (hi - lo) * nb); if (k >= 0 && k < nb) h[k]++; }); return h; }
// pad = 머리 글자와 칸 사이 거리 (2절 그림은 테두리가 있어 더 띄움)
// pad = gap between the header labels and the cells (wider in the section 2 figure, which draws outlines)
function drawCM(ctx, c, m, x, y, cs, pad = 8) {
  const cells = [[m.TP, "TP", c.ok, tr("맞게 positive", "true positive")], [m.FN, "FN", c.fa, tr("놓침", "missed")], [m.FP, "FP", c.miss, tr("false alarm", "false alarm")], [m.TN, "TN", c.sig, tr("맞게 negative", "true negative")]];
  txt(ctx, tr("model: positive", "model: positive"), x + cs / 2, y - pad, { color: c.muted, size: 11, align: "center" }); txt(ctx, tr("model: negative", "model: negative"), x + cs * 1.5, y - pad, { color: c.muted, size: 11, align: "center" });
  txt(ctx, tr("정답 positive", "actual positive"), x - pad, y + cs / 2 + 4, { color: c.muted, size: 11, align: "right" }); txt(ctx, tr("정답 negative", "actual negative"), x - pad, y + cs * 1.5 + 4, { color: c.muted, size: 11, align: "right" });
  [[0, 0, 0], [1, 0, 1], [0, 1, 2], [1, 1, 3]].forEach(([i, j, k]) => {
    const [v, ab, col, nm] = cells[k], X = x + i * cs, Y = y + j * cs;
    ctx.fillStyle = col; ctx.globalAlpha = 0.18; ctx.fillRect(X + 2, Y + 2, cs - 4, cs - 4); ctx.globalAlpha = 1; ctx.strokeStyle = col; ctx.lineWidth = 1.6; ctx.strokeRect(X + 2, Y + 2, cs - 4, cs - 4);
    txt(ctx, String(v), X + cs / 2, Y + cs / 2 + 2, { color: c.ink, size: 20, w: "700", align: "center", mono: true });
    txt(ctx, ab, X + cs / 2, Y + cs / 2 + 19, { color: col, size: 11, w: "700", align: "center" });
    txt(ctx, nm, X + cs / 2, Y + cs / 2 + 32, { color: col, size: 10.5, align: "center" });
  });
}
const F1 = fig("cv1", w => (w >= 680 ? 300 : 600), (ctx, w, h, c) => {
  const wide = w >= 680, B = { l: 44, t: 30, w: wide ? w * 0.55 - 60 : w - 60, h: 220 }, lo = -4.5, hi = 4.5, nb = 45, hn = hist(NEG, lo, hi, nb), hp = hist(POS, lo, hi, nb), top = Math.max(...hn, ...hp) * 1.1;
  const A = axes(ctx, c, B, [lo, hi], [0, top], { xt: [-4, -2, 0, 2, 4], yt: ticksR(0, top, 3), xlabel: tr("model의 점수", "the model's score") });
  panelTitle(ctx, c, tr("negative 500개(파랑)와 positive 500개(주황)의 점수", "Scores of 500 negatives (blue) and 500 positives (orange)"), B.l, 16);
  const bw = A.X(lo + (hi - lo) / nb) - A.X(lo);
  for (let k = 0; k < nb; k++) {
    const x = A.X(lo + k * (hi - lo) / nb), right = lo + (k + 0.5) * (hi - lo) / nb > S1.t;
    ctx.globalAlpha = right ? 0.75 : 0.3; ctx.fillStyle = c.sig; ctx.fillRect(x, A.Y(hn[k]), bw - 1, B.t + B.h - A.Y(hn[k]));
    ctx.fillStyle = c.miss; ctx.fillRect(x + bw * 0.25, A.Y(hp[k]), bw * 0.5, B.t + B.h - A.Y(hp[k])); ctx.globalAlpha = 1;
  }
  line(ctx, [[A.X(S1.t), B.t], [A.X(S1.t), B.t + B.h]], c.ink, 2.2);
  txtBg(ctx, c, tr(`threshold ${fx(S1.t)} → 오른쪽 = "positive"`, `threshold ${fx(S1.t)} → right = "positive"`), A.X(S1.t) + 6, B.t + 14, { color: c.ink, size: 11.5, w: "700" });
  const m = cm(S1.t), cs = wide ? 92 : 84, cx = wide ? B.l + B.w + 150 : 140, cy = wide ? 62 : B.t + B.h + 80;
  drawCM(ctx, c, m, cx, cy, cs);
  txt(ctx, "confusion matrix", cx + cs, cy - 28, { color: c.ink, size: 12.5, w: "700", align: "center" });
});
const F2 = fig("cv2", 270, (ctx, w, h, c) => {
  const B = { l: 44, t: 30, w: w - 60, h: h - 74 }, ts = Array.from({ length: 121 }, (_, i) => -3 + i * 0.05), M = ts.map(t => metrics(cm(t)));
  const A = axes(ctx, c, B, [-3, 3], [0, 1.02], { xt: [-3, -2, -1, 0, 1, 2, 3], yt: [[0, "0"], [0.5, "50%"], [1, "100%"]], xlabel: tr("threshold", "threshold") });
  panelTitle(ctx, c, tr("threshold에 따른 네 가지 숫자", "Four numbers as the threshold moves"), B.l, 16);
  // 색: precision 보라, recall 파랑, F1 초록 (2절 그림과 같게) / colours: precision violet, recall blue, F1 green (as in section 2)
  [["acc", c.muted, "accuracy"], ["prec", c.vio, "precision"], ["rec", c.sig, "recall"], ["f1", c.ok, "F1"]].forEach(([k, col, nm], i) => {
    line(ctx, ts.map((t, j) => [A.X(t), A.Y(M[j][k])]), col, k === "f1" ? 2.8 : 2);
    txtBg(ctx, c, nm, B.l + B.w - 4, B.t + 14 + i * 16, { color: col, size: 11.5, w: "700", align: "right" });
  });
  line(ctx, [[A.X(S1.t), B.t], [A.X(S1.t), B.t + B.h]], c.ink, 1.4, [4, 3]);
});
function upd1() {
  paint(F1); paint(F2);
  const m = cm(S1.t), r = metrics(m);
  // 두 언어 같은 글. 반올림한 값이 정확하면 "=", 아니면 "≈" (ap)
  // Same text in both languages. "=" when the rounded value is exact, else "≈" (ap)
  $("r1").textContent = `TP ${m.TP}, FN ${m.FN}, FP ${m.FP}, TN ${m.TN}\naccuracy = (${m.TP} + ${m.TN}) / 1000 ${ap(r.acc)}   precision = ${m.TP} / (${m.TP} + ${m.FP}) ${ap(r.prec)}   recall = ${m.TP} / (${m.TP} + ${m.FN}) ${ap(r.rec)}   F1 ${ap(r.f1)}`;
}
// 소수 d자리로 반올림한 값 앞에 "= " 또는 "≈ "를 붙인다
// Prefix the value rounded to d decimals with "= " (exact) or "≈ " (rounded)
function ap(v, d = 3) { return (Math.abs(Math.round(v * 10 ** d) / 10 ** d - v) < 1e-12 ? "= " : "≈ ") + fx(v, d); }
bindRange("i1t", "o1t", v => fx(v), v => { S1.t = v; upd1(); });

/* ================= 3절 / Section 3 ================= */
// positive가 드물어질 때: 같은 model(threshold 0)인데 precision이 무너진다
// When positives become rare: the same model (threshold 0), yet precision collapses
// threshold slider (2026-12-24): 처음 값 0 = 표의 값. 올리면 precision ↑, recall ↓
// Threshold slider (2026-12-24): start value 0 = the table. Raising it trades recall for precision
const S3 = { prev: 5, t: 0 };   // slider 처음 값과 같게 / same as the sliders' start values
function m3() { const np = Math.max(1, Math.round(1000 * S3.prev / 100)), nn = 1000 - np, r = makeRng(23), pos = Array.from({ length: np }, () => 1 + r.n()), neg = Array.from({ length: nn }, () => -1 + r.n()); return { m: cm(S3.t, pos, neg), np, nn }; }
const F3 = fig("cv3", 260, (ctx, w, h, c) => {
  const { m, nn } = m3(), r = metrics(m), base = nn / 1000, B = { l: 44, t: 30, w: w - 60, h: h - 70 };
  const A = axes(ctx, c, B, [0, 5], [0, 1.05], { xt: [], yt: [[0, "0"], [0.5, "50%"], [1, "100%"]] });
  panelTitle(ctx, c, tr(`positive ${S3.prev}% (1000개 중 ${1000 - nn}개), threshold ${fx(S3.t, 1)}`, `positives ${S3.prev}% (${1000 - nn} of 1000), threshold ${fx(S3.t, 1)}`), B.l, 16);
  [["accuracy", r.acc, c.muted], ["precision", r.prec, c.vio], ["recall", r.rec, c.sig], ["F1", r.f1, c.ok], [tr("\"모두 negative\"|model의 accuracy", "accuracy of an|\"all negative\" model"), base, c.line]].forEach(([nm, v, col], i) => {
    const x = A.X(i + 0.5), bw = B.w / 5 * 0.5, y = A.Y(v);
    ctx.fillStyle = col; ctx.globalAlpha = i === 4 ? 1 : 0.8; ctx.fillRect(x - bw / 2, y, bw, B.t + B.h - y); ctx.globalAlpha = 1;
    txt(ctx, Math.round(v * 100) + "%", x, y - 5, { color: c.ink, size: 11.5, w: "700", align: "center", mono: true });
    // 다섯째 이름은 두 줄로 (좁은 화면에서 옆 이름과 겹치지 않게) / the fifth name on two lines (so it never meets its neighbour on narrow screens)
    nm.split("|").forEach((part, j) => txt(ctx, part, x, B.t + B.h + 15 + j * 12, { color: c.ink, size: i === 4 ? 9.5 : 11, align: "center" }));
  });
});
function upd3() {
  paint(F3); paint(F3b);
  const { m } = m3(), r = metrics(m);
  // 문장은 비율이 아니라 precision 값으로 고른다 (< 0.5, 0.5~0.7, ≥ 0.7)
  // The sentence depends on the precision itself, not on the share (< 0.5, 0.5–0.7, ≥ 0.7)
  const k = r.prec < 0.5 ? 0 : r.prec < 0.7 ? 1 : 2;
  $("r3").textContent = tr(`threshold ${fx(S3.t, 1)}: TP ${m.TP}, FP ${m.FP}, FN ${m.FN}. "positive"라고 한 ${m.TP + m.FP}개 중 진짜 positive는 ${m.TP}개 (precision ${Math.round(r.prec * 100)}%), positive ${m.TP + m.FN}개 중 찾은 것 ${m.TP}개 (recall ${Math.round(r.rec * 100)}%)\n→ ${["accuracy는 높아 보이지만 경보의 대부분이 false alarm이다", "경보의 절반 넘게 맞지만 false alarm도 아직 많다", "precision도 괜찮다"][k]}`,
    `threshold ${fx(S3.t, 1)}: TP ${m.TP}, FP ${m.FP}, FN ${m.FN}. Of the ${m.TP + m.FP} called "positive", ${m.TP} really are (precision ${Math.round(r.prec * 100)}%); of the ${m.TP + m.FN} positives, ${m.TP} are found (recall ${Math.round(r.rec * 100)}%)\n→ ${["accuracy looks high, but most alarms are false alarms", "more than half the alarms are right, but many are still false alarms", "precision is fine too"][k]}`);
}
bindRange("i3p", "o3p", v => v + "%", v => { S3.prev = v; upd3(); });
bindRange("i3t", "o3t", v => fx(v, 1), v => { S3.t = v; upd3(); });

/* ================= 3절 둘째 그림: 1000개를 한 칸씩 (2026-12-24) =================
   Section 3, second figure: the 1000 samples, one square each (2026-12-24)
   칸 순서 = TP, FP (여기까지가 경보), FN, TN. positive가 드물면 경보 칸이 거의 주황 (false alarm)
   Square order = TP, FP (together: the alarms), FN, TN. With rare positives the alarm squares are almost all orange (false alarms) */
const wafCols = w => (w >= 600 ? 50 : 40), wafCell = w => Math.min(14, (w - 24) / wafCols(w));
const F3b = fig("cv3b", w => Math.round(40 + Math.ceil(1000 / wafCols(w)) * wafCell(w) + (w >= 600 ? 40 : 58)), (ctx, w, h, c) => {
  const { m } = m3(), cols = wafCols(w), cell = wafCell(w), x0 = 12, y0 = 36, a = m.TP + m.FP;
  const seq = [].concat(Array(m.TP).fill(0), Array(m.FP).fill(1), Array(m.FN).fill(2), Array(m.TN).fill(3)), colr = [c.ok, c.miss, c.fa, c.sig];
  panelTitle(ctx, c, tr(`1000개를 한 칸씩: 경보 ${a}개 = 초록 ${m.TP} (진짜 positive) + 주황 ${m.FP} (false alarm)`, `1000 samples, one square each: ${a} alarms = ${m.TP} green (real positives) + ${m.FP} orange (false alarms)`), x0, 18);
  seq.forEach((k, i) => {
    const x = x0 + (i % cols) * cell, y = y0 + Math.floor(i / cols) * cell;
    ctx.fillStyle = colr[k]; ctx.globalAlpha = k === 3 ? 0.18 : 0.9; ctx.fillRect(x, y, cell - 1.5, cell - 1.5); ctx.globalAlpha = 1;
  });
  // 경보 칸 (앞에서 a개)의 테두리 / outline of the alarm squares (the first a)
  if (a > 0) {
    const full = Math.floor(a / cols), rem = a % cols, X1 = x0 + cols * cell - 1, Xr = x0 + rem * cell - 1;
    ctx.save(); ctx.strokeStyle = c.ink; ctx.lineWidth = 2; ctx.beginPath();
    if (full === 0) ctx.rect(x0 - 1, y0 - 1, rem * cell, cell);
    else {
      ctx.moveTo(x0 - 1, y0 - 1); ctx.lineTo(X1, y0 - 1); ctx.lineTo(X1, y0 + full * cell - 1);
      if (rem) { ctx.lineTo(Xr, y0 + full * cell - 1); ctx.lineTo(Xr, y0 + (full + 1) * cell - 1); ctx.lineTo(x0 - 1, y0 + (full + 1) * cell - 1); }
      else ctx.lineTo(x0 - 1, y0 + full * cell - 1);
      ctx.closePath();
    }
    ctx.stroke(); ctx.restore();
  }
  // 범례 / legend
  const ly = y0 + Math.ceil(1000 / cols) * cell + 22, items = [[0, tr(`TP ${m.TP} 진짜를 찾음`, `TP ${m.TP} found`)], [1, tr(`FP ${m.FP} false alarm`, `FP ${m.FP} false alarm`)], [2, tr(`FN ${m.FN} 놓침`, `FN ${m.FN} missed`)], [3, tr(`TN ${m.TN} 맞게 negative`, `TN ${m.TN} true negative`)]];
  const step = w >= 600 ? (w - 24) / 4 : (w - 24) / 2;
  items.forEach(([k, s], i) => {
    const x = x0 + (i % (w >= 600 ? 4 : 2)) * step, y = ly + (w >= 600 ? 0 : Math.floor(i / 2) * 18);
    ctx.fillStyle = colr[k]; ctx.globalAlpha = k === 3 ? 0.3 : 0.9; ctx.fillRect(x, y - 10, 11, 11); ctx.globalAlpha = 1;
    txt(ctx, s, x + 16, y, { color: c.ink, size: 11.5 });
  });
});

/* ================= 5절 / Section 5 ================= */
// nn.Linear(4, 3)의 weight: 행 = neuron(출력), 열 = 입력
// The weight of nn.Linear(4, 3): rows = neurons (outputs), columns = inputs
// neuron (행)을 고르면 그 행과 입력 x의 dot product = z의 그 칸 (2026-12-24)
// Pick a neuron (row): that row's dot product with the input x = that entry of z (2026-12-24)
const S5 = { k: 1 }, M5 = (() => { const r = makeRng(5); return Array.from({ length: 3 }, () => Array.from({ length: 4 }, () => +(r.n() * 0.5).toFixed(2))); })(), X5 = [1, 0.5, -1, 2];
const z5 = k => M5[k].reduce((s, v, j) => s + v * X5[j], 0);
const F5 = fig("cv5", w => (w >= 560 ? 236 : 262), (ctx, w, h, c) => {
  const M = M5, cw = w >= 560 ? 60 : 50, ch = 32, x0 = w >= 560 ? 130 : 78, y0 = 50, k = S5.k;
  panelTitle(ctx, c, tr("nn.Linear(4, 3).weight: shape (3, 4)", "nn.Linear(4, 3).weight: shape (3, 4)"), 12, 18);
  drawMat(ctx, c, M, x0, y0, { cw, ch, col: c.sig, hl: (i) => (i === k ? c.sigwash : false) });
  ["x₁", "x₂", "x₃", "x₄"].forEach((s, j) => txt(ctx, w >= 560 ? tr(`입력 ${s}`, `input ${s}`) : s, x0 + j * cw + cw / 2, y0 - 8, { color: c.muted, size: 11, align: "center" }));
  [1, 2, 3].forEach((n, i) => txt(ctx, `neuron ${n}`, x0 - 8, y0 + i * ch + 20, { color: i === k ? c.sig : c.muted, size: 11.5, align: "right", w: i === k ? "700" : "400" }));
  // 입력 x (4 × 1) 와 출력 z (3 × 1) / input x (4 × 1) and output z (3 × 1)
  const xx = x0 + 4 * cw + 14, xw = w >= 560 ? 46 : 40, xch = 3 * ch / 4;
  drawMat(ctx, c, X5.map(v => [v]), xx, y0, { cw: xw, ch: xch, col: c.miss, dp: 1, size: 11 });
  txt(ctx, "x", xx + xw / 2, y0 - 8, { color: c.miss, size: 11.5, w: "700", align: "center" });
  const zx = xx + xw + 26;
  txt(ctx, "=", zx - 13, y0 + 1.5 * ch + 4, { color: c.ink, size: 14, align: "center" });
  drawMat(ctx, c, [0, 1, 2].map(i => [z5(i)]), zx, y0, { cw: w >= 560 ? 58 : 50, ch, col: c.ok, hl: i => (i === k ? c.okwash : false) });
  txt(ctx, "z", zx + (w >= 560 ? 29 : 25), y0 - 8, { color: c.ok, size: 11.5, w: "700", align: "center" });
  // 고른 행의 계산 / the chosen row's calculation
  const terms = M[k].map((v, j) => `(${fx(v)})(${fx(X5[j], 1)})`), ly = y0 + 3 * ch + 26;
  const s1 = `z${SUB(k + 1)} = ` + terms.slice(0, 2).join(" + ") + " +", s2 = "     " + terms.slice(2).join(" + ") + ` ${ap(z5(k), 2)}`;
  if (w >= 700) txt(ctx, s1.slice(0, -2) + " + " + s2.trim(), 12, ly, { color: c.ink, size: 12, mono: true });
  else { txt(ctx, s1, 12, ly, { color: c.ink, size: 11.5, mono: true }); txt(ctx, s2, 12, ly + 18, { color: c.ink, size: 11.5, mono: true }); }
  txt(ctx, tr(`한 행 = neuron 하나의 weight 4개 · z = W x: (3 × 4) · (4 × 1) = (3 × 1)`, `one row = one neuron's 4 weights · z = W x: (3 × 4) · (4 × 1) = (3 × 1)`), 12, h - 12, { color: c.muted, size: 11.5 });
});
function upd5() {
  paint(F5);
  const k = S5.k;
  $("r5").textContent = tr(`neuron ${k + 1} = weight의 ${k + 1}번째 행 (${M5[k].map(v => fx(v)).join(", ")})\n→ 이 행과 x의 dot product가 z의 ${k + 1}번째 칸 ${fx(z5(k), 2)}. 행이 3개라 neuron 3개, 열이 4개라 입력 4개`,
    `neuron ${k + 1} = row ${k + 1} of the weight (${M5[k].map(v => fx(v)).join(", ")})\n→ its dot product with x is entry ${k + 1} of z, ${fx(z5(k), 2)}. 3 rows = 3 neurons, 4 columns = 4 inputs`);
}
bindSeg("g5n", v => { S5.k = +v; upd5(); });

/* ================= 6절 / Section 6 ================= */
// 같은 값으로 초기화하면 hidden neuron이 모두 똑같이 움직인다 (대칭)
// Initialising every weight to the same value makes all hidden neurons move in lockstep (symmetry)
const D6 = makeData("xor", 120, makeRng(21), 0.08);
const S6 = { nets: null, ep: 0, timer: 0 };
function reset6() {
  stopRun(S6);
  const a = new TinyNet([2, 4, 1], { hidden: "tanh", seed: 3, opt: { name: "sgd", lr: 1 } }), b = new TinyNet([2, 4, 1], { hidden: "tanh", seed: 3, opt: { name: "sgd", lr: 1 } });
  a.W = a.W.map(W => W.map(r => r.map(() => 0.5)));
  S6.nets = [a, b]; S6.ep = 0; S6.path = [[a.W[0].map(r => r[0])], [b.W[0].map(r => r[0])]]; upd6();
}
const F6a = fig("cv6a", w => (stacked(w, 240, 2, 24) ? 600 : 310), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 24, 240), R = [-1.4, 1.4];
  S6.nets.forEach((net, k) => {
    const p = P[k], side = Math.min(p.w - 30, p.h - 50), B = { l: p.x + 24, t: p.y + 30, w: side, h: side };
    drawField(ctx, c, B, R, R, (x, y) => net.probs([x, y]), { alpha: 0.4 });
    const A = axes(ctx, c, B, R, R, { xt: [], yt: [], grid: false });
    clipBox(ctx, B);
    net.W[0].forEach((r_, j) => { const [a, b] = r_, cc = net.b[0][j], n2 = a * a + b * b; if (n2 < 1e-9) return; const fx0 = -cc * a / n2, fy0 = -cc * b / n2, L = 10; line(ctx, [[A.X(fx0 + b * L), A.Y(fy0 - a * L)], [A.X(fx0 - b * L), A.Y(fy0 + a * L)]], c.ink, 1.3, [5, 4]); });
    drawPoints(ctx, c, A, D6.X, D6.Y, { r: 2.8 });
    ctx.restore();
    panelTitle(ctx, c, k ? tr("무작위로 초기화", "random init") : tr("모두 0.5로 초기화", "every weight = 0.5"), B.l, p.y + 16);
    txtBg(ctx, c, tr(`accuracy ${Math.round(net.accuracy(D6.X, D6.Y) * 100)}%`, `accuracy ${Math.round(net.accuracy(D6.X, D6.Y) * 100)}%`), B.l + 6, B.t + B.h - 8, { color: c.ink, size: 12, w: "700" });
  });
});
function upd6() {
  paint(F6a); paint(F6c);
  const W = S6.nets[0].W[0], same = W.every(r => Math.abs(r[0] - W[0][0]) < 1e-9 && Math.abs(r[1] - W[0][1]) < 1e-9);
  $("r6").textContent = tr(`epoch ${S6.ep}. 왼쪽 hidden neuron 4개의 weight: ${W.map(r => "(" + r.map(v => fx(v, 2)).join(", ") + ")").join(" ")}\n→ ${same ? "4개가 끝까지 똑같다: 점선 4개가 한 줄로 겹친다. neuron이 4개여도 1개와 같다" : "다르다"}`,
    `epoch ${S6.ep}. Left, the 4 hidden neurons' weights: ${W.map(r => "(" + r.map(v => fx(v, 2)).join(", ") + ")").join(" ")}\n→ ${same ? "all 4 stay identical: the 4 dashed lines lie on top of each other. Four neurons act as one" : "they differ"}`);
  $("b6run").textContent = S6.timer ? tr("멈춤", "Pause") : tr("둘 다 학습", "Train both");
}
$("b6run").addEventListener("click", () => {
  if (S6.timer) { stopRun(S6); upd6(); return; }
  if (S6.ep >= 1000) reset6();
  runSteps(S6, 100, () => { for (let i = 0; i < 10; i++) S6.nets.forEach(n => n.step(D6.X, D6.Y)); S6.ep += 10; S6.nets.forEach((n, k) => S6.path[k].push(n.W[0].map(r => r[0]))); upd6(); if (S6.ep >= 1000) return false; }, 40, upd6); upd6();
});
$("b6reset").addEventListener("click", reset6);
// 깊은 tanh network(layer 10개, 너비 64)에서 초기화 standard deviation에 따른 layer별 activation distribution
// Activation distribution per layer in a deep tanh network (10 layers, width 64) for each initial SD
const S6b = { sd: 0.125 };
function acts6(sd, act = Math.tanh, width = 64, depth = 10, n = 200, seed = 31) {
  const r = makeRng(seed); let H = Array.from({ length: n }, () => Array.from({ length: width }, () => r.n())); const out = [];
  for (let l = 0; l < depth; l++) {
    const W = Array.from({ length: width }, () => Array.from({ length: width }, () => r.n() * sd));
    H = H.map(x => W.map(row => { let s = 0; for (let i = 0; i < width; i++) s += row[i] * x[i]; return act(s); }));
    out.push(H.flat());
  }
  return out;
}
// ±0.9 바깥에 있는 값의 몫 (tanh saturation) / share of values outside ±0.9 (tanh saturation)
const sat6 = a => a.filter(v => Math.abs(v) > 0.9).length / a.length;
const F6b = fig("cv6b", w => (w >= 640 ? 200 : 400), (ctx, w, h, c) => {
  const A6 = acts6(S6b.sd), show = [0, 2, 4, 6, 9], cols = w >= 640 ? 5 : 3, gap = 12, cw = (w - (cols - 1) * gap - 10) / cols, chh = 190;
  show.forEach((l, i) => {
    const px = 5 + (i % cols) * (cw + gap), py = Math.floor(i / cols) * chh, B = { l: px + 6, t: py + 30, w: cw - 12, h: chh - 70 }, hgm = hist(A6[l], -1, 1, 30), top = Math.max(...hgm);
    const A = axes(ctx, c, B, [-1, 1], [0, top * 1.05], { xt: [-1, 0, 1], yt: [], grid: false });
    hgm.forEach((v, k) => { const x = A.X(-1 + k * 2 / 30); ctx.fillStyle = c.sig; ctx.globalAlpha = 0.75; ctx.fillRect(x, A.Y(v), B.w / 30 - 1, B.t + B.h - A.Y(v)); ctx.globalAlpha = 1; });
    panelTitle(ctx, c, tr(`layer ${l + 1}`, `layer ${l + 1}`), B.l, py + 16);
    txt(ctx, `SD ${fx(sdOf(A6[l]), 3)}`, B.l + B.w, py + 16, { color: c.muted, size: 10.5, mono: true, align: "right" });
  });
});
function upd6b() {
  paint(F6b);
  const A6 = acts6(S6b.sd), s = sdOf(A6[9]);
  // 문장은 layer 10의 standard deviation으로 고른다 (< 0.05 사라짐, > 0.85 saturation)
  // The sentence follows the layer-10 SD (< 0.05 vanished, > 0.85 saturated)
  $("r6b").textContent = tr(`weight standard deviation ${fx(S6b.sd, 3)}: layer 10 activation 값의 standard deviation ≈ ${fx(s, 3)}, ±0.9 바깥 ${Math.round(sat6(A6[9]) * 100)}%\n→ ${s < 0.05 ? "너무 작다: layer를 지날수록 0으로 몰린다 (신호가 사라진다)" : s > 0.85 ? "너무 크다: 대부분 −1, 1로 붙는다 (tanh saturation, gradient ≈ 0)" : "알맞은 편: 0으로 사라지지도, 모두 ±1에 붙지도 않는다"}`,
    `weight SD ${fx(S6b.sd, 3)}: activation SD at layer 10 ≈ ${fx(s, 3)}, ${Math.round(sat6(A6[9]) * 100)}% outside ±0.9\n→ ${s < 0.05 ? "too small: values collapse towards 0 layer after layer (the signal vanishes)" : s > 0.85 ? "too large: most values stick to −1 and 1 (tanh saturates, slope ≈ 0)" : "about right: the values neither vanish to 0 nor all stick to ±1"}`);
}
bindRange("i6s", "o6s", v => fx(v, 3), v => { S6b.sd = v; upd6b(); });

/* ================= 7절 / Section 7 ================= */
// layer 20개를 지나는 동안 activation standard deviation: 초기화 × activation 네 가지 (너비 64, 지금 browser에서 계산)
// Activation SD over 20 layers: four initialization × activation pairs (width 64, computed live in the browser)
const CONF7 = [["tanh + Xavier", Math.tanh, Math.sqrt(2 / 128)], ["ReLU + Xavier", v => (v > 0 ? v : 0), Math.sqrt(2 / 128)], ["ReLU + Kaiming", v => (v > 0 ? v : 0), Math.sqrt(2 / 64)], [tr("tanh + standard deviation 1", "tanh + SD 1"), Math.tanh, 1]];
let SD7 = null;
function comp7() { SD7 = CONF7.map(([, f, sd]) => acts6(sd, f, 64, 20, 150, 41).map(sdOf)); }
const F7 = fig("cv7", 300, (ctx, w, h, c) => {
  const B = { l: 52, t: 30, w: w - 66, h: h - 74 }, cols = [c.sig, c.fa, c.ok, c.miss];
  const A = axes(ctx, c, B, [1, 20], [-4, 0.5], { xt: [1, 5, 10, 15, 20], yt: [[-4, "10⁻⁴"], [-3, "0.001"], [-2, "0.01"], [-1, "0.1"], [0, "1"]], xlabel: tr("layer", "layer") });
  panelTitle(ctx, c, tr("layer를 지나는 동안 activation의 standard deviation (log)", "Activation SD layer by layer (log)"), B.l, 16);
  SD7.forEach((s, k) => { line(ctx, s.map((v, l) => [A.X(l + 1), A.Y(clamp(Math.log10(v), -4.5, 1))]), cols[k], 2.4); txtBg(ctx, c, CONF7[k][0], A.X(20) - 4, A.Y(clamp(Math.log10(s[19]), -4, 0.4)) + (k === 3 ? -8 : k === 2 ? 14 : -8), { color: cols[k], size: 11.5, w: "700", align: "right" }); });
});

/* ================= 8절 / Section 8 ================= */
// 학습하는 동안 layer마다 weight가 얼마나 바뀌나 (처음 weight 대비). layer 1을 freeze하면 그 선이 0에 머문다
// How much each layer's weights change during training (relative to the start). Freeze layer 1 and its line stays at 0
const D8 = makeData("moons", 200, makeRng(41), 0.12);
const S8 = { freeze: false, net: null, W0: null, hist: [[], [], []], loss: [], ep: 0, timer: 0 };
const fro = (A, B) => Math.sqrt(A.reduce((s, r, i) => s + r.reduce((t, v, j) => t + (v - B[i][j]) ** 2, 0), 0));
const norm = A => Math.sqrt(A.reduce((s, r) => s + r.reduce((t, v) => t + v * v, 0), 0));
function reset8() { stopRun(S8); S8.net = new TinyNet([2, 16, 16, 1], { hidden: "tanh", seed: 2, opt: { name: "adam", lr: 0.01 } }); S8.W0 = S8.net.W.map(W => W.map(r => r.slice())); S8.hist = [[0], [0], [0]]; S8.loss = [S8.net.loss(D8.X, D8.Y)]; S8.ep = 0; upd8(); }
const F8 = fig("cv8", w => (stacked(w, 260, 2, 28) ? 560 : 290), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 28, 260), cols = [c.sig, c.ok, c.miss];
  {
    // 오른쪽에 선 이름 자리를 남긴다 / leave room on the right for the line names
    const p = P[0], B = { l: p.x + 44, t: p.y + 30, w: p.w - 100, h: p.h - 76 }, top = Math.max(0.5, ...S8.hist.flat()) * 1.1;
    const A = axes(ctx, c, B, [0, 100], [0, top], { xt: [0, 25, 50, 75, 100], yt: ticksR(0, top, 4), xlabel: "epoch" });
    panelTitle(ctx, c, tr("‖W − W₀‖ / ‖W₀‖: 처음보다 얼마나 바뀌었나", "‖W − W₀‖ / ‖W₀‖: change from the start") + (S8.freeze ? tr(" · layer 1 freeze", " · layer 1 frozen") : ""), B.l, p.y + 14);
    S8.hist.forEach((H, k) => { line(ctx, H.map((v, i) => [A.X(i), A.Y(v)]), cols[k], 2.2); txtBg(ctx, c, tr(`layer ${k + 1}`, `layer ${k + 1}`), A.X(Math.max(1, H.length - 1)) + 4, Math.min(A.Y(H[H.length - 1]) + 4, B.t + B.h - 8), { color: cols[k], size: 11.5, w: "700" }); });
  }
  {
    const p = P[1], B = { l: p.x + 44, t: p.y + 30, w: p.w - 56, h: p.h - 76 };
    const A = axes(ctx, c, B, [0, 100], [0, 0.75], { xt: [0, 25, 50, 75, 100], yt: [0, 0.25, 0.5, 0.75], xlabel: "epoch" });
    panelTitle(ctx, c, tr("학습 loss", "Training loss"), B.l, p.y + 14);
    line(ctx, S8.loss.map((v, i) => [A.X(i), A.Y(v)]), c.fa, 2.2);
  }
});
function upd8() {
  paint(F8);
  const L = S8.loss[S8.loss.length - 1];
  $("r8").textContent = tr(`epoch ${S8.ep}: loss ${fx(L, 3)}, accuracy ${Math.round(S8.net.accuracy(D8.X, D8.Y) * 100)}%   layer 1 ${S8.freeze ? "freeze (requires_grad = False)" : "학습"}\nlayer마다 바뀐 비율: ${S8.hist.map((H, k) => `layer ${k + 1} ${fx(H[H.length - 1], 2)}`).join(", ")}`,
    `epoch ${S8.ep}: loss ${fx(L, 3)}, accuracy ${Math.round(S8.net.accuracy(D8.X, D8.Y) * 100)}%   layer 1 ${S8.freeze ? "frozen (requires_grad = False)" : "trainable"}\nrelative change per layer: ${S8.hist.map((H, k) => `layer ${k + 1} ${fx(H[H.length - 1], 2)}`).join(", ")}`);
  $("b8run").textContent = S8.timer ? tr("멈춤", "Pause") : tr("학습", "Train");
}
$("b8run").addEventListener("click", () => {
  if (S8.timer) { stopRun(S8); upd8(); return; }
  runSteps(S8, 50, () => {
    for (let r = 0; r < 2; r++) {
      const keep = S8.freeze ? { W: S8.net.W[0].map(x => x.slice()), b: S8.net.b[0].slice() } : null;
      const L = S8.net.epoch(D8.X, D8.Y, 20);
      if (keep) { S8.net.W[0] = keep.W; S8.net.b[0] = keep.b; }
      S8.ep++; S8.loss.push(L); S8.net.W.forEach((W, k) => S8.hist[k].push(fro(W, S8.W0[k]) / norm(S8.W0[k])));
    }
    upd8(); if (S8.ep >= 100) return false;
  }, 40, upd8); upd8();
});
$("b8reset").addEventListener("click", reset8);
bindSeg("g8f", v => { S8.freeze = v === "on"; reset8(); });

/* ================= 9절 / Section 9 ================= */
// 프로젝트 1: 덧셈기. a + b를 배운 2-16-1 network (−10~10에서 학습)
// Project 1: an adding machine. A 2-16-1 network that learned a + b (trained on −10 to 10)
const S9 = { net: null, a: 3, b: 4 };
(function () {
  const r = makeRng(9), X = [], Y = [];
  for (let i = 0; i < 400; i++) { const a = Math.round(r.u() * 20 - 10), b = Math.round(r.u() * 20 - 10); X.push([a / 10, b / 10]); Y.push([(a + b) / 20]); }
  const net = new TinyNet([2, 16, 1], { hidden: "relu", out: "linear", loss: "mse", seed: 4, init: "kaiming", opt: { name: "adam", lr: 0.01 } });
  for (let e = 0; e < 150; e++) net.epoch(X, Y, 32);
  S9.net = net;
})();
const add9 = (a, b) => S9.net.predict([a / 10, b / 10])[0] * 20;
const F9 = fig("cv9", 260, (ctx, w, h, c) => {
  const B = { l: 48, t: 30, w: w - 62, h: h - 74 };
  const A = axes(ctx, c, B, [-40, 40], [-45, 45], { xt: [-40, -20, -10, 0, 10, 20, 40], yt: [-40, -20, 0, 20, 40], xlabel: tr("정답 a + b (선: b = a일 때, 점: 고른 a, b)", "true a + b (line: b = a; dot: the chosen a, b)") });
  panelTitle(ctx, c, tr("network의 답 vs 정답 (학습 범위 = 가운데 −20~20)", "Network's answer vs truth (training range = the middle, −20 to 20)"), B.l, 16);
  ctx.fillStyle = c.okwash; ctx.fillRect(A.X(-20), B.t, A.X(20) - A.X(-20), B.h);
  line(ctx, [[A.X(-40), A.Y(-40)], [A.X(40), A.Y(40)]], c.muted, 1.4, [5, 4]);
  line(ctx, Array.from({ length: 81 }, (_, i) => { const s = -40 + i; return [A.X(s), A.Y(clamp(add9(s / 2, s / 2), -45, 45))]; }), c.miss, 2.4);
  const s = S9.a + S9.b; dot(ctx, A.X(clamp(s, -40, 40)), A.Y(clamp(add9(S9.a, S9.b), -45, 45)), 6, c.sig, c.bg);
});
function upd9() {
  paint(F9);
  const p = add9(S9.a, S9.b), inr = Math.abs(S9.a) <= 10 && Math.abs(S9.b) <= 10;
  $("r9").textContent = tr(`${S9.a} + ${S9.b} = ${S9.a + S9.b},  network의 답 ${fx(p, 2)}  (오차 ${fx(p - S9.a - S9.b, 2)})\n→ ${inr ? "학습한 범위 안: 잘 맞힌다" : "학습한 범위 밖인데도 거의 맞는다: 덧셈은 직선이고 ReLU network도 직선 조각이라 그대로 이어진다"}`,
    `${S9.a} + ${S9.b} = ${S9.a + S9.b},  network says ${fx(p, 2)}  (error ${fx(p - S9.a - S9.b, 2)})\n→ ${inr ? "inside the training range: accurate" : "outside the training range yet still close: addition is a straight line and a ReLU network is made of straight pieces, so it carries on"}`);
}
bindRange("i9a", "o9a", v => String(v), v => { S9.a = v; upd9(); });
bindRange("i9b", "o9b", v => String(v), v => { S9.b = v; upd9(); });

/* ================= 1절 첫 그림: sample 20개를 네 칸에 하나씩 넣기 (2026-12-24) =================
   Section 1, first figure: drop 20 samples into the four cells one by one (2026-12-24)
   정답 positive 10개 (점수 평균 +1), negative 10개 (평균 −1), standard deviation 1. 점수 > threshold → model은 "positive"
   10 real positives (mean score +1) and 10 negatives (mean −1), SD 1. Score > threshold → the model says "positive" */
const SMP1 = (() => { const r = makeRng(85), ord = shuffled(20, makeRng(92)); return ord.map(i => { const y = i < 10 ? 1 : 0; return { y, s: (y ? 1 : -1) + r.n() }; }); })();
const S1s = { t: 0, k: 0, f: 0, on: false, raf: 0 };
// 칸 번호: 0 TP, 1 FN, 2 FP, 3 TN (drawCM과 같은 자리: 열 = model, 행 = 정답)
// Cell number: 0 TP, 1 FN, 2 FP, 3 TN (same places as drawCM: column = model, row = truth)
const cell1 = q => (q.y ? (q.s > S1s.t ? 0 : 1) : (q.s > S1s.t ? 2 : 3));
const CELLNM = () => [tr("TP (맞게 찾음)", "TP (found)"), tr("FN (놓침)", "FN (missed)"), tr("FP (false alarm)", "FP (false alarm)"), tr("TN (맞게 negative)", "TN (true negative)")];
function lay1s(w) {
  // 위치 계산: 두 줄 (정답 positive / negative)에 점수대로, 겹치면 위로 쌓는다
  // Layout: two lanes (real positive / negative) placed by score, stacking when tokens overlap
  const wide = w >= 640, L = { l: 96, t: 40, w: wide ? w - 96 - 330 : w - 96 - 16, r: 7 };
  const X = v => L.l + (clamp(v, -3.4, 3.4) + 3.5) / 7 * L.w, lane = [L.t + 76, L.t + 104];
  const lv = [[], []], pos = SMP1.map(() => null);
  SMP1.map((q, i) => [q, i]).sort((a, b) => a[0].s - b[0].s).forEach(([q, i]) => {
    const g = q.y ? 0 : 1, x = X(q.s); let k = 0;
    while (lv[g].some(([xx, kk]) => kk === k && Math.abs(xx - x) < 2 * L.r + 2)) k++;
    lv[g].push([x, k]); pos[i] = [x, g === 0 ? lane[0] - k * (2 * L.r + 2) : lane[1] + k * (2 * L.r + 2)];
  });
  const cs = { w: 100, h: 78 }, M = wide ? { x: L.l + L.w + 120, y: 62 } : { x: 108, y: L.t + 226 };
  return { wide, L, X, lane, pos, cs, M };
}
function slot1s(G, cellNo, j) {
  // 칸 안의 j번째 자리 (5 × 2) / the j-th slot inside a cell (5 × 2)
  const cx = G.M.x + (cellNo % 2) * G.cs.w, cy = G.M.y + Math.floor(cellNo / 2) * G.cs.h;
  return [cx + 14 + (j % 5) * 18, cy + 30 + Math.floor(j / 5) * 18];
}
function token1s(ctx, c, q, x, y, r, ring) {
  if (q.y) { ctx.fillStyle = c.miss; ctx.fillRect(x - r * 0.9, y - r * 0.9, r * 1.8, r * 1.8); }
  else dot(ctx, x, y, r, c.sig);
  if (ring) { ctx.save(); ctx.strokeStyle = c.ink; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y, r + 4, 0, 2 * Math.PI); ctx.stroke(); ctx.restore(); }
}
const F1s = fig("cv1s", w => (w >= 640 ? 250 : 440), (ctx, w, h, c) => {
  const G = lay1s(w), { L, X, lane } = G, cnt = [0, 0, 0, 0];
  panelTitle(ctx, c, tr("sample 20개: 주황 사각형 = 정답 positive, 파랑 원 = 정답 negative", "20 samples: orange square = real positive, blue circle = real negative"), 12, 18);
  // model이 "positive"라고 하는 쪽 (threshold 오른쪽) / the side the model calls "positive" (right of the threshold)
  ctx.fillStyle = c.okwash; ctx.fillRect(X(S1s.t), L.t + 4, L.l + L.w - X(S1s.t), 158);
  txt(ctx, tr("정답 positive", "real positive"), L.l - 10, lane[0] + 4, { color: c.miss, size: 11.5, w: "600", align: "right" });
  txt(ctx, tr("정답 negative", "real negative"), L.l - 10, lane[1] + 4, { color: c.sig, size: 11.5, w: "600", align: "right" });
  line(ctx, [[L.l, L.t + 162], [L.l + L.w, L.t + 162]], c.muted, 1);
  [-3, -2, -1, 0, 1, 2, 3].forEach(v => { line(ctx, [[X(v), L.t + 162], [X(v), L.t + 166]], c.muted, 1); txt(ctx, fx(v, 0), X(v), L.t + 178, { color: c.muted, size: 10.5, mono: true, align: "center" }); });
  txt(ctx, tr("model의 점수", "the model's score"), L.l + L.w / 2, L.t + 194, { color: c.muted, size: 11, align: "center" });
  // threshold 글자는 band 위에 두어 쌓인 점과 겹치지 않게 / the threshold label sits above the band so it never meets the stacked tokens
  line(ctx, [[X(S1s.t), L.t - 12], [X(S1s.t), L.t + 166]], c.ink, 2);
  txtBg(ctx, c, tr(`threshold ${fx(S1s.t, 1)} → 오른쪽 = "positive"`, `threshold ${fx(S1s.t, 1)} → right = "positive"`), clamp(X(S1s.t) + 5, L.l, L.l + L.w - 150), L.t - 2, { color: c.ink, size: 11, w: "700" });
  // 네 칸 / the four cells
  const { M, cs } = G, cols = [c.ok, c.fa, c.miss, c.sig];
  txt(ctx, tr("model: positive", "model: positive"), M.x + cs.w / 2, M.y - 8, { color: c.muted, size: 11, align: "center" });
  txt(ctx, tr("model: negative", "model: negative"), M.x + cs.w * 1.5, M.y - 8, { color: c.muted, size: 11, align: "center" });
  txt(ctx, tr("정답 positive", "real positive"), M.x - 8, M.y + cs.h / 2 + 4, { color: c.muted, size: 11, align: "right" });
  txt(ctx, tr("정답 negative", "real negative"), M.x - 8, M.y + cs.h * 1.5 + 4, { color: c.muted, size: 11, align: "right" });
  const sorted = SMP1.map((q, i) => i < S1s.k);
  SMP1.forEach((q, i) => { if (sorted[i]) cnt[cell1(q)]++; });
  [0, 1, 2, 3].forEach(k => {
    const x = M.x + (k % 2) * cs.w, y = M.y + Math.floor(k / 2) * cs.h;
    ctx.fillStyle = cols[k]; ctx.globalAlpha = 0.14; ctx.fillRect(x + 2, y + 2, cs.w - 4, cs.h - 4); ctx.globalAlpha = 1;
    ctx.strokeStyle = cols[k]; ctx.lineWidth = 1.6; ctx.strokeRect(x + 2, y + 2, cs.w - 4, cs.h - 4);
    txt(ctx, `${["TP", "FN", "FP", "TN"][k]} ${cnt[k]}`, x + 10, y + 18, { color: cols[k], size: 12, w: "700" });
  });
  // 점: 아직 줄 위, 옮겨지는 중, 칸 안 / tokens: still on the lane, moving, or in a cell
  const fill = [0, 0, 0, 0];
  SMP1.forEach((q, i) => {
    const [lx, ly] = G.pos[i];
    if (i < S1s.k) { const k = cell1(q), [sx, sy] = slot1s(G, k, fill[k]++); token1s(ctx, c, q, sx, sy, 6.5, false); }
    else if (i === S1s.k && S1s.on) {
      const k = cell1(q), [sx, sy] = slot1s(G, k, fill[k]), e = 0.5 - 0.5 * Math.cos(Math.PI * S1s.f);
      token1s(ctx, c, q, lx + (sx - lx) * e, ly + (sy - ly) * e, 7, true);
    } else token1s(ctx, c, q, lx, ly, L.r, false);
  });
});
function upd1s() {
  paint(F1s);
  const k = S1s.k, nm = CELLNM();
  if (!k) { $("r1s").textContent = tr(`정답 positive 10개, 정답 negative 10개. threshold ${fx(S1s.t, 1)}보다 점수가 크면 model은 "positive"라고 한다.\n→ 하나씩 넣기를 누르면 sample이 정답(행)과 model의 답(열)에 맞는 칸으로 간다.`, `10 real positives and 10 real negatives. Scores above threshold ${fx(S1s.t, 1)} are called "positive".\n→ Press "one by one": each sample goes to the cell of its truth (row) and the model's answer (column).`); }
  else {
    const q = SMP1[k - 1], cnt = [0, 0, 0, 0]; SMP1.slice(0, k).forEach(v => cnt[cell1(v)]++);
    $("r1s").textContent = tr(`sample ${k}: 정답 ${q.y ? "positive" : "negative"}, 점수 ${fx(q.s, 2)} ${q.s > S1s.t ? ">" : "≤"} threshold ${fx(S1s.t, 1)} → model: ${q.s > S1s.t ? "positive" : "negative"} → ${nm[cell1(q)]}\n지금까지 ${k}개: TP ${cnt[0]}, FN ${cnt[1]}, FP ${cnt[2]}, TN ${cnt[3]}`,
      `sample ${k}: real ${q.y ? "positive" : "negative"}, score ${fx(q.s, 2)} ${q.s > S1s.t ? ">" : "≤"} threshold ${fx(S1s.t, 1)} → model: ${q.s > S1s.t ? "positive" : "negative"} → ${nm[cell1(q)]}\nso far ${k}: TP ${cnt[0]}, FN ${cnt[1]}, FP ${cnt[2]}, TN ${cnt[3]}`);
  }
  $("b1s").textContent = S1s.on ? tr("멈춤", "Pause") : tr("하나씩 넣기", "One by one");
}
function stop1s() { S1s.on = false; cancelAnimationFrame(S1s.raf); }
$("b1s").addEventListener("click", () => {
  if (S1s.on) { stop1s(); upd1s(); return; }
  if (S1s.k >= 20) S1s.k = 0;
  if (reduceMotion) { S1s.k = 20; upd1s(); return; }
  S1s.on = true; S1s.f = 0; let t0 = performance.now();
  const tick = now => {
    if (!S1s.on) return;
    S1s.f = Math.min(1, (now - t0) / 450);
    if (S1s.f >= 1) { S1s.k++; S1s.f = 0; t0 = now; if (S1s.k >= 20) { S1s.on = false; upd1s(); return; } upd1s(); }
    paint(F1s); S1s.raf = requestAnimationFrame(tick);
  };
  S1s.raf = requestAnimationFrame(tick); upd1s();
});
$("b1sall").addEventListener("click", () => { stop1s(); S1s.k = 20; upd1s(); });
$("b1sreset").addEventListener("click", () => { stop1s(); S1s.k = 0; upd1s(); });
bindRange("i1s", "o1s", v => fx(v, 1), v => { S1s.t = v; upd1s(); });

/* ================= 2절 그림: precision은 열, recall은 행 (2026-12-24) =================
   Section 2 figure: precision reads a column, recall reads a row (2026-12-24)
   1절의 1000개 (NEG, POS). threshold −1, 0, 1 = 2절 표의 세 줄 / the 1000 samples of section 1; thresholds −1, 0, 1 = the three table rows */
const S2b = { t: 0 };
const F2b = fig("cv2b", w => (w >= 680 ? 300 : 560), (ctx, w, h, c) => {
  const wide = w >= 680, m = cm(S2b.t), r = metrics(m), cs = 84, cx = 116, cy = 66;
  panelTitle(ctx, c, tr(`threshold ${fx(S2b.t, 0)}: precision은 보라 열에서, recall은 파랑 행에서 센다`, `threshold ${fx(S2b.t, 0)}: precision is counted in the violet column, recall in the blue row`), 12, 18);
  drawCM(ctx, c, m, cx, cy, cs, 15);
  ctx.save(); ctx.strokeStyle = c.vio; ctx.lineWidth = 3; ctx.strokeRect(cx - 1, cy - 1, cs + 2, 2 * cs + 2); ctx.restore();
  ctx.save(); ctx.strokeStyle = c.sig; ctx.lineWidth = 2.4; ctx.setLineDash([7, 4]); ctx.strokeRect(cx - 6, cy - 5, 2 * cs + 12, cs + 10); ctx.restore();
  const ly = cy + 2 * cs + 24;
  txt(ctx, `precision = TP / (TP + FP) = ${m.TP} / ${m.TP + m.FP} ${ap(r.prec)}`, 12, ly, { color: c.vio, size: 11.5, w: "700", mono: true });
  txt(ctx, `recall = TP / (TP + FN) = ${m.TP} / ${m.TP + m.FN} ${ap(r.rec)}`, 12, ly + 18, { color: c.sig, size: 11.5, w: "700", mono: true });
  // 오른쪽 (또는 아래): 막대 넷 / right (or below): four bars
  const bx = wide ? 400 : 12, by = wide ? 30 : ly + 50, B = { l: bx + 36, t: by + 18, w: (wide ? w - bx : w - 12) - 50, h: wide ? h - by - 70 : h - by - 70 };
  const A = axes(ctx, c, B, [0, 4], [0, 1.05], { xt: [], yt: [[0, "0"], [0.5, "0.5"], [1, "1"]] });
  txt(ctx, tr("숫자 하나로 요약 · 점선 = P, R 중 작은 쪽", "One-number summaries · dashed = the smaller of P, R"), B.l, by + 6, { color: c.ink, size: 12.5, w: "600" });
  const mean = (r.prec + r.rec) / 2, bars = [["precision", r.prec, c.vio], ["recall", r.rec, c.sig], [tr("그냥 평균", "plain average"), mean, c.line], ["F1", r.f1, c.ok]];
  bars.forEach(([nm, v, col], i) => {
    const x = A.X(i + 0.5), bw = B.w / 4 * 0.5, y = A.Y(v);
    ctx.fillStyle = col; ctx.globalAlpha = 0.85; ctx.fillRect(x - bw / 2, y, bw, B.t + B.h - y); ctx.globalAlpha = 1;
    txt(ctx, fx(v, 2), x, y - 5, { color: c.ink, size: 11.5, w: "700", align: "center", mono: true });
    txt(ctx, nm, x, B.t + B.h + 15, { color: c.ink, size: 11, align: "center" });
  });
  line(ctx, [[A.X(0.1), A.Y(Math.min(r.prec, r.rec))], [A.X(3.9), A.Y(Math.min(r.prec, r.rec))]], c.muted, 1.2, [4, 3]);
});
function upd2b() {
  paint(F2b);
  const m = cm(S2b.t), r = metrics(m), mean = (r.prec + r.rec) / 2;
  $("r2b").textContent = tr(`threshold ${fx(S2b.t, 0)}: precision ${ap(r.prec)}, recall ${ap(r.rec)}, F1 ${ap(r.f1)} (그냥 평균이면 ${fx(mean, 3)})\n→ ${Math.abs(r.prec - r.rec) < 0.05 ? "P와 R이 비슷하면 F1도 그 근처다" : "P와 R이 많이 다르면 F1은 작은 쪽으로 끌려간다"}`,
    `threshold ${fx(S2b.t, 0)}: precision ${ap(r.prec)}, recall ${ap(r.rec)}, F1 ${ap(r.f1)} (plain average ${fx(mean, 3)})\n→ ${Math.abs(r.prec - r.rec) < 0.05 ? "when P and R are close, F1 sits near them" : "when P and R differ a lot, F1 is pulled toward the smaller one"}`);
}
bindSeg("g2t", v => { S2b.t = +v; upd2b(); });

/* ================= 4절 그림: dropout이 있으면 학습 중 기록이 test보다 나빠 보인다 (2026-12-24) =================
   Section 4 figure: with dropout the running training record looks worse than test (2026-12-24)
   moons 학습 200개 / test 1000개 (noise 0.15), 2-16-16-1 ReLU, Adam 0.01, batch 20, 60 epoch
   moons with 200 training / 1000 test points (noise 0.15), 2-16-16-1 ReLU, Adam 0.01, batch 20, 60 epochs
   기록 셋: 학습 중 batch loss의 epoch 평균 (dropout 켬), epoch 끝에 eval로 잰 train loss, test loss
   Three records: the epoch mean of the batch losses during training (dropout on), and train / test loss measured in eval at the end of the epoch */
// <sim4> tools/upgrade_checks/ch09.py가 이 부분을 node로 그대로 돌려 page 숫자를 확인한다
// <sim4> tools/upgrade_checks/ch09.py runs this part as is in node to check the page numbers
function make4(p) {
  const tr4 = makeData("moons", 200, makeRng(45), 0.15), te4 = makeData("moons", 1000, makeRng(46), 0.15);
  const net = new TinyNet([2, 16, 16, 1], { hidden: "relu", seed: 2, opt: { name: "adam", lr: 0.01, drop: p } });
  const R = { net, ep: 0, run: [], evTr: [net.loss(tr4.X, tr4.Y)], te: [net.loss(te4.X, te4.Y)] };
  R.run.push(R.evTr[0]);
  R.epoch = () => {
    // 한 epoch: 섞고 batch 20개씩 step. step이 돌려주는 loss = 그 batch를 train mode (dropout 켬)로 잰 값
    // One epoch: shuffle, one step per batch of 20. The loss step returns = that batch measured in train mode (dropout on)
    const idx = shuffled(tr4.X.length, net.rng); let s = 0, nb = 0;
    for (let b = 0; b < idx.length; b += 20) { const ii = idx.slice(b, b + 20); s += net.step(ii.map(i => tr4.X[i]), ii.map(i => tr4.Y[i])); nb++; }
    R.ep++; R.run.push(s / nb); R.evTr.push(net.loss(tr4.X, tr4.Y)); R.te.push(net.loss(te4.X, te4.Y));
  };
  return R;
}
// </sim4>
const S4 = { p: 0.5, R: null, timer: 0 };
function reset4() { stopRun(S4); S4.R = make4(S4.p); upd4(); }
const F4 = fig("cv4", 290, (ctx, w, h, c) => {
  const R = S4.R, B = { l: 50, t: 34, w: w - 64, h: h - 80 };
  const A = axes(ctx, c, B, [0, 60], [0, 0.75], { xt: [0, 10, 20, 30, 40, 50, 60], yt: [0, 0.25, 0.5, 0.75], xlabel: "epoch" });
  panelTitle(ctx, c, tr(`loss (낮을수록 좋다) · dropout p = ${S4.p}`, `Loss (lower is better) · dropout p = ${S4.p}`), B.l, 18);
  const L = [[R.run, c.sig, [6, 4], tr("train: 학습 중 기록 (train mode, epoch 평균)", "train: running record (train mode, epoch mean)")], [R.evTr, c.sig, null, tr("train: eval mode로 다시 잼", "train: re-measured in eval mode")], [R.te, c.miss, null, tr("test: eval mode", "test: eval mode")]];
  L.forEach(([v, col, dash], k) => line(ctx, v.map((y, i) => [A.X(i), A.Y(Math.min(y, 0.75))]), col, k === 2 ? 2.6 : 2.2, dash));
  // 범례는 오른쪽 위 빈 곳 / legend in the empty top-right area
  L.forEach(([, col, dash, nm], k) => {
    const x = B.l + B.w - 8, y = B.t + 14 + k * 17;
    line(ctx, [[x - textW(ctx, nm, 11.5) - 36, y - 4], [x - textW(ctx, nm, 11.5) - 8, y - 4]], col, 2.2, dash);
    txtBg(ctx, c, nm, x, y, { color: col, size: 11.5, w: "600", align: "right" });
  });
});
function upd4() {
  paint(F4);
  const R = S4.R, e = R.ep, run = R.run[e], ev = R.evTr[e], te = R.te[e];
  $("r4").textContent = tr(`epoch ${e}: 학습 중 기록 train ${fx(run, 3)}, eval로 잰 train ${fx(ev, 3)}, test ${fx(te, 3)}\n→ ${!e ? "학습 버튼을 누른다" : run > te ? "학습 중 기록만 보면 test가 train보다 좋다. 같은 model을 eval로 다시 재면 train이 더 좋다" : "학습 중 기록도 test보다 좋다 (train이 더 좋은 보통의 경우)"}`,
    `epoch ${e}: running train ${fx(run, 3)}, train in eval ${fx(ev, 3)}, test ${fx(te, 3)}\n→ ${!e ? "press Train" : run > te ? "by the running record alone, test beats train. Re-measured in eval, the same model does better on train" : "the running record also beats test (the usual case: train is better)"}`);
  $("b4run").textContent = S4.timer ? tr("멈춤", "Pause") : tr("학습", "Train");
}
$("b4run").addEventListener("click", () => {
  if (S4.timer) { stopRun(S4); upd4(); return; }
  if (S4.R.ep >= 60) reset4();
  runSteps(S4, 60, () => { S4.R.epoch(); upd4(); if (S4.R.ep >= 60) return false; }, 60, upd4); upd4();
});
$("b4reset").addEventListener("click", reset4);
bindSeg("g4p", v => { S4.p = +v; reset4(); });

/* ================= 6절 셋째 그림: hidden neuron 4개의 weight가 가는 길 (2026-12-24) =================
   Section 6, third figure: the paths of the 4 hidden neurons' weights (2026-12-24)
   위 그림 (cv6a)과 같은 학습. 10 epoch마다 neuron마다 첫 weight (x₁에 곱하는 것)를 기록한다
   The same training as the figure above (cv6a). Every 10 epochs, record each neuron's first weight (the one on x₁) */
const F6c = fig("cv6c", w => (stacked(w, 240, 2, 24) ? 440 : 220), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 24, 240), cols = classColors(c);
  S6.path.forEach((H, k) => {
    const p = P[k], B = { l: p.x + 44, t: p.y + 30, w: p.w - 66, h: p.h - 74 }, all = H.flat(), lo = Math.min(...all), hi = Math.max(...all), pad = Math.max(0.2, (hi - lo) * 0.1);
    const A = axes(ctx, c, B, [0, 1000], [lo - pad, hi + pad], { xt: [0, 500, 1000], yt: ticksR(lo - pad, hi + pad, 5), xlabel: "epoch" });
    panelTitle(ctx, c, k ? tr("무작위: neuron마다 다른 길", "random: a different path per neuron") : tr("모두 0.5: 4개가 한 길", "all 0.5: the 4 share one path"), B.l, p.y + 14);
    // 굵은 선부터 그려 겹치면 색이 겹겹이 보인다 / thick lines first, so overlapping lines show as coloured layers
    [0, 1, 2, 3].forEach(j => line(ctx, H.map((v, i) => [A.X(i * 10), A.Y(v[j])]), cols[j], 6 - j * 1.4));
    [0, 1, 2, 3].forEach(j => txtBg(ctx, c, `neuron ${j + 1}`, B.l + 6 + (j % 2) * 74, B.t + 14 + Math.floor(j / 2) * 16, { color: cols[j], size: 11, w: "700" }));
  });
});

// 처음 그리기
// First paint
upd1s(); upd1(); upd2b(); upd3(); reset4(); upd5(); reset6(); upd6b(); comp7(); paint(F7); reset8(); upd9();
repaintAll();
