/* 14장 그림과 조작. 한글판(ch14-transformer-KR.html)과 영어판(ch14-transformer.html)이 같이 쓴다
   Chapter 14 figures and interactions, shared by the Korean and English pages
   GPT-2 small의 token·attention·확률, 작은 ViT 결과는 assets/data/ch14_data.js (tools/ch14_numbers.py, ch14_gpt2.py가 만든다)
   GPT-2 small tokens, attention and probabilities, and the small ViT results live in assets/data/ch14_data.js (made by tools/ch14_numbers.py and ch14_gpt2.py)
   2026-12-24: 2절 단계 그림을 행마다 계산하도록 고침, 3절 head 12개 작은 그림, 새 그림 5개 (2절 q 끌기, 2절 √d_k, 4절 원 위의 점, 5절 block 단계, 8절 다음 token 문제)
   2026-12-24: the section 2 step figure now computes each row, 12 head thumbnails in section 3, 5 new figures (drag q and √d_k in section 2, points on circles in 4, block steps in 5, next-token problems in 8) */
"use strict";

const D14 = CH14_DATA, G2 = D14.gpt2, AT = G2.att, TOK = G2.tokens.en.pieces;
const attW = (l, h) => AT.w[l - 1][h - 1].map(r => r.map(v => v / 1000));
const tokLab = s => s.replace(/^ /, "␣");
// 가장 첫 token을 많이 보는 head (attention sink)
// The head that looks at the first token the most (attention sink)
const FIRST = (() => { let best = [1, 1, -1]; for (let l = 1; l <= 12; l++) for (let h = 1; h <= 12; h++) { const W = attW(l, h), m = meanOf(W.slice(1).map(r => r[0])); if (m > best[2]) best = [l, h, m]; } return best; })();

/* ================= 1절 / Section 1 ================= */
// 단어를 누르면 그 단어가 앞의 단어들을 얼마나 보는지 (GPT-2, layer·head 선택)
// Click a word to see how much it looks at the words before it (GPT-2, chosen layer and head)
const S1 = { q: TOK.indexOf(" it"), l: AT.it_animal[0], h: AT.it_animal[1], lay: null };
const F1 = fig("cv1", w => (w >= 640 ? 250 : 360), (ctx, w, h, c) => {
  const W = attW(S1.l, S1.h), widths = TOK.map(t => textW(ctx, tokLab(t), 13, "600", true) + 14);
  let x = 16, y = 150, row = 0; const pos = [];
  TOK.forEach((t, k) => { if (x + widths[k] > w - 16) { x = 16; row++; } pos.push([x, (w >= 640 ? 150 : 120) + row * 70, widths[k]]); x += widths[k] + 8; });
  S1.lay = pos;
  const qx = pos[S1.q][0] + pos[S1.q][2] / 2, qy = pos[S1.q][1];
  // 고른 단어에서 앞 단어들로 굽은 선 (굵기 = attention)
  // Curves from the chosen word to the earlier words (thickness = attention)
  for (let k = 0; k <= S1.q; k++) {
    const a = W[S1.q][k]; if (a < 0.01) continue;
    const tx = pos[k][0] + pos[k][2] / 2, ty = pos[k][1], mid = Math.min(qy, ty) - 30 - Math.abs(qx - tx) * 0.18;
    ctx.save(); ctx.strokeStyle = c.miss; ctx.globalAlpha = 0.25 + 0.75 * a; ctx.lineWidth = 1 + 14 * a;
    ctx.beginPath(); ctx.moveTo(qx, qy - 14); ctx.quadraticCurveTo((qx + tx) / 2, mid, tx, ty - 14); ctx.stroke(); ctx.restore();
  }
  TOK.forEach((t, k) => {
    const [px, py, pw] = pos[k], a = k <= S1.q ? W[S1.q][k] : 0, sel = k === S1.q;
    ctx.fillStyle = sel ? c.sigwash : k > S1.q ? c.bg : cssRGB(mixRGB(rgb(c.bg), rgb(c.miss), Math.min(1, a) * 0.8));
    ctx.fillRect(px, py - 12, pw, 26); ctx.strokeStyle = sel ? c.sig : c.line; ctx.lineWidth = sel ? 2.4 : 1; ctx.strokeRect(px, py - 12, pw, 26);
    txt(ctx, tokLab(t), px + pw / 2, py + 6, { color: k > S1.q ? c.muted : c.ink, size: 13, mono: true, align: "center", w: "600" });
    if (k <= S1.q && a >= 0.05) txt(ctx, Math.round(a * 100) + "%", px + pw / 2, py + 30, { color: c.miss, size: 10.5, mono: true, align: "center" });
  });
  panelTitle(ctx, c, tr(`GPT-2 small, layer ${S1.l}, head ${S1.h}: 파랑 단어가 앞 단어들을 보는 비율 (단어를 누른다)`, `GPT-2 small, layer ${S1.l}, head ${S1.h}: how much the blue word looks at each earlier word (click a word)`), 16, 18);
});
function upd1() {
  paint(F1);
  const W = attW(S1.l, S1.h)[S1.q], top = W.map((a, k) => [a, k]).slice(0, S1.q + 1).sort((p, q) => q[0] - p[0]).slice(0, 3);
  $("r1").textContent = tr(`"${tokLab(TOK[S1.q])}"가 가장 많이 보는 단어: ` + top.map(([a, k]) => `"${tokLab(TOK[k])}" ${Math.round(a * 100)}%`).join(", ") + `\nGPT-2는 앞만 본다 (뒤 단어는 회색, 이유는 6절). 합은 늘 100%.`,
    `Words "${tokLab(TOK[S1.q])}" looks at most: ` + top.map(([a, k]) => `"${tokLab(TOK[k])}" ${Math.round(a * 100)}%`).join(", ") + `\nGPT-2 only looks back (later words are grey; why: section 6). The shares always add up to 100%.`);
}
F1.cv.addEventListener("click", ev => {
  const r = F1.cv.getBoundingClientRect(), px = ev.clientX - r.left, py = ev.clientY - r.top;
  (S1.lay || []).forEach(([x, y, wd], k) => { if (px >= x && px <= x + wd && py >= y - 12 && py <= y + 14) { S1.q = k; upd1(); } });
});
bindRange("i1l", "o1l", v => String(v), v => { S1.l = v; upd1(); });
bindRange("i1h", "o1h", v => String(v), v => { S1.h = v; upd1(); });

/* ================= 2절 / Section 2 ================= */
// Q Kᵀ → /√d → softmax → × V를 한 단계씩, 고른 행 (token) 하나를 따라간다 (token 3개, d = 2). 값은 Q, K, V에서 여기서 계산한다 (2026-12-24)
// Q Kᵀ → /√d → softmax → × V one step at a time, following one chosen row (token) (3 tokens, d = 2). Values are computed here from Q, K, V (2026-12-24)
const HD = D14.hand, S2 = { step: 1, row: 0 };
const S2m = matMul(HD.Q, transpose(HD.K)), SC2 = S2m.map(r => r.map(v => v / Math.SQRT2)), A2 = SC2.map(softmaxV), O2 = matMul(A2, HD.V);
// 그림 칸 배치: 폭이 모자라면 다음 줄로
// layout of the matrices: wrap to the next line when the width runs out
function lay2(w) {
  const cw = w >= 520 ? 44 : 40, ch = 26, items = [
    ["Q (3×2)", HD.Q, "sig", 1, "row"], ["Kᵀ (2×3)", transpose(HD.K), "vio", 1, "all"],
    [tr("① S = Q Kᵀ (점수)", "① S = Q Kᵀ (scores)"), S2m, "ink", 1, "row"], ["② S ÷ √2", SC2, "ink", 2, "row"],
    [tr("③ A = softmax (행마다)", "③ A = softmax (per row)"), A2, "miss", 3, "row", true], ["V (3×2)", HD.V, "ok", 4, "all"], [tr("④ O = A V (출력)", "④ O = A V (output)"), O2, "ok", 4, "row"]];
  let x = 16, y = 44; const out = [];
  items.forEach(it => {
    const W = it[1][0].length * cw + (it[5] ? 56 : 0);
    if (x + W > w - 12) { x = 16; y += 3 * ch + 48; }
    out.push({ it, x, y, W }); x += W + 26;
  });
  return { cw, ch, out, h: y + 3 * ch + 18 };
}
const F2 = fig("cv2", w => lay2(w).h, (ctx, w, h, c) => {
  const L = lay2(w), r = S2.row, st = S2.step;
  L.out.forEach(({ it: [lab, M, col, s, mode, sums], x, y }) => {
    const on = st >= s, cur = on && s === st, cc = c[col];
    ctx.globalAlpha = on ? 1 : 0.22;
    txt(ctx, lab, x, y - 10, { color: cc, size: 11.5, w: "700" });
    // 지금 단계의 행은 진한 파랑 바탕, 지난 단계는 연한 바탕
    // the current step's row on a blue wash, earlier steps lighter
    const hl = (i) => (!on ? null : mode === "all" ? (cur ? c.sigwash : null) : i === r ? (cur ? c.sigwash : c.wash) : null);
    drawMat(ctx, c, M, x, y, { cw: L.cw, ch: L.ch, col: cc, dp: M.flat().every(Number.isInteger) ? 0 : s === 3 ? 3 : 2, size: 11, hl: i => hl(i) });
    if (sums) M.forEach((row, i) => txt(ctx, "Σ " + fx(row.reduce((a, b) => a + b, 0), 3), x + M[0].length * L.cw + 6, y + i * L.ch + L.ch / 2 + 4, { color: i === r ? c.miss : c.muted, size: 10.5, mono: true }));
    ctx.globalAlpha = 1;
  });
});
function upd2() {
  paint(F2);
  const r = S2.row, n = r + 1, q = HD.Q[r], e = SC2[r].map(Math.exp), se = e.reduce((a, b) => a + b, 0), a = A2[r], o = O2[r];
  const vec = (v, d) => "(" + v.map(x => fx(x, d)).join(", ") + ")";
  const msg = {
    1: tr(`① 점수: q${SUB(n)} = (${q.join(", ")})와 key 세 개의 dot product → S의 ${n}행 = (${S2m[r].join(", ")}).\n칸 (i, j) = token i의 질문이 token j의 tag와 얼마나 맞나. (3×2)(2×3) → (3×3)`,
      `① Scores: dot products of q${SUB(n)} = (${q.join(", ")}) with the three keys → row ${n} of S = (${S2m[r].join(", ")}).\nCell (i, j) = how well token i's question matches token j's name tag. (3×2)(2×3) → (3×3)`),
    2: tr(`② √d_k = √2 ≈ 1.414로 나눈다: ${vec(S2m[r], 0)} ÷ 1.414 ≈ ${vec(SC2[r], 3)}.\n칸 수 d_k가 커도 점수 크기가 비슷하게 맞춘다 (아래 셋째 그림).`,
      `② Divide by √d_k = √2 ≈ 1.414: ${vec(S2m[r], 0)} ÷ 1.414 ≈ ${vec(SC2[r], 3)}.\nThis keeps the scores the same size however many entries d_k there are (third figure below).`),
    3: tr(`③ softmax: e를 올리면 ${vec(e, 3)}, 합 ${fx(se, 3)} → 나누면 ${vec(a, 3)}.\n행의 합 = 1 (오른쪽 Σ). 이것이 token ${n}이 token 1, 2, 3을 보는 비율이다.`,
      `③ Softmax: exponentiate → ${vec(e, 3)}, sum ${fx(se, 3)} → divide → ${vec(a, 3)}.\nThe row sums to 1 (Σ on the right). These are the shares with which token ${n} looks at tokens 1, 2, 3.`),
    4: tr(`④ 출력 o${SUB(n)} = ${a.map((x, j) => fx(x, 3) + "·(" + HD.V[j].join(", ") + ")").join(" + ")} ≈ ${vec(o, 2)}.\nvalue 세 개의 weighted average다.`,
      `④ Output o${SUB(n)} = ${a.map((x, j) => fx(x, 3) + "·(" + HD.V[j].join(", ") + ")").join(" + ")} ≈ ${vec(o, 2)}.\nA weighted average of the three values.`)
  }[S2.step];
  $("r2").textContent = msg;
}
$("b2step").addEventListener("click", () => { S2.step = S2.step >= 4 ? 1 : S2.step + 1; upd2(); });
$("b2prev").addEventListener("click", () => { S2.step = S2.step <= 1 ? 4 : S2.step - 1; upd2(); });
bindSeg("g2row", v => { S2.row = +v; upd2(); });

/* ================= 3절 / Section 3 ================= */
// head 하나의 전체 attention 표 (13×13), 미리 고른 head 셋, 같은 layer의 head 12개 작은 그림 (누르면 고름, 2026-12-24)
// The full attention table of one head (13×13), three preset heads, and thumbnails of the 12 heads of the same layer (click to pick, 2026-12-24)
const S3 = { l: AT.prev[0], h: AT.prev[1], thumbs: [] };
const thumb3 = w => (w >= 760 ? { cols: 4, ts: Math.min(70, Math.floor((w - 470 - 36) / 4)), gap: 12 } : { cols: 6, ts: Math.min(62, Math.floor((w - 32 - 50) / 6)), gap: 10 });
const F3 = fig("cv3", w => (w >= 760 ? 440 : 452 + 2 * (thumb3(w).ts + 26) + 30), (ctx, w, h, c) => {
  const W = attW(S3.l, S3.h), n = TOK.length, lw = 74, cell = Math.min(24, (w - lw - 30) / n), x0 = lw + 10, y0 = 84, bg = rgb(c.bg), mc = rgb(c.miss);
  const col = v => cssRGB(mixRGB(bg, mc, Math.min(1, v) * 0.9));
  panelTitle(ctx, c, tr(`layer ${S3.l}, head ${S3.h}: 행 = 보는 단어 (query), 열 = 보이는 단어 (key)`, `layer ${S3.l}, head ${S3.h}: row = the word looking (query), column = the word looked at (key)`), 16, 18);
  for (let i = 0; i < n; i++) {
    txt(ctx, tokLab(TOK[i]), x0 - 6, y0 + i * cell + cell / 2 + 4, { color: c.ink, size: 10.5, mono: true, align: "right" });
    ctx.save(); ctx.translate(x0 + i * cell + cell / 2 + 3, y0 - 6); ctx.rotate(-Math.PI / 3); txt(ctx, tokLab(TOK[i]), 0, 0, { color: c.ink, size: 10.5, mono: true }); ctx.restore();
    for (let j = 0; j < n; j++) {
      ctx.fillStyle = j > i ? c.wash : col(W[i][j]); ctx.fillRect(x0 + j * cell, y0 + i * cell, cell - 1, cell - 1);
    }
  }
  txt(ctx, tr("연한 회색 칸 = 미래 (mask로 가림, 6절)", "pale grey cells = the future (hidden by the mask, section 6)"), x0, y0 + n * cell + 18, { color: c.muted, size: 10.5 });
  // 같은 layer의 head 12개
  // the 12 heads of the same layer
  const T = thumb3(w), wide = w >= 760, tx0 = wide ? 470 : 16, ty0 = wide ? 70 : 452 + 30;
  txt(ctx, tr(`layer ${S3.l}의 head 12개 (누르면 그 head로)`, `The 12 heads of layer ${S3.l} (click one)`), tx0, ty0 - 14, { color: c.ink, size: 12, w: "600" });
  S3.thumbs = [];
  for (let k = 0; k < 12; k++) {
    const x = tx0 + (k % T.cols) * (T.ts + T.gap), y = ty0 + Math.floor(k / T.cols) * (T.ts + 26), Wk = attW(S3.l, k + 1), cs = T.ts / n;
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) { ctx.fillStyle = col(Wk[i][j]); ctx.fillRect(x + j * cs, y + i * cs, Math.ceil(cs), Math.ceil(cs)); }
    ctx.strokeStyle = k + 1 === S3.h ? c.sig : c.line; ctx.lineWidth = k + 1 === S3.h ? 2.4 : 1; ctx.strokeRect(x - 0.5, y - 0.5, T.ts + 1, T.ts + 1);
    txt(ctx, "head " + (k + 1), x + T.ts / 2, y + T.ts + 14, { color: k + 1 === S3.h ? c.sig : c.muted, size: 10.5, align: "center", w: k + 1 === S3.h ? "700" : "400" });
    S3.thumbs.push([x, y, T.ts, k + 1]);
  }
});
function upd3() {
  paint(F3);
  const W = attW(S3.l, S3.h), first = meanOf(W.slice(1).map(r => r[0])), prev = meanOf(W.slice(1).map((r, i) => r[i]));
  $("r3").textContent = tr(`이 head가 첫 token을 보는 평균 ${Math.round(first * 100)}%, 바로 앞 token을 보는 평균 ${Math.round(prev * 100)}%.\n전체 144개 head 평균으로는 첫 token에 ${Math.round(AT.first_mean * 100)}%를 준다: 볼 곳이 없을 때 첫 token에 attention을 "버리는" 버릇 (attention sink).`,
    `This head gives the first token ${Math.round(first * 100)}% on average and the previous token ${Math.round(prev * 100)}%.\nAveraged over all 144 heads, ${Math.round(AT.first_mean * 100)}% goes to the first token: a habit of "parking" attention there when nothing else is relevant (attention sink).`);
}
bindRange("i3l", "o3l", v => String(v), v => { S3.l = v; upd3(); });
bindRange("i3h", "o3h", v => String(v), v => { S3.h = v; upd3(); });
const preset3 = (l, h) => { S3.l = l; S3.h = h; setRange("i3l", l, 0); setRange("i3h", h, 0); upd3(); };
$("b3prev").addEventListener("click", () => preset3(AT.prev[0], AT.prev[1]));
$("b3it").addEventListener("click", () => preset3(AT.it_animal[0], AT.it_animal[1]));
$("b3first").addEventListener("click", () => preset3(FIRST[0], FIRST[1]));
F3.cv.addEventListener("click", ev => {
  const r = F3.cv.getBoundingClientRect(), px = ev.clientX - r.left, py = ev.clientY - r.top;
  S3.thumbs.forEach(([x, y, ts, hh]) => { if (px >= x && px <= x + ts && py >= y && py <= y + ts + 16) preset3(S3.l, hh); });
});

/* ================= 4절 / Section 4 ================= */
// sin 식 positional encoding: 자리(가로) × dimension(세로) 물결, 고른 자리의 vector
// Sinusoidal positional encoding: waves over position (across) × dimension (down), and the chosen position's vector
const DPE = 64, NPOS = 64, S4 = { p: 10 };
const pe = (pos, i) => (i % 2 === 0 ? Math.sin(pos / Math.pow(10000, i / DPE)) : Math.cos(pos / Math.pow(10000, (i - 1) / DPE)));
const F4 = fig("cv4", w => (w >= 640 ? 300 : 360), (ctx, w, h, c) => {
  const B = { l: 70, t: 30, w: w - 88, h: h - 70 }, cwid = B.w / NPOS, chgt = B.h / DPE, bg = rgb(c.bg), pos = rgb(c.sig), neg = rgb(c.fa);
  for (let p = 0; p < NPOS; p++) for (let i = 0; i < DPE; i++) { const v = pe(p, i); ctx.fillStyle = cssRGB(mixRGB(bg, v >= 0 ? pos : neg, Math.abs(v) * 0.85)); ctx.fillRect(B.l + p * cwid, B.t + i * chgt, cwid + 0.5, chgt + 0.5); }
  ctx.strokeStyle = c.ink; ctx.lineWidth = 2; ctx.strokeRect(B.l + S4.p * cwid, B.t, cwid, B.h);
  axes(ctx, c, B, [0, NPOS], [DPE, 0], { xt: [0, 16, 32, 48, 63].map(v => [v + 0.5, String(v)]), yt: [[DPE - 0.5, "63"], [DPE - 32, "32"], [0.5, "0"]], xlabel: tr("자리 pos", "position pos"), grid: false });
  panelTitle(ctx, c, tr("PE(pos, k): 파랑 +, 빨강 −. 위 칸은 빨리, 아래 칸은 천천히 흔들린다", "PE(pos, k): blue +, red −. Top slots swing fast, bottom ones slowly"), B.l, 16);
  txt(ctx, tr("칸 k", "slot k"), 8, B.t + B.h / 2 - 16, { color: c.muted, size: 11 });
});
const F4b = fig("cv4b", 220, (ctx, w, h, c) => {
  const B = { l: 52, t: 30, w: w - 70, h: h - 70 }, A = axes(ctx, c, B, [0, 63], [-0.2, 1], { xt: [0, 16, 32, 48, 63], yt: [0, 0.5, 1], xlabel: tr("다른 자리", "other position") });
  const v0 = Array.from({ length: DPE }, (_, i) => pe(S4.p, i)), n0 = Math.hypot(...v0);
  const sin = Array.from({ length: NPOS }, (_, q) => { const v = Array.from({ length: DPE }, (_, i) => pe(q, i)); return v.reduce((s, x, i) => s + x * v0[i], 0) / (n0 * Math.hypot(...v)); });
  const lrn = G2.pos_cos[S4.p].map(v => v / 100);
  line(ctx, sin.map((v, q) => [A.X(q), A.Y(v)]), c.sig, 2); line(ctx, lrn.map((v, q) => [A.X(q), A.Y(v)]), c.miss, 2, [6, 3]);
  line(ctx, [[A.X(S4.p), B.t], [A.X(S4.p), B.t + B.h]], c.ink, 1, [3, 3]);
  panelTitle(ctx, c, tr(`자리 ${S4.p}와 다른 자리의 cosine 유사도: 파랑 = sin 식 (d 64), 주황 점선 = GPT-2가 학습한 위치 embedding`, `Cosine similarity of position ${S4.p} with every other: blue = sinusoidal (d 64), orange dashed = GPT-2's learned position embedding`), B.l, 16);
});
function upd4() { paint(F4); paint(F4b); $("r4").textContent = tr(`자리 ${S4.p}: PE(${S4.p}, 0) = sin(${S4.p}) ≈ ${fx(pe(S4.p, 0), 4)}, PE(${S4.p}, 1) = cos(${S4.p}) ≈ ${fx(pe(S4.p, 1), 4)}. 가까운 자리일수록 vector가 비슷하다 (아래 그림).`, `Position ${S4.p}: PE(${S4.p}, 0) = sin(${S4.p}) ≈ ${fx(pe(S4.p, 0), 4)}, PE(${S4.p}, 1) = cos(${S4.p}) ≈ ${fx(pe(S4.p, 1), 4)}. Nearby positions have similar vectors (lower figure).`); }
bindRange("i4p", "o4p", v => String(v), v => { S4.p = v; upd4(); });

/* ================= 6절 / Section 6 ================= */
// causal mask: 미래 칸을 −∞로 가리면 softmax가 어떻게 바뀌나 (2절 예제)
// Causal mask: how softmax changes when future cells are set to −∞ (the example of section 2)
const S6 = { m: "on" };
const softRow = r => { const m = Math.max(...r.filter(v => v > -Infinity)), e = r.map(v => (v === -Infinity ? 0 : Math.exp(v - m))), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
const F6 = fig("cv6", w => (w >= 600 ? 190 : 340), (ctx, w, h, c) => {
  const sc = HD.S.map((r, i) => r.map((v, j) => (S6.m === "on" && j > i ? -Infinity : v / Math.SQRT2))), A = sc.map(softRow), cw = 54, ch = 28, wide = w >= 600;
  const x1 = 16, x2 = wide ? 16 + 3 * cw + 70 : 16, y1 = 40, y2 = wide ? 40 : 40 + 3 * ch + 50;
  txt(ctx, tr("점수 ÷ √2 (mask 적용)", "scores ÷ √2 (mask applied)"), x1, y1 - 10, { color: c.ink, size: 11.5, w: "700" });
  drawMat(ctx, c, sc.map(r => r.map(v => (v === -Infinity ? "−∞" : +v.toFixed(3)))), x1, y1, { cw, ch, dp: 3, size: 11, hl: (i, j) => (S6.m === "on" && j > i ? c.wash : null) });
  if (wide) arrowS(ctx, x1 + 3 * cw + 16, y1 + 1.5 * ch, x2 - 16, y1 + 1.5 * ch, c.muted, 1.6, 7);
  txt(ctx, "softmax", x2, y2 - 10, { color: c.miss, size: 11.5, w: "700" });
  drawMat(ctx, c, A.map(r => r.map(v => +v.toFixed(3))), x2, y2, { cw, ch, col: c.miss, dp: 3, size: 11 });
});
function upd6() { paint(F6); $("r6").textContent = S6.m === "on" ? tr("mask 켬: token 1은 자기만 (1.000), token 2는 1·2만 (0.196, 0.804) 본다. 문장을 만들 때 아직 없는 뒷말을 보면 안 되기 때문이다 (decoder, GPT).", "Mask on: token 1 sees only itself (1.000), token 2 only tokens 1–2 (0.196, 0.804). When writing a sentence it must not peek at words that do not exist yet (decoder, GPT).") : tr("mask 끔: 모두가 모두를 본다 (encoder, 예: BERT).", "Mask off: everyone sees everyone (encoder, e.g. BERT)."); }
bindSeg("g6m", v => { S6.m = v; upd6(); });

/* ================= 7절 / Section 7 ================= */
// ViT: 28×28을 7×7 patch 16개로, CLS가 각 patch를 보는 attention
// ViT: 28×28 cut into 16 patches of 7×7; the attention CLS pays to each patch
const VT = D14.vit, VX = Uint8Array.from(atob(VT.x), ch => ch.charCodeAt(0)), S7 = { i: 3, l: 1, h: 0 };
const F7 = fig("cv7", w => (w >= 640 ? 260 : 480), (ctx, w, h, c) => {
  const wide = w >= 640, cell = 7, img = Array.from(VX.subarray(S7.i * 784, (S7.i + 1) * 784), v => v / 255), x0 = 16, y0 = 34;
  const att = S7.h === 0 ? VT.att[S7.i][S7.l].reduce((s, r) => s.map((v, k) => v + r[k] / 4), new Array(16).fill(0)) : VT.att[S7.i][S7.l][S7.h - 1], mx = Math.max(...att);
  panelTitle(ctx, c, tr(`숫자 ${VT.y[S7.i]} → patch 16개 (7×7)`, `digit ${VT.y[S7.i]} → 16 patches (7×7)`), x0, y0 - 12);
  drawImg(ctx, c, img, 28, 28, x0, y0, cell);
  ctx.strokeStyle = c.sig; ctx.lineWidth = 1.2; for (let k = 1; k < 4; k++) { line(ctx, [[x0 + k * 49, y0], [x0 + k * 49, y0 + 196]], c.sig, 1.2); line(ctx, [[x0, y0 + k * 49], [x0 + 196, y0 + k * 49]], c.sig, 1.2); }
  // 오른쪽: CLS attention을 patch 자리에 칠한 것
  // Right: the CLS attention painted onto the patch positions
  const ax = wide ? x0 + 196 + 50 : x0, ay = wide ? y0 : y0 + 196 + 50;
  panelTitle(ctx, c, tr(`CLS가 patch를 보는 비율 (layer ${S7.l + 1}, ${S7.h ? "head " + S7.h : "head 4개 평균"})`, `How much CLS looks at each patch (layer ${S7.l + 1}, ${S7.h ? "head " + S7.h : "mean of 4 heads"})`), ax, ay - 12);
  drawImg(ctx, c, img, 28, 28, ax, ay, cell, { frame: true });
  for (let k = 0; k < 16; k++) { const r = Math.floor(k / 4), q = k % 4; ctx.fillStyle = c.miss; ctx.globalAlpha = 0.75 * att[k] / mx; ctx.fillRect(ax + q * 49, ay + r * 49, 49, 49); ctx.globalAlpha = 1; txt(ctx, Math.round(att[k] * 100) + "%", ax + q * 49 + 24.5, ay + r * 49 + 29, { color: c.ink, size: 10.5, mono: true, align: "center", w: "600" }); }
  // token 줄: CLS + patch 16개
  // Token row: CLS + 16 patches
  if (wide) {
    const tx = ax + 196 + 60, tw = (w - tx - 16) / 17;
    txt(ctx, tr("token 17개 = CLS + patch 16", "17 tokens = CLS + 16 patches"), tx, ay + 70, { color: c.ink, size: 11.5, w: "700" });
    for (let k = 0; k < 17; k++) { rrect(ctx, tx + k * tw + 1, ay + 80, tw - 2, 36, 3, k ? c.sigwash : c.okwash, k ? c.sig : c.ok, 1); if (tw > 14) txt(ctx, k ? String(k) : "C", tx + k * tw + tw / 2, ay + 102, { color: c.ink, size: 9.5, mono: true, align: "center" }); }
  }
});
function upd7() { paint(F7); $("r7").textContent = tr(`ViT의 답: ${VT.pred[S7.i]} (정답 ${VT.y[S7.i]}). ViT d 64, head 4, layer 2개, parameter ${commas(VT.params)}개, MNIST 시험 accuracy ${(VT.acc * 100).toFixed(1)}% (4 epoch).\n11장의 CNN은 parameter ${"11,274"}개로 98.6% (3 epoch): 작은 data에서는 "가까운 칸끼리"라는 가정이 있는 CNN이 유리하다.`, `ViT answer: ${VT.pred[S7.i]} (truth ${VT.y[S7.i]}). ViT d 64, 4 heads, 2 layers, ${commas(VT.params)} parameters, MNIST test accuracy ${(VT.acc * 100).toFixed(1)}% (4 epochs).\nChapter 11's CNN: 98.6% with 11,274 parameters (3 epochs). On small data the CNN, with its built-in "nearby cells" assumption, has the edge.`); }
$("b7next").addEventListener("click", () => { S7.i = (S7.i + 1) % 10; upd7(); });
bindSeg("g7l", v => { S7.l = +v; upd7(); });
bindSeg("g7h", v => { S7.h = +v; upd7(); });

/* ================= 8절 / Section 8 ================= */
// LLM: 다음 token 확률 (GPT-2 small). temperature는 위 50개 안에서 다시 계산
// LLM: next-token probabilities (GPT-2 small). Temperature is recomputed within the top 50
const S8 = { p: 1, t: 1 };
const F8 = fig("cv8", 270, (ctx, w, h, c) => {
  const N = G2.next[S8.p], lo = N.logits.map(v => v / S8.t), mx = Math.max(...lo), e = lo.map(v => Math.exp(v - mx)), s = e.reduce((a, b) => a + b, 0), p = e.map(v => (v / s) * N.p50);
  const B = { l: 110, t: 30, w: w - 170, h: h - 44 }, bh = B.h / 10;
  panelTitle(ctx, c, tr(`"${N.prompt}" 다음 token, 위 10개 (temperature ${fx(S8.t, 2)})`, `Next token after "${N.prompt}", top 10 (temperature ${fx(S8.t, 2)})`), 16, 16);
  for (let k = 0; k < 10; k++) {
    const y = B.t + k * bh, wd = Math.min(1, p[k] / Math.max(0.3, p[0])) * B.w;
    txt(ctx, tokLab(N.pieces[k]), B.l - 8, y + bh / 2 + 4, { color: c.ink, size: 12, mono: true, align: "right", w: "600" });
    ctx.fillStyle = k ? c.sig : c.miss; ctx.globalAlpha = 0.8; ctx.fillRect(B.l, y + 3, wd, bh - 6); ctx.globalAlpha = 1;
    txt(ctx, (p[k] * 100).toFixed(1) + "%", B.l + wd + 6, y + bh / 2 + 4, { color: c.ink, size: 11, mono: true });
  }
});
function upd8() {
  paint(F8);
  const N = G2.next[S8.p];
  $("r8").textContent = tr(`temperature 1에서의 진짜 확률: ${N.pieces.slice(0, 3).map((t, k) => `"${tokLab(t)}" ${(N.p[k] * 100).toFixed(1)}%`).join(", ")}. 위 50개의 확률 합 ${(N.p50 * 100).toFixed(1)}%.\ntemperature를 바꾼 막대는 위 50개 안에서 다시 나눈 근사다. temperature가 낮으면 1등에 몰리고, 높으면 고르게 퍼진다.`,
    `True probabilities at temperature 1: ${N.pieces.slice(0, 3).map((t, k) => `"${tokLab(t)}" ${(N.p[k] * 100).toFixed(1)}%`).join(", ")}. The top 50 together hold ${(N.p50 * 100).toFixed(1)}%.\nWith other temperatures the bars are an approximation re-split within the top 50. Low temperature piles onto the winner; high temperature spreads out.`);
}
bindSeg("g8p", v => { S8.p = +v; upd8(); });
bindRange("i8t", "o8t", v => fx(v, 2), v => { S8.t = v; upd8(); });
// token 나누기: 영어와 한국어
// Tokenising: English and Korean
const F8b = fig("cv8b", w => (w >= 640 ? 170 : 300), (ctx, w, h, c) => {
  let y = 22;
  [["en", c.sig], ["ko", c.miss]].forEach(([k, col]) => {
    const T = G2.tokens[k];
    txt(ctx, tr(`${T.chars}글자 → token ${T.ids.length}개: "${T.text}"`, `${T.chars} characters → ${T.ids.length} tokens: "${T.text}"`), 16, y, { color: c.ink, size: 12, w: "700" }); y += 12;
    let x = 16;
    T.pieces.forEach((pc, j) => {
      const lab = pc === "�" || pc === " �" ? "▢" : tokLab(pc), wd = textW(ctx, lab, 12, "400", true) + 10;
      if (x + wd > w - 16) { x = 16; y += 30; }
      rrect(ctx, x, y, wd, 24, 4, j % 2 ? c.bg : c.wash, col, 1); txt(ctx, lab, x + wd / 2, y + 16, { color: c.ink, size: 12, mono: true, align: "center" }); x += wd + 4;
    });
    y += 50;
  });
});

/* ================= 2절 둘째 그림: query 하나를 움직여 보기 (2026-12-24) =================
   Section 2, second figure: move one query around (2026-12-24)
   key 세 개와 value 세 개는 예제 그대로. q를 끌거나 누르면 점수 → ÷√2 → softmax → 출력 o를 다시 계산한다
   The three keys and values are the worked example's. Dragging or tapping q recomputes scores → ÷√2 → softmax → output o */
const S2b = { q: [1, 0], lay: null };
function att2b(q) {
  const s = HD.K.map(k => q[0] * k[0] + q[1] * k[1]), sc = s.map(v => v / Math.SQRT2), a = softmaxV(sc);
  return { s, sc, a, o: [0, 1].map(m => a.reduce((t, aj, j) => t + aj * HD.V[j][m], 0)) };
}
// 넓으면 세 칸 가로, 좁으면 평면 둘 위 + 막대 아래
// wide: three panels across; narrow: the two planes on top, bars below
function lay2b(w) {
  if (w >= 840) { const pw = (w - 36) / 3; return { h: 310, qk: { x: 0, y: 0, w: pw, h: 310 }, bar: { x: pw + 18, y: 0, w: pw, h: 310 }, val: { x: 2 * (pw + 18), y: 0, w: pw, h: 310 } }; }
  const pw = (w - 16) / 2, ph = Math.round(Math.min(300, pw + 40));
  return { h: ph + 200, qk: { x: 0, y: 0, w: pw, h: ph }, val: { x: pw + 16, y: 0, w: pw, h: ph }, bar: { x: 0, y: ph + 12, w, h: 188 } };
}
function sqBox(p) { const B = { l: p.x + 30, t: p.y + 34, w: p.w - 40, h: p.h - 60 }, s = Math.min(B.w, B.h); return { l: B.l + (B.w - s) / 2, t: B.t, w: s, h: s }; }
const F2b = fig("cv2b", w => lay2b(w).h, (ctx, w, h, c) => {
  const L = lay2b(w), R = att2b(S2b.q), q = S2b.q;
  // ① query와 key 평면
  // the query–key plane
  {
    const B = sqBox(L.qk), xr = [-1.4, 3.4], yr = [-1.4, 3.4], A = axes(ctx, c, B, xr, yr, { xt: [-1, 0, 1, 2, 3], yt: [-1, 0, 1, 2, 3] });
    panelTitle(ctx, c, tr("q와 key (끌거나 누른다)", "q and the keys (drag or tap)"), L.qk.x + 4, L.qk.y + 16);
    HD.K.forEach((k, j) => { arrowS(ctx, A.X(0), A.Y(0), A.X(k[0]), A.Y(k[1]), c.vio, 2, 7); txtBg(ctx, c, "k" + SUB(j + 1), A.X(k[0]) + 5, A.Y(k[1]) - 5, { color: c.vio, size: 12, w: "700" }); });
    arrowS(ctx, A.X(0), A.Y(0), A.X(q[0]), A.Y(q[1]), c.sig, 3, 9); dot(ctx, A.X(q[0]), A.Y(q[1]), 6, c.bg, c.sig);
    txtBg(ctx, c, "q", A.X(q[0]) + 9, A.Y(q[1]) + 14, { color: c.sig, size: 13, w: "700" });
    S2b.lay = { B, xr, yr };
  }
  // ② 막대: 비율 a
  // bars: the shares a
  {
    const p = L.bar, B = { l: p.x + 40, t: p.y + 40, w: p.w - 52, h: p.h - 100 }, A = axes(ctx, c, B, [0, 3], [0, 1], { yt: [0, 0.5, 1] });
    panelTitle(ctx, c, tr("비율 a = softmax(점수 ÷ √2)", "shares a = softmax(score ÷ √2)"), p.x + 4, p.y + 16);
    R.a.forEach((a, j) => {
      const x = A.X(j + 0.5), bw = B.w / 3 * 0.46;
      ctx.fillStyle = c.miss; ctx.globalAlpha = 0.8; ctx.fillRect(x - bw / 2, A.Y(a), bw, A.Y(0) - A.Y(a)); ctx.globalAlpha = 1;
      txt(ctx, fx(a, 3), x, A.Y(a) - 6, { color: c.ink, size: 11.5, mono: true, align: "center", w: "600" });
      txt(ctx, "token " + (j + 1), x, B.t + B.h + 16, { color: c.ink, size: 11.5, align: "center", w: "600" });
      txt(ctx, tr("점수 ", "score ") + fx(R.s[j], 2), x, B.t + B.h + 32, { color: c.muted, size: 10.5, mono: true, align: "center" });
      txt(ctx, "÷√2 " + fx(R.sc[j], 2), x, B.t + B.h + 47, { color: c.muted, size: 10.5, mono: true, align: "center" });
    });
  }
  // ③ value 평면과 출력 o
  // the value plane and the output o
  {
    const B = sqBox(L.val), xr = [-1.5, 11.5], yr = [-1.5, 11.5], A = axes(ctx, c, B, xr, yr, { xt: [0, 5, 10], yt: [0, 5, 10] });
    panelTitle(ctx, c, tr("value와 출력 o = Σ aⱼ vⱼ", "values and the output o = Σ aⱼ vⱼ"), L.val.x + 4, L.val.y + 16);
    const ox = A.X(R.o[0]), oy = A.Y(R.o[1]);
    HD.V.forEach((v, j) => { ctx.save(); ctx.globalAlpha = 0.85; line(ctx, [[ox, oy], [A.X(v[0]), A.Y(v[1])]], c.miss, 0.8 + 7 * R.a[j]); ctx.restore(); });
    HD.V.forEach((v, j) => { dot(ctx, A.X(v[0]), A.Y(v[1]), 6, c.ok, c.bg); txtBg(ctx, c, "v" + SUB(j + 1), A.X(v[0]) - 22, A.Y(v[1]) + 18, { color: c.ok, size: 12, w: "700" }); });
    // value 셋은 x + y = 10 위에 있어 o도 그 선 위에 온다: v 이름은 선의 왼쪽 아래, o 이름은 오른쪽 위
    // the three values lie on x + y = 10, so o does too: v labels below-left of the line, the o label above-right
    dot(ctx, ox, oy, 7, c.miss, c.ink);
    txtBg(ctx, c, "o", ox + 10, oy - 10, { color: c.miss, size: 13, w: "700" });
  }
});
function upd2b() {
  paint(F2b);
  const R = att2b(S2b.q), v = (a, d) => "(" + a.map(x => fx(x, d)).join(", ") + ")";
  $("r2b").textContent = tr(`q = ${v(S2b.q, 1)}: 점수 q·k = ${v(R.s, 2)} → ÷√2 = ${v(R.sc, 3)} → 비율 a = ${v(R.a, 3)} (합 1)\n출력 o = a₁v₁ + a₂v₂ + a₃v₃ ≈ ${v(R.o, 2)}: 비율이 큰 value 쪽으로 끌린다.`,
    `q = ${v(S2b.q, 1)}: scores q·k = ${v(R.s, 2)} → ÷√2 = ${v(R.sc, 3)} → shares a = ${v(R.a, 3)} (sum 1)\nOutput o = a₁v₁ + a₂v₂ + a₃v₃ ≈ ${v(R.o, 2)}: pulled toward the values with large shares.`);
}
dragOn(F2b, (px, py) => { const L = S2b.lay; return L && px >= L.B.l && px <= L.B.l + L.B.w && py >= L.B.t && py <= L.B.t + L.B.h ? 1 : null; }, (k, px, py) => {
  const { B, xr, yr } = S2b.lay, r1 = v => Math.round(v * 10) / 10;
  S2b.q = [r1(clamp(xr[0] + (px - B.l) / B.w * (xr[1] - xr[0]), -1.4, 3.4)), r1(clamp(yr[1] - (py - B.t) / B.h * (yr[1] - yr[0]), -1.4, 3.4))];
  upd2b();
});
// 휴대 전화에서는 위아래로 밀면 page가 움직이도록 (누르면 q가 그 자리로)
// on phones a vertical swipe still scrolls the page (a tap moves q there)
F2b.cv.style.touchAction = "pan-y";
[["b2bq1", [1, 0]], ["b2bq2", [0, 1]], ["b2bq3", [1, 1]], ["b2blong", [3, 0]]].forEach(([id, q]) => $(id).addEventListener("click", () => { S2b.q = q.slice(); upd2b(); }));

/* ================= 2절 셋째 그림: 왜 √d_k로 나누나 (2026-12-24) =================
   Section 2, third figure: why divide by √d_k (2026-12-24)
   q 하나와 key 8개, 칸마다 평균 0, standard deviation 1인 무작위 수 (makeRng). d_k가 크면 점수 s = q·k가 커져 softmax(s)가 한 칸에 몰린다
   One q and 8 keys with random entries of mean 0 and standard deviation 1 (makeRng). For large d_k the scores s = q·k grow and softmax(s) piles onto one key */
const DKS = [2, 4, 8, 16, 32, 64, 128, 256, 512], S2c = { k: 5, seed: 0 };
function sim2c() {
  const d = DKS[S2c.k], r = makeRng(1420 + 31 * S2c.k + 977 * S2c.seed), q = Array.from({ length: d }, () => r.n());
  const s = Array.from({ length: 8 }, () => { let t = 0; for (let m = 0; m < d; m++) t += q[m] * r.n(); return t; });
  return { d, s, raw: softmaxV(s), sc: softmaxV(s.map(v => v / Math.sqrt(d))) };
}
let R2c = sim2c();
const F2c = fig("cv2c", w => (stacked(w, 300, 2, 24) ? 440 : 230), (ctx, w, h, c) => {
  const P = panels(w, h, 2, 24, 300), R = R2c;
  [[R.raw, tr("나누지 않으면: softmax(s)", "without dividing: softmax(s)"), c.fa], [R.sc, tr(`√d_k로 나누면: softmax(s ÷ ${fx(Math.sqrt(R.d), 2)})`, `dividing by √d_k: softmax(s ÷ ${fx(Math.sqrt(R.d), 2)})`), c.miss]].forEach(([a, title0, col], k) => {
    const title = title0 + tr(" · 최대 ", " · largest ") + fx(Math.max(...a), 3);
    const p = P[k], B = { l: p.x + 40, t: p.y + 34, w: p.w - 50, h: p.h - 76 };
    const A = axes(ctx, c, B, [0, 8], [0, 1], { xt: a.map((_, j) => [j + 0.5, String(j + 1)]), yt: [0, 0.5, 1], xlabel: tr("key 번호 j", "key number j") });
    panelTitle(ctx, c, title, p.x + 4, p.y + 16);
    const bw = B.w / 8 * 0.6;
    a.forEach((v, j) => { ctx.fillStyle = col; ctx.globalAlpha = 0.8; ctx.fillRect(A.X(j + 0.5) - bw / 2, A.Y(v), bw, A.Y(0) - A.Y(v)); ctx.globalAlpha = 1; });
  });
});
function upd2c() {
  paint(F2c);
  const R = R2c, sd = sdOf(R.s);
  $("r2c").textContent = tr(`d_k = ${R.d}: 점수 8개 s = (${R.s.map(v => fx(v, 1)).join(", ")})\n점수의 standard deviation ≈ ${fx(sd, 2)} (이론값 √d_k ≈ ${fx(Math.sqrt(R.d), 2)}). 가장 큰 비율: 나누지 않으면 ${fx(Math.max(...R.raw), 3)}, √d_k로 나누면 ${fx(Math.max(...R.sc), 3)}.`,
    `d_k = ${R.d}: the 8 scores s = (${R.s.map(v => fx(v, 1)).join(", ")})\nStandard deviation of the scores ≈ ${fx(sd, 2)} (theory √d_k ≈ ${fx(Math.sqrt(R.d), 2)}). Largest share: ${fx(Math.max(...R.raw), 3)} without dividing, ${fx(Math.max(...R.sc), 3)} after dividing by √d_k.`);
}
bindRange("i2d", "o2d", v => String(DKS[v]), v => { S2c.k = v; R2c = sim2c(); upd2c(); });
$("b2cnew").addEventListener("click", () => { S2c.seed++; R2c = sim2c(); upd2c(); });

/* ================= 4절 둘째 그림: 원 위의 점으로 보는 PE(pos) (2026-12-24) =================
   Section 4, second figure: PE(pos) as points on circles (2026-12-24)
   칸 한 쌍 (2i, 2i + 1)이 원 위의 점 하나. 쌍 i의 각도 θ = pos / 10000^(2i/d), 칸 2i = sin θ (세로 좌표), 칸 2i + 1 = cos θ (가로 좌표)
   A slot pair (2i, 2i + 1) is one point on a circle. Pair i has angle θ = pos / 10000^(2i/d); slot 2i = sin θ (vertical coordinate), slot 2i + 1 = cos θ (horizontal) */
const S4c = { d: 4, p: 1, dd: 1, timer: 0 };
const omega = (i, d) => 1 / Math.pow(10000, 2 * i / d);
const peAt = (pos, k, d) => { const th = pos * omega(Math.floor(k / 2), d); return k % 2 ? Math.cos(th) : Math.sin(th); };
const peVec = (pos, d) => Array.from({ length: d }, (_, k) => peAt(pos, k, d));
const omLab = v => String(+v.toPrecision(3));
const dialR = w => clamp(Math.floor((w - 32 - 3 * 18) / 8) - 4, 24, 50);
const F4c = fig("cv4c", w => 2 * dialR(w) + 96 + 186, (ctx, w, h, c) => {
  const d = S4c.d, n = d / 2, R = dialR(w), p = S4c.p, q = p + S4c.dd, slot = (w - 24) / 4, cy = 62 + R;
  panelTitle(ctx, c, tr(`쌍 ${n}개 (원 ${n}개) = PE(pos)의 칸 ${d}개 · 파랑: 자리 ${p}, 주황: 자리 ${q}`, `${n} pairs (circles) = ${d} slots of PE(pos) · blue: pos ${p}, orange: pos ${q}`), 12, 18);
  for (let i = 0; i < n; i++) {
    const cx = 12 + slot * (i + (4 - n) / 2) + slot / 2, om = omega(i, d);
    ctx.strokeStyle = c.line; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.arc(cx, cy, R, 0, 2 * Math.PI); ctx.stroke();
    line(ctx, [[cx - R, cy], [cx + R, cy]], c.line, 0.8); line(ctx, [[cx, cy - R], [cx, cy + R]], c.line, 0.8);
    const hand = (pos, col, dash, lw) => { const th = pos * om, ex = cx + R * Math.cos(th), ey = cy - R * Math.sin(th); line(ctx, [[cx, cy], [ex, ey]], col, lw, dash); dot(ctx, ex, ey, 3.4, col); };
    hand(q, c.miss, [4, 3], 2); hand(p, c.sig, null, 3);
    txt(ctx, tr(`i = ${i} · 칸 ${2 * i}, ${2 * i + 1}`, `i = ${i} · slots ${2 * i}, ${2 * i + 1}`), cx, 46, { color: c.ink, size: 10.5, align: "center", w: "600" });
    txt(ctx, tr(`자리마다 ${omLab(om)} rad`, `${omLab(om)} rad per position`), cx, cy + R + 16, { color: c.muted, size: 10.5, align: "center" });
  }
  // 막대: PE(p, k) 파랑, PE(q, k) 주황
  // bars: PE(p, k) blue, PE(q, k) orange
  const B = { l: 44, t: 2 * R + 96 + 20, w: w - 60, h: 116 };
  const A = axes(ctx, c, B, [0, d], [-1, 1], { xt: Array.from({ length: d }, (_, k) => [k + 0.5, String(k)]), yt: [-1, 0, 1], xlabel: tr("칸 k", "slot k") });
  txt(ctx, tr("PE(pos, k): 칸 2i = sin (세로), 칸 2i + 1 = cos (가로)", "PE(pos, k): slot 2i = sin (up), 2i + 1 = cos (across)"), B.l, B.t - 10, { color: c.ink, size: 11.5, w: "600" });
  const bw = B.w / d * 0.3;
  [[p, c.sig, -1], [q, c.miss, 1]].forEach(([pos, col, side]) => {
    for (let k = 0; k < d; k++) { const v = peAt(pos, k, d), x = A.X(k + 0.5) + side * bw * 0.55; ctx.fillStyle = col; ctx.globalAlpha = 0.8; ctx.fillRect(x - bw / 2, Math.min(A.Y(v), A.Y(0)), bw, Math.abs(A.Y(v) - A.Y(0))); ctx.globalAlpha = 1; }
  });
});
function upd4c() {
  paint(F4c);
  const d = S4c.d, p = S4c.p, q = p + S4c.dd, a = peVec(p, d), b = peVec(q, d), dot_ = a.reduce((s, x, k) => s + x * b[k], 0);
  const terms = Array.from({ length: d / 2 }, (_, i) => `cos(${S4c.dd} × ${omLab(omega(i, d))})`).join(" + ");
  const v = x => "[" + x.map(t => fx(t, 3)).join(", ") + "]";
  $("r4c").textContent = tr(`PE(${p}) ≈ ${v(a)}\nPE(${q}) ≈ ${v(b)}\nPE(${p}) · PE(${q}) = ${terms} ≈ ${fx(dot_, 3)}: 쌍마다 두 점 사이의 각도만 남는다 → 자리 pos를 바꿔도 같고, 거리 ${S4c.dd}에만 따른다.`,
    `PE(${p}) ≈ ${v(a)}\nPE(${q}) ≈ ${v(b)}\nPE(${p}) · PE(${q}) = ${terms} ≈ ${fx(dot_, 3)}: for each pair only the angle between the two points is left → the same for any position pos; it depends only on the distance ${S4c.dd}.`);
  $("b4cplay").textContent = S4c.timer ? tr("멈춤", "Pause") : tr("▶ pos 늘리기", "▶ Increase pos");
}
bindSeg("g4d", v => { S4c.d = +v; upd4c(); });
bindRange("i4cp", "o4cp", v => String(v), v => { S4c.p = v; upd4c(); });
bindRange("i4cd", "o4cd", v => String(v), v => { S4c.dd = v; upd4c(); });
$("b4cplay").addEventListener("click", () => {
  if (S4c.timer) { stopRun(S4c); upd4c(); return; }
  if (S4c.p >= 60) S4c.p = 0;
  runSteps(S4c, 60 - S4c.p, () => { S4c.p++; setRange("i4cp", S4c.p, 0); upd4c(); if (S4c.p >= 60) return false; }, 320, upd4c); upd4c();
});

/* ================= 5절 그림: block 하나를 한 단계씩 (2026-12-24) =================
   Section 5 figure: one block, one step at a time (2026-12-24)
   token 3개 × 칸 4개. head 1개 attention (W^O 없이)과 FFN 4 → 8 → 4 (ReLU), weight는 makeRng(1451). LN은 γ = 1, β = 0, ε = 10⁻⁵
   3 tokens × 4 slots. One-head attention (no W^O) and an FFN 4 → 8 → 4 (ReLU), weights from makeRng(1451). LN with γ = 1, β = 0, ε = 10⁻⁵ */
const X5 = [[2, 4, 6, 8], [1, 3, 2, 0], [0, 1, 5, 2]];
const NET5 = (() => { const r = makeRng(1451), M = (o, i, s) => Array.from({ length: o }, () => Array.from({ length: i }, () => r.n() * s)); return { Wq: M(4, 4, 0.7), Wk: M(4, 4, 0.7), Wv: M(4, 4, 0.7), W1: M(8, 4, 0.5), W2: M(4, 8, 0.5) }; })();
const ln5 = v => { const m = meanOf(v), s2 = v.reduce((t, x) => t + (x - m) ** 2, 0) / v.length; return v.map(x => (x - m) / Math.sqrt(s2 + 1e-5)); };
const B5 = (() => {
  const N1 = X5.map(ln5), q = N1.map(r => matVec(NET5.Wq, r)), k = N1.map(r => matVec(NET5.Wk, r)), v = N1.map(r => matVec(NET5.Wv, r));
  const A = q.map(qi => softmaxV(k.map(kj => qi.reduce((s, x, m) => s + x * kj[m], 0) / 2)));
  const H = A.map(a => [0, 1, 2, 3].map(m => a.reduce((s, aj, j) => s + aj * v[j][m], 0)));
  const X2 = X5.map((r, i) => r.map((x, m) => x + H[i][m])), N2 = X2.map(ln5);
  const Fo = N2.map(r => matVec(NET5.W2, matVec(NET5.W1, r).map(z => Math.max(0, z))));
  const X3 = X2.map((r, i) => r.map((x, m) => x + Fo[i][m]));
  return { N1, A, H, X2, N2, Fo, X3 };
})();
const ST5 = [
  { op: "ln", from: X5, to: B5.N1, lab: ["① LN", "① LN"], fromLab: ["입력 x", "input x"], toLab: ["LN(x)", "LN(x)"] },
  { op: "att", from: B5.N1, to: B5.H, lab: ["② attention", "② attention"], fromLab: ["LN(x)", "LN(x)"], toLab: ["attention 출력", "attention output"] },
  { op: "add", from: B5.H, to: B5.X2, lab: ["③ + x", "③ + x"], fromLab: ["attention 출력", "attention output"], toLab: ["x + attention", "x + attention"] },
  { op: "ln", from: B5.X2, to: B5.N2, lab: ["④ LN", "④ LN"], fromLab: ["③의 값", "value of ③"], toLab: ["LN(③)", "LN(③)"] },
  { op: "ffn", from: B5.N2, to: B5.Fo, lab: ["⑤ FFN", "⑤ FFN"], fromLab: ["LN(③)", "LN(③)"], toLab: ["FFN 출력", "FFN output"] },
  { op: "add", from: B5.Fo, to: B5.X3, lab: ["⑥ + ③", "⑥ + ③"], fromLab: ["FFN 출력", "FFN output"], toLab: ["block 출력 x′", "block output x′"] }];
const S5 = { st: 0, timer: 0 };
// 높이: 단계 칩이 한 줄이면 아래 글까지 약 160 px, 두 줄 (좁은 화면)이면 28 px 더
// height: about 160 px down to the bottom label with one row of step chips, 28 px more with two rows (narrow screens)
const F5 = fig("cv5", w => (w >= 640 ? 172 : w >= 430 ? 176 : 204), (ctx, w, h, c) => {
  const S = ST5[S5.st], wide = w >= 640, cw = wide ? 46 : 36, ch = 26, lab = wide ? 58 : 46, fs = wide ? 11 : 10;
  // 단계 줄
  // the row of steps
  let x = 12, y = 22;
  ST5.forEach((s, k) => {
    const t = tr(s.lab[0], s.lab[1]), tw = textW(ctx, t, 11.5, "700") + 16;
    if (x + tw > w - 8) { x = 12; y += 28; }
    rrect(ctx, x, y - 15, tw, 22, 11, k === S5.st ? c.sigwash : c.bg, k === S5.st ? c.sig : c.line, k === S5.st ? 1.8 : 1);
    txt(ctx, t, x + tw / 2, y, { color: k === S5.st ? c.sig : k < S5.st ? c.ink : c.muted, size: 11.5, w: "700", align: "center" });
    x += tw + 8;
  });
  const top = y + 36, gw = Math.min(w - 24, lab + 8 * cw + 300), g0 = (w - gw) / 2;
  const xa = g0 + lab, xb = g0 + gw - 4 * cw, oL = xa + 4 * cw + 10, oR = xb - 10, rowY = i => top + i * ch + ch / 2;
  txt(ctx, tr(S.fromLab[0], S.fromLab[1]), xa, top - 8, { color: c.ink, size: 11.5, w: "600" });
  txt(ctx, tr(S.toLab[0], S.toLab[1]), xb, top - 8, { color: c.sig, size: 11.5, w: "600" });
  for (let i = 0; i < 3; i++) txt(ctx, "token " + (i + 1), xa - 6, rowY(i) + 4, { color: c.muted, size: 10.5, align: "right" });
  drawMat(ctx, c, S.from, xa, top, { cw, ch, dp: 2, size: fs });
  drawMat(ctx, c, S.to, xb, top, { cw, ch, dp: 2, size: fs, col: c.sig, hl: () => c.sigwash });
  // 가운데: 계산이 행 사이를 섞는가, 행마다 따로인가
  // middle: does the step mix rows, or work on each row alone?
  const mid = (oL + oR) / 2;
  if (S.op === "att") {
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) { ctx.save(); ctx.globalAlpha = 0.85; line(ctx, [[oL, rowY(j)], [oR - 8, rowY(i)]], c.miss, 0.6 + 6 * B5.A[i][j]); ctx.restore(); }
    txt(ctx, tr("행끼리 섞기", "mixes rows"), mid, top + 3 * ch + 18, { color: c.miss, size: 11.5, w: "700", align: "center" });
  } else {
    const name = { ln: "LN", ffn: "FFN", add: "+" }[S.op], col = S.op === "ffn" ? c.sig : S.op === "add" ? c.ok : c.ink;
    for (let i = 0; i < 3; i++) {
      arrowS(ctx, oL, rowY(i), oR - 2, rowY(i), c.muted, 1.4, 6);
      const bw = S.op === "add" ? 22 : 40; rrect(ctx, mid - bw / 2, rowY(i) - 9, bw, 18, S.op === "add" ? 9 : 4, c.bg, col, 1.4);
      txt(ctx, name, mid, rowY(i) + 4, { color: col, size: 10.5, w: "700", align: "center" });
    }
    txt(ctx, S.op === "add" ? tr("앞의 값을 더하기 (residual)", "add the earlier value (residual)") : tr("행마다 따로", "each row alone"), mid, top + 3 * ch + 18, { color: col, size: 11.5, w: "700", align: "center" });
  }
});
function upd5() {
  paint(F5);
  const S = ST5[S5.st], v = (r, d) => "(" + r.map(x => fx(x, d)).join(", ") + ")", r0 = S.from[0], r1 = S.to[0];
  const why = {
    ln: tr("LN: token마다 (행마다) 칸 4개를 평균 0, variance 1로 맞춘다. 다른 token은 보지 않는다.", "LN: each token (row) gets its 4 numbers set to mean 0, variance 1. Other tokens are not looked at."),
    att: tr(`attention: 각 행이 세 행의 weighted average가 된다 (선 굵기 = 비율). token 1의 비율 = ${v(B5.A[0], 3)}.`, `Attention: each row becomes a weighted average of all three rows (line width = share). Token 1's shares = ${v(B5.A[0], 3)}.`),
    add: tr("residual: 이 단계에 들어가기 전의 값 (③이면 입력 x, ⑥이면 ③의 값)을 그대로 더한다. block은 '고칠 양'만 배우면 된다.", "Residual: add back the value from before the sublayer (input x for ③, the value of ③ for ⑥). The block only has to learn the change."),
    ffn: tr("FFN: 행마다 따로 같은 작은 network (4 → 8 → 4, ReLU)를 쓴다. 행 사이에는 선이 없다.", "FFN: the same small network (4 → 8 → 4, ReLU) on each row separately. No lines between rows.")
  }[S.op];
  $("r5").textContent = tr(`${S.lab[0]} · token 1: ${v(r0, 3)} → ${v(r1, 3)}\n${why}\nshape는 처음부터 끝까지 3 × 4 (token 3개 × 칸 4개)다.`,
    `${S.lab[1]} · token 1: ${v(r0, 3)} → ${v(r1, 3)}\n${why}\nThe shape stays 3 × 4 (3 tokens × 4 slots) from start to end.`);
  $("b5play").textContent = S5.timer ? tr("멈춤", "Pause") : tr("▶ 차례로", "▶ Play all");
}
$("b5next").addEventListener("click", () => { stopRun(S5); S5.st = (S5.st + 1) % 6; upd5(); });
$("b5play").addEventListener("click", () => {
  if (S5.timer) { stopRun(S5); upd5(); return; }
  S5.st = 0; upd5();
  runSteps(S5, 5, () => { S5.st++; upd5(); if (S5.st >= 5) return false; }, 1300, upd5); upd5();
});

/* ================= 8절 둘째 그림: 문장 하나 = 다음 token 문제 여러 개 (2026-12-24) =================
   Section 8, second figure: one sentence = many next-token problems (2026-12-24)
   1절의 GPT-2 token 13개. 문제 t = 처음 t개를 보고 t + 1번째를 맞히기. 오른쪽 표 = causal mask (6절)의 행
   The 13 GPT-2 tokens of section 1. Problem t = see the first t tokens, guess token t + 1. The table = the rows of the causal mask (section 6) */
const S8c = { t: 8, timer: 0 };
// token 줄 수를 대략 센다 (글자 폭 약 7.6 px)
// estimated number of token rows (about 7.6 px per character)
const rows8c = w => { let x = 12, r = 1; TOK.forEach(s => { const wd = tokLab(s).length * 7.6 + 12; if (x + wd > w - 12) { x = 12; r++; } x += wd + 6; }); return r; };
const F8c = fig("cv8c", w => 66 + (rows8c(w) - 1) * 50 + 62 + 12 * 15 + 22, (ctx, w, h, c) => {
  const n = TOK.length, t = S8c.t, widths = TOK.map(s => textW(ctx, tokLab(s), 12.5, "600", true) + 12);
  panelTitle(ctx, c, tr(`문제 ${t}: 처음 ${t}개 token을 보고 ${t + 1}번째를 맞힌다`, `Problem ${t}: see the first ${t} tokens, guess token ${t + 1}`), 12, 18);
  let x = 12, y = 66;
  TOK.forEach((s, k) => {
    if (x + widths[k] > w - 12) { x = 12; y += 50; }
    const inp = k < t, tgt = k === t, wd = widths[k];
    rrect(ctx, x, y - 14, wd, 26, 4, inp ? c.sigwash : tgt ? c.wash : c.bg, inp ? c.sig : tgt ? c.miss : c.line, tgt ? 2.2 : 1);
    txt(ctx, tokLab(s), x + wd / 2, y + 4, { color: inp || tgt ? c.ink : c.muted, size: 12.5, mono: true, align: "center", w: "600" });
    if (tgt) txt(ctx, tr("정답", "target"), x + wd / 2, y - 20, { color: c.miss, size: 11, align: "center", w: "700" });
    x += wd + 6;
  });
  txt(ctx, tr("파랑 = 입력 (보인다), 주황 = 맞힐 token, 회색 = 아직 안 보인다", "blue = input (visible), orange = token to guess, grey = not visible yet"), 12, y + 34, { color: c.muted, size: 11 });
  // 문제 12개 = mask의 행
  // the 12 problems = rows of the mask
  const g0 = y + 62, cell = Math.min(15, (h - g0 - 16) / (n - 1)), lw = 70, gx = Math.max(lw + 16, (w - (lw + (n * cell) + 90)) / 2 + lw);
  txt(ctx, tr("문제 12개 = causal mask의 행 (파랑 칸 = 볼 수 있는 token)", "the 12 problems = rows of the causal mask (blue cells = tokens it may see)"), 12, g0 - 10, { color: c.ink, size: 11.5, w: "600" });
  for (let i = 0; i < n - 1; i++) {
    const yy = g0 + i * cell, cur = i + 1 === t;
    if (cur) { ctx.fillStyle = c.wash; ctx.fillRect(gx - lw, yy - 1, lw + n * cell + 92, cell + 1); }
    txt(ctx, tr(`문제 ${i + 1}`, `problem ${i + 1}`), gx - 8, yy + cell * 0.75, { color: cur ? c.ink : c.muted, size: 10, align: "right", w: cur ? "700" : "400" });
    for (let j = 0; j < n; j++) { ctx.fillStyle = j <= i ? (cur ? c.sig : c.sigwash) : c.bg; ctx.fillRect(gx + j * cell, yy, cell - 1, cell - 1); if (j > i) { ctx.strokeStyle = c.line; ctx.lineWidth = 0.6; ctx.strokeRect(gx + j * cell + 0.5, yy + 0.5, cell - 2, cell - 2); } }
    txt(ctx, "→ " + tokLab(TOK[i + 1]), gx + n * cell + 6, yy + cell * 0.75, { color: cur ? c.miss : c.muted, size: 10, mono: true, w: cur ? "700" : "400" });
  }
});
function upd8c() {
  paint(F8c);
  const t = S8c.t, inp = TOK.slice(0, t).join("");
  $("r8c").textContent = tr(`문제 ${t}: 입력 "${inp}" (token ${t}개) → 정답 "${tokLab(TOK[t])}". 자리 ${t}의 출력 h_${t}로 맞힌다.\ntoken ${TOK.length}개짜리 문장 하나 = 문제 ${TOK.length - 1}개. causal mask 덕분에 ${TOK.length - 1}문제를 한 번의 계산으로 함께 풀고, loss는 그 −ln p의 평균이다.`,
    `Problem ${t}: input "${inp}" (${t} tokens) → target "${tokLab(TOK[t])}". It is guessed from the output h_${t} at position ${t}.\nOne sentence of ${TOK.length} tokens = ${TOK.length - 1} problems. Thanks to the causal mask all ${TOK.length - 1} are solved in one pass, and the loss is the mean of their −ln p.`);
  $("b8cplay").textContent = S8c.timer ? tr("멈춤", "Pause") : tr("▶ 문제 1부터", "▶ From problem 1");
}
bindRange("i8c", "o8c", v => String(v), v => { stopRun(S8c); S8c.t = v; upd8c(); });
$("b8cplay").addEventListener("click", () => {
  if (S8c.timer) { stopRun(S8c); upd8c(); return; }
  S8c.t = 1; setRange("i8c", 1, 0); upd8c();
  runSteps(S8c, TOK.length - 2, () => { S8c.t++; setRange("i8c", S8c.t, 0); upd8c(); if (S8c.t >= TOK.length - 1) return false; }, 700, upd8c); upd8c();
});

// 처음 그리기
// First paint
upd1(); upd2(); upd2b(); upd2c(); upd3(); upd4(); upd4c(); upd5(); upd6(); upd7(); upd8(); upd8c(); paint(F8b);
repaintAll();
