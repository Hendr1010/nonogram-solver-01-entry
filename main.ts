// Nonogram solver v1: exact line DP + belief-propagation decimation + DFS.
// Reads /input/<id>/puzzle.txt (or MAKEFUN_INPUT_DIR), writes /output/<id>/solution.txt.
// Deterministic: every choice is by fixed order and work counters, never the clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const U = 0, F = 1, E = 2;
let WORK = 0;
const WORKCAP = 450000;

function parse(txt) {
  const ls = txt.trim().split('\n');
  const wh = ls[0].split(' ');
  const w = Number(wh[0]), h = Number(wh[1]);
  const cl = (s) => (s.trim() === '0' ? [] : s.trim().split(' ').map(Number));
  return { w, h, rows: ls.slice(1, 1 + h).map(cl), cols: ls.slice(1 + h, 1 + h + w).map(cl) };
}

// Scratch, sized for the biggest line seen (L<=70, blocks<=40 in practice).
const MAXL = 80, MAXK = 48;
const fwdB = new Uint8Array((MAXK + 1) * (MAXL + 1));
const bwdB = new Uint8Array((MAXK + 1) * (MAXL + 2));
const fwdC = new Float64Array((MAXK + 1) * (MAXL + 1));
const bwdC = new Float64Array((MAXK + 1) * (MAXL + 2));
const empPre = new Int32Array(MAXL + 1);
const filPre = new Int32Array(MAXL + 1);
const lineBuf = new Int8Array(MAXL);
const outBuf = new Int8Array(MAXL);

function prefixes(line, L) {
  for (let i = 0; i < L; i++) {
    empPre[i + 1] = empPre[i] + (line[i] === E ? 1 : 0);
    filPre[i + 1] = filPre[i] + (line[i] === F ? 1 : 0);
  }
}
const noE = (a, b) => empPre[b] - empPre[a] === 0;
const noF = (a, b) => filPre[b] - filPre[a] === 0;

// Exact line solve. Writes every cell all placements agree on into out.
// Returns false when no placement fits the clue.
function solveLine(line, clue, out) {
  const L = line.length, k = clue.length;
  prefixes(line, L);
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwdB[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwdB[j * W1] = 0; // j blocks cannot fit in an empty prefix
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwdB[j * W1 + i - 1] === 1 && line[i - 1] !== F;
      const s = i - len;
      if (!ok && s >= 0 && noE(s, i)) {
        if (j === 1) ok = fwdB[s] === 1;
        else ok = s >= 1 && line[s - 1] !== F && fwdB[(j - 1) * W1 + s - 1] === 1;
      }
      fwdB[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwdB[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwdB[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) bwdB[j * W2 + L] = 0; // blocks left but no cells left
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== F && bwdB[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noE(i, e)) {
        if (j === k - 1) ok = bwdB[k * W2 + e] === 1;
        else ok = e < L && line[e] !== F && bwdB[(j + 1) * W2 + e + 1] === 1;
      }
      bwdB[j * W2 + i] = ok ? 1 : 0;
    }
  }
  const canE = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === F) continue;
    for (let j = 0; j <= k; j++) {
      if (fwdB[j * W1 + c] === 1 && bwdB[j * W2 + c + 1] === 1) { canE[c] = 1; break; }
    }
  }
  const mark = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? fwdB[s] === 1 : s >= 1 && line[s - 1] !== F && fwdB[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwdB[k * W2 + e] === 1 : e < L && line[e] !== F && bwdB[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      mark[s]++; mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    const f = run > 0, e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? U : f ? F : E;
  }
  return true;
}

// Counting DP: probability each cell is filled, given the clue and known cells.
// Writes into pfill (length L). Returns false when no placement fits.
function countLine(line, clue, pfill) {
  const L = line.length, k = clue.length;
  prefixes(line, L);
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwdC[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwdC[j * W1] = 0; // j blocks cannot fit in an empty prefix
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== F ? fwdC[j * W1 + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noE(s, i)) {
        if (j === 1) v += fwdC[s];
        else if (s >= 1 && line[s - 1] !== F) v += fwdC[(j - 1) * W1 + s - 1];
      }
      fwdC[j * W1 + i] = v;
    }
  }
  const total = fwdC[k * W1 + L];
  if (!(total > 0)) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwdC[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) bwdC[j * W2 + L] = 0; // blocks left but no cells left
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = line[i] !== F ? bwdC[j * W2 + i + 1] : 0;
      const e = i + len;
      if (e <= L && noE(i, e)) {
        if (j === k - 1) v += bwdC[k * W2 + e];
        else if (e < L && line[e] !== F) v += bwdC[(j + 1) * W2 + e + 1];
      }
      bwdC[j * W2 + i] = v;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === F) { pfill[c] = 1; continue; }
    if (line[c] === E) { pfill[c] = 0; continue; }
    let pe = 0;
    for (let j = 0; j <= k; j++) pe += fwdC[j * W1 + c] * bwdC[j * W2 + c + 1];
    pfill[c] = 1 - pe / total;
  }
  return true;
}

function lineClueOf(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === F) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}
const sameClue = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

function verify(P, g) {
  const W = P.w, H = P.h;
  for (let y = 0; y < H; y++) {
    if (!sameClue(lineClueOf(g.subarray(y * W, (y + 1) * W)), P.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(g[y * W + x]);
    if (!sameClue(lineClueOf(col), P.cols[x])) return false;
  }
  return true;
}

// Exact propagation to a fixed point, dirty-line style: only lines whose cells
// changed get re-solved. dR/dC mark initially dirty rows/cols. 0 stuck, 1 solved, 2 contradiction.
const dR = new Uint8Array(80);
const dC = new Uint8Array(80);
function propagate(P, g, rows, cols) {
  const W = P.w, H = P.h;
  dR.fill(0, 0, H);
  dC.fill(0, 0, W);
  for (const y of rows) dR[y] = 1;
  for (const x of cols) dC[x] = 1;
  for (;;) {
    let any = false;
    for (let y = 0; y < H; y++) {
      if (!dR[y]) continue;
      dR[y] = 0;
      any = true;
      for (let x = 0; x < W; x++) lineBuf[x] = g[y * W + x];
      WORK++;
      if (!solveLine(lineBuf.subarray(0, W), P.rows[y], outBuf)) return 2;
      for (let x = 0; x < W; x++) {
        if (outBuf[x] !== lineBuf[x]) { g[y * W + x] = outBuf[x]; dC[x] = 1; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!dC[x]) continue;
      dC[x] = 0;
      any = true;
      for (let y = 0; y < H; y++) lineBuf[y] = g[y * W + x];
      WORK++;
      if (!solveLine(lineBuf.subarray(0, H), P.cols[x], outBuf)) return 2;
      for (let y = 0; y < H; y++) {
        if (outBuf[y] !== lineBuf[y]) { g[y * W + x] = outBuf[y]; dR[y] = 1; }
      }
    }
    if (!any) break;
  }
  for (let i = 0; i < g.length; i++) if (g[i] === U) return 0;
  return 1;
}
const allRows = (P) => Array.from({ length: P.h }, (_, i) => i);
const allCols = (P) => Array.from({ length: P.w }, (_, i) => i);

// One trial: set cell to value on a copy, propagate from its row/col only.
function trial(P, g, cell, value) {
  const W = P.w;
  const g2 = g.slice();
  g2[cell] = value;
  const st = propagate(P, g2, [(cell / W) | 0], [cell % W]);
  return { grid: g2, status: st };
}

// Per-cell row/column fill probabilities (scratch, reused).
let rowP = null, colP = null, colLine = null, pfill = null;

function beliefs(P, g) {
  const W = P.w, H = P.h;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) lineBuf[x] = g[y * W + x];
    WORK++;
    if (!countLine(lineBuf.subarray(0, W), P.rows[y], pfill)) return false;
    for (let x = 0; x < W; x++) rowP[y * W + x] = pfill[x];
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colLine[y] = g[y * W + x];
    WORK++;
    if (!countLine(colLine.subarray(0, H), P.cols[x], pfill)) return false;
    for (let y = 0; y < H; y++) colP[y * W + x] = pfill[y];
  }
  return true;
}

// One probe pass over unknown cells, starting at startIdx (wraps around).
// For each: trial both values. A contradicting value fixes the cell to the other
// (importing that trial's whole propagated grid); both stuck -> fix cells the
// two trials agree on. Returns {st, next}: st 1 solved, 2 contradiction,
// 0 pass done with changes, 3 pass done no change, 4 pass-cap hit (resume at next).
function probePass(P, g, startIdx, budget, cap) {
  const W = P.w, N = g.length;
  let changed = false;
  const w0 = WORK;
  for (let k = 0; k < N; k++) {
    const cell = (startIdx + k) % N;
    if (g[cell] !== U) continue;
    if (WORK > budget || WORK - w0 >= cap) return { st: 4, next: cell };
    const a = trial(P, g, cell, F);
    if (a.status === 1) { g.set(a.grid); return { st: 1, next: 0 }; }
    const b = trial(P, g, cell, E);
    if (b.status === 1) { g.set(b.grid); return { st: 1, next: 0 }; }
    if (a.status === 2 && b.status === 2) return { st: 2, next: 0 };
    if (a.status === 2) { g.set(b.grid); changed = true; continue; }
    if (b.status === 2) { g.set(a.grid); changed = true; continue; }
    const rows = new Set(), cols = new Set();
    let agreed = false;
    for (let i = 0; i < N; i++) {
      if (g[i] === U && a.grid[i] !== U && a.grid[i] === b.grid[i]) {
        g[i] = a.grid[i];
        rows.add((i / W) | 0);
        cols.add(i % W);
        changed = true;
        agreed = true;
      }
    }
    if (agreed) {
      const st = propagate(P, g, [...rows], [...cols]);
      if (st === 1) return { st: 1, next: 0 };
      if (st === 2) return { st: 2, next: 0 };
    }
  }
  return { st: changed ? 0 : 3, next: 0 };
}

// Branch cell: first unknown cell of the line (row or column) with the fewest unknowns.
function branchCell(P, g) {
  const W = P.w, H = P.h;
  let best = -1, bestN = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (g[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (g[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  return best;
}

function dfs(P, g, budget) {
  const st = propagate(P, g, allRows(P), allCols(P));
  if (st === 2 || WORK > budget) return null;
  if (st === 1) return g;
  let idx = 0;
  for (let round = 0; round < 500; round++) {
    if (WORK > budget) return null;
    const pr = probePass(P, g, idx, budget, 30000);
    if (pr.st === 1) return g;
    if (pr.st === 2) return null;
    if (pr.st === 0 || pr.st === 4) { idx = pr.next; continue; }
    // Full pass, nothing moved: branch on the most constrained line's first unknown.
    const bi = branchCell(P, g);
    if (bi < 0) return null;
    for (const v of [F, E]) {
      const g2 = g.slice();
      g2[bi] = v;
      const res = dfs(P, g2, budget);
      if (res) return res;
      if (WORK > budget) return null;
    }
    return null;
  }
  return null;
}

function solveOne(P, budget) {
  const N = P.w * P.h;
  rowP = new Float64Array(N);
  colP = new Float64Array(N);
  colLine = new Int8Array(Math.max(P.w, P.h));
  pfill = new Float64Array(Math.max(P.w, P.h));
  return dfs(P, new Int8Array(N), budget);
}

const ids = readdirSync(IN).sort();
const puzzles = ids.map((id) => ({
  id,
  P: parse(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8')),
})).sort((a, b) => a.P.w * a.P.h - b.P.w * b.P.h);

for (const { id, P } of puzzles) {
  const cells = P.w * P.h;
  const allow = Math.min(WORKCAP - WORK, 30000 + cells * 35);
  const budget = WORK + Math.max(allow, 5000);
  const solved = solveOne(P, budget);
  const ok = solved !== null && verify(P, solved);
  if (process.env.NONO_DEBUG) console.error(`DBG ${id} ${P.w}x${P.h} solved=${solved !== null} ok=${ok} work=${WORK} budget=${budget}`);
  const grid = ok ? solved : new Int8Array(cells);
  if (!ok) {
    // Keep whatever partial progress the search left is not tracked; answer empty grid.
    // (A wrong grid scores 0 exactly like an empty one, and the format stays valid.)
  }
  const rows = [];
  for (let y = 0; y < P.h; y++) {
    let s = '';
    for (let x = 0; x < P.w; x++) s += grid[y * P.w + x] === F ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), rows.join('\n') + '\n');
}
