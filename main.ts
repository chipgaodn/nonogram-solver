// Nonogram solver: exact line solving (DP over block placements) to a fixed point,
// then single-cell probing, then depth-first search over the remaining unknowns.
// For large puzzles (60-70 a side) line solving settles almost nothing, so the
// solver first runs loopy belief propagation: each row/column factor sends
// per-cell log-odds messages computed by a weighted forward-backward DP over its
// block placements; cells both factors agree on with high confidence are fixed
// (decimation), and the reduced puzzle is finished by the exact DFS. All budgets
// are counted in work units (line solves, BP sweeps, rounds), never the wall
// clock, and all orders are fixed, so two runs write identical bytes.
//
// Input:  /input/<id>/puzzle.txt  ("W H", then H row clues, then W column clues;
//         an empty clue is "0").
// Output: /output/<id>/solution.txt  (one line per row, '#' filled, '.' empty).
// Environment: MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, else /input and /output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}

// One line solved exactly: `line` holds UNKNOWN/FILLED/EMPTY cells against `clue`.
// Writes the cells every consistent arrangement agrees on into `out`.
// Returns false when no arrangement fits (contradiction).
function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  // Prefix counts of EMPTY and FILLED, for O(1) range queries.
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
  // fwd[j][i]: blocks 0..j-1 fit in [0, i). bwd[j][i]: blocks j..k-1 fit in [i, L).
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  // canEmpty[c]: some arrangement leaves cell c empty.
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  // fillMark: difference array marking cells covered by some block placement.
  const fillMark = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

function lineClue(cells: Int8Array | number[]): number[] {
  const out: number[] = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(puzzle: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y]!)) return false;
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
    if (!same(lineClue(col), cols[x]!)) return false;
  }
  return true;
}

// Line solving to a fixed point on `grid` (changed in place).
// Returns 'solved' | 'stuck' | 'contradiction' and the line solves spent.
function lineSolve(puzzle: Puzzle, grid: Int8Array, budget: number, dirtyRows: Uint8Array | null = null, dirtyCols: Uint8Array | null = null): { status: string; work: number } {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]!; if (rowBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, rows[y]!, rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]!; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]!; if (colBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, cols[x]!, colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]!; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

// One trial: set `cell` to `value`, line-solve the affected lines only.
function trial(puzzle: Puzzle, grid: Int8Array, cell: number, value: number, budget: number): { grid: Int8Array; status: string; work: number } {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = puzzle;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[Math.floor(cell / W)] = 1;
  dc[cell % W] = 1;
  const r = lineSolve(puzzle, g, budget, dr, dc);
  return { grid: g, status: r.status, work: r.work };
}

// Probing: line solve, then try each unknown cell both ways; a value that
// contradicts is ruled out, and cells both trials agree on are set.
function probe(puzzle: Puzzle, grid: Int8Array, budget: number): { status: string; work: number } {
  let work = 0;
  let r = lineSolve(puzzle, grid, budget);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(puzzle, grid, cell, FILLED, budget - work);
      work += a.work;
      if (a.status === 'solved') { grid.set(a.grid); return { status: 'solved', work }; }
      const b = trial(puzzle, grid, cell, EMPTY, budget - work);
      work += b.work;
      if (work > budget) return { status: 'stuck', work };
      if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return { status: 'solved', work }; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      let changed = false;
      if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) { grid[i] = a.grid[i]!; changed = true; }
        }
        if (changed) {
          r = lineSolve(puzzle, grid, budget - work);
          work += r.work;
          if (r.status !== 'stuck') return { status: r.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

// Branch cell: first unknown of the line (row or column) with fewest unknowns.
function branchCell(puzzle: Puzzle, grid: Int8Array): number {
  const { width: W, height: H } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0; let first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0; let first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

// Depth-first search with probing at every node, within a line-solve budget.
// Returns the solved grid, or null. `start` is the grid to search from.
function search(puzzle: Puzzle, budget: number, start: Int8Array | null = null): Int8Array | null {
  let work = 0;
  let out = false;
  const settle = (grid: Int8Array): string => {
    const r = probe(puzzle, grid, budget - work);
    work += r.work;
    if (work > budget) out = true;
    return r.status;
  };
  const visit = (grid: Int8Array): Int8Array | null => {
    if (out) return null;
    const status = settle(grid);
    if (out || status === 'contradiction') return null;
    if (status === 'solved') return grid;
    const cell = branchCell(puzzle, grid);
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const s = visit(g);
      if (s) return s;
      if (out) return null;
    }
    return null;
  };
  return visit(start ? start.slice() : new Int8Array(puzzle.width * puzzle.height));
}

// ---- Belief propagation over the grid ----
// Weighted line marginals: for one line, given per-cell prior log-odds `a` (from
// the other factor), the posterior P(cell filled) over all clue-consistent
// arrangements, weighted by the priors. Linear domain; priors are clamped to
// |a| <= 10 so the DP values stay far from overflow. Returns null when no
// arrangement fits the fixed cells. `msg` is the extrinsic log-odds:
// logit(marg) - a, clamped to [-30, 30].
function weightedMarginals(line: Int8Array, clue: number[], a: Float64Array): { marg: Float64Array; msg: Float64Array } | null {
  const L = line.length;
  const k = clue.length;
  const e = new Float64Array(L);
  const f = new Float64Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) { e[c] = 0; f[c] = 1; }
    else if (line[c] === EMPTY) { e[c] = 1; f[c] = 0; }
    else {
      const ac = a[c]! > 10 ? 10 : a[c]! < -10 ? -10 : a[c]!;
      e[c] = 1; f[c] = Math.exp(ac);
    }
  }
  const blockW = (s: number, len: number): number => {
    let w = 1;
    for (let t = s; t < s + len; t++) { w *= f[t]!; if (w === 0) return 0; }
    return w;
  };
  const W1 = L + 1;
  const fwd = new Float64Array((k + 1) * W1);
  fwd[0] = 1;
  for (let i = 1; i <= L; i++) fwd[i] = fwd[i - 1]! * e[i - 1]!;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    for (let i = 1; i <= L; i++) {
      let v = fwd[base + i - 1]! * e[i - 1]!;
      const s = i - len;
      if (s >= 0) {
        if (j === 1) v += fwd[s]! * blockW(s, len);
        else if (s >= 1) v += fwd[(j - 1) * W1 + s - 1]! * e[s - 1]! * blockW(s, len);
      }
      fwd[base + i] = v;
    }
  }
  const Z = fwd[k * W1 + L]!;
  if (Z === 0) return null;
  const W2 = L + 2;
  const bwd = new Float64Array((k + 1) * W2);
  bwd[k * W2 + L] = 1;
  for (let i = L - 1; i >= 0; i--) bwd[k * W2 + i] = bwd[k * W2 + i + 1]! * e[i]!;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = bwd[base + i + 1]! * e[i]!;
      const en = i + len;
      if (en <= L) {
        if (j === k - 1) v += bwd[k * W2 + en]! * blockW(i, len);
        else if (en < L) v += bwd[(j + 1) * W2 + en + 1]! * e[en]! * blockW(i, len);
      }
      bwd[base + i] = v;
    }
  }
  const marg = new Float64Array(L);
  const msg = new Float64Array(L);
  const invZ = 1 / Z;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) { marg[c] = 1; msg[c] = 30; continue; }
    if (line[c] === EMPTY) { marg[c] = 0; msg[c] = -30; continue; }
    // P(empty at c) = sum_j fwd[j][c] * e[c] * bwd[j][c+1] / Z; P(filled) = 1 - that.
    let pEmpty = 0;
    for (let j = 0; j <= k; j++) pEmpty += fwd[j * W1 + c]! * bwd[j * W2 + c + 1]!;
    pEmpty *= e[c]! * invZ;
    let p = 1 - pEmpty;
    if (p < 0) p = 0;
    if (p > 1) p = 1;
    marg[c] = p;
    let lg: number;
    if (p <= 0) lg = -30;
    else if (p >= 1) lg = 30;
    else lg = Math.log(p / (1 - p)) - a[c]!;
    msg[c] = lg > 30 ? 30 : lg < -30 ? -30 : lg;
  }
  return { marg, msg };
}

// One BP run: `sweeps` passes of rows-then-columns message updates with damping
// `alpha`. Messages start at 0. Returns false when a line has no consistent
// arrangement (contradiction).
function runBP(puzzle: Puzzle, grid: Int8Array, rowMsg: Float64Array, colMsg: Float64Array, sweeps: number, alpha: number): boolean {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const aRow = new Float64Array(W);
  const aCol = new Float64Array(H);
  for (let s = 0; s < sweeps; s++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]!; aRow[x] = colMsg[y * W + x]!; }
      const r = weightedMarginals(rowBuf.subarray(0, W), rows[y]!, aRow);
      if (!r) return false;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] !== UNKNOWN) continue;
        rowMsg[y * W + x]! += alpha * (r.msg[x]! - rowMsg[y * W + x]!);
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]!; aCol[y] = rowMsg[y * W + x]!; }
      const r = weightedMarginals(colBuf.subarray(0, H), cols[x]!, aCol);
      if (!r) return false;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] !== UNKNOWN) continue;
        colMsg[y * W + x]! += alpha * (r.msg[y]! - colMsg[y * W + x]!);
      }
    }
  }
  return true;
}

function countUnknown(grid: Int8Array): number {
  let u = 0;
  for (const c of grid) if (c === UNKNOWN) u++;
  return u;
}

// BP decimation: loop { BP -> fix the most confident cells -> line-solve }.
// Keeps the best (fewest unknowns) non-contradictory grid seen. Returns it and
// the final status ('solved' | 'stuck' | 'contradiction').
const BP_THR_LOGIT = Math.log(0.999 / 0.001);
const BP_BATCH = 100;
const BP_SWEEPS = 12;
const BP_ALPHA = 0.5;
const BP_MAX_ROUNDS = 40;
function bpDecimate(puzzle: Puzzle, grid: Int8Array): { grid: Int8Array; status: string } {
  const { width: W, height: H } = puzzle;
  let status = lineSolve(puzzle, grid, 1000000).status;
  let best = grid.slice();
  let bestUnk = countUnknown(grid);
  for (let round = 0; round < BP_MAX_ROUNDS && status === 'stuck'; round++) {
    const rowMsg = new Float64Array(W * H);
    const colMsg = new Float64Array(W * H);
    if (!runBP(puzzle, grid, rowMsg, colMsg, BP_SWEEPS, BP_ALPHA)) return { grid: best, status: 'contradiction' };
    const cand: [number, number, number][] = [];
    for (let i = 0; i < W * H; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const b = rowMsg[i]! + colMsg[i]!;
      if (Math.abs(b) < BP_THR_LOGIT) continue;
      cand.push([Math.abs(b), i, b > 0 ? FILLED : EMPTY]);
    }
    if (cand.length === 0) return { grid: best, status: 'stuck' };
    cand.sort((a, b) => b[0] - a[0]);
    const take = cand.slice(0, BP_BATCH);
    for (const [, i, v] of take) grid[i] = v;
    status = lineSolve(puzzle, grid, 1000000).status;
    const unk = countUnknown(grid);
    if (status === 'stuck' && unk < bestUnk) { best = grid.slice(); bestUnk = unk; }
  }
  return { grid: status === 'solved' ? grid : best, status };
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// Work budgets (line solves), split by puzzle size so the whole set stays
// far inside the 60 s wall. Small puzzles get a modest budget (they solve
// fast); large ones get BP decimation plus a bounded DFS. All deterministic.
const BUDGET_SMALL = 150000;
const BUDGET_LARGE_DFS = 100000;

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  let grid: Int8Array;
  if (puzzle.width * puzzle.height <= 2500) {
    const solved = search(puzzle, BUDGET_SMALL);
    if (solved) {
      grid = solved;
    } else {
      // Unsolved: answer with the line-solved partial grid (unknowns empty).
      grid = new Int8Array(puzzle.width * puzzle.height);
      lineSolve(puzzle, grid, BUDGET_SMALL);
    }
  } else {
    const dec = bpDecimate(puzzle, new Int8Array(puzzle.width * puzzle.height));
    if (dec.status === 'solved') {
      grid = dec.grid;
    } else {
      const solved = search(puzzle, BUDGET_LARGE_DFS, dec.grid);
      if (solved) {
        grid = solved;
      } else {
        // Unsolved: answer with the line-solved partial grid (unknowns empty).
        grid = new Int8Array(puzzle.width * puzzle.height);
        lineSolve(puzzle, grid, BUDGET_SMALL);
      }
    }
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
