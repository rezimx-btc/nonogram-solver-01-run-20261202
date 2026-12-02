// Nonogram solver — make.fun nonogram-solver-01-run-20261202.
//
// How it works, in three layers:
//
// 1. Exact line reasoning. Every row and column is solved on its own with a
//    forward/backward dynamic program over its clue: the DP tells which cells
//    are forced filled, forced empty, or still free, and whether the line
//    contradicts its clue at all. Repeating that over all lines to a fixed
//    point is classical line solving; the generated puzzles are built so it
//    stalls almost immediately (a random planted grid leaves every line with
//    hundreds of legal placements), so the solver needs the next two layers.
//
// 2. Belief propagation + agreement decimation. Each line is also a soft
//    factor: a weighted forward/backward DP turns the perpendicular
//    direction's per-cell fill probabilities into posterior marginals for
//    this line. Iterating rows and columns (damped, warm-started) sharpens
//    the per-cell beliefs. A cell is then fixed only when the row belief and
//    the column belief AGREE strongly (both far above, or both far below,
//    one half) — the weaker of the two decides how certain we are, which
//    keeps overconfident single-direction beliefs from poisoning the grid.
//    Fixed cells are applied in small batches behind checkpoints; a batch
//    that contradicts is halved and retried, and a single cell whose likely
//    value contradicts is forced to its other value, so a wrong guess is
//    repaired instead of sinking the puzzle.
//
// 3. Depth-first search as a safety net. Whatever decimation leaves behind
//    is finished by iterative search that branches on whole placements of
//    the most constrained line, or on the single most certain cell by
//    combined belief, trying the likely value first. Single-cell probing
//    (try a cell both ways with propagation) runs at every node, so most
//    wrong branches die before they are explored.
//
// Everything is deterministic: no clock, no randomness, every budget a
// deterministic work counter (line DP calls and search nodes), so two runs
// on the same input produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Env-gated stderr diagnostics. They never touch the solver's decisions
// or its outputs, so solution.txt stays byte-identical with or without.
const DEBUG = process.env.MAKEFUN_DEBUG === '1';
function dbg(...args: unknown[]): void {
  if (DEBUG) console.error(...args);
}

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const raw = text.trim().split('\n');
  const [w, h] = raw[0].trim().split(/\s+/).map(Number);
  const clue = (line: string): number[] =>
    line.trim() === '0' ? [] : line.trim().split(/\s+/).map(Number);
  const rows: number[][] = [];
  for (let y = 0; y < h; y++) rows.push(clue(raw[1 + y]));
  const cols: number[][] = [];
  for (let x = 0; x < w; x++) cols.push(clue(raw[1 + h + x]));
  return { width: w, height: h, rows, cols };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

// One line's placement problem, solved by two DP tables:
//   fwd[j][i] — the first j blocks fit inside cells [0, i)
//   bwd[j][i] — blocks j..k-1 fit inside cells [i, L)
// Both tables are recomputed from scratch on every call (they are scratch
// space shared by the whole solver, so stale values from a previous line
// would silently corrupt the next one — the tables are zeroed first).
class LineTables {
  fwd: Uint8Array;
  bwd: Uint8Array;
  cnt: Int32Array;
  fwdW: Float64Array;
  bwdW: Float64Array;
  fillCount: Float64Array;
  wFill: Float64Array;
  wEmpty: Float64Array;
  canBeEmpty: Uint8Array;
  fillSpan: Int32Array;
  preEmpty: Int32Array;
  preFill: Int32Array;
  starts: Int32Array;
  place: Int8Array;
  work: Int32Array;
  lineBuf: Int8Array;
  outBuf: Int8Array;

  constructor(maxLen: number, maxBlocks: number) {
    const n = (maxBlocks + 1) * (maxLen + 1);
    this.fwd = new Uint8Array(n);
    this.bwd = new Uint8Array(n);
    this.cnt = new Int32Array(n);
    this.fwdW = new Float64Array(n);
    this.bwdW = new Float64Array(n);
    this.fillCount = new Float64Array(maxLen);
    this.wFill = new Float64Array(maxLen);
    this.wEmpty = new Float64Array(maxLen);
    this.canBeEmpty = new Uint8Array(maxLen);
    this.fillSpan = new Int32Array(maxLen + 1);
    this.preEmpty = new Int32Array(maxLen + 1);
    this.preFill = new Int32Array(maxLen + 1);
    this.starts = new Int32Array(maxBlocks);
    this.place = new Int8Array(maxLen);
    this.work = new Int32Array(1);
    this.lineBuf = new Int8Array(maxLen);
    this.outBuf = new Int8Array(maxLen);
  }
}

class Solver {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
  t: LineTables;
  // Belief propagation state (warm-started across rounds).
  rowBelief: Float64Array;
  colBelief: Float64Array;
  belief: Float64Array;
  // Deterministic budgets, shared by every layer.
  nodes: number;
  nodeCap: number;
  workDone: number;
  workCap: number;
  exhausted: boolean;
  // Last node count at which beliefs were refreshed (search only).
  lastBPNode: number;

  constructor(p: Puzzle, nodeCap: number, workCap: number) {
    this.w = p.width;
    this.h = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    let maxBlocks = 0;
    for (const c of p.rows) maxBlocks = Math.max(maxBlocks, c.length);
    for (const c of p.cols) maxBlocks = Math.max(maxBlocks, c.length);
    this.t = new LineTables(Math.max(p.width, p.height), maxBlocks);
    const cells = p.width * p.height;
    this.rowBelief = new Float64Array(cells).fill(0.5);
    this.colBelief = new Float64Array(cells).fill(0.5);
    this.belief = new Float64Array(cells).fill(0.5);
    this.nodes = 0;
    this.nodeCap = nodeCap;
    this.workDone = 0;
    this.workCap = workCap;
    this.exhausted = false;
    this.lastBPNode = 0;
  }

  // Pick the branch cell from the combined belief-propagation beliefs:
  // the unknown cell whose belief is furthest from one half. Exact
  // single-line marginals are nearly flat on the big generated grids
  // (hundreds of placements a line), so they carry almost no signal
  // there; the cross-line beliefs do. Returns null when the beliefs
  // are flat everywhere (the caller falls back to exact marginals).
  private pickCellByBelief(grid: Int8Array): { cell: number; val: number } | null {
    let bestCell = -1;
    let bestCert = 0.02;
    let bestVal = EMPTY;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const cert = Math.abs(this.belief[i] - 0.5);
      if (cert > bestCert) {
        bestCert = cert;
        bestCell = i;
        bestVal = this.belief[i] > 0.5 ? FILLED : EMPTY;
      }
    }
    if (bestCell < 0) return null;
    return { cell: bestCell, val: bestVal };
  }

  // Score one line placement by the current beliefs: the log-likelihood
  // of its filled/empty cells over the line's still-unknown cells
  // (already-known cells contribute the same to every placement).
  // Higher is more likely; placements are tried in that order.
  private placementScore(
    grid: Int8Array,
    br: { isRow: boolean; idx: number; count: number },
    p: Int8Array,
  ): number {
    const clamp = (v: number): number => (v < 0.001 ? 0.001 : v > 0.999 ? 0.999 : v);
    let s = 0;
    if (br.isRow) {
      for (let x = 0; x < this.w; x++) {
        if (grid[br.idx * this.w + x] !== UNKNOWN) continue;
        const b = clamp(this.belief[br.idx * this.w + x]);
        s += p[x] === FILLED ? Math.log(b) : Math.log(1 - b);
      }
    } else {
      for (let y = 0; y < this.h; y++) {
        if (grid[y * this.w + br.idx] !== UNKNOWN) continue;
        const b = clamp(this.belief[y * this.w + br.idx]);
        s += p[y] === FILLED ? Math.log(b) : Math.log(1 - b);
      }
    }
    return s;
  }

  // Prefix counts of EMPTY / FILLED over the current line buffer.
  private prefix(line: Int8Array, len: number): void {
    const pe = this.t.preEmpty;
    const pf = this.t.preFill;
    pe[0] = 0;
    pf[0] = 0;
    for (let i = 0; i < len; i++) {
      pe[i + 1] = pe[i] + (line[i] === EMPTY ? 1 : 0);
      pf[i + 1] = pf[i] + (line[i] === FILLED ? 1 : 0);
    }
  }

  private emptyBetween(a: number, b: number): boolean {
    return this.t.preEmpty[b] - this.t.preEmpty[a] === 0;
  }

  private filledBetween(a: number, b: number): boolean {
    return this.t.preFill[b] - this.t.preFill[a] === 0;
  }

  // Fill fwd/bwd for one line. Returns false when no placement fits.
  // After the call, fwd/bwd hold the tables the other helpers consume.
  private solveLineDP(line: Int8Array, clue: number[]): boolean {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const fwd = this.t.fwd;
    const bwd = this.t.bwd;
    fwd.fill(0);
    bwd.fill(0);
    this.prefix(line, L);
    for (let i = 0; i <= L; i++) fwd[i] = this.filledBetween(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        if (!ok) {
          const s = i - len;
          if (s >= 0 && this.emptyBetween(s, i)) {
            if (j === 1) ok = fwd[s] === 1;
            else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
          }
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W + L] !== 1) return false;
    for (let i = 0; i <= L; i++) bwd[k * W + i] = this.filledBetween(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W;
      const next = (j + 1) * W;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        if (!ok) {
          const e = i + len;
          if (e <= L && this.emptyBetween(i, e)) {
            if (j === k - 1) ok = bwd[k * W + e] === 1;
            else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
          }
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    return true;
  }

  // Write the line's forced cells into out (same length as the line).
  // Returns false when the line contradicts its clue.
  private forcedCells(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    if (!this.solveLineDP(line, clue)) return false;
    const fwd = this.t.fwd;
    const bwd = this.t.bwd;
    const canEmpty = this.t.canBeEmpty;
    canEmpty.fill(0, 0, L);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    const span = this.t.fillSpan;
    span.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!this.emptyBetween(s, s + len)) continue;
        const left =
          j === 0
            ? fwd[s] === 1
            : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? bwd[k * W + e] === 1
            : e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
        if (!right) continue;
        span[s]++;
        span[e]--;
      }
    }
    let running = 0;
    for (let c = 0; c < L; c++) {
      running += span[c];
      const filledPossible = running > 0;
      const emptyPossible = canEmpty[c] === 1;
      if (line[c] === FILLED) {
        out[c] = FILLED;
        if (!filledPossible) return false;
      } else if (line[c] === EMPTY) {
        out[c] = EMPTY;
        if (!emptyPossible) return false;
      } else {
        if (!filledPossible && !emptyPossible) return false;
        out[c] = filledPossible && emptyPossible ? UNKNOWN : filledPossible ? FILLED : EMPTY;
      }
    }
    return true;
  }

  // How many placements a line has, capped at cap + 1 (so a huge count is
  // reported cheaply as "more than cap").
  private placementCount(line: Int8Array, clue: number[], cap: number): number {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const limit = cap + 1;
    const cnt = this.t.cnt;
    cnt.fill(0);
    this.prefix(line, L);
    for (let i = 0; i <= L; i++) cnt[i] = this.filledBetween(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let v = 0;
        if (line[i - 1] !== FILLED) v += cnt[base + i - 1];
        const s = i - len;
        if (s >= 0 && this.emptyBetween(s, i)) {
          if (j === 1) v += cnt[s];
          else if (s >= 1 && line[s - 1] !== FILLED) v += cnt[prev + s - 1];
        }
        cnt[base + i] = v > limit ? limit : v;
      }
    }
    return cnt[k * W + L];
  }

  // Exact placement marginals of one line, in float64 (placement counts
  // overflow integers fast). Returns the total placement count (0 = the
  // line contradicts its clue) and fills fillCount[c] with the number of
  // placements in which cell c is filled, so fillCount[c] / total is the
  // exact single-line probability that cell c is filled.
  private exactMarginals(line: Int8Array, clue: number[]): number {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    if (!this.solveLineDP(line, clue)) return 0;
    const fc = this.t.fwdW;
    const bc = this.t.bwdW;
    for (let i = 0; i <= L; i++) fc[i] = this.filledBetween(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let v = 0;
        if (line[i - 1] !== FILLED) v += fc[base + i - 1];
        const s = i - len;
        if (s >= 0 && this.emptyBetween(s, i)) {
          if (j === 1) v += fc[s];
          else if (s >= 1 && line[s - 1] !== FILLED) v += fc[prev + s - 1];
        }
        fc[base + i] = v;
      }
    }
    const total = fc[k * W + L];
    if (total <= 0) return 0;
    for (let i = 0; i <= L; i++) bc[k * W + i] = this.filledBetween(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W;
      const next = (j + 1) * W;
      for (let i = L - 1; i >= 0; i--) {
        let v = 0;
        if (line[i] !== FILLED) v += bc[base + i + 1];
        const e = i + len;
        if (e <= L && this.emptyBetween(i, e)) {
          if (j === k - 1) v += bc[k * W + e];
          else if (e < L && line[e] !== FILLED) v += bc[next + e + 1];
        }
        bc[base + i] = v;
      }
    }
    const fill = this.t.fillCount;
    fill.fill(0, 0, L);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!this.emptyBetween(s, s + len)) continue;
        let left: number;
        if (j === 0) left = this.filledBetween(0, s) ? 1 : 0;
        else left = s >= 1 && line[s - 1] !== FILLED ? fc[j * W + s - 1] : 0;
        if (left === 0) continue;
        const e = s + len;
        let right: number;
        if (j === k - 1) right = this.filledBetween(e, L) ? 1 : 0;
        else right = e < L && line[e] !== FILLED ? bc[(j + 1) * W + e + 1] : 0;
        if (right === 0) continue;
        const weight = left * right;
        for (let c = s; c < e; c++) fill[c] += weight;
      }
    }
    return total;
  }

  // Weighted line marginals — the belief-propagation factor update.
  // Given per-cell fill probabilities q from the perpendicular direction,
  // the posterior P(cell filled) for this line alone is written into out.
  // Known cells are deterministic (weight 1 for their value, 0 for the
  // other); unknown cells weigh q[i] when filled and 1 - q[i] when empty.
  // Returns the total placement weight (0 = the line contradicts its clue
  // under these weights, in which case the line is left out of this BP
  // round instead of poisoning the beliefs).
  private weightedMarginals(
    line: Int8Array,
    clue: number[],
    q: Float64Array,
    out: Float64Array,
  ): number {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const wF = this.t.wFill;
    const wE = this.t.wEmpty;
    for (let i = 0; i < L; i++) {
      if (line[i] === FILLED) {
        wF[i] = 1;
        wE[i] = 0;
      } else if (line[i] === EMPTY) {
        wF[i] = 0;
        wE[i] = 1;
      } else {
        const qq = q[i] < 0.01 ? 0.01 : q[i] > 0.99 ? 0.99 : q[i];
        wF[i] = qq;
        wE[i] = 1 - qq;
      }
    }
    const FW = this.t.fwdW;
    const BW = this.t.bwdW;
    FW[0] = 1;
    for (let i = 1; i <= L; i++) FW[i] = FW[i - 1] * wE[i - 1];
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      FW[base] = 0;
      for (let i = 1; i <= L; i++) {
        let v = FW[base + i - 1] * wE[i - 1];
        const s = i - len;
        if (s >= 0) {
          let prod = 1;
          let fillable = true;
          for (let c = s; c < i; c++) {
            if (wF[c] === 0) {
              fillable = false;
              break;
            }
            prod *= wF[c];
          }
          if (fillable) {
            if (j === 1) v += FW[s] * prod;
            else if (s >= 1) v += FW[prev + s - 1] * wE[s - 1] * prod;
          }
        }
        FW[base + i] = v;
      }
    }
    const total = FW[k * W + L];
    if (!(total > 0)) return 0;
    BW[k * W + L] = 1;
    for (let i = L - 1; i >= 0; i--) BW[k * W + i] = BW[k * W + i + 1] * wE[i];
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W;
      const next = (j + 1) * W;
      BW[base + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let v = BW[base + i + 1] * wE[i];
        const e = i + len;
        if (e <= L) {
          let prod = 1;
          let fillable = true;
          for (let c = i; c < e; c++) {
            if (wF[c] === 0) {
              fillable = false;
              break;
            }
            prod *= wF[c];
          }
          if (fillable) {
            if (j === k - 1) v += BW[k * W + e] * prod;
            else if (e < L) v += BW[next + e + 1] * wE[e] * prod;
          }
        }
        BW[base + i] = v;
      }
    }
    out.fill(0, 0, L);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        let prod = 1;
        let fillable = true;
        for (let c = s; c < s + len; c++) {
          if (wF[c] === 0) {
            fillable = false;
            break;
          }
          prod *= wF[c];
        }
        if (!fillable) continue;
        const e = s + len;
        let left: number;
        if (j === 0) left = FW[s];
        else {
          if (s < 1) continue;
          left = FW[j * W + s - 1] * wE[s - 1];
        }
        if (left === 0) continue;
        let right: number;
        if (j === k - 1) right = BW[k * W + e];
        else {
          if (e >= L) continue;
          right = BW[(j + 1) * W + e + 1] * wE[e];
        }
        if (right === 0) continue;
        const weight = left * prod * right;
        for (let c = s; c < e; c++) out[c] += weight;
      }
    }
    for (let c = 0; c < L; c++) out[c] /= total;
    return total;
  }

  // One belief-propagation sweep: rows absorb the column beliefs, then
  // columns absorb the row beliefs, each damped halfway toward the new
  // posterior so the iteration stays stable. Beliefs are warm-started —
  // they persist between decimation rounds, so later sweeps are cheap
  // refinements. After the sweeps, this.belief holds the combined
  // row-times-column odds per cell (known cells take their grid value).
  private runBeliefPropagation(grid: Int8Array, rounds: number): void {
    const w = this.w;
    const h = this.h;
    const q = new Float64Array(Math.max(w, h));
    const post = new Float64Array(Math.max(w, h));
    const clamp = (p: number): number => (p < 0.001 ? 0.001 : p > 0.999 ? 0.999 : p);
    for (let it = 0; it < rounds; it++) {
      for (let y = 0; y < h; y++) {
        let unknown = 0;
        for (let x = 0; x < w; x++) {
          this.t.lineBuf[x] = grid[y * w + x];
          q[x] = this.colBelief[y * w + x];
          if (this.t.lineBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        const sub = this.t.lineBuf.subarray(0, w);
        if (this.weightedMarginals(sub, this.rows[y], q, post) <= 0) continue;
        for (let x = 0; x < w; x++) {
          if (grid[y * w + x] === UNKNOWN) {
            this.rowBelief[y * w + x] = 0.5 * this.rowBelief[y * w + x] + 0.5 * post[x];
          }
        }
      }
      for (let x = 0; x < w; x++) {
        let unknown = 0;
        for (let y = 0; y < h; y++) {
          this.t.lineBuf[y] = grid[y * w + x];
          q[y] = this.rowBelief[y * w + x];
          if (this.t.lineBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        const sub = this.t.lineBuf.subarray(0, h);
        if (this.weightedMarginals(sub, this.cols[x], q, post) <= 0) continue;
        for (let y = 0; y < h; y++) {
          if (grid[y * w + x] === UNKNOWN) {
            this.colBelief[y * w + x] = 0.5 * this.colBelief[y * w + x] + 0.5 * post[y];
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === FILLED) this.belief[i] = 1;
      else if (grid[i] === EMPTY) this.belief[i] = 0;
      else {
        const pr = clamp(this.rowBelief[i]);
        const pc = clamp(this.colBelief[i]);
        const odds = (pr / (1 - pr)) * (pc / (1 - pc));
        this.belief[i] = odds / (1 + odds);
      }
    }
  }

  // Does one fully-known line satisfy its clue?
  private lineSatisfied(grid: Int8Array, idx: number, isRow: boolean, clue: number[]): boolean {
    const n = isRow ? this.w : this.h;
    let bi = 0;
    let run = 0;
    for (let i = 0; i < n; i++) {
      const v = isRow ? grid[idx * this.w + i] : grid[i * this.w + idx];
      if (v === FILLED) run++;
      else if (run > 0) {
        if (bi >= clue.length || clue[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
    if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
    }
    return bi === clue.length;
  }

  private verify(grid: Int8Array): boolean {
    for (let y = 0; y < this.h; y++) if (!this.lineSatisfied(grid, y, true, this.rows[y])) return false;
    for (let x = 0; x < this.w; x++) if (!this.lineSatisfied(grid, x, false, this.cols[x])) return false;
    return true;
  }

  // Line solving to a fixed point. Returns 0 on contradiction, 1 when
  // stuck with unknown cells left, 2 when solved. Only dirty lines are
  // (re)processed; a line that changes flags the crossing lines dirty.
  // Every line processed spends one unit of the deterministic work budget;
  // passing the budget stops the solver cleanly (exhausted) instead of
  // running past the wall clock.
  private propagate(grid: Int8Array, dirtyR: Uint8Array, dirtyC: Uint8Array): number {
    const w = this.w;
    const h = this.h;
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < h; y++) {
        if (dirtyR[y] === 0) continue;
        dirtyR[y] = 0;
        if (++this.workDone > this.workCap) {
          this.exhausted = true;
          return 1;
        }
        let unknown = 0;
        for (let x = 0; x < w; x++) {
          const v = grid[y * w + x];
          this.t.lineBuf[x] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        const sub = this.t.lineBuf.subarray(0, w);
        const out = this.t.outBuf.subarray(0, w);
        if (!this.forcedCells(sub, this.rows[y], out)) return 0;
        for (let x = 0; x < w; x++) {
          if (out[x] !== sub[x]) {
            grid[y * w + x] = out[x];
            dirtyC[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < w; x++) {
        if (dirtyC[x] === 0) continue;
        dirtyC[x] = 0;
        if (++this.workDone > this.workCap) {
          this.exhausted = true;
          return 1;
        }
        let unknown = 0;
        for (let y = 0; y < h; y++) {
          const v = grid[y * w + x];
          this.t.lineBuf[y] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        const sub = this.t.lineBuf.subarray(0, h);
        const out = this.t.outBuf.subarray(0, h);
        if (!this.forcedCells(sub, this.cols[x], out)) return 0;
        for (let y = 0; y < h; y++) {
          if (out[y] !== sub[y]) {
            grid[y * w + x] = out[y];
            dirtyR[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 1;
    return this.verify(grid) ? 2 : 0;
  }

  // The unknown line with the fewest placements (count capped at 129),
  // looked at over the 12 lines with the fewest unknown cells.
  private mostConstrained(grid: Int8Array): { isRow: boolean; idx: number; count: number } | null {
    const w = this.w;
    const h = this.h;
    const cands: { isRow: boolean; idx: number; unk: number }[] = [];
    for (let y = 0; y < h; y++) {
      let unk = 0;
      for (let x = 0; x < w; x++) if (grid[y * w + x] === UNKNOWN) unk++;
      if (unk > 0) cands.push({ isRow: true, idx: y, unk });
    }
    for (let x = 0; x < w; x++) {
      let unk = 0;
      for (let y = 0; y < h; y++) if (grid[y * w + x] === UNKNOWN) unk++;
      if (unk > 0) cands.push({ isRow: false, idx: x, unk });
    }
    if (cands.length === 0) return null;
    cands.sort((a, b) => a.unk - b.unk);
    let best: { isRow: boolean; idx: number; count: number } | null = null;
    const limit = Math.min(cands.length, 12);
    for (let ci = 0; ci < limit; ci++) {
      const c = cands[ci];
      const L = c.isRow ? w : h;
      for (let i = 0; i < L; i++) {
        this.t.lineBuf[i] = c.isRow ? grid[c.idx * w + i] : grid[i * w + c.idx];
      }
      const sub = this.t.lineBuf.subarray(0, L);
      const count = this.placementCount(sub, c.isRow ? this.rows[c.idx] : this.cols[c.idx], 129);
      if (best === null || count < best.count) {
        best = { isRow: c.isRow, idx: c.idx, count };
        if (count <= 2) break;
      }
    }
    return best;
  }

  // Enumerate one line's placements in deterministic leftmost-first
  // order. solveLineDP must have run for this line just before, so the
  // backward table is current. cb receives the shared placement buffer:
  // copy it before the next call.
  private enumPlacements(
    line: Int8Array,
    clue: number[],
    limit: number,
    cb: (p: Int8Array) => void,
  ): number {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const bwd = this.t.bwd;
    let produced = 0;
    const place = this.t.place;
    const starts = this.t.starts;
    const rec = (j: number, i: number): void => {
      if (produced >= limit) return;
      if (j === k) {
        if (bwd[k * W + i] !== 1) return;
        place.fill(EMPTY, 0, L);
        for (let b = 0; b < k; b++) {
          const s = starts[b];
          for (let c = s; c < s + clue[b]; c++) place[c] = FILLED;
        }
        produced++;
        cb(place);
        return;
      }
      if (i >= L) return;
      const len = clue[j];
      const e = i + len;
      if (e <= L && this.emptyBetween(i, e)) {
        let ok: boolean;
        if (j === k - 1) ok = bwd[k * W + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
        if (ok) {
          starts[j] = i;
          rec(j + 1, j === k - 1 ? e : e + 1);
          if (produced >= limit) return;
        }
      }
      if (line[i] !== FILLED && bwd[j * W + i + 1] === 1) rec(j, i + 1);
    };
    rec(0, 0);
    return produced;
  }

  private applyPlacement(
    grid: Int8Array,
    br: { isRow: boolean; idx: number; count: number },
    p: Int8Array,
  ): void {
    const w = this.w;
    if (br.isRow) {
      for (let x = 0; x < w; x++) if (grid[br.idx * w + x] === UNKNOWN) grid[br.idx * w + x] = p[x];
    } else {
      for (let y = 0; y < this.h; y++) if (grid[y * w + br.idx] === UNKNOWN) grid[y * w + br.idx] = p[y];
    }
  }

  // Dirty lines for a line-placement branch: only the crossing lines of
  // the cells the placement actually fills in (the branched line itself
  // is complete afterwards and needs no re-solving).
  private dirtyForPlacement(
    grid: Int8Array,
    br: { isRow: boolean; idx: number; count: number },
  ): { dR: Uint8Array; dC: Uint8Array } {
    const dR = new Uint8Array(this.h);
    const dC = new Uint8Array(this.w);
    if (br.isRow) {
      for (let x = 0; x < this.w; x++) if (grid[br.idx * this.w + x] === UNKNOWN) dC[x] = 1;
    } else {
      for (let y = 0; y < this.h; y++) if (grid[y * this.w + br.idx] === UNKNOWN) dR[y] = 1;
    }
    return { dR, dC };
  }

  // Line-placement probing on the most constrained line: try each of its
  // placements with propagation and keep whatever all surviving branches
  // agree on. Returns 2 solved, 0 contradiction, 1 progress, -1 no
  // progress. Mutates the grid in place.
  private probeLine(grid: Int8Array): number {
    const br = this.mostConstrained(grid);
    if (br === null || br.count < 2 || br.count > 24) return -1;
    const L = br.isRow ? this.w : this.h;
    for (let i = 0; i < L; i++) {
      this.t.lineBuf[i] = br.isRow ? grid[br.idx * this.w + i] : grid[i * this.w + br.idx];
    }
    const sub = this.t.lineBuf.subarray(0, L);
    const clue = br.isRow ? this.rows[br.idx] : this.cols[br.idx];
    if (!this.solveLineDP(sub, clue)) return 0;
    const placements: Int8Array[] = [];
    this.enumPlacements(sub, clue, 24, (p) => {
      placements.push(p.slice(0, L));
    });
    if (placements.length === 0) return 0;
    const alive: Int8Array[] = [];
    for (const p of placements) {
      const g2 = grid.slice();
      const { dR, dC } = this.dirtyForPlacement(g2, br);
      this.applyPlacement(g2, br, p);
      const st = this.propagate(g2, dR, dC);
      if (this.exhausted) return -1;
      if (st === 2) {
        grid.set(g2);
        return 2;
      }
      if (st === 0) continue;
      alive.push(g2);
    }
    if (alive.length === 0) return 0;
    if (alive.length === 1) {
      grid.set(alive[0]);
      return 1;
    }
    let changed = false;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const v = alive[0][i];
      if (v === UNKNOWN) continue;
      let all = true;
      for (let a = 1; a < alive.length; a++) {
        if (alive[a][i] !== v) {
          all = false;
          break;
        }
      }
      if (all) {
        grid[i] = v;
        changed = true;
      }
    }
    return changed ? 1 : -1;
  }

  // Pick the branch cell from exact single-line marginals: the most
  // certain unknown cell over the six lines with the fewest unknowns,
  // cross-checked with the perpendicular line's marginals and combined
  // as odds. Returns the cell and its likely value.
  private pickCellByMarginals(grid: Int8Array): { cell: number; val: number } | null {
    const w = this.w;
    const h = this.h;
    const cands: { isRow: boolean; idx: number; unk: number }[] = [];
    for (let y = 0; y < h; y++) {
      let unk = 0;
      for (let x = 0; x < w; x++) if (grid[y * w + x] === UNKNOWN) unk++;
      if (unk > 0) cands.push({ isRow: true, idx: y, unk });
    }
    for (let x = 0; x < w; x++) {
      let unk = 0;
      for (let y = 0; y < h; y++) if (grid[y * w + x] === UNKNOWN) unk++;
      if (unk > 0) cands.push({ isRow: false, idx: x, unk });
    }
    if (cands.length === 0) return null;
    cands.sort((a, b) => a.unk - b.unk);
    type Cand = { cell: number; isRow: boolean; idx: number; pos: number; p: number; cert: number };
    const top: Cand[] = [];
    const limit = Math.min(cands.length, 6);
    for (let ci = 0; ci < limit; ci++) {
      const c = cands[ci];
      const L = c.isRow ? w : h;
      for (let i = 0; i < L; i++) {
        this.t.lineBuf[i] = c.isRow ? grid[c.idx * w + i] : grid[i * w + c.idx];
      }
      const sub = this.t.lineBuf.subarray(0, L);
      const clue = c.isRow ? this.rows[c.idx] : this.cols[c.idx];
      const total = this.exactMarginals(sub, clue);
      if (total <= 0) continue;
      for (let i = 0; i < L; i++) {
        const gv = c.isRow ? grid[c.idx * w + i] : grid[i * w + c.idx];
        if (gv !== UNKNOWN) continue;
        const p = this.t.fillCount[i] / total;
        const cert = Math.abs(p - 0.5);
        const cell = c.isRow ? c.idx * w + i : i * w + c.idx;
        const cand: Cand = { cell, isRow: c.isRow, idx: c.idx, pos: i, p, cert };
        let at = top.length;
        while (at > 0 && top[at - 1].cert < cert) at--;
        top.splice(at, 0, cand);
        if (top.length > 4) top.pop();
      }
    }
    if (top.length === 0) return null;
    const clamp = (p: number): number => (p < 0.000001 ? 0.000001 : p > 0.999999 ? 0.999999 : p);
    let best: { cell: number; cert: number; val: number } | null = null;
    for (const t of top) {
      const y = (t.cell / w) | 0;
      const x = t.cell % w;
      let pCross = 0.5;
      if (t.isRow) {
        for (let i = 0; i < h; i++) this.t.lineBuf[i] = grid[i * w + x];
        const sub = this.t.lineBuf.subarray(0, h);
        const total = this.exactMarginals(sub, this.cols[x]);
        if (total > 0) pCross = this.t.fillCount[y] / total;
      } else {
        for (let i = 0; i < w; i++) this.t.lineBuf[i] = grid[y * w + i];
        const sub = this.t.lineBuf.subarray(0, w);
        const total = this.exactMarginals(sub, this.rows[y]);
        if (total > 0) pCross = this.t.fillCount[x] / total;
      }
      const pr = clamp(t.p);
      const pc = clamp(pCross);
      const odds = (pr / (1 - pr)) * (pc / (1 - pc));
      const p = odds / (1 + odds);
      const cert = Math.abs(p - 0.5);
      const val = p > 0.5 ? FILLED : EMPTY;
      if (best === null || cert > best.cert) best = { cell: t.cell, cert, val };
    }
    return best;
  }

  // Probe one cell both ways with propagation. A value that contradicts
  // is ruled out, forcing the cell to the other value without branching.
  // Returns 2 solved, 0 contradiction, 1 a cell was forced, -1 no
  // progress. Mutates the grid in place.
  private probeCell(grid: Int8Array, cell: number, val: number): number {
    const y = (cell / this.w) | 0;
    const x = cell % this.w;
    const other = val === FILLED ? EMPTY : FILLED;
    const g2 = grid.slice();
    g2[cell] = val;
    const aR = new Uint8Array(this.h);
    const aC = new Uint8Array(this.w);
    aR[y] = 1;
    aC[x] = 1;
    const st = this.propagate(g2, aR, aC);
    if (this.exhausted) return -1;
    if (st === 2) {
      grid.set(g2);
      return 2;
    }
    if (st === 0) {
      grid[cell] = other;
      const dR = new Uint8Array(this.h);
      const dC = new Uint8Array(this.w);
      dR[y] = 1;
      dC[x] = 1;
      const st2 = this.propagate(grid, dR, dC);
      if (st2 === 2) return 2;
      if (st2 === 0 || this.exhausted) return 0;
      return 1;
    }
    const g3 = grid.slice();
    g3[cell] = other;
    const bR = new Uint8Array(this.h);
    const bC = new Uint8Array(this.w);
    bR[y] = 1;
    bC[x] = 1;
    const st3 = this.propagate(g3, bR, bC);
    if (this.exhausted) return -1;
    if (st3 === 2) {
      grid.set(g3);
      return 2;
    }
    if (st3 === 0) {
      grid[cell] = val;
      const dR = new Uint8Array(this.h);
      const dC = new Uint8Array(this.w);
      dR[y] = 1;
      dC[x] = 1;
      const st4 = this.propagate(grid, dR, dC);
      if (st4 === 2) return 2;
      if (st4 === 0 || this.exhausted) return 0;
      return 1;
    }
    return -1;
  }

  // Agreement batch: unknown cells whose row belief and column belief
  // agree strongly, weakest link first. Thresholds run strict to relaxed;
  // the first threshold that yields any cell wins, so early rounds only
  // fix near-certain cells and later rounds take what they can get.
  private pickBatch(grid: Int8Array): { cell: number; val: number }[] {
    for (const tau of [0.99, 0.97, 0.95, 0.9, 0.8]) {
      const cands: { cell: number; val: number; cert: number }[] = [];
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const r = this.rowBelief[i];
        const c = this.colBelief[i];
        const certF = Math.min(r, c);
        const certE = Math.min(1 - r, 1 - c);
        if (certF >= tau) cands.push({ cell: i, val: FILLED, cert: certF });
        else if (certE >= tau) cands.push({ cell: i, val: EMPTY, cert: certE });
      }
      if (cands.length > 0) {
        cands.sort((a, b) => b.cert - a.cert || a.cell - b.cell);
        return cands.slice(0, 24).map(({ cell, val }) => ({ cell, val }));
      }
    }
    return [];
  }

  // Apply one agreement batch: probe each candidate in certainty order.
  // A probe that forces a value is a proven conclusion and is kept; a
  // candidate both of whose values survive is committed as a guess only
  // while the guess budget lasts. Returns 2 solved, 1 the grid changed,
  // 0 contradiction (the grid is left contradictory so the caller's
  // backtracking sees it), -1 nothing changed.
  private applyBatch(
    grid: Int8Array,
    batch: { cell: number; val: number }[],
    guessesAllowed: number,
    markDirty: (cell: number) => void,
  ): number {
    let guessesLeft = guessesAllowed;
    let changed = false;
    for (const b of batch) {
      if (grid[b.cell] !== UNKNOWN) continue;
      const pr = this.probeCell(grid, b.cell, b.val);
      if (pr === 2) return 2;
      if (pr === 0 || this.exhausted) return 0;
      if (pr === 1) {
        changed = true;
        continue;
      }
      // Both values survive: commit the likely value as a guess, if any
      // guess budget remains for this round.
      if (guessesLeft > 0) {
        grid[b.cell] = b.val;
        markDirty(b.cell);
        guessesLeft--;
        changed = true;
      }
    }
    return changed ? 1 : -1;
  }

  // Belief propagation + probed agreement decimation. Returns 2 solved,
  // 1 stuck (nothing left to fix — the caller falls back to search),
  // 0 contradiction with no decision left to undo. Mutates the grid.
  // Every batch is applied behind a checkpoint frame. A batch that
  // contradicts unwinds the frames: the newest frame is retried with
  // probed fixes only (no guesses), and if even that contradicts the
  // frame is discarded and the unwind continues to older frames.
  private decimate(grid: Int8Array): number {
    type Frame = { snap: Int8Array; batch: { cell: number; val: number }[]; guessesAllowed: number };
    const frames: Frame[] = [];
    const dR = new Uint8Array(this.h).fill(1);
    const dC = new Uint8Array(this.w).fill(1);
    const markDirty = (cell: number): void => {
      dR[(cell / this.w) | 0] = 1;
      dC[cell % this.w] = 1;
    };
    // Unverified commits allowed per round. Probed (proven) fixes are
    // unlimited — only guesses can be wrong, so only they are capped.
    // Set to 0: a wrong guess poisons the grid silently (no contradiction
    // surfaces until the search thrashes), so decimation commits nothing
    // it has not proven by probing; the search takes it from a clean grid.
    const GUESSES_PER_ROUND = 0;
    let bpRounds = 15;
    let backtracks = 0;
    for (let round = 0; round < 600; round++) {
      const st = this.propagate(grid, dR, dC);
      if (st === 2) {
        dbg(`decimate: solved round=${round} backtracks=${backtracks} work=${this.workDone}`);
        return 2;
      }
      if (this.exhausted) {
        dbg(`decimate: exhausted round=${round} backtracks=${backtracks} work=${this.workDone}`);
        return 1;
      }
      if (st === 0) {
        backtracks++;
        let recovered = false;
        while (frames.length > 0) {
          const f = frames[frames.length - 1];
          if (f.guessesAllowed > 0) {
            // Retry this frame's batch with probed fixes only.
            grid.set(f.snap);
            dR.fill(1);
            dC.fill(1);
            f.guessesAllowed = 0;
            const out = this.applyBatch(grid, f.batch, 0, markDirty);
            if (out === 2) {
              dbg(`decimate: solved on probed retry round=${round} work=${this.workDone}`);
              return 2;
            }
            if (out === 1) {
              recovered = true;
              break;
            }
            if (out === -1) {
              // Probed-only made no progress from this snapshot: stop
              // decimating and let the search take over from here.
              frames.pop();
              dbg(`decimate: probed retry no progress round=${round} work=${this.workDone}`);
              return 1;
            }
            // out === 0: even probed fixes contradict — this snapshot
            // is bad; discard the frame and unwind further.
            frames.pop();
            continue;
          }
          frames.pop();
        }
        if (!recovered) return 0;
        continue;
      }
      // Stuck at a fixed point: refresh beliefs, pick an agreement batch.
      this.runBeliefPropagation(grid, bpRounds);
      bpRounds = 6;
      const batch = this.pickBatch(grid);
      if (batch.length === 0) {
        dbg(`decimate: stuck round=${round} backtracks=${backtracks} work=${this.workDone} frames=${frames.length}`);
        return 1;
      }
      dbg(`decimate: round=${round} batch=${batch.length} frames=${frames.length} backtracks=${backtracks} work=${this.workDone}`);
      frames.push({ snap: grid.slice(), batch, guessesAllowed: GUESSES_PER_ROUND });
      const out = this.applyBatch(grid, batch, GUESSES_PER_ROUND, markDirty);
      if (out === 2) {
        dbg(`decimate: solved in batch round=${round} work=${this.workDone}`);
        return 2;
      }
      if (out === -1) {
        // No probe in the batch proved anything and no guess was allowed:
        // the same batch would be picked again next round (same grid,
        // same beliefs), so stop spinning and hand over to probing/search.
        frames.pop();
        dbg(`decimate: batch no progress round=${round} work=${this.workDone}`);
        return 1;
      }
      // out === 0: the grid is left contradictory; the next iteration's
      // propagate reports it and the unwind above runs.
      // out === 1: progress; loop on.
    }
    return 1;
  }

  // Full cell probing: try every unknown cell both ways with propagation;
  // a value that contradicts is ruled out, and the probe's forced cells
  // are kept; repeat passes until a full pass moves nothing. Returns
  // 2 solved, 0 contradiction, 1 stuck. Only worth it on small grids —
  // the caller gates by cell count — where it often collapses the whole
  // puzzle at the root.
  private probeAll(grid: Int8Array): number {
    const dR = new Uint8Array(this.h).fill(1);
    const dC = new Uint8Array(this.w).fill(1);
    let st = this.propagate(grid, dR, dC);
    if (st !== 1 || this.exhausted) return st;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const val = this.belief[cell] > 0.5 ? FILLED : EMPTY;
        const pr = this.probeCell(grid, cell, val);
        if (pr === 2) return 2;
        if (pr === 0 || this.exhausted) return pr === 0 ? 0 : 1;
        if (pr === 1) moved = true;
      }
    }
    return 1;
  }

  // Iterative depth-first search with an explicit stack. Returns a solved
  // grid, or null when the node budget is exhausted or the tree is empty.
  private search(grid: Int8Array): Int8Array | null {
    type Frame = {
      grid: Int8Array;
      dR: Uint8Array;
      dC: Uint8Array;
      depth: number;
      stage: number;
      br: { isRow: boolean; idx: number; count: number } | null;
      opts: Int8Array[] | null;
      cell: number;
      vals: number[];
      next: number;
    };
    const stack: Frame[] = [
      {
        grid,
        dR: new Uint8Array(this.h).fill(1),
        dC: new Uint8Array(this.w).fill(1),
        depth: 0,
        stage: 0,
        br: null,
        opts: null,
        cell: -1,
        vals: [],
        next: 0,
      },
    ];
    while (stack.length > 0) {
      const fr = stack[stack.length - 1];
      if (fr.stage === 0) {
        if (this.exhausted || this.nodes >= this.nodeCap) {
          this.exhausted = true;
          stack.pop();
          continue;
        }
        this.nodes++;
        const st = this.propagate(fr.grid, fr.dR, fr.dC);
        if (st === 2) return fr.grid;
        if (st === 0 || this.exhausted) {
          stack.pop();
          continue;
        }
        // Refresh the beliefs at the root and every 200 nodes (warm-
        // started, so each refresh is a cheap refinement). Branch
        // choices below are ordered by these beliefs.
        if (fr.depth === 0 || this.nodes - this.lastBPNode >= 200) {
          this.runBeliefPropagation(fr.grid, 6);
          this.lastBPNode = this.nodes;
        }
        // Branch-cell probe: pick by belief (exact marginals as a
        // fallback when beliefs are flat). A value that contradicts
        // forces the cell without branching, which cuts the wrong
        // subtree before it is explored.
        const probePick = (): { cell: number; val: number } | null =>
          this.pickCellByBelief(fr.grid) ?? this.pickCellByMarginals(fr.grid);
        if (fr.depth === 0) {
          // Root-only strengthening: line-placement probing first,
          // then branch-cell probing, each followed by propagation.
          let done = false;
          let contra = false;
          for (let r = 0; r < 2 && !done && !contra; r++) {
            const pr = this.probeLine(fr.grid);
            if (pr === 2) done = true;
            else if (pr === 0 || this.exhausted) contra = true;
            else if (pr === -1) break;
            else {
              const s2 = this.propagate(fr.grid, new Uint8Array(this.h).fill(1), new Uint8Array(this.w).fill(1));
              if (s2 === 2) done = true;
              else if (s2 === 0 || this.exhausted) contra = true;
            }
          }
          if (done) return fr.grid;
          if (contra) {
            stack.pop();
            continue;
          }
          for (let r = 0; r < 3 && !done && !contra; r++) {
            const pick = probePick();
            if (pick === null) break;
            const pr = this.probeCell(fr.grid, pick.cell, pick.val);
            if (pr === 2) done = true;
            else if (pr === 0 || this.exhausted) contra = true;
            else if (pr === -1) break;
          }
          if (done) return fr.grid;
          if (contra) {
            stack.pop();
            continue;
          }
        } else {
          let done = false;
          let contra = false;
          for (let r = 0; r < 3 && !done && !contra; r++) {
            const pick = probePick();
            if (pick === null) break;
            const pr = this.probeCell(fr.grid, pick.cell, pick.val);
            if (pr === 2) done = true;
            else if (pr === 0 || this.exhausted) contra = true;
            else if (pr === -1) break;
          }
          if (done) return fr.grid;
          if (contra) {
            stack.pop();
            continue;
          }
        }
        const br = this.mostConstrained(fr.grid);
        if (br !== null && br.count <= 32) {
          const L = br.isRow ? this.w : this.h;
          for (let i = 0; i < L; i++) {
            this.t.lineBuf[i] = br.isRow ? fr.grid[br.idx * this.w + i] : fr.grid[i * this.w + br.idx];
          }
          const sub = this.t.lineBuf.subarray(0, L);
          const clue = br.isRow ? this.rows[br.idx] : this.cols[br.idx];
          if (!this.solveLineDP(sub, clue)) {
            stack.pop();
            continue;
          }
          const opts: Int8Array[] = [];
          this.enumPlacements(sub, clue, 32, (p) => {
            opts.push(p.slice(0, L));
          });
          if (opts.length === 0) {
            stack.pop();
            continue;
          }
          // Try the most likely placement first (by belief score),
          // keeping the enumeration order as the deterministic tie-break.
          const scored = opts.map((p, i) => ({ p, s: this.placementScore(fr.grid, br, p), i }));
          scored.sort((a, b) => b.s - a.s || a.i - b.i);
          fr.br = br;
          fr.opts = scored.map((e) => e.p);
          fr.stage = 1;
          fr.next = 0;
        } else {
          const pick = probePick();
          if (pick === null) {
            stack.pop();
            continue;
          }
          fr.cell = pick.cell;
          fr.vals = [pick.val, pick.val === FILLED ? EMPTY : FILLED];
          fr.stage = 2;
          fr.next = 0;
        }
      } else if (fr.stage === 1) {
        const opts = fr.opts as Int8Array[];
        if (fr.next >= opts.length) {
          stack.pop();
          continue;
        }
        const p = opts[fr.next++];
        const br = fr.br as { isRow: boolean; idx: number; count: number };
        const g2 = fr.grid.slice();
        const { dR, dC } = this.dirtyForPlacement(g2, br);
        this.applyPlacement(g2, br, p);
        stack.push({
          grid: g2,
          dR,
          dC,
          depth: fr.depth + 1,
          stage: 0,
          br: null,
          opts: null,
          cell: -1,
          vals: [],
          next: 0,
        });
      } else {
        if (fr.next >= fr.vals.length) {
          stack.pop();
          continue;
        }
        const v = fr.vals[fr.next++];
        const g2 = fr.grid.slice();
        g2[fr.cell] = v;
        const dR = new Uint8Array(this.h);
        const dC = new Uint8Array(this.w);
        dR[(fr.cell / this.w) | 0] = 1;
        dC[fr.cell % this.w] = 1;
        stack.push({
          grid: g2,
          dR,
          dC,
          depth: fr.depth + 1,
          stage: 0,
          br: null,
          opts: null,
          cell: -1,
          vals: [],
          next: 0,
        });
      }
    }
    return null;
  }
}

function solvePuzzle(p: Puzzle, nodeCap: number, workCap: number, label = ''): { grid: Int8Array; work: number; nodes: number; solved: boolean } {
  const s = new Solver(p, nodeCap, workCap);
  const grid = new Int8Array(p.width * p.height);
  const dR = new Uint8Array(p.height).fill(1);
  const dC = new Uint8Array(p.width).fill(1);
  const st = s.propagate(grid, dR, dC);
  let solved = st === 2;
  let layer = 'propagate';
  // nodeCap 0 means propagation only (the global budget is spent).
  if (!solved && !s.exhausted && nodeCap > 0) {
    const d = s.decimate(grid);
    if (d === 2) {
      solved = true;
      layer = 'decimate';
    } else if (d === 1 && !s.exhausted) {
      // Small grids: full cell probing often collapses what decimation
      // left behind, before paying for a search.
      if (p.width * p.height <= 3000) {
        const pa = s.probeAll(grid);
        if (pa === 2) {
          solved = true;
          layer = 'probeAll';
        } else if (pa === 0) {
          grid.fill(UNKNOWN);
        }
      }
      if (!solved && !s.exhausted) {
        const r = s.search(grid);
        if (r !== null) {
          grid.set(r);
          solved = true;
          layer = 'search';
        }
      }
    } else if (d === 0 && !s.exhausted) {
      // Decimation contradicted with nothing left to undo: restart the
      // search from a clean grid rather than a poisoned one.
      grid.fill(UNKNOWN);
      const r = s.search(grid);
      if (r !== null) {
        grid.set(r);
        solved = true;
        layer = 'search-restart';
      }
    }
  }
  dbg(`${label}: solved=${solved} layer=${layer} work=${s.workDone} nodes=${s.nodes} exhausted=${s.exhausted}`);
  return { grid, work: s.workDone, nodes: s.nodes, solved };
}

// Exported for local calibration tests (the grader runs this file as a
// program; exports do not affect that).
export { Solver, parsePuzzle, UNKNOWN, FILLED, EMPTY };

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic global budget: once the total line-solve work spent
// across the set passes this, later puzzles get propagation only (no
// decimation, no search), so the run always finishes inside the wall
// budget no matter how hard the remaining puzzles are.
const GLOBAL_WORK_CAP = 1500000;
let totalWork = 0;
const ids = readdirSync(I).sort();
for (const id of ids) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const starved = totalWork >= GLOBAL_WORK_CAP;
  // Big grids burn the whole budget without solving (their search space
  // is astronomically deep and propagation fixes almost nothing), so
  // they get a smaller cap: the set must finish inside the 60s wall.
  // Small grids keep the generous cap; they solve far below it.
  const cells = p.width * p.height;
  const nodeCap = cells <= 3000 ? 30000 : 8000;
  const workCap = cells <= 3000 ? 600000 : 250000;
  const { grid, work } = solvePuzzle(p, starved ? 0 : nodeCap, workCap, id);
  totalWork += work;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
}
