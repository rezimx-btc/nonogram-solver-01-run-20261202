# nonogram-solver-01-run-20261202

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/rezimx-btc/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/rezimx-btc/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram solver in a single TypeScript file (Node 22, no dependencies).
It answers a whole set of 10 puzzles in one run, inside the 60-second wall
budget, deterministically — no clock, no randomness, so two runs on the same
input produce byte-identical output.

## How it solves

Three layers, strongest first:

1. **Exact line reasoning.** Every row and column is solved on its own with
   a forward/backward dynamic program over its clue: which cells are forced
   filled, forced empty, or still free, and whether the line contradicts its
   clue at all. Repeating that over all lines to a fixed point is classical
   line solving.
2. **Cavity-corrected belief propagation + probed decimation.** Each line
   is also a soft factor: a weighted forward/backward DP turns the
   perpendicular direction's per-cell fill probabilities into posterior
   marginals. The factor-to-variable message is the posterior odds divided
   by the cavity odds — without that division each message is counted twice
   and the beliefs become confidently wrong. With the correction the
   combined belief is essentially exact: cells past 0.999 are committed in
   a batch at round 0, and later rounds commit only what single-cell
   probing proves. A wrong belief can never poison the grid.
3. **Depth-first search.** Whatever is left is finished by iterative search
   that branches on whole placements of the most constrained line (ordered
   by belief score) or on the single most certain cell, trying the likely
   value first, with single-cell probing at every node. The search's belief
   refresh uses the same corrected propagation.

## Run it

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

`main.ts` reads `/input/<id>/puzzle.txt` for every instance in the input
directory and writes `/output/<id>/solution.txt` (`#` filled, `.` empty,
one line a row). Budgets are deterministic work counters (line DP calls
and search nodes), never wall-clock time, so the run always finishes
inside the budget and its outputs are reproducible.

## Practice results

Checked with the kit's own scorer on the practice set
(`program/scorer/score.ts`): **1,000,000 / 1,000,000** — all 10
instances solved (100,000 each). Two runs produce byte-identical outputs.
Total runtime on the practice set: ~4s of the 60s wall budget.
