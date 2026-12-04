# Nonogram solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/chipgaodn/nonogram-solver/rank.svg)](https://make.fun/c/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/chipgaodn/nonogram-solver/reward.svg)](https://make.fun/c/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram (paint-by-numbers) solver for the [make.fun bounty](https://make.fun/c/nonogram-solver-01-run-20261202): one program answers 10 puzzles per set in a single 60-second run.

## Method

- **Exact line solving**: each row and column is solved exactly by a dynamic program over block placements — every cell all consistent arrangements agree on is settled, iterated to a fixed point.
- **Probing**: each unknown cell is tried both ways; a value that contradicts is ruled out, and cells both trials agree on are set.
- **Depth-first search**: branches on the first unknown cell of the line with the fewest unknowns, with probing at every node, inside a deterministic work budget (line solves, never the wall clock), so two runs write identical bytes.

Unsolved instances are answered with the line-solved partial grid (unknowns empty) so every instance is answered in the stated format.

## Run

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

`main.ts` is the entrypoint (Node 22, standard library only). It reads `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt` for every instance.
