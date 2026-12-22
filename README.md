# NCA-CO

Neural Cellular Automata for Combinatorial Optimization

**Preprint** · Link and BibTeX citation coming soon.

Each vertex updates its state from local graph information using a shared neural network.
Training optimizes the expected objective after an unroll. At inference, parallel
rollouts explore candidate solutions and retain the best score seen for each graph.

![NCA-CO solving MaxCut on a 4 × 4 grid, with the cut size plotted over 19 steps](assets/maxcut.gif)

On this grid, the cut drops from 20 edges to 18 before reaching all 24 at step 19.
Dark orange rings mark cells that flipped. Light orange rings mark cells that fired and kept their side.

## How NCA-CO works

[![One local update, a rollout that retains the best cut, and training from a persistent pool](assets/method.png)](assets/method.pdf)

[View the vector PDF](assets/method.pdf) · [TikZ source](assets/method.tex)

## Try a checkpoint

Run commands from the repository root with Python 3.10+ and uv.

```bash
uv sync --locked
uv run python -m ncaco.data --data BA_small --split test --seed 123
uv run python -m ncaco.evaluate maxcut-small --seed 123 --limit 1
```

Remove `--limit 1` to evaluate all 500 test graphs. Choose a budget with
`--budget fast` (default), `medium`, or `slow`. CUDA uses the fused Triton solver.
Use `--reference` for PyTorch on CUDA or `--device cpu` for a portable run.
Reduce `--batch` from 32 if memory is limited. The solver is stochastic, so
scores can vary with device, batch size and implementation.

## Solve your own graph

[This example](examples/solve_graph.py) loads the pretrained MaxCut model and
solves a 4 × 4 grid like the one in the animation. It prints both sides of the
cut and checks the score with NetworkX. No dataset generation is required.

```bash
uv run python -m examples.solve_graph
```

Replace `nx.grid_2d_graph(4, 4)` with your own simple, undirected, unweighted
NetworkX graph. The returned sets preserve your original node labels.

## Datasets and checkpoints

| Benchmark | Generate with --data | Objective |
|---|---|---|
| maxcut-small | BA_small | Maximize cut |
| maxcut-large | BA_large | Maximize cut |
| mds-small | BA_small | Minimize dominating set size |
| mds-large | BA_large | Minimize dominating set size |
| mis-small | RB_small | Maximize independent set size |
| mis-large | RB_large | Maximize independent set size |
| maxcl-small | RB_small_compl | Maximize clique size via MIS on the complement |

The repository includes checkpoints for seeds 123, 124
and 125 for every benchmark. The dataset seed selects the generated graphs and corresponding checkpoint.
Training and inference use independent random draws, so repeated runs can differ.

Generate one dataset across all seeds and splits with
`uv run python -m ncaco.data --data RB_small`. Use `--split train`, `val` or
`test` and `--seed` to narrow the selection. The complement generator works
independently.
Running without filters generates all datasets and may take substantial disk
space and time. Existing files are skipped unless you pass `--force`.

## Train

```bash
uv run python -m ncaco.data --data BA_small --seed 123
uv run python -m ncaco.train maxcut-small --seed 123
uv run python -m ncaco.evaluate maxcut-small --seed 123 --budget medium \
    --checkpoint runs/maxcut-small/seed_123/best.pt
```

Training writes the best validation checkpoint and a resumable `last.pt` under
`runs/`. Use `--resume PATH` with the same benchmark and seed to restore the
optimizer, schedule and weights. The pool and random streams restart.
On CUDA, `--compile` compiles the cell update. Full training and dense graph
evaluation are intended for GPUs.

## Configuration

- [benchmarks.yaml](configs/benchmarks.yaml) maps benchmarks to datasets, trained models and entropy schedules.
- [training.yaml](configs/training.yaml) sets the shared optimization and pool parameters.
- [inference.yaml](configs/inference.yaml) defines the 21 paper budgets. K is the initial rollout count, D is the step count, sigma controls update noise and destroy is the reset period in steps. Zero disables resets.
