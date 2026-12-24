# NCA-CO: Neural Cellular Automata for Combinatorial Optimization

**Idriss Malek** · **Abdessalam Ed-dib**<br>
Department of Electrical and Computer Engineering, NYU Tandon School of Engineering

Official code for **NCA-CO** (`ncaco`).

[![arXiv:2612.37874](https://img.shields.io/badge/arXiv-2612.37874-b31b1b)](https://arxiv.org/abs/2612.37874)
[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?logo=huggingface&logoColor=white)](https://huggingface.co/Idriss-Malek/NCA-CO)

[Project website](https://idriss-malek.github.io/NCACO/) · [Paper PDF](https://arxiv.org/pdf/2612.37874) · [BibTeX](#citation) · [Citation metadata](CITATION.cff)

## Abstract

Popular heuristics for solving combinatorial optimization problems on graphs, such as greedy descent, simulated annealing, and Langevin-based samplers, often rely on local search and sampling methods. These methods use hand-designed rules to explore the space of feasible solutions. In contrast, neural solvers learn a distribution over the space of feasible solutions, with the goal of assigning more mass to low-energy samples. However, they do not consistently outperform strong sampling methods and can show a significant decrease in performance on unfamiliar graph families. In this work, we investigate whether a learned neural local rule can compete with both traditional heuristics and neural solvers while also transferring to unseen graph families. We introduce **Neural Cellular Automata for Combinatorial Optimization** (NCA-CO), in which each variable updates its state based on its neighbors’ states using a small neural network shared across the graph. To train this neural rule without labels, we optimize the expected objective value at the end of a multi-step rollout, allowing worsening moves that contribute to a lower final energy. Across seven benchmarks, NCA-CO achieves the best or joint-best result in 20 of 21 time-matched comparisons with the baselines. The learned rule also transfers better to unseen graph families than other neural solvers.

**Keywords** · Neural cellular automata · Combinatorial optimization · Graph neural networks · Deep learning · Learned local search · Unsupervised learning

![NCA-CO solving MaxCut on a 4 × 4 grid, with the cut size plotted over 19 steps](assets/maxcut.gif)

On this grid, the cut drops from 20 edges to 18 before reaching all 24 at step 19.
Dark orange rings mark cells that flipped. Light orange rings mark cells that fired and kept their side.

## Selected results

Across seven benchmarks and three inference budgets, NCA-CO achieved the lowest mean gap or tied for it in **20 of 21 time-matched comparisons**.

### How often did the solver find an optimal solution?

On the three benchmarks where Gurobi certified every optimum, NCA-CO's fast configuration found the optimum more often than DiffUCO and used less time per graph.

| Task | Test set | NCA-CO fast · optimal | DiffUCO · optimal | NCA-CO fast · ms/graph | DiffUCO · ms/graph |
|---|---|---:|---:|---:|---:|
| Minimum dominating set | BA-small | **90.2%** | 81.0% | **8.4** | 8.5 |
| Maximum independent set | RB-small | **86.3%** | 56.2% | **17.4** | 19.1 |
| Maximum clique | RB-small | **97.9%** | 67.3% | **18.1** | 21.9 |

The paper reports averages over three seeds with 500 test graphs each. Both methods ran on a single NVIDIA A100 (40 GB).

### Does the rule transfer to unfamiliar graphs?

For MaxCut, we trained on Barabási–Albert graphs and tested on random geometric graphs without fine-tuning. NCA-CO fast came within **0.46%** of the reference cut on average, compared with **8.26%** for DiffUCO. The reference is the certified optimum when available, or the best cut found by any evaluated method.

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

## Citation

If you use NCA-CO in your research, please cite [the preprint](https://arxiv.org/abs/2612.37874).

```bibtex
@misc{malek2026neuralcellularautomata,
  title         = {Neural Cellular Automata for Combinatorial Optimization},
  author        = {Idriss Malek and Abdessalam Ed-dib},
  year          = {2026},
  eprint        = {2612.37874},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.37874}
}
```
