# Teaching GNNs to Run Algorithms

Train graph neural networks to execute classic algorithms (BFS, Bellman-Ford) step by step,
test them on graphs far larger and stranger than they trained on, and pin down which design
choices make out-of-distribution generalisation work and which shifts break it.

## Status

| Stage | What | State |
| --- | --- | --- |
| v0 | Data generator for BFS and Bellman-Ford with step-by-step hints | Done |
| v1 | Encode-process-decode MPNN trained with hints | Planned |
| v2 | Algorithmic alignment experiments (aggregation, hints) | Planned |
| v3 | OOD robustness beyond size (degree, weight scale, graph family) | Planned |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -e ".[dev]"
pytest
```

## Data (v0)

Every graph is undirected, connected and weighted, with node ids shuffled. Both algorithms run
**synchronously**: one hint step is one round of message passing, the granularity the GNN
processor will imitate.

| Algorithm | Hints per step (each `T x n`) | Output |
| --- | --- | --- |
| BFS | `reached` (0/1), `parent` | BFS-tree parent per node |
| Bellman-Ford | `dist` (`inf` if unreached), `parent` | shortest-path-tree parent per node |

Generate the datasets (about 30 s and 180 MB on a laptop CPU):

```bash
python -m nar.generate --config configs/v0.yaml --out data/v0
python -m nar.stats data/v0 --out docs/v0_stats.png
```

Record `i` of a split depends only on `(split seed, i)`, so reruns are byte-identical and any
single graph can be regenerated. `data/v0/manifest.json` records the config, git commit,
counts and a SHA-256 per shard.

| Split | Family | n | Graphs | Mean degree | Mean T (BFS) | Mean T (Bellman-Ford) |
| --- | --- | --- | --- | --- | --- | --- |
| train | ER | 8-16 | 20,000 | 4.5 | 3.5 | 4.8 |
| val | ER | 16 | 1,000 | 5.2 | 3.7 | 5.4 |
| test_id | ER | 16 | 1,000 | 5.2 | 3.7 | 5.5 |
| test_n32 | ER | 32 | 1,000 | 6.7 | 4.0 | 6.9 |
| test_n64 | ER | 64 | 1,000 | 8.2 | 4.2 | 8.4 |
| test_n128 | ER | 128 | 500 | 9.6 | 4.4 | 9.9 |
| test_n256 | ER | 256 | 200 | 11.1 | 4.8 | 11.5 |

![v0 dataset statistics](docs/v0_stats.png)

Two things to keep in mind when reading size-generalisation results later:

- With the default edge probability `p = 2 ln n / n`, **mean degree grows with n** (4.5 to 11),
  so the size splits also shift degree. v3 separates the two by fixing `avg_degree`.
- ER graphs have small diameters, so **BFS barely needs more steps at n = 256 than at n = 16**
  (4.8 vs 3.7). Bellman-Ford's step count grows more (11.5 vs 5.4). Grids and trees, already
  supported by the generator, give much longer traces.

## Layout

```
configs/v0.yaml            dataset splits
src/nar/graphs.py          graph families (ER, grid, tree), weights, edge arrays
src/nar/algorithms/        bfs.py, bellman_ford.py: reference algorithms with hint traces
src/nar/sample.py          one graph -> one record of tensors
src/nar/generate.py        config -> shards + manifest; load_split()
src/nar/stats.py           per-split statistics and plot
notebooks/                 00_explore_data.ipynb
tests/                     checked against NetworkX
```
