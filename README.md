# Teaching GNNs to Run Algorithms

[![CI](https://github.com/anniketkumar/neural-algorithmic-reasoning/actions/workflows/ci.yml/badge.svg)](https://github.com/anniketkumar/neural-algorithmic-reasoning/actions/workflows/ci.yml)

**A graph neural network that learns to execute BFS and Bellman-Ford step by step, trained
on graphs of 8-16 nodes and tested on graphs up to 256 nodes (16x larger).**

- **BFS: 100%** of parent pointers correct at every test size, on every graph, for all 3 seeds.
- **Bellman-Ford: 99.5% to 98.4%** of parent pointers correct from 16 to 256 nodes; errors
  peak mid-execution and are partly repaired in later rounds.
- **What matters (v2):** min/max aggregation beats sum/mean on both algorithms,
  step-by-step hints keep Bellman-Ford stable when run longer, and a decaying learning rate lifted
  Bellman-Ford's fully correct 256-node graphs from 5% to 21%.
- Built from scratch: data generator with step-by-step traces, encode-process-decode
  message-passing network (PyTorch Geometric), pointer decoders, 120+ tests checked
  against NetworkX.

<img src="docs/v1_size_generalisation.png" alt="Parent accuracy vs test graph size for BFS and Bellman-Ford" width="520">

The longer-term goal: pin down which design choices make out-of-distribution
generalisation work, and which kinds of shift (size, degree, edge weights, graph family)
break it. Details: [model](#model-v1), [results](#results-v1), [design choices](#results-v2-which-design-choices-matter), [data](#data-v0).

## Status

| Stage | What | State |
| --- | --- | --- |
| v0 | Data generator for BFS and Bellman-Ford with step-by-step hints | Done |
| v1 | Encode-process-decode MPNN trained with hints | Done |
| v2 | Design-choice experiments (aggregation, hints, gating, extra steps) | Done |
| v3 | OOD robustness beyond size (degree, weight scale, graph family) | Planned |
| v4 | Comparison on the CLRS-30 benchmark | Planned |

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

## Model (v1)

An encode-process-decode message-passing network, one model per algorithm (about 215k
parameters):

- **Encoders** embed the is-source flag per node and the weight per edge, once.
- **Processor**: one message-passing step (message MLP, **max** aggregation, update MLP),
  applied T - 1 times with the **same weights**, with the encoded inputs fed in every step.
- **Decoders** after every step: the parent as a **pointer** (a softmax over each node's
  incoming edges, self-loop included), plus "reached?" for BFS or the distance for
  Bellman-Ford.
- **Hints are targets only**: every step's prediction is trained against that step of the
  real algorithm, but true hints are never fed back in, so training and testing run the
  same way. At test time the model gets only the graph, the weights and the source, and
  runs for the true number of steps.

Two details that mattered:

- About 42% of BFS nodes have several equally short parents. Node ids are not inputs, so
  the reference's lowest-id tie-break is unlearnable; any valid parent is accepted, in the
  loss and in the accuracy.
- Messages carry the sender's inputs as well as its state. The state starts at zero, so
  without that the first step cannot tell a node its neighbour is the source and every
  prediction lags the algorithm by one hop.

## Results (v1)

Trained on ER graphs with 8 to 16 nodes, tested on new graphs with up to 256 nodes (16
times larger). Three seeds per algorithm; numbers are the mean, with the min-max over seeds.

| Test size n | 16 | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- |
| BFS, parent accuracy | 100% | 100% | 100% | 100% | 100% |
| BFS, graphs fully correct | 100% | 100% | 100% | 100% | 100% |
| Bellman-Ford, parent accuracy | 99.5% | 99.5% | 99.1% | 98.8% | 98.4% (98.0-98.8) |
| Bellman-Ford, graphs fully correct | 93.0% | 84.6% | 58.2% | 26.7% | 4.8% (1.5-8.5) |

![Parent accuracy vs test graph size](docs/v1_size_generalisation.png)
![Share of graphs with every parent correct vs test graph size](docs/v1_graph_exact.png)

What this shows:

- **BFS is learned exactly.** Every node of every test graph is right, for all three seeds,
  up to 16 times the training size.
- **Bellman-Ford degrades slowly per node but sharply per graph.** Per-node accuracy only
  drops from 99.5% to 98.4%, yet at n = 256 only about 5% of graphs are entirely right,
  because one wrong node in 256 fails the graph. (If errors were independent, 98.4% per
  node would give 0.984^256, about 1.6%, so errors cluster somewhat.)
- **Bellman-Ford makes its mistakes mid-execution and partly repairs them.** At n = 256,
  per-step parent accuracy dips to about 97% around steps 4-6, then climbs back to about
  98.5% by the end, because later rounds can overwrite a parent when a shorter path
  arrives.
- **Caveats** (see the v0 notes above): bigger test graphs are also denser, and on ER graphs
  BFS needs barely more steps at n = 256 than in training (about 4.8 vs 3.5), so BFS's
  result tests width more than length. Bellman-Ford does need more rounds than it trained
  on (up to 17 vs at most 10), so its result is a real test of running longer. Separating
  size, degree and step count is v3's job.

Training: 20 epochs, Adam (lr 1e-3), batch 32, about 17 s (BFS) and 27 s (Bellman-Ford)
per epoch on a Colab T4. The checkpoint with the best validation accuracy (n = 16) is kept;
for BFS that was the epoch-1 model, as v1 kept the first of several tied epochs (fixed in
v2, where the retrained v2 BFS models also score 100% at every size).
BFS shows occasional loss spikes once its loss is near zero; they did not affect the kept
checkpoints, and a decaying learning rate is an easy follow-up. Per-epoch logs are in
`results/v1_logs/`, full metrics (including per-step accuracy) in `results/v1_*.json`.

Reproduce on Colab or Kaggle with `notebooks/01_train_v1.ipynb`, or locally:

```bash
python -m nar.generate --config configs/v0.yaml --out data/v0
python -m nar.train --algo bellman_ford --seed 0 --out runs/bellman_ford_s0
python -m nar.evaluate run --run runs/bellman_ford_s0 --out results/v1_bellman_ford.json
python -m nar.evaluate plot results/v1_*.json --out docs/v1_size_generalisation.png
```

## Results (v2): which design choices matter

v2 changes one design choice at a time and retrains (3 seeds each, same data, same 20
epochs). Every v2 run also uses a cosine learning-rate decay, including a fresh baseline,
so compare variants with the v2 baseline below, not with the v1 table. A difference counts
as real only where the seed ranges (min-max) don't overlap.

| Variant | What changes |
| --- | --- |
| max (baseline) | v1 model + cosine learning-rate decay |
| min, mean, sum | how a node combines its incoming messages |
| nohints | only the final parents are supervised, not each step |
| gated | update is `g * candidate + (1 - g) * old`, with a learned gate g |

**Bellman-Ford, graphs fully correct** (mean over 3 seeds, min-max in brackets):

| Variant | n = 16 | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- |
| max (baseline) | 97.6 (96.9-98.1) | 94.1 | 78.4 | 54.5 | 21.2 (2.0-31.5) |
| min | 98.0 (97.6-98.5) | 94.9 | 83.2 | 63.5 | 29.3 (13.5-42.5) |
| sum | 96.0 (95.5-96.6) | 89.3 | 67.9 | 36.5 | 5.8 (4.5-7.0) |
| mean | 94.0 (93.4-94.6) | 83.4 | 49.7 | 10.0 | 0.2 (0.0-0.5) |
| nohints | 98.1 (97.8-98.4) | 93.2 | 70.8 | 37.2 | 10.3 (0.0-25.0) |
| gated | 97.5 (97.0-98.2) | 93.6 | 78.6 | 51.1 | 11.5 (7.5-18.0) |

![Graphs fully correct vs test size for max, min, mean and sum aggregation](docs/v2/v2_aggregation.png)

What this shows (Bellman-Ford):

- **A decaying learning rate was the biggest single gain.** The same model with cosine decay
  gets 21% of 256-node graphs fully right, against 4.8% in v1 (99.2% vs 98.4% per node).
- **Aggregation matters, in the direction alignment predicts.** min and max, which can pick
  out the single best offer as Bellman-Ford does, are clearly ahead of sum and mean, already
  at the training size (no overlap at n = 16) and increasingly beyond it. min and max are
  not separable with 3 seeds. One surprise: mean is worse than sum, the opposite of the
  prediction.
- **Without hints the model gets the right answer by a different route.** Final accuracy
  at n = 16 is as good as with hints, but at n = 64 its parents after steps 1 and 2 match
  the algorithm's only 43% of the time (99% with hints), and it tends to degrade faster
  with size (seed ranges overlap, so not a firm result). It is also not a stable algorithm: run 2x longer than needed, its per-node
  accuracy at n = 256 falls from 97.8% to 72% (4x: 46%), while the hinted baseline stays
  at 99%. Hints are what make the network behave like the algorithm.
- **Gating gave no gain and less stability.** Accuracy is level with the baseline, its
  seeds agree more closely, but with 4x the steps graphs fully correct at n = 64 drop
  from 79% to 19% (baseline: 78% to 72%).
- **min is the most stable variant:** its accuracy barely changes with 2x or 4x the steps.

![Parent accuracy after each step at n = 64](docs/v2/v2_per_step.png)

More figures: [hints](docs/v2/v2_hints.png), [gating](docs/v2/v2_gating.png),
[extra steps](docs/v2/v2_extra_steps.png); full table with parent accuracy:
[docs/v2/v2_table.md](docs/v2/v2_table.md).

**BFS, graphs fully correct** (mean over 3 seeds, min-max in brackets):

| Variant | n = 16 | 64 | 256 | 256, run 2x longer | 256, run 4x longer |
| --- | --- | --- | --- | --- | --- |
| max (baseline) | 100 | 100 | 100 | 64.8 (0-100) | 3.2 (0-9.5) |
| min | 100 | 100 | 100 | 100 | 66.7 (0-100) |
| mean | 100 | 99.7 (99.5-99.9) | 70.0 (49.5-95.5) | 88.3 (78.5-96.5) | 60.8 (45-82.5) |
| sum | 99.2 (97.7-100) | 98.2 (96.1-99.8) | 80.3 (46.5-99.5) | 3.8 (0-10) | 0 |
| nohints | 100 | 100 | 100 | 100 | 100 |
| gated | 100 | 100 | 100 | 100 | 100 |

What this shows (BFS):

- **max, min, gated and no-hints all execute BFS perfectly** at every size, all seeds.
  **mean and sum don't**: they lose whole graphs at n = 256 (seed ranges clear of 100%),
  and sum was also unstable to train: two of three seeds had their loss jump mid-run and
  ended at 0.57 and 1.49, against about 0.0001 for max and min.
- **Running longer separates them.** A finished BFS should stay finished, but max-model
  graphs fall apart at 4x the steps (3% fully correct) and sum collapses already at 2x.
  Gated and no-hints models stay at 100% even at 4x. So for BFS gating *helps* stability,
  the opposite of Bellman-Ford, and supervising every step is not what keeps BFS stable.
  The training traces only show a few padded "already finished" steps, so how a model
  behaves well past that is down to what it happened to learn; 3 seeds show big
  seed-to-seed differences here.

**A bug caught along the way.** The first version of this sweep kept the *first* epoch with
the best validation accuracy. BFS reaches 100% in epoch 1, so every BFS checkpoint (here
and in v1) was the epoch-1 model. Ties now keep the later epoch, and the BFS runs above
were retrained (Bellman-Ford's best epochs were 18-20, so it was unaffected). Two BFS
baseline seeds still pick an early epoch legitimately: their validation accuracy dipped
just below 100% afterwards and stayed there.

Training: 20 epochs per run on a Colab L4, about 5.5 min (BFS) and 9 min (Bellman-Ford).
Per-run metrics are in `results/v2/`, training logs in `results/v2_logs/`. Reproduce with
`notebooks/02_sweep_v2.ipynb`, or:

```bash
python -m nar.sweep --config configs/sweep_v2.yaml --out runs/v2
python -m nar.compare evaluate --runs runs/v2 --data data/v0 --out results/v2
python -m nar.compare report --results results/v2 --out docs/v2
```

## Layout

```
configs/v0.yaml            dataset splits
src/nar/graphs.py          graph families (ER, grid, tree), weights, edge arrays
src/nar/algorithms/        bfs.py, bellman_ford.py: reference algorithms with hint traces
src/nar/sample.py          one graph -> one record of tensors
src/nar/generate.py        config -> shards + manifest; load_split()
src/nar/stats.py           per-split statistics and plot
src/nar/data.py            records -> PyG graphs (self-loops, padded hints, valid parents)
src/nar/model.py           encoders, processor, pointer decoder, NARModel
src/nar/losses.py          pointer cross-entropy, reached BCE, masked distance MSE
src/nar/train.py           training loop, checkpoints, logs
src/nar/evaluate.py        per-size and per-step metrics (optionally with extra steps), plots
src/nar/sweep.py           resumable grid of training runs from one YAML
src/nar/compare.py         evaluate a sweep, comparison figures and table
configs/train_v1.yaml      v1 training settings (v2 options: lr_schedule, hints, gating)
configs/sweep_v2.yaml      the v2 sweep: 6 variants x 2 algorithms x 3 seeds
notebooks/                 00_explore_data, 01_train_v1, 02_sweep_v2
results/                   v1 and v2 metrics and training logs
tests/                     checked against NetworkX
```
