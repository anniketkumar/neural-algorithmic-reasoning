# Teaching GNNs to Run Algorithms

[![CI](https://github.com/anniketkumar/neural-algorithmic-reasoning/actions/workflows/ci.yml/badge.svg)](https://github.com/anniketkumar/neural-algorithmic-reasoning/actions/workflows/ci.yml)

**A graph neural network that learns to execute BFS and Bellman-Ford step by step, trained
on graphs of 8-16 nodes and tested on graphs up to 256 nodes (16x larger).**

- **BFS: 100%** of parent pointers correct on random graphs up to 256 nodes, for all 3 seeds
  (v3 shows this is less robust on sparser graphs, trees and grids).
- **Bellman-Ford: 99.5% to 98.4%** of parent pointers correct from 16 to 256 nodes; errors
  peak mid-execution and are partly repaired in later rounds.
- **What matters (v2):** min/max aggregation beats sum/mean on both algorithms,
  step-by-step hints keep Bellman-Ford stable when run longer, and a decaying learning rate lifted
  Bellman-Ford's fully correct 256-node graphs from 5% to 21%.
- **What breaks it (v3):** with degree held fixed, Bellman-Ford keeps 55% of 256-node
  graphs fully correct (so v2's drop was partly density); high degree, long thin graphs
  (trees, grids) and rescaled weights break it; training on varied graphs fixes what the
  mix contains, not larger sizes or other weight scales.
- **On the CLRS-30 benchmark (v4):** BFS 100% and Bellman-Ford 94.9% on the official
  test set, above the benchmark's original MPNN and PGN baselines (92.0 and 93.0) and below
  the stronger Triplet-GMPNN (97.4). On SALSA-CLRS's 1,600-node Delaunay graphs, BFS
  keeps 70-78% of parents right against 56% for the best published baseline.
- Built from scratch: data generator with step-by-step traces, encode-process-decode
  message-passing network (PyTorch Geometric), pointer decoders, 190+ tests checked
  against NetworkX.

<img src="docs/v1_size_generalisation.png" alt="Parent accuracy vs test graph size for BFS and Bellman-Ford" width="520">

The longer-term goal: pin down which design choices make out-of-distribution
generalisation work, and which kinds of shift (size, degree, edge weights, graph family)
break it. Details: [model](#model-v1), [results](#results-v1), [design choices](#results-v2-which-design-choices-matter), [what breaks it](#results-v3-what-breaks-the-model-besides-size), [benchmark](#results-v4-how-it-compares-on-the-clrs-30-benchmark), [data](#data-v0).

## Status

| Stage | What | State |
| --- | --- | --- |
| v0 | Data generator for BFS and Bellman-Ford with step-by-step hints | Done |
| v1 | Encode-process-decode MPNN trained with hints | Done |
| v2 | Design-choice experiments (aggregation, hints, gating, extra steps) | Done |
| v3 | OOD robustness beyond size (degree, weight scale, graph family) | Done |
| v4 | Comparison on the CLRS-30 benchmark (and SALSA-CLRS for BFS) | Done |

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

## Results (v3): what breaks the model besides size

v1 and v2 tested bigger graphs, but in that data bigger also meant denser: average degree
grew from 5.2 at n = 16 to 11.1 at n = 256. v3 changes **one thing at a time** and scores
the v2 `max` and `min` models (3 seeds each, no retraining) on 19 new test sets:

| Group | Test sets | What changes | Held fixed |
| --- | --- | --- | --- |
| A | n = 16, 32, 64, 128, 256 | size | average degree 4.5 (as in training) |
| B | degree 3, 4.5, 8, 16, 32 | average degree | n = 64 |
| C | grids and trees, n = 16, 64, 256 | graph shape (and far longer paths) | weights 0-1 |
| D | weights x10, /10, 0.9-1.0 | edge weights | ER, n = 16 |

A fourth model, **`max_mixed`**, is the v2 `max` setup trained on a varied mix instead: half
ER graphs with degree 3-8, a quarter grids, a quarter trees, still 8-16 nodes (part E).
Sparse ER test sets are not forced to be connected, so some nodes can't be reached; they
must point at themselves, and no v2 model ever saw one in training. Each test set's steps,
degree and unreachable share are in [docs/v3/v3_data_stats.md](docs/v3/v3_data_stats.md).
As before, a difference counts as real only where the seed ranges don't overlap.

**Graphs fully correct** (mean over 3 seeds, min-max in brackets; selected test sets, the
rest are in [docs/v3/v3_table.md](docs/v3/v3_table.md)):

| Test set | BF max | BF min | BF max_mixed | BFS max | BFS min | BFS max_mixed |
| --- | --- | --- | --- | --- | --- | --- |
| n = 256, degree 4.5 | 55.0 (41-64.5) | 56.5 (46.5-69.5) | 52.0 (50.5-55) | 65.5 (0.5-100) | 99.3 (98.5-100) | 100 |
| n = 256, v2 (degree 11) | 21.2 (2-31.5) | 29.3 (13.5-42.5) | - | 100 | 100 | - |
| degree 3, n = 64 | 82.9 (80.8-85.2) | 84.0 (81.8-87.4) | 91.2 (89.4-93) | 34.2 (3.4-68) | 89.3 (84.2-97.6) | 99.9 |
| degree 32, n = 64 | 19.3 (13.8-25.8) | 22.5 (17.8-28.4) | 28.1 (26.8-29.4) | 100 | 100 | 100 |
| grid, n = 64 | 64.2 (58.3-69.7) | 61.9 (37.3-77) | 88.0 (86.3-89) | 0 | 66.7 (0-100) | 100 |
| tree, n = 64 | 62.9 (44-81.3) | 46.3 (9.3-87.7) | 89.4 (85-92.3) | 0 | 18.3 (0-29.3) | 43.3 (12-70.7) |
| grid, n = 256 | 4.3 (4-5) | 2.3 (0-6) | 11.3 (10-14) | 0 | 33.0 (0-91) | 54.7 (0-100) |
| tree, n = 256 | 22.3 (11-44) | 10.0 (0-23) | 24.3 (1-38) | 0 | 0 | 0.3 (0-1) |
| weights x10 | 0 | 0 | 0 | 82.9 (49.9-100) | 99.4 (98.1-100) | 93.4 (80.3-100) |
| weights /10 | 49.6 (47.1-53.7) | 47.8 (43.6-51.4) | 49.8 (47.4-52) | 100 | 100 | 100 |
| weights 0.9-1.0 | 97.6 (95.7-98.7) | 97.2 (96.3-98) | 95.2 (93.5-96.7) | 100 | 100 | 100 |

![Graphs fully correct vs size at fixed degree, with v2's growing-degree curve dashed](docs/v3/v3_size.png)

What this shows:

- **Part of v2's Bellman-Ford drop was density, not size.** At a fixed degree of 4.5, 55%
  of 256-node graphs come out fully correct, against 21% in v2 where degree grew to 11 (no
  overlap). Size still costs something: 98.6% at n = 16 falls to 55% at n = 256, as the
  number of rounds doubles.
- **Degree hurts Bellman-Ford on its own.** At n = 64, fully correct graphs fall from 88%
  at degree 4.5 to 53% at 16 and 19% at 32, while per-node accuracy stays above 97%. A node
  with 32 neighbours has 32 close offers to tell apart, and one slip spoils the graph.
  BFS doesn't mind high degree at all (100%): more neighbours just means fewer rounds.
- **The sparse, fixed-degree tests exposed two weak BFS seeds that v2 couldn't see.** In v2
  every BFS `max` seed was perfect at n = 256. Here one seed gets 0.5% of 256-node graphs
  right and 3% at degree 3. These are the two seeds whose validation accuracy sat at 99.94%
  after epoch 2-4 (training loss stuck around 0.01, against 0.0001 for the third seed), so
  their checkpoints are from epochs 1 and 2. v2's 256-node test graphs are dense and need
  only 4.8 BFS rounds on average (7.0 here), which hid the problem. `min` stays at 99% or more, and `max_mixed` at 100%.
- **Long, thin graphs are the hardest shift.** Trees and grids of 256 nodes need 24-38
  rounds on average (up to 63), against at most 8 (BFS) and 10 (Bellman-Ford) in training. Bellman-Ford gets
  4% of large grids and 22% of large trees fully right, and BFS almost none. Surprisingly,
  BFS does worse than Bellman-Ford here, already on 16-node trees (`max` 15%, `min` 86%).
- **Edge weights: scaling breaks Bellman-Ford, near-equal weights don't.** Multiplying all
  weights by 10 (which doesn't change any shortest path) drops it to 0% fully correct and
  25% of parents; dividing by 10 halves it. The weight encoder learned the training range,
  not comparisons. Near-equal weights were predicted to be hard but are easy: with almost
  equal costs the shortest path is simply the one with fewest edges.
- **BFS shouldn't look at weights, and mostly doesn't.** One `max` seed (and one
  `max_mixed` seed) loses graphs when weights are scaled x10: those models have learned to
  depend on an input that is irrelevant to BFS. Seed ranges overlap 100%, so this is a
  per-seed observation, not a general one. `min` is unaffected.
- **Varied training fixes what it shows, but not what it doesn't.** `max_mixed` fixes BFS
  almost everywhere (size, low degree, small grids and trees), gets unreachable nodes right
  (Bellman-Ford at n = 256: 93.5%, against 55% and 66% for the v2 `max` and `min` models), and lifts
  64-node grids and trees for Bellman-Ford from about 63% to 88-89%. It doesn't help with
  what it was never shown: 256-node graphs, high degree, or other weight scales.

![Graphs fully correct per graph shape](docs/v3/v3_shape.png)

More figures: [degree](docs/v3/v3_degree.png), [weights](docs/v3/v3_weights.png); full
tables with parent accuracy and accuracy on unreachable nodes:
[docs/v3/v3_table.md](docs/v3/v3_table.md).

**Predictions, written before running:** degree explains much of the v2 drop (yes, for
Bellman-Ford); BFS stays at 100% at fixed degree (no, for two `max` seeds); max and min
degrade gently with degree (per node yes, per graph no); shape is the hardest test and
trees are easier than grids for Bellman-Ford (yes, and yes at n = 256); x10 weights hurt
Bellman-Ford badly (yes, completely); near-equal weights hurt it somewhat (no); BFS ignores
weights (mostly); varied training fixes degree and shape but not weights (partly: only
at sizes it was shown).

Evaluation only, except part E: 6 runs of 20 epochs on a Colab L4, about 12 min each.
Per-model metrics are in `results/v3/`, part E's training logs in `results/v3_logs/`.
Reproduce with `notebooks/03_shift_v3.ipynb`, or:

```bash
python -m nar.generate --config configs/v3.yaml --out data/v3
python -m nar.shift evaluate --runs runs/v2 --data data/v3 --out results/v3
python -m nar.generate --config configs/v3_mixed.yaml --out data/v3_mixed      # part E
python -m nar.sweep --config configs/sweep_v3.yaml --out runs/v3
python -m nar.shift evaluate --runs runs/v3 --data data/v3 --out results/v3 --variants max_mixed
python -m nar.shift report --results results/v3 --v2-results results/v2 --out docs/v3
```

## Results (v4): how it compares on the CLRS-30 benchmark

Every number before v4 comes from our own data and rules. v4 runs the same model on the
standard benchmark papers use, so it can be put next to published results.
**[CLRS-30](https://github.com/google-deepmind/clrs)** (Veličković et al., 2022) fixes the
data, sizes and metric for 30 textbook algorithms, BFS and Bellman-Ford among them. Only
the model is ours:

| | CLRS-30 (v4) | Our earlier runs (v1-v3) |
| --- | --- | --- |
| Training data | CLRS's own 1,000 graphs, all n = 16 | 20,000 graphs, n = 8-16 |
| Checkpoint picked on | CLRS's 32 validation graphs, n = 16 | 1,000 graphs, n = 16 |
| Test data | CLRS's 32 graphs, n = 64 | our own, n = 16-256 |
| Graphs | ER with p = 0.25, not forced connected: average degree 3.8 at n = 16 but **16 at n = 64** | ER with p = 2 ln n / n, connected |
| BFS ties | only CLRS's parent (lowest index) counts | any equally short parent counts |
| Score | share of all test nodes whose parent is exactly CLRS's | parent accuracy, graphs fully correct |

The data is the official `CLRS30_v1.0.0` release, converted by `nar.clrs_data`. Our own
BFS and Bellman-Ford reproduce CLRS's output and number of steps on all 2,128 samples, so
the hints are the same. The model is the v2 `max` setup, plus two small changes to read
CLRS's inputs: a second node input, `pos` = node index / n, and training against the exact
BFS parent (`valid_parents: exact`). That way the model can learn CLRS's tie-break. It
trains for 10,240 steps of 32 graphs (320 epochs), matching CLRS's own training script
(10,000 steps, batch 32, learning rate 0.001, hidden size 128). Our learning rate decays
(cosine) where theirs is constant. The score is CLRS's own function, and a test runs their
`evaluation.py` on our predictions to check that the numbers match.

**CLRS-30 test score** (% of nodes with exactly the right parent, mean ± standard deviation
over seeds; published numbers from each paper's per-algorithm table):

| Model | Source | BFS | Bellman-Ford |
| --- | --- | --- | --- |
| **Ours** (MPNN, max, with hints) | this repo, 3 seeds | **100.00 ± 0.00** | **94.87 ± 1.16** |
| Deep Sets | Veličković et al. 2022, Table 2 | 98.63 ± 0.38 | 51.33 ± 0.85 |
| GAT | Veličković et al. 2022, Table 2 | 99.04 ± 0.21 | 87.91 ± 1.19 |
| Memnet | Veličković et al. 2022, Table 2 | 43.34 ± 0.04 | 40.04 ± 1.46 |
| MPNN | Veličković et al. 2022, Table 2 | 99.89 ± 0.05 | 92.01 ± 0.28 |
| PGN | Veličković et al. 2022, Table 2 | 99.63 ± 0.29 | 92.99 ± 0.34 |
| Triplet-GMPNN | Ibarz et al. 2022, Table 2 | 99.73 ± 0.04 | 97.39 ± 0.19 |

What this shows:

- **BFS is solved.** All 3 seeds get every node of every test graph right, including the
  exact tie-break. They reach 100% on the validation graphs by epoch 2-3.
- **Bellman-Ford beats the original CLRS baselines but not the stronger Triplet-GMPNN.**
  94.9% is above the CLRS paper's MPNN (92.0) and PGN (93.0), with no overlap, and below
  Ibarz et al.'s Triplet-GMPNN (97.4). Triplet-GMPNN has a richer processor (messages
  over triplets of nodes, gating), was tuned more, and in its paper trained on a larger,
  more varied data stream, so being below it was expected. Our edge over the CLRS MPNN may
  come from training rather than the architecture (the decaying learning rate lifted
  Bellman-Ford in v2), but we haven't tested that here.
- **Per node is high, per graph is low.** Only 5% of Bellman-Ford test graphs (seeds: 0%,
  3% and 12.5%) are fully right: with 64 nodes, one or two wrong parents is enough to miss
  one. Accuracy is 100% after the first step and slides to about 94% by the last (step 6-8),
  so errors build up during the run, as in v1. The test graphs are also 4x denser than
  training, which v3 showed is hard for Bellman-Ford on its own.
- **CLRS's validation set is too small to pick a checkpoint well.** All 6 runs reach 100%
  on the 32 validation graphs, so the choice among those epochs (BFS: the last, epoch 320;
  Bellman-Ford: epochs 112, 141 and 152, by our "ties go to the later epoch" rule) is
  partly arbitrary. That is a limit of the benchmark's setup, and it affects every model
  trained on it.

Full table with validation scores: [docs/v4/v4_table.md](docs/v4/v4_table.md).

### Part B: BFS on SALSA-CLRS, sparse graphs up to 1,600 nodes

**[SALSA-CLRS](https://github.com/jkminder/SALSA-CLRS)** (Minder et al., 2023) is a
sparser, larger-scale version of CLRS. For BFS it trains on 10,000 connected ER graphs of
4-16 nodes, and tests on ER, Watts–Strogatz (small-world rings) and Delaunay
(planar meshes) graphs of 16 to 1,600 nodes. We trained 3 BFS seeds on its training set
(the same model, 20 epochs), and also scored the 3 CLRS-trained BFS models above, without
retraining. The score is node accuracy (exact parent):

| Test set | Ours, trained on SALSA | Ours, trained on CLRS-30 | RecGNN (SALSA paper, Table 1) |
| --- | --- | --- | --- |
| ER, n = 160 | 99.2 ± 0.6 | 99.4 ± 0.2 | 99.5 |
| ER, n = 1,600 | 98.3 ± 0.9 | 98.8 ± 0.1 | 99.2 |
| Watts–Strogatz, n = 160 | 87.9 ± 2.1 | 86.6 ± 2.0 | 94.2 |
| Watts–Strogatz, n = 1,600 | 79.2 ± 1.6 | 78.8 ± 0.6 | 82.1 |
| Delaunay, n = 160 | 95.3 ± 4.4 | 96.3 ± 1.9 | 92.0 |
| Delaunay, n = 800 | 80.4 ± 9.8 | 82.8 ± 9.3 | 67.1 |
| Delaunay, n = 1,600 | 69.9 ± 13.8 | 77.6 ± 8.9 | 55.6 |

![BFS node accuracy vs size on SALSA-CLRS's three graph families](docs/v4/v4_salsa.png)

What this shows:

- **On large Delaunay graphs we are well ahead of the published baselines,** by 13-22
  points at 800-1,600 nodes. These are the graphs that need the most BFS rounds (about 23
  at n = 1,600, against at most 4 in training).
- **On ER we match them, and on Watts–Strogatz we are behind RecGNN,** by about 6 points
  at n = 160 and 3 at n = 1,600, while level with the paper's GIN and PGN baselines.
- **Training on CLRS's dense graphs transfers as well as training on SALSA's sparse
  ones.** The two training sets give the same scores within seed ranges everywhere.
- **Almost no large graph is solved completely.** Graphs fully right fall to 0-4% from
  160 nodes on Watts–Strogatz and Delaunay, and to 0-2% from 800 on ER. The SALSA paper
  reports the same pattern.
- **Seeds disagree a lot on large Delaunay graphs** (56% to 88% at n = 1,600). The paper's
  spread there is just as wide (±10-16).

Caveats: SALSA's models were trained *without* hints and ours with them. For sets of 800
and 1,600 nodes we score the first 200 of the 1,000 graphs (still over 160,000 nodes per
set), because our data keeps every BFS step. The paper uses 5 seeds, we use 3. Full table
with graph accuracy and all three published baselines:
[docs/v4/v4_salsa_table.md](docs/v4/v4_salsa_table.md).

Runs: 6 CLRS runs of 6-8 min and 3 SALSA runs of about 4 min on a Colab L4. Results are in
`results/v4/` and `results/v4_salsa/`, training logs in `results/v4_logs/`. Reproduce with
`notebooks/04_clrs_v4.ipynb`, or:

```bash
python -m nar.clrs_data --out data/clrs                 # official CLRS-30 data (86 MB)
python -m nar.sweep --config configs/sweep_v4.yaml --out runs/v4
python -m nar.evaluate run --run runs/v4/bfs__std__s* --data data/clrs --splits val test \
    --out results/v4/bfs.json                           # and the same for bellman_ford
python -m nar.clrs_report results/v4/bfs.json results/v4/bellman_ford.json --out docs/v4/v4_table.md
python -m nar.salsa_data --out data/salsa               # part B: SALSA-CLRS BFS data
python -m nar.sweep --config configs/sweep_v4_salsa.yaml --out runs/v4
python -m nar.shift evaluate --runs runs/v4 --data data/salsa --out results/v4_salsa --variants salsa std
python -m nar.salsa_report --results results/v4_salsa --out docs/v4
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
src/nar/shift.py           v3: score runs on the shift test sets, figures and tables
src/nar/clrs_data.py       v4: download and convert the official CLRS-30 BFS/Bellman-Ford data
src/nar/clrs_report.py     v4: our CLRS-30 scores next to the published ones
src/nar/salsa_data.py      v4 (optional): download and convert the SALSA-CLRS BFS data
src/nar/salsa_report.py    v4 (optional): SALSA-CLRS table and figure
configs/train_v1.yaml      v1 training settings (v2 options: lr_schedule, hints, gating)
configs/sweep_v2.yaml      the v2 sweep: 6 variants x 2 algorithms x 3 seeds
configs/v3.yaml            the 19 v3 test sets; v3_mixed.yaml, sweep_v3.yaml: part E
configs/sweep_v4.yaml      v4: the v2 max model on CLRS-30, 2 algorithms x 3 seeds
configs/sweep_v4_salsa.yaml  v4 (optional): the same model trained on SALSA-CLRS, BFS x 3 seeds
notebooks/                 00_explore_data, 01_train_v1, 02_sweep_v2, 03_shift_v3, 04_clrs_v4
results/                   v1-v4 metrics and training logs
tests/                     checked against NetworkX
```
