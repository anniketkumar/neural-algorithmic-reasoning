<div align="center">

# Teaching GNNs to Run Algorithms

**A graph neural network that learns to execute BFS and Bellman-Ford step by step,<br>
then a study of where that skill holds up and where it breaks.**

[![CI](https://github.com/anniketkumar/neural-algorithmic-reasoning/actions/workflows/ci.yml/badge.svg)](https://github.com/anniketkumar/neural-algorithmic-reasoning/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)
![PyTorch](https://img.shields.io/badge/PyTorch-PyG-ee4c2c)
![Tests](https://img.shields.io/badge/tests-190%2B-2ea44f)

[The idea](#the-idea) · [How it works](#how-it-works) · [Version 1](#version-1-can-it-learn-the-algorithm) · [Version 2](#version-2-which-design-choices-matter) · [Version 3](#version-3-what-breaks-it-besides-size) · [Version 4](#version-4-how-does-it-compare-on-the-standard-benchmark) · [Lessons](#lessons-and-limits) · [Reproduce](#reproduce) · [References](#references) · [Blog post](blog/teaching-gnns-to-run-algorithms.md)

</div>

---

## At a glance

Trained on small random graphs (8-16 nodes), tested on graphs up to 16x larger, on other
graph shapes, and on the standard CLRS-30 benchmark.

| | Question | Answer |
| --- | --- | --- |
| **Version 1** | Can a GNN learn to *run* BFS and Bellman-Ford? | **BFS: 100%** of parent pointers right at every size up to 256 nodes. **Bellman-Ford: 99.5% → 98.4%** per node, but only 5% of 256-node graphs fully right. |
| **Version 2** | Which design choices matter? | **min/max aggregation** beats sum/mean. **Step-by-step hints** keep it stable when run longer. A **decaying learning rate** lifted fully correct 256-node graphs from 5% to 21%. |
| **Version 3** | What breaks it besides size? | Part of the size drop was really **density**. **High degree**, **long thin graphs** (trees, grids) and **rescaled weights** break it. Varied training fixes only what it shows. |
| **Version 4** | How does it compare on the standard benchmark? | On **CLRS-30**: BFS **100%**, Bellman-Ford **94.9%**, above the benchmark's MPNN and PGN baselines, below Triplet-GMPNN. On **SALSA-CLRS**' 1,600-node Delaunay graphs: **70-78%** vs 56% for the best published baseline. |

<p align="center">
  <img src="docs/v1_size_generalisation.png" alt="Parent accuracy vs test graph size for BFS and Bellman-Ford" width="560">
</p>

Everything is built from scratch: a data generator that records every step of both
algorithms, an encode-process-decode message-passing network in PyTorch Geometric, pointer
decoders, a resumable experiment runner, converters for two public benchmarks, and 190+
tests checked against NetworkX.

## The idea

Neural networks are good at pattern matching but bad at *procedures*: ask one to find a
shortest path in a graph 10 times larger than any it trained on, and it usually falls
apart. **Neural algorithmic reasoning** [[1]](#references) asks whether a network can
learn the procedure itself, by imitating a classical algorithm one step at a time, so
that it keeps working far outside its training data.

Graph neural networks are a natural fit. In one round of message passing, every node
looks at its neighbours and updates its state, which is exactly the shape of a step of
breadth-first search (BFS) or Bellman-Ford [[12]](#references):

| Algorithm | One step | What a node keeps |
| --- | --- | --- |
| BFS | a node becomes reached if any neighbour is reached; its parent is that neighbour | reached? parent |
| Bellman-Ford | a node's distance becomes the smallest "neighbour's distance + edge weight" | distance, parent |

Earlier work trained a single network to execute exactly these two algorithms, step by
step [[2]](#references), and showed theoretically that networks whose structure *aligns*
with an algorithm learn it from fewer examples [[3]](#references) and extrapolate further
[[4]](#references). This project rebuilds that setup from scratch and then pushes on it:
which design choices actually matter, what kinds of distribution shift break it, and how
it does on the standard benchmarks [[7]](#references) [[9]](#references).

## How it works

<sub>Version 0 (data) and Version 1 (model)</sub>

### The data

Every graph is undirected and weighted, with node ids shuffled. Both algorithms run
**synchronously**: one recorded step is one round of message passing, the same
granularity the network imitates. Each step is saved as a **hint**:

| Algorithm | Hints per step (each `T x n`) | Output |
| --- | --- | --- |
| BFS | `reached` (0/1), `parent` | BFS-tree parent per node |
| Bellman-Ford | `dist` (`inf` if unreached), `parent` | shortest-path-tree parent per node |

The main dataset is Erdős–Rényi (ER) graphs: 20,000 training graphs of 8-16 nodes, and
test sets up to 256 nodes. Every split is reproducible byte for byte from its seed, and
the manifest records the config, git commit and a SHA-256 per shard.

<details>
<summary>Dataset splits and statistics</summary>

| Split | Family | n | Graphs | Mean degree | Mean T (BFS) | Mean T (Bellman-Ford) |
| --- | --- | --- | --- | --- | --- | --- |
| train | ER | 8-16 | 20,000 | 4.5 | 3.5 | 4.8 |
| val | ER | 16 | 1,000 | 5.2 | 3.7 | 5.4 |
| test_id | ER | 16 | 1,000 | 5.2 | 3.7 | 5.5 |
| test_n32 | ER | 32 | 1,000 | 6.7 | 4.0 | 6.9 |
| test_n64 | ER | 64 | 1,000 | 8.2 | 4.2 | 8.4 |
| test_n128 | ER | 128 | 500 | 9.6 | 4.4 | 9.9 |
| test_n256 | ER | 256 | 200 | 11.1 | 4.8 | 11.5 |

![Dataset statistics](docs/v0_stats.png)

Two properties matter later. With edge probability `p = 2 ln n / n`, **mean degree grows
with n** (4.5 to 11), so the size tests also shift density; Version 3 separates the two.
And ER graphs have small diameters, so **BFS barely needs more steps at n = 256 than at
n = 16** (4.8 vs 3.7), while Bellman-Ford's step count roughly doubles (11.5 vs 5.4).

</details>

### The model

![Encode-process-decode: inputs are encoded once, one message-passing step is repeated T - 1 times with shared weights, and a decoder predicts each node's parent after every step](docs/model_diagram.png)

An **encode-process-decode** network [[6]](#references), one per algorithm, about 215k
parameters:

- **Encoders** embed the inputs once: the is-source flag per node and the weight per edge.
- **Processor**: one message-passing step [[5]](#references) (message MLP, **max**
  aggregation, update MLP), applied T - 1 times with the **same weights**, with the encoded
  inputs fed in again every step.
- **Decoders** after every step: the parent as a **pointer** [[10]](#references) (a
  softmax over each node's incoming edges, self-loop included), plus "reached?" for BFS or
  the distance for Bellman-Ford.
- **Hints are targets only.** Every step's prediction is trained against that step of the
  real algorithm, but true hints are never fed back in, so training and testing run the
  same way. At test time the model gets only the graph, the weights and the source.

Two details turned out to matter:

- **Ties in BFS.** About 42% of BFS nodes have several equally short parents. Node ids
  aren't inputs, so the reference's lowest-id tie-break can't be learned, and any valid
  parent is accepted, in the loss and in the accuracy. (Version 4 adds an exact mode for
  benchmarks that require one specific parent.)
- **Messages carry the sender's inputs, not just its state.** The state starts at zero, so
  without this the first step can't tell a node that its neighbour is the source, and
  every prediction lags the algorithm by one hop.

Training: Adam [[15]](#references), learning rate 1e-3, batch 32, 20 epochs, gradient
clipping at 1.0; the checkpoint with the best validation accuracy (n = 16) is kept.

## Version 1: Can it learn the algorithm?

<sub>v1 · 3 seeds per algorithm · `configs/train_v1.yaml` · `notebooks/01_train_v1.ipynb`</sub>

Trained on ER graphs with 8 to 16 nodes, tested on new graphs with up to 256 nodes.
Numbers are the mean over 3 seeds, with the min-max in brackets.

| Test size n | 16 | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- |
| BFS, parent accuracy | 100% | 100% | 100% | 100% | 100% |
| BFS, graphs fully correct | 100% | 100% | 100% | 100% | 100% |
| Bellman-Ford, parent accuracy | 99.5% | 99.5% | 99.1% | 98.8% | 98.4% (98.0-98.8) |
| Bellman-Ford, graphs fully correct | 93.0% | 84.6% | 58.2% | 26.7% | 4.8% (1.5-8.5) |

<p align="center">
  <img src="docs/v1_graph_exact.png" alt="Share of graphs with every parent correct vs test graph size" width="520">
</p>

- **BFS is learned exactly.** Every node of every test graph is right, for all three
  seeds, up to 16 times the training size.
- **Bellman-Ford degrades slowly per node but sharply per graph.** Per-node accuracy only
  drops from 99.5% to 98.4%, yet at n = 256 only about 5% of graphs are entirely right,
  because one wrong node in 256 fails the graph. (Independent errors would give
  0.984^256 ≈ 1.6%, so errors cluster somewhat.)
- **Bellman-Ford makes its mistakes mid-execution and partly repairs them.** At n = 256,
  per-step accuracy dips to about 97% around steps 4-6, then climbs back to about 98.5%,
  because later rounds can overwrite a parent when a shorter path arrives.
- **Caveat:** bigger test graphs are also denser, and BFS needs barely more steps at
  n = 256 than in training, so BFS's result tests width more than length. Bellman-Ford
  does need more rounds than it trained on (up to 17 vs at most 10).

About 17 s (BFS) and 27 s (Bellman-Ford) per epoch on a Colab T4. BFS showed occasional
loss spikes once its loss was near zero, which a decaying learning rate later removed.

## Version 2: Which design choices matter?

<sub>v2 · 6 variants × 2 algorithms × 3 seeds · `configs/sweep_v2.yaml` · `notebooks/02_sweep_v2.ipynb`</sub>

Version 2 changes **one design choice at a time** and retrains, with the same data and 20
epochs. Every run here also uses a cosine learning-rate decay [[14]](#references),
including a fresh baseline, so compare variants with that baseline, not with Version 1. A
difference counts as real only where the seed ranges don't overlap.

| Variant | What changes |
| --- | --- |
| max (baseline) | Version 1 model + cosine learning-rate decay |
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

- **A decaying learning rate was the biggest single gain.** The same model gets 21% of
  256-node graphs fully right, against 4.8% in Version 1 (99.2% vs 98.4% per node).
- **Aggregation matters, in the direction alignment predicts** [[3]](#references)
  [[4]](#references). min and max can pick out the single best offer, as Bellman-Ford
  does, and are clearly ahead of sum and mean, already at the training size and
  increasingly beyond it. One surprise: mean is worse than sum.
- **Without hints the model gets the right answer by a different route.** Final accuracy
  at n = 16 is as good as with hints, but its parents after steps 1-2 match the
  algorithm's only 43% of the time (99% with hints). Run 2x longer than needed, its
  per-node accuracy at n = 256 falls from 97.8% to 72% (4x: 46%), while the hinted
  baseline stays at 99%. **Hints are what make the network behave like the algorithm.**
- **Gating gave no gain and less stability**: with 4x the steps, fully correct graphs at
  n = 64 drop from 79% to 19% (baseline: 78% to 72%). **min is the most stable variant.**

![Parent accuracy after each step at n = 64](docs/v2/v2_per_step.png)

<details>
<summary>BFS results for the same variants</summary>

**BFS, graphs fully correct** (mean over 3 seeds, min-max in brackets):

| Variant | n = 16 | 64 | 256 | 256, run 2x longer | 256, run 4x longer |
| --- | --- | --- | --- | --- | --- |
| max (baseline) | 100 | 100 | 100 | 64.8 (0-100) | 3.2 (0-9.5) |
| min | 100 | 100 | 100 | 100 | 66.7 (0-100) |
| mean | 100 | 99.7 (99.5-99.9) | 70.0 (49.5-95.5) | 88.3 (78.5-96.5) | 60.8 (45-82.5) |
| sum | 99.2 (97.7-100) | 98.2 (96.1-99.8) | 80.3 (46.5-99.5) | 3.8 (0-10) | 0 |
| nohints | 100 | 100 | 100 | 100 | 100 |
| gated | 100 | 100 | 100 | 100 | 100 |

- max, min, gated and no-hints all execute BFS perfectly at every size. mean and sum lose
  whole graphs at n = 256, and sum was unstable to train (two seeds ended with loss 0.57
  and 1.49, against about 0.0001 for max and min).
- Running longer separates them: a finished BFS should stay finished, but max-model graphs
  fall apart at 4x the steps and sum collapses already at 2x. Gated and no-hints models
  stay at 100% even at 4x, so for BFS gating *helps* stability, the opposite of
  Bellman-Ford.

More figures: [hints](docs/v2/v2_hints.png), [gating](docs/v2/v2_gating.png),
[extra steps](docs/v2/v2_extra_steps.png); full table: [docs/v2/v2_table.md](docs/v2/v2_table.md).

</details>

About 5.5 min (BFS) and 9 min (Bellman-Ford) per run on a Colab L4.

## Version 3: What breaks it besides size?

<sub>v3 · 19 test sets · `configs/v3.yaml` · `notebooks/03_shift_v3.ipynb`</sub>

In Versions 1 and 2, bigger test graphs were also denser (degree 5.2 at n = 16, 11.1 at
n = 256). Version 3 changes **one thing at a time** and scores the Version 2 `max` and
`min` models, with no retraining, on 19 new test sets:

| Group | Test sets | What changes | Held fixed |
| --- | --- | --- | --- |
| A | n = 16, 32, 64, 128, 256 | size | average degree 4.5 (as in training) |
| B | degree 3, 4.5, 8, 16, 32 | average degree | n = 64 |
| C | grids and trees, n = 16, 64, 256 | graph shape (and far longer paths) | weights 0-1 |
| D | weights x10, /10, 0.9-1.0 | edge weights | ER, n = 16 |

A fourth model, **`max_mixed`**, is the `max` setup trained on a varied mix instead: half
ER graphs with degree 3-8, a quarter grids, a quarter trees, still 8-16 nodes. Sparse
test sets aren't forced to be connected, so some nodes can't be reached; they must point
at themselves, which no Version 2 model ever saw in training.

**Graphs fully correct** (mean over 3 seeds, min-max in brackets; selected test sets):

| Test set | BF max | BF min | BF max_mixed | BFS max | BFS min | BFS max_mixed |
| --- | --- | --- | --- | --- | --- | --- |
| n = 256, degree 4.5 | 55.0 (41-64.5) | 56.5 (46.5-69.5) | 52.0 (50.5-55) | 65.5 (0.5-100) | 99.3 (98.5-100) | 100 |
| n = 256, Version 2 (degree 11) | 21.2 (2-31.5) | 29.3 (13.5-42.5) | - | 100 | 100 | - |
| degree 3, n = 64 | 82.9 (80.8-85.2) | 84.0 (81.8-87.4) | 91.2 (89.4-93) | 34.2 (3.4-68) | 89.3 (84.2-97.6) | 99.9 |
| degree 32, n = 64 | 19.3 (13.8-25.8) | 22.5 (17.8-28.4) | 28.1 (26.8-29.4) | 100 | 100 | 100 |
| grid, n = 64 | 64.2 (58.3-69.7) | 61.9 (37.3-77) | 88.0 (86.3-89) | 0 | 66.7 (0-100) | 100 |
| tree, n = 64 | 62.9 (44-81.3) | 46.3 (9.3-87.7) | 89.4 (85-92.3) | 0 | 18.3 (0-29.3) | 43.3 (12-70.7) |
| grid, n = 256 | 4.3 (4-5) | 2.3 (0-6) | 11.3 (10-14) | 0 | 33.0 (0-91) | 54.7 (0-100) |
| tree, n = 256 | 22.3 (11-44) | 10.0 (0-23) | 24.3 (1-38) | 0 | 0 | 0.3 (0-1) |
| weights x10 | 0 | 0 | 0 | 82.9 (49.9-100) | 99.4 (98.1-100) | 93.4 (80.3-100) |
| weights /10 | 49.6 (47.1-53.7) | 47.8 (43.6-51.4) | 49.8 (47.4-52) | 100 | 100 | 100 |
| weights 0.9-1.0 | 97.6 (95.7-98.7) | 97.2 (96.3-98) | 95.2 (93.5-96.7) | 100 | 100 | 100 |

![Graphs fully correct vs size at fixed degree, with Version 2's growing-degree curve dashed](docs/v3/v3_size.png)

- **Part of Version 2's Bellman-Ford drop was density, not size.** At a fixed degree of
  4.5, 55% of 256-node graphs come out fully correct, against 21% when degree grew to 11.
  Size still costs something: 98.6% at n = 16 falls to 55% at n = 256.
- **Degree hurts Bellman-Ford on its own.** At n = 64, fully correct graphs fall from 88%
  at degree 4.5 to 19% at degree 32, while per-node accuracy stays above 97%: a node with
  32 neighbours has 32 close offers to tell apart. BFS doesn't mind high degree at all.
- **The sparse tests exposed two weak BFS seeds** that Version 2 couldn't see: one gets
  0.5% of 256-node graphs right. Their checkpoints come from epochs 1 and 2, when
  validation accuracy sat at 99.94%; Version 2's dense test graphs need only 4.8 BFS
  rounds on average, which hid the problem.
- **Long, thin graphs are the hardest shift.** 256-node trees and grids need 24-38 rounds
  on average (up to 63), against at most 10 in training. Bellman-Ford gets 4% of large
  grids and 22% of large trees fully right, and BFS almost none.
- **Scaling the weights breaks Bellman-Ford.** Multiplying every weight by 10 changes no
  shortest path but drops it to 0% fully correct: the weight encoder learned the training
  range, not comparisons. Near-equal weights, predicted to be hard, are easy.
- **Varied training fixes what it shows, and nothing else.** `max_mixed` fixes BFS almost
  everywhere and lifts 64-node grids and trees for Bellman-Ford from about 63% to 88-89%,
  but doesn't help with 256-node graphs, high degree or other weight scales.

![Graphs fully correct per graph shape](docs/v3/v3_shape.png)

<details>
<summary>Predictions written before running, and more figures</summary>

- Degree explains much of the Version 2 drop: **yes**, for Bellman-Ford.
- BFS stays at 100% at fixed degree: **no**, for two `max` seeds.
- max and min degrade gently with degree: per node **yes**, per graph **no**.
- Shape is the hardest test, and trees are easier than grids for Bellman-Ford: **yes**, and
  **yes** at n = 256.
- x10 weights hurt Bellman-Ford badly: **yes**, completely. Near-equal weights hurt it
  somewhat: **no**. BFS ignores weights: **mostly**.
- Varied training fixes degree and shape but not weights: **partly**, only at sizes it was
  shown.

More figures: [degree](docs/v3/v3_degree.png), [weights](docs/v3/v3_weights.png); full
tables with accuracy on unreachable nodes: [docs/v3/v3_table.md](docs/v3/v3_table.md);
data statistics: [docs/v3/v3_data_stats.md](docs/v3/v3_data_stats.md).

</details>

Evaluation only, except the 6 `max_mixed` runs (about 12 min each on a Colab L4).

## Version 4: How does it compare on the standard benchmark?

<sub>v4 · CLRS-30 + SALSA-CLRS · `configs/sweep_v4.yaml`, `configs/sweep_v4_salsa.yaml` · `notebooks/04_clrs_v4.ipynb`</sub>

Every number so far came from my own data and rules. Version 4 runs the same model on
**CLRS-30** [[7]](#references), the benchmark papers in this field use, which fixes the
data, sizes and metric for 30 textbook algorithms. Only the model is mine:

| | CLRS-30 (Version 4) | Versions 1-3 |
| --- | --- | --- |
| Training data | CLRS's own 1,000 graphs, all n = 16 | 20,000 graphs, n = 8-16 |
| Checkpoint picked on | CLRS's 32 validation graphs, n = 16 | 1,000 graphs, n = 16 |
| Test data | CLRS's 32 graphs, n = 64 | my own, n = 16-256 |
| Graphs | ER with p = 0.25, not forced connected: degree 3.8 at n = 16 but **16 at n = 64** | ER with p = 2 ln n / n, connected |
| BFS ties | only CLRS's parent (lowest index) counts | any equally short parent counts |
| Score | % of all test nodes whose parent is exactly CLRS's | parent accuracy, graphs fully correct |

The data is the official `CLRS30_v1.0.0` release; my BFS and Bellman-Ford reproduce
CLRS's output and number of steps on all 2,128 samples, so the hints are identical. The
model is the Version 2 `max` setup plus two small changes to read CLRS's inputs: a
second node input, `pos` = node index / n, and training against the exact BFS parent, so
the tie-break can be learned. It trains for 10,240 steps of 32 graphs, matching CLRS's
own training script (which keeps the learning rate constant, where mine decays). The
score is CLRS's own function, and a test runs their `evaluation.py` on my predictions to
confirm the numbers match.

**CLRS-30 test score** (% of nodes with exactly the right parent, mean ± standard deviation
over seeds):

| Model | Source | BFS | Bellman-Ford |
| --- | --- | --- | --- |
| **This repo** (MPNN, max, with hints) | 3 seeds | **100.00 ± 0.00** | **94.87 ± 1.16** |
| Deep Sets | [[7]](#references), Table 2 | 98.63 ± 0.38 | 51.33 ± 0.85 |
| GAT | [[7]](#references), Table 2 | 99.04 ± 0.21 | 87.91 ± 1.19 |
| Memnet | [[7]](#references), Table 2 | 43.34 ± 0.04 | 40.04 ± 1.46 |
| MPNN | [[7]](#references), Table 2 | 99.89 ± 0.05 | 92.01 ± 0.28 |
| PGN | [[7]](#references), Table 2 | 99.63 ± 0.29 | 92.99 ± 0.34 |
| Triplet-GMPNN | [[8]](#references), Table 2 | 99.73 ± 0.04 | 97.39 ± 0.19 |

- **BFS is solved.** All 3 seeds get every node of every test graph right, including the
  exact tie-break; they reach 100% on validation by epoch 2-3.
- **Bellman-Ford beats the original CLRS baselines but not Triplet-GMPNN.** 94.9% is
  above the CLRS paper's MPNN (92.0) and PGN (93.0), with no overlap, and below
  Triplet-GMPNN (97.4) [[8]](#references), which has a richer processor, more tuning and,
  in its paper, a larger and more varied training stream. The edge over the CLRS MPNN may
  come from training rather than the architecture (the decaying learning rate lifted
  Bellman-Ford in Version 2), but that is untested here.
- **High per node, low per graph.** Only 5% of Bellman-Ford test graphs are fully right
  (seeds: 0%, 3%, 12.5%). Accuracy is 100% after the first step and slides to about 94%
  by the last, and the test graphs are 4x denser than training, which Version 3 showed is
  hard on its own.
- **CLRS's validation set is too small to pick a checkpoint well.** All 6 runs reach 100%
  on its 32 graphs, so the choice among those epochs is partly arbitrary, for every model
  trained on this benchmark.

### Part B: BFS on SALSA-CLRS, up to 1,600 nodes

**SALSA-CLRS** [[9]](#references) is a sparser, larger-scale version of CLRS. For BFS it
trains on 10,000 connected ER graphs of 4-16 nodes and tests on ER, Watts–Strogatz
(small-world rings) and Delaunay (planar meshes) graphs of 16 to 1,600 nodes. I trained 3
BFS seeds on its training set and also scored the 3 CLRS-trained models without
retraining. Score: node accuracy (exact parent), mean ± standard deviation.

| Test set | Trained on SALSA | Trained on CLRS-30 | RecGNN [[9]](#references), Table 1 |
| --- | --- | --- | --- |
| ER, n = 160 | 99.2 ± 0.6 | 99.4 ± 0.2 | 99.5 |
| ER, n = 1,600 | 98.3 ± 0.9 | 98.8 ± 0.1 | 99.2 |
| Watts–Strogatz, n = 160 | 87.9 ± 2.1 | 86.6 ± 2.0 | 94.2 |
| Watts–Strogatz, n = 1,600 | 79.2 ± 1.6 | 78.8 ± 0.6 | 82.1 |
| Delaunay, n = 160 | 95.3 ± 4.4 | 96.3 ± 1.9 | 92.0 |
| Delaunay, n = 800 | 80.4 ± 9.8 | 82.8 ± 9.3 | 67.1 |
| Delaunay, n = 1,600 | 69.9 ± 13.8 | 77.6 ± 8.9 | 55.6 |

![BFS node accuracy vs size on SALSA-CLRS's three graph families](docs/v4/v4_salsa.png)

- **On large Delaunay graphs, 13-22 points ahead of the published baselines.** These need
  the most BFS rounds: about 23 on average at n = 1,600, against 3-4 on average (at most
  7-9) in training.
- **Level on ER, behind RecGNN on Watts–Strogatz** (by about 6 points at n = 160 and 3 at
  n = 1,600), while level with the paper's GIN and PGN baselines.
- **Training on CLRS's dense graphs transfers as well as SALSA's sparse ones**: the two
  agree within seed ranges everywhere.
- **Almost no large graph is solved completely** (0-4% from 160 nodes on Watts–Strogatz
  and Delaunay), as the SALSA paper also reports, and seeds disagree a lot on large
  Delaunay graphs (56% to 88% at n = 1,600), as theirs do.

Caveats: SALSA's baselines were trained *without* hints and mine with them; for the 800-
and 1,600-node sets I score the first 200 of the 1,000 graphs (still over 160,000 nodes
per set); the paper uses 5 seeds, I use 3. Full tables:
[docs/v4/v4_table.md](docs/v4/v4_table.md), [docs/v4/v4_salsa_table.md](docs/v4/v4_salsa_table.md).

6 CLRS runs of 6-8 min and 3 SALSA runs of about 4 min on a Colab L4.

## Lessons and limits

**Bugs that taught me something**

- **The epoch-1 checkpoint.** The first trainer kept the *first* epoch with the best
  validation score. BFS hits 100% in epoch 1, so every BFS model in Version 1 was the
  epoch-1 model. Ties now keep the later epoch, and the BFS runs were retrained. Version 3
  later showed the cost of early checkpoints anyway: two seeds that legitimately peaked at
  epochs 1-2 failed on sparse graphs.
- **Nodes nobody can reach.** BFS's valid-parent mask gave unreachable nodes no valid
  parent at all, so they could never be scored right. It only surfaced once Version 3 used
  graphs that aren't forced to be connected.
- **The one-hop lag.** Without the sender's inputs in each message, the first step can't
  see the source, and every prediction trails the algorithm by one round.

**Limits**

- One architecture family (MPNN-style, max/min aggregation) and two algorithms; 3 seeds
  per setting, so small differences are reported only where seed ranges don't overlap.
- The model is told how many steps to run (the true T); it doesn't learn when to stop.
- Bellman-Ford rarely solves a large graph *completely*, and rescaled weights break it.
- Out-of-distribution generalisation in algorithmic reasoning is an active research area
  (see e.g. [[11]](#references)); this project measures it carefully on two algorithms
  rather than proposing a new method.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -e ".[dev]"
pytest
```

Each version has a Colab notebook in [`notebooks/`](notebooks) that runs it end to end
(QUICK mode first, then the real run). The equivalent commands:

<details>
<summary>All commands, Version 0 to Version 4</summary>

```bash
# Version 0: data (about 30 s and 180 MB on a laptop CPU)
python -m nar.generate --config configs/v0.yaml --out data/v0
python -m nar.stats data/v0 --out docs/v0_stats.png

# Version 1: one run per algorithm and seed, then evaluate and plot
python -m nar.train --algo bellman_ford --seed 0 --out runs/bellman_ford_s0
python -m nar.evaluate run --run runs/bellman_ford_s0 --out results/v1_bellman_ford.json
python -m nar.evaluate plot results/v1_*.json --out docs/v1_size_generalisation.png

# Version 2: the design-choice sweep (resumable)
python -m nar.sweep --config configs/sweep_v2.yaml --out runs/v2
python -m nar.compare evaluate --runs runs/v2 --data data/v0 --out results/v2
python -m nar.compare report --results results/v2 --out docs/v2

# Version 3: shift test sets, the max_mixed runs, report
python -m nar.generate --config configs/v3.yaml --out data/v3
python -m nar.shift evaluate --runs runs/v2 --data data/v3 --out results/v3
python -m nar.generate --config configs/v3_mixed.yaml --out data/v3_mixed
python -m nar.sweep --config configs/sweep_v3.yaml --out runs/v3
python -m nar.shift evaluate --runs runs/v3 --data data/v3 --out results/v3 --variants max_mixed
python -m nar.shift report --results results/v3 --v2-results results/v2 --out docs/v3

# Version 4: CLRS-30
python -m nar.clrs_data --out data/clrs                 # official data (86 MB download)
python -m nar.sweep --config configs/sweep_v4.yaml --out runs/v4
python -m nar.evaluate run --run runs/v4/bfs__std__s* --data data/clrs --splits val test \
    --out results/v4/bfs.json                           # and the same for bellman_ford
python -m nar.clrs_report results/v4/bfs.json results/v4/bellman_ford.json --out docs/v4/v4_table.md

# Version 4, part B: SALSA-CLRS BFS
python -m nar.salsa_data --out data/salsa
python -m nar.sweep --config configs/sweep_v4_salsa.yaml --out runs/v4
python -m nar.shift evaluate --runs runs/v4 --data data/salsa --out results/v4_salsa --variants salsa std
python -m nar.salsa_report --results results/v4_salsa --out docs/v4
```

</details>

All metrics and training logs behind the tables are in [`results/`](results), and every
figure in [`docs/`](docs) is regenerated from them.

<details>
<summary>Repository layout</summary>

```
src/nar/graphs.py          graph families (ER, grid, tree), weights, edge arrays
src/nar/algorithms/        bfs.py, bellman_ford.py: reference algorithms with hint traces
src/nar/sample.py          one graph -> one record of tensors
src/nar/generate.py        config -> shards + manifest; load_split()
src/nar/stats.py           per-split statistics and plot
src/nar/data.py            records -> PyG graphs (self-loops, padded hints, valid parents)
src/nar/model.py           encoders, processor, pointer decoder, NARModel
src/nar/losses.py          pointer cross-entropy, reached BCE, masked distance MSE
src/nar/train.py           training loop, checkpoints, logs
src/nar/evaluate.py        per-size and per-step metrics, extra steps, CLRS score, plots
src/nar/sweep.py           resumable grid of training runs from one YAML
src/nar/compare.py         Version 2: evaluate a sweep, comparison figures and table
src/nar/shift.py           Version 3: score runs on the shift test sets, figures and tables
src/nar/clrs_data.py       Version 4: download and convert the official CLRS-30 data
src/nar/clrs_report.py     Version 4: CLRS-30 scores next to the published ones
src/nar/salsa_data.py      Version 4: download and convert the SALSA-CLRS BFS data
src/nar/salsa_report.py    Version 4: SALSA-CLRS table and figure
configs/                   datasets (v0, v3, v3_mixed), training (train_v1), sweeps (v2-v4)
notebooks/                 00_explore_data, 01_train_v1, 02_sweep_v2, 03_shift_v3, 04_clrs_v4
results/                   metrics and training logs for every version
docs/                      figures and full tables
tests/                     190+ tests, algorithms checked against NetworkX
```

</details>

## References

1. P. Veličković and C. Blundell. **Neural Algorithmic Reasoning.** *Patterns*, 2021. [arXiv:2105.02761](https://arxiv.org/abs/2105.02761)
2. P. Veličković, R. Ying, M. Padovano, R. Hadsell and C. Blundell. **Neural Execution of Graph Algorithms.** *ICLR*, 2020. [arXiv:1910.10593](https://arxiv.org/abs/1910.10593)
3. K. Xu, J. Li, M. Zhang, S. S. Du, K. Kawarabayashi and S. Jegelka. **What Can Neural Networks Reason About?** *ICLR*, 2020. [arXiv:1905.13211](https://arxiv.org/abs/1905.13211)
4. K. Xu, M. Zhang, J. Li, S. S. Du, K. Kawarabayashi and S. Jegelka. **How Neural Networks Extrapolate: From Feedforward to Graph Neural Networks.** *ICLR*, 2021. [arXiv:2009.11848](https://arxiv.org/abs/2009.11848)
5. J. Gilmer, S. S. Schoenholz, P. F. Riley, O. Vinyals and G. E. Dahl. **Neural Message Passing for Quantum Chemistry.** *ICML*, 2017. [arXiv:1704.01212](https://arxiv.org/abs/1704.01212)
6. P. W. Battaglia et al. **Relational Inductive Biases, Deep Learning, and Graph Networks.** 2018. [arXiv:1806.01261](https://arxiv.org/abs/1806.01261)
7. P. Veličković, A. P. Badia, D. Budden, R. Pascanu, A. Banino, M. Dashevskiy, R. Hadsell and C. Blundell. **The CLRS Algorithmic Reasoning Benchmark.** *ICML*, 2022. [arXiv:2205.15659](https://arxiv.org/abs/2205.15659) · [code and data](https://github.com/google-deepmind/clrs)
8. B. Ibarz et al. **A Generalist Neural Algorithmic Learner.** *LoG*, 2022. [arXiv:2209.11142](https://arxiv.org/abs/2209.11142)
9. J. Minder, F. Grötschla, J. Mathys and R. Wattenhofer. **SALSA-CLRS: A Sparse and Scalable Benchmark for Algorithmic Reasoning.** *LoG*, 2023. [arXiv:2309.12253](https://arxiv.org/abs/2309.12253) · [code and data](https://github.com/jkminder/SALSA-CLRS)
10. P. Veličković, L. Buesing, M. C. Overlan, R. Pascanu, O. Vinyals and C. Blundell. **Pointer Graph Networks.** *NeurIPS*, 2020. [arXiv:2006.06380](https://arxiv.org/abs/2006.06380)
11. S. Mahdavi, K. Swersky, T. Kipf, M. Hashemi, C. Thrampoulidis and R. Liao. **Towards Better Out-of-Distribution Generalization of Neural Algorithmic Reasoning Tasks.** *TMLR*, 2023. [arXiv:2211.00692](https://arxiv.org/abs/2211.00692)
12. T. H. Cormen, C. E. Leiserson, R. L. Rivest and C. Stein. **Introduction to Algorithms.** MIT Press, 4th edition, 2022.
13. M. Fey and J. E. Lenssen. **Fast Graph Representation Learning with PyTorch Geometric.** *ICLR Workshop on Representation Learning on Graphs and Manifolds*, 2019. [arXiv:1903.02428](https://arxiv.org/abs/1903.02428)
14. I. Loshchilov and F. Hutter. **SGDR: Stochastic Gradient Descent with Warm Restarts.** *ICLR*, 2017. [arXiv:1608.03983](https://arxiv.org/abs/1608.03983)
15. D. P. Kingma and J. Ba. **Adam: A Method for Stochastic Optimization.** *ICLR*, 2015. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)

## Acknowledgements

[Claude Code](https://claude.com/claude-code) was used to assist with code writing and
code review. The CLRS-30 and SALSA-CLRS teams made their datasets and evaluation code
public, which made the Version 4 comparison possible. Built with
[PyTorch Geometric](https://pyg.org) [[13]](#references) and
[NetworkX](https://networkx.org); experiments ran on Google Colab.
