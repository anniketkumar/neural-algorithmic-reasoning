---
title: "Teaching a Graph Neural Network to Run BFS, and Finding Where It Breaks"
description: "I trained a GNN to execute BFS and Bellman-Ford step by step on 16-node graphs, then tested it on graphs 100x larger, on trees and meshes, and on the CLRS-30 benchmark."
tags: machinelearning, graphneuralnetworks, pytorch, algorithms
cover_image: https://raw.githubusercontent.com/anniketkumar/neural-algorithmic-reasoning/main/docs/model_diagram.png
---

# Teaching a Graph Neural Network to Run BFS, and Finding Where It Breaks

*Code, data and every number in this post: [github.com/anniketkumar/neural-algorithmic-reasoning](https://github.com/anniketkumar/neural-algorithmic-reasoning)*

Neural networks are famously good at pattern matching and famously bad at *procedures*.
Train one to find shortest paths on small graphs, test it on a graph ten times bigger,
and it usually falls apart. A classical algorithm doesn't have this problem: Dijkstra's
algorithm doesn't care how big the graph is.

**Neural algorithmic reasoning** asks whether a network can learn the procedure itself,
by imitating an algorithm one step at a time, so that it keeps working far outside the
data it was trained on [1]. I wanted to see how far that idea goes in practice, so I
built the whole pipeline from scratch for two classic graph algorithms, breadth-first
search (BFS) and Bellman-Ford, and then spent most of the project trying to break it.

This post is the story of four versions of that project: what worked, what didn't, two
bugs that taught me more than the successes, and how the result compares with published
models on the standard benchmark.

## Why graph neural networks fit this problem

A graph neural network (GNN) works in rounds. In each round of *message passing*, every
node collects messages from its neighbours, combines them, and updates its own state.

Now look at one step of Bellman-Ford: every node looks at each neighbour's current
distance plus the edge weight, and keeps the smallest. That's a round of message passing,
with *min* as the way to combine messages. BFS is the same with "is any neighbour
reached?". The structure of the network lines up with the structure of the algorithm, and
theory says that this kind of *alignment* is what lets a network learn an algorithm from
few examples [3] and extrapolate beyond its training data [4].

So the plan, following earlier work that trained one network on exactly these two
algorithms [2], was:

![Encode-process-decode architecture](https://raw.githubusercontent.com/anniketkumar/neural-algorithmic-reasoning/main/docs/model_diagram.png)

- **Encode** the inputs once: which node is the source, and each edge's weight.
- **Process**: run one message-passing step, then the *same step with the same weights*
  again, once per step of the real algorithm.
- **Decode** after every step: each node points at its predicted parent (a softmax over
  its neighbours), which is exactly what both algorithms output.

The key ingredient is **hints**. I recorded every intermediate step of the real algorithm,
and trained the network's prediction after round *t* against step *t* of the algorithm.
The network isn't just told the answer; it's shown how to get there.

## Version 1: can it learn the algorithm at all?

I trained on 20,000 random graphs with 8 to 16 nodes and tested on graphs with up to 256
nodes, 16 times larger.

**BFS was perfect.** Every node of every test graph got the right parent, at every size,
for all three random seeds.

**Bellman-Ford was more interesting.** Per node, it looked great: 99.5% of parents right
at 16 nodes, 98.4% at 256. But per *graph*, it collapsed: at 256 nodes only about 5% of
graphs were entirely right. With 256 nodes, being wrong about one or two of them is
enough to fail the graph.

![Parent accuracy vs graph size](https://raw.githubusercontent.com/anniketkumar/neural-algorithmic-reasoning/main/docs/v1_size_generalisation.png)

Looking at accuracy after each step showed something I didn't expect. Bellman-Ford's
mistakes peaked in the *middle* of the execution and were then partly repaired, because a
later round can overwrite a parent when a shorter path arrives. The network had learned
something that behaves like the algorithm, including its ability to self-correct.

## Version 2: which design choices actually matter?

Next I changed one design choice at a time and retrained each variant with three seeds:
how nodes combine messages (max, min, mean or sum), whether hints are used at all, and a
gated update.

Three results stood out:

1. **The aggregation function matters, in exactly the direction the theory predicts.**
   *min* and *max* can single out the one best offer, like Bellman-Ford does, and they
   clearly beat *sum* and *mean*. At 256 nodes, *min* got 29% of graphs fully right and
   *mean* got 0.2%.

2. **Hints are what make the network behave like the algorithm.** Without them, the final
   answers at training size were just as good, but the network got there by a different
   route: its intermediate parents matched the algorithm's only 43% of the time. Worse,
   when I let it run twice as many rounds as needed, which shouldn't change a finished
   algorithm, its accuracy fell from 98% to 72%. The hinted model didn't budge.

3. **The biggest single gain was boring.** Adding a learning rate that decays over training
   took fully correct 256-node graphs from 5% to 21%. No architecture change did as much.

![Graphs fully correct by aggregation function](https://raw.githubusercontent.com/anniketkumar/neural-algorithmic-reasoning/main/docs/v2/v2_aggregation.png)

### The bug: every BFS model was from epoch 1

While running this sweep I noticed every BFS checkpoint came from the very first epoch.
The trainer kept the *first* epoch with the best validation score, and BFS hits 100% on
validation in epoch 1. So every "trained" BFS model in Version 1 had seen one pass over
the data. It still scored 100%, which is why nobody would have noticed.

The fix was one character (`>=` instead of `>`, so ties keep the later epoch), and I
retrained everything. The lesson stuck with me: a model that "works" can still be the
wrong model, and the next version showed what that costs.

## Version 3: what breaks it besides size?

My size tests had a hidden flaw. With the standard random-graph recipe, bigger graphs are
also *denser*: average degree grew from 5 at 16 nodes to 11 at 256. So was Bellman-Ford
struggling with size, or with density?

Version 3 changed **one thing at a time**, with no retraining: size with degree held fixed,
degree with size held fixed, different graph shapes (grids and trees), and rescaled edge
weights.

- **Part of the "size" problem was density.** At a fixed degree, Bellman-Ford solved 55% of
  256-node graphs completely, against 21% before. And density hurts on its own: at 64
  nodes, going from degree 4.5 to degree 32 dropped fully correct graphs from 88% to 19%.
  A node with 32 neighbours has 32 close offers to tell apart.
- **Long, thin graphs are the hardest shift.** Large trees and grids need up to 63 rounds;
  training graphs needed at most 10. The BFS models, perfect on random graphs, solved
  almost none of the 256-node trees.
- **Multiplying every edge weight by 10 broke Bellman-Ford completely.** It doesn't change a
  single shortest path, but fully correct graphs went from about 98% to 0%. The network had
  learned the *range* of the weights it saw, not how to compare them.
- **The early checkpoints came back to bite.** Two BFS models that had legitimately peaked in
  epochs 1-2 looked perfect on dense test graphs, but one of them solved only 0.5% of
  sparse 256-node graphs.

![Graphs fully correct per graph shape](https://raw.githubusercontent.com/anniketkumar/neural-algorithmic-reasoning/main/docs/v3/v3_shape.png)

### The second bug: nodes nobody can reach

The sparse test graphs weren't forced to be connected, so some nodes couldn't be reached
from the source. By convention they should point at themselves. My scoring code gave them
*no* valid parent at all, so they could never be counted as right. Like the first bug, it
was invisible until the data changed, and fixing it before running Version 3 was the
difference between "the model fails on sparse graphs" and an honest measurement.

I also trained one model on a varied mix of graphs (sparse and dense random graphs, grids
and trees). It fixed almost everything *it was shown*, and nothing it wasn't: still no
help on 256-node graphs, very high degree or rescaled weights.

## Version 4: how does it compare with published models?

Up to here every number came from my own data and my own rules. To know whether "94%" is
good, I needed the same exam everyone else takes: **CLRS-30** [7], DeepMind's benchmark of
30 textbook algorithms. It fixes the training graphs (1,000 graphs of 16 nodes), the test
graphs (32 graphs of 64 nodes) and the metric.

Matching their setup took more care than training. I downloaded the official dataset and
checked that my own BFS and Bellman-Ford reproduce all 2,128 of their samples exactly. I
added the one extra input CLRS uses, and trained BFS to pick the exact parent CLRS
expects. I also checked my metric against their own evaluation code.

| Model | BFS | Bellman-Ford |
| --- | --- | --- |
| **Mine** (MPNN, max aggregation, hints) | **100.00 ± 0.00** | **94.87 ± 1.16** |
| MPNN, CLRS paper [7] | 99.89 ± 0.05 | 92.01 ± 0.28 |
| PGN, CLRS paper [7] | 99.63 ± 0.29 | 92.99 ± 0.34 |
| Triplet-GMPNN [8] | 99.73 ± 0.04 | 97.39 ± 0.19 |

BFS is solved outright. Bellman-Ford lands above the benchmark's original baselines and
below Triplet-GMPNN, a stronger and more heavily tuned model. That's the result I expected
going in, and I'm happy to report it as it is.

I also ran BFS on **SALSA-CLRS** [9], a newer benchmark with sparse graphs of up to 1,600
nodes in three families. On ordinary random graphs my model matched the published
baselines. On large Delaunay meshes, which need around 23 rounds of BFS against 3-4 on
average in training, it kept 70-78% of parents right, against 56% for the best published
model.

![BFS on SALSA-CLRS](https://raw.githubusercontent.com/anniketkumar/neural-algorithmic-reasoning/main/docs/v4/v4_salsa.png)

## What I took away from this

- **Alignment is real.** Choosing *min* or *max* aggregation, the operation the algorithm
  itself uses, mattered more than any other architectural choice.
- **Hints buy behaviour, not just accuracy.** Two models with the same final score can be
  doing completely different things, and only one of them keeps working when you run it
  longer.
- **"Bigger" is rarely just bigger.** Size, density, path length and weight scale move
  together in most datasets. Changing one at a time was the most useful thing I did.
- **Per-node accuracy flatters.** 98% of nodes right can mean 5% of graphs right. Report
  both.
- **Evaluation bugs hide behind good numbers.** Both of my bugs produced results that
  looked fine. I only found them because I kept asking where each number came from.

There's plenty left: learning *when* to stop instead of being told the number of steps,
making Bellman-Ford robust to the weight scale, and trying richer processors. But as an
answer to "can a GNN learn to run an algorithm, and where does that break?", I'm happy
with where this landed.

The full write-up, with every table, figure and command, is in the
[README](https://github.com/anniketkumar/neural-algorithmic-reasoning#readme).

<!-- Your "how I used AI tools" note goes here. -->

*Claude Code was used to assist with code writing and code review for this project.*

## References

1. P. Veličković and C. Blundell. [Neural Algorithmic Reasoning](https://arxiv.org/abs/2105.02761). *Patterns*, 2021.
2. P. Veličković, R. Ying, M. Padovano, R. Hadsell and C. Blundell. [Neural Execution of Graph Algorithms](https://arxiv.org/abs/1910.10593). *ICLR*, 2020.
3. K. Xu, J. Li, M. Zhang, S. S. Du, K. Kawarabayashi and S. Jegelka. [What Can Neural Networks Reason About?](https://arxiv.org/abs/1905.13211) *ICLR*, 2020.
4. K. Xu, M. Zhang, J. Li, S. S. Du, K. Kawarabayashi and S. Jegelka. [How Neural Networks Extrapolate: From Feedforward to Graph Neural Networks](https://arxiv.org/abs/2009.11848). *ICLR*, 2021.
5. J. Gilmer, S. S. Schoenholz, P. F. Riley, O. Vinyals and G. E. Dahl. [Neural Message Passing for Quantum Chemistry](https://arxiv.org/abs/1704.01212). *ICML*, 2017.
6. P. W. Battaglia et al. [Relational Inductive Biases, Deep Learning, and Graph Networks](https://arxiv.org/abs/1806.01261). 2018.
7. P. Veličković et al. [The CLRS Algorithmic Reasoning Benchmark](https://arxiv.org/abs/2205.15659). *ICML*, 2022.
8. B. Ibarz et al. [A Generalist Neural Algorithmic Learner](https://arxiv.org/abs/2209.11142). *LoG*, 2022.
9. J. Minder, F. Grötschla, J. Mathys and R. Wattenhofer. [SALSA-CLRS: A Sparse and Scalable Benchmark for Algorithmic Reasoning](https://arxiv.org/abs/2309.12253). *LoG*, 2023.
