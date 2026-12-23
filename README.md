# A graph model for the time-dependent holographic entropies of three-dimensional vacuum wormholes

**Arhan Canli** (Quantavane). Preprint, version 1.0, 23 December 2026: [`paper/main.pdf`](paper/main.pdf). Not peer reviewed.

In a static holographic spacetime the entropy of a boundary region is the area of a minimal surface (Ryu and Takayanagi, RT). These entropies obey many inequalities, for example the monogamy of mutual information. In a time-dependent spacetime the entropy is the area of an extremal surface (Hubeny, Rangamani and Takayanagi, HRT). Do these entropies obey the same inequalities? In general this is open.

**What was known in three bulk dimensions.** The strategy is due to Czech and Dong ([arXiv:1905.03787](https://arxiv.org/abs/1905.03787)): crossing of geodesics is decided by their end points, so every inequality can be reduced to strong subadditivity, in the universal cover. For simply connected bulks this proves all static inequalities that have a proof by a contraction map. For other bulks both sides of the inequality in the cover are infinite, as Grado-White, Grimaldi, Headrick and Hubeny pointed out ([arXiv:2407.07165](https://arxiv.org/abs/2407.07165)). They closed this gap for two boundaries and genus zero, and tested other wormholes numerically.

**What is new.** The infinite sums are replaced by a positive measure on the geodesics of one hyperbolic surface that is invariant under the fundamental group. All quantities are then finite, the method covers arcs and closed curves with the homology condition, and it gives a graph.

**Theorem 1.** Let M be a globally hyperbolic vacuum wormhole of three-dimensional gravity with negative cosmological constant, with an orientable slice, any number of boundaries (at least one) and any genus, rotating or not, with non-extremal ends and without cusps or conical defects. For any choice of regions on a boundary time slice there is one finite graph with nonnegative weights whose minimum cuts are all HRT entropies at once, with small enough cutoffs.

**Corollary.** Every linear entropy inequality that holds for all static states, for any number of regions, holds for the HRT entropies of these spacetimes. If the cutoffs cancel in the inequality, it holds for the regularised entropies.

**What is not covered**
- Four or more bulk dimensions. There the question is open.
- Three-dimensional spacetimes with matter are covered only under the assumptions (M1) to (M4) of Section 5. The most important one is the existence of regular maximin slices with stable minimal curves.
- Extremal and massless ends, cusps, conical defects, non-orientable slices.
- Quantum corrections. All statements are about the leading order in G.

## Programs
The programs do not enter the proof. They need Python 3 with `numpy`.

| Program | What it does |
|---|---|
| `programs/graph_theorem_test.py` | Tests the graph statement with whole numbers on four surfaces (disc, annulus, sphere with three holes, torus with one hole): least weight of a curve system, by enumeration, against the minimum cut. With two controls that give wrong cuts. |
| `programs/rotating_wormhole.py` | The example of Section 4: a rotating wormhole with three boundaries, its 15 entropies, the graph and its 15 minimum cuts. With a control that gives wrong cuts. |
| `programs/curves.py` | Common functions of the two programs. |

Run them with `cd programs`, then `./run_and_check.sh python3 graph_theorem_test.py` and `./run_and_check.sh python3 rotating_wormhole.py`. Each program prints one line that begins with `RESULT`. The enumeration uses curves up to a fixed word length.

## Use of artificial intelligence
Artificial intelligence was used for assistance. The author takes responsibility for the content.

## Licence
Copyright (c) 2026 Arhan Canli (Quantavane). Text: CC BY 4.0 (`LICENSE`). Programs: MIT (`LICENSE-CODE`).
