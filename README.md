# A graph model for the time-dependent holographic entropies of three-dimensional vacuum wormholes: a second proof

**Arhan Canli** (Quantavane). Preprint, version 1.3, 26 December 2026 (version 1.0: 23 December 2026): [`paper/main.pdf`](paper/main.pdf). Not peer reviewed.

**Found first by Ansh Mishra and Aryan Senthilkumar.** The theorem below is in their public repository [anshM123/MAJOR](https://github.com/anshM123/MAJOR): on 15 November 2026 all inequalities with a contraction map, for arbitrary regions and every topology, and the static entropy cone when the parties are whole boundaries; on 28 November 2026 one finite graph for arbitrary regions with cutoffs, all static inequalities, and results with matter under assumptions. We did not know their work when version 1.0 was written. Our proof is separate, and this paper now presents it as a second proof. Please cite their work for the result.

In a static holographic spacetime the entropy of a boundary region is the area of a minimal surface (Ryu and Takayanagi, RT). These entropies obey many inequalities, for example the monogamy of mutual information. In a time-dependent spacetime the entropy is the area of an extremal surface (Hubeny, Rangamani and Takayanagi, HRT). Do these entropies obey the same inequalities? In general this is open.

**What was known in three bulk dimensions.** The strategy is due to Czech and Dong ([arXiv:1905.03787](https://arxiv.org/abs/1905.03787)): crossing of geodesics is decided by their end points, so every inequality can be reduced to strong subadditivity, in the universal cover. For simply connected bulks this proves all static inequalities that have a proof by a contraction map. For other bulks both sides of the inequality in the cover are infinite, as Grado-White, Grimaldi, Headrick and Hubeny pointed out ([arXiv:2407.07165](https://arxiv.org/abs/2407.07165)). They closed this gap for two boundaries and genus zero, and tested other wormholes numerically.

**What this paper contains.** A second proof. The infinite sums are replaced by a positive measure on the geodesics of one hyperbolic surface that is invariant under the fundamental group; the measure of the second surface is carried over by the end points. All quantities are then finite, the method covers arcs and closed curves with the homology condition, and it gives a graph. With matter it gives a finite graph under the assumptions (M1) to (M4). There is one example with all numbers.

**Theorem 1.** Let M be a globally hyperbolic vacuum wormhole of three-dimensional gravity with negative cosmological constant, with an orientable slice, any number of boundaries (at least one) and any genus, rotating or not, with non-extremal ends and without cusps or conical defects. For any choice of regions on a boundary time slice there is one finite graph with nonnegative weights whose minimum cuts are all HRT entropies at once, with small enough cutoffs.

**Corollary.** Every linear entropy inequality that holds for all static states, for any number of regions, holds for the HRT entropies of these spacetimes. If the cutoffs cancel in the inequality, it holds for the regularised entropies.

**What is not covered**
- Four or more bulk dimensions. There the question is open.
- Three-dimensional spacetimes with matter are covered only under the assumptions (M1) to (M4) of Section 5. The most important one is the existence of regular maximin slices with stable minimal curves.
- Extremal and massless ends, cusps, conical defects, non-orientable slices.
- Quantum corrections. All statements are about the leading order in G.

## Changes in version 1.3

Version 1.3 (26 December 2026): one reference is added, a Lean 4 proof by Tianyu Chen of one inequality for wormholes with three boundaries ([Physics Commons, issue 6776](https://github.com/OpenRSI-Foundation/physics-commons/issues/6776), 24 December 2026). No theorem, proof, number or program is changed.

## Changes in version 1.2

Version 1.2 (24 December 2026): wording only; no statement, proof, number or program is changed.

## Changes in version 1.1
Credit to Mishra and Senthilkumar on the first page, in the abstract and in the title ("a second proof"). The words "what is new" and "we complete the argument" of version 1.0 are withdrawn. Theorems, proofs and programs are unchanged.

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
