# Greedy Approximation Algorithms: PGA, OGA, RGA

A small, self-contained, self-explaining implementation of three classic
greedy approximation algorithms — **Pure Greedy (PGA)**, **Orthogonal
Greedy (OGA)**, and **Relaxed Greedy (RGA)** — applied to a toy problem:
reconstructing a synthetic flight altitude trajectory from a dictionary of
generic maneuver-shaped building blocks.

The code is intentionally verbose about *what it's doing and why*: running
it prints a walkthrough of the underlying math before showing the
algorithms in action, step by step.

---

## What problem is this solving?

You have a target — some function you want to approximate — and a
**dictionary**: a large, redundant set of candidate building-block
functions ("atoms"). The goal is to reconstruct the target as a **weighted
sum of a small number of atoms**:

```
c_1*g_1 + c_2*g_2 + ... + c_m*g_m  ≈  target
```

using as few terms as possible. Trying every possible combination is
infeasible, so these algorithms build the approximation **greedily** — one
atom at a time, always picking whichever atom currently explains the most
of what's left unexplained.

All three algorithms make the *same* selection at each step (pick the atom
best correlated with the current residual). They differ entirely in what
they do with the weights **after** picking that atom:

| Algorithm | After picking a new atom... | Cost per step | Accuracy |
|---|---|---|---|
| **PGA** (Pure Greedy) | Sets that atom's weight once, never revisits it | Cheapest | Worst (converges slowest) |
| **OGA** (Orthogonal Greedy) | Re-solves a full least-squares fit over *every* atom chosen so far | Most expensive (grows every step) | Best |
| **RGA** (Relaxed Greedy) | Re-solves a cheap 2-parameter blend between "everything chosen so far" and the new atom | Cheap, roughly constant | Nearly as good as OGA |

The weights, in every algorithm, are always being set to make the current
combination match the **target** — never anything else. What differs is
how much of the *previously chosen* weights get revisited each time a new
atom is added:

![What each algorithm does to weights when a new atom is picked](algorithm_comparison.png)

---

## Why "Hilbert space"?

The formal setting for this is a **Hilbert space**: a set of "vectors" —
which can be ordinary arrows, or entire functions — where you can add and
scale them, measure length and angle via an inner product, and trust that
anything you build up by summing pieces actually lands inside the space
(completeness).

Ordinary 3D space is a simple, finite-dimensional Hilbert space, but it
only lets you describe a single instant (one position, one velocity
reading). To treat a **whole trajectory** — altitude over an entire
flight — as one single object, you need a bigger, infinite-dimensional
Hilbert space: the space of functions of time. In this code that space is
discretized into `N = 500` time samples, and the inner product
`⟨f,g⟩ = Σ f·g · dt` approximates the continuous integral inner product
used in real function spaces (`L²`).

This isn't just scaffolding for the story — it's the actual structure
that lets the same three algorithms apply, unmodified, to signals,
images, and machine-learned prediction functions, all of which live in
their own versions of this kind of space.

---

## The toy example, concretely

- **`TARGET`**: a single synthetic flight's altitude profile. There is
  exactly one flight in this example. It's built by `make_target()` as a
  known combination of four maneuver shapes (three Gaussian bumps — a
  climb, a cruise-altitude adjustment, a descent — plus one sinusoidal
  "holding pattern" wobble) with added noise.
- **`DICTIONARY`**: ~70 generic maneuver-shaped atoms (Gaussian bumps at
  various times/widths, sinusoids at various frequencies/phases). These
  are **not** extracted from any real or simulated flight — they're
  hand-built template shapes that happen to live in the same function
  space as `TARGET`, so they can be combined with it.
- Running the code verifies, at runtime (not just by assertion), that
  three of `TARGET`'s four true generating pieces are *exact* dictionary
  atoms, and the fourth (the sine, with a phase not on the dictionary's
  grid) is only an approximate match — a deliberate seam so you can watch
  where and why reconstruction stays imperfect.

---

## How this relates to real ML algorithms

![Hilbert space to vector math to ML to prediction](pullthrough_chain.png)

These aren't just toy analogies — several mainstream ML methods are
literally instances of one of these three algorithms, with "atom"
replaced by "feature," "weak learner," or "training example":

- **PGA ↔ standard gradient boosting.** Boosting fits a new weak learner
  (typically a small decision tree) to whatever the current model gets
  wrong, adds it in, and never revisits earlier learners. That's PGA,
  with "tree" playing the role of "dictionary atom."
- **RGA ↔ gradient boosting with shrinkage.** Real boosting
  implementations (e.g. XGBoost) multiply each new tree by a
  `learning_rate` before adding it in, rather than trusting it fully.
  That's exactly RGA's relaxation step — the learning rate *is* the
  relaxation coefficient. Boosting-with-shrinkage, which is what most
  people actually run, is RGA, not textbook PGA.
- **OGA ↔ forward stepwise regression / orthogonal matching pursuit
  (OMP).** Pick one feature/atom at a time, but fully re-solve the joint
  regression over everything picked so far at every step.
- **Plain linear regression** is the non-greedy limit: solve for every
  weight simultaneously in one shot, rather than building the
  combination up incrementally.
- **LASSO** reaches a similarly sparse, weighted combination of features,
  but via a convex L1-penalized global optimization rather than
  sequential greedy selection.
- **Bagging / random forests sit outside this family entirely** — they
  fit trees independently and average them, with no residual-chasing or
  sequential dependency.

---

## Repository contents

This lives in its own subfolder if your repo hosts multiple projects:

```
your-repo/
└── greedy-approximation/
    ├── README.md
    ├── greedy_algorithms.py     # core implementation + self-contained explainer
    ├── visualize.py              # generates comparison plots (imports from above)
    ├── fig1_convergence.png      # error vs. number of terms, log scale
    ├── fig2_reconstructions.png  # reconstructed trajectory vs. target at checkpoints
    ├── fig3_atom_picks.png       # which atoms each algorithm picked, and their weights
    ├── algorithm_comparison.png  # conceptual diagram: weights across PGA/OGA/RGA
    └── pullthrough_chain.png     # conceptual diagram: Hilbert space -> ML -> prediction
```

---

## Running it

Requires Python 3 with `numpy` and `matplotlib`.

```bash
pip install numpy matplotlib
```

**To see the full explainer + step-by-step algorithm trace:**

```bash
python3 greedy_algorithms.py
```

This prints, in order: a plain-English definition of Hilbert space, how
the flight trajectory model maps onto it, what the dictionary elements
are (with a live-computed check of which ones are exact pieces of the
target), what each algorithm does conceptually, then a verbose per-step
trace for PGA, OGA, and RGA (which atom was picked, what weight it got,
how that weight was set/revised, and the residual norm after each step),
finishing with a summary comparison table.

**To generate the comparison plots:**

```bash
python3 visualize.py
```

This imports the algorithms from `greedy_algorithms.py` (quietly, without
the verbose trace) and produces the three PNG figures listed above.

### A macOS note

If you see `RuntimeWarning: divide by zero / overflow / invalid value
encountered in matmul` on macOS, this is a known spurious floating-point
flag from Apple's Accelerate BLAS backend on otherwise-benign matrix
multiplications — not an actual numerical error. The code already
verifies finiteness explicitly (`assert np.all(np.isfinite(...))`) at the
two points where this can occur, so if it ever *is* a real problem, you'll
get a clear assertion failure rather than a silent wrong answer. You can
confirm your BLAS backend with:

```bash
python3 -c "import numpy; numpy.show_config()"
```

---

## Tweaking the example

- `M` in `greedy_algorithms.py` / `visualize.py`: number of greedy steps
  to run.
- `make_dictionary()`: change the atom shapes, centers, widths,
  frequencies, or phases.
- `make_target()`: change what "true" combination of atoms (plus noise)
  the synthetic flight is built from.