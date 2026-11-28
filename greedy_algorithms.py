"""
Pure / Orthogonal / Relaxed Greedy Algorithms
==============================================

Toy problem: approximate a synthetic flight altitude profile f(t)
using a dictionary of unit-norm "maneuver" template functions
(climb bumps, descent bumps, holding-pattern wiggles, cruise drifts,
sinusoidal oscillations of various frequencies).

Everything lives in R^N (N time samples), treated as a discrete
approximation of L^2[0, T] with inner product <f,g> = sum(f*g) * dt.
"""

import numpy as np

rng = np.random.default_rng(42)

# ---------------------------------------------------------------
# 1. Time grid
# ---------------------------------------------------------------
N = 500
T = 1.0
t = np.linspace(0, T, N)
dt = t[1] - t[0]


def inner(f, g):
    """Discrete L^2 inner product."""
    return np.sum(f * g) * dt


def norm(f):
    return np.sqrt(inner(f, f))


def normalize(f):
    n = norm(f)
    return f / n if n > 1e-12 else f


# ---------------------------------------------------------------
# 2. Build the dictionary of "maneuver" atoms
# ---------------------------------------------------------------
def gaussian_bump(center, width):
    return np.exp(-0.5 * ((t - center) / width) ** 2)


def sine_atom(freq, phase=0.0):
    return np.sin(2 * np.pi * freq * t + phase)


def make_dictionary():
    atoms = []
    labels = []

    # Climb / descent bumps at various times and widths
    for center in np.linspace(0.05, 0.95, 19):
        for width in [0.02, 0.05, 0.09]:
            atoms.append(gaussian_bump(center, width))
            labels.append(f"bump(c={center:.2f},w={width:.2f})")

    # Oscillatory "holding pattern" atoms at various frequencies/phases
    for freq in [1, 2, 3, 5, 8, 13]:
        for phase in [0, np.pi / 2]:
            atoms.append(sine_atom(freq, phase))
            labels.append(f"sine(f={freq},p={phase:.2f})")

    atoms = [normalize(a) for a in atoms]
    return np.array(atoms), labels  # shape (n_atoms, N)


DICTIONARY, LABELS = make_dictionary()


# ---------------------------------------------------------------
# 3. Synthetic target flight trajectory
# ---------------------------------------------------------------
def make_target():
    # A "real flight" = combination of a few true maneuver shapes + noise
    f = (
        1.2 * gaussian_bump(0.15, 0.05)      # climb
        + 0.8 * gaussian_bump(0.55, 0.09)    # cruise-altitude bump
        - 0.6 * gaussian_bump(0.85, 0.05)    # descent
        + 0.3 * sine_atom(3, 0.4)            # holding-pattern wobble
    )
    f += 0.03 * rng.standard_normal(N)       # measurement noise
    return f


TARGET = make_target()


# ---------------------------------------------------------------
# 4. Greedy algorithms
# ---------------------------------------------------------------
def select_best_atom(residual, used_mask):
    """Pick dictionary atom with max |<residual, atom>| among unused atoms."""
    # On some BLAS backends (notably Apple's Accelerate, used by numpy on
    # macOS) this plain matmul can raise spurious divide/overflow/invalid
    # warnings due to internal SIMD/denormal handling, even though the
    # result is numerically correct. Verified: results are bit-identical
    # with and without this suppression on OpenBLAS. errstate is scoped
    # tightly here so it won't hide a genuine problem elsewhere.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        correlations = (DICTIONARY @ residual) * dt  # <residual, atom> for each atom
    assert np.all(np.isfinite(correlations)), "non-finite correlations: real bug, not a BLAS flag artifact"
    abs_corr = np.abs(correlations)
    abs_corr[used_mask] = -np.inf  # mask AFTER abs(), so masked atoms can't win
    idx = np.argmax(abs_corr)
    return idx, correlations[idx]


def pure_greedy(f, m_steps, verbose=False):
    """PGA: subtract single-atom projection each step, never revisit weights."""
    residual = f.copy()
    approx = np.zeros_like(f)
    used_mask = np.zeros(len(DICTIONARY), dtype=bool)
    chosen, errors, approximations = [], [], []

    for m in range(1, m_steps + 1):
        idx, c = select_best_atom(residual, used_mask)
        used_mask[idx] = True
        g = DICTIONARY[idx]
        approx = approx + c * g          # lock in this weight forever
        residual = residual - c * g
        chosen.append((idx, c))
        errors.append(norm(residual))
        approximations.append(approx.copy())
        if verbose:
            print(f"  step {m:2d}: picked {LABELS[idx]:<24s} "
                  f"weight={c:+.3f} (locked in, never revisited)  "
                  f"residual norm={errors[-1]:.4f}")

    return approximations, errors, chosen


def orthogonal_greedy(f, m_steps, verbose=False):
    """OGA: pick best atom, then re-solve least squares over ALL chosen atoms."""
    residual = f.copy()
    used_mask = np.zeros(len(DICTIONARY), dtype=bool)
    chosen_idx = []
    errors, approximations = [], []

    for m in range(1, m_steps + 1):
        idx, _ = select_best_atom(residual, used_mask)
        used_mask[idx] = True
        chosen_idx.append(idx)

        G = DICTIONARY[chosen_idx].T          # (N, k) chosen atoms as columns
        # rcond pinned explicitly (not None): as k grows, chosen atoms can
        # become near-collinear (dictionary has overlapping bump shapes),
        # and rcond=None's backend-dependent default handles that rank
        # deficiency inconsistently across BLAS/LAPACK implementations
        # (observed: fine on OpenBLAS/Linux, produces inf/nan on macOS
        # Accelerate). Pinning rcond truncates small singular values the
        # same way everywhere.
        coeffs, *_ = np.linalg.lstsq(G, f, rcond=1e-10)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            approx = G @ coeffs
        assert np.all(np.isfinite(approx)), "non-finite approx: real bug, not a BLAS flag artifact"
        residual = f - approx

        errors.append(norm(residual))
        approximations.append(approx.copy())
        if verbose:
            print(f"  step {m:2d}: picked {LABELS[idx]:<24s} "
                  f"then refit ALL {m} chosen weights jointly  "
                  f"residual norm={errors[-1]:.4f}")

    return approximations, errors, list(zip(chosen_idx, [None] * len(chosen_idx)))


def relaxed_greedy(f, m_steps, verbose=False):
    """RGA: G_m = a*G_{m-1} + beta*g_m, where (a,beta) come from a cheap
    2-parameter line search (fit f onto span{G_{m-1}, g_m}) rather than
    OGA's full k-dimensional refit over every atom chosen so far. This is
    the standard practical form of relaxed greedy: it only ever "looks
    back" at the aggregate approximation, not at each individual atom.
    """
    residual = f.copy()
    approx = np.zeros_like(f)
    used_mask = np.zeros(len(DICTIONARY), dtype=bool)
    chosen, errors, approximations = [], [], []

    for m in range(1, m_steps + 1):
        idx, _ = select_best_atom(residual, used_mask)
        used_mask[idx] = True
        g = DICTIONARY[idx]

        if m == 1:
            beta = inner(f, g)   # nothing to blend with yet
            approx = beta * g
            alpha_used = 0.0
        else:
            basis = np.column_stack([approx, g])       # (N, 2)
            (a, beta), *_ = np.linalg.lstsq(basis, f, rcond=1e-10)
            approx = a * approx + beta * g
            alpha_used = 1 - a

        residual = f - approx
        chosen.append((idx, alpha_used))
        errors.append(norm(residual))
        approximations.append(approx.copy())
        if verbose:
            print(f"  step {m:2d}: picked {LABELS[idx]:<24s} "
                  f"blended in at weight alpha={alpha_used:.3f} "
                  f"(only old-approx vs new-atom re-optimized, not every atom)  "
                  f"residual norm={errors[-1]:.4f}")

    return approximations, errors, chosen


# ---------------------------------------------------------------
# 5. Self-explainer: prints the concepts before running anything
# ---------------------------------------------------------------
def explain_hilbert_space():
    print("=" * 70)
    print("1. WHAT IS A HILBERT SPACE?")
    print("=" * 70)
    print("""
A Hilbert space is a set of "vectors" (which can be ordinary arrows,
or entire functions) where you can:
  1. Add them together and scale them, like normal vectors.
  2. Measure length and angle via an inner product <f,g> -- this
     is what lets you ask "how similar are these two things?" or
     "what's the best approximation of f using g?".
  3. Trust that sequences which look like they're converging to a
     limit actually converge to something INSIDE the space -- no
     gaps, no missing endpoint (this is "completeness").

Everyday example: ordinary 3D space (R^3) with normal vectors is a
simple, finite-dimensional Hilbert space. The interesting cases
(used below) let the "vectors" be entire functions instead.
""")


def explain_flight_model():
    print("=" * 70)
    print("2. HOW THE 3D FLIGHT MODEL MAPS ONTO THIS")
    print("=" * 70)
    print(f"""
A single instant of a flight (one position, or one velocity reading)
is just a point in R^3 -- a simple, finite Hilbert space.

But a WHOLE flight -- altitude over the full duration of the journey
-- is a function of time, f(t). To treat an entire trajectory as one
single "vector", we need a bigger, infinite-dimensional Hilbert
space: the space of ALL possible functions of time (every possible
altitude-over-time curve you could ever draw lives somewhere in this
space, not just real flights -- it's a purely abstract space of
functions, it doesn't "contain flight data" by itself).

In this script:
  - Time is discretized into N = {N} samples over t in [0, {T}].
  - A "vector" f is an array of {N} numbers: the altitude at each
    sampled instant.
  - The inner product is <f,g> = sum(f*g) * dt, which approximates
    the continuous integral inner product used in real L^2 function
    spaces.

THERE IS EXACTLY ONE FLIGHT IN THIS EXAMPLE: TARGET.
  TARGET is a single synthetic "real flight" altitude profile --
  one specific vector living in that function space, built from a
  few true maneuvers plus measurement noise (see make_target()).

  DICTIONARY (next section) is NOT made of flight data at all --
  it holds generic, hand-built template shapes that don't come from
  any recorded flight, real or synthetic. They're just candidate
  building blocks that happen to live in the same space as TARGET.

THE GOAL: reconstruct TARGET -- and only TARGET, the one flight --
as a weighted sum of a SMALL NUMBER of DICTIONARY atoms, using as
few terms as possible while staying close to the real shape.
""")


def explain_dictionary():
    print("=" * 70)
    print("3. WHAT THE DICTIONARY ELEMENTS ARE")
    print("=" * 70)
    n_bumps = sum(1 for l in LABELS if l.startswith("bump"))
    n_sines = sum(1 for l in LABELS if l.startswith("sine"))
    print(f"""
DICTIONARY is a library of {len(LABELS)} candidate "maneuver" shapes,
each one a unit-length vector living in the SAME function space as
TARGET (same {N}-sample grid), so they can be combined with it:

  - {n_bumps} Gaussian "bump" atoms: bump(center, width) -- a smooth
    rise-and-fall in altitude at a given time and duration. Think:
    a climb, a cruise-altitude adjustment, or a descent.
  - {n_sines} sinusoidal atoms: sine(freq, phase) -- a repeating
    oscillation. Think: a holding pattern, or periodic wobble.

These are generic mathematical templates, not extracted from any
real or simulated flight -- they're just plausible-looking shapes
chosen up front so the example has something interpretable to
select from. None of them is itself "the" flight, and none of them
individually needs to look anything like TARGET.

Does an atom "represent" one potential flight? Technically, yes --
each atom is a full function over the whole time domain, the same
type of object as TARGET, so in isolation it IS a valid (if often
unrealistic) point in the same space -- e.g. a lone bump that rises
and falls once, flat everywhere else. But conceptually they're
meant as reusable MANEUVER COMPONENTS you combine, not stand-alone
realistic flights on their own -- the same way a single musical
note is a valid sound, but nobody calls it a song.

Concretely, TARGET was built from 4 true pieces (see make_target()).
Checking those against DICTIONARY directly (not asserted -- actually
computed below):""")
    true_components = {
        "climb bump(0.15,0.05)": gaussian_bump(0.15, 0.05),
        "cruise bump(0.55,0.09)": gaussian_bump(0.55, 0.09),
        "descent bump(0.85,0.05)": gaussian_bump(0.85, 0.05),
        "sine(freq=3, phase=0.4)": sine_atom(3, 0.4),
    }
    for name, comp in true_components.items():
        comp_n = normalize(comp)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            correlations = (DICTIONARY @ comp_n) * dt
        idx = np.argmax(np.abs(correlations))
        exact = "EXACT MATCH" if abs(correlations[idx]) > 0.999 else "close but not exact"
        print(f"    {name:<26s} -> closest atom: {LABELS[idx]:<20s} "
              f"correlation={correlations[idx]:.4f}  ({exact})")
    print("""
So 3 of TARGET's 4 true pieces are literally already sitting in
DICTIONARY (correlation 1.0000) -- for those, an atom doesn't just
"represent" a plausible flight piece, it IS the exact piece TARGET
was built from. The 4th (the sine) only approximately matches --
its phase isn't in DICTIONARY, so no atom can fully capture it, and
that mismatch is part of why the residual never quite reaches zero.

THE GOAL, RESTATED PRECISELY: find weights c_1, c_2, ..., c_m and a
small set of atoms g_1, g_2, ..., g_m (picked from DICTIONARY) such
that
    c_1*g_1 + c_2*g_2 + ... + c_m*g_m  ~=  TARGET
using as few terms (small m) as possible. TARGET is the one and
only thing being reconstructed -- everything below is about how to
pick the g's and set/revise the c's to make that sum match TARGET
as closely as possible.
""")


def explain_algorithms():
    print("=" * 70)
    print("4. WHAT EACH ALGORITHM DOES")
    print("=" * 70)
    print("""
All three repeat the same first move at every step:
    look at what's currently unexplained (the "residual" = TARGET
    minus the current approximation so far), and pick whichever
    DICTIONARY atom correlates with that residual the most.

WHAT ARE THE WEIGHTS SET AGAINST? Always TARGET -- the one real
flight. Every weight, in every algorithm, exists to make the
weighted sum of chosen atoms look as much like TARGET as possible.
The algorithms differ only in HOW MUCH of the sum gets re-fit
against TARGET each time a new atom is added:

  PGA (Pure Greedy)
    The new atom's weight is set ONCE, at the moment it's picked,
    by fitting that single atom against the current residual, then
    it is NEVER touched again. Weights chosen in earlier steps are
    not re-checked against TARGET once later atoms are added, even
    if a different value would now fit TARGET better.

  OGA (Orthogonal Greedy)
    Every time a new atom is picked, ALL weights chosen so far are
    thrown out and RE-SOLVED from scratch as one joint least-squares
    fit of every chosen atom directly against TARGET. So a weight
    set at step 2 can and does get revised at step 3, step 4, etc.,
    whenever a later atom changes what the best combination looks
    like. Most accurate, but the fit gets bigger (more to re-solve)
    every step.

  RGA (Relaxed Greedy)
    Instead of re-fitting every individual atom's weight, RGA treats
    "everything approximated so far" as a single fixed unit and only
    re-solves a small 2-parameter fit: how much of the OLD combined
    approximation to keep, versus how much of the NEW atom to add
    in -- both chosen by fitting against TARGET. It revises the
    aggregate, not each atom individually. Nearly as accurate as
    OGA, without OGA's growing per-step cost.
""")


def print_summary_table(results):
    print("=" * 70)
    print("5. SUMMARY")
    print("=" * 70)
    print("""
Note on reading this: OGA's guarantee ("best possible fit for the
atoms chosen so far") only holds for a FIXED set of atoms. PGA and
OGA select different residuals after their first few steps, so they
end up choosing different atom subsets -- meaning OGA is not
mathematically guaranteed to beat PGA at every single m, only to
converge faster overall. Small, isolated crossovers at a specific m
can and do happen; look at the trend across steps, not one snapshot.
""")
    labels = list(results.keys())
    n_steps = len(next(iter(results.values()))[1])
    header = "step | " + " | ".join(f"{l:>10s}" for l in labels)
    print(header)
    print("-" * len(header))
    for i in range(n_steps):
        row = f"{i+1:4d} | " + " | ".join(f"{results[l][1][i]:>10.4f}" for l in labels)
        print(row)


if __name__ == "__main__":
    explain_hilbert_space()
    explain_flight_model()
    explain_dictionary()
    explain_algorithms()

    M = 15
    results = {}
    for label, name, fn in [
        ("PGA", "Pure Greedy", pure_greedy),
        ("OGA", "Orthogonal Greedy", orthogonal_greedy),
        ("RGA", "Relaxed Greedy", relaxed_greedy),
    ]:
        print("=" * 70)
        print(f"RUNNING {label} ({name}) for {M} steps")
        print("=" * 70)
        approxs, errs, chosen = fn(TARGET, M, verbose=True)
        results[label] = (approxs, errs, chosen)
        print(f"  -> {label} final residual norm after {M} terms: {errs[-1]:.4f}\n")

    print_summary_table(results)