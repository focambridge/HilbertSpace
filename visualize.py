import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from greedy_algorithms import (
    t, TARGET, DICTIONARY, LABELS,
    pure_greedy, orthogonal_greedy, relaxed_greedy,
)

OUTDIR = os.path.dirname(os.path.abspath(__file__))

M = 25  # number of greedy steps to run

results = {
    "PGA (Pure Greedy)": pure_greedy(TARGET, M),
    "OGA (Orthogonal Greedy)": orthogonal_greedy(TARGET, M),
    "RGA (Relaxed Greedy)": relaxed_greedy(TARGET, M),
}

colors = {"PGA (Pure Greedy)": "tab:red",
          "OGA (Orthogonal Greedy)": "tab:blue",
          "RGA (Relaxed Greedy)": "tab:green"}

# ---------------------------------------------------------------
# Figure 1: convergence curves (error vs number of terms, log scale)
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 5))
for name, (approxs, errors, chosen) in results.items():
    ax.plot(range(1, M + 1), errors, marker="o", markersize=4,
            label=name, color=colors[name])
ax.set_yscale("log")
ax.set_xlabel("number of terms (m)")
ax.set_ylabel("residual norm ||f - f_m||  (log scale)")
ax.set_title("Convergence: error vs. number of dictionary terms used")
ax.legend()
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "fig1_convergence.png"), dpi=150)
plt.close(fig)

# ---------------------------------------------------------------
# Figure 2: reconstructed trajectory vs target, at a few checkpoints
# ---------------------------------------------------------------
checkpoints = [2, 5, 10, 25]
fig, axes = plt.subplots(len(checkpoints), 1, figsize=(8, 10), sharex=True)
for row, m in enumerate(checkpoints):
    ax = axes[row]
    ax.plot(t, TARGET, color="black", lw=1.5, alpha=0.6, label="target flight f(t)")
    for name, (approxs, errors, chosen) in results.items():
        ax.plot(t, approxs[m - 1], color=colors[name], lw=1.3,
                label=f"{name} (m={m})")
    ax.set_ylabel("altitude (a.u.)")
    ax.set_title(f"Reconstruction after m = {m} terms")
    if row == 0:
        ax.legend(loc="upper right", fontsize=8)
axes[-1].set_xlabel("time t")
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "fig2_reconstructions.png"), dpi=150)
plt.close(fig)

# ---------------------------------------------------------------
# Figure 3: which atoms get picked, and their weights, per algorithm
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)
for ax, (name, (approxs, errors, chosen)) in zip(axes, results.items()):
    idxs = [c[0] for c in chosen]
    weights = []
    # recompute actual coefficient contribution of each pick in final approx
    # (for display purposes, show |correlation at time of pick| as a proxy)
    for i, (idx, w) in enumerate(chosen):
        weights.append(abs(w) if w is not None else np.nan)
    picks_labels = [LABELS[i] for i in idxs]
    y_pos = np.arange(len(idxs))
    ax.barh(y_pos, weights, color=colors[name])
    ax.set_yticks(y_pos)
    ax.set_yticklabels(picks_labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_title(name)
    ax.set_xlabel("|coefficient| or step size at selection" if "OGA" not in name
                  else "correlation at selection (weights are jointly refit)")
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "fig3_atom_picks.png"), dpi=150)
plt.close(fig)

print("Saved: fig1_convergence.png, fig2_reconstructions.png, fig3_atom_picks.png")
for name, (approxs, errors, chosen) in results.items():
    print(f"{name}: error after 5 terms = {errors[4]:.4f}, after 25 terms = {errors[-1]:.4f}")