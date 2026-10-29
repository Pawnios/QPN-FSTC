"""Paper-ready figures from results/*.json. Vector PDF, sized for a two-column
Elsevier layout (3.4 in single column, 7.0 in double).

    python figures.py --results_dir results --out_dir paper/figures
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
# colour-blind safe, distinguishable in greyscale
C = {"variant_b": "#0072B2", "variant_b_liu": "#E69F00", "variant_a": "#009E73",
     "classical_euclid": "#555555", "classical_cosine": "#999999",
     "bypass": "#CC79A7", "nearest_centroid": "#BBBBBB"}
PRETTY = {"nearest_centroid": "Nearest centroid", "classical_euclid": "Classical (Euclid)",
          "classical_cosine": "Classical (cosine)", "bypass": "Circuit bypass",
          "variant_a": "Variant A", "variant_b": "Variant B (density matrix)",
          "variant_b_liu": "Variant B-Liu (amplitude avg)"}
ORDER = list(PRETTY)


def load(results_dir):
    out = []
    for p in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(p) as f:
            out.append(json.load(f))
    return out


def agg(runs):
    per_seed = np.array([r["accuracy_mean"] for r in runs]) * 100
    pooled = np.concatenate([r["per_episode_accuracy"] for r in runs]) * 100
    return per_seed.mean(), 1.96 * pooled.std(ddof=1) / np.sqrt(len(pooled))


def fig_main(runs, out_dir):
    """Accuracy by method, grouped by shot."""
    g = defaultdict(list)
    for r in runs:
        c = r["config"]
        if (c["width"], c["n_layers"]) == (8, 3) and not c.get("no_entangle") \
                and not c.get("no_reupload") \
                and c.get("reduction", "learned_linear") == "learned_linear" \
                and not c.get("per_layer_features", False):
            g[(c["method"], c["k_shot"])].append(r)
    methods = [m for m in ORDER if any(k[0] == m for k in g)]
    if not methods:
        return
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    w, x = 0.38, np.arange(len(methods))
    for i, k in enumerate((1, 5)):
        means = [agg(g[(m, k)])[0] if (m, k) in g else np.nan for m in methods]
        errs = [agg(g[(m, k)])[1] if (m, k) in g else np.nan for m in methods]
        ax.bar(x + (i - 0.5) * w, means, w, yerr=errs, capsize=2,
               label=f"{k}-shot", color=["#0072B2", "#E69F00"][i], alpha=0.9)
    ax.axhline(20, ls=":", lw=0.8, c="k")
    ax.text(len(methods) - 0.4, 21, "chance", fontsize=6, ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels([PRETTY[m] for m in methods], rotation=20, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("FewRel 5-way, fixed test episodes")
    ax.legend(frameon=False)
    fig.savefig(os.path.join(out_dir, "fig_main.pdf"))
    plt.close(fig)


def fig_qubits(runs, out_dir):
    g = defaultdict(list)
    for r in runs:
        c = r["config"]
        if c["method"] == "variant_b" and c["k_shot"] == 1 and c["n_layers"] == 3 \
                and not c.get("no_entangle") and not c.get("no_reupload") \
                and c.get("reduction", "learned_linear") == "learned_linear" \
                and not c.get("per_layer_features", False):
            g[c["width"]].append(r)
    if len(g) < 2:
        return
    ws = sorted(g)
    m = [agg(g[w])[0] for w in ws]
    e = [agg(g[w])[1] for w in ws]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.errorbar(ws, m, yerr=e, marker="o", ms=4, lw=1.2, capsize=2, color=C["variant_b"])
    ax.set_xlabel("Number of qubits")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Variant B, 5-way 1-shot")
    ax.set_xticks(ws)
    fig.savefig(os.path.join(out_dir, "fig_qubits.pdf"))
    plt.close(fig)


def fig_depth(runs, out_dir):
    g = defaultdict(list)
    for r in runs:
        c = r["config"]
        if c["method"] == "variant_b" and c["k_shot"] == 1 and c["width"] == 8 \
                and not c.get("no_entangle") and not c.get("no_reupload") \
                and c.get("reduction", "learned_linear") == "learned_linear" \
                and not c.get("per_layer_features", False):
            g[c["n_layers"]].append(r)
    if len(g) < 2:
        return
    ls = sorted(g)
    m = [agg(g[l])[0] for l in ls]
    e = [agg(g[l])[1] for l in ls]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.errorbar(ls, m, yerr=e, marker="s", ms=4, lw=1.2, capsize=2, color=C["variant_b"])
    ax.set_xlabel("Re-uploading layers")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Circuit depth ablation")
    ax.set_xticks(ls)
    fig.savefig(os.path.join(out_dir, "fig_depth.pdf"))
    plt.close(fig)


def fig_gradnorms(runs, out_dir):
    """Trainability: circuit-parameter gradient norms over training."""
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    drawn = False
    for r in runs:
        c = r["config"]
        if c["seed"] != 0 or c["k_shot"] != 1 or not r.get("grad_norms"):
            continue
        if c["method"] not in ("variant_a", "variant_b", "variant_b_liu"):
            continue
        if c.get("reduction", "learned_linear") != "learned_linear" \
                or c.get("per_layer_features", False):
            continue
        if (c["width"], c["n_layers"]) != (8, 3):
            continue
        y = np.array(r["grad_norms"])
        ax.plot(np.arange(len(y)) * 10, y, lw=0.9,
                color=C[c["method"]], label=PRETTY[c["method"]])
        drawn = True
    if not drawn:
        plt.close(fig)
        return
    ax.set_yscale("log")
    ax.set_xlabel("Training episode")
    ax.set_ylabel(r"$\|\nabla_\theta \mathcal{L}\|$")
    ax.set_title("Circuit-parameter gradient norms")
    ax.legend(frameon=False)
    fig.savefig(os.path.join(out_dir, "fig_gradnorms.pdf"))
    plt.close(fig)


def fig_paired(runs, out_dir):
    """Per-episode paired scatter: does the quantum model fail where classical does?"""
    def get(m, k, seed=0):
        for r in runs:
            c = r["config"]
            if (c["method"], c["k_shot"], c["seed"], c["width"], c["n_layers"]) == \
                    (m, k, seed, 8, 3) and \
                    c.get("reduction", "learned_linear") == "learned_linear" \
                    and not c.get("per_layer_features", False):
                return np.array(r["per_episode_accuracy"])
        return None
    a, b = get("classical_euclid", 1), get("variant_b", 1)
    if a is None or b is None or len(a) != len(b):
        return
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    jitter = (np.random.default_rng(0).random(len(a)) - 0.5) * 0.04
    ax.scatter(a + jitter, b + jitter, s=4, alpha=0.25, color=C["variant_b"],
               edgecolors="none")
    ax.plot([0, 1], [0, 1], ls="--", lw=0.8, c="k")
    ax.set_xlabel("Classical ProtoNet, per-episode accuracy")
    ax.set_ylabel("Variant B, per-episode accuracy")
    ax.set_title(f"Paired episodes (n={len(a)}), 1-shot")
    fig.savefig(os.path.join(out_dir, "fig_paired.pdf"))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="results")
    p.add_argument("--out_dir", default="paper/figures")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    runs = load(args.results_dir)
    if not runs:
        print(f"no results in {args.results_dir}/")
        return
    for fn in (fig_main, fig_qubits, fig_depth, fig_gradnorms, fig_paired):
        fn(runs, args.out_dir)
    print("wrote:", sorted(os.listdir(args.out_dir)))


if __name__ == "__main__":
    main()
