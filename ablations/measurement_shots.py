"""Ablation: finite measurement shots (hardware-noise check), no retraining.

Takes the trained QPN-FSTC and B-Liu models of the main comparison and replaces
the exact overlaps by estimates from N measurements per (query, support) pair:

  QPN-FSTC  swap test: P(0) = (1 + F) / 2 with F = |<q|psi>|^2, so F_hat = 2 n0/N - 1
  B-Liu     Hadamard test: N/2 shots for Re<psi|q> and N/2 for Im<psi|q>
            (needs the complex overlap), then |mean_i overlap_hat|^2
Both spend N measurements per pair. The temperature does not change the winner.
"""

import json
from pathlib import Path

import numpy as np
import torch

import make_figures as mf
from make_tables import REDUCTION, blank, method_name

NAME = "measurement_shots"
FOLDER = "ablations/measurement_shots"
TITLE = "Finite measurement shots (hardware-noise check)"
QUESTION = ("If overlaps were measured on hardware instead of computed exactly, which "
            "prototype degrades more gracefully: QPN-FSTC (swap test) or B-Liu (Hadamard test)?")
VARIES = "measurement shots per overlap: 100, 1,000, 10,000, and exact"
FIXED = "the trained main-comparison models (8 qubits, all 3 reductions, 5 seeds); no retraining"
HOW_TO_READ = ("Both methods spend the same number of measurements per (query, support) pair. "
               "Read along a row: how fast does accuracy approach the exact column?")
OUTPUT = "measurement_shots.json"
TABLE = {"rows": ["method", "shot", "reduction"], "col": "measurement shots"}
NEEDS = "main_comparison"
SHOT_COUNTS = (100, 1000, 10000)


@torch.no_grad()
def exact_overlaps(model, emb, support, query):
    out, n_sup = [], support.shape[1] * support.shape[2]
    for e in range(len(support)):
        st = model.embed(emb[torch.as_tensor(np.concatenate([support[e].ravel(), query[e].ravel()]))])
        out.append((st[n_sup:] @ st[:n_sup].conj().T).resolve_conj().numpy())   # <psi_i|q>
    return out


def noisy_scores(ov, method, n_way, k, shots, rng):
    if method == "variant_b":
        f = np.abs(ov) ** 2
        if shots:
            f = 2 * rng.binomial(shots, (1 + f) / 2) / shots - 1
        return f.reshape(-1, n_way, k).mean(-1)
    re, im = ov.real, ov.imag
    if shots:
        h = shots // 2
        re = 2 * rng.binomial(h, np.clip((1 + re) / 2, 0, 1)) / h - 1
        im = 2 * rng.binomial(h, np.clip((1 + im) / 2, 0, 1)) / h - 1
    m = (re + 1j * im).reshape(-1, n_way, k).mean(-1)
    return np.abs(m) ** 2


def run(folder, source):
    from training import load_episodes, load_trained
    runs = sorted(r.parent for m in ("variant_b", "variant_b_liu")
                  for r in Path(source).glob(f"{m}_5way*/result.json"))
    recs = []
    for run_dir in runs:
        model, emb, meta, c = load_trained(run_dir)
        s, q = load_episodes(c["data"], "test", c["k_shot"], c["test_episodes"])
        ovs = exact_overlaps(model, emb, s, q)
        labels = np.repeat(np.arange(c["n_way"]), c["n_query"])
        for shots in (0,) + SHOT_COUNTS:
            rng = np.random.default_rng(1000 * c["seed"] + shots)
            acc = [float((noisy_scores(ov, c["method"], c["n_way"], c["k_shot"], shots, rng)
                          .argmax(1) == labels).mean()) for ov in ovs]
            recs.append({"method_key": c["method"], "shot": f"{c['k_shot']}-shot",
                         "reduction": REDUCTION[c["reduction"]], "seed": c["seed"],
                         "measurement shots": f"{shots:,}" if shots else "exact",
                         "acc": float(np.mean(acc)) * 100})
    (Path(folder) / "measurement_shots.json").write_text(json.dumps(recs))
    print(f"   measurement shots: {len(runs)} trained models re-scored")


def records(folder):
    path = Path(folder) / "measurement_shots.json"
    if not path.exists():
        return []
    return [{**blank(), **r, "method": method_name(r["method_key"])}
            for r in json.loads(path.read_text())]


def figures(recs, folder):
    reds = [r for r in REDUCTION.values() if any(x["reduction"] == r for x in recs)]
    fig, axes = mf.plt.subplots(2, len(reds), figsize=(7.0, 4.8), sharey="row", squeeze=False,
                                layout="constrained")
    for i, shot in enumerate(mf.SHOTS):
        for j, red in enumerate(reds):
            ax = axes[i, j]
            for (m,), runs in mf.by([r for r in recs if r["shot"] == shot and r["reduction"] == red],
                                    "method_key").items():
                g = mf.by(runs, "measurement shots")
                ns = list(SHOT_COUNTS)
                ax.plot(ns, [np.mean([r["acc"] for r in g[(f"{n:,}",)]]) for n in ns], marker="o",
                        ms=4, color=mf.COLOR[m], label=method_name(m))
                ax.axhline(np.mean([r["acc"] for r in g[("exact",)]]), color=mf.COLOR[m],
                           ls="--", lw=1)
            mf.chance(ax)
            ax.set_xscale("log")
            ax.set_title(f"{red}, 5-way {shot}")
            if i == 1:
                ax.set_xlabel("Measurements per overlap")
        axes[i, 0].set_ylabel("Test accuracy (%)")
    axes[0, -1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), title="dashed = exact")
    mf.save(fig, folder, "accuracy_vs_measurement_shots")
