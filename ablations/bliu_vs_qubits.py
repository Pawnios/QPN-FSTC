"""Ablation: does QPN-FSTC's advantage over Liu et al.'s prototype grow with qubits?"""

import numpy as np

import make_figures as mf
from experiments.common import SHOTS, cfg

NAME = "bliu_vs_qubits"
FOLDER = "ablations/bliu_vs_qubits"
TITLE = "QPN-FSTC vs B-Liu (and classical, bypass) across qubit counts"
QUESTION = "Does QPN-FSTC's advantage over Liu et al.'s amplitude-average prototype grow with qubits?"
VARIES = "method: QPN-FSTC, B-Liu, classical Euclidean, circuit bypass; width 2, 4, 8, 10; 1/5-shot; seeds 0-4"
FIXED = "learned linear reduction, 3 layers"
HOW_TO_READ = ("At 1-shot QPN-FSTC and B-Liu are mathematically identical, so the 1-shot rows "
               "must match. The bypass layer has n x n parameters (4/16/64/100) against 6n+1 "
               "for the circuit, so it is parameter-matched only near 8.")
TABLE = {"rows": ["method", "shot", "features"], "col": "reduction"}
PAIRED = ("features", ["variant_b_liu", "classical_euclid", "bypass"])
METHODS = ("variant_b", "variant_b_liu", "classical_euclid", "bypass")


def configs(seeds, lr_for):
    return [cfg(m, k, s, lr_for, width=w) for m in METHODS for w in (2, 4, 8, 10)
            for k in SHOTS for s in seeds]


def figures(records, folder):
    recs = [dict(r, qubits=r["config"]["width"]) for r in records]
    mf.lines_vs_qubits(recs, folder, "accuracy_vs_qubits_by_method", "method_key", "Learned linear")
    gap_figure(recs, folder)
    mf.paired_differences(folder, "qpn_fstc_vs_rivals_paired")


def gap_figure(records, folder):
    g = mf.by(records, "method_key", "shot", "qubits", "seed")
    fig, ax = mf.plt.subplots(figsize=(3.4, 2.4))
    for shot, color in zip(mf.SHOTS, (mf.RED_COLOR["Learned linear"], mf.RED_COLOR["PCA"])):
        qs = sorted({r["qubits"] for r in records})
        means = []
        for q in qs:
            d = [g[("variant_b", shot, q, s)][0]["acc"] - g[("variant_b_liu", shot, q, s)][0]["acc"]
                 for s in range(10) if ("variant_b", shot, q, s) in g and ("variant_b_liu", shot, q, s) in g]
            means.append(np.mean(d) if d else np.nan)
            if d:
                mf.seed_dots(ax, [q] * len(d), d, color)
        ax.plot(qs, means, marker="o", ms=4, color=color, label=shot)
    ax.axhline(0, color="#191919", lw=0.8)
    ax.set_xlabel("Qubits")
    ax.set_ylabel("QPN-FSTC minus B-Liu (points)")
    ax.legend()
    mf.save(fig, folder, "qpn_fstc_minus_bliu_vs_qubits")
