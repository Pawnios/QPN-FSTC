"""Ablation: QPN-FSTC at 2, 4, 8 and 10 qubits x three feature reductions,
plus the query-support overlap measurement (fidelity-concentration check)."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

import make_figures as mf
from experiments.common import REDUCTIONS, SHOTS, cfg
from make_tables import REDUCTION

NAME = "qubits_and_reduction"
FOLDER = "ablations/qubits_and_reduction"
TITLE = "QPN-FSTC: number of qubits x feature reduction"
QUESTION = ("How does QPN-FSTC change with the number of qubits, and does the feature "
            "reduction matter? Do query-support overlaps shrink towards 1/2^n as qubits "
            "grow (fidelity concentration)?")
VARIES = "qubits 2, 4, 8, 10 (= input features); learned linear, PCA, LDA; 1/5-shot; seeds 0-4"
FIXED = "QPN-FSTC, 3 layers (depth 15), same episodes and training"
HOW_TO_READ = (
    "Qubit count and input width change together. Learned linear trains 780-3,900 parameters, "
    "PCA/LDA only 13-61 (circuit angles + temperature), so compare reductions with that in "
    "mind. overlaps/ holds |<q|psi>|^2 for same-class and other-class pairs of the seed-0, "
    "1-shot models: if both shrink to the 1/2^n level and become alike, overlaps concentrate.")
TABLE = {"rows": ["method", "shot", "qubits"], "col": "reduction"}


def configs(seeds, lr_for):
    return [cfg("variant_b", k, s, lr_for, width=w, reduction=r)
            for w in (2, 4, 8, 10) for r in REDUCTIONS for k in SHOTS for s in seeds]


# ------------------------------------------------------- overlap measurement

@torch.no_grad()
def episode_overlaps(model, emb, support, query):
    same, other = [], []
    n_way, k = support.shape[1], support.shape[2]
    for e in range(len(support)):
        states = model.embed(emb[torch.as_tensor(np.concatenate([support[e].ravel(),
                                                                 query[e].ravel()]))])
        s, q = states[:n_way * k], states[n_way * k:]
        f = (q.conj() @ s.T).abs().square().numpy()
        mask = np.repeat(np.arange(n_way), len(q) // n_way)[:, None] == np.repeat(np.arange(n_way), k)[None]
        same.append(f[mask])
        other.append(f[~mask])
    return np.concatenate(same), np.concatenate(other)


def after_runs(folder, records, episodes=300, keep=5000):
    from training import load_episodes, load_trained
    out = Path(folder) / "overlaps"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    data, rows = [], []
    for run in sorted(Path(folder).glob("variant_b_5way1shot_*_seed0/result.json")):
        model, emb, meta, c = load_trained(run.parent)
        s, q = load_episodes(c["data"], "test", 1, min(episodes, c["test_episodes"]))
        same, other = episode_overlaps(model, emb, s, q)
        n, red = c["width"], REDUCTION[c["reduction"]]
        rows.append({"qubits": n, "reduction": red, "random_state_level_1/2^n": 2.0 ** -n,
                     "same_class_mean": same.mean(), "same_class_median": np.median(same),
                     "other_class_mean": other.mean(), "other_class_median": np.median(other),
                     "same_over_other": same.mean() / other.mean()})
        data.append({"qubits": n, "reduction": red,
                     "same_class": rng.choice(same, min(keep, len(same)), replace=False).tolist(),
                     "other_class": rng.choice(other, min(keep, len(other)), replace=False).tolist()})
    (out / "overlaps.json").write_text(json.dumps(data))
    rows.sort(key=lambda r: (list(REDUCTION.values()).index(r["reduction"]), r["qubits"]))
    with open(out / "overlaps.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()}
                    for r in rows)


# ------------------------------------------------------------------- figures

def figures(records, folder):
    mf.lines_vs_qubits(records, folder, "accuracy_vs_qubits_by_reduction", "reduction", "QPN-FSTC")
    overlap_figure(folder)
    mf.gradient_norms(records, folder, "gradient_norms_vs_qubits", field="qubits")
    mf.runtime_vs_qubits(records, folder, "training_time_vs_qubits")


def overlap_figure(folder):
    path = Path(folder) / "overlaps" / "overlaps.json"
    if not path.exists():
        return
    data = json.loads(path.read_text())
    fig, axes = mf.plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True)
    ours, other = mf.COLOR["variant_b"], mf.COLOR["variant_b_liu"]
    for ax, red in zip(axes, REDUCTION.values()):
        items = sorted([d for d in data if d["reduction"] == red], key=lambda d: d["qubits"])
        if not items:
            ax.set_visible(False)
            continue
        pos = np.arange(len(items))
        for key, color, off in (("same_class", ours, -0.18), ("other_class", other, 0.18)):
            parts = ax.violinplot([np.log10(np.maximum(d[key], 1e-12)) for d in items],
                                  positions=pos + off, widths=0.34, showmedians=True)
            for b in parts["bodies"]:
                b.set_facecolor(color)
                b.set_alpha(0.5)
            for k in ("cmedians", "cmins", "cmaxes", "cbars"):
                parts[k].set_color(color)
                parts[k].set_linewidth(0.8)
        ax.scatter(pos, [-d["qubits"] * np.log10(2) for d in items], marker="_", s=120,
                   color="#191919", zorder=4)
        ax.set_xticks(pos)
        ax.set_xticklabels([d["qubits"] for d in items])
        ax.set_xlabel("Qubits")
        ax.set_title(red)
    axes[0].set_ylabel("log10 |<q|psi>|^2, test episodes")
    axes[-1].legend([mf.plt.Rectangle((0, 0), 1, 1, color=ours, alpha=0.5),
                     mf.plt.Rectangle((0, 0), 1, 1, color=other, alpha=0.5),
                     mf.plt.Line2D([], [], color="#191919", marker="_", ls="", ms=10)],
                    ["query vs same-class support", "query vs other-class support",
                     "1/2^n (random states)"], loc="center left", bbox_to_anchor=(1.0, 0.5))
    mf.save(fig, folder, "overlap_distributions_vs_qubits")
