"""Ablation: nearest centroid on train-only PCA at 2 ... 384 dimensions (no training).
Isolates the accuracy lost purely to compressing the 384 embedding numbers."""

import csv
import os
from pathlib import Path

import numpy as np

import make_figures as mf
from make_tables import blank

NAME = "dimension_sweep"
FOLDER = "ablations/dimension_sweep"
TITLE = "Nearest centroid vs number of dimensions (no training)"
QUESTION = "How much accuracy is lost purely by compressing the 384 numbers to fewer?"
VARIES = "PCA dimensions 2, 4, 8, 10, 16, 32, 64, 128, 384; plain PCA and z-scored PCA"
FIXED = "nearest centroid, PCA fitted on training sentences only, the same 1,000 test episodes"
HOW_TO_READ = ("Deterministic, so one number per cell. PCA-384 equals the raw embeddings. "
               "'PCA, z-scored' is what the PCA-based models in the other experiments receive.")
OUTPUT = "dimension_sweep.csv"
TABLE = {"rows": ["method", "shot", "dim"], "col": "reduction"}
DIMS = [2, 4, 8, 10, 16, 32, 64, 128, 384]


def nearest_centroid(z, support, query):
    accs = np.empty(len(support))
    labels = np.repeat(np.arange(query.shape[1]), query.shape[2])
    for e in range(len(support)):
        protos = z[support[e]].mean(axis=1)
        d2 = ((z[query[e].reshape(-1)][:, None] - protos[None]) ** 2).sum(-1)
        accs[e] = (d2.argmin(1) == labels).mean()
    return accs


def run(folder, data="data"):
    import json
    emb = np.load(os.path.join(data, "embeddings.npy")).astype(np.float64)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    meta = json.load(open(os.path.join(data, "meta.json")))
    rows = np.array([r for rel in sorted(meta["splits"]["train"])
                     for r in meta["splits"]["train"][rel]])
    mean = emb[rows].mean(axis=0)
    _, sv, vt = np.linalg.svd(emb[rows] - mean, full_matrices=False)
    explained = np.cumsum(sv ** 2) / np.sum(sv ** 2)
    eps = {k: np.load(os.path.join(data, f"episodes_test_{k}shot.npz")) for k in (1, 5)}
    with open(Path(folder) / "dimension_sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reduction", "dim", "shot", "accuracy_pct", "train_variance_explained_pct"])
        for d in DIMS:
            z = (emb - mean) @ vt[:d].T
            zs = (z - z[rows].mean(0)) / np.maximum(z[rows].std(0), 1e-12)
            for k, ep in eps.items():
                for red, feats in (("PCA", z), ("PCA, z-scored", zs)):
                    a = nearest_centroid(feats, ep["support"], ep["query"])
                    w.writerow([red, d, k, f"{a.mean() * 100:.2f}", f"{explained[d - 1] * 100:.2f}"])


def records(folder):
    out = []
    for row in csv.DictReader(open(Path(folder) / "dimension_sweep.csv")):
        out.append({**blank(), "method": "Nearest centroid (no training)",
                    "method_key": "nearest_centroid", "shot": f"{row['shot']}-shot",
                    "dim": int(row["dim"]), "reduction": row["reduction"], "seed": 0,
                    "acc": float(row["accuracy_pct"]), "n_params": 0})
    return out


def figures(recs, folder):
    fig, ax = mf.plt.subplots(figsize=(3.4, 2.6))
    for (red, shot), runs in mf.by(recs, "reduction", "shot").items():
        runs.sort(key=lambda r: r["dim"])
        ax.plot([r["dim"] for r in runs], [r["acc"] for r in runs], marker="o", ms=3,
                ls="-" if red == "PCA" else "--", lw=1.4 if red == "PCA" else 1.0,
                color=mf.RED_COLOR["Learned linear" if shot == "1-shot" else "PCA"],
                label=f"{red}, {shot}")
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32, 64, 128, 384])
    ax.set_xticklabels([2, 4, 8, 16, 32, 64, 128, 384])
    ax.axvline(8, color=mf.INK2, lw=0.8, ls=":")
    ax.set_xlabel("PCA dimensions (fitted on training sentences)")
    ax.set_ylabel("Nearest-centroid test accuracy (%)")
    ax.legend(fontsize=6)
    mf.save(fig, folder, "accuracy_vs_dimensions")
