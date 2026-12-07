"""Nearest centroid on train-only PCA projections at several dimensions.

Isolates the accuracy lost purely to dimensionality: no training, no seeds.
Uses the same L2-normalised embeddings and the same fixed test episodes as qpn.py.
numpy only (PCA via SVD), so it runs without torch/pennylane/sklearn.

    python nc_dim_sweep.py
"""

import argparse
import csv
import json
import os

import numpy as np

DIMS = [2, 4, 8, 10, 16, 32, 64, 128, 384]


def load_embeddings(data_dir):
    emb = np.load(os.path.join(data_dir, "embeddings.npy")).astype(np.float64)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)          # same as qpn.load_data
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    assert emb.shape == (meta["n_instances"], meta["dim"])
    return emb, meta


def train_rows(meta):
    rows = np.array([r for rel in sorted(meta["splits"]["train"])
                     for r in meta["splits"]["train"][rel]], dtype=np.int64)
    other = {r for s in ("val", "test") for rs in meta["splits"][s].values() for r in rs}
    assert not other.intersection(rows.tolist()), "train rows leak into val/test"
    return rows


def fit_pca(x_train):
    """Principal axes from training rows only (full SVD, deterministic)."""
    mean = x_train.mean(axis=0)
    _, _, vt = np.linalg.svd(x_train - mean, full_matrices=False)
    return mean, vt                                              # rows of vt = components


def nearest_centroid(z, support, query):
    """Per-episode accuracy; prototype = mean support vector, squared Euclidean."""
    accs = np.empty(len(support))
    n_way, n_query = query.shape[1], query.shape[2]
    labels = np.repeat(np.arange(n_way), n_query)
    for e in range(len(support)):
        protos = z[support[e]].mean(axis=1)                     # (n_way, d)
        q = z[query[e].reshape(-1)]                              # (n_way*n_query, d)
        d2 = ((q[:, None, :] - protos[None, :, :]) ** 2).sum(-1)
        accs[e] = (d2.argmin(1) == labels).mean()
    return accs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results/nc_dim_sweep.csv")
    args = p.parse_args()

    emb, meta = load_embeddings(args.data)
    rows = train_rows(meta)
    mean, vt = fit_pca(emb[rows])
    centred = emb - mean
    episodes = {k: np.load(os.path.join(args.data, f"episodes_test_{k}shot.npz")) for k in (1, 5)}

    results = []
    # reference: raw 384-d embeddings, exactly what qpn.py's nearest_centroid does
    for k, ep in episodes.items():
        a = nearest_centroid(emb, ep["support"], ep["query"])
        results.append(("raw", 384, k, a))

    for d in DIMS:
        z = centred @ vt[:d].T                                   # plain PCA projection
        train_z = z[rows]
        zs = (z - train_z.mean(0)) / np.maximum(train_z.std(0), 1e-12)   # train-only z-score
        for k, ep in episodes.items():
            results.append(("pca", d, k, nearest_centroid(z, ep["support"], ep["query"])))
            results.append(("pca_zscored", d, k, nearest_centroid(zs, ep["support"], ep["query"])))

    explained = np.cumsum(np.linalg.svd(emb[rows] - mean, compute_uv=False) ** 2)
    explained /= explained[-1]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reduction", "dim", "shot", "accuracy_pct", "ci95_pct", "n_episodes",
                    "train_variance_explained_pct"])
        for red, d, k, a in results:
            ci = 1.96 * a.std(ddof=1) / np.sqrt(len(a))
            ev = "" if red == "raw" else f"{explained[d - 1] * 100:.2f}"
            w.writerow([red, d, k, f"{a.mean() * 100:.2f}", f"{ci * 100:.2f}", len(a), ev])
            print(f"{red:12s} d={d:4d} {k}-shot  {a.mean() * 100:6.2f} +/- {ci * 100:.2f}"
                  + (f"   (train var explained {ev}%)" if ev else ""))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
