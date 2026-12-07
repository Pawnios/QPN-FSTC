"""Study 03: nearest centroid on train-only PCA projections at several dimensions.

Isolates the accuracy lost purely to dimensionality: no training, no seeds.
Same L2-normalised embeddings and the same fixed test episodes as qpn.py.
'pca' = plain projection; 'pca_zscored' = projection z-scored with training-row
statistics (what the PCA-based models in qpn.py receive). PCA-384 = raw data.
numpy only (exact SVD).

    python nc_dim_sweep.py --out results/<session>/03_dim_sweep/nc_dim_sweep.csv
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


def nearest_centroid(z, support, query):
    """Per-episode accuracy; prototype = mean support vector, squared Euclidean."""
    accs = np.empty(len(support))
    n_way, n_query = query.shape[1], query.shape[2]
    labels = np.repeat(np.arange(n_way), n_query)
    for e in range(len(support)):
        protos = z[support[e]].mean(axis=1)
        q = z[query[e].reshape(-1)]
        d2 = ((q[:, None, :] - protos[None, :, :]) ** 2).sum(-1)
        accs[e] = (d2.argmin(1) == labels).mean()
    return accs


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results/scratch/nc_dim_sweep.csv")
    args = p.parse_args(argv)

    emb, meta = load_embeddings(args.data)
    rows = train_rows(meta)
    mean = emb[rows].mean(axis=0)
    _, sv, vt = np.linalg.svd(emb[rows] - mean, full_matrices=False)
    explained = np.cumsum(sv ** 2) / np.sum(sv ** 2)
    centred = emb - mean
    episodes = {k: np.load(os.path.join(args.data, f"episodes_test_{k}shot.npz")) for k in (1, 5)}

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reduction", "dim", "shot", "accuracy_pct", "n_episodes",
                    "train_variance_explained_pct"])
        for d in DIMS:
            z = centred @ vt[:d].T
            zs = (z - z[rows].mean(0)) / np.maximum(z[rows].std(0), 1e-12)
            for k, ep in episodes.items():
                for red, feats in (("pca", z), ("pca_zscored", zs)):
                    a = nearest_centroid(feats, ep["support"], ep["query"])
                    w.writerow([red, d, k, f"{a.mean() * 100:.2f}", len(a),
                                f"{explained[d - 1] * 100:.2f}"])
                    print(f"{red:12s} d={d:4d} {k}-shot {a.mean() * 100:6.2f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
