"""Fidelity-concentration check for Variant B (study 02).

For each trained seed-0, 1-shot Variant B model in a study folder (every qubit
count x reduction), compute |<q|psi>|^2 between each test query and every support
state of its episode, split into same-class and other-class pairs.

Concentration predicts: both distributions shrink towards 1/2^n and become
alike as qubits grow. A capacity problem predicts: they stay large but overlap.

    python overlaps.py --study_dir results/<session>/02_qubits_x_reduction
Writes <study_dir>/overlaps/overlaps.json and overlaps.csv.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from qpn import load_episodes, load_trained
from summarise import REDUCTION

MAX_PAIRS = 5000      # stored per distribution (figure); statistics use all pairs


@torch.no_grad()
def episode_overlaps(model, emb, support, query):
    same, other = [], []
    n_way, k = support.shape[1], support.shape[2]
    for e in range(len(support)):
        rows = np.concatenate([support[e].ravel(), query[e].ravel()])
        states = model.embed(emb[torch.as_tensor(rows)])
        s, q = states[:n_way * k], states[n_way * k:]
        f = (q.conj() @ s.T).abs().square().numpy()           # (n_way*n_query, n_way*k)
        qc = np.repeat(np.arange(n_way), q.shape[0] // n_way)
        sc = np.repeat(np.arange(n_way), k)
        mask = qc[:, None] == sc[None, :]
        same.append(f[mask])
        other.append(f[~mask])
    return np.concatenate(same), np.concatenate(other)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--study_dir", required=True)
    p.add_argument("--episodes", type=int, default=300)
    args = p.parse_args(argv)
    study = Path(args.study_dir)
    out = study / "overlaps"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    data, rows = [], []
    for run in sorted(study.glob("variant_b_5way1shot_*_seed0/result.json")):
        model, emb, meta, c = load_trained(run.parent)
        s, q = load_episodes(c["data"], "test", c["k_shot"], args.episodes)
        same, other = episode_overlaps(model, emb, s, q)
        n = c["width"]
        red = REDUCTION[c["reduction"]]
        rows.append({"qubits": n, "reduction": red, "random_state_level": 2.0 ** -n,
                     "same_mean": same.mean(), "same_median": np.median(same),
                     "other_mean": other.mean(), "other_median": np.median(other),
                     "same_over_other_mean": same.mean() / other.mean(),
                     "frac_other_above_same_median": float((other > np.median(same)).mean()),
                     "n_same": len(same), "n_other": len(other)})
        data.append({"qubits": n, "reduction": red,
                     "same_class": rng.choice(same, min(MAX_PAIRS, len(same)), replace=False).tolist(),
                     "other_class": rng.choice(other, min(MAX_PAIRS, len(other)), replace=False).tolist()})
        print(f"overlaps q{n} {red:15s} same mean {same.mean():.4f}  other mean "
              f"{other.mean():.4f}  1/2^n {2.0 ** -n:.4f}")
    (out / "overlaps.json").write_text(json.dumps(data))
    rows.sort(key=lambda r: (r["reduction"], r["qubits"]))
    with open(out / "overlaps.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}
                    for r in rows)


if __name__ == "__main__":
    main()
