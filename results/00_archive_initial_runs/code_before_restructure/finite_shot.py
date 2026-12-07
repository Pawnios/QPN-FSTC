"""Study 06: finite measurement shots at scoring time (no retraining).

Takes the trained Variant B and B-Liu models of 01_main_comparison and replaces
the exact overlaps by estimates from N measurements:

  B      swap test per (query, support) pair: P(0) = (1 + F) / 2, F = |<q|psi>|^2
         F_hat = 2 * n0 / N - 1
  B-Liu  Hadamard test per pair, N/2 shots for Re<psi|q> and N/2 for Im<psi|q>
         (P(0) = (1 + Re) / 2, likewise Im), then |mean_i overlap_hat|^2
Both spend N measurements per (query, support) pair. tau > 0 does not change
the argmax, so it is ignored.

    python finite_shot.py --session results/<session>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from qpn import load_episodes, load_trained
from summarise import METHOD, REDUCTION

SHOTS = (100, 1000, 10000)


@torch.no_grad()
def exact_overlaps(model, emb, support, query):
    """List per episode of complex overlaps <psi_i|q>, shape (n_query_total, n_way*k)."""
    out = []
    n_sup = support.shape[1] * support.shape[2]
    for e in range(len(support)):
        rows = np.concatenate([support[e].ravel(), query[e].ravel()])
        st = model.embed(emb[torch.as_tensor(rows)])
        out.append((st[n_sup:] @ st[:n_sup].conj().T).resolve_conj().numpy())  # <psi_i|q>
    return out


def scores(ov, method, n_way, k, n_shots, rng):
    if method == "variant_b":
        f = np.abs(ov) ** 2
        if n_shots:
            f = 2 * rng.binomial(n_shots, (1 + f) / 2) / n_shots - 1
        return f.reshape(-1, n_way, k).mean(-1)
    re, im = ov.real, ov.imag
    if n_shots:
        half = n_shots // 2
        re = 2 * rng.binomial(half, np.clip((1 + re) / 2, 0, 1)) / half - 1
        im = 2 * rng.binomial(half, np.clip((1 + im) / 2, 0, 1)) / half - 1
    m = (re + 1j * im).reshape(-1, n_way, k).mean(-1)
    return np.abs(m) ** 2


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    session = Path(args.session)
    src = session / "01_main_comparison"
    runs = sorted(r.parent for m in ("variant_b", "variant_b_liu")
                  for r in src.glob(f"{m}_5way*/result.json"))
    print(f"06_finite_shot: {len(runs)} trained models from {src}, shots {SHOTS} + exact")
    if args.dry_run or not runs:
        return
    out = session / "06_finite_shot"
    out.mkdir(exist_ok=True)
    records = []
    for run in runs:
        model, emb, meta, c = load_trained(run)
        s, q = load_episodes(c["data"], "test", c["k_shot"], c["test_episodes"])
        ovs = exact_overlaps(model, emb, s, q)
        labels = np.repeat(np.arange(c["n_way"]), c["n_query"])
        for n_shots in (0,) + SHOTS:
            rng = np.random.default_rng(1000 * c["seed"] + n_shots)
            acc = [float((scores(ov, c["method"], c["n_way"], c["k_shot"], n_shots, rng)
                          .argmax(1) == labels).mean()) for ov in ovs]
            records.append({"method": METHOD[c["method"]], "method_key": c["method"],
                            "shot": f"{c['k_shot']}-shot", "reduction": REDUCTION[c["reduction"]],
                            "measurement shots": str(n_shots) if n_shots else "exact",
                            "seed": c["seed"], "acc": float(np.mean(acc)) * 100,
                            "per_episode": acc})
        print(f"  {run.name}: exact {records[-4]['acc']:.1f}  N=100 {records[-3]['acc']:.1f}  "
              f"N=1000 {records[-2]['acc']:.1f}  N=10000 {records[-1]['acc']:.1f}")
    (out / "finite_shot_results.json").write_text(json.dumps(records))


if __name__ == "__main__":
    main()
