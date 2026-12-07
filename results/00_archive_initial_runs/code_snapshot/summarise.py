"""Read results/*.json -> console table, CSV, and a booktabs LaTeX table.

    python summarise.py --results_dir results
Nothing is re-run; tables regenerate from the stored per-episode accuracies.
"""

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

PRETTY = {
    "nearest_centroid": "Nearest centroid (no training)",
    "classical_euclid": "Classical ProtoNet (Euclidean)",
    "classical_cosine": "Classical ProtoNet (cosine)",
    "bypass": "Circuit-bypass control",
    "variant_a": "Variant A (measurement space)",
    "variant_b": "Variant B (density matrix)",
    "variant_b_liu": "Variant B-Liu (amplitude average)",
}
ORDER = list(PRETTY)


def collect(results_dir):
    groups = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(path) as f:
            r = json.load(f)
        c = r["config"]
        key = (c["method"], c["k_shot"], c["width"], c["n_layers"],
               c.get("no_entangle", False), c.get("no_reupload", False),
               c.get("reduction", "learned_linear"),
               c.get("per_layer_features", False))
        groups[key].append(r)
    return groups


def row_stats(runs):
    per_seed = np.array([r["accuracy_mean"] for r in runs])
    pooled = np.concatenate([r["per_episode_accuracy"] for r in runs])
    ci = 1.96 * pooled.std(ddof=1) / np.sqrt(len(pooled))
    sd = per_seed.std(ddof=1) if len(per_seed) > 1 else float("nan")
    return per_seed.mean(), ci, sd, len(runs), runs[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="results")
    p.add_argument("--out_dir", default="paper")
    args = p.parse_args()
    groups = collect(args.results_dir)
    if not groups:
        print(f"no results in {args.results_dir}/")
        return
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- main table: default architecture only (8 wide, 3 layers, full circuit)
    main_rows = []
    CLASSICAL = ("nearest_centroid", "classical_euclid", "classical_cosine")
    for (m, k, w, L, noe, nor, reduction, per_layer), runs in groups.items():
        if reduction != "learned_linear" or per_layer:
            continue  # separate ablation_log.csv holds PCA/LDA and per-layer runs
        # quantum arms only at the default architecture; classical baselines at
        # any projection dimension, so the unconstrained classical row shows too
        if m in CLASSICAL:
            if (noe, nor) != (False, False):
                continue
        elif (w, L, noe, nor) != (8, 3, False, False):
            continue
        mean, ci, sd, n, r0 = row_stats(runs)
        main_rows.append({
            "method": m, "k_shot": k, "acc": mean * 100, "ci": ci * 100,
            "seed_sd": sd * 100, "seeds": n, "params": r0["n_params"], "dim": w,
            "qubits": (r0["circuit"] or {}).get("qubits", "-"),
            "depth": (r0["circuit"] or {}).get("depth", "-"),
            "cnots": (r0["circuit"] or {}).get("two_qubit_gates", "-"),
            "train_s": r0["train_seconds"], "grad": r0.get("grad_norm_mean"),
        })
    main_rows.sort(key=lambda d: (d["k_shot"], ORDER.index(d["method"]), d["dim"]))
    print(f"\n{'method':<34}{'shot':>5}{'acc %':>16}{'seed sd':>9}{'params':>9}"
          f"{'dim':>6}{'qubits':>8}{'depth':>7}{'2q':>5}")
    print("-" * 99)
    for d in main_rows:
        print(f"{PRETTY.get(d['method'], d['method']):<34}{d['k_shot']:>5}"
              f"{d['acc']:>10.2f} +/-{d['ci']:>5.2f}{d['seed_sd']:>9.2f}"
              f"{d['params']:>9}{d['dim']:>6}{d['qubits']:>8}{d['depth']:>7}{d['cnots']:>5}")

    with open(os.path.join(args.out_dir, "main_results.csv"), "w", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=list(main_rows[0]))
        wri.writeheader()
        wri.writerows(main_rows)

    # ---- LaTeX (booktabs, elsarticle-compatible)
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Few-shot text classification on FewRel, 5-way. Accuracy is the "
             r"mean over fixed test episodes with a 95\% confidence interval; "
             r"\textit{sd} is the standard deviation across seeds.}",
             r"\label{tab:main}",
             r"\begin{tabular}{lcccccc}", r"\toprule",
             r"Method & Shot & Accuracy (\%) & sd & Params & Qubits & Depth \\", r"\midrule"]
    last_k = None
    for d in main_rows:
        if last_k is not None and d["k_shot"] != last_k:
            lines.append(r"\midrule")
        last_k = d["k_shot"]
        sd = "--" if np.isnan(d["seed_sd"]) else f"{d['seed_sd']:.2f}"
        lines.append(f"{PRETTY.get(d['method'], d['method'])} & {d['k_shot']} & "
                     f"${d['acc']:.2f} \\pm {d['ci']:.2f}$ & {sd} & {d['params']} & "
                     f"{d['qubits']} & {d['depth']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(args.out_dir, "main_table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # ---- ablations
    abl = [(k, v) for k, v in groups.items()
           if k[0] == "variant_b" and k[6] == "learned_linear" and not k[7]
           and (k[2], k[3], k[4], k[5]) != (8, 3, False, False)]
    if abl:
        print(f"\n{'ablation (variant B, 1-shot)':<40}{'acc %':>16}")
        print("-" * 56)
        for (m, k, w, L, noe, nor, reduction, per_layer), runs in \
                sorted(abl, key=lambda x: (x[0][2], x[0][3])):
            mean, ci, _, _, _ = row_stats(runs)
            name = f"qubits={w}, layers={L}"
            if noe:
                name += ", no entangling"
            if nor:
                name += ", no re-uploading"
            print(f"{name:<40}{mean * 100:>10.2f} +/-{ci * 100:>5.2f}")

    print(f"\nwrote {args.out_dir}/main_results.csv and {args.out_dir}/main_table.tex")


if __name__ == "__main__":
    main()
