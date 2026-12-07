"""Figures for one study folder (PDF for the paper + PNG to look at).

    python figures.py results/2026-12-06_1700/01_main_comparison

Every figure shows each seed as a dot and the mean as a bar or line. No CIs.
Colours follow the method (or reduction), never the rank, so one method has
one colour in every figure.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from summarise import METHOD, REDUCTION, load_records

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
    "axes.axisbelow": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "lines.linewidth": 2, "savefig.bbox": "tight", "pdf.fonttype": 42,
    "legend.frameon": False,
})
# validated categorical palette, fixed order; colour follows the entity
C_METHOD = {"Variant B (ours)": "#257de0", "Variant B-Liu": "#f47230",
            "Variant A": "#00b894", "Classical (Euclidean)": "#6a4ce2",
            "Classical (cosine)": "#ee7fac", "Circuit bypass": "#008a17",
            "B-Liu renormalised": "#ec4647", "Nearest centroid": "#8c8c8c"}
C_RED = {"Learned linear": "#257de0", "PCA": "#f47230", "LDA": "#00b894"}
SHOTS = ("1-shot", "5-shot")
METHOD_ORDER = list(METHOD.values())
INK2 = "#666666"


def save(fig, out, name):
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)


def by(records, *fields):
    g = defaultdict(list)
    for r in records:
        g[tuple(r[f] for f in fields)].append(r)
    return g


def seed_dots(ax, x, values, color):
    jitter = np.linspace(-0.08, 0.08, len(values)) if len(values) > 1 else [0]
    ax.scatter(np.asarray(x) + jitter, values, s=12, color=color, edgecolors="white",
               linewidths=0.6, zorder=3)


def chance(ax):
    ax.axhline(20, ls=":", lw=0.8, color=INK2, zorder=1)


# ------------------------------------------------------------------- 00 lr check

def fig_lr(records, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, shot in zip(axes, SHOTS):
        for m, runs in sorted(by([r for r in records if r["shot"] == shot], "method").items(),
                              key=lambda kv: METHOD_ORDER.index(kv[0][0])):
            runs.sort(key=lambda r: float(r["lr"]))
            ax.plot([float(r["lr"]) for r in runs], [r["val"] for r in runs], marker="o",
                    ms=4, color=C_METHOD[m[0]], label=m[0])
        ax.set_xscale("log")
        ax.set_title(f"5-way {shot}")
        ax.set_xlabel("Learning rate")
    axes[0].set_ylabel("Best validation accuracy (%)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, out, "F0_lr_check_validation")


# ----------------------------------------------------------- 01 main comparison

def fig_main(records, out):
    """F1: method x reduction, bars = mean over seeds, dots = seeds."""
    methods = [m for m in METHOD_ORDER if any(r["method"] == m for r in records)]
    reds = [r for r in REDUCTION.values() if any(x["reduction"] == r for x in records)]
    g = by(records, "shot", "method", "reduction")
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.0), sharex=True)
    width = 0.8 / len(reds)
    for ax, shot in zip(axes, SHOTS):
        for j, red in enumerate(reds):
            for i, m in enumerate(methods):
                runs = g.get((shot, m, red))
                if not runs:
                    continue
                x = i + (j - (len(reds) - 1) / 2) * width
                accs = [r["acc"] for r in runs]
                ax.bar(x, np.mean(accs), width * 0.9, color=C_RED[red], alpha=0.35,
                       edgecolor="none")
                seed_dots(ax, [x] * len(accs), accs, C_RED[red])
        chance(ax)
        ax.set_ylabel("Test accuracy (%)")
        ax.set_title(f"5-way {shot}, 8 features (8 qubits for quantum methods)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=C_RED[r], alpha=0.6) for r in reds]
    axes[0].legend(handles, reds, ncol=3, loc="upper right")
    axes[1].set_xticks(range(len(methods)))
    axes[1].set_xticklabels(methods, rotation=20, ha="right")
    save(fig, out, "F1_main_accuracy_by_method_and_reduction")


def fig_paired(study_dir, out):
    """F2: per-seed difference B minus rival, per reduction; share of episodes won."""
    path = study_dir / "paired.csv"
    if not path.exists():
        return
    import csv
    rows = list(csv.DictReader(open(path)))
    group_field = "reduction" if "reduction" in rows[0] else "qubits"
    rivals = list(dict.fromkeys(r["comparison"].split(" vs ")[1] for r in rows))
    groups = list(dict.fromkeys(r[group_field] for r in rows))
    rank = list(REDUCTION.values())
    groups.sort(key=lambda g: rank.index(g) if g in rank else int(g))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    width = 0.8 / len(groups)
    for ax, shot in zip(axes, SHOTS):
        for j, gv in enumerate(groups):
            for i, rv in enumerate(rivals):
                hit = [r for r in rows if r["shot"] == shot and r[group_field] == gv
                       and r["comparison"].endswith(rv)]
                if not hit:
                    continue
                d = [float(v) for v in hit[0]["per_seed_diff_pts"].split()]
                x = i + (j - (len(groups) - 1) / 2) * width
                color = C_RED.get(gv, C_METHOD["Variant B (ours)"])
                ax.bar(x, np.mean(d), width * 0.9, color=color, alpha=0.35, edgecolor="none")
                seed_dots(ax, [x] * len(d), d, color)
                tied = float(hit[0]["episodes_tied_pct"]) >= 99.95
                ax.annotate("tie" if tied else f"{float(hit[0]['episodes_B_better_pct']):.0f}%",
                            (x, max(d) if np.mean(d) >= 0 else min(d)),
                            xytext=(0, 4 if np.mean(d) >= 0 else -9),
                            textcoords="offset points", ha="center", fontsize=5.5, color=INK2)
        ax.axhline(0, color="#191919", lw=0.8)
        ax.set_xticks(range(len(rivals)))
        ax.set_xticklabels([f"vs {r}" for r in rivals], rotation=20, ha="right")
        ax.set_title(f"5-way {shot}")
    axes[0].set_ylabel("Variant B minus rival (points)")
    if group_field == "reduction":
        handles = [plt.Rectangle((0, 0), 1, 1, color=C_RED[g], alpha=0.6) for g in groups]
        axes[1].legend(handles, groups, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Paired on identical test episodes; dots = seeds, label = % of episodes "
                 "where B is better", fontsize=7, color=INK2, y=1.02)
    save(fig, out, "F2_paired_differences")


def fig_episode_hist(records, out):
    """F3: distribution of per-episode differences (all seeds pooled)."""
    g = by([r for r in records if r["reduction"] == "Learned linear"], "method", "shot")
    rivals = ["Classical (Euclidean)", "Variant B-Liu"]
    fig, axes = plt.subplots(len(rivals), 2, figsize=(7.0, 4.0), sharex=True)
    bins = np.arange(-1.02, 1.06, 0.08) * 100
    for i, rv in enumerate(rivals):
        for j, shot in enumerate(SHOTS):
            ax = axes[i, j]
            b = {r["seed"]: r["per_episode"] for r in g.get(("Variant B (ours)", shot), [])}
            x = {r["seed"]: r["per_episode"] for r in g.get((rv, shot), [])}
            seeds = sorted(set(b) & set(x))
            if not seeds:
                ax.set_visible(False)
                continue
            d = np.concatenate([b[s] - x[s] for s in seeds]) * 100
            ax.hist(d, bins=bins, color=C_METHOD[rv], alpha=0.8, edgecolor="white", lw=0.5)
            ax.axvline(0, color="#191919", lw=0.8)
            ax.set_title(f"B minus {rv}, {shot}: B better in {np.mean(d > 0) * 100:.0f}%, "
                         f"worse in {np.mean(d < 0) * 100:.0f}%", fontsize=7)
            ax.set_ylabel("Episodes")
    for ax in axes[-1]:
        ax.set_xlabel("Per-episode accuracy difference (points), learned linear, all seeds")
    save(fig, out, "F3_per_episode_differences")


def fig_gradnorms(records, out, field="method", tag="F10_gradient_norms"):
    """F10: median circuit-parameter gradient norm over training."""
    rs = [r for r in records if r.get("grad_norms") and r["reduction"] == "Learned linear"]
    if not rs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, shot in zip(axes, SHOTS):
        for key, runs in sorted(by([r for r in rs if r["shot"] == shot], field).items(),
                                key=lambda kv: str(kv[0][0]).zfill(3)):
            n = min(len(r["grad_norms"]) for r in runs)
            med = np.median([r["grad_norms"][:n] for r in runs], axis=0)
            color = C_METHOD.get(key[0]) if field == "method" else None
            ax.plot(np.arange(n) * 10, med, lw=1.2, color=color,
                    label=key[0] if field == "method" else f"{key[0]} qubits")
        ax.set_yscale("log")
        ax.set_xlabel("Training episode")
        ax.set_title(f"5-way {shot}")
    axes[0].set_ylabel("‖∇θ L‖ (circuit angles only), median of seeds")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, out, tag)


def fig_valcurves(records, out):
    """F11: validation accuracy at each checkpoint (mean over seeds), chosen one marked."""
    rs = [r for r in records if r.get("val_curve") and len(r["val_curve"]) > 1
          and r["reduction"] == "Learned linear"]
    if not rs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, shot in zip(axes, SHOTS):
        for (m,), runs in sorted(by([r for r in rs if r["shot"] == shot], "method").items(),
                                 key=lambda kv: METHOD_ORDER.index(kv[0][0])):
            steps = [s for s, _ in runs[0]["val_curve"]]
            vals = np.mean([[v * 100 for _, v in r["val_curve"]] for r in runs], axis=0)
            ax.plot(steps, vals, marker="o", ms=3, lw=1.2, color=C_METHOD[m], label=m)
            chosen = [r["best_step"] for r in runs]
            ax.scatter(chosen, [vals[steps.index(c)] for c in chosen], s=30,
                       facecolors="none", edgecolors=C_METHOD[m], lw=0.8, zorder=3)
        ax.set_xlabel("Training episode")
        ax.set_title(f"5-way {shot} (rings = chosen checkpoint per seed)")
    axes[0].set_ylabel("Validation accuracy (%), mean of seeds")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, out, "F11_validation_curves")


def fig_params(records, out):
    """F13: test accuracy vs trainable parameters, every configuration."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    markers = {"Learned linear": "o", "PCA": "s", "LDA": "^"}
    for ax, shot in zip(axes, SHOTS):
        for (m, red), runs in by([r for r in records if r["shot"] == shot],
                                 "method", "reduction").items():
            p = max(runs[0]["n_params"], 0.8)
            ax.scatter([p], [np.mean([r["acc"] for r in runs])], s=28,
                       marker=markers.get(red, "o"), color=C_METHOD[m], edgecolors="white",
                       linewidths=0.6, zorder=3)
        ax.set_xscale("log")
        ax.set_xlabel("Trainable parameters (log; 0 shown at 0.8)")
        ax.set_title(f"5-way {shot}")
    axes[0].set_ylabel("Test accuracy (%), mean of seeds")
    hm = [plt.Line2D([], [], ls="", marker="o", color=c, label=m) for m, c in C_METHOD.items()
          if any(r["method"] == m for r in records)]
    hr = [plt.Line2D([], [], ls="", marker=mk, color=INK2, label=r) for r, mk in markers.items()]
    axes[1].legend(handles=hm + hr, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, out, "F13_accuracy_vs_parameters")


# ------------------------------------------------------------- 02 / 04 qubits

def lines_vs_qubits(records, out, series_field, colors, name, title):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for ax, shot in zip(axes, SHOTS):
        for (sv,), runs in by([r for r in records if r["shot"] == shot], series_field).items():
            g = by(runs, "qubits")
            qs = sorted(q for (q,) in g)
            means = [np.mean([r["acc"] for r in g[(q,)]]) for q in qs]
            ax.plot(qs, means, marker="o", ms=4, color=colors.get(sv), label=sv)
            for q in qs:
                seed_dots(ax, [q] * len(g[(q,)]), [r["acc"] for r in g[(q,)]], colors.get(sv))
        chance(ax)
        ax.set_xticks(sorted({r["qubits"] for r in records}))
        ax.set_xlabel("Qubits (= input features)")
        ax.set_title(f"{title}, 5-way {shot}")
    axes[0].set_ylabel("Test accuracy (%)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, out, name)


def fig_overlaps(study_dir, out):
    """F5: query-support overlap distributions vs qubits (from overlaps.py)."""
    path = study_dir / "overlaps" / "overlaps.json"
    if not path.exists():
        return
    data = json.loads(path.read_text())
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True)
    for ax, red in zip(axes, REDUCTION.values()):
        items = [d for d in data if d["reduction"] == red]
        items.sort(key=lambda d: d["qubits"])
        if not items:
            ax.set_visible(False)
            continue
        pos = np.arange(len(items))
        for key, color, off in (("same_class", C_METHOD["Variant B (ours)"], -0.18),
                                ("other_class", C_METHOD["Variant B-Liu"], 0.18)):
            parts = ax.violinplot([np.log10(np.maximum(d[key], 1e-12)) for d in items],
                                  positions=pos + off, widths=0.34, showmedians=True)
            for b in parts["bodies"]:
                b.set_facecolor(color)
                b.set_alpha(0.5)
            for k in ("cmedians", "cmins", "cmaxes", "cbars"):
                parts[k].set_color(color)
                parts[k].set_linewidth(0.8)
        ax.scatter(pos, [np.log10(2.0 ** -d["qubits"]) for d in items], marker="_", s=120,
                   color="#191919", zorder=4, label="1/2^n (random states)")
        ax.set_xticks(pos)
        ax.set_xticklabels([d["qubits"] for d in items])
        ax.set_xlabel("Qubits")
        ax.set_title(red)
    axes[0].set_ylabel("log10 |⟨q|ψ⟩|² (test episodes)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=C_METHOD["Variant B (ours)"], alpha=0.5),
               plt.Rectangle((0, 0), 1, 1, color=C_METHOD["Variant B-Liu"], alpha=0.5),
               plt.Line2D([], [], color="#191919", marker="_", ls="", ms=10)]
    axes[-1].legend(handles, ["query vs same-class support", "query vs other-class support",
                              "1/2^n"], loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, out, "F5_overlap_distributions_vs_qubits")


def fig_runtime(records, out):
    """F14: training minutes vs qubits."""
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for (shot,), runs in by(records, "shot").items():
        g = by(runs, "qubits")
        qs = sorted(q for (q,) in g)
        ax.plot(qs, [np.mean([r["train_min"] for r in g[(q,)]]) for q in qs], marker="o",
                ms=4, color=C_RED["Learned linear"] if shot == "1-shot" else C_RED["PCA"],
                label=shot)
    ax.set_yscale("log")
    ax.set_xlabel("Qubits")
    ax.set_ylabel("Training time per run (min)")
    ax.legend()
    save(fig, out, "F14_runtime_vs_qubits")


def fig_gap(records, out):
    """F7b: B minus B-Liu gap per qubit count, seeds as dots."""
    g = by(records, "method", "shot", "qubits", "seed")
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for shot, color in zip(SHOTS, (C_RED["Learned linear"], C_RED["PCA"])):
        qs = sorted({r["qubits"] for r in records})
        means = []
        for q in qs:
            d = [g[("Variant B (ours)", shot, q, s)][0]["acc"] - g[("Variant B-Liu", shot, q, s)][0]["acc"]
                 for s in range(10) if ("Variant B (ours)", shot, q, s) in g
                 and ("Variant B-Liu", shot, q, s) in g]
            means.append(np.mean(d) if d else np.nan)
            if d:
                seed_dots(ax, [q] * len(d), d, color)
        ax.plot(qs, means, marker="o", ms=4, color=color, label=shot)
    ax.axhline(0, color="#191919", lw=0.8)
    ax.set_xlabel("Qubits")
    ax.set_ylabel("B minus B-Liu (points)")
    ax.legend()
    save(fig, out, "F7b_B_minus_BLiu_vs_qubits")


# --------------------------------------------------------------- other studies

def bars_by(records, out, cat_field, name, title, color_of, rows_field="shot", rows=SHOTS):
    cats = list(dict.fromkeys(sorted({r[cat_field] for r in records},
                                     key=lambda v: (METHOD_ORDER.index(v) if v in METHOD_ORDER else 99, str(v)))))
    fig, axes = plt.subplots(1, len(rows), figsize=(7.0, 2.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, rv in zip(axes, rows):
        sub = [r for r in records if r[rows_field] == rv]
        for i, cv in enumerate(cats):
            runs = [r for r in sub if r[cat_field] == cv]
            if not runs:
                continue
            accs = [r["acc"] for r in runs]
            color = color_of(cv)
            ax.bar(i, np.mean(accs), 0.7, color=color, alpha=0.35, edgecolor="none")
            seed_dots(ax, [i] * len(accs), accs, color)
            ax.text(i, max(accs) + 1.5, f"{np.mean(accs):.1f}", ha="center", fontsize=6,
                    color="#191919")
        chance(ax)
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels(cats, rotation=25, ha="right")
        ax.set_title(f"{title}, {rv}")
    axes[0].set_ylabel("Test accuracy (%)")
    save(fig, out, name)


def fig_input64(records, out):
    for r in records:
        r["arm"] = f"{r['method']}, {r['features']} inputs"
    bars_by(records, out, "arm", "F8_input64_vs_classical", "5-way",
            lambda v: C_METHOD.get(v.split(",")[0], INK2))


def fig_dim_sweep(records, out):
    """F6: nearest centroid accuracy vs PCA dimension."""
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for (series,), runs in by(records, "series").items():
        runs.sort(key=lambda r: r["dim"])
        red, shot = series.split(", ")
        ax.plot([r["dim"] for r in runs], [r["acc"] for r in runs], marker="o", ms=3,
                lw=1.4 if red == "pca" else 1.0, ls="-" if red == "pca" else "--",
                color=C_RED["Learned linear"] if shot == "1-shot" else C_RED["PCA"],
                label=f"PCA{' z-scored' if red != 'pca' else ''}, {shot}")
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32, 64, 128, 384])
    ax.set_xticklabels([2, 4, 8, 16, 32, 64, 128, 384])
    ax.axvline(8, color=INK2, lw=0.8, ls=":")
    ax.set_xlabel("PCA dimensions (train-only fit)")
    ax.set_ylabel("Nearest centroid test accuracy (%)")
    ax.legend(fontsize=6)
    save(fig, out, "F6_nearest_centroid_vs_dimension")


def fig_finite_shot(records, out):
    """F9: accuracy vs measurement shots, B (swap test) vs B-Liu (Hadamard test)."""
    reds = [r for r in REDUCTION.values() if any(x["reduction"] == r for x in records)]
    fig, axes = plt.subplots(2, len(reds), figsize=(7.0, 4.8), sharey="row", squeeze=False,
                             layout="constrained")
    for i, shot in enumerate(SHOTS):
        for j, red in enumerate(reds):
            ax = axes[i, j]
            for (m,), runs in by([r for r in records if r["shot"] == shot and r["reduction"] == red],
                                 "method").items():
                g = by(runs, "measurement shots")
                finite = sorted(int(k) for (k,) in g if k != "exact")
                ax.plot(finite, [np.mean([r["acc"] for r in g[(str(n),)]]) for n in finite],
                        marker="o", ms=4, color=C_METHOD[m], label=m)
                if ("exact",) in g:
                    ax.axhline(np.mean([r["acc"] for r in g[("exact",)]]), color=C_METHOD[m],
                               ls="--", lw=1)
            chance(ax)
            ax.set_xscale("log")
            ax.set_title(f"{red}, 5-way {shot}")
            if i == 1:
                ax.set_xlabel("Measurement shots per overlap")
        axes[i, 0].set_ylabel("Test accuracy (%)")
    axes[0, -1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5),
                       title="dashed = exact statevector")
    save(fig, out, "F9_finite_measurement_shots")


def fig_ablations(records, out):
    order = ["B, full circuit (3 layers)", "B, 2 layers", "B, 1 layer", "B, no entanglement",
             "B, no re-uploading", "B-Liu (Liu prototype)", "B-Liu renormalised"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharex=True)
    for ax, shot in zip(axes, SHOTS):
        g = by([r for r in records if r["shot"] == shot], "variant")
        names = [v for v in order if (v,) in g]
        for i, v in enumerate(names):
            accs = [r["acc"] for r in g[(v,)]]
            color = C_METHOD["Variant B-Liu"] if "Liu" in v else C_METHOD["Variant B (ours)"]
            ax.barh(i, np.mean(accs), 0.7, color=color, alpha=0.35, edgecolor="none")
            ax.scatter(accs, [i] * len(accs), s=12, color=color, edgecolors="white",
                       linewidths=0.6, zorder=3)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names if shot == SHOTS[0] else [""] * len(names))
        ax.invert_yaxis()
        ax.axvline(20, ls=":", lw=0.8, color=INK2)
        ax.set_xlabel("Test accuracy (%)")
        ax.set_title(f"5-way {shot}, 8 qubits")
    save(fig, out, "F12_circuit_ablations")


def fig_entity(records, out):
    for r in records:
        r["arm"] = f"{r['method']}" + ("" if r["reduction"] == "Learned linear" else f" ({r['reduction']})")
    texts = ["with tags", "no tags", "entities masked"]
    arms = sorted({r["arm"] for r in records})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    width = 0.8 / len(texts)
    shades = {"with tags": 0.85, "no tags": 0.55, "entities masked": 0.3}
    for ax, shot in zip(axes, SHOTS):
        for j, t in enumerate(texts):
            for i, a in enumerate(arms):
                runs = [r for r in records if r["shot"] == shot and r["arm"] == a and r["text"] == t]
                if not runs:
                    continue
                accs = [r["acc"] for r in runs]
                x = i + (j - 1) * width
                color = C_METHOD.get(a.split(" (")[0], INK2)
                ax.bar(x, np.mean(accs), width * 0.9, color=color, alpha=shades[t] * 0.6,
                       edgecolor="none", label=t if i == 0 else None)
                seed_dots(ax, [x] * len(accs), accs, color)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(arms, rotation=20, ha="right")
        ax.set_title(f"5-way {shot}: bars left to right = with tags, no tags, masked")
        chance(ax)
    axes[0].set_ylabel("Test accuracy (%)")
    save(fig, out, "F15_entity_shortcut_sensitivity")


# ---------------------------------------------------------------------- dispatch

def study_figures(study_dir, key=None):
    study_dir = Path(study_dir)
    key = key or study_dir.name
    out = study_dir / "figures"
    records = load_records(study_dir)
    if not records:
        return
    p = key[:2]
    if p == "00":
        fig_lr(records, out)
    elif p == "01":
        fig_main(records, out)
        fig_paired(study_dir, out)
        fig_episode_hist(records, out)
        fig_gradnorms(records, out)
        fig_valcurves(records, out)
        fig_params(records, out)
    elif p == "02":
        lines_vs_qubits(records, out, "reduction", C_RED, "F4_variant_b_qubits_x_reduction",
                        "Variant B")
        fig_overlaps(study_dir, out)
        fig_gradnorms([dict(r, reduction="Learned linear") for r in records
                       if r["reduction"] == "Learned linear"], out, field="qubits",
                      tag="F10b_gradient_norms_vs_qubits")
        fig_runtime(records, out)
    elif p == "03":
        fig_dim_sweep(records, out)
    elif p == "04":
        lines_vs_qubits(records, out, "method", C_METHOD, "F7_methods_vs_qubits",
                        "Learned linear")
        fig_gap(records, out)
        fig_paired(study_dir, out)
    elif p == "05":
        fig_input64(records, out)
    elif p == "06":
        fig_finite_shot(records, out)
    elif p == "07":
        fig_ablations(records, out)
    elif p == "08":
        fig_entity(records, out)
    print(f"figures: {sorted(x.name for x in out.glob('*.png'))}")


if __name__ == "__main__":
    study_figures(sys.argv[1])
