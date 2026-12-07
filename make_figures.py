"""Shared figure style and the figure types several experiments use.
Experiment-specific figures live in that experiment's own file.

Every figure: each seed as a dot, the mean as a bar or line, no error bars or
confidence intervals. Colours follow the method (or reduction) in every figure.
Saved as PDF (paper) and PNG (viewing) in <experiment folder>/figures/.
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_tables import REDUCTION, method_name

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
    "axes.axisbelow": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "lines.linewidth": 2, "savefig.bbox": "tight", "pdf.fonttype": 42, "legend.frameon": False,
})
# colour-blind-checked palette, fixed per method
COLOR = {"variant_b": "#257de0", "variant_b_liu": "#f47230", "variant_a": "#00b894",
         "classical_euclid": "#6a4ce2", "classical_cosine": "#ee7fac", "bypass": "#008a17",
         "variant_b_liu_renorm": "#ec4647", "nearest_centroid": "#8c8c8c"}
RED_COLOR = {"Learned linear": "#257de0", "PCA": "#f47230", "LDA": "#00b894"}
SHOTS = ("1-shot", "5-shot")
INK2 = "#666666"
PLOT_ORDER = ["nearest_centroid", "classical_euclid", "classical_cosine", "bypass",
              "variant_a", "variant_b", "variant_b_liu", "variant_b_liu_renorm"]


def save(fig, folder, name):
    out = Path(folder) / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)


def by(records, *fields):
    g = defaultdict(list)
    for r in records:
        g[tuple(r[f] for f in fields)].append(r)
    return g


def seed_dots(ax, x, values, color, horizontal=False):
    jitter = np.linspace(-0.08, 0.08, len(values)) if len(values) > 1 else np.zeros(1)
    xs, ys = np.asarray(x, float) + jitter, values
    if horizontal:
        xs, ys = values, np.asarray(x, float) + jitter
    ax.scatter(xs, ys, s=12, color=color, edgecolors="white", linewidths=0.6, zorder=3)


def chance(ax, horizontal=False):
    (ax.axvline if horizontal else ax.axhline)(20, ls=":", lw=0.8, color=INK2, zorder=1)


def methods_in(records):
    keys = {r["method_key"] for r in records}
    return [k for k in PLOT_ORDER if k in keys]


def two_panels(height=2.7, **kw):
    return plt.subplots(1, 2, figsize=(7.0, height), sharey=True, **kw)


# ----------------------------------------------------------- shared figures

def method_by_reduction(records, folder, name, title):
    """Bars: mean over seeds per method x reduction; dots: seeds."""
    methods = methods_in(records)
    reds = [r for r in REDUCTION.values() if any(x["reduction"] == r for x in records)]
    g = by(records, "shot", "method_key", "reduction")
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.0), sharex=True)
    w = 0.8 / len(reds)
    for ax, shot in zip(axes, SHOTS):
        for j, red in enumerate(reds):
            for i, m in enumerate(methods):
                runs = g.get((shot, m, red))
                if runs:
                    x = i + (j - (len(reds) - 1) / 2) * w
                    accs = [r["acc"] for r in runs]
                    ax.bar(x, np.mean(accs), w * 0.9, color=RED_COLOR[red], alpha=0.35)
                    seed_dots(ax, [x] * len(accs), accs, RED_COLOR[red])
        chance(ax)
        ax.set_ylabel("Test accuracy (%)")
        ax.set_title(f"{title}, 5-way {shot}")
    axes[0].legend([plt.Rectangle((0, 0), 1, 1, color=RED_COLOR[r], alpha=0.6) for r in reds],
                   reds, ncol=3, loc="upper right")
    axes[1].set_xticks(range(len(methods)))
    axes[1].set_xticklabels([method_name(m) for m in methods], rotation=20, ha="right")
    save(fig, folder, name)


def paired_differences(folder, name):
    """QPN-FSTC minus each rival (from paired.csv); dots = seeds,
    label = share of test episodes where QPN-FSTC is better."""
    path = Path(folder) / "paired.csv"
    if not path.exists():
        return
    rows = list(csv.DictReader(open(path)))
    group_field = [k for k in rows[0] if k not in ("comparison", "shot", "n_seeds")][0]
    rivals = list(dict.fromkeys(r["comparison"].split(" vs ")[1] for r in rows))
    groups = list(dict.fromkeys(r[group_field] for r in rows))
    order = list(REDUCTION.values())
    groups.sort(key=lambda g: order.index(g) if g in order else float(g))
    fig, axes = two_panels(2.9)
    w = 0.8 / len(groups)
    palette = list(RED_COLOR.values()) + ["#f2a600", "#6a4ce2"]
    colors = {g: RED_COLOR.get(g, palette[i % len(palette)]) for i, g in enumerate(groups)}
    for ax, shot in zip(axes, SHOTS):
        for j, gv in enumerate(groups):
            for i, rv in enumerate(rivals):
                hit = [r for r in rows if r["shot"] == shot and r[group_field] == gv
                       and r["comparison"].endswith(rv)]
                if not hit:
                    continue
                d = [float(v) for v in hit[0]["per_seed_difference"].split()]
                x = i + (j - (len(groups) - 1) / 2) * w
                ax.bar(x, np.mean(d), w * 0.9, color=colors[gv], alpha=0.35)
                seed_dots(ax, [x] * len(d), d, colors[gv])
                tie = float(hit[0]["episodes_tied_pct"]) >= 99.95
                ax.annotate("tie" if tie else f"{float(hit[0]['episodes_QPN_better_pct']):.0f}%",
                            (x, max(d) if np.mean(d) >= 0 else min(d)),
                            xytext=(0, 4 if np.mean(d) >= 0 else -9), textcoords="offset points",
                            ha="center", fontsize=5.5, color=INK2)
        ax.axhline(0, color="#191919", lw=0.8)
        ax.set_xticks(range(len(rivals)))
        ax.set_xticklabels([f"vs {r}" for r in rivals], rotation=20, ha="right")
        ax.set_title(f"5-way {shot}")
    axes[0].set_ylabel("QPN-FSTC minus rival (points)")
    axes[1].legend([plt.Rectangle((0, 0), 1, 1, color=colors[g], alpha=0.6) for g in groups],
                   [f"{group_field}: {g}" for g in groups], loc="center left",
                   bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Same test episodes for both; dots = seeds; label = % of episodes where "
                 "QPN-FSTC is better", fontsize=7, color=INK2, y=1.02)
    save(fig, folder, name)


def episode_differences(records, folder, name, rivals=("classical_euclid", "variant_b_liu")):
    """Histogram of per-episode accuracy differences, all seeds pooled (learned linear)."""
    g = by([r for r in records if r["reduction"] == "Learned linear"], "method_key", "shot")
    fig, axes = plt.subplots(len(rivals), 2, figsize=(7.0, 4.0), sharex=True, squeeze=False)
    bins = np.arange(-1.02, 1.06, 0.08) * 100
    for i, rv in enumerate(rivals):
        for j, shot in enumerate(SHOTS):
            ax = axes[i, j]
            ours = {r["seed"]: r["per_episode"] for r in g.get(("variant_b", shot), [])}
            theirs = {r["seed"]: r["per_episode"] for r in g.get((rv, shot), [])}
            seeds = sorted(set(ours) & set(theirs))
            if not seeds:
                ax.set_visible(False)
                continue
            d = np.concatenate([ours[s] - theirs[s] for s in seeds]) * 100
            ax.hist(d, bins=bins, color=COLOR[rv], alpha=0.8, edgecolor="white", lw=0.5)
            ax.axvline(0, color="#191919", lw=0.8)
            ax.set_title(f"QPN-FSTC minus {method_name(rv)}, {shot}: better in "
                         f"{np.mean(d > 0) * 100:.0f}%, worse in {np.mean(d < 0) * 100:.0f}%",
                         fontsize=7)
            ax.set_ylabel("Episodes")
    for ax in axes[-1]:
        ax.set_xlabel("Per-episode accuracy difference (points), learned linear, all seeds")
    save(fig, folder, name)


def gradient_norms(records, folder, name, field="method_key"):
    """Median (over seeds) gradient norm of the circuit angles during training."""
    rs = [r for r in records if r.get("grad_norms") and r["reduction"] == "Learned linear"]
    if not rs:
        return
    fig, axes = two_panels(2.6)
    for ax, shot in zip(axes, SHOTS):
        for (key,), runs in sorted(by([r for r in rs if r["shot"] == shot], field).items(),
                                   key=lambda kv: str(kv[0][0]).zfill(4)):
            n = min(len(r["grad_norms"]) for r in runs)
            med = np.median([r["grad_norms"][:n] for r in runs], axis=0)
            ax.plot(np.arange(n) * 10, med, lw=1.2, color=COLOR.get(key),
                    label=method_name(key) if field == "method_key" else f"{key} qubits")
        ax.set_yscale("log")
        ax.set_xlabel("Training episode")
        ax.set_title(f"5-way {shot}")
    axes[0].set_ylabel("Circuit-angle gradient norm\n(median of seeds)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, folder, name)


def validation_curves(records, folder, name):
    """Validation accuracy at each checkpoint (mean of seeds); rings = chosen checkpoints."""
    rs = [r for r in records if len(r.get("val_curve") or []) > 1
          and r["reduction"] == "Learned linear"]
    if not rs:
        return
    fig, axes = two_panels(2.6)
    for ax, shot in zip(axes, SHOTS):
        for (m,), runs in sorted(by([r for r in rs if r["shot"] == shot], "method_key").items(),
                                 key=lambda kv: PLOT_ORDER.index(kv[0][0])):
            steps = [s for s, _ in runs[0]["val_curve"]]
            vals = np.mean([[v * 100 for _, v in r["val_curve"]] for r in runs], axis=0)
            ax.plot(steps, vals, marker="o", ms=3, lw=1.2, color=COLOR[m], label=method_name(m))
            chosen = [r["best_step"] for r in runs if r["best_step"] in steps]
            ax.scatter(chosen, [vals[steps.index(c)] for c in chosen], s=30, facecolors="none",
                       edgecolors=COLOR[m], lw=0.8, zorder=3)
        ax.set_xlabel("Training episode")
        ax.set_title(f"5-way {shot} (rings = chosen checkpoints)")
    axes[0].set_ylabel("Validation accuracy (%)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, folder, name)


def accuracy_vs_parameters(records, folder, name):
    markers = {"Learned linear": "o", "PCA": "s", "LDA": "^"}
    fig, axes = two_panels(2.8)
    for ax, shot in zip(axes, SHOTS):
        for (m, red), runs in by([r for r in records if r["shot"] == shot],
                                 "method_key", "reduction").items():
            ax.scatter([max(runs[0]["n_params"], 0.8)], [np.mean([r["acc"] for r in runs])],
                       s=28, marker=markers.get(red, "o"), color=COLOR[m], edgecolors="white",
                       linewidths=0.6, zorder=3)
        ax.set_xscale("log")
        ax.set_xlabel("Trainable parameters (log; 0 drawn at 0.8)")
        ax.set_title(f"5-way {shot}")
    axes[0].set_ylabel("Test accuracy (%), mean of seeds")
    handles = [plt.Line2D([], [], ls="", marker="o", color=COLOR[m], label=method_name(m))
               for m in methods_in(records)]
    handles += [plt.Line2D([], [], ls="", marker=mk, color=INK2, label=r)
                for r, mk in markers.items()]
    axes[1].legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, folder, name)


def lines_vs_qubits(records, folder, name, series="reduction", title=""):
    """Accuracy vs qubit count, one line per reduction (or method), seeds as dots."""
    fig, axes = two_panels(2.7)
    color = (lambda k: RED_COLOR.get(k)) if series == "reduction" else (lambda k: COLOR.get(k))
    for ax, shot in zip(axes, SHOTS):
        for (sv,), runs in by([r for r in records if r["shot"] == shot], series).items():
            g = by(runs, "qubits")
            qs = sorted(q for (q,) in g)
            label = method_name(sv) if series == "method_key" else sv
            ax.plot(qs, [np.mean([r["acc"] for r in g[(q,)]]) for q in qs], marker="o", ms=4,
                    color=color(sv), label=label)
            for q in qs:
                seed_dots(ax, [q] * len(g[(q,)]), [r["acc"] for r in g[(q,)]], color(sv))
        chance(ax)
        ax.set_xticks(sorted({r["qubits"] for r in records}))
        ax.set_xlabel("Qubits (= input features)")
        ax.set_title(f"{title}, 5-way {shot}")
    axes[0].set_ylabel("Test accuracy (%)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, folder, name)


def runtime_vs_qubits(records, folder, name):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for (shot,), runs in by(records, "shot").items():
        g = by(runs, "qubits")
        qs = sorted(q for (q,) in g)
        ax.plot(qs, [np.mean([r["train_min"] for r in g[(q,)]]) for q in qs], marker="o",
                ms=4, color=RED_COLOR["Learned linear" if shot == "1-shot" else "PCA"], label=shot)
    ax.set_yscale("log")
    ax.set_xlabel("Qubits")
    ax.set_ylabel("Training time per run (min)")
    ax.legend()
    save(fig, folder, name)


def bars(records, folder, name, label_of, color_of, title):
    """One bar per arm (mean) with seed dots, panels by shot."""
    first = {}
    for r in records:
        first.setdefault(label_of(r), (PLOT_ORDER.index(r["method_key"]),
                                       r["features"] if isinstance(r["features"], int) else 0))
    arms = sorted(first, key=first.get)
    fig, axes = two_panels(2.9)
    for ax, shot in zip(axes, SHOTS):
        for i, a in enumerate(arms):
            runs = [r for r in records if r["shot"] == shot and label_of(r) == a]
            if not runs:
                continue
            accs = [r["acc"] for r in runs]
            c = color_of(runs[0])
            ax.bar(i, np.mean(accs), 0.7, color=c, alpha=0.35)
            seed_dots(ax, [i] * len(accs), accs, c)
            ax.text(i, max(accs) + 1.5, f"{np.mean(accs):.1f}", ha="center", fontsize=6)
        chance(ax)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(arms, rotation=25, ha="right")
        ax.set_title(f"{title}, 5-way {shot}")
    axes[0].set_ylabel("Test accuracy (%)")
    save(fig, folder, name)
