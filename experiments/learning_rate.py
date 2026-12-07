"""Choose each method's learning rate on the validation episodes (never test)."""

import json
from pathlib import Path

import make_figures as mf
from experiments.common import SHOTS, TRAINED, cfg

NAME = "learning_rate"
FOLDER = "learning_rate"
TITLE = "Learning-rate choice (validation only)"
QUESTION = "Which learning rate should each trained method use?"
VARIES = "learning rate 0.001, 0.005, 0.01; the 6 trained methods; 1-shot and 5-shot"
FIXED = "8 features (8 qubits), learned linear reduction, 3 layers, seed 0, 5,000 training episodes"
HOW_TO_READ = ("The table shows the best validation accuracy. For each method, the learning "
               "rate with the highest mean over both shots is written to lr_choice.json and "
               "used by every other experiment. Test accuracy plays no part in the choice.")
TABLE = {"rows": ["method", "shot"], "col": "lr", "value": "val"}
LRS = (1e-3, 5e-3, 1e-2)


def configs(seeds, lr_for):
    return [cfg(m, k, 0, lr=lr) for m in TRAINED for k in SHOTS for lr in LRS]


def after_runs(folder, records):
    """Pick each method's learning rate (ties within 0.1 point keep 0.005)."""
    scores = {}
    for r in records:
        scores.setdefault(r["method_key"], {}).setdefault(r["config"]["lr"], []).append(r["val"])
    choice = {}
    for m, by_lr in scores.items():
        mean = {lr: sum(v) / len(v) for lr, v in by_lr.items()}
        best = max(mean.values())
        choice[m] = 5e-3 if mean.get(5e-3, -1) >= best - 0.1 else max(mean, key=mean.get)
    Path(folder, "lr_choice.json").write_text(json.dumps(choice, indent=2))
    print("learning rates chosen on validation:", choice)


def figures(records, folder):
    fig, axes = mf.two_panels(2.6)
    for ax, shot in zip(axes, mf.SHOTS):
        for (m,), runs in sorted(mf.by([r for r in records if r["shot"] == shot],
                                       "method_key").items(),
                                 key=lambda kv: mf.PLOT_ORDER.index(kv[0][0])):
            runs.sort(key=lambda r: r["config"]["lr"])
            ax.plot([r["config"]["lr"] for r in runs], [r["val"] for r in runs], marker="o",
                    ms=4, color=mf.COLOR[m], label=runs[0]["method"])
        ax.set_xscale("log")
        ax.set_xlabel("Learning rate")
        ax.set_title(f"5-way {shot}")
    axes[0].set_ylabel("Best validation accuracy (%)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    mf.save(axes[0].figure, folder, "learning_rate_validation")
