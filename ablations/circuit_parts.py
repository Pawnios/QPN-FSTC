"""Ablation: which parts of the QPN-FSTC circuit matter?"""

import numpy as np

import make_figures as mf
from experiments.common import SHOTS, cfg

NAME = "circuit_parts"
FOLDER = "ablations/circuit_parts"
TITLE = "Circuit parts: entanglement, re-uploading, depth, renormalised B-Liu"
QUESTION = ("Which parts of the circuit matter: entanglement, data re-uploading, the number "
            "of layers? And does renormalising Liu's prototype change the picture?")
VARIES = ("QPN-FSTC with no entanglement, no re-uploading, 1 or 2 layers instead of 3; "
          "B-Liu with and without renormalisation")
FIXED = "8 qubits, learned linear reduction, 1/5-shot, seeds 0-4"
HOW_TO_READ = "Compare every row with 'QPN-FSTC, full circuit (3 layers)'."
TABLE = {"rows": ["variant", "shot", "qubits"], "col": "reduction"}
ORDER = ["QPN-FSTC, full circuit (3 layers)", "QPN-FSTC, 2 layers", "QPN-FSTC, 1 layer",
         "QPN-FSTC, no entanglement", "QPN-FSTC, no re-uploading",
         "Variant B-Liu (amplitude average)", "Variant B-Liu, renormalised"]


def configs(seeds, lr_for):
    out = []
    for k in SHOTS:
        for s in seeds:
            out += [cfg("variant_b", k, s, lr_for), cfg("variant_b", k, s, lr_for, no_entangle=True),
                    cfg("variant_b", k, s, lr_for, no_reupload=True),
                    cfg("variant_b", k, s, lr_for, n_layers=1), cfg("variant_b", k, s, lr_for, n_layers=2),
                    cfg("variant_b_liu", k, s, lr_for),
                    cfg("variant_b_liu_renorm", k, s, lr=lr_for("variant_b_liu"))]
    return out


def figures(records, folder):
    fig, axes = mf.two_panels(2.8)
    for ax, shot in zip(axes, mf.SHOTS):
        g = mf.by([r for r in records if r["shot"] == shot], "variant")
        names = [v for v in ORDER if (v,) in g]
        for i, v in enumerate(names):
            accs = [r["acc"] for r in g[(v,)]]
            color = mf.COLOR["variant_b_liu"] if "Liu" in v else mf.COLOR["variant_b"]
            ax.barh(i, np.mean(accs), 0.7, color=color, alpha=0.35)
            mf.seed_dots(ax, [i] * len(accs), accs, color, horizontal=True)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names if shot == "1-shot" else [""] * len(names))
        ax.invert_yaxis()
        mf.chance(ax, horizontal=True)
        ax.set_xlabel("Test accuracy (%)")
        ax.set_title(f"5-way {shot}, 8 qubits")
    mf.save(axes[0].figure, folder, "circuit_parts")
