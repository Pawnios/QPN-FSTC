"""Main comparison: every method, every feature reduction, 8 features."""

import make_figures as mf
from experiments.common import ALL_METHODS, REDUCTIONS, SHOTS, cfg, seeds_for

NAME = "main_comparison"
FOLDER = "main_comparison"
TITLE = "Main comparison: 7 methods x 3 feature reductions (8 features)"
QUESTION = ("How does QPN-FSTC compare with the other quantum and classical methods when "
            "every method sees the same 8 features, and does the feature reduction matter?")
VARIES = ("method (7); feature reduction: learned linear, PCA, LDA (the columns of the "
          "table, i.e. the feature-reduction ablation); 1-shot and 5-shot; seeds 0-4")
FIXED = ("8 features (8 qubits, 3 layers, circuit depth 15 for the quantum methods); "
         "5-way, 5 queries per class; 5,000 training episodes; the same 1,000 test episodes")
HOW_TO_READ = (
    "Read across a row to see the effect of the feature reduction for one method; read down "
    "a column to compare methods. Nearest centroid trains nothing, so it has no learned-linear "
    "cell and one run per cell. With PCA or LDA the classical Euclidean and cosine models have "
    "only the temperature left to train, which never changes the winning class, so those cells "
    "equal nearest centroid (with the same distance). Trainable parameters with PCA/LDA: "
    "quantum methods 49, bypass 65, classical 1, nearest centroid 0. paired.csv compares "
    "QPN-FSTC with B-Liu, bypass, classical Euclidean and Variant A on the same episodes.")
TABLE = {"rows": ["method", "shot", "qubits"], "col": "reduction"}
PAIRED = ("reduction", ["variant_b_liu", "bypass", "classical_euclid", "variant_a"])


def configs(seeds, lr_for):
    return [cfg(m, k, s, lr_for, reduction=r)
            for m in ALL_METHODS for r in REDUCTIONS for k in SHOTS
            for s in seeds_for(m, seeds) if not (m == "nearest_centroid" and r == "learned_linear")]


def figures(records, folder):
    mf.method_by_reduction(records, folder, "accuracy_by_method_and_reduction", "8 features")
    mf.paired_differences(folder, "qpn_fstc_vs_rivals_paired")
    mf.episode_differences(records, folder, "per_episode_differences")
    mf.gradient_norms(records, folder, "gradient_norms_during_training")
    mf.validation_curves(records, folder, "validation_curves")
    mf.accuracy_vs_parameters(records, folder, "accuracy_vs_parameters")
