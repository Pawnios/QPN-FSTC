"""Ablation: 64 input features instead of 8."""

import make_figures as mf
from experiments.common import SHOTS, cfg

NAME = "input_64"
FOLDER = "ablations/input_64"
TITLE = "Widening the input to 64 features"
QUESTION = "Does a wider input help the quantum model as it helps the classical one?"
VARIES = ("input features 8 vs 64: QPN-FSTC and B-Liu read 64 features with 8 qubits x 8 "
          "layers (8 new features per layer); classical ProtoNet at 8-d and 64-d; 1/5-shot; seeds 0-4")
FIXED = "learned linear reduction, training protocol"
HOW_TO_READ = ("64 inputs need 8 layers, so the circuit depth also changes (15 -> 40). Compare "
               "with the 8-feature rows of the main comparison.")
TABLE = {"rows": ["method", "shot", "features"], "col": "reduction"}


def configs(seeds, lr_for):
    quantum = [cfg(m, k, s, lr_for, n_layers=8, per_layer_features=True)
               for m in ("variant_b", "variant_b_liu") for k in SHOTS for s in seeds]
    classical = [cfg(m, k, s, lr_for, width=w) for m in ("classical_euclid", "classical_cosine")
                 for w in (8, 64) for k in SHOTS for s in seeds]
    return quantum + classical


def figures(records, folder):
    mf.bars(records, folder, "accuracy_8_vs_64_features",
            lambda r: f"{r['method']}, {r['features']} inputs",
            lambda r: mf.COLOR[r["method_key"]], "Learned linear")
