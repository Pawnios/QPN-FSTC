"""Every study's grid, written once. A study is a plain dict:

  title, question, varies, fixed, read   -> the study README (plain words)
  configs(seeds, lr_for)                 -> list of qpn.py config dicts
  table                                  -> how the results table is laid out

lr_for(method) returns the learning rate chosen in 00_lr_check (5e-3 until
that study has run). Nothing here trains anything.
"""

SEEDS = (0, 1, 2, 3, 4)
SHOTS = (1, 5)
REDUCTIONS = ("learned_linear", "pca", "lda")
TRAINED = ("classical_euclid", "classical_cosine", "bypass",
           "variant_a", "variant_b", "variant_b_liu")
ALL_METHODS = ("nearest_centroid",) + TRAINED
LRS = (1e-3, 5e-3, 1e-2)

BASE = {"data": "data", "n_way": 5, "n_query": 5, "width": 8,
        "reduction": "learned_linear", "n_layers": 3, "no_entangle": False,
        "no_reupload": False, "per_layer_features": False,
        "train_episodes": 5000, "val_episodes": 300, "test_episodes": 1000,
        "eval_every": 1000, "lr": 5e-3}


def cfg(method, shot, seed, lr_for=None, **changes):
    c = dict(BASE, method=method, k_shot=shot, seed=seed, **changes)
    if lr_for is not None and "lr" not in changes:
        c["lr"] = lr_for(method)
    return c


def seeds_for(method, seeds):
    """Nearest centroid is deterministic: one run stands for every seed."""
    return seeds[:1] if method == "nearest_centroid" else seeds


# ------------------------------------------------------------------- the grids

def lr_check(seeds, lr_for):
    return [cfg(m, k, 0, lr=lr) for m in TRAINED for k in SHOTS for lr in LRS]


def main_comparison(seeds, lr_for):
    return [cfg(m, k, s, lr_for, reduction=r)
            for m in ALL_METHODS for r in REDUCTIONS for k in SHOTS
            for s in seeds_for(m, seeds)
            if not (m == "nearest_centroid" and r == "learned_linear")]


def qubits_x_reduction(seeds, lr_for):
    return [cfg("variant_b", k, s, lr_for, width=w, reduction=r)
            for w in (2, 4, 8, 10) for r in REDUCTIONS for k in SHOTS for s in seeds]


def bliu_qubits(seeds, lr_for):
    return [cfg(m, k, s, lr_for, width=w)
            for m in ("variant_b", "variant_b_liu", "classical_euclid", "bypass")
            for w in (2, 4, 8, 10) for k in SHOTS for s in seeds]


def input64(seeds, lr_for):
    quantum = [cfg(m, k, s, lr_for, n_layers=8, per_layer_features=True)
               for m in ("variant_b", "variant_b_liu") for k in SHOTS for s in seeds]
    classical = [cfg(m, k, s, lr_for, width=w)
                 for m in ("classical_euclid", "classical_cosine") for w in (8, 64)
                 for k in SHOTS for s in seeds]
    return quantum + classical


def circuit_ablations(seeds, lr_for):
    out = []
    for k in SHOTS:
        for s in seeds:
            out += [cfg("variant_b", k, s, lr_for),
                    cfg("variant_b", k, s, lr_for, no_entangle=True),
                    cfg("variant_b", k, s, lr_for, no_reupload=True),
                    cfg("variant_b", k, s, lr_for, n_layers=1),
                    cfg("variant_b", k, s, lr_for, n_layers=2),
                    cfg("variant_b_liu", k, s, lr_for),
                    cfg("variant_b_liu_renorm", k, s, lr=lr_for("variant_b_liu"))]
    return out


ENTITY_DATA = ("data", "data_variants/no_tags", "data_variants/masked")


def entity_sensitivity(seeds, lr_for):
    out = []
    for d in ENTITY_DATA:
        for k in SHOTS:
            out += [cfg("nearest_centroid", k, 0, data=d, reduction=r) for r in ("pca", "lda")]
            out += [cfg(m, k, s, lr_for, data=d) for m in ("classical_euclid", "variant_b")
                    for s in seeds]
    return out


# --------------------------------------------------------------------- studies

STUDIES = {
    "00_lr_check": dict(
        title="Learning-rate check (validation only)",
        question="Which learning rate should each trained method use? Chosen on the "
                 "300 validation episodes only, never on test.",
        varies="learning rate {1e-3, 5e-3, 1e-2}, method (6 trained methods), shot {1, 5}",
        fixed="8 qubits / 8 features, learned linear reduction, 3 layers, seed 0, "
              "5,000 training episodes, checkpoint every 1,000",
        read="The table shows best validation accuracy (%). lr_choice.json holds the "
             "lr with the highest mean validation accuracy over both shots for each "
             "method; every later study uses it. Test accuracy is saved but must not "
             "be used to choose.",
        configs=lr_check, table={"rows": ["method", "shot"], "col": "lr", "value": "val"}),
    "01_main_comparison": dict(
        title="Main comparison: 7 methods x 3 feature reductions, 8 features",
        question="Does the quantum prototype construction matter, and how do the "
                 "quantum models compare with classical ones when every method sees the "
                 "same 8 features?",
        varies="method (7), feature reduction {learned linear, PCA, LDA}, shot {1, 5}, "
               "seed 0-4",
        fixed="8 features (8 qubits for quantum methods), 3 layers, depth 15, "
              "5-way, 5 queries, 5,000 training episodes, same 1,000 test episodes",
        read="Cells are mean (SD) test accuracy over 5 seeds; summary.csv lists every "
             "seed. Nearest centroid trains nothing, so it has no learned-linear cell "
             "and one run per cell (deterministic). With PCA/LDA the classical "
             "Euclidean and cosine models have only the temperature tau left to train, "
             "and tau never changes which class wins, so those cells equal nearest "
             "centroid with the same distance. Trainable parameters differ under "
             "PCA/LDA: quantum 49, bypass 65, classical 1, nearest centroid 0. "
             "paired.csv compares B with B-Liu, bypass, classical Euclidean and A on "
             "the identical test episodes.",
        configs=main_comparison,
        table={"rows": ["shot", "method"], "col": "reduction", "value": "test"}),
    "02_qubits_x_reduction": dict(
        title="Variant B: qubits x feature reduction",
        question="How does Variant B change with qubit count, and does the feature "
                 "reduction method matter?",
        varies="qubits {2, 4, 8, 10} (= input width), reduction {learned linear, PCA, "
               "LDA}, shot {1, 5}, seed 0-4",
        fixed="Variant B, 3 layers (depth 15), same episodes and training protocol",
        read="Qubit count and input width change together. Confound: learned linear "
             "trains 780-3,900 parameters, PCA/LDA only 13-61 (the circuit and tau). "
             "overlaps/ holds the query-support overlap distributions for the "
             "fidelity-concentration hypothesis.",
        configs=qubits_x_reduction,
        table={"rows": ["shot", "qubits"], "col": "reduction", "value": "test"}),
    "03_dim_sweep": dict(
        title="Nearest centroid vs dimension (no training)",
        question="How much accuracy is lost purely to dimensionality?",
        varies="PCA dimension {2, 4, 8, 10, 16, 32, 64, 128, 384}, plain vs z-scored",
        fixed="train-only PCA, nearest centroid, same 1,000 test episodes; deterministic",
        read="Accuracy only, no seeds. PCA-384 equals the raw embeddings. "
             "'z-scored' is the input the PCA-based models in 01/02 see.",
        configs=None, table={"rows": ["dim"], "col": "series", "value": "test"}),
    "04_bliu_qubits": dict(
        title="B vs B-Liu (and classical, bypass) across qubit counts",
        question="Does B's advantage over B-Liu grow with the number of qubits?",
        varies="method {B, B-Liu, classical Euclidean, bypass}, width {2, 4, 8, 10}, "
               "shot {1, 5}, seed 0-4",
        fixed="learned linear reduction, 3 layers",
        read="At 1-shot B and B-Liu are mathematically identical. The bypass layer is "
             "n x n (4/16/64/100 parameters) against 6n+1 for the circuit, so it is "
             "matched only near 8.",
        configs=bliu_qubits,
        table={"rows": ["shot", "qubits"], "col": "method", "value": "test"}),
    "05_input64": dict(
        title="Widening the input to 64 features",
        question="Does widening the bottleneck help the quantum model as it helps the "
                 "classical one?",
        varies="method, input width (quantum 8 qubits x 8 layers reading 64 features; "
               "classical 8-d and 64-d), shot {1, 5}, seed 0-4",
        fixed="learned linear reduction, training protocol",
        read="Confound: 64 inputs need 8 layers, so circuit depth goes 15 -> 40 along "
             "with the input width.",
        configs=input64,
        table={"rows": ["shot", "features"], "col": "method", "value": "test"}),
    "06_finite_shot": dict(
        title="Finite measurement shots (hardware-noise check)",
        question="If fidelities were estimated from measurements instead of exact "
                 "statevectors, which prototype degrades more gracefully?",
        varies="measurement shots {100, 1,000, 10,000} and exact",
        fixed="the trained 01 models (8 qubits, all 3 reductions); no retraining",
        read="B uses a swap-test model: each fidelity F is estimated from shots with "
             "P(0) = (1+F)/2. B-Liu needs complex overlaps, so it uses a Hadamard-test "
             "model for the real and imaginary part of every overlap. Cells are mean "
             "(SD) over the 5 trained seeds.",
        configs=None,
        table={"rows": ["method", "reduction", "shot"], "col": "measurement shots",
               "value": "test"}),
    "07_optional_circuit_ablations": dict(
        title="Circuit ablations",
        question="Which parts of the circuit matter: entanglement, re-uploading, depth? "
                 "And does renormalising Liu's prototype change the picture?",
        varies="no entanglement, no re-uploading, 1/2/3 layers, B-Liu renormalised",
        fixed="8 qubits, learned linear reduction, shot {1, 5}, seed 0-4",
        read="Compare every row with the full Variant B row.",
        configs=circuit_ablations,
        table={"rows": ["variant"], "col": "shot", "value": "test"}),
    "08_entity_sensitivity": dict(
        title="Entity-name shortcut check",
        question="How much does each method rely on the entity names appended to the "
                 "sentence?",
        varies="text given to the encoder: as in data/ (sentence + [head]/[tail] tags), "
               "no tags, entities masked as [HEAD]/[TAIL]",
        fixed="same frozen encoder, same rows and episodes; 8 features",
        read="If every method drops by about the same amount, the shortcut is shared. "
             "If nearest centroid drops much more, part of its accuracy was the "
             "shortcut. The variant embeddings live in data_variants/; data/ is never "
             "touched.",
        configs=entity_sensitivity,
        table={"rows": ["shot", "method", "reduction"], "col": "text", "value": "test"}),
}


def est_minutes(c):
    """Rough single-run time on one CPU core (from the earlier runs)."""
    if c["method"] == "nearest_centroid":
        return 0.1
    if c["method"] not in ("variant_a", "variant_b", "variant_b_liu",
                           "variant_b_liu_renorm"):
        return 0.15
    base = {2: 0.7, 4: 1.2, 8: 2.5, 10: 9.0}.get(c["width"], 3.0)
    if c["width"] == 10 and c["k_shot"] == 5:
        base = 20.0
    elif c["k_shot"] == 5:
        base *= 1.3
    return base * c["n_layers"] / 3
