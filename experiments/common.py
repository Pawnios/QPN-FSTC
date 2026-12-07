"""Settings shared by every experiment and a helper that builds one run's config."""

SEEDS = (0, 1, 2, 3, 4)
SHOTS = (1, 5)
REDUCTIONS = ("learned_linear", "pca", "lda")
TRAINED = ("classical_euclid", "classical_cosine", "bypass", "variant_a", "variant_b",
           "variant_b_liu")
ALL_METHODS = ("nearest_centroid",) + TRAINED

BASE = {"data": "data", "n_way": 5, "n_query": 5, "width": 8, "reduction": "learned_linear",
        "n_layers": 3, "no_entangle": False, "no_reupload": False,
        "per_layer_features": False, "train_episodes": 5000, "val_episodes": 300,
        "test_episodes": 1000, "eval_every": 1000, "lr": 5e-3}


def cfg(method, shot, seed, lr_for=None, **changes):
    """One run: the base protocol, this method/shot/seed, its learning rate and changes."""
    c = dict(BASE, method=method, k_shot=shot, seed=seed, **changes)
    if lr_for is not None and "lr" not in changes:
        c["lr"] = lr_for(method)
    return c


def seeds_for(method, seeds):
    """Nearest centroid is deterministic: one run stands for every seed."""
    return seeds[:1] if method == "nearest_centroid" else seeds
