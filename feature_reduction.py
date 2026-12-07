"""Feature reduction: 384 sentence-embedding numbers -> n features.

  learned_linear  a trainable 384 -> n linear map (no bias), part of the model
  pca / lda       a frozen map fitted on TRAINING sentences only, then z-scored
                  with training statistics. Cached in data/reducers/ (one file per
                  method, width and scikit-learn version) as a plain matrix.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch.nn as nn


def projection(reduction, in_dim, n_features):
    """The model's first layer: trainable for learned_linear, identity for PCA/LDA
    (their features are computed once by load_or_fit_reducer)."""
    if reduction == "learned_linear":
        return nn.Linear(in_dim, n_features, bias=False)
    if in_dim != n_features:
        raise ValueError("PCA/LDA output width must match the model's input width")
    return nn.Identity()


def _digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _training_rows(meta, n_rows):
    splits = meta["splits"]
    relations = sorted(splits["train"])
    if any(set(splits[a]) & set(splits[b]) for a, b in
           (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Relation labels overlap between data splits")
    rows = np.array([row for relation in relations
                     for row in splits["train"][relation]], dtype=np.int64)
    labels = np.array([i for i, relation in enumerate(relations)
                       for _ in splits["train"][relation]], dtype=np.int64)
    if len(rows) == 0 or len(np.unique(rows)) != len(rows):
        raise ValueError("Training row indices are empty or duplicated")
    if rows.min() < 0 or rows.max() >= n_rows:
        raise ValueError("Training row index is outside the embedding cache")
    other = {row for split in ("val", "test")
             for indices in splits[split].values() for row in indices}
    if other.intersection(rows):
        raise ValueError("Sentence rows overlap between train and evaluation")
    return rows, labels, relations


def load_or_fit_reducer(embeddings, meta, data_dir, method, n_components):
    """Return transformed embeddings and reproducibility metadata.

    Only train rows are passed to sklearn.fit. The returned transform is frozen;
    the quantum circuit parameters remain trainable in qpn.Model.
    """
    if method not in ("pca", "lda"):
        raise ValueError(f"Unsupported fixed reduction method: {method}")
    import sklearn
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    x = np.asarray(embeddings, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Embeddings must be a finite 2D array")
    rows, labels, relations = _training_rows(meta, len(x))
    if n_components < 1 or n_components > x.shape[1]:
        raise ValueError("Invalid number of reduction components")
    if method == "lda" and n_components > len(relations) - 1:
        raise ValueError("LDA components cannot exceed training classes minus one")

    data_dir = Path(data_dir)
    source = {
        "embeddings_sha256": _digest(data_dir / "embeddings.npy"),
        "meta_sha256": _digest(data_dir / "meta.json"),
        "sklearn_version": sklearn.__version__,
        "method": method,
        "n_components": int(n_components),
        "fit_split": "train",
        "n_fit_rows": int(len(rows)),
        "n_fit_classes": int(len(relations)),
        "scaling": "train_component_zscore_std_floor_1e-12",
    }
    cache_dir = data_dir / "reducers"
    cache_dir.mkdir(exist_ok=True)
    path = cache_dir / f"{method}_w{n_components}_sklearn{sklearn.__version__}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as cached:
            found = json.loads(str(cached["metadata"].item()))
            if found != source:
                raise ValueError(f"Stale reducer cache: {path}; remove or rename it")
            matrix = cached["matrix"]
            intercept = cached["intercept"]
            train_mean = cached["train_mean"]
            train_std = cached["train_std"]
    else:
        if method == "pca":
            reducer = PCA(n_components=n_components, svd_solver="randomized",
                          random_state=0)
            reducer.fit(x[rows])
        else:
            reducer = LinearDiscriminantAnalysis(n_components=n_components,
                                                 solver="svd")
            reducer.fit(x[rows], labels)

        # Both sklearn transforms are affine. Derive the exact fitted map from
        # the public transform API, avoiding private sklearn attributes.
        intercept = reducer.transform(np.zeros((1, x.shape[1])))[0]
        matrix = reducer.transform(np.eye(x.shape[1])) - intercept
        train_projection = x[rows] @ matrix + intercept
        train_mean = train_projection.mean(axis=0)
        train_std = np.maximum(train_projection.std(axis=0), 1e-12)
        # Check the saved affine map against the fitted estimator.
        if not np.allclose(train_projection[:16], reducer.transform(x[rows[:16]]),
                           rtol=1e-8, atol=1e-8):
            raise AssertionError("Fitted reducer is not represented by its saved map")
        temporary = cache_dir / f".{path.name}.{os.getpid()}.tmp.npz"
        np.savez_compressed(temporary, matrix=matrix, intercept=intercept,
                            train_mean=train_mean, train_std=train_std,
                            metadata=json.dumps(source, sort_keys=True))
        os.replace(temporary, path)

    if matrix.shape != (x.shape[1], n_components):
        raise ValueError(f"Unexpected reducer matrix shape in {path}")
    projected = (x @ matrix + intercept - train_mean) / train_std
    if projected.shape != (len(x), n_components) or not np.isfinite(projected).all():
        raise ValueError("Reducer produced invalid projected embeddings")
    return projected, {**source, "cache_path": str(path),
                       "train_relation_to_label": {
                           relation: i for i, relation in enumerate(relations)}}
