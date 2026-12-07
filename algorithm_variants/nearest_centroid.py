"""Nearest centroid: no training. Class prototype = mean of the support features
(PCA or LDA, 8 features); a query goes to the class with the nearest prototype."""

import torch
import torch.nn as nn

from feature_reduction import projection


class NearestCentroid(nn.Module):
    key = "nearest_centroid"
    name = "Nearest centroid (no training)"
    quantum = False
    uses_angles = False

    def __init__(self, in_dim, width=8, reduction="pca"):
        super().__init__()
        self.proj = projection(reduction, in_dim, width)

    def embed(self, x):
        return self.proj(x)

    def score(self, s, q, n_way, k_shot):
        protos = s.reshape(n_way, k_shot, -1).mean(1)
        return -torch.cdist(q, protos) ** 2
