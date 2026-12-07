"""Classical prototypical network (Snell et al., 2017).

Features -> (learned linear | PCA | LDA) -> prototype = mean of the support
vectors -> score = -tau * squared Euclidean distance (or tau * cosine similarity).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from feature_reduction import projection


class ClassicalEuclidean(nn.Module):
    key = "classical_euclid"
    name = "Classical ProtoNet (Euclidean)"
    quantum = False
    uses_angles = False
    tau_init = 1.0

    def __init__(self, in_dim, width=8, reduction="learned_linear"):
        super().__init__()
        self.proj = projection(reduction, in_dim, width)
        self.log_tau = nn.Parameter(torch.tensor(np.log(self.tau_init), dtype=torch.float64))

    def embed(self, x):
        return self.proj(x)

    def score(self, s, q, n_way, k_shot):
        protos = s.reshape(n_way, k_shot, -1).mean(1)
        return -self.log_tau.exp() * torch.cdist(q, protos) ** 2


class ClassicalCosine(ClassicalEuclidean):
    key = "classical_cosine"
    name = "Classical ProtoNet (cosine)"
    tau_init = 10.0

    def score(self, s, q, n_way, k_shot):
        protos = s.reshape(n_way, k_shot, -1).mean(1)
        return self.log_tau.exp() * (F.normalize(q, dim=-1) @ F.normalize(protos, dim=-1).T)
