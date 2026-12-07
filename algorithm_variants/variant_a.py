"""Variant A: quantum embedding, classical prototypes. The circuit's n Pauli-Z
expectation values form a vector; prototype = mean of the support vectors;
score = -tau * squared Euclidean distance."""

import numpy as np
import torch
import torch.nn as nn

from feature_reduction import projection
from quantum_circuit import make_circuit, to_angles


class VariantA(nn.Module):
    key = "variant_a"
    name = "Variant A (measurement space)"
    quantum = True
    uses_angles = True
    tau_init = 1.0

    def __init__(self, in_dim, width=8, n_layers=3, reduction="learned_linear",
                 entangle=True, reupload=True, per_layer=False):
        super().__init__()
        self.width, self.n_layers, self.per_layer = width, n_layers, per_layer
        self.proj = projection(reduction, in_dim, width * n_layers if per_layer else width)
        self.theta = nn.Parameter(0.1 * torch.randn(n_layers, width, 2, dtype=torch.float64))
        self.circuit = make_circuit(width, n_layers, "z", entangle, reupload, per_layer)
        self.log_tau = nn.Parameter(torch.tensor(np.log(self.tau_init), dtype=torch.float64))

    def embed(self, x):
        angles = to_angles(self.proj(x))
        if self.per_layer:
            angles = angles.reshape(-1, self.n_layers, self.width)
        return torch.stack(self.circuit(angles, self.theta), dim=-1)   # (M, n) in [-1, 1]

    def score(self, s, q, n_way, k_shot):
        protos = s.reshape(n_way, k_shot, -1).mean(1)
        return -self.log_tau.exp() * torch.cdist(q, protos) ** 2
