"""Circuit-bypass control (as in Liu et al.): the same input map as the quantum
models (features -> pi*tanh angles) but the circuit is replaced by a classical
n x n linear layer, then Euclidean prototypes. Any gap to the quantum models is
then due to the circuit, not to the input map."""

import numpy as np
import torch
import torch.nn as nn

from feature_reduction import projection
from quantum_circuit import to_angles


class CircuitBypass(nn.Module):
    key = "bypass"
    name = "Circuit-bypass control"
    quantum = False
    uses_angles = True
    tau_init = 1.0

    def __init__(self, in_dim, width=8, reduction="learned_linear"):
        super().__init__()
        self.proj = projection(reduction, in_dim, width)
        self.bypass = nn.Linear(width, width, bias=False)      # stands in for the circuit
        self.log_tau = nn.Parameter(torch.tensor(np.log(self.tau_init), dtype=torch.float64))

    def embed(self, x):
        return self.bypass(to_angles(self.proj(x)))

    def score(self, s, q, n_way, k_shot):
        protos = s.reshape(n_way, k_shot, -1).mean(1)
        return -self.log_tau.exp() * torch.cdist(q, protos) ** 2
