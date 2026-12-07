"""QPN-FSTC (Variant B): our quantum prototypical network.

Each sentence's features become rotation angles of an n-qubit circuit, whose
output state |psi> represents the sentence. A class is represented by the
density matrix of its K support states,

    rho_c = (1/K) sum_i |psi_i><psi_i|,

and a query |q> is scored by its fidelity with that mixed state,

    F(q, c) = <q|rho_c|q> = (1/K) sum_i |<q|psi_i>|^2,

times a learned temperature tau. rho is never built: the K overlaps are enough.
"""

import numpy as np
import torch
import torch.nn as nn

from feature_reduction import projection
from quantum_circuit import make_circuit, to_angles


class QPNFSTC(nn.Module):
    key = "variant_b"
    name = "QPN-FSTC (Variant B, ours)"
    quantum = True          # has a circuit
    uses_angles = True      # features go through pi*tanh
    tau_init = 10.0

    def __init__(self, in_dim, width=8, n_layers=3, reduction="learned_linear",
                 entangle=True, reupload=True, per_layer=False):
        super().__init__()
        self.width, self.n_layers, self.per_layer = width, n_layers, per_layer
        self.proj = projection(reduction, in_dim, width * n_layers if per_layer else width)
        self.theta = nn.Parameter(0.1 * torch.randn(n_layers, width, 2, dtype=torch.float64))
        self.circuit = make_circuit(width, n_layers, "state", entangle, reupload, per_layer)
        self.log_tau = nn.Parameter(torch.tensor(np.log(self.tau_init), dtype=torch.float64))

    def embed(self, x):
        """(M, in_dim) features -> (M, 2^n) complex states."""
        angles = to_angles(self.proj(x))
        if self.per_layer:
            angles = angles.reshape(-1, self.n_layers, self.width)
        return self.circuit(angles, self.theta)

    def score(self, s, q, n_way, k_shot):
        """s: (n_way*k_shot, 2^n) support states, class-major; q: (Q, 2^n) queries.
        Returns (Q, n_way) scores: tau * (1/K) sum_i |<q|psi_i>|^2."""
        ov = q.conj() @ s.T
        fid = (ov.real ** 2 + ov.imag ** 2).reshape(-1, n_way, k_shot).mean(-1)
        return self.log_tau.exp() * fid
