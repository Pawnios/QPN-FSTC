"""qpn.episode_logits (the production code) against explicit formulas:
Variant B = <q|rho|q>, B-Liu = |<P|q>|^2 with P the unnormalised average,
B-Liu renormalised = |<P|q>|^2 / ||P||^2. Gradients are checked for B."""

import unittest

import numpy as np
import torch
import torch.nn as nn

import qpn


class Stub(nn.Module):
    """Stands in for Model: embed returns fixed states; tau = 1."""

    def __init__(self, method, states):
        super().__init__()
        self.method = method
        self.states = states
        self.log_tau = nn.Parameter(torch.zeros((), dtype=torch.float64))

    def embed(self, x):
        return self.states[x[:, 0].long()]


def random_states(n, dim, gen):
    z = torch.complex(torch.randn(n, dim, generator=gen, dtype=torch.float64),
                      torch.randn(n, dim, generator=gen, dtype=torch.float64))
    return z / z.norm(dim=-1, keepdim=True)


class DensityEquivalenceTest(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(12)

    def episode(self, n_qubits, k_shot, n_way=5, n_query=3):
        dim = 2 ** n_qubits
        n_rows = n_way * (k_shot + n_query)
        states = random_states(n_rows, dim, self.gen)
        emb = torch.arange(n_rows, dtype=torch.float64)[:, None]   # row id -> state
        support = torch.arange(n_way * k_shot).reshape(n_way, k_shot)
        query = torch.arange(n_way * k_shot, n_rows).reshape(n_way, n_query)
        return states, emb, support, query

    def test_variant_b_equals_density_matrix(self):
        for n_qubits in (2, 4):
            for k_shot in (1, 5):
                with self.subTest(n_qubits=n_qubits, k_shot=k_shot):
                    states, emb, sup, qry = self.episode(n_qubits, k_shot)
                    states.requires_grad_(False)
                    logits, _ = qpn.episode_logits(Stub("variant_b", states), emb, sup, qry)
                    s = states[sup.reshape(-1)].reshape(5, k_shot, -1)
                    q = states[qry.reshape(-1)]
                    rho = torch.einsum("cki,ckj->cij", s, s.conj()) / k_shot
                    explicit = torch.einsum("qi,cij,qj->qc", q.conj(), rho, q).real
                    self.assertTrue(torch.allclose(logits, explicit, atol=1e-12))

    def test_variant_b_gradients_match(self):
        states, emb, sup, qry = self.episode(3, 5)
        a = states.clone().requires_grad_(True)
        b = states.clone().requires_grad_(True)
        logits, _ = qpn.episode_logits(Stub("variant_b", a), emb, sup, qry)
        s = b[sup.reshape(-1)].reshape(5, 5, -1)
        q = b[qry.reshape(-1)]
        rho = torch.einsum("cki,ckj->cij", s, s.conj()) / 5
        explicit = torch.einsum("qi,cij,qj->qc", q.conj(), rho, q).real
        ga, = torch.autograd.grad(logits.square().sum(), a)
        gb, = torch.autograd.grad(explicit.square().sum(), b)
        self.assertTrue(torch.allclose(ga, gb, atol=1e-10))

    def test_liu_and_renormalised(self):
        for k_shot in (1, 5):
            states, emb, sup, qry = self.episode(3, k_shot)
            s = states[sup.reshape(-1)].reshape(5, k_shot, -1)
            q = states[qry.reshape(-1)]
            proto = s.mean(1)                                    # unnormalised P_c
            liu = (q.conj() @ proto.T).abs().square()            # |<P|q>|^2
            got, _ = qpn.episode_logits(Stub("variant_b_liu", states), emb, sup, qry)
            self.assertTrue(torch.allclose(got, liu, atol=1e-12))
            norm2 = proto.abs().square().sum(-1)
            got_r, _ = qpn.episode_logits(Stub("variant_b_liu_renorm", states), emb, sup, qry)
            self.assertTrue(torch.allclose(got_r, liu / norm2, atol=1e-12))
            if k_shot == 1:   # B and B-Liu coincide at 1-shot
                got_b, _ = qpn.episode_logits(Stub("variant_b", states), emb, sup, qry)
                self.assertTrue(torch.allclose(got_b, got, atol=1e-12))


class RunNameTest(unittest.TestCase):
    def test_names_state_the_setting(self):
        import studies
        c = studies.cfg("nearest_centroid", 5, 0, reduction="pca")
        self.assertEqual(qpn.run_name(c), "nearest_centroid_5way5shot_d8_pca_seed0")
        c = studies.cfg("variant_b", 1, 2, width=4, reduction="lda")
        self.assertEqual(qpn.run_name(c), "variant_b_5way1shot_q4_lda_seed2")
        c = studies.cfg("variant_b", 5, 1, n_layers=8, per_layer_features=True)
        self.assertEqual(qpn.run_name(c), "variant_b_5way5shot_q8_L8_in64_linear_seed1")


if __name__ == "__main__":
    unittest.main()
