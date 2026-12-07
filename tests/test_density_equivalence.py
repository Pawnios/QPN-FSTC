"""The real scoring code of QPN-FSTC and B-Liu against explicit formulas:
QPN-FSTC = <q|rho|q>; B-Liu = |<P|q>|^2 with P the unnormalised average state;
B-Liu renormalised = |<P|q>|^2 / ||P||^2. Gradients are checked for QPN-FSTC."""

import unittest

import torch

from algorithm_variants.variant_b_liu import VariantBLiu, VariantBLiuRenormalised
from qpn_fstc import QPNFSTC


def random_states(n, dim, gen):
    z = torch.complex(torch.randn(n, dim, generator=gen, dtype=torch.float64),
                      torch.randn(n, dim, generator=gen, dtype=torch.float64))
    return z / z.norm(dim=-1, keepdim=True)


def model(cls, n_qubits=2):
    m = cls(in_dim=4, width=n_qubits)
    m.log_tau.data.zero_()                     # tau = 1, so scores are the raw fidelities
    return m


class ScoringTest(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(12)

    def states(self, n_qubits, k_shot, n_way=5, n_query=3):
        s = random_states(n_way * k_shot, 2 ** n_qubits, self.gen)
        q = random_states(n_way * n_query, 2 ** n_qubits, self.gen)
        return s, q

    def test_qpn_fstc_equals_density_matrix(self):
        for n_qubits in (2, 4):
            for k in (1, 5):
                with self.subTest(n_qubits=n_qubits, k_shot=k):
                    s, q = self.states(n_qubits, k)
                    got = model(QPNFSTC).score(s, q, 5, k)
                    sc = s.reshape(5, k, -1)
                    rho = torch.einsum("cki,ckj->cij", sc, sc.conj()) / k
                    want = torch.einsum("qi,cij,qj->qc", q.conj(), rho, q).real
                    self.assertTrue(torch.allclose(got, want, atol=1e-12))

    def test_qpn_fstc_gradients_match(self):
        s, q = self.states(3, 5)
        a, b = s.clone().requires_grad_(True), s.clone().requires_grad_(True)
        got = model(QPNFSTC).score(a, q, 5, 5)
        sc = b.reshape(5, 5, -1)
        rho = torch.einsum("cki,ckj->cij", sc, sc.conj()) / 5
        want = torch.einsum("qi,cij,qj->qc", q.conj(), rho, q).real
        ga, = torch.autograd.grad(got.square().sum(), a)
        gb, = torch.autograd.grad(want.square().sum(), b)
        self.assertTrue(torch.allclose(ga, gb, atol=1e-10))

    def test_bliu_and_renormalised(self):
        for k in (1, 5):
            s, q = self.states(3, k)
            proto = s.reshape(5, k, -1).mean(1)
            liu = (q.conj() @ proto.T).abs().square()
            self.assertTrue(torch.allclose(model(VariantBLiu).score(s, q, 5, k), liu, atol=1e-12))
            renorm = liu / proto.abs().square().sum(-1)
            self.assertTrue(torch.allclose(model(VariantBLiuRenormalised).score(s, q, 5, k),
                                           renorm, atol=1e-12))
            if k == 1:          # one support state: QPN-FSTC and B-Liu are identical
                self.assertTrue(torch.allclose(model(QPNFSTC).score(s, q, 5, 1), liu, atol=1e-12))


class RunNameTest(unittest.TestCase):
    def test_names_state_the_setting(self):
        from experiments.common import cfg
        from training import run_name
        self.assertEqual(run_name(cfg("nearest_centroid", 5, 0, reduction="pca")),
                         "nearest_centroid_5way5shot_d8_pca_seed0")
        self.assertEqual(run_name(cfg("variant_b", 1, 2, width=4, reduction="lda")),
                         "variant_b_5way1shot_q4_lda_seed2")
        self.assertEqual(run_name(cfg("variant_b", 5, 1, n_layers=8, per_layer_features=True)),
                         "variant_b_5way5shot_q8_L8_in64_linear_seed1")


if __name__ == "__main__":
    unittest.main()
