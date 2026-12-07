"""The production overlap score equals an explicit density-matrix score."""

import unittest

import torch


class DensityEquivalenceTest(unittest.TestCase):
    def test_scores_and_state_gradients(self):
        torch.manual_seed(12)
        for n_qubits in (2, 4):
            for k_shot in (1, 5):
                with self.subTest(n_qubits=n_qubits, k_shot=k_shot):
                    dim = 2 ** n_qubits
                    real = torch.randn(5, k_shot, dim, dtype=torch.float64,
                                       requires_grad=True)
                    imag = torch.randn(5, k_shot, dim, dtype=torch.float64,
                                       requires_grad=True)
                    query_real = torch.randn(7, dim, dtype=torch.float64,
                                             requires_grad=True)
                    query_imag = torch.randn(7, dim, dtype=torch.float64,
                                             requires_grad=True)
                    support = torch.complex(real, imag)
                    support = support / support.norm(dim=-1, keepdim=True)
                    query = torch.complex(query_real, query_imag)
                    query = query / query.norm(dim=-1, keepdim=True)

                    overlap = query.conj() @ support.reshape(-1, dim).T
                    matrix_free = overlap.abs().square().reshape(7, 5, k_shot).mean(-1)
                    rho = torch.einsum("cki,ckj->cij", support,
                                       support.conj()) / k_shot
                    explicit = torch.einsum("qi,cij,qj->qc", query.conj(), rho,
                                            query).real
                    self.assertTrue(torch.allclose(matrix_free, explicit,
                                                   atol=1e-12, rtol=1e-12))

                    inputs = (real, imag, query_real, query_imag)
                    left = torch.autograd.grad(matrix_free.square().sum(), inputs,
                                               retain_graph=True)
                    right = torch.autograd.grad(explicit.square().sum(), inputs)
                    for a, b in zip(left, right):
                        self.assertTrue(torch.allclose(a, b, atol=1e-10,
                                                       rtol=1e-10))


if __name__ == "__main__":
    unittest.main()
