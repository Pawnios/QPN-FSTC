"""Variant B-Liu: the amplitude-average prototype of Liu et al. (2022, eq. 7).

Same circuit and states as QPN-FSTC, but the class prototype is the average of
the support STATES, P_c = (1/K) sum_i |psi_i> (not renormalised), and the score is

    |<P_c|q>|^2 = |(1/K) sum_i <psi_i|q>|^2        (square of the average)

against QPN-FSTC's (1/K) sum_i |<psi_i|q>|^2       (average of the squares).
At K = 1 the two are identical. Scored with the same softmax(tau * F) head as
QPN-FSTC (Liu et al.'s eq. 8 normalises the fidelities instead).

VariantBLiuRenormalised divides by ||P_c||^2, i.e. renormalises the prototype
to a unit state (used in the circuit-parts ablation).
"""

from qpn_fstc import QPNFSTC


class VariantBLiu(QPNFSTC):
    key = "variant_b_liu"
    name = "Variant B-Liu (amplitude average)"

    def score(self, s, q, n_way, k_shot):
        ov = (q.conj() @ s.T).reshape(-1, n_way, k_shot).mean(-1)     # <P_c|q>
        return self.log_tau.exp() * (ov.real ** 2 + ov.imag ** 2)


class VariantBLiuRenormalised(VariantBLiu):
    key = "variant_b_liu_renorm"
    name = "Variant B-Liu, renormalised"

    def score(self, s, q, n_way, k_shot):
        proto = s.reshape(n_way, k_shot, -1).mean(1)
        norm2 = (proto.real ** 2 + proto.imag ** 2).sum(-1)          # ||P_c||^2
        return super().score(s, q, n_way, k_shot) / norm2.clamp_min(1e-12)
