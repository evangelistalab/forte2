import numpy as np

from forte2.lib import rdms
from forte2.lib.det import Determinant
from forte2.lib.sparse_ops import SparseOperator, SparseState
from forte2.mp import RMP2, UMP2


def test_mp2_reference_and_linear_doubles_match_determinant_rdms():
    """Compare the constant and linear terms with explicit operator matrix elements."""
    reference = SparseState(Determinant("2200"))
    direct, exchange = -0.17, 0.04
    excitation = SparseOperator()
    excitation.add("[2a+ 3a+ 1a- 0a-]", direct - exchange)
    excitation.add("[2b+ 3b+ 1b- 0b-]", direct - exchange)
    excitation.add("[2a+ 3b+ 1b- 0a-]", direct)
    excitation.add("[3a+ 2b+ 0b- 1a-]", direct)
    excitation.add("[3a+ 2b+ 1b- 0a-]", exchange)
    excitation.add("[2a+ 3b+ 0b- 1a-]", exchange)
    excited = excitation @ reference

    def reference_plus_transition(compute):
        return (
            compute(reference, reference, 4)
            + compute(reference, excited, 4)
            + compute(excited, reference, 4)
        )

    aa, ab, bb = (
        reference_plus_transition(compute)
        for compute in (rdms.compute_aa_2rdm, rdms.compute_ab_2rdm, rdms.compute_bb_2rdm)
    )
    spin_sum = aa + ab + ab.transpose(1, 0, 3, 2) + bb
    one_spin = np.diag([1.0, 1.0, 0.0, 0.0])
    t2 = np.zeros((2, 2, 2, 2))
    t2[0, 1, 0, 1] = t2[1, 0, 1, 0] = direct
    t2[0, 1, 1, 0] = t2[1, 0, 0, 1] = exchange

    restricted = RMP2()
    restricted.nocc = restricted.nvir = 2
    assert np.allclose(restricted._make_mp2_sf_2rdm(t2, 2 * one_spin), spin_sum)

    unrestricted = UMP2()
    unrestricted.nmo = 4
    unrestricted.naocc = unrestricted.nbocc = 2
    same_spin = t2 - t2.swapaxes(2, 3)
    blocks = unrestricted._make_mp2_2rdm(one_spin, one_spin, (same_spin, same_spin, t2))
    for actual, expected in zip(blocks, (aa, ab, bb)):
        assert np.allclose(actual, expected)


def test_ao_densities_are_invariant_to_independent_orbital_phases():
    rng = np.random.default_rng(17)
    ca, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    cb, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    phase_a, phase_b = np.exp(1j * rng.uniform(-np.pi, np.pi, (2, 3)))
    ca_phased = ca * phase_a
    cb_phased = cb * phase_b

    # An orbital phase multiplies creation indices and its conjugate multiplies
    # annihilation indices in the MO representation of the same operator density.
    g1 = rng.normal(size=(3, 3))
    g1 += g1.T
    g1_phased = np.einsum("p,q,pq->pq", phase_a, phase_a.conj(), g1)
    g2 = rng.normal(size=(3, 3, 3, 3))
    g2 += g2.transpose(2, 3, 0, 1)
    g2_phased = np.einsum(
        "p,q,r,s,pqrs->pqrs", phase_a, phase_b, phase_a.conj(), phase_b.conj(), g2
    )

    mp2 = UMP2()
    assert np.allclose(
        mp2._transform_1rdm_mo_to_ao(g1, ca),
        mp2._transform_1rdm_mo_to_ao(g1_phased, ca_phased),
    )
    assert np.allclose(
        mp2._transform_2rdm_mo_to_ao(g2, ca, cb),
        mp2._transform_2rdm_mo_to_ao(g2_phased, ca_phased, cb_phased),
    )
