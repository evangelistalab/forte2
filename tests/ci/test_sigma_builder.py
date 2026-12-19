import numpy as np
import pytest

from forte2.lib.ci_helpers import (
    CIStrings,
    CISigmaBuilder,
    CISpinAdapter,
    RelCISigmaBuilder,
    SelectedCIHelper,
    RelSelectedCIHelper,
)
from forte2.lib import sparse_ops as sop
from forte2.lib.det import SlaterRules, make_hamiltonian_matrix
from forte2.helpers.comparisons import approx


def _random_real_integrals(rng, norb, symmetric_H):
    H = rng.normal(size=(norb, norb))
    if symmetric_H:
        H = H + H.T
    V = rng.normal(size=(norb, norb, norb, norb))
    V = V + V.transpose(2, 1, 0, 3)  # p <-> r
    V = V + V.transpose(0, 3, 2, 1)  # q <-> s
    V = V + V.transpose(1, 0, 3, 2)  # (p,r) <-> (q,s)
    return H, V


def _random_complex_integrals(rng, norb, symmetric_H):
    H = rng.normal(size=(norb, norb)) + 1j * rng.normal(size=(norb, norb))
    if symmetric_H:
        H = H + H.T.conj()
    V = rng.normal(size=(norb, norb, norb, norb)) + 1j * rng.normal(
        size=(norb, norb, norb, norb)
    )
    V = V + V.transpose(1, 0, 3, 2)  # electron exchange: <pq|rs> = <qp|sr>
    V = V + V.transpose(2, 3, 0, 1).conj()  # Hermiticity: <pq|rs> = <rs|pq>*
    return H, V


@pytest.mark.parametrize("algorithm", ["kh", "hz"])
@pytest.mark.parametrize("symmetric_H", [True, False])
@pytest.mark.parametrize("with_symmetry", [False, True], ids=["C1", "C2v"])
def test_real_sigma_build_against_sparse_ops(algorithm, symmetric_H, with_symmetry):
    norb = 6
    if with_symmetry:
        lists = CIStrings(2, 2, 3, [[0, 2, 1], [3, 0, 1]], [2], [2])
    else:
        lists = CIStrings(2, 2, 0, [[0] * norb], [], [])
    rng = np.random.default_rng(0)
    H, V = _random_real_integrals(rng, norb, symmetric_H)
    E = 0.37

    builder = CISigmaBuilder(lists, E, H, V, 0, algorithm)

    basis = rng.normal(size=lists.ndet)

    sigma_fused = np.zeros(lists.ndet)
    builder.Hamiltonian(basis, sigma_fused)

    sparse_ham = sop.sparse_operator_hamiltonian(E, H, V)
    dets = lists.make_determinants()
    sparse_state = sop.SparseState({det: coeff for det, coeff in zip(dets, basis)})
    sparse_sigma = sop.apply_op(sparse_ham, sparse_state)
    sigma_coeffs = [sparse_sigma[det] for det in dets]
    assert sigma_coeffs == approx(sigma_fused)


@pytest.mark.parametrize("symmetric_H", [True, False])
def test_complex_sigma_build_against_sparse_ops(symmetric_H):
    norb = 12
    lists = CIStrings(4, 0, 0, [[0] * norb], [], [])
    rng = np.random.default_rng(0)
    H, V = _random_complex_integrals(rng, norb, symmetric_H)
    E = 0.37

    builder = RelCISigmaBuilder(lists, E, H, V, 0, "hz")

    basis = rng.normal(size=lists.ndet) + 1j * rng.normal(size=lists.ndet)

    sigma_fused = np.zeros(lists.ndet, dtype=complex)
    builder.Hamiltonian(basis, sigma_fused)

    sparse_ham = sop.sparse_operator_hamiltonian(E, H, V)
    dets = lists.make_determinants()
    sparse_state = sop.SparseState({det: coeff for det, coeff in zip(dets, basis)})
    sparse_sigma = sop.apply_op(sparse_ham, sparse_state)
    sigma_coeffs = [sparse_sigma[det] for det in dets]
    assert sigma_coeffs == approx(sigma_fused)


@pytest.mark.parametrize("algorithm", ["kh", "hz"])
@pytest.mark.parametrize("symmetric_H", [True, False])
def test_sigma_one_two_electron_sum_to_hamiltonian(algorithm, symmetric_H):
    """sigma_one_electron(basis) + sigma_two_electron(basis) == Hamiltonian(basis),
    including a non-symmetric H (the case our biorthogonalization generator needs)."""
    norb = 6
    lists = CIStrings(2, 2, 0, [[0] * norb], [], [])
    rng = np.random.default_rng(0)
    H, V = _random_real_integrals(rng, norb, symmetric_H)
    E = 0.37

    builder = CISigmaBuilder(lists, E, H, V, 0, algorithm)

    basis = rng.normal(size=lists.ndet)

    sigma_fused = np.zeros(lists.ndet)
    builder.Hamiltonian(basis, sigma_fused)

    sigma_1e = np.zeros(lists.ndet)
    builder.sigma_one_electron(basis, sigma_1e)
    sigma_2e = np.zeros(lists.ndet)
    builder.sigma_two_electron(basis, sigma_2e)

    np.testing.assert_allclose(sigma_1e + sigma_2e, sigma_fused, rtol=1e-12, atol=1e-12)


def test_sigma_one_electron_matches_hamiltonian_with_zero_V():
    """With V=0, sigma_one_electron must equal the fused Hamiltonian exactly,
    for a non-symmetric H -- the exact usage pattern of the biorthogonalized
    CI-vector transform (a one-body orbital-rotation generator, not a real
    Hamiltonian)."""
    norb = 5
    lists = CIStrings(2, 3, 0, [[0] * norb], [], [])
    rng = np.random.default_rng(1)
    H = rng.normal(size=(norb, norb))  # deliberately not symmetrized
    V = np.zeros((norb, norb, norb, norb))

    builder = CISigmaBuilder(lists, 0.0, H, V, 0)
    basis = rng.normal(size=lists.ndet)

    sigma_fused = np.zeros(lists.ndet)
    builder.Hamiltonian(basis, sigma_fused)
    sigma_1e = np.zeros(lists.ndet)
    builder.sigma_one_electron(basis, sigma_1e)

    np.testing.assert_allclose(sigma_1e, sigma_fused, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("algorithm", ["kh", "hz"])
def test_set_hamiltonian_matches_fresh_builder(algorithm):
    """Swapping in a new (same-norb) Hamiltonian via set_Hamiltonian must give
    identical results to constructing a fresh builder with that Hamiltonian."""
    norb = 6
    lists = CIStrings(2, 2, 0, [[0] * norb], [], [])
    rng = np.random.default_rng(2)
    H_a, V_a = _random_real_integrals(rng, norb, symmetric_H=True)
    H_b, V_b = _random_real_integrals(rng, norb, symmetric_H=False)

    reused_builder = CISigmaBuilder(lists, 0.1, H_a, V_a, 0, algorithm)
    reused_builder.set_Hamiltonian(0.2, H_b, V_b)

    fresh_builder = CISigmaBuilder(lists, 0.2, H_b, V_b, 0, algorithm)

    basis = rng.normal(size=lists.ndet)
    sigma_reused = np.zeros(lists.ndet)
    reused_builder.Hamiltonian(basis, sigma_reused)
    sigma_fresh = np.zeros(lists.ndet)
    fresh_builder.Hamiltonian(basis, sigma_fresh)

    np.testing.assert_allclose(sigma_reused, sigma_fresh, rtol=1e-12, atol=1e-12)


def test_rel_sigma_one_two_electron_sum_to_hamiltonian():
    norb = 5
    lists = CIStrings(3, 0, 0, [[0] * norb], [], [])
    rng = np.random.default_rng(3)
    H, V = _random_complex_integrals(rng, norb, symmetric_H=True)
    E = -0.11

    builder = RelCISigmaBuilder(lists, E, H, V, 0, "hz")

    basis = rng.normal(size=lists.ndet) + 1j * rng.normal(size=lists.ndet)

    sigma_fused = np.zeros(lists.ndet, dtype=complex)
    builder.Hamiltonian(basis, sigma_fused)

    sigma_1e = np.zeros(lists.ndet, dtype=complex)
    builder.sigma_one_electron(basis, sigma_1e)
    sigma_2e = np.zeros(lists.ndet, dtype=complex)
    builder.sigma_two_electron(basis, sigma_2e)

    np.testing.assert_allclose(sigma_1e + sigma_2e, sigma_fused, rtol=1e-12, atol=1e-12)

    symmetric_lists = CIStrings(3, 0, 0, [[0, 0, 0, 0, 1]], [], [])
    with pytest.raises(RuntimeError, match="requires C1 strings"):
        RelCISigmaBuilder(symmetric_lists, E, H, V, 0, "hz")


def test_rel_sigma_one_electron_matches_hamiltonian_with_zero_V():
    norb = 5
    lists = CIStrings(3, 0, 0, [[0] * norb], [], [])
    rng = np.random.default_rng(4)
    H = rng.normal(size=(norb, norb)) + 1j * rng.normal(
        size=(norb, norb)
    )  # non-Hermitian
    V = np.zeros((norb, norb, norb, norb), dtype=complex)

    builder = RelCISigmaBuilder(lists, 0.0, H, V, 0, "hz")
    basis = rng.normal(size=lists.ndet) + 1j * rng.normal(size=lists.ndet)

    sigma_fused = np.zeros(lists.ndet, dtype=complex)
    builder.Hamiltonian(basis, sigma_fused)
    sigma_1e = np.zeros(lists.ndet, dtype=complex)
    builder.sigma_one_electron(basis, sigma_1e)

    np.testing.assert_allclose(sigma_1e, sigma_fused, rtol=1e-12, atol=1e-12)


def test_rel_set_hamiltonian_matches_fresh_builder():
    norb = 5
    lists = CIStrings(3, 0, 0, [[0] * norb], [], [])
    rng = np.random.default_rng(5)
    H_a, V_a = _random_complex_integrals(rng, norb, symmetric_H=True)
    H_b, V_b = _random_complex_integrals(rng, norb, symmetric_H=True)

    reused_builder = RelCISigmaBuilder(lists, 0.1, H_a, V_a, 0, "hz")
    reused_builder.set_Hamiltonian(0.2, H_b, V_b)

    fresh_builder = RelCISigmaBuilder(lists, 0.2, H_b, V_b, 0, "hz")

    basis = rng.normal(size=lists.ndet) + 1j * rng.normal(size=lists.ndet)
    sigma_reused = np.zeros(lists.ndet, dtype=complex)
    reused_builder.Hamiltonian(basis, sigma_reused)
    sigma_fresh = np.zeros(lists.ndet, dtype=complex)
    fresh_builder.Hamiltonian(basis, sigma_fresh)

    np.testing.assert_allclose(sigma_reused, sigma_fresh, rtol=1e-12, atol=1e-12)


def test_kh_set_hamiltonian_requires_h_and_v_together():
    """Knowles-Handy's h_kh mixes H and V, and neither is cached between calls, so
    set_Hamiltonian must reject H-only or V-only updates and accept H-and-V-together."""
    norb = 6
    lists = CIStrings(2, 2, 0, [[0] * norb], [], [])
    rng = np.random.default_rng(6)
    H_a, V_a = _random_real_integrals(rng, norb, symmetric_H=True)
    H_b, V_b = _random_real_integrals(rng, norb, symmetric_H=False)

    builder = CISigmaBuilder(lists, 0.1, H_a, V_a, 0, "kh")

    with pytest.raises(RuntimeError, match="given together"):
        builder.set_Hamiltonian(H=H_b)
    with pytest.raises(RuntimeError, match="given together"):
        builder.set_Hamiltonian(V=V_b)

    builder.set_Hamiltonian(H=H_b, V=V_b)
    fresh_builder = CISigmaBuilder(lists, 0.1, H_b, V_b, 0, "kh")

    basis = rng.normal(size=lists.ndet)
    sigma_reused = np.zeros(lists.ndet)
    builder.Hamiltonian(basis, sigma_reused)
    sigma_fresh = np.zeros(lists.ndet)
    fresh_builder.Hamiltonian(basis, sigma_fresh)

    np.testing.assert_allclose(sigma_reused, sigma_fresh, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("algorithm", ["kh", "hz"])
def test_gas_sigma_more_than_six_spaces(algorithm):
    gas = [[0, 1], [], [0], [2], [1, 3], [2], [0, 3], [1]]
    lower, upper = [0] * 7 + [1], [4, 0, 2, 2, 4, 2, 1, 1]
    lists = CIStrings(2, 2, 3, gas, lower, upper)
    norb = sum(map(len, gas))
    rng = np.random.default_rng(13)
    H, V = _random_real_integrals(rng, norb, symmetric_H=True)
    energy = 0.37
    builder = CISigmaBuilder(lists, energy, H, V, 0, algorithm)
    basis = rng.normal(size=lists.ndet)
    sigma = np.empty_like(basis)
    builder.Hamiltonian(basis, sigma)

    rules = SlaterRules(norb, energy, H, V)
    expected = make_hamiltonian_matrix(lists.make_determinants(), rules) @ basis
    np.testing.assert_allclose(sigma, expected, atol=1e-11, rtol=1e-12)

    # Reuse the connections and the selected orbital rows with new integral values.
    builder.set_Hamiltonian(energy, 2 * H, 2 * V)
    builder.Hamiltonian(basis, sigma)
    np.testing.assert_allclose(
        sigma, 2 * expected - energy * basis, atol=1e-11, rtol=1e-12
    )


@pytest.mark.parametrize("na, nb", [(1, 6), (6, 1)])
def test_hz_splits_spectator_strings(na, nb):
    """One MiB cannot hold all 5005 spectators for a single hole string."""
    norb = 15
    lists = CIStrings(na, nb, 0, [[0] * norb], [], [])
    builder = CISigmaBuilder(lists, 0.0, np.eye(norb), np.zeros((norb,) * 4), 0, "hz")
    builder.set_memory(1)
    basis = np.random.default_rng(12).normal(size=lists.ndet)
    sigma = np.zeros_like(basis)
    builder.sigma_one_electron(basis, sigma)
    np.testing.assert_allclose(sigma, (na + nb) * basis, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("algorithm", ["hz", "kh", "spinor"])
def test_parallel_sigma_matches_serial(monkeypatch, algorithm):
    """Exercise parallel gather and scatter with a partial final block."""
    rng = np.random.default_rng(42)
    if algorithm == "spinor":
        norb = 17
        lists = CIStrings(9, 0, 0, [[0] * norb], [], [])
        H, V = _random_complex_integrals(rng, norb, symmetric_H=True)
        builder = RelCISigmaBuilder(lists, 0.37, H, V, 0, "hz")
        builder.set_memory(70)
        basis = rng.normal(size=lists.ndet) + 1j * rng.normal(size=lists.ndet)
    else:
        norb = 10
        lists = CIStrings(5, 5, 0, [[0] * norb], [], [])
        H, V = _random_real_integrals(rng, norb, symmetric_H=True)
        builder = CISigmaBuilder(lists, 0.37, H, V, 0, algorithm)
        builder.set_memory(28)
        basis = rng.normal(size=lists.ndet)

    basis /= np.linalg.norm(basis)
    serial = np.empty_like(basis)
    parallel = np.empty_like(basis)
    monkeypatch.setenv("FORTE_NUM_THREADS_OVERRIDE", "1")
    builder.Hamiltonian(basis, serial)
    monkeypatch.setenv("FORTE_NUM_THREADS_OVERRIDE", "4")
    builder.Hamiltonian(basis, parallel)
    np.testing.assert_allclose(parallel, serial, atol=1e-12, rtol=1e-12)
