import numpy as np
import pytest

from forte2 import CI, CISolver, RHF, State, System
from forte2.dsrg import DSRG_MRPT2, DSRG_MRPT3
from forte2.dsrg.dsrg_common import ZeroTensor, einsum
from forte2.dsrg.utils import degno_active_sf
from forte2.helpers.comparisons import approx


@pytest.fixture
def lih_ci():
    system = System(
        xyz="Li 0 0 0\nH 0 0 1.6",
        basis_set="sto-3g",
        auxiliary_basis_set="def2-universal-jkfit",
    )
    solver = CISolver(
        State(nel=4, multiplicity=1, ms=0),
        core_orbitals=1,
        active_orbitals=3,
        nroots=2,
        weights=[[0.7, 0.3]],
    )
    ci = CI(solver)(RHF(charge=0)(system))
    return ci.run()


@pytest.mark.parametrize("mode", ["full", "1-qdsrg", "2-qdsrg"])
@pytest.mark.parametrize("method", [DSRG_MRPT2, DSRG_MRPT3])
def test_zero_flow_recovers_ci_hamiltonian(lih_ci, method, mode):
    # Relaxation replaces the solver's integrals with the effective Hamiltonian.
    solver = lih_ci.ci_solver
    ints = solver.sub_solvers[0].ints
    scalar, h1, h2 = ints.E, ints.H.copy(), ints.V.copy()
    roots = solver.evals_flat.copy()
    dsrg = method(flow_param=0.0, cumulant_approximation=mode, relax_reference="once")(
        lih_ci
    ).run()
    for actual, expected in (
        (dsrg.hbar0, scalar),
        (dsrg.hbar1_canon, h1),
        (dsrg.hbar2_canon, h2),
        (dsrg.relax_eigvals, roots),
    ):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("mode", ["1-qdsrg", "2-qdsrg"])
@pytest.mark.parametrize("method", [DSRG_MRPT2, DSRG_MRPT3])
def test_projected_cumulants(lih_ci, method, mode, monkeypatch):
    ci = lih_ci
    solver = ci.ci_solver
    g1 = solver.make_average_rdm(1)
    # Two active electrons in singlet states: all same-spin pair occupations
    # vanish. Read opposite-spin occupations independently from the CI solver.
    ab = sum(
        w * solver.make_rdm(root, order=2, spin_type="sd")[1]
        for root, w in enumerate(solver.weights_flat)
    )
    n = len(g1)
    g1_so = np.kron(g1 / 2, np.eye(2))
    expected_l2 = np.zeros((n,) * 4)
    for i, j in np.ndindex(g1_so.shape):
        p, spin_i = divmod(i, 2)
        q, spin_j = divmod(j, 2)
        occupation = 0.0
        if spin_i != spin_j:
            occupation = ab[p, q, p, q] if spin_i == 0 else ab[q, p, q, p]
        pair = occupation - g1_so[i, i] * g1_so[j, j] + g1_so[i, j] * g1_so[j, i]
        expected_l2[p, q, p, q] += pair
        if spin_i == spin_j:
            expected_l2[p, q, q, p] -= pair
    assert np.max(np.abs(expected_l2)) > 1e-4
    assert np.max(np.abs(g1 - np.diag(g1.diagonal()))) > 1e-4
    if mode == "1-qdsrg":
        g1 = np.diag(g1.diagonal())
        expected_l2.fill(0)
    expected_g2 = (
        expected_l2
        + np.einsum("pr,qs->pqrs", g1, g1)
        - 0.5 * np.einsum("ps,qr->pqrs", g1, g1)
    )
    ints = solver.sub_solvers[0].ints
    expected_energy = ints.E + np.sum(ints.H * g1) + 0.5 * np.sum(ints.V * expected_g2)

    make_rdm = solver.make_average_rdm

    def low_order_rdm(order):
        assert order <= (1 if mode == "1-qdsrg" else 2)
        return make_rdm(order)

    monkeypatch.setattr(solver, "make_average_rdm", low_order_rdm)
    dsrg = method(cumulant_approximation=mode, relax_reference="once")(ci).run()
    U = dsrg.Uactv
    expected_g1 = U.T @ g1 @ U
    assert dsrg.cumulants["gamma1"] == approx(expected_g1)
    assert dsrg.cumulants["eta1"] == approx(2 * np.eye(n) - expected_g1)
    if mode == "1-qdsrg":
        assert isinstance(dsrg.cumulants["lambda2"], ZeroTensor)
    else:
        assert dsrg.cumulants["lambda2"] == approx(
            np.einsum("ip,jq,ijkl,kr,ls->pqrs", U, U, expected_l2, U, U)
        )
    assert isinstance(dsrg.cumulants["lambda3"], ZeroTensor)
    assert dsrg.ints["E"] == approx(expected_energy)
    assert np.isfinite(dsrg.E_dsrg)
    assert np.isfinite(dsrg.E_relaxed_ref)
