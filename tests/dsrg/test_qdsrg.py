import numpy as np
import pytest

from forte2 import AVAS, CI, CISolver, MCOptimizer, RHF, State, System
from forte2.dsrg import DSRG_MRPT2, DSRG_MRPT3
from forte2.dsrg.dsrg_common import ZeroTensor
from forte2.helpers.comparisons import approx
from forte2.symmetry.sym_utils import get_irrep_index


def _singlet_ci(system):
    """Two singlet roots of CAS(6,6) with 70:30 state averaging."""
    rhf = RHF(charge=0)(system)
    ci_solver = CISolver(
        states=State(nel=10, multiplicity=1, ms=0),
        core_orbitals=2,
        active_orbitals=6,
        nroots=2,
        weights=[[0.7, 0.3]],
    )
    ci = CI(ci_solver)(rhf)
    ci.run()
    return ci


def _hf_reference():
    xyz = """
    H 0.0 0.0 0.0
    F 0.0 0.0 1.0
    """
    system = System(
        xyz=xyz,
        basis_set="cc-pVTZ",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        symmetry=False,
    )
    return _singlet_ci(system)


def _h2o_reference():
    """Unequal O-H lengths leave only the molecular mirror plane (Cs)."""
    xyz = """
    O  0.00  0.0  0.00
    H  0.00  0.0  0.96
    H  1.02  0.0 -0.26
    """
    system = System(
        xyz=xyz,
        basis_set="cc-pVDZ",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        symmetry=False,
    )
    return _singlet_ci(system)


def _check_zero_flow(ci, dsrg):
    """Verify that zero flow recovers the bare CI Hamiltonian and its root energies."""
    # Save the CI integrals and roots before relaxation replaces them.
    solver = ci.ci_solver
    ints = solver.sub_solvers[0].ints
    scalar = ints.E
    h1 = ints.H.copy()
    h2 = ints.V.copy()
    roots = solver.evals_flat.copy()

    dsrg.run()

    np.testing.assert_allclose(dsrg.hbar0, scalar, rtol=0, atol=1e-12)
    np.testing.assert_allclose(dsrg.hbar1_canon, h1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(dsrg.hbar2_canon, h2, rtol=0, atol=1e-12)
    np.testing.assert_allclose(dsrg.relax_eigvals, roots, rtol=0, atol=1e-12)


def _reference_energy(ci, g1, l2):
    ints = ci.ci_solver.sub_solvers[0].ints
    g2 = (
        l2
        + np.einsum("pr,qs->pqrs", g1, g1)
        - 0.5 * np.einsum("ps,qr->pqrs", g1, g1)
    )
    return ints.E + np.sum(ints.H * g1) + 0.5 * np.sum(ints.V * g2)


def _check_1qdsrg(ci, dsrg):
    """Check that 1-QDSRG uses only the diagonal CI 1-RDM to form the reference energy."""
    g1 = np.diag(ci.make_average_rdm(1).diagonal())
    l2 = np.zeros((len(g1),) * 4)
    U = dsrg.Uactv

    assert dsrg.cumulants["gamma1"] == approx(U.T @ g1 @ U)
    assert isinstance(dsrg.cumulants["lambda2"], ZeroTensor)
    assert isinstance(dsrg.cumulants["lambda3"], ZeroTensor)
    assert dsrg.ints["E"] == approx(_reference_energy(ci, g1, l2))


def _check_2qdsrg(ci, dsrg):
    """Check the 2-QDSRG pair cumulant and reference energy using spin-resolved CI occupations."""
    solver = ci.ci_solver
    g1 = solver.make_average_rdm(1)
    # Each spin has half the spatial 1-RDM in these singlets.
    spin_g1 = g1 / 2
    direct = np.outer(spin_g1.diagonal(), spin_g1.diagonal())
    same_spin = 2 * (spin_g1 * spin_g1.T - direct)
    opposite_spin = -2 * direct

    p, q = np.indices(g1.shape)
    i, j = np.tril_indices(len(g1), k=-1)
    for root, weight in enumerate(solver.weights_flat):
        aa, ab, bb = solver.make_rdm(root, order=2, spin_type="sd")
        # CI packs same-spin RDMs by orbital pairs i > j.
        pair_occupations = weight * (aa.diagonal() + bb.diagonal())
        same_spin[i, j] += pair_occupations
        same_spin[j, i] += pair_occupations
        opposite_spin += weight * (ab[p, q, p, q] + ab[q, p, q, p])

    l2 = np.zeros((len(g1),) * 4)
    l2[p, q, p, q] = same_spin + opposite_spin
    l2[p, q, q, p] -= same_spin
    U = dsrg.Uactv
    expected_l2 = np.einsum("ip,jq,ijkl,kr,ls->pqrs", U, U, l2, U, U)

    assert dsrg.cumulants["gamma1"] == approx(U.T @ g1 @ U)
    assert dsrg.cumulants["lambda2"] == approx(expected_l2)
    assert isinstance(dsrg.cumulants["lambda3"], ZeroTensor)
    assert dsrg.ints["E"] == approx(_reference_energy(ci, g1, l2))


def _check_2pqdsrg(ci, dsrg):
    """Check the state-averaged CI 2-RDM and, at PT2, the two-root excitation energy."""
    from dataclasses import replace

    g1 = dsrg.cumulants["gamma1"]
    product = np.einsum("pr,qs->pqrs", g1, g1)
    g2 = dsrg.cumulants["lambda2"] + product - 0.5 * product.swapaxes(2, 3)

    U = dsrg.Uactv
    expected_g2 = np.einsum(
        "ip,jq,ijkl,kr,ls->pqrs", U, U, ci.make_average_rdm(2), U, U, optimize=True
    )
    assert g2 == approx(expected_g2)

    if isinstance(dsrg, DSRG_MRPT2):
        gaps = {}
        for mode in ("2p-qdsrg", "full"):
            # Relaxation replaces the CI integrals, so give each run its own solver.
            reference = CI(replace(ci.ci_solver))(ci.parent_method)
            pt2 = replace(dsrg, cumulant_approximation=mode, relax_reference="once")
            ground, excited = pt2(reference).run().relax_eigvals
            gaps[mode] = excited - ground
        assert gaps["2p-qdsrg"] == approx(gaps["full"])


@pytest.mark.parametrize("method", [DSRG_MRPT2, DSRG_MRPT3])
@pytest.mark.parametrize("mode", ["full", "1-qdsrg", "2-qdsrg", "2p-qdsrg"])
def test_qdsrg_hf(method, mode):
    """Two singlet CAS(6,6) roots of HF/cc-pVTZ with weights 0.7 and 0.3.

    Check the finite-flow densities for each QDSRG truncation.
    At zero flow, all cumulant modes must recover the bare CI Hamiltonian
    and both root energies.
    """
    ci = _hf_reference()
    if mode == "1-qdsrg":
        _check_1qdsrg(ci, method(cumulant_approximation=mode)(ci).run())
    elif mode == "2-qdsrg":
        _check_2qdsrg(ci, method(cumulant_approximation=mode)(ci).run())
    elif mode == "2p-qdsrg":
        _check_2pqdsrg(ci, method(cumulant_approximation=mode)(ci).run())

    dsrg = method(
        flow_param=0.0, cumulant_approximation=mode, relax_reference="once"
    )(ci)
    _check_zero_flow(ci, dsrg)


@pytest.mark.parametrize("method", [DSRG_MRPT2, DSRG_MRPT3])
@pytest.mark.parametrize("mode", ["full", "1-qdsrg", "2-qdsrg", "2p-qdsrg"])
def test_qdsrg_h2o(method, mode):
    """Two singlet CAS(6,6) roots of distorted water in cc-pVDZ.

    Unequal O-H lengths give Cs symmetry, with symmetry detection turned off.
    Check the projected cumulants and reference energy at finite flow, then
    recover the bare CI Hamiltonian and both root energies at zero flow.
    """
    ci = _h2o_reference()
    if mode == "1-qdsrg":
        _check_1qdsrg(ci, method(cumulant_approximation=mode)(ci).run())
    elif mode == "2-qdsrg":
        _check_2qdsrg(ci, method(cumulant_approximation=mode)(ci).run())
    elif mode == "2p-qdsrg":
        _check_2pqdsrg(ci, method(cumulant_approximation=mode)(ci).run())

    dsrg = method(
        flow_param=0.0, cumulant_approximation=mode, relax_reference="once"
    )(ci)
    _check_zero_flow(ci, dsrg)


@pytest.mark.slow
def test_2p_qdsrg_mrpt2_n2():
    """Fixed-reference MRPT2 energies for the N₂ singlet Σg+ and triplet Σu+."""
    cases = (
        # equilibrium geometry in angstroms, multiplicity, D2h irrep, expected MRPT2 energy in hartree
        (1.0995, 1, "Ag", -109.431099913214),
        (1.2852, 3, "B1u", -109.219275142960),
    )
    for bond_length, multiplicity, irrep, expected_energy in cases:
        system = System(
            xyz=f"N 0 0 0\nN 0 0 {bond_length}",
            unit="angstrom",
            basis_set="cc-pVQZ",
            auxiliary_basis_set="cc-pVQZ-JKFIT",
            symmetry=True,
        )
        rhf = RHF(charge=0)(system)
        avas = AVAS(subspace=["N(2s)", "N(2p)"], cas=(10, 8))(rhf)
        state = State(
            nel=14,
            multiplicity=multiplicity,
            ms=(multiplicity - 1) / 2,
            symmetry=get_irrep_index(system.point_group, irrep),
            symmetry_label=irrep,
        )
        mc = MCOptimizer(CISolver(states=state, nroots=1), maxiter=100)(avas)
        pt = DSRG_MRPT2(
            flow_param=1.0, cumulant_approximation="2p-qdsrg", relax_reference=False
        )(mc).run()
        np.testing.assert_allclose(pt.E_dsrg, expected_energy, rtol=0, atol=1e-8)
