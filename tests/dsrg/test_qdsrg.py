import numpy as np
import pytest

from forte2 import AVAS, CI, CISolver, MCOptimizer, RHF, State, System
from forte2.dsrg import DSRG_MRPT2, DSRG_MRPT3
from forte2.dsrg.dsrg_common import ZeroTensor
from forte2.helpers.comparisons import approx
from forte2.symmetry.sym_utils import get_irrep_index


MOLECULES = [
    pytest.param(
        """
        H 0.0 0.0 0.0
        F 0.0 0.0 1.0
        """,
        "cc-pVTZ",
        id="HF",
    ),
    # Unequal O-H lengths leave only the molecular mirror plane.
    pytest.param(
        """
        O  0.00  0.0  0.00
        H  0.00  0.0  0.96
        H  1.02  0.0 -0.26
        """,
        "cc-pVDZ",
        id="distorted-H2O",
    ),
]


@pytest.mark.parametrize("xyz, basis_set", MOLECULES)
@pytest.mark.parametrize("method", [DSRG_MRPT2, DSRG_MRPT3])
@pytest.mark.parametrize("mode", ["full", "1-qdsrg", "2-qdsrg", "2p-qdsrg"])
def test_qdsrg_zero_flow(xyz, basis_set, method, mode):
    """At zero flow, recover the bare CAS(6,6) Hamiltonian and both singlet energies."""
    system = System(
        xyz=xyz,
        basis_set=basis_set,
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        symmetry=False,
    )
    rhf = RHF(charge=0)
    rhf(system)
    rhf.run()

    singlet = State(nel=10, multiplicity=1, ms=0)
    ci_solver = CISolver(
        states=singlet,
        core_orbitals=2,
        active_orbitals=6,
        nroots=2,
        weights=[[0.7, 0.3]],
    )
    ci = CI(ci_solver)
    ci(rhf)
    ci.run()

    # Save the CI integrals and roots before relaxation replaces them.
    ints = ci_solver.sub_solvers[0].ints
    scalar = ints.E
    h1 = ints.H.copy()
    h2 = ints.V.copy()
    roots = ci_solver.evals_flat.copy()

    dsrg = method(
        flow_param=0.0, 
        cumulant_approximation=mode, 
        relax_reference="once"
    )
    dsrg(ci)
    dsrg.run()

    np.testing.assert_allclose(dsrg.hbar.hbar0, scalar, rtol=0, atol=1e-12)
    np.testing.assert_allclose(dsrg.hbar.hbar1, h1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(dsrg.hbar.hbar2, h2, rtol=0, atol=1e-12)
    np.testing.assert_allclose(dsrg.relax_eigvals, roots, rtol=0, atol=1e-12)


@pytest.mark.parametrize("xyz, basis_set", MOLECULES)
@pytest.mark.parametrize("method", [DSRG_MRPT2, DSRG_MRPT3])
def test_1qdsrg_densities(xyz, basis_set, method):
    """The diagonal one-body density determines the 1-QDSRG reference energy."""
    system = System(
        xyz=xyz,
        basis_set=basis_set,
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        symmetry=False,
    )
    rhf = RHF(charge=0)
    rhf(system)
    rhf.run()

    singlet = State(nel=10, multiplicity=1, ms=0)
    ci_solver = CISolver(
        states=singlet,
        core_orbitals=2,
        active_orbitals=6,
        nroots=2,
        weights=[[0.7, 0.3]],
    )
    ci = CI(ci_solver)
    ci(rhf)
    ci.run()

    dsrg = method(cumulant_approximation="1-qdsrg")
    dsrg(ci)
    dsrg.run()

    ci_g1 = ci.make_average_rdm(1)
    g1 = np.diag(ci_g1.diagonal())
    U = dsrg.Uactv
    assert dsrg.cumulants["gamma1"] == approx(U.T @ g1 @ U)
    assert isinstance(dsrg.cumulants["lambda2"], ZeroTensor)
    assert isinstance(dsrg.cumulants["lambda3"], ZeroTensor)

    g2 = np.einsum("pr,qs->pqrs", g1, g1) - 0.5 * np.einsum("ps,qr->pqrs", g1, g1)
    ints = ci_solver.sub_solvers[0].ints
    expected_energy = ints.E + np.sum(ints.H * g1) + 0.5 * np.sum(ints.V * g2)
    assert dsrg.ints["E"] == approx(expected_energy)


@pytest.mark.parametrize("xyz, basis_set", MOLECULES)
@pytest.mark.parametrize("method", [DSRG_MRPT2, DSRG_MRPT3])
def test_2qdsrg_densities(xyz, basis_set, method):
    """Spin-resolved CI pair occupations determine the 2-QDSRG cumulant and energy."""
    system = System(
        xyz=xyz,
        basis_set=basis_set,
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        symmetry=False,
    )
    rhf = RHF(charge=0)
    rhf(system)
    rhf.run()

    singlet = State(nel=10, multiplicity=1, ms=0)
    ci_solver = CISolver(
        states=singlet,
        core_orbitals=2,
        active_orbitals=6,
        nroots=2,
        weights=[[0.7, 0.3]],
    )
    ci = CI(ci_solver)
    ci(rhf)
    ci.run()

    dsrg = method(cumulant_approximation="2-qdsrg")
    dsrg(ci)
    dsrg.run()

    g1 = ci.make_average_rdm(1)
    # Each spin has half the spatial 1-RDM in these singlets.
    spin_g1 = g1 / 2
    direct = np.outer(spin_g1.diagonal(), spin_g1.diagonal())
    same_spin = 2 * (spin_g1 * spin_g1.T - direct)
    opposite_spin = -2 * direct

    p, q = np.indices(g1.shape)
    i, j = np.tril_indices(len(g1), k=-1)
    for root, weight in enumerate(ci_solver.weights_flat):
        aa, ab, bb = ci_solver.make_rdm(root, order=2, spin_type="sd")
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

    g2 = (
        l2
        + np.einsum("pr,qs->pqrs", g1, g1)
        - 0.5 * np.einsum("ps,qr->pqrs", g1, g1)
    )
    ints = ci_solver.sub_solvers[0].ints
    expected_energy = ints.E + np.sum(ints.H * g1) + 0.5 * np.sum(ints.V * g2)
    assert dsrg.ints["E"] == approx(expected_energy)


@pytest.mark.parametrize("xyz, basis_set", MOLECULES)
@pytest.mark.parametrize("method", [DSRG_MRPT2, DSRG_MRPT3])
def test_2p_qdsrg_densities(xyz, basis_set, method):
    """The 2′-QDSRG cumulants reconstruct the full state-averaged CI 2-RDM."""
    system = System(
        xyz=xyz,
        basis_set=basis_set,
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        symmetry=False,
    )
    rhf = RHF(charge=0)
    rhf(system)
    rhf.run()

    singlet = State(nel=10, multiplicity=1, ms=0)
    ci_solver = CISolver(
        states=singlet,
        core_orbitals=2,
        active_orbitals=6,
        nroots=2,
        weights=[[0.7, 0.3]],
    )
    ci = CI(ci_solver)
    ci(rhf)
    ci.run()

    dsrg = method(cumulant_approximation="2p-qdsrg")
    dsrg(ci)
    dsrg.run()

    g1 = dsrg.cumulants["gamma1"]
    product = np.einsum("pr,qs->pqrs", g1, g1)
    g2 = dsrg.cumulants["lambda2"] + product - 0.5 * product.swapaxes(2, 3)

    U = dsrg.Uactv
    ci_g2 = ci.make_average_rdm(2)
    expected_g2 = np.einsum(
        "ip,jq,ijkl,kr,ls->pqrs", U, U, ci_g2, U, U, optimize=True
    )
    assert g2 == approx(expected_g2)


@pytest.mark.parametrize("xyz, basis_set", MOLECULES)
def test_2p_qdsrg_mrpt2_excitation_energy(xyz, basis_set):
    """2′-QDSRG and full MRPT2 give the same excitation energy after one relaxation."""
    system = System(
        xyz=xyz,
        basis_set=basis_set,
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        symmetry=False,
    )
    rhf = RHF(charge=0)
    rhf(system)
    rhf.run()

    singlet = State(nel=10, multiplicity=1, ms=0)

    # Relaxation replaces the CI integrals, so start each mode from a fresh CI solver.
    gaps = {}
    for mode in ("2p-qdsrg", "full"):
        ci_solver = CISolver(
            states=singlet,
            core_orbitals=2,
            active_orbitals=6,
            nroots=2,
            weights=[[0.7, 0.3]],
        )
        ci = CI(ci_solver)
        ci(rhf)
        ci.run()

        pt2 = DSRG_MRPT2(cumulant_approximation=mode, relax_reference="once")
        pt2(ci)
        pt2.run()
        ground, excited = pt2.relax_eigvals
        gaps[mode] = excited - ground

    assert gaps["2p-qdsrg"] == approx(gaps["full"])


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
        rhf = RHF(charge=0)
        rhf(system)
        rhf.run()

        avas = AVAS(subspace=["N(2s)", "N(2p)"], cas=(10, 8))
        avas(rhf)
        avas.run()

        state = State(
            nel=14,
            multiplicity=multiplicity,
            ms=(multiplicity - 1) / 2,
            symmetry=get_irrep_index(system.point_group, irrep),
            symmetry_label=irrep,
        )
        ci_solver = CISolver(states=state, nroots=1)
        mc = MCOptimizer(ci_solver, maxiter=100)
        mc(avas)
        mc.run()

        pt = DSRG_MRPT2(
            flow_param=1.0, cumulant_approximation="2p-qdsrg", relax_reference=False
        )
        pt(mc)
        pt.run()
        np.testing.assert_allclose(pt.E_dsrg, expected_energy, rtol=0, atol=1e-8)
