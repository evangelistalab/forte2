import itertools

import numpy as np
import pytest

from forte2 import (
    CI,
    CISolver,
    DavidsonLiuParams,
    GHF,
    MCOptimizer,
    MOSpace,
    RHF,
    RelCISolver,
    RelState,
    SpinorUpcaster,
    State,
    System,
    X2CParams,
    SelectedCIParams,
)
from forte2.sci import RelSelectedCISolver
from forte2.helpers.comparisons import approx
from forte2.lib import rdms, sparse_ops
from forte2.lib.det import SpinorDeterminant, RelSlaterRules, make_hamiltonian_matrix
from forte2.lib.ci_helpers import CIStrings, RelSelectedCIHelper
from forte2.lib.sparse_ops import SparseState

from rdm_debug_utils import make_so_1rdm_debug, make_so_2rdm_debug


def _h2_ghf_upcast():
    """Smallest 2c case: H2/STO-6G -> 4 spinors, 2 electrons (6 determinants)."""
    xyz = """
    H 0.0 0.0 0.0
    H 0.0 0.0 2.0
    """
    system = System(
        xyz=xyz, basis_set="sto-6g", auxiliary_basis_set="cc-pVTZ-JKFIT", unit="bohr"
    )
    scf = GHF(charge=0, e_tol=1e-12)(system)
    # a single shared upcaster instance so that RDM-basis-dependent comparisons
    # use identical spinor orbitals (apply_random_phase would otherwise differ)
    return SpinorUpcaster(apply_random_phase=True)(scf)


def test_rel_sci_h2():
    """Relativistic selected CI at tight thresholds == 2c-FCI energy of H2 (test_rel_ci_h2)."""
    conv = _h2_ghf_upcast()

    sci = CI(
        RelSelectedCISolver(
            nel=2,
            active_orbitals=4,
            do_test_rdms=True,
            sci_params=SelectedCIParams(
                selection_algorithm="hbci",
                var_threshold=1e-12,
                pt2_threshold=0.0,
            ),
        )
    )(conv)
    sci.run()

    assert sci.E_ci[0] == approx(-1.096071975854)
    # the full variational space is recovered, so there is no PT2 remainder
    assert abs(sci.ci_solver.E_pt2[0]) < 1e-10


def test_rel_sci_pinned_only_guess():
    """Relativistic selected CI must support an initial guess built purely from
    pinned_guess_dets (test_sci_pinned_only_guess's counterpart): _initial_guess previously
    left guess_hdiag/nguess_dets unbound when guess_dets was empty."""
    conv = _h2_ghf_upcast()

    sci = CI(
        RelSelectedCISolver(
            nel=2,
            active_orbitals=4,
            guess_dets=[],
            pinned_guess_dets=[SpinorDeterminant("1100")],
            sci_params=SelectedCIParams(
                selection_algorithm="hbci",
                var_threshold=1e-12,
                pt2_threshold=0.0,
            ),
        )
    )(conv)
    sci.run()

    assert sci.E_ci[0] == approx(-1.096071975854)


def test_rel_sci_guess_crosses_spinor_word_boundary():
    """Count both words when checking a guess against the active space and GAS limits."""
    from forte2.sci.rel_sci import _RelSelectedCISingleStateSolver

    det = SpinorDeterminant.zero()
    det.set(0, True)
    det.set(64, True)
    worker = _RelSelectedCISingleStateSolver(
        mo_space=MOSpace(nmo=65, active_orbitals=[list(range(64)), [64]]),
        state=RelState(nel=2, gas_min=[0, 1]),
        ci_vector_guess=[(0, {det: 1.0j})],
    )
    assert worker._initial_determinants(slater_rules=None) == [det]

    # Moving the second electron down one spinor empties the second GAS.
    wrong_gas = SpinorDeterminant.zero()
    wrong_gas.set(0, True)
    wrong_gas.set(63, True)
    worker.ci_vector_guess = [(0, {wrong_gas: 1.0j})]
    with pytest.raises(ValueError, match="violates the GAS occupation limits"):
        worker._initial_determinants(slater_rules=None)

    outside = SpinorDeterminant.zero()
    outside.set(0, True)
    outside.set(65, True)
    worker.ci_vector_guess = [(0, {outside: 1.0j})]
    with pytest.raises(ValueError, match="beyond the 65 active"):
        worker._initial_determinants(slater_rules=None)


def test_rel_sci_h2_exact():
    """Exact selected-CI diagonalization path for the 2c (complex) case."""
    conv = _h2_ghf_upcast()

    sci = CI(
        RelSelectedCISolver(
            nel=2,
            active_orbitals=4,
            sci_params=SelectedCIParams(
                selection_algorithm="hbci",
                var_threshold=1e-12,
                pt2_threshold=0.0,
                ci_algorithm="exact",
            ),
        )
    )(conv)
    sci.run()

    assert sci.E_ci[0] == approx(-1.096071975854)


def test_rel_sci_h2_rdms_match_rel_ci():
    """Complex spin-orbital 1-/2-RDMs match CI in the full space.

    RDMs are basis dependent, so full CI and selected CI are built on the *same*
    spinor orbitals (one shared upcaster) before comparing.
    """
    conv = _h2_ghf_upcast()

    ci = CI(RelCISolver(nel=2, active_orbitals=4))(conv)
    ci.run()

    sci = CI(
        RelSelectedCISolver(
            nel=2,
            active_orbitals=4,
            sci_params=SelectedCIParams(
                selection_algorithm="hbci",
                var_threshold=1e-12,
                pt2_threshold=0.0,
            ),
        )
    )(conv)
    sci.run()

    assert sci.E_ci[0] == approx(ci.E_ci[0])
    assert np.allclose(sci.make_average_rdm(1), ci.make_average_rdm(1), atol=1e-8)
    assert np.allclose(sci.make_average_rdm(2), ci.make_average_rdm(2), atol=1e-8)

    # the 2-cumulant, per-root and state-averaged
    assert np.allclose(
        sci.make_cumulant(0, order=2, spin_type="so"),
        ci.make_cumulant(0, order=2, spin_type="so"),
        atol=1e-8,
    )
    assert np.allclose(
        sci.make_average_cumulant(2), ci.make_average_cumulant(2), atol=1e-8
    )

    # Selected CI has no 3-RDM, so it offers no 3-cumulant either
    with pytest.raises(ValueError, match=r"order must be one of \(2,\)"):
        sci.make_cumulant(0, order=3, spin_type="so")


def test_rel_sci_hf_ghf():
    """Spin-orbit X2C 2c-FCI energy of HF (test_rel_ci_hf_ghf).

    This is the genuinely complex (spin-orbit) correctness check: the one- and
    two-electron integrals are complex Hermitian, not merely a real problem
    promoted to complex.
    """
    xyz = """
    H 0.0 0.0 0.0
    F 0.0 0.0 2.0
    """
    system = System(
        xyz=xyz,
        basis_set="cc-pvdz",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        unit="bohr",
        x2c=X2CParams(x2c_type="so"),
    )
    scf = GHF(charge=0)(system)

    sci = CI(
        RelSelectedCISolver(
            nel=10,
            core_orbitals=2,
            active_orbitals=12,
            do_test_rdms=True,
            sci_params=SelectedCIParams(
                selection_algorithm="hbci",
                var_threshold=1e-12,
                pt2_threshold=0.0,
            ),
        )
    )(scf)
    sci.run()

    assert sci.E_ci[0] == approx(-100.10065023157668)


@pytest.mark.parametrize("selection_algorithm", ["hbci", "hbci_ref"])
@pytest.mark.parametrize("pt2_every_cycle", [False, True])
def test_rel_sci_gas_core_hole(selection_algorithm, pt2_every_cycle):
    """Relativistic selected CI with at most one electron in the O 1s spinors reproduces the
    relativistic GASCI core-hole roots of water (test_rel_gasci_rhf_5)."""
    xyz = """
    O  0.000000000000  0.000000000000 -0.069592187400
    H  0.000000000000 -0.783151105291  0.552239257834
    H  0.000000000000  0.783151105291  0.552239257834
    """
    system = System(
        xyz=xyz, basis_set="cc-pvdz", auxiliary_basis_set="def2-universal-jkfit"
    )
    rhf = RHF(charge=0, e_tol=1e-12, d_tol=1e-8)(system)
    conv = SpinorUpcaster(apply_random_phase=True)(rhf)
    davidson_liu_params = DavidsonLiuParams(
        e_tol=1e-10, basis_per_root=10, ndets_per_guess=20, maxiter=200
    )

    gasci = CI(
        RelCISolver(
            active_orbitals=(2, 12),
            states=RelState(nel=10, gas_max=[1]),
            nroots=4,
            davidson_liu_params=davidson_liu_params,
        )
    )(conv)
    gasci.run()

    # every determinant with one electron in the 1s spinors
    guess_dets = CIStrings(10, 0, 0, [[0] * 2, [0] * 12], [1, 9], [1, 9])
    sci = CI(
        RelSelectedCISolver(
            active_orbitals=(2, 12),
            states=RelState(nel=10, gas_max=[1]),
            nroots=4,
            guess_dets=guess_dets.make_spinor_determinants(),
            davidson_liu_params=davidson_liu_params,
            sci_params=SelectedCIParams(
                selection_algorithm=selection_algorithm,
                var_threshold=1e-12,
                pt2_threshold=0.0,
                pt2_every_cycle=pt2_every_cycle,
                do_gas_restriction_pt2=True,
            ),
        )
    )(conv)
    sci.run()

    assert gasci.E_ci[3] == approx(-55.819535370117)
    for root in range(4):
        assert sci.E_ci[root] == approx(gasci.E_ci[root])
    # the triplet roots are degenerate, so only the singlet has a unique correction
    assert sci.ci_solver.E_gas_pt2[3] == pytest.approx(3.152095e-5, abs=1e-10)


def test_rel_sci_hf_ghf_transition_rdms():
    xyz = """
    H 0.0 0.0 0.0
    F 0.0 0.0 2.0
    """
    system = System(
        xyz=xyz,
        basis_set="cc-pvdz",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        unit="bohr",
        x2c=X2CParams(x2c_type="so"),
    )
    scf = GHF(charge=0)(system)

    nroots = 3
    sci = CI(
        RelSelectedCISolver(
            nel=10,
            nroots=nroots,
            core_orbitals=2,
            active_orbitals=12,
            sci_params=SelectedCIParams(
                selection_algorithm="hbci",
                var_threshold=1e-12,
                pt2_threshold=0.0,
            ),
        )
    )(scf)
    sci.run()

    # sub_solver holds the per-root vectors and the SparseState reference RDMs
    ref_solver = sci.ci_solver.sub_solvers[0]
    nel_active = 8  # 10 electrons - 2 core spinors

    for left in range(nroots):
        for right in range(nroots):
            g1 = sci.make_rdm(left, right, order=1, spin_type="so")
            g1_ref = make_so_1rdm_debug(ref_solver, left, right)
            assert np.allclose(g1, g1_ref, atol=1e-10)
            # Hermiticity of the (transition) 1-RDM: gamma(l,r) = gamma(r,l)^dagger
            assert np.allclose(
                g1,
                sci.make_rdm(right, left, order=1, spin_type="so").conj().T,
                atol=1e-10,
            )
            # Tr[gamma1(l,r)] = <l|N|r> = nel_active * delta_lr
            assert np.trace(g1) == approx(nel_active if left == right else 0.0)

    # 2-RDM: check a diagonal root and an off-diagonal transition pair against the
    # reference, plus the transition-RDM Hermiticity convention.
    for left, right in [(0, 0), (0, 1)]:
        g2 = sci.make_rdm(left, right, order=2, spin_type="so")
        g2_ref = make_so_2rdm_debug(ref_solver, left, right)
        assert np.allclose(g2, g2_ref, atol=1e-10)
        # gamma2(l,r)[p,q,r,s] = <l|a+_p a+_q a_s a_r|r> => gamma2(l,r) = conj(gamma2(r,l)^T_(2,3,0,1))
        g2_swapped = (
            sci.make_rdm(right, left, order=2, spin_type="so")
            .conj()
            .transpose(2, 3, 0, 1)
        )
        assert np.allclose(g2, g2_swapped, atol=1e-10)


def test_rel_sci_natural_noncontiguous_mo_space():
    """
    Relativistic selected CI final_orbitals='natural' reproduces the energy and
    natural occupation number spectrum after a non-trivial
    contig/orig permutation
    """
    xyz = """
    Li 0.0 0.0 0.0
    H  0.0 0.0 3.0
    """
    system = System(
        xyz=xyz,
        basis_set="sto-3g",
        auxiliary_basis_set="def2-universal-JKFIT",
        unit="bohr",
    )
    scf = GHF(charge=0, e_tol=1e-12)(system)
    mo_space = MOSpace(
        nmo=system.nmo * 2,
        core_orbitals=[0, 1],
        active_orbitals=[2, 3, 4, 5],
        frozen_virtual_orbitals=[6, 7],
    )
    sci_params = SelectedCIParams(
        selection_algorithm="hbci",
        var_threshold=1e-12,
        pt2_threshold=0.0,
    )

    sci_original = CI(
        RelSelectedCISolver(nel=4, mo_space_override=mo_space, sci_params=sci_params)
    )(scf)
    sci_original.run()
    sci_natural = CI(
        RelSelectedCISolver(nel=4, mo_space_override=mo_space, sci_params=sci_params),
        final_orbitals="natural",
    )(scf)
    sci_natural.run()

    assert sci_natural.E_ci[0] == approx(sci_original.E_ci[0])
    np.testing.assert_allclose(
        sci_natural.mos.C[0].conj().T @ system.ints_overlap() @ sci_natural.mos.C[0],
        np.eye(mo_space.nmo),
        atol=1e-10,
    )

    original_occs = np.sort(np.linalg.eigvalsh(sci_original.make_average_rdm(1)))[::-1]
    natural_occs = np.sort(np.linalg.eigvalsh(sci_natural.make_average_rdm(1)))[::-1]
    assert natural_occs == approx(original_occs)


@pytest.mark.slow
def test_rel_sci_casscf_hf_ghf():
    """RelSelectedCISolver drops into relativistic CASSCF"""
    xyz = """
    H 0.0 0.0 0.0
    F 0.0 0.0 2.0
    """
    system = System(
        xyz=xyz,
        basis_set="cc-pvdz",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        unit="bohr",
        x2c=X2CParams(x2c_type="so"),
    )
    scf = GHF(charge=0)(system)

    ci_solver = RelSelectedCISolver(
        nel=10,
        nroots=1,
        core_orbitals=2,
        active_orbitals=12,
        sci_params=SelectedCIParams(
            selection_algorithm="hbci",
            var_threshold=1e-12,
            pt2_threshold=0.0,
        ),
    )
    mc = MCOptimizer(ci_solver)(scf)
    mc.run()

    assert mc.E == approx(-100.1361832608)


def test_rel_sci_transition_dipole():
    conv = _h2_ghf_upcast()

    sci = CI(
        RelSelectedCISolver(
            nel=2,
            active_orbitals=4,
            nroots=2,
            sci_params=SelectedCIParams(
                selection_algorithm="hbci",
                var_threshold=1e-12,
                pt2_threshold=0.0,
            ),
        ),
        do_transition_dipole=True,
    )(conv)
    sci.run()

    # no bright transitions, just an existence check
    assert sci.ci_solver.transition_dipoles[(0, 0)].shape == (3,)
    assert sci.ci_solver.oscillator_strengths[(0, 0)] == 0.0
    assert sci.ci_solver.vertical_transition_energies[(0, 0)] == 0.0
    assert sci.ci_solver.vertical_transition_energies[(0, 1)] == approx(
        sci.E_ci[1] - sci.E_ci[0]
    )


@pytest.mark.parametrize("final_orbitals", ["original", "semicanonical", "natural"])
def test_rel_sci_final_orbitals(final_orbitals):
    xyz = """
    H 0.0 0.0 0.0
    F 0.0 0.0 2.0
    """
    system = System(
        xyz=xyz,
        basis_set="cc-pvdz",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        unit="bohr",
        x2c=X2CParams(x2c_type="so"),
    )
    scf = GHF(charge=0)(system)

    sci = CI(
        RelSelectedCISolver(
            nel=10,
            core_orbitals=2,
            active_orbitals=12,
            do_test_rdms=True,
            sci_params=SelectedCIParams(
                selection_algorithm="hbci",
                var_threshold=1e-12,
                pt2_threshold=0.0,
            ),
        ),
        final_orbitals=final_orbitals,
    )(scf)
    sci.run()

    assert sci.E_ci[0] == approx(-100.10065023157668)


def test_rel_sci_pt2_split_is_independent_of_var_threshold():
    """
    ept2_var + ept2_pt is the Epstein-Nesbet PT2 over the determinants outside the
    variational space, so it cannot depend on var_threshold. That threshold only decides how the total is split between the two reported energies.
    """
    pt2_threshold = 1e-10
    xyz = """
        O 0.0000000 0.0000000 -0.0655905
        H 0.0000000 -0.7578344 0.5203775
        H 0.0000000  0.7578344 0.5203775
        """
    system = System(xyz=xyz, basis_set="6-31g", auxiliary_basis_set="cc-pVTZ-JKFIT")
    rhf = GHF(charge=0, e_tol=1e-12)(system)

    sci = CI(
        RelSelectedCISolver(
            nel=10,
            active_orbitals=list(range(26)),
            sci_params=SelectedCIParams(
                selection_algorithm="hbci",
                var_threshold=1e-3,
                pt2_threshold=pt2_threshold,
                maxcycle=2,
            ),
        ),
        die_if_not_converged=False,
    )(rhf)
    sci.run()

    # Freeze the variational space and its coefficients
    # then run selection at different eps_var but fixed eps_pt2
    worker = sci.ci_solver.sub_solvers[0]
    dets = worker.dets
    c = worker.evecs
    energies = np.ascontiguousarray(np.asarray(worker.evals).real)

    def probe(var_threshold):
        helper = RelSelectedCIHelper(
            worker.norb, dets, c, worker.ints.E, worker.ints.H, worker.ints.V, 0
        )
        helper.set_energies(energies)
        helper.select_hbci(var_threshold=var_threshold, pt2_threshold=pt2_threshold)
        return np.array(helper.ept2_var()), np.array(helper.ept2_pt())

    # very large eps_var leaves all to PT2 space
    # all subsequent e_var + e_pt2 must add to ref_pt
    ref_var, ref_pt = probe(1e6)
    assert np.all(ref_var == 0.0)

    for var_threshold in (1e-3, 1e-4, 1e-5, 1e-7, 0.0):
        var, pt = probe(var_threshold)
        assert var + pt == approx(ref_pt)


def test_rel_sci_beyond_64_spinors_agrees_with_nonrel_ci():
    system = System(
        xyz="He 0.0 0.0 0.0\nH 0.0 0.0 1.5",
        basis_set={"He": "cc-pvqz", "H": "cc-pvdz"},
        auxiliary_basis_set="def2-universal-jkfit",
        unit="bohr",
    )

    nmo = system.nbf
    nspinor = 2 * nmo
    assert nspinor > 64

    rhf = RHF(charge=1, e_tol=1e-12)(system)
    ci_solver = CISolver(State(nel=2, multiplicity=1, ms=0.0), active_orbitals=nmo)
    ci = CI(ci_solver=ci_solver)(rhf)
    ci.run()

    ghf = GHF(charge=1, e_tol=1e-12)(system)
    sci_solver = RelSelectedCISolver(
        nel=2,
        active_orbitals=nspinor,
        sci_params=SelectedCIParams(var_threshold=0.0, pt2_threshold=0.0),
    )
    sci = CI(sci_solver)(ghf)
    sci.run()

    solver = sci_solver.sub_solvers[0]
    assert any(d.get(p) for d in solver.dets for p in range(64, nspinor))
    assert sci.E_ci[0] == approx(ci.E_ci[0])


@pytest.mark.slow
def test_rel_sci_sigma_builder_agrees_with_sparse():
    system = System(
        xyz="He 0.0 0.0 0.0\nH 0.0 0.0 1.5",
        basis_set={"He": "cc-pvqz", "H": "cc-pvdz"},
        auxiliary_basis_set="def2-universal-jkfit",
        unit="bohr",
    )

    nmo = system.nbf
    nspinor = 2 * nmo
    assert nspinor == 70

    rhf = RHF(charge=1, e_tol=1e-12)(system)
    ci_solver = CISolver(State(nel=2, multiplicity=1, ms=0.0), active_orbitals=nmo)
    ci = CI(ci_solver=ci_solver)(rhf)
    ci.run()

    ghf = GHF(charge=1, e_tol=1e-12)(system)
    sci_solver = RelSelectedCISolver(
        nel=2,
        active_orbitals=nspinor,
        sci_params=SelectedCIParams(var_threshold=0.0, pt2_threshold=0.0),
    )
    sci = CI(sci_solver)(ghf)
    sci.run()

    # arbitrary set of determinants with occupations beyond the 64th spinor
    dets = []
    for occupied in itertools.combinations([0, 1, 2, 31, 63, 67], 3):
        d = SpinorDeterminant.zero()
        for i in occupied:
            d.set(i, True)
        dets.append(d)
    ndet = len(dets)

    ints = sci_solver.sub_solvers[0].ints
    E = ints.E
    H = ints.H
    V = ints.V

    helper = RelSelectedCIHelper(
        nspinor, dets, np.eye(ndet, 1, dtype=complex), E, H, V, 0
    )
    H_sigma = np.zeros((ndet, ndet), dtype=complex)
    for j in range(ndet):
        basis = np.zeros(ndet, dtype=complex)
        basis[j] = 1.0
        sigma = np.zeros(ndet, dtype=complex)
        helper.Hamiltonian(basis, sigma)
        H_sigma[:, j] = sigma

    rules = RelSlaterRules(nspinor, E, H, V)
    H_rules = np.array([[rules.slater_rules(bra, ket) for ket in dets] for bra in dets])

    ham = sparse_ops.sparse_operator_hamiltonian(E, H, V, 1e-14)
    H_sparse = np.zeros((ndet, ndet), dtype=complex)
    for j, ket in enumerate(dets):
        H_ket = sparse_ops.apply_op(
            ham, SparseState({ket.to_determinant(): 1.0}), screen_thresh=1e-14
        )
        H_sparse[:, j] = [H_ket[bra.to_determinant()] for bra in dets]

    np.testing.assert_allclose(
        make_hamiltonian_matrix(dets, rules), H_rules, atol=1e-10, rtol=0
    )
    assert np.allclose(H_sigma, H_rules, atol=1e-10)
    assert np.allclose(H_sparse, H_rules, atol=1e-10)


@pytest.mark.slow
def test_rel_sci_reference_rdms_beyond_64_spinors():
    """Compare selected CI and SparseState RDMs across the 64-bit word boundary."""
    # A selection threshold cannot guarantee that spinors 64 and 65 are occupied.
    nspinor = 66
    dets = []
    for occupied in [(0, 1), (0, 64), (63, 65), (64, 65)]:
        det = SpinorDeterminant.zero()
        for p in occupied:
            det.set(p, True)
        dets.append(det)
    coeffs = np.array([[0.5], [0.5j], [0.5], [-0.5j]])

    # The helper requires integrals, but the RDMs depend only on the CI vector.
    helper = RelSelectedCIHelper(
        nspinor,
        dets,
        coeffs,
        0.0,
        np.zeros((nspinor, nspinor), dtype=complex),
        np.zeros((nspinor,) * 4, dtype=complex),
        0,
    )
    rdm1 = helper.so_1rdm(0, 0)
    rdm2 = helper.so_2rdm(0, 0)
    del helper  # Release the integrals before allocating the reference 2-RDM.

    # Check the phase of a single and a double excitation across the boundary.
    assert rdm1[63, 64] == pytest.approx(-0.25j, abs=1e-12)
    assert rdm2[64, 65, 0, 1] == pytest.approx(0.25j, abs=1e-12)

    state = SparseState({d.to_determinant(): c for d, c in zip(dets, coeffs[:, 0])})
    np.testing.assert_allclose(
        rdm1, rdms.compute_1rdm_2c(state, state, nspinor), atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        rdm2, rdms.compute_2rdm_2c(state, state, nspinor), atol=1e-12, rtol=0
    )


def test_rel_sci_selection_is_independent_of_pt2_threshold():
    """
    A determinant enters the variational space when one of its connections exceeds
    var_threshold, so the determinants that a sweep promotes cannot depend on a pt2_threshold
    that is not larger than var_threshold. The solver relies on this to select at
    var_threshold in every cycle and to compute the PT2 correction only once.
    """
    xyz = """
        O 0.0000000 0.0000000 -0.0655905
        H 0.0000000 -0.7578344 0.5203775
        H 0.0000000  0.7578344 0.5203775
        """
    system = System(xyz=xyz, basis_set="6-31g", auxiliary_basis_set="cc-pVTZ-JKFIT")
    ghf = GHF(charge=0, e_tol=1e-12)(system)

    sci = CI(
        RelSelectedCISolver(
            nel=10,
            active_orbitals=list(range(26)),
            sci_params=SelectedCIParams(
                selection_algorithm="hbci",
                var_threshold=1e-3,
                pt2_threshold=1e-3,
                maxcycle=2,
            ),
        ),
        die_if_not_converged=False,
    )(ghf)
    sci.run()

    # Freeze the variational space and its coefficients,
    # then run selection at a tighter eps_var and different eps_pt2
    var_threshold = 2e-4
    worker = sci.ci_solver.sub_solvers[0]
    dets = worker.dets
    c = worker.evecs
    energies = np.ascontiguousarray(np.asarray(worker.evals).real)

    def promoted(select, pt2_threshold):
        helper = RelSelectedCIHelper(
            worker.norb, dets, c, worker.ints.E, worker.ints.H, worker.ints.V, 0
        )
        helper.set_energies(energies)
        getattr(helper, select)(
            var_threshold=var_threshold, pt2_threshold=pt2_threshold
        )
        return set(helper.dets()) - set(dets)

    for select in ("select_hbci", "select_hbci_ref"):
        ref = promoted(select, var_threshold)
        assert len(ref) > 0
        for pt2_threshold in (1e-5, 1e-7):
            assert promoted(select, pt2_threshold) == ref
