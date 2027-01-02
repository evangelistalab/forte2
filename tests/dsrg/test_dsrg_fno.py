import numpy as np
import pytest

from forte2 import CI, CISolver, MCOptimizer, RHF, State, System
from forte2.dsrg import DSRG_FNO, DSRG_MRPT2, DSRG_MRPT3
from forte2.dsrg.dsrg_fno import _n_retained
from forte2.helpers.comparisons import approx, approx_abs, approx_vtight


def _assert_relaxation_converged(dsrg):
    """The last iteration's fixed- and relaxed-reference energies agree."""
    assert dsrg.converged
    niter = (dsrg.relax_energies != 0).any(axis=1).sum()
    last = dsrg.relax_energies[niter - 1]
    assert last[0] == approx(last[1])
    assert dsrg.E_relaxed_ref == approx(last[1])


def test_fno_mrpt3_n2_ss():
    """State-specific CAS(6,6) in D2h, where natural orbitals are formed per irrep."""
    system = System(
        xyz="N 0.0 0.0 0.000\nN 0.0 0.0 2.074",
        basis_set="cc-pVDZ",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        unit="bohr",
        symmetry=True,
    )
    rhf = RHF(charge=0, e_tol=1e-12)(system)
    ci_solver = CISolver(
        states=State(nel=14, multiplicity=1, ms=0.0),
        core_orbitals=4,
        active_orbitals=6,
    )
    mc = MCOptimizer(ci_solver, e_tol=1e-10, g_tol=1e-8)(rhf)
    fno = DSRG_FNO(
        flow_param=1.5,
        occupation_fraction=0.9,
        frozen_core_orbitals=2,
    )(mc)
    dsrg = DSRG_MRPT3(
        flow_param=2.0,
        relax_reference="iterate",
        relax_maxiter=15,
        relax_tol=1e-8,
    )(fno)
    dsrg.run()

    occ = fno.natural_occupations
    assert occ.sum() == approx_abs(6.7290e-02, 5e-7)
    assert occ[fno.mo_space.nvirt :].sum() == approx_abs(4.4678e-03, 5e-8)
    assert fno.mo_space.nvirt == 13
    assert fno.mo_space.nfrozen_virtual == 5
    assert fno.hbar_shift.e_dsrg == approx(-0.017752732286084)

    assert dsrg.relax_energies[0, 0] == approx(-109.268625746720)
    assert dsrg.relax_energies[:3, 1] == approx(
        [-109.268952751638, -109.269001339644, -109.269001176337]
    )
    assert dsrg.E_relaxed_ref == approx(-109.269001174509)
    _assert_relaxation_converged(dsrg)


def test_fno_mrpt3_n2_sa():
    """Two singlets and one triplet with equal weights, in C1."""
    system = System(
        xyz="N 0.0 0.0 0.000\nN 0.0 0.0 2.074",
        basis_set="cc-pVDZ",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        unit="bohr",
        symmetry=False,
    )
    rhf = RHF(charge=0, e_tol=1e-12)(system)
    singlet = State(nel=14, multiplicity=1, ms=0.0)
    triplet = State(nel=14, multiplicity=3, ms=0.0)
    ci_solver = CISolver(
        states=[singlet, triplet],
        nroots=[2, 1],
        weights=[[1 / 3, 1 / 3], [1 / 3]],
        core_orbitals=4,
        active_orbitals=6,
    )
    mc = MCOptimizer(ci_solver, e_tol=1e-10, g_tol=1e-8)(rhf)
    fno = DSRG_FNO(
        flow_param=1.5,
        occupation_fraction=0.9,
        frozen_core_orbitals=2,
    )(mc)
    dsrg = DSRG_MRPT3(
        flow_param=2.0,
        relax_reference="iterate",
        relax_maxiter=15,
        relax_tol=1e-8,
    )(fno)
    dsrg.run()

    occ = fno.natural_occupations
    assert occ.sum() == approx_abs(7.8701e-02, 5e-7)
    assert occ[fno.mo_space.nvirt :].sum() == approx_abs(5.1676e-03, 5e-8)
    assert fno.mo_space.nvirt == 13
    assert fno.hbar_shift.e_dsrg == approx(-0.021635349299103)

    assert dsrg.relax_energies[0, 0] == approx(-109.044333906950)
    assert dsrg.relax_energies[:3, 1] == approx(
        [-109.045280647334, -109.045308192405, -109.045308204058]
    )
    assert dsrg.E_relaxed_ref == approx(-109.045308204027)
    assert dsrg.relax_eigvals == approx(
        [-109.267873413165, -108.890016546339, -108.978034652576]
    )
    _assert_relaxation_converged(dsrg)


def test_fno_mrpt3_hf_ss_cutoff():
    """State-specific CAS(6,4) HF in C2v and cc-pVTZ, truncated by occupation cutoff."""
    system = System(
        xyz="F 0.0 0.0 0.000\nH 0.0 0.0 1.733",
        basis_set="cc-pVTZ",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        unit="bohr",
        symmetry=True,
    )
    rhf = RHF(charge=0, e_tol=1e-12)(system)
    ci_solver = CISolver(
        states=State(nel=10, multiplicity=1, ms=0.0), core_orbitals=2, active_orbitals=4
    )
    mc = MCOptimizer(ci_solver, e_tol=1e-12, g_tol=1e-10, maxiter=200)(rhf)
    fno = DSRG_FNO(
        flow_param=1.5,
        occupation_cutoff=1e-4,
        frozen_core_orbitals=1,
    )(mc)
    dsrg = DSRG_MRPT3(
        flow_param=2.0,
        relax_reference="iterate",
        relax_maxiter=15,
        relax_tol=1e-8,
    )(fno)
    dsrg.run()

    occ = fno.natural_occupations
    assert occ.sum() == approx_abs(7.499043e-02, 5e-7)
    assert occ[fno.mo_space.nvirt :].sum() == approx_abs(5.668989e-04, 5e-8)
    assert fno.mo_space.nvirt == 26
    assert len(occ) == 38
    assert fno.hbar_shift.e_dsrg == approx(-0.004884338485)

    assert dsrg.relax_energies[0, 0] == approx(-100.329675003280)
    assert dsrg.relax_energies[:3, 1] == approx(
        [-100.330661740298, -100.330151688203, -100.330126939427]
    )
    assert dsrg.E_relaxed_ref == approx(-100.330126124695)
    _assert_relaxation_converged(dsrg)


def test_fno_mrpt3_h2o_sa_c2v():
    """1 1A1 and 1 1B1 of H2O averaged in C2v and cc-pVTZ, truncated by occupation fraction."""
    system = System(
        xyz="O 0.0 0.0 0.0\nH 0.0 1.4305 1.1077\nH 0.0 -1.4305 1.1077",
        basis_set="cc-pVTZ",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        unit="bohr",
        symmetry=True,
    )
    rhf = RHF(charge=0, e_tol=1e-12)(system)
    a1 = State(nel=10, multiplicity=1, ms=0.0, symmetry=0)
    b1 = State(nel=10, multiplicity=1, ms=0.0, symmetry=2)
    ci_solver = CISolver(
        states=[a1, b1],
        nroots=[1, 1],
        weights=[[0.5], [0.5]],
        core_orbitals=3,
        active_orbitals=4,
    )
    mc = MCOptimizer(ci_solver, e_tol=1e-12, g_tol=1e-10, maxiter=200)(rhf)
    fno = DSRG_FNO(
        flow_param=1.5,
        occupation_fraction=0.98,
        frozen_core_orbitals=1,
    )(mc)
    dsrg = DSRG_MRPT3(
        flow_param=2.0,
        relax_reference="iterate",
        relax_maxiter=15,
        relax_tol=1e-8,
    )(fno)
    dsrg.run()

    occ = fno.natural_occupations
    assert occ.sum() == approx_abs(9.958026e-02, 5e-7)
    assert occ[fno.mo_space.nvirt :].sum() == approx_abs(1.759255e-03, 5e-8)
    assert fno.mo_space.nvirt == 25
    assert len(occ) == 51
    assert fno.hbar_shift.e_dsrg == approx(-0.012199722341)

    assert dsrg.relax_energies[0, 0] == approx(-76.168531402997)
    assert dsrg.relax_energies[:3, 1] == approx(
        [-76.169507682694, -76.169610041926, -76.169608319092]
    )
    assert dsrg.E_relaxed_ref == approx(-76.169608298063)
    assert dsrg.relax_eigvals == approx([-76.320805014492, -76.018411581635])
    _assert_relaxation_converged(dsrg)


def test_fno_n2_ss_limits():
    """Two exact limits of the truncation, on one CAS(6,6) reference in D2h.

    Keeping every natural orbital is a rotation of the virtual space: the
    correction vanishes and DSRG-MRPT3 reproduces the untruncated calculation of
    test_dsrg_mrpt3.py::test_sf_mrpt3_n2_ss, which also checks that the frozen
    core set on DSRG_FNO reaches DSRG_MRPT3.

    DSRG-MRPT2 at s1 on a truncated space plus the correction is full-space
    DSRG-MRPT2, here with frozen virtuals. The identity holds for the unrelaxed
    energy and, with one relaxation, for the relaxed energy, since the shifted
    effective Hamiltonian is the full-space one. All three DSRG methods run on
    one reference, which relaxation must leave untouched.
    """
    system = System(
        xyz="N 0.0 0.0 0.000\nN 0.0 0.0 2.074",
        basis_set="cc-pVDZ",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        unit="bohr",
        symmetry=True,
    )
    rhf = RHF(charge=0, e_tol=1e-12)(system)
    ci_solver = CISolver(
        states=State(nel=14, multiplicity=1, ms=0.0), core_orbitals=4, active_orbitals=6
    )
    mc = MCOptimizer(ci_solver, e_tol=1e-10, g_tol=1e-8)(rhf)

    fno = DSRG_FNO(
        flow_param=1.5,
        num_virtuals=18,
        frozen_core_orbitals=2,
    )(mc)
    dsrg = DSRG_MRPT3(
        flow_param=1.0,
        relax_reference="iterate",
        relax_maxiter=15,
        relax_tol=1e-8,
    )(fno)
    dsrg.run()

    assert fno.mo_space.nvirt == len(fno.natural_occupations)
    assert fno.mo_space.nfrozen_core == 2
    shift = fno.hbar_shift
    assert shift.e_dsrg == approx(0.0)
    assert shift.hbar0 == approx(0.0)
    assert np.abs(shift.hbar1).max() < 1e-9
    assert np.abs(shift.hbar2).max() < 1e-9

    assert dsrg.relax_energies[0] == approx(
        [-109.264722718306, -109.265375992059, -109.089949331959]
    )
    assert dsrg.E_relaxed_ref == approx(-109.265159054478)

    full = DSRG_MRPT2(
        flow_param=1.5,
        frozen_core_orbitals=2,
        frozen_virtual_orbitals=3,
        relax_reference="once",
    )(mc)
    full.run()

    fno_cut = DSRG_FNO(
        flow_param=1.5,
        occupation_cutoff=1e-3,
        frozen_core_orbitals=2,
        frozen_virtual_orbitals=3,
    )(mc)
    pt2 = DSRG_MRPT2(
        flow_param=1.5,
        relax_reference="once",
    )(fno_cut)
    pt2.run()

    assert fno_cut.mo_space.nvirt == 13
    assert fno_cut.mo_space.nfrozen_virtual == 5
    assert pt2.relax_energies[0, 0] == approx_vtight(full.relax_energies[0, 0])
    assert pt2.E_relaxed_ref == approx_vtight(full.E_relaxed_ref)

    # the frozen orbitals are DSRG_FNO's, and neither a DSRG method nor a
    # DSRG_FNO is a reference
    with pytest.raises(ValueError):
        DSRG_MRPT3(frozen_core_orbitals=2)(fno)
    with pytest.raises(TypeError):
        DSRG_MRPT3()(dsrg)
    with pytest.raises(TypeError):
        DSRG_FNO(num_virtuals=1)(fno)


@pytest.mark.parametrize(
    "fno_mode, pt3_mode, e_shift, e_pt3, e_relaxed",
    [
        ("1-qdsrg", "2p-qdsrg", -0.009486340521, -100.219639739708, -100.219690810000),
        ("2-qdsrg", "full", -0.009563219826, -100.219665968251, -100.219737678188),
        ("2p-qdsrg", "1-qdsrg", -0.009259434704, -100.213393744017, -100.219725252843),
    ],
)
def test_fno_mrpt3_cumulant_approximation(
    fno_mode, pt3_mode, e_shift, e_pt3, e_relaxed
):
    """DSRG_FNO and DSRG-MRPT3 each retain the cumulants they are given.

    The full-space DSRG-MRPT2 inside DSRG_FNO reproduces a standalone one with
    the same approximation.
    """
    system = System(
        xyz="H 0.0 0.0 0.0\nF 0.0 0.0 1.0",
        basis_set="cc-pVDZ",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        symmetry=True,
    )
    rhf = RHF(charge=0, e_tol=1e-12)(system)
    ci_solver = CISolver(
        states=State(nel=10, multiplicity=1, ms=0.0), core_orbitals=2, active_orbitals=4
    )
    ci = CI(ci_solver)(rhf)

    pt2 = DSRG_MRPT2(flow_param=1.5, cumulant_approximation=fno_mode)(ci)
    pt2.run()

    fno = DSRG_FNO(
        flow_param=1.5, occupation_fraction=0.9, cumulant_approximation=fno_mode
    )(ci)
    pt3 = DSRG_MRPT3(
        flow_param=2.0,
        cumulant_approximation=pt3_mode,
        relax_reference="iterate",
        relax_maxiter=15,
        relax_tol=1e-8,
    )(fno)
    pt3.run()

    assert fno.E_pt2 == approx_vtight(pt2.E)
    assert fno.mo_space.nvirt == 9
    assert fno.hbar_shift.e_dsrg == approx(e_shift)
    assert pt3.relax_energies[0, 0] == approx(e_pt3)
    assert pt3.E_relaxed_ref == approx(e_relaxed)
    assert pt3.converged


def test_fno_n_retained():
    occ = np.array([5e-3, 1.000e-3, 0.995e-3, 1e-4])
    # an absolute cutoff and a fixed count split near-degenerate orbitals
    assert _n_retained(occ, occupation_cutoff=0.999e-3) == 2
    assert _n_retained(occ, num_virtuals=2) == 2
    # a fraction keeps them together: 6e-3 of 7.095e-3 reaches 0.8, 0.995e-3 joins
    assert _n_retained(occ, occupation_fraction=0.8) == 3
    assert _n_retained(occ, occupation_fraction=0.8, degeneracy_tol=0.0) == 2
    with pytest.raises(ValueError):
        _n_retained(occ, occupation_cutoff=1e-2)
    with pytest.raises(ValueError):
        _n_retained(occ, num_virtuals=5)
    # a fraction of 1 keeps everything, which needs no DSRG_FNO
    with pytest.raises(ValueError):
        DSRG_FNO(occupation_fraction=1.0)
