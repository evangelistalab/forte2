import numpy as np
import pytest

from forte2 import System, GHF, MCOptimizer, RelCISolver, X2CParams, AVAS
from forte2.dsrg import RelDSRG_FNO, RelDSRG_MRPT3
from forte2.helpers.comparisons import approx, approx_abs
from forte2.data.atom_data import EH_TO_WN


def test_mrpt3_n2_nonrel():
    erhf = -108.954140898736
    emcscf = -109.0811491968

    xyz = """
    N 0.0 0.0 0.0
    N 0.0 0.0 2.0
    """

    system = System(
        xyz=xyz,
        basis_set="cc-pVDZ",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        unit="bohr",
    )
    rhf = GHF(charge=0)(system)
    rhf.run()
    rng = np.random.default_rng(1234)
    random_phase = np.diag(np.exp(1j * rng.uniform(-np.pi, np.pi, size=rhf.nmo * 2)))
    rhf.C[0] = rhf.C[0] @ random_phase

    ci_solver = RelCISolver(
        nel=14,
        core_orbitals=8,
        active_orbitals=12,
    )
    mc = MCOptimizer(ci_solver)(rhf)
    mc.run()

    assert rhf.E == approx(erhf)
    assert mc.E == approx(emcscf)

    dsrg = RelDSRG_MRPT3(
        frozen_core_orbitals=4,
        flow_param=0.5,
        relax_reference="iterate",
    )(mc)
    dsrg.run()

    assert dsrg.relax_energies[0] == approx(
        [-109.25301485009223, -109.2538362628393, -109.08114919682387]
    )
    assert dsrg.relax_energies[1] == approx(
        [-109.25344887585058, -109.25344888535047, -109.0802678007682]
    )
    assert dsrg.relax_energies[2] == approx(
        [-109.25344824472272, -109.25344824472299, -109.08026606599341]
    )


def test_mrpt3_f_atom_rel_sa():
    xyz = """
    F 0 0 0
    """

    system = System(
        xyz=xyz,
        basis_set="decon-cc-pVTZ",
        auxiliary_basis_set="cc-pVQZ-JKFIT",
        x2c=X2CParams(x2c_type="so", snso_type="row-dependent"),
        use_gaussian_charges=True,
    )
    mf = GHF(charge=-1, die_if_not_converged=False)(system)
    ci_solver = RelCISolver(
        nel=9,
        nroots=6,
        active_orbitals=8,
        core_orbitals=2,
    )
    mc = MCOptimizer(
        ci_solver,
        e_tol=1e-8,
        g_tol=1e-6,
    )(mf)
    dsrg = RelDSRG_MRPT3(flow_param=0.35, relax_reference="once")(mc)
    dsrg.run()
    assert (dsrg.relax_eigvals[4] - dsrg.relax_eigvals[3]) * EH_TO_WN == pytest.approx(
        400.1722015310902, abs=1e-2
    )


def test_mrpt3_fno():
    """FNO-DSRG-MRPT3 on N2 CAS(6e,6o), with a GHF reference without X2C.

    That reference makes the two-component theory spin-free, so forte's
    SA-MRDSRG pins it: corr_level pt3, dsrg_fno_po 90, dsrg_fno_pt2_s 1.5,
    dsrg_fno_pt2_cu3 true, dsrg_s 2.0 and relax_ref iterate, in D2h (the
    numbers of tests/dsrg/test_dsrg_fno.py). Kramers partners have equal
    occupations, so the retained spinors are the spin pairs of the retained
    spatial orbitals. forte adds the truncation correction to its
    fixed-reference energy as a constant, while forte2 takes its expectation
    value in the current reference, so only forte's first fixed-reference
    energy and its relaxed-reference energies are compared.

    Keeping every natural spinor is a rotation of the virtual space: the
    correction must vanish, and DSRG-MRPT3 must reproduce the untruncated
    calculation, relaxation included.
    """
    xyz = """
    N 0.0 0.0 0.000
    N 0.0 0.0 2.074
    """
    system = System(
        xyz=xyz,
        basis_set="cc-pVDZ",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        unit="bohr",
    )
    mf = GHF(charge=0, e_tol=1e-12)(system)
    mf.run()
    rng = np.random.default_rng(1234)
    mf.C[0] = mf.C[0] @ np.diag(np.exp(1j * rng.uniform(-np.pi, np.pi, mf.nmo * 2)))
    ci_solver = RelCISolver(nel=14, core_orbitals=8, active_orbitals=12)
    mc = MCOptimizer(ci_solver, e_tol=1e-10, g_tol=1e-8)(mf)

    fno = RelDSRG_FNO(flow_param=1.5, occupation_fraction=0.9, frozen_core_orbitals=4)(
        mc
    )
    dsrg = RelDSRG_MRPT3(
        flow_param=2.0, relax_reference="iterate", relax_maxiter=15, relax_tol=1e-8
    )(fno)
    dsrg.run()

    occ = fno.natural_occupations
    assert occ[::2] == approx_abs(occ[1::2], 1e-10)
    assert fno.mo_space.nvirt == 26
    assert fno.hbar_shift.e_dsrg.real == approx(-0.017752732286084)

    assert dsrg.relax_energies[0, 0] == approx(-109.268625746720)
    assert dsrg.relax_energies[:3, 1] == approx(
        [-109.268952751638, -109.269001339644, -109.269001176337]
    )
    assert dsrg.E_relaxed_ref.real == approx(-109.269001174509)
    assert dsrg.converged

    # keep every natural spinor
    pt3_ref = RelDSRG_MRPT3(
        flow_param=0.5, frozen_core_orbitals=4, relax_reference="once"
    )(mc)
    pt3_ref.run()
    fno = RelDSRG_FNO(flow_param=0.5, occupation_fraction=1.0, frozen_core_orbitals=4)(
        mc
    )
    pt3 = RelDSRG_MRPT3(flow_param=0.5, relax_reference="once")(fno)
    pt3.run()

    shift = fno.hbar_shift
    assert fno.mo_space.nvirt == pt3_ref.mo_space.nvirt
    assert abs(shift.e_dsrg) < 1e-9
    assert abs(shift.hbar0) < 1e-9
    assert np.abs(shift.hbar1).max() < 1e-9
    assert np.abs(shift.hbar2).max() < 1e-9
    assert pt3.relax_energies[0] == approx(pt3_ref.relax_energies[0])


def test_mrpt3_ch_snso_kramers():
    """CH has an odd number of electrons, so its roots must be Kramers degenerate.

    The reference is a 2-Pi state, so the four roots form two pairs that are exactly
    degenerate by time-reversal symmetry. That makes this a zero-tolerance check
    needing no external reference. It only has power when the state-averaged 1-RDM is
    genuinely complex in the semicanonical basis, which is why the assertion on
    max|Im(gamma1)| is here: an atomic reference has a real 1-RDM and would let a
    convention error in the active mean field pass unnoticed.
    """
    escf = -38.286254865078
    emcscf = -38.320115307064
    # The two DSRG energies moved by 4.3e-7 when H1_T2_C1_non_od was added to
    # _RelDSRGHelper; the Kramers and spin-orbit assertions below did not.
    edsrg = -38.433775292986
    erelaxed = -38.434549655544
    soc_wn = 27.424588

    xyz = """
    C 0.0 0.0 0.0
    H 0.0 0.0 1.1199
    """

    system = System(
        xyz=xyz,
        basis_set="decon-cc-pVDZ",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        minao_basis_set="ano-r0",
        x2c=X2CParams(x2c_type="so", snso_type="row-dependent"),
        use_gaussian_charges=True,
    )
    mf = GHF(charge=0, die_if_not_converged=False)(system)
    avas = AVAS(
        subspace=["H(1s)", "C(2s)", "C(2p)"],
        selection_method="separate",
        num_active_docc=5,
        num_active_uocc=5,
    )(mf)
    mc = MCOptimizer(
        RelCISolver(nel=7, nroots=4), e_tol=1e-9, g_tol=1e-7, die_if_not_converged=False
    )(avas)
    mc.run()

    assert mf.E == approx(escf)
    assert mc.E.real == approx(emcscf)
    # Without a complex 1-RDM this test cannot see a conjugation error.
    assert np.abs(np.imag(mc.make_average_rdm(1))).max() > 1e-4

    dsrg = RelDSRG_MRPT3(flow_param=0.5, relax_reference="once")(mc)
    dsrg.run()

    assert dsrg.E_dsrg.real == approx(edsrg)
    assert dsrg.E_relaxed_ref.real == approx(erelaxed)

    levels = np.sort(np.asarray(dsrg.relax_eigvals).ravel().real)
    levels = (levels - levels[0]) * EH_TO_WN
    kramers = [levels[1] - levels[0], levels[3] - levels[2]]
    # Conjugating gamma1 in the active mean field splits these by ~16 cm^-1.
    assert max(kramers) < 1e-2, f"Kramers pairs split by {max(kramers):.4f} cm^-1"
    assert levels[2] == pytest.approx(soc_wn, abs=1e-2)


def test_mrpt3_2p_qdsrg_leaves_splittings_alone():
    """Dropping the three-body cumulant must not move a single splitting.

    lambda3 reaches DSRG-MRPT3 only through the energy kernel, so it lands in the
    scalar part of Hbar and shifts every root by the same amount. The splittings are
    therefore untouched and E_dsrg simply loses that term. CH is used because its
    1-RDM is genuinely complex, so the reference is not accidentally simple.
    """
    xyz = """
    C 0.0 0.0 0.0
    H 0.0 0.0 1.1199
    """
    system = System(
        xyz=xyz,
        basis_set="decon-cc-pVDZ",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        minao_basis_set="ano-r0",
        x2c=X2CParams(x2c_type="so", snso_type="row-dependent"),
        use_gaussian_charges=True,
    )
    mf = GHF(charge=0, die_if_not_converged=False)(system)
    avas = AVAS(
        subspace=["H(1s)", "C(2s)", "C(2p)"],
        selection_method="separate",
        num_active_docc=5,
        num_active_uocc=5,
    )(mf)
    mc = MCOptimizer(
        RelCISolver(nel=7, nroots=4),
        e_tol=1e-9,
        g_tol=1e-7,
        die_if_not_converged=False,
    )(avas)

    def run(cumulant_approximation):
        dsrg = RelDSRG_MRPT3(
            flow_param=0.5,
            relax_reference="once",
            cumulant_approximation=cumulant_approximation,
        )(mc)
        dsrg.run()
        e = np.sort(np.asarray(dsrg.relax_eigvals).ravel().real)
        return (e - e.min()) * EH_TO_WN, dsrg.E_dsrg.real

    levels_full, e_full = run("full")
    levels_skip, e_skip = run("2p-qdsrg")

    assert np.abs(levels_skip - levels_full).max() < 1e-6
    # The term is real and non-negligible, so the test cannot pass by doing nothing.
    assert abs(e_skip - e_full) > 1e-4
