import numpy as np

from forte2 import CISolver, MCOptimizer, RHF, RelCISolver, RelState, State, System
from forte2.dsrg import DSRG_MRPT2, DSRG_MRPT3, RelDSRG_MRPT2, RelDSRG_MRPT2_Slow
from forte2.helpers.comparisons import approx, approx_vtight
from forte2.orbitals import SpinorUpcaster

# GAS1 is the O 1s and GAS2 the valence. The DSRG energy is not invariant to
# rotations between GASes, so the reference is converged to g_tol=1e-10.

H2O_XYZ = """
O
H  1 1.00
H  1 1.00 2 103.1
"""

GAS_ORBITALS = [[0], [1, 2, 3, 4, 5, 6]]


def _h2o_system(symmetry=False):
    return System(
        xyz=H2O_XYZ,
        basis_set="cc-pVDZ",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        symmetry=symmetry,
    )


def _gasscf(ci_solver, parent, frozen):
    return MCOptimizer(
        ci_solver,
        active_frozen_orbitals=frozen,
        maxiter=500,
        e_tol=1e-12,
        g_tol=1e-10,
    )(parent)


def _gas_coupling(dsrg):
    gas = dsrg.mo_space.gas_corr
    return np.abs(dsrg.fock[gas[0], gas[1]]).max()


def test_sa_gas_dsrg_vs_forte():
    """Ground and O 1s core-excited states of H2O against forte's SA-MRDSRG.

    The A1 ground state allows two electrons in GAS1 and the B1 core-excited
    state one. forte: avg_state [[0,1,1],[2,1,1]], gas1max [2,1], int_type df,
    mcscf_g_convergence 1e-10, relax_reference once, corr_level pt2 and pt3.
    """
    eref = -65.876345332565
    ref = {
        DSRG_MRPT2: dict(
            edsrg=-66.089557601576,
            erelax=-66.101680417719,
            roots=[-76.201724935909, -56.001635899530],
        ),
        DSRG_MRPT3: dict(
            edsrg=-66.083801169853,
            erelax=-66.093531257328,
            roots=[-76.223673464995, -55.963389049660],
        ),
    }

    system = _h2o_system(symmetry=True)
    rhf = RHF(charge=0, e_tol=1e-12, d_tol=1e-10)(system)

    for dsrg_cls, r in ref.items():
        # Relaxation replaces the CI solver's integrals, so each DSRG needs its
        # own reference.
        ground = State(
            nel=10, multiplicity=1, ms=0.0, symmetry=0, gas_min=[0], gas_max=[2]
        )
        core_excited = State(
            nel=10, multiplicity=1, ms=0.0, symmetry=2, gas_min=[0], gas_max=[1]
        )
        ci_solver = CISolver(
            states=[ground, core_excited],
            nroots=[1, 1],
            weights=[[1.0], [1.0]],
            active_orbitals=GAS_ORBITALS,
        )
        mc = _gasscf(ci_solver, rhf, frozen=[0])
        dsrg = dsrg_cls(flow_param=1.0, relax_reference="once")(mc)
        dsrg.run()

        assert _gas_coupling(dsrg) > 0.05
        assert dsrg.relax_energies[0, 2] == approx(eref)
        assert dsrg.relax_energies[0, 0] == approx(r["edsrg"])
        assert dsrg.relax_energies[0, 1] == approx(r["erelax"])
        assert dsrg.relax_eigvals == approx(r["roots"])


def test_rel_gas_dsrg_mrpt2_matches_nonrel():
    """Two-component GAS-DSRG-MRPT2 on a nonrelativistic Hamiltonian.

    The O 1s core hole gives one singlet and one triplet. Averaging the four
    lowest spinor roots equally matches weighting the spin-adapted singlet by
    1/4 and the triplet by 3/4. The random spinor phases make the coupling
    between GASes complex.
    """
    singlet = State(nel=10, multiplicity=1, ms=0.0, gas_min=[0], gas_max=[1])
    triplet = State(nel=10, multiplicity=3, ms=0.0, gas_min=[0], gas_max=[1])
    rhf = RHF(charge=0, e_tol=1e-12, d_tol=1e-10)(_h2o_system())
    ci_solver = CISolver(
        states=[singlet, triplet],
        nroots=[1, 1],
        weights=[[0.25], [0.75]],
        active_orbitals=GAS_ORBITALS,
    )
    mc = _gasscf(ci_solver, rhf, frozen=[0])
    dsrg = DSRG_MRPT2(flow_param=1.0, relax_reference="once")(mc)
    dsrg.run()

    def spinors(orbitals):
        return [s for i in orbitals for s in (2 * i, 2 * i + 1)]

    assert _gas_coupling(dsrg) > 0.05
    singlet_root, triplet_root = dsrg.relax_eigvals

    rel_rhf = RHF(charge=0, e_tol=1e-12, d_tol=1e-10)(_h2o_system())
    spinor_ref = SpinorUpcaster(apply_random_phase=True, rng=1234)(rel_rhf)
    for rel_dsrg_cls in (RelDSRG_MRPT2, RelDSRG_MRPT2_Slow):
        rel_ci_solver = RelCISolver(
            states=RelState(nel=10, gas_min=[0], gas_max=[1]),
            nroots=4,
            active_orbitals=[spinors(g) for g in GAS_ORBITALS],
        )
        rel_mc = _gasscf(rel_ci_solver, spinor_ref, frozen=spinors([0]))
        rel_dsrg = rel_dsrg_cls(flow_param=1.0, relax_reference="once")(rel_mc)
        rel_dsrg.run()

        assert _gas_coupling(rel_dsrg) > 0.05
        assert np.abs(rel_dsrg.relax_energies.imag).max() < 1e-12
        assert rel_dsrg.relax_energies.real == approx_vtight(dsrg.relax_energies)
        rel_roots = np.sort(np.real(rel_dsrg.relax_eigvals))
        assert rel_roots == approx_vtight([triplet_root] * 3 + [singlet_root])
