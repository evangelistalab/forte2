import numpy as np
import pytest

from forte2 import (
    System,
    RHF,
    State,
    CI,
    CISolver,
    DMRGSolver,
    MCOptimizer,
    AVAS,
    Localizer,
    DMRGParams,
)
from forte2.dmrg import BLOCK2_AVAILABLE
from forte2.helpers.comparisons import approx, approx_abs

pytestmark = pytest.mark.skipif(not BLOCK2_AVAILABLE, reason="block2 is not installed")


def _dmrg_params(
    scratch=None,
    orbital_ordering="fiedler",
    twosite_to_onesite=None,
    **kwargs,
):
    return DMRGParams(
        bond_dims=[200] * 4 + [400] * 4,
        noises=[1e-4] * 4 + [1e-6] * 2 + [0.0],
        noise_type="DensityMatrix",
        davidson_tols=[1e-12] * 8,
        n_sweeps=12,
        twosite_to_onesite=twosite_to_onesite,
        orbital_ordering=orbital_ordering,
        scratch=scratch,
        **kwargs,
    )


def _flat(rdm):
    """Concatenate an RDM, or the blocks of a spin-dependent one, into one vector."""
    blocks = rdm if isinstance(rdm, tuple) else (rdm,)
    return np.concatenate([np.ravel(block) for block in blocks])


def test_dmrg_rdms_vs_ci(tmp_path):
    # In C2v, the states differ in irrep and spin, and the triplet at Ms = 1 has
    # different alpha and beta RDMs. None of the roots are degenerate, so transition
    # RDMs are defined up to their sign.
    xyz = """
    O 0.0  0.000  0.117
    H 0.0  0.757 -0.469
    H 0.0 -0.757 -0.469
    """
    states = [
        State(nel=10, multiplicity=1, ms=0.0, symmetry=0),
        State(nel=10, multiplicity=1, ms=0.0, symmetry=2),
        State(nel=10, multiplicity=3, ms=0.0, symmetry=3),
        State(nel=10, multiplicity=3, ms=1.0, symmetry=3),
    ]
    nroots = [2, 1, 2, 1]
    core_orbitals = [0]
    active_orbitals = [1, 2, 3, 4, 5, 6]

    system = System(
        xyz=xyz,
        basis_set="cc-pvdz",
        auxiliary_basis_set="cc-pvtz-jkfit",
        symmetry=True,
    )
    rhf = RHF(charge=0, e_tol=1e-12)(system)
    ci_solver = CISolver(
        states=states,
        nroots=nroots,
        core_orbitals=core_orbitals,
        active_orbitals=active_orbitals,
    )
    ci = CI(ci_solver, final_orbitals="original", do_transition_dipole=True)(rhf)
    ci.run()

    dmrg_solver = DMRGSolver(
        states=states,
        nroots=nroots,
        core_orbitals=core_orbitals,
        active_orbitals=active_orbitals,
        # A shuffled chain checks that the RDMs come back in active-space order
        dmrg_params=_dmrg_params(str(tmp_path), orbital_ordering=[3, 0, 5, 1, 4, 2]),
    )
    dmrg = CI(dmrg_solver, final_orbitals="original", do_transition_dipole=True)(rhf)
    dmrg.run()

    assert dmrg.E_ci == approx(ci.E_ci)
    # Absolute roots: 0 and 1 are A1 singlets, 2 is the B1 singlet, 3 and 4 are B2
    # triplets at Ms = 0, and 5 is the B2 triplet at Ms = 1
    same_state = [(0, 0), (2, 2), (3, 3), (5, 5), (0, 1), (4, 3)]
    between_states = [(0, 2), (2, 1), (0, 3), (4, 2)]
    for pairs, orders in [(same_state, (1, 2, 3)), (between_states, (1,))]:
        for left, right in pairs:
            sign = 1.0
            if left != right:
                # Both solvers fix each root only up to sign, so match the sign once,
                # on the spin-dependent 1-RDM, which is nonzero for every pair
                ci_tdm = _flat(ci_solver.make_rdm(left, right, order=1, spin_type="sd"))
                dmrg_tdm = _flat(
                    dmrg_solver.make_rdm(left, right, order=1, spin_type="sd")
                )
                largest = np.argmax(np.abs(ci_tdm))
                sign = np.sign(ci_tdm[largest] * dmrg_tdm[largest])
            for spin_type, packed in [("sf", True), ("sd", True), ("sd", False)]:
                for order in orders:
                    kwargs = dict(order=order, spin_type=spin_type, packed=packed)
                    np.testing.assert_allclose(
                        sign * _flat(dmrg_solver.make_rdm(left, right, **kwargs)),
                        _flat(ci_solver.make_rdm(left, right, **kwargs)),
                        atol=1e-5,
                    )
    for order in (2, 3):
        np.testing.assert_allclose(
            dmrg_solver.make_cumulant(5, order=order, spin_type="sf"),
            ci_solver.make_cumulant(5, order=order, spin_type="sf"),
            atol=1e-5,
        )
        np.testing.assert_allclose(
            dmrg_solver.make_average_cumulant(order),
            ci_solver.make_average_cumulant(order),
            atol=1e-5,
        )
    assert (
        dmrg_solver.oscillator_strengths.keys() == ci_solver.oscillator_strengths.keys()
    )
    for pair, strength in ci_solver.oscillator_strengths.items():
        assert dmrg_solver.oscillator_strengths[pair] == approx_abs(strength, 1e-6)

    for worker in dmrg_solver.sub_solvers:
        assert worker._order.tolist() == [3, 0, 5, 1, 4, 2]
    with pytest.raises(ValueError, match="orbital_ordering"):
        _dmrg_params(orbital_ordering=[0, 0, 1])
    short_order = DMRGSolver(
        states=states[0],
        core_orbitals=core_orbitals,
        active_orbitals=active_orbitals,
        dmrg_params=_dmrg_params(str(tmp_path), orbital_ordering=[0, 1, 2]),
    )
    with pytest.raises(ValueError, match="orbital_ordering has 3 indices"):
        CI(short_order, final_orbitals="original")(rhf).run()


def test_dmrgscf_two_orbitals(tmp_path):
    # With two sites, the wavefunction center sits at both ends of the chain, and
    # one-site sweeps are skipped
    xyz = """
    H 0.0 0.0 0.0
    H 0.0 0.0 1.0
    """
    state = State(nel=2, multiplicity=1, ms=0.0)

    system = System(xyz=xyz, basis_set="cc-pvdz", auxiliary_basis_set="cc-pvtz-jkfit")
    rhf = RHF(charge=0, e_tol=1e-12)(system)
    ci_solver = CISolver(states=state, active_orbitals=[0, 1])
    mc = MCOptimizer(ci_solver, final_orbitals="original")(rhf)
    mc.run()

    dmrg_solver = DMRGSolver(
        states=state,
        active_orbitals=[0, 1],
        dmrg_params=_dmrg_params(str(tmp_path), twosite_to_onesite=8),
    )
    dmrgscf = MCOptimizer(dmrg_solver, final_orbitals="original")(rhf)
    dmrgscf.run()

    assert dmrgscf.E_ci[0] == approx(mc.E_ci[0])


def test_dmrgscf_state_averaged_h2o_with_symmetry(tmp_path):
    # Active orbitals span the A1, B1, and B2 irreps of C2v. The DMRG-SCF iterations
    # restart from the previous, one-site MPS of each state, and the final rotation
    # to natural orbitals starts from a random MPS again.
    xyz = """
    O 0.0  0.000  0.117
    H 0.0  0.757 -0.469
    H 0.0 -0.757 -0.469
    """
    states = [
        State(nel=10, multiplicity=1, ms=0.0, symmetry=0),
        State(nel=10, multiplicity=1, ms=0.0, symmetry=2),
        State(nel=10, multiplicity=3, ms=0.0, symmetry=3),
    ]
    nroots = [2, 1, 1]
    weights = [[0.5, 0.1], [0.3], [0.1]]
    core_orbitals = [0]
    active_orbitals = [1, 2, 3, 4, 5, 6]

    system = System(
        xyz=xyz,
        basis_set="cc-pvdz",
        auxiliary_basis_set="cc-pvtz-jkfit",
        symmetry=True,
    )
    rhf = RHF(charge=0, e_tol=1e-12)(system)
    ci_solver = CISolver(
        states=states,
        nroots=nroots,
        weights=weights,
        core_orbitals=core_orbitals,
        active_orbitals=active_orbitals,
    )
    mc = MCOptimizer(ci_solver, final_orbitals="natural")(rhf)
    mc.run()

    dmrg_solver = DMRGSolver(
        states=states,
        nroots=nroots,
        weights=weights,
        core_orbitals=core_orbitals,
        active_orbitals=active_orbitals,
        dmrg_params=_dmrg_params(str(tmp_path), twosite_to_onesite=8),
    )
    dmrgscf = MCOptimizer(dmrg_solver, final_orbitals="natural")(rhf)
    dmrgscf.run()

    # Only the average energy is stationary in the orbitals, so individual roots of two
    # runs converged to the same tolerances can differ by about 1e-7
    assert dmrgscf.E_avg == approx(mc.E_avg)
    assert dmrgscf.E_ci == approx_abs(mc.E_ci, 1e-6)
    np.testing.assert_allclose(dmrg_solver.nat_occs, ci_solver.nat_occs, atol=1e-5)
    np.testing.assert_allclose(
        dmrg_solver.nat_occs_avg, ci_solver.nat_occs_avg, atol=1e-5
    )

    # Below the exact bond dimension, weighted truncation favors the root with the larger
    # weight: root 0 is far closer to exact at weight 0.9 than at 0.1
    casci_solver = CISolver(
        states=states[0],
        nroots=2,
        core_orbitals=core_orbitals,
        active_orbitals=active_orbitals,
    )
    casci = CI(casci_solver)(rhf)
    casci.run()
    errors = []
    for root_weights in ([0.9, 0.1], [0.1, 0.9]):
        small_solver = DMRGSolver(
            states=states[0],
            nroots=2,
            weights=root_weights,
            core_orbitals=core_orbitals,
            active_orbitals=active_orbitals,
            dmrg_params=DMRGParams(
                bond_dims=[8],
                noises=[1e-4] * 4 + [0.0],
                davidson_tols=[1e-12],
                n_sweeps=20,
                tol=1e-10,
                weighted_truncation=True,
            ),
        )
        small = CI(small_solver, die_if_not_converged=False)(rhf)
        small.run()
        errors.append(np.asarray(small.E_ci) - np.asarray(casci.E_ci))
    assert errors[0][0] < 0.1 * errors[1][0]


def test_dmrg_checkpoint_restart(tmp_path, monkeypatch):
    """Restart a DMRGSCF calculation with one iteration of DMRGCI"""
    xyz = """
    O 0.0  0.000  0.117
    H 0.0  0.757 -0.469
    H 0.0 -0.757 -0.469
    """
    states = [
        State(nel=10, multiplicity=1, ms=0.0),
        State(nel=10, multiplicity=3, ms=0.0),
    ]
    nroots = [2, 1]
    core_orbitals = [0]
    active_orbitals = [1, 2, 3, 4, 5, 6]
    checkpoint = tmp_path / "checkpoint"

    system = System(xyz=xyz, basis_set="cc-pvdz", auxiliary_basis_set="cc-pvtz-jkfit")
    rhf = RHF(charge=0, e_tol=1e-12)(system)

    dmrg_solver = DMRGSolver(
        states=states,
        nroots=nroots,
        core_orbitals=core_orbitals,
        active_orbitals=active_orbitals,
        dmrg_params=_dmrg_params(checkpoint=str(checkpoint)),
    )
    dmrgscf = MCOptimizer(dmrg_solver, final_orbitals="original")(rhf)
    dmrgscf.run()
    rdm = dmrgscf.make_average_rdm(2)
    rhf.mos = dmrgscf.mos.copy()
    order = dmrg_solver.sub_solvers[0]._order.copy()
    dmrg_solver.cleanup()

    # delete the scratch files to ensure restart from checkpoints
    for f in checkpoint.glob("*-GS*"):
        f.unlink()

    # set a mock on DMRGDriver's cold_start method to ensure that it's not called
    from pyblock2.driver.core import DMRGDriver

    def cold_start(*args, **kwargs):
        raise AssertionError("the restart did not load the checkpoint")

    monkeypatch.setattr(DMRGDriver, "get_random_mps", cold_start)
    restart_solver = DMRGSolver(
        states=states,
        nroots=nroots,
        core_orbitals=core_orbitals,
        active_orbitals=active_orbitals,
        dmrg_params=_dmrg_params(checkpoint=str(checkpoint), orbital_ordering=order),
    )
    restart = CI(restart_solver, final_orbitals="original")(rhf)
    restart.run()

    assert np.asarray(restart.E) == approx(np.asarray(dmrgscf.E))
    assert np.abs(restart.make_average_rdm(2) - rdm).max() < 1e-6

    with pytest.raises(ValueError, match="scratch or checkpoint"):
        _dmrg_params(scratch=str(tmp_path), checkpoint=str(checkpoint))


@pytest.mark.parametrize(
    "loc",
    [
        pytest.param(("iao", 4), marks=pytest.mark.slow),
        ("mulliken", 2),
        pytest.param(("lowdin", 2), marks=pytest.mark.slow),
    ],
)
def test_dmrgci_with_localizer(tmp_path, loc):
    # Stretched H10 chain run with DMRG at a very small bond dimension (32)
    # PM-localized active orbitals gets near exact results,
    # while the delocalized AVAS orbitals leave it far above CASCI.
    rng = np.random.default_rng(42)
    natoms = 10
    bl = 2.0
    xs = rng.uniform(low=-0.2, high=0.2, size=natoms) + np.linspace(
        0, natoms * bl + 0.0001, natoms
    )
    xyz = "".join([f"H {x} 0 0\n" for x in xs])
    system = System(
        xyz=xyz,
        basis_set="cc-pvdz",
        auxiliary_basis_set="cc-pvtz-jkfit",
        minao_basis_set="ano-r0",
    )
    rhf = RHF(charge=0)(system)
    avas = AVAS(subspace=["H(1s)"], cas=(natoms, natoms))(rhf)
    loc = Localizer(charges=loc[0], exponent=loc[1])(avas)
    state = State(system=system, charge=0, multiplicity=1, ms=0.0)
    dmrg_params = DMRGParams(
        bond_dims=[32],
        noises=[1e-4] * 4 + [1e-5] * 4 + [0.0],
        noise_type="DensityMatrix",
        davidson_tols=[1e-10],
        n_sweeps=15,
        tol=1e-8,
        iprint=0,
        scratch=str(tmp_path),
    )
    # CASCI(10,10) with CISolver
    E_casci = -4.926776354479

    loc_solver = DMRGSolver(states=state, dmrg_params=dmrg_params)
    dmrg_loc = CI(loc_solver)(loc)
    dmrg_loc.run()
    assert dmrg_loc.E == approx_abs(E_casci, 5e-6)

    # The delocalized run won't converge to tol at this bond dimension
    deloc_solver = DMRGSolver(states=state, dmrg_params=dmrg_params)
    dmrg_deloc = CI(deloc_solver, die_if_not_converged=False)(avas)
    dmrg_deloc.run()

    assert dmrg_deloc.E != approx_abs(E_casci, 5e-6)


@pytest.mark.slow
def test_dmrgscf_with_localizer(tmp_path):
    rng = np.random.default_rng(42)
    natoms = 10
    bl = 2.0
    xs = rng.uniform(low=-0.2, high=0.2, size=natoms) + np.linspace(
        0, natoms * bl + 0.0001, natoms
    )
    xyz = "".join([f"H {x} 0 0\n" for x in xs])
    system = System(
        xyz=xyz,
        basis_set="cc-pvdz",
        auxiliary_basis_set="cc-pvtz-jkfit",
        minao_basis_set="ano-r0",
    )
    rhf = RHF(charge=0)(system)
    avas = AVAS(subspace=["H(1s)"], cas=(natoms, natoms))(rhf)
    loc = Localizer(charges="mulliken", exponent=2)(avas)
    state = State(system=system, charge=0, multiplicity=1, ms=0.0)
    dmrg_params = DMRGParams(
        bond_dims=[32],
        noises=[1e-4] * 4 + [1e-5] * 4 + [0.0],
        noise_type="DensityMatrix",
        davidson_tols=[1e-10],
        n_sweeps=15,
        tol=1e-8,
        iprint=0,
        scratch=str(tmp_path),
    )
    # CASSCF(10,10) with CISolver
    E_casscf = -5.0554516884

    loc_solver = DMRGSolver(states=state, dmrg_params=dmrg_params)
    dmrg_loc = MCOptimizer(loc_solver, final_orbitals="original")(loc)
    dmrg_loc.run()
    assert dmrg_loc.E == approx_abs(E_casscf, 5e-6)

    # The delocalized run won't converge to tol at this bond dimension
    deloc_solver = DMRGSolver(states=state, dmrg_params=dmrg_params)
    dmrg_deloc = MCOptimizer(
        deloc_solver,
        die_if_not_converged=False,
        maxiter=10,
        final_orbitals="original",
    )(avas)
    dmrg_deloc.run()

    assert dmrg_deloc.E != approx_abs(E_casscf, 5e-6)
