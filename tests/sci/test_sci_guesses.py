import pytest

from forte2 import (
    CI,
    RHF,
    DavidsonLiuParams,
    RelSelectedCISolver,
    SelectedCIParams,
    SelectedCISolver,
    SpinorUpcaster,
    State,
    System,
)
from forte2.helpers.comparisons import approx
from forte2.lib.det import Determinant


def _hf_rhf():
    xyz = """
    H 0.0 0.0 0.0
    F 0.0 0.0 2.0
    """
    system = System(
        xyz=xyz, basis_set="cc-pVDZ", auxiliary_basis_set="cc-pVTZ-JKFIT", unit="bohr"
    )
    return RHF(charge=0, e_tol=1e-12)(system)


def test_sci_guesses():
    """Selected CI started from CI vectors, whose determinants make up the initial space,
    or from guess determinants."""
    rhf = _hf_rhf()
    singlet = State(nel=10, multiplicity=1, ms=0.0)
    core = [0]
    active = [1, 2, 3, 4, 5, 6]
    sci_params = SelectedCIParams(var_threshold=1e-12, pt2_threshold=0.0)

    # the singlet ground state and pi -> sigma* pair, at the CASCI limit
    ref_solver = SelectedCISolver(
        states=singlet,
        nroots=3,
        core_orbitals=core,
        active_orbitals=active,
        sci_params=sci_params,
    )
    ref = CI(ref_solver)(rhf)
    ref.run()
    assert ref.E_ci == approx([-100.019788438077, -99.687583941414, -99.687583941414])

    ndet = ref_solver.sub_solvers[0].ndet
    restart_solver = SelectedCISolver(
        states=singlet,
        nroots=3,
        core_orbitals=core,
        active_orbitals=active,
        sci_params=sci_params,
        ci_vector_guess=ref_solver.get_top_determinants(n=ndet),
    )
    restart = CI(restart_solver)(rhf)
    restart.run()
    assert restart_solver.sub_solvers[0].guess_energies == approx(ref.E_ci)
    assert restart.E_ci == approx(ref.E_ci)

    # truncated guesses are not normalized, and seed only part of the final space
    truncated_solver = SelectedCISolver(
        states=singlet,
        nroots=3,
        core_orbitals=core,
        active_orbitals=active,
        sci_params=sci_params,
        ci_vector_guess=ref_solver.get_top_determinants(n=10),
    )
    truncated = CI(truncated_solver)(rhf)
    truncated.run()
    assert truncated.E_ci == approx(ref.E_ci)

    # one guess vector per root, from one candidate configuration
    single_guess = DavidsonLiuParams(guess_per_root=1, ndets_per_guess=1)
    # the RHF determinant alone gives the RHF energy
    basis_solver = SelectedCISolver(
        states=singlet,
        core_orbitals=core,
        active_orbitals=active,
        sci_params=sci_params,
        guess_dets=[Determinant("222200")],
    )
    CI(basis_solver)(rhf).run()
    assert basis_solver.sub_solvers[0].guess_energies[0] == approx(rhf.E)
    # the pi_y^2 -> sigma*^2 determinant is higher in energy, so narrowing drops it
    narrowed_solver = SelectedCISolver(
        states=singlet,
        core_orbitals=core,
        active_orbitals=active,
        sci_params=sci_params,
        davidson_liu_params=single_guess,
        guess_dets=[Determinant("222200"), Determinant("222020")],
    )
    CI(narrowed_solver)(rhf).run()
    assert narrowed_solver.sub_solvers[0].guess_energies[0] == approx(rhf.E)
    # pinned, it stays, and its coupling lowers the guess energy
    pinned_solver = SelectedCISolver(
        states=singlet,
        core_orbitals=core,
        active_orbitals=active,
        sci_params=sci_params,
        davidson_liu_params=single_guess,
        guess_dets=[Determinant("222200")],
        pinned_guess_dets=[Determinant("222020")],
    )
    pinned = CI(pinned_solver)(rhf)
    pinned.run()
    assert pinned_solver.sub_solvers[0].guess_energies[0] < rhf.E - 1e-5
    assert pinned.E_ci[0] == approx(ref.E_ci[0])


@pytest.fixture
def h2():
    system = System(
        xyz="H 0 0 -0.7\nH 0 0 0.7",
        unit="bohr",
        basis_set="sto-6g",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        symmetry=True,
    )
    rhf = RHF(charge=0)(system)
    rhf.run()
    assert rhf.mos.irrep_indices[0][0] != rhf.mos.irrep_indices[0][1]
    return rhf


@pytest.mark.parametrize(
    "option", ["ci_vector_guess", "guess_dets", "pinned_guess_dets"]
)
def test_sci_rejects_wrong_irrep(h2, option):
    """The open-shell determinant belongs to a different irrep from the ground state."""
    d = Determinant("ab")
    guess = [[(d, 1.0)]] if option == "ci_vector_guess" else [d]
    solver = SelectedCISolver(
        states=State(nel=2, multiplicity=1, ms=0.0, symmetry=0),
        active_orbitals=2,
        sci_params=SelectedCIParams(guess_occ_window=1, guess_vir_window=1),
        **{option: guess},
    )
    with pytest.raises(ValueError, match=f"{option}.*irrep"):
        CI(solver)(h2).run()


def test_sci_automatic_guess_respects_irrep(h2):
    """Automatic guesses for the excited singlet must exclude the lower ground state."""
    g, u = h2.mos.irrep_indices[0]

    def guess_energy(dets):
        solver = SelectedCISolver(
            states=State(nel=2, multiplicity=1, ms=0.0, symmetry=g ^ u),
            active_orbitals=2,
            sci_params=SelectedCIParams(guess_occ_window=1, guess_vir_window=1),
            guess_dets=dets,
        )
        CI(solver)(h2).run()
        return solver.sub_solvers[0].guess_energies[0]

    assert guess_energy(None) == approx(guess_energy([Determinant("ab")]))


def test_sci_pinned_and_duplicate_candidates(h2):
    """Pins and repeats must leave room for the higher-energy determinant."""
    ground, excited = Determinant("20"), Determinant("02")

    def guess_energy(candidates, limit, pinned=None):
        solver = SelectedCISolver(
            states=State(nel=2, multiplicity=1, ms=0.0),
            active_orbitals=2,
            guess_dets=candidates,
            pinned_guess_dets=pinned,
            davidson_liu_params=DavidsonLiuParams(
                guess_per_root=1, ndets_per_guess=limit
            ),
        )
        CI(solver)(h2).run()
        return solver.sub_solvers[0].guess_energies[0]

    reference = guess_energy([ground, excited], 2)
    assert reference < h2.E - 1e-5
    assert guess_energy([ground, excited], 1, [ground]) == approx(reference)
    assert guess_energy([ground, ground, excited], 2) == approx(reference)


@pytest.mark.parametrize("limits", [{"gas_min": [0, 0]}, {"gas_max": [2, 0]}])
def test_sci_rejects_extra_gas_limits(h2, limits):
    solver = SelectedCISolver(
        states=State(nel=2, multiplicity=1, ms=0.0, **limits),
        active_orbitals=[0, 1],
        sci_params=SelectedCIParams(guess_occ_window=1, guess_vir_window=1),
    )
    with pytest.raises(ValueError, match="More GAS occupation limits"):
        CI(solver)(h2).run()


def test_sci_empty_automatic_gas_guess_keeps_pins(h2):
    """The only automatic candidate is the forbidden Hartree-Fock determinant."""
    excited = Determinant("02")
    solver = SelectedCISolver(
        states=State(nel=2, multiplicity=1, ms=0.0, gas_max=[0]),
        active_orbitals=[[0], [1]],
        pinned_guess_dets=[excited],
        sci_params=SelectedCIParams(guess_occ_window=0, guess_vir_window=0),
    )
    CI(solver)(h2).run()
    assert list(solver.sub_solvers[0].dets) == [excited]


@pytest.mark.parametrize("window", [0, 1])
def test_sci_automatic_guess_too_small(h2, window):
    # A zero window gives only the HF determinant. The two open-shell determinants
    # in the excited irrep also span just one singlet after spin projection.
    g, u = h2.mos.irrep_indices[0]
    solver = SelectedCISolver(
        states=State(nel=2, multiplicity=1, ms=0.0, symmetry=g ^ u if window else 0),
        active_orbitals=2,
        nroots=2,
        sci_params=SelectedCIParams(guess_occ_window=window, guess_vir_window=window),
    )
    with pytest.raises(ValueError, match="fewer than the 2 roots"):
        CI(solver)(h2).run()


def test_rel_sci_guesses():
    """Relativistic selected CI restarted from guesses with complex coefficients."""
    rhf = _hf_rhf()
    # one upcaster for every solver, so that they all see the same spinor phases
    spinors = SpinorUpcaster(apply_random_phase=True)(rhf)

    # the default guess windows give fewer guess determinants than roots
    wide_sci_params = SelectedCIParams(
        var_threshold=1e-12,
        pt2_threshold=0.0,
        guess_occ_window=4,
        guess_vir_window=4,
    )
    # the ground state and the six components of the pi -> sigma* triplet pair
    ref_solver = RelSelectedCISolver(
        nel=10,
        nroots=7,
        core_orbitals=2,
        active_orbitals=12,
        sci_params=wide_sci_params,
    )
    ref = CI(ref_solver)(spinors)
    ref.run()
    assert ref.E_ci == approx([-100.019788438077] + [-99.705264582881] * 6)

    # the initial space is the guess determinants alone, so the windows don't matter
    ndet = ref_solver.sub_solvers[0].ndet
    sci_params = SelectedCIParams(var_threshold=1e-12, pt2_threshold=0.0)
    restart_solver = RelSelectedCISolver(
        nel=10,
        nroots=7,
        core_orbitals=2,
        active_orbitals=12,
        sci_params=sci_params,
        ci_vector_guess=ref_solver.get_top_determinants(n=ndet),
    )
    restart = CI(restart_solver)(spinors)
    restart.run()
    assert restart_solver.sub_solvers[0].guess_energies == approx(ref.E_ci)
    assert restart.E_ci == approx(ref.E_ci)

    # truncated guesses are not normalized, and seed only part of the final space
    truncated_solver = RelSelectedCISolver(
        nel=10,
        nroots=7,
        core_orbitals=2,
        active_orbitals=12,
        sci_params=sci_params,
        ci_vector_guess=ref_solver.get_top_determinants(n=10),
    )
    truncated = CI(truncated_solver)(spinors)
    truncated.run()
    assert truncated.E_ci == approx(ref.E_ci)
