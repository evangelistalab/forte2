import pytest

from forte2 import CI, CISolver, RHF, State, System
from forte2.helpers.comparisons import approx
from forte2.system.build_basis import BSE_AVAILABLE
from forte2.base_classes import CIParams, DavidsonLiuParams


def test_gasci_rhf_knowles_handy_with_symmetry():
    system = System(
        xyz="H 0 0 0\nH 0 0 1.4",
        unit="bohr",
        basis_set="cc-pVDZ",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        symmetry=True,
    )
    rhf = RHF(charge=0, e_tol=1e-12)(system).run()

    # The two orbitals in the first GAS have different irreps, but either can be doubly occupied.
    assert rhf.mos.irrep_indices[0][0] != rhf.mos.irrep_indices[0][1]
    energies = []
    for algorithm in ("exact", "kh"):
        ci = CI(
            CISolver(
                states=State(
                    nel=2, multiplicity=1, ms=0.0, gas_min=[2, 0], gas_max=[2, 0]
                ),
                active_orbitals=[[0, 1], [2]],
                ci_params=CIParams(ci_algorithm=algorithm),
            )
        )(rhf).run()
        energies.append(ci.E_ci[0])

    assert energies[0] == approx(-1.131454012199)
    assert energies[1] == approx(energies[0])


def test_ci_rejects_unusable_target_irrep():
    system = System(
        xyz="H 0 0 0\nH 0 0 1.4",
        unit="bohr",
        basis_set="sto-6g",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        symmetry=True,
    )
    rhf = RHF(charge=0)(system).run()
    assert rhf.mos.irrep_indices[0][0] == 0

    ci = CISolver(
        states=State(nel=2, multiplicity=1, ms=0.0, symmetry=1),
        active_orbitals=[0],
    )(rhf)
    with pytest.raises(ValueError, match="No determinants could be generated"):
        ci.run()

    ci = CISolver(
        states=State(nel=2, multiplicity=1, ms=0.0, symmetry=8),
        active_orbitals=[0],
    )(rhf)
    with pytest.raises(ValueError, match="not an irrep index of D2H"):
        ci.run()


def test_gasci_rhf_1():
    xyz = f"""
    H 0.0 0.0 0.0
    H 0.0 0.0 {0.529177210903 * 2}
    """

    system = System(xyz=xyz, basis_set="sto-6g", auxiliary_basis_set="cc-pVTZ-JKFIT")

    rhf = RHF(charge=0, e_tol=1e-12)(system)
    ci = CI(
        CISolver(
            active_orbitals=[[0], [1]],
            states=State(nel=2, multiplicity=1, ms=0.0, gas_min=[0], gas_max=[2]),
            davidson_liu_params=DavidsonLiuParams(e_tol=1e-12),
        )
    )(rhf)
    ci.run()

    assert rhf.E == approx(-1.05643120731551)
    assert ci.E_ci[0] == approx(-1.096071975854)


def test_gasci_rhf_2():
    xyz = f"""
    H 0.0 0.0 0.0
    H 0.0 0.0 {0.529177210903 * 2}
    """

    system = System(xyz=xyz, basis_set="cc-pVDZ", auxiliary_basis_set="cc-pVTZ-JKFIT")

    rhf = RHF(charge=0, e_tol=1e-12)(system)
    ci = CI(
        CISolver(
            active_orbitals=[[0], [1]],
            states=State(nel=2, multiplicity=1, ms=0.0, gas_min=[1, 0], gas_max=[2, 1]),
            nroots=2,
        )
    )(rhf)
    ci.run()

    assert rhf.E == approx(-1.089283671174)
    assert ci.E_ci[0] == approx(-1.089283671174)
    # TODO: Add assertion for second root when the one below is externally verified
    # assert ci.E_ci[1] == approx(-0.671622137375)


@pytest.mark.skipif(not BSE_AVAILABLE, reason="Basis set exchange is not available")
def test_gasci_rhf_3():
    xyz = """
    H  0.000000000000  0.000000000000 -0.375000000000
    H  0.000000000000  0.000000000000  0.375000000000
    """

    system = System(
        xyz=xyz,
        basis_set="sto-6g",
        auxiliary_basis_set="def2-universal-jkfit",
    )

    rhf = RHF(charge=0, e_tol=1e-12)(system)
    ci = CI(
        CISolver(
            active_orbitals=[[0], [1]],
            states=State(nel=2, multiplicity=1, ms=0.0, gas_min=[0, 0], gas_max=[2, 2]),
        )
    )(rhf)
    ci.run()

    assert rhf.E == approx(-1.124751148359)
    assert ci.E_ci[0] == approx(-1.1457634621)


def test_gasci_rhf_4():
    xyz = """
    O  0.000000000000  0.000000000000 -0.069592187400
    H  0.000000000000 -0.783151105291  0.552239257834
    H  0.000000000000  0.783151105291  0.552239257834
    """

    system = System(
        xyz=xyz, basis_set="cc-pvdz", auxiliary_basis_set="def2-universal-jkfit"
    )

    rhf = RHF(charge=0, e_tol=1e-12, d_tol=1e-8)(system)
    ci = CI(
        CISolver(
            active_orbitals=[[0, 1, 2, 3, 4], [5, 6]],
            states=State(
                nel=10, multiplicity=1, ms=0.0, gas_min=[6, 0], gas_max=[10, 4]
            ),
            davidson_liu_params=DavidsonLiuParams(e_tol=1e-12),
        )
    )(rhf)
    ci.run()

    assert rhf.E == approx(-76.02146209548764)
    assert ci.E_ci[0] == approx(-76.029447292783)


def test_gasci_rhf_5():
    xyz = """
    O  0.000000000000  0.000000000000 -0.069592187400
    H  0.000000000000 -0.783151105291  0.552239257834
    H  0.000000000000  0.783151105291  0.552239257834
    """

    system = System(
        xyz=xyz, basis_set="cc-pvdz", auxiliary_basis_set="def2-universal-jkfit"
    )

    rhf = RHF(charge=0, e_tol=1e-14, d_tol=1e-8)(system)
    ci = CI(
        CISolver(
            active_orbitals=[[0], [1, 2, 3, 4, 5, 6]],
            states=State(nel=10, multiplicity=1, ms=0.0, gas_min=[0], gas_max=[1]),
            davidson_liu_params=DavidsonLiuParams(e_tol=1e-14),
        )
    )(rhf)
    ci.run()

    assert rhf.E == approx(-76.02146209548764)
    assert ci.E_ci[0] == approx(-55.819535370117)


def test_gasci_rhf_6():
    xyz = """
    H 0.0 0.0 0.0
    F 0.0 0.0 1.0
    """

    system = System(
        xyz=xyz, basis_set="cc-pvdz", auxiliary_basis_set="def2-universal-jkfit"
    )

    rhf = RHF(charge=0, e_tol=1e-12, d_tol=1e-8)(system)
    ci = CI(
        CISolver(
            active_orbitals=(3, 4, 3),
            states=State(
                nel=10, multiplicity=1, ms=0.0, gas_min=[4, 0, 0], gas_max=[6, 8, 2]
            ),
        )
    )(rhf)
    ci.run()

    assert rhf.E == approx(-100.00984797870581)
    assert ci.E_ci[0] == approx(-100.088791333620)


def test_gasci_rhf_7():
    xyz = """
    O  0.000000000000  0.000000000000 -0.069592187400
    H  0.000000000000 -0.783151105291  0.552239257834
    H  0.000000000000  0.783151105291  0.552239257834
    """

    system = System(
        xyz=xyz, basis_set="cc-pvdz", auxiliary_basis_set="def2-universal-jkfit"
    )

    rhf = RHF(charge=0, e_tol=1e-12, d_tol=1e-8)(system)
    ci = CI(
        CISolver(
            active_orbitals=[[0], [1, 2, 3, 4, 5, 6]],
            states=State(nel=10, multiplicity=1, ms=0.0, gas_min=[1], gas_max=[1]),
            nroots=2,
            davidson_liu_params=DavidsonLiuParams(e_tol=1e-12),
        )
    )(rhf)
    ci.run()

    assert rhf.E == approx(-76.02146209548764)
    assert ci.E_ci[0] == approx(-55.818614251158)
    assert ci.E_ci[1] == approx(-55.740542172622)


def test_gasci_rhf_8():
    xyz = """
    O  0.000000000000  0.000000000000 -0.069592187400
    H  0.000000000000 -0.783151105291  0.552239257834
    H  0.000000000000  0.783151105291  0.552239257834
    """

    system = System(
        xyz=xyz, basis_set="sto-6g", auxiliary_basis_set="def2-universal-jkfit"
    )

    rhf = RHF(charge=0, e_tol=1e-12, d_tol=1e-8)(system)
    ci = CI(
        CISolver(
            active_orbitals=[[0], [1, 2, 3, 4, 5, 6]],
            states=State(nel=10, multiplicity=1, ms=0.0, gas_min=[1], gas_max=[1]),
            nroots=2,
            davidson_liu_params=DavidsonLiuParams(e_tol=1e-12),
        )
    )(rhf)
    ci.run()

    assert rhf.E == approx(-75.68026686304654)
    assert ci.E_ci[0] == approx(-55.598443621487)
    assert ci.E_ci[1] == approx(-55.526088426266)


def test_gasci_rhf_9():
    erhf = -76.05702512779526
    eci = -76.063385164755

    xyz = """
    O   0.0000000000  -0.0000000000  -0.0662628033
    H   0.0000000000  -0.7540256101   0.5259060578
    H  -0.0000000000   0.7530256101   0.5260060578
    """

    system = System(
        xyz=xyz, basis_set="cc-pVTZ", auxiliary_basis_set="def2-universal-jkfit"
    )

    rhf = RHF(charge=0, e_tol=1e-12, d_tol=1e-12)(system)

    ci = CI(
        CISolver(
            states=State(nel=10, multiplicity=1, ms=0.0, gas_min=[3], gas_max=[6]),
            core_orbitals=[0, 1],
            active_orbitals=[[2, 3, 4], [5, 6, 7]],
            davidson_liu_params=DavidsonLiuParams(e_tol=1e-12),
        )
    )(rhf)
    ci.run()

    assert rhf.E == approx(erhf)
    assert ci.E_ci[0] == approx(eci)


def test_gasci_rhf_10():
    erhf = -76.05702512779526
    eci = -76.0650697375

    xyz = """
    O   0.0000000000  -0.0000000000  -0.0662628033
    H   0.0000000000  -0.7540256101   0.5259060578
    H  -0.0000000000   0.7530256101   0.5260060578
    """

    system = System(
        xyz=xyz, basis_set="cc-pVTZ", auxiliary_basis_set="def2-universal-jkfit"
    )

    rhf = RHF(charge=0, e_tol=1e-12, d_tol=1e-6)(system)

    ci = CI(
        CISolver(
            states=State(nel=10, multiplicity=1, ms=0.0, gas_min=[4], gas_max=[8]),
            core_orbitals=[0],
            active_orbitals=[[1, 2, 3, 4], [5, 6, 7]],
            davidson_liu_params=DavidsonLiuParams(e_tol=1e-10),
        )
    )(rhf)
    ci.run()

    assert rhf.E == approx(erhf)
    assert ci.E_ci[0] == approx(eci)


def test_gasci_rhf_11():
    erhf = -76.05702512779526
    eci = -76.0650697375

    xyz = """
    O   0.0000000000  -0.0000000000  -0.0662628033
    H   0.0000000000  -0.7540256101   0.5259060578
    H  -0.0000000000   0.7530256101   0.5260060578
    """

    system = System(
        xyz=xyz, basis_set="cc-pVTZ", auxiliary_basis_set="def2-universal-jkfit"
    )

    rhf = RHF(charge=0, e_tol=1e-12, d_tol=1e-6)(system)

    ci = CI(
        CISolver(
            states=State(nel=10, multiplicity=1, ms=0.0, gas_min=[4], gas_max=[8]),
            core_orbitals=[0],
            active_orbitals=[[1, 2, 3, 4], [5, 6, 7]],
            davidson_liu_params=DavidsonLiuParams(e_tol=1e-10),
            ci_params=CIParams(ci_algorithm="kh"),
        )
    )(rhf)
    ci.run()

    assert rhf.E == approx(erhf)
    assert ci.E_ci[0] == approx(eci)


@pytest.mark.parametrize("alg", ["kh", "hz", "exact"])
def test_gasci_rhf_empty_gas_h2(alg):
    system = System(
        xyz="H 0.0 0.0 0.0\nH 0.0 0.0 1.4",
        basis_set="aug-cc-pvtz",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
        unit="bohr",
    )
    scf = RHF(charge=0)(system)
    scf.run()
    ci_solver = CISolver(
        State(nel=2, multiplicity=1, ms=0.0, gas_min=[0, 0], gas_max=[2, 0]),
        active_orbitals=[[0, 1, 2], [3, 4]],
        ci_params=CIParams(ci_algorithm=alg),
    )
    ci = CI(ci_solver)(scf)
    ci.run()
    assert ci.E_ci[0] == approx(-1.1330715346)
