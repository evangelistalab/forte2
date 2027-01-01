import numpy as np

from forte2 import RHF, System
from forte2.orbitals.orbital_charges import IAO, LowdinCharges, MullikenCharges
from forte2.props.props import iao_partial_charge, mulliken_population
from forte2.helpers.comparisons import approx


def test_iao_hcn():
    # geometry from cccbdb
    xyz = """
    C 0 0 0
    H 0 0 1.0640
    N 0 0 -1.1560
    """

    system = System(xyz=xyz, basis_set="cc-pVTZ", auxiliary_basis_set="cc-pVTZ-JKFIT")
    rhf = RHF(charge=0, e_tol=1e-12)(system)
    rhf.run()
    C_occ = rhf.C[0][:, :7]
    iao = IAO(system, C_occ)
    g1_sf_iao = iao.make_sf_1rdm(2 * rhf.D[0])
    _, charges = iao_partial_charge(system, g1_sf_iao)

    assert charges == approx(
        [-0.007844869262523702, 0.21755558427361243, -0.2097107150110915]
    )
    assert iao.charge_matrices(C_occ).sum(axis=0) == approx(np.eye(7))
    assert np.allclose(IAO.from_mos(system, rhf.mos).C_iao, iao.C_iao)

    # IAOs built from the orbital basis itself are the Lowdin orthogonalized AOs
    iao_b1 = IAO(system, C_occ, minao_basis=system.basis)
    lowdin = LowdinCharges(system)
    assert iao_b1.charge_matrices(C_occ) == approx(lowdin.charge_matrices(C_occ))
    g1_b1 = iao_b1.make_sf_1rdm(2 * rhf.D[0])
    _, charges_b1 = iao_partial_charge(system, g1_b1, minao_basis=system.basis)
    populations = 2 * np.einsum("aii->a", lowdin.charge_matrices(C_occ))
    assert charges_b1 == approx(system.atomic_charges - populations)

    mulliken = MullikenCharges(system)
    populations = 2 * np.einsum("aii->a", mulliken.charge_matrices(C_occ))
    _, reference = mulliken_population(system, 2 * rhf.D[0])
    assert system.atomic_charges - populations == approx(reference)


def test_iao_ch4():
    # geometry from cccbdb
    xyz = """
    C	0.0000	0.0000	0.0000
    H	0.6276	0.6276	0.6276
    H	0.6276	-0.6276	-0.6276
    H	-0.6276	0.6276	-0.6276
    H	-0.6276	-0.6276	0.6276
    """

    system = System(xyz=xyz, basis_set="cc-pVTZ", auxiliary_basis_set="cc-pVTZ-JKFIT")
    rhf = RHF(charge=0, e_tol=1e-12)(system)
    rhf.run()
    C_occ = rhf.C[0][:, : rhf.ndocc]
    iao = IAO(system, C_occ)
    g1_sf_iao = iao.make_sf_1rdm(2 * rhf.D[0])
    _, charges = iao_partial_charge(system, g1_sf_iao)
    assert charges == approx(
        [
            -0.5280212871620078,
            0.13200532179051516,
            0.13200532179051516,
            0.13200532179051516,
            0.13200532179051516,
        ]
    )
