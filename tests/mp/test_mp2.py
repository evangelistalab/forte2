import numpy as np
import pytest

from forte2 import System
from forte2.jkbuilder.mointegrals import RestrictedMOIntegrals
from forte2.scf import RHF, ROHF, UHF
from forte2.helpers.comparisons import approx
from forte2.mp import RMP2, ROMP2, UMP2


def assert_uhf_rdm_invariants(mp2, na, nb, overlap):
    gamma1_a, gamma1_b = mp2.make_rdm(order=1, spin_type="sd")
    gamma1_ao_a, gamma1_ao_b = mp2.make_rdm(order=1, spin_type="sd", ao_repr=True)
    gamma1_sf = mp2.make_rdm(order=1, spin_type="sf")
    gamma2_aa, gamma2_ab, gamma2_bb = mp2.make_rdm(
        order=2, spin_type="sd", ao_repr=True
    )
    gamma2_sf = mp2.make_rdm(order=2, spin_type="sf")

    assert np.trace(gamma1_a) == approx(na)
    assert np.trace(gamma1_b) == approx(nb)
    assert np.einsum("pq,qp->", gamma1_ao_a, overlap) == approx(na)
    assert np.einsum("pq,qp->", gamma1_ao_b, overlap) == approx(nb)
    assert np.allclose(gamma1_sf, gamma1_ao_a + gamma1_ao_b, atol=1e-12)

    assert np.max(np.abs(gamma1_a - gamma1_a.T)) == approx(0.0)
    assert np.max(np.abs(gamma1_b - gamma1_b.T)) == approx(0.0)
    assert np.max(np.abs(gamma1_sf - gamma1_sf.T)) == approx(0.0)

    gamma2_sf_from_sd = (
        gamma2_aa + gamma2_bb + gamma2_ab + gamma2_ab.transpose(1, 0, 3, 2)
    )
    assert np.allclose(gamma2_sf, gamma2_sf_from_sd, atol=1e-10)
    assert np.max(np.abs(gamma2_sf - gamma2_sf.transpose(1, 0, 3, 2))) == approx(0.0)
    assert np.max(np.abs(gamma2_sf - gamma2_sf.transpose(2, 3, 0, 1))) == approx(0.0)


def assert_t2_not_stored(mp2):
    assert getattr(mp2, "t2", None) is None
    assert getattr(mp2, "t2_a", None) is None
    assert getattr(mp2, "t2_b", None) is None
    assert getattr(mp2, "t2_ab", None) is None


def assert_mp2_method_contract(mp2):
    assert mp2.E == approx(mp2.E_total)
    assert mp2.provides == {"system", "mos"}


def test_mp2():
    # reference values from Psi4 using the cc-pVQZ basis set and the cc-pVQZ-JKFIT auxiliary basis set

    energy_scf = -76.0614664072629836
    energy_mp2 = -76.3710978841482984

    xyz = """
    O            0.000000000000     0.000000000000    -0.061664597388
    H            0.000000000000    -0.711620616369     0.489330954643
    H            0.000000000000     0.711620616369     0.489330954643
    """

    system = System(xyz=xyz, basis_set="cc-pVQZ", auxiliary_basis_set="cc-pVQZ-JKFIT")

    scf = RHF(charge=0)(system)
    scf.run()

    assert scf.E == approx(energy_scf)

    jkbuilder = system.fock_builder
    nocc = scf.na
    nvir = scf.nbf - nocc
    Co = scf.C[0][:, :nocc]
    Cv = scf.C[0][:, nocc:]
    V = jkbuilder.two_electron_integrals_gen_block(Co, Co, Cv, Cv)
    epso = scf.eps[0][:nocc]
    epsv = scf.eps[0][nocc:]

    # Compute the MP2 energy
    Emp2 = scf.E
    for i in range(nocc):
        for j in range(nocc):
            for a in range(nvir):
                for b in range(nvir):
                    den = 1.0 / (epso[i] + epso[j] - epsv[a] - epsv[b])
                    Emp2 += V[i, j, a, b] * (2 * V[i, j, a, b] - V[i, j, b, a]) * den

    assert Emp2 == approx(energy_mp2)


# The large-basis RHF and UHF reference energies use PySCF with cc-pVQZ/cc-pVQZ-JKFIT.


def test_rhf_mp2():
    xyz = """
    O            0.000000000000     0.000000000000    -0.061664597388
    H            0.000000000000    -0.711620616369     0.489330954643
    H            0.000000000000     0.711620616369     0.489330954643
    """
    # Keep the full MO-basis 2-RDM and integral tensors small; the cc-pVQZ
    # energy is validated separately in test_mp2.
    system = System(xyz=xyz, basis_set="cc-pVDZ", auxiliary_basis_set="cc-pVTZ-JKFIT")
    scf = RHF(charge=0)(system)
    mp2 = RMP2(store_t2=True)(scf)
    mp2.run()

    g1 = mp2.make_rdm(order=1, spin_type="sf")
    g2 = mp2.make_rdm(order=2, spin_type="sf")

    moints = RestrictedMOIntegrals(system, scf.C[0], list(range(scf.nmo)))
    Ecore = moints.E
    H = moints.H
    V = moints.V

    mp2_rdm_E = mp2.energy_given_rdms(Ecore, H, V, g1, g2)

    assert mp2_rdm_E == approx(mp2.E_total)
    assert_mp2_method_contract(mp2)


def test_rhf_mp2_1rdm_does_not_store_t2():
    erhf = -76.0614664072629
    emp2 = -76.3710978833093
    xyz = """
    O            0.000000000000     0.000000000000    -0.061664597388
    H            0.000000000000    -0.711620616369     0.489330954643
    H            0.000000000000     0.711620616369     0.489330954643
    """
    system = System(xyz=xyz, basis_set="cc-pVQZ", auxiliary_basis_set="cc-pVQZ-JKFIT")

    scf = RHF(charge=0)(system)
    mp2 = RMP2(store_t2=False)(scf)
    mp2.run()

    g1 = mp2.make_rdm(order=1, spin_type="sf")

    assert scf.E == approx(erhf)
    assert mp2.E_total == approx(emp2)
    assert np.trace(g1) == approx(scf.na + scf.nb)
    assert_t2_not_stored(mp2)


def test_rhf_mp2_rdms_do_not_require_stored_t2():
    xyz = """
    H  0.0  0.0  0.0
    H  0.0  0.0  0.74
    """
    system = System(
        xyz=xyz,
        basis_set="cc-pVDZ",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
    )
    scf = RHF(charge=0)(system)

    stored = RMP2(store_t2=True)(scf)
    stored.run()
    local = RMP2(store_t2=False)(scf)
    local.run()

    gamma1_stored = stored.make_rdm(order=1, spin_type="sf")
    gamma1_local = local.make_rdm(order=1, spin_type="sf")
    gamma2_stored = stored.make_rdm(order=2, spin_type="sf")
    gamma2_local = local.make_rdm(order=2, spin_type="sf")

    assert local.E_total == approx(stored.E_total)
    assert np.allclose(gamma1_local, gamma1_stored, atol=1e-12)
    assert np.allclose(gamma2_local, gamma2_stored, atol=1e-12)
    assert_t2_not_stored(local)

    C = scf.C[0]
    assert np.allclose(
        stored.make_rdm(1, spin_type="spin_free", ao_repr=True),
        C @ gamma1_stored @ C.T,
    )
    for builder in (stored.make_rdm, stored.make_cumulant):
        mo_density = builder(2, spin_type="sf", ao_repr=False)
        expected_ao = np.einsum(
            "pi,qj,rk,sl,ijkl->pqrs", C, C, C, C, mo_density, optimize=True
        )
        assert np.allclose(builder(2, spin_type="sf", ao_repr=True), expected_ao)


def test_mp2_density_request_validation():
    restricted = RMP2()
    with pytest.raises(ValueError, match="spin_type"):
        restricted.make_rdm(1, spin_type="sd")
    with pytest.raises(ValueError, match="RDM order"):
        restricted.make_rdm(3, spin_type="sf")
    with pytest.raises(ValueError, match="cumulant order"):
        restricted.make_cumulant(1, spin_type="sf")
    with pytest.raises(RuntimeError, match="Run MP2"):
        restricted.make_rdm(1, spin_type="sf")


def test_h4_rhf_mp2():
    erhf = -1.998839903161
    emp2 = -2.0915387810627
    xyz = """
  H   -2.7270878    1.9884277    1.0000000
  H   -1.8074993    2.0159410    -1.0000000
  H   -1.8213175    1.0960448    0.0000000
  H   -2.7409060    1.0685315    0.0000000
    """
    system = System(xyz=xyz, basis_set="cc-pVQZ", auxiliary_basis_set="cc-pVQZ-JKFIT")
    scf = RHF(charge=0)(system)
    mp2 = RMP2()(scf)
    mp2.run()

    assert scf.E == approx(erhf)
    assert mp2.E_total == approx(emp2)


def test_singlet_rohf_mp2():
    erohf = -76.061466407194
    emp2 = -76.37109788330923
    xyz = """
    O            0.000000000000     0.000000000000    -0.061664597388
    H            0.000000000000    -0.711620616369     0.489330954643
    H            0.000000000000     0.711620616369     0.489330954643
    """
    system = System(xyz=xyz, basis_set="cc-pVQZ", auxiliary_basis_set="cc-pVQZ-JKFIT")

    scf = ROHF(charge=0, ms=0)(system)
    mp2 = ROMP2()(scf)
    mp2.run()

    assert scf.E == approx(erohf)
    assert mp2.E_total == approx(emp2)


def test_sd_sf_cumulants():
    xyz = """
    O            0.000000000000     0.000000000000    -0.061664597388
    H            0.000000000000    -0.711620616369     0.489330954643
    H            0.000000000000     0.711620616369     0.489330954643
    """
    # The spin-block consistency check requires several simultaneous rank-four
    # tensors, so use a compact basis and leave large-basis energy validation
    # to the dedicated UMP2 energy tests.
    system = System(xyz=xyz, basis_set="cc-pVDZ", auxiliary_basis_set="cc-pVTZ-JKFIT")

    scf = UHF(charge=0, ms=0)(system)
    mp2 = UMP2(store_t2=True)(scf)
    mp2.run()

    lambda2_sf = mp2.make_cumulant(order=2, spin_type="sf")
    lambda2_aa, lambda2_ab, lambda2_bb = mp2.make_cumulant(order=2, spin_type="sd", ao_repr=True)
    lambda2_sf_from_sd = (
        lambda2_aa + lambda2_bb + lambda2_ab + lambda2_ab.transpose(1, 0, 3, 2)
    )

    assert np.allclose(lambda2_sf, lambda2_sf_from_sd, atol=1e-10)


def test_triplet_h2o_rohf_mp2():
    erohf = -75.805109024040
    emp2 = -76.0707816462552  # Doubles-only correction in the effective ROHF orbitals.

    xyz = """
    O            0.000000000000     0.000000000000    -0.061664597388
    H            0.000000000000    -0.711620616369     0.489330954643
    H            0.000000000000     0.711620616369     0.489330954643
    """
    system = System(xyz=xyz, basis_set="cc-pVQZ", auxiliary_basis_set="cc-pVQZ-JKFIT")

    scf = ROHF(charge=0, ms=1)(system)
    mp2 = ROMP2()(scf)
    mp2.run()

    assert scf.E == approx(erohf)
    assert mp2.E_total == approx(emp2)
    assert mp2.parent_method is scf
    assert isinstance(mp2._working_reference, UHF)
    assert_mp2_method_contract(mp2)


def test_triplet_h2o_uhf_mp2():
    euhf = -75.810772399321
    emp2 = -76.0662395867740
    xyz = """
    O            0.000000000000     0.000000000000    -0.061664597388
    H            0.000000000000    -0.711620616369     0.489330954643
    H            0.000000000000     0.711620616369     0.489330954643
    """
    system = System(xyz=xyz, basis_set="cc-pVQZ", auxiliary_basis_set="cc-pVQZ-JKFIT")

    scf = UHF(charge=0, ms=1)(system)
    mp2 = UMP2()(scf)
    mp2.run()

    assert scf.E == approx(euhf)
    assert mp2.E_total == approx(emp2)
    assert_mp2_method_contract(mp2)


def test_triplet_h2o_uhf_mp2_rdms():
    xyz = """
    O            0.000000000000     0.000000000000    -0.061664597388
    H            0.000000000000    -0.711620616369     0.489330954643
    H            0.000000000000     0.711620616369     0.489330954643
    """
    # Keep the dense rank-four AO tensors small; the cc-pVQZ energy regression
    # is covered separately in test_triplet_h2o_uhf_mp2.
    system = System(xyz=xyz, basis_set="cc-pVDZ", auxiliary_basis_set="cc-pVTZ-JKFIT")

    scf = UHF(charge=0, ms=1)(system)
    mp2 = UMP2(store_t2=True)(scf)
    mp2.run()

    assert not np.allclose(mp2.Ca, mp2.Cb, atol=1e-10)
    assert_uhf_rdm_invariants(mp2, scf.na, scf.nb, system.ints_overlap())
    for builder in (mp2.make_rdm, mp2.make_cumulant):
        with pytest.raises(ValueError, match="common AO basis"):
            builder(2, spin_type="sf", ao_repr=False)

    gamma1 = mp2.make_rdm(order=1, spin_type="sd", ao_repr=True)
    gamma2 = mp2.make_rdm(order=2, spin_type="sd", ao_repr=True)
    H_ao = system.ints_hcore()
    V_ao = system.fock_builder.two_electron_integrals_block(np.eye(system.nbf))
    rdm_energy = mp2.energy_given_rdms(
        system.nuclear_repulsion,
        H_ao,
        V_ao,
        gamma1[0],
        gamma1[1],
        gamma2[0],
        gamma2[2],
        gamma2[1],
    )
    assert rdm_energy == approx(mp2.E_total)

    # Build each MO integral block from the orbitals of the corresponding spin.
    ca, cb = mp2.Ca, mp2.Cb
    h_mo = (ca.T @ H_ao @ ca, cb.T @ H_ao @ cb)
    integrals = system.fock_builder.two_electron_integrals_gen_block
    v_mo = (
        integrals(ca, ca, ca, ca),
        integrals(ca, cb, ca, cb),
        integrals(cb, cb, cb, cb),
    )
    ga, gb = mp2.make_rdm(order=1, spin_type="sd")
    gaa, gab, gbb = mp2.make_rdm(order=2, spin_type="sd")
    e_mo = mp2.energy_given_rdms(
        system.nuclear_repulsion, h_mo, v_mo, ga, gb,
        gamma2_aa=gaa, gamma2_ab=gab, gamma2_bb=gbb,
    )
    assert e_mo == approx(mp2.E_total)


def test_triplet_h2o_uhf_mp2_1rdm_does_not_store_t2():
    euhf = -75.810772399321
    emp2 = -76.0662395867740
    xyz = """
    O            0.000000000000     0.000000000000    -0.061664597388
    H            0.000000000000    -0.711620616369     0.489330954643
    H            0.000000000000     0.711620616369     0.489330954643
    """
    system = System(xyz=xyz, basis_set="cc-pVQZ", auxiliary_basis_set="cc-pVQZ-JKFIT")

    scf = UHF(charge=0, ms=1)(system)
    mp2 = UMP2(store_t2=False)(scf)
    mp2.run()

    gamma1_a, gamma1_b = mp2.make_rdm(order=1, spin_type="sd")

    assert scf.E == approx(euhf)
    assert mp2.E_total == approx(emp2)
    assert np.trace(gamma1_a) == approx(scf.na)
    assert np.trace(gamma1_b) == approx(scf.nb)
    assert_t2_not_stored(mp2)


def test_uhf_mp2_rdms_do_not_require_stored_t2():
    xyz = """
    H  0.0  0.0  0.0
    H  0.0  0.0  0.74
    """
    system = System(
        xyz=xyz,
        basis_set="cc-pVDZ",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
    )
    scf = UHF(charge=0, ms=0)(system)

    stored = UMP2(store_t2=True)(scf)
    stored.run()
    local = UMP2(store_t2=False)(scf)
    local.run()

    gamma1_stored = stored.make_rdm(order=1, spin_type="sd")
    gamma1_local = local.make_rdm(order=1, spin_type="sd")
    gamma2_stored = stored.make_rdm(order=2, spin_type="sd")
    gamma2_local = local.make_rdm(order=2, spin_type="sd")

    assert local.E_total == approx(stored.E_total)
    for stored_block, local_block in zip(gamma1_stored, gamma1_local):
        assert np.allclose(stored_block, local_block, atol=1e-12)
    for stored_block, local_block in zip(gamma2_stored, gamma2_local):
        assert np.allclose(stored_block, local_block, atol=1e-12)
    assert_t2_not_stored(local)

    moints = RestrictedMOIntegrals(system, scf.C[0], list(range(scf.nmo)))
    gamma1_a, gamma1_b = gamma1_stored
    gamma2_aa, gamma2_ab, gamma2_bb = gamma2_stored
    rdm_energy = stored.energy_given_rdms(
        moints.E,
        moints.H,
        moints.V,
        gamma1_a,
        gamma1_b,
        gamma2_aa,
        gamma2_bb,
        gamma2_ab,
    )
    assert rdm_energy == approx(stored.E_total)


def test_h2o_uhf_mp2():
    euhf = -76.061466407177
    emp2 = -76.3710978831473
    xyz = """
    O            0.000000000000     0.000000000000    -0.061664597388
    H            0.000000000000    -0.711620616369     0.489330954643
    H            0.000000000000     0.711620616369     0.489330954643
    """
    system = System(xyz=xyz, basis_set="cc-pVQZ", auxiliary_basis_set="cc-pVQZ-JKFIT")

    scf = UHF(charge=0, ms=0)(system)
    mp2 = UMP2()(scf)
    mp2.run()

    assert scf.E == approx(euhf)
    assert mp2.E_total == approx(emp2)
