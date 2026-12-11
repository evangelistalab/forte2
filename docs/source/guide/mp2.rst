Density-fitted MP2
==================

Use ``RMP2`` with an RHF reference and ``UMP2`` with a UHF reference.
Both methods use density fitting and correlate all occupied and virtual
orbitals. Supply a nonrelativistic reference and an auxiliary basis set.

Basic usage
-----------

The following example runs RMP2 after an RHF calculation::

    from forte2 import System
    from forte2.mp import RMP2
    from forte2.scf import RHF

    system = System(
        xyz="""
        H  0.0  0.0  0.0
        H  0.0  0.0  0.74
        """,
        basis_set="cc-pVDZ",
        auxiliary_basis_set="cc-pVTZ-JKFIT",
    )

    scf = RHF(charge=0)(system)
    mp2 = RMP2()(scf)
    energy = mp2.run()

The total energy is available as ``mp2.E`` or ``mp2.E_total``, and the
correlation energy as ``mp2.E_corr``.

ROHF references
---------------

``ROMP2`` evaluates a doubles-only correction using the converged ROHF
spatial orbitals and their effective orbital energies for both spins.
The denominators use these shared energies directly. The calculation omits
spin-specific semicanonicalization and the occupied–virtual singles
contribution of semicanonical ROHF-MP2.

Density matrices and cumulants
------------------------------

Call ``make_rdm`` or ``make_cumulant`` after ``run`` to obtain unrelaxed MP2
densities. The two-particle density follows the same index order as CI,
:math:`\Gamma_{pqrs} = \langle a_p^\dagger a_q^\dagger a_s a_r\rangle`.
For RMP2 the spin-free tensors are in the spatial MO basis by default::

    gamma1 = mp2.make_rdm(order=1, spin_type="sf")
    gamma2 = mp2.make_rdm(order=2, spin_type="sf")
    lambda2 = mp2.make_cumulant(order=2, spin_type="sf")

For UMP2 and the ROHF doubles approximation, use ``spin_type="sd"`` to
obtain blocks in their respective MO bases::

    gamma_a, gamma_b = mp2.make_rdm(order=1, spin_type="sd")
    gamma_aa, gamma_ab, gamma_bb = mp2.make_rdm(order=2, spin_type="sd")
    lambda_aa, lambda_ab, lambda_bb = mp2.make_cumulant(order=2, spin_type="sd")

In the mixed block, indices :math:`p,r` refer to alpha orbitals and
:math:`q,s` to beta orbitals. To combine the blocks, Forte2 transforms each
index with its own spin's MO coefficients. Spin-free densities and cumulants
from these methods are therefore expressed in the common AO basis::

    gamma_ao = mp2.make_rdm(order=1, spin_type="sf")
    lambda_ao = mp2.make_cumulant(order=2, spin_type="sf")

To obtain the individual spin blocks in the AO basis, request
``spin_type="sd", ao_repr=True``. For an energy contraction in this common
basis, pass the AO one- and two-electron integrals to ``energy_given_rdms``.
For spin-resolved MO densities, pass ``H=(H_a, H_b)`` and
``V=(V_aa, V_ab, V_bb)`` with the same spin assignments on each index.

Amplitude storage
-----------------

By default (``store_t2=False``), the energy calculation processes occupied
pairs and discards their amplitudes. A one-particle density can also be
built in batches. Requesting a two-particle density or cumulant rebuilds
the full doubles amplitudes temporarily and allocates the dense output.
Set ``store_t2=True`` to retain the amplitudes between requests.
