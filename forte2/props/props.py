import numpy as np

from forte2 import integrals
from forte2.data import DEBYE_TO_AU, ANGSTROM_TO_BOHR
from forte2.helpers import logger
from forte2.helpers.matrix_functions import block_diag_2x2


def get_1e_property(
    system, g1, property_name, origin=None, unit="debye", skip_picture_change=None
):
    """
    Calculate a one-electron property using AO-basis quantities.

    Parameters
    ----------
    system : System
        The system for which the property is calculated.
    g1 : NDArray
        The 1-particle density matrix in the AO basis.
        Should be the spin-free density matrix (dm_aa + dm_bb) for the non-relativistic case.
    property_name : str
        The name of the property to calculate (e.g., "kinetic_energy", "nuclear_attraction_energy", "electric_dipole").
    origin: list[float], optional
        The origin point for properties that depend on it (e.g., electric dipole moment).
    unit: str, optional, default="debye"
        The unit for the property value, either "debye" or "au". Default is "debye".
        Only used for multipole moments. For quadrupole moments, "debye" stands for debye * angstrom, etc.
    skip_picture_change : bool | None, optional, default=None
        If True, skip picture change corrections, only relevant for X2C calculations.
        If None, follow ``skip_picture_change`` on the system's X2C parameters.

    Returns
    -------
    float or NDArray
        The calculated property value.
    """

    if system.two_component:
        assert (
            g1.shape[0] == 2 * system.nbf
        ), f"g1 shape {g1.shape[0]} does not match the number of basis functions, {2 * system.nbf} in the system."
    else:
        assert (
            g1.shape[0] == system.nbf
        ), f"g1 shape {g1.shape[0]} does not match the number of basis functions, {system.nbf} in the system."

    if skip_picture_change is None:
        skip_picture_change = system.x2c.skip_picture_change

    if system.x2c.x2c_type in ["sf", "so"] and not skip_picture_change:
        do_picture_change = True
    else:
        do_picture_change = False

    def _origin_check(origin):
        if origin is None:
            origin = [0.0, 0.0, 0.0]
        assert len(origin) == 3, "Origin must be a 3-element vector."
        return origin

    spin_independent_properties = [
        "kinetic_energy",
        "nuclear_attraction_energy",
        "electric_dipole",
        "dipole",
        "electric_quadrupole",
        "quadrupole",
    ]
    assert (
        property_name in spin_independent_properties
    ), f"Property '{property_name}' is not supported, must be one of {spin_independent_properties}."
    factor = 1.0

    properties_with_picture_change = ["dipole", "electric_dipole"]
    if do_picture_change and property_name not in properties_with_picture_change:
        logger.log_warning(
            f"get_1e_property: X2C is enabled but property '{property_name}' does not support picture change corrections. Results may be inaccurate."
        )
        do_picture_change = False

    match property_name:
        case "kinetic_energy":
            oei = integrals.kinetic(system)
        case "nuclear_attraction_energy":
            oei = integrals.nuclear(system)
        case "electric_dipole":
            origin = _origin_check(origin)
            if do_picture_change:
                oei = system.x2c_helper.electric_dipole_moment(origin=origin)
            else:
                _, *oei = integrals.emultipole1(system, origin=origin)
            factor = -1.0 / DEBYE_TO_AU if unit == "debye" else -1.0
        case "dipole":
            e_dip = get_1e_property(
                system,
                g1,
                "electric_dipole",
                origin=origin,
                unit=unit,
                skip_picture_change=skip_picture_change,
            )
            nuc_dip = system.nuclear_dipole(origin=origin, unit=unit)
            return e_dip + nuc_dip
        case "electric_quadrupole":
            origin = _origin_check(origin)
            *_, xx, xy, xz, yy, yz, zz = integrals.emultipole2(system, origin=origin)
            oei = [xx, xy, xz, yy, yz, zz]
            factor = (
                -1.0 / (DEBYE_TO_AU * ANGSTROM_TO_BOHR) if unit == "debye" else -1.0
            )
        case "quadrupole":
            xx, xy, xz, yy, yz, zz = get_1e_property(
                system, g1, "electric_quadrupole", origin=origin, unit=unit
            )
            e_quad = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
            e_quad = 0.5 * (3 * e_quad - np.trace(e_quad) * np.eye(3))
            nuc_quad = system.nuclear_quadrupole(origin=origin, unit=unit)
            return e_quad + nuc_quad
        case _:
            raise ValueError(f"Property '{property_name}' is not supported.")

    # picture change doubles up the integral size, so no need to block-diagonalize here
    if system.two_component and not do_picture_change:
        if isinstance(oei, list):
            oei = [(block_diag_2x2(_)) for _ in oei]
        else:
            oei = block_diag_2x2(oei)

    if not isinstance(oei, list):
        return np.einsum("pq,pq->", g1, oei) * factor
    return np.array([np.einsum("pq,pq->", g1, _) for _ in oei]) * factor


def mulliken_population(system, g1):
    """
    Perform Mulliken population analysis on the system using the given method.

    Parameters
    ----------
    system : System
        The system for which the Mulliken population is calculated.
    g1 : NDArray
        The 1-particle spin-free density matrix (dm_aa + dm_bb).

    Returns
    -------
    tuple(NDArray, NDArray)
        The Mulliken population for each basis function and the atomic charges.

    Notes
    -----
    See eq 3.196 in Szabo and Ostlund.
    """
    ovlp = integrals.overlap(system)
    psdiag = np.einsum("pq,qp->p", g1, ovlp)
    center_first_and_last = system.basis.center_first_and_last
    charges = system.atomic_charges
    pop = np.array([psdiag[_[0] : _[1]].sum() for _ in center_first_and_last])
    return (psdiag, charges - pop)


def iao_partial_charge(system, g1_iao, minao_basis=None):
    """
    Perform partial charge analysis using IAOs.

    Parameters
    ----------
    system : System
        The system for which the partial charge is calculated.
    g1_iao : NDArray
        The 1-particle spin-free density matrix in the IAO basis.
        Calulated using `forte2.orbitals.orbital_charges.IAO.make_sf_1rdm`.
    minao_basis : Basis, optional
        The minimal basis the IAOs were built from. Defaults to ``system.minao_basis``.

    Returns
    -------
    tuple(NDArray, NDArray)
        The diagonal elements of the 1-particle density matrix in the IAO basis and the
        partial charges for each atom.
    """
    g1diag = np.diag(g1_iao)
    if minao_basis is None:
        minao_basis = system.minao_basis
    center_first_and_last = minao_basis.center_first_and_last
    charges = system.atomic_charges
    pop = np.array([g1diag[_[0] : _[1]].sum() for _ in center_first_and_last])
    return (g1diag, charges - pop)
