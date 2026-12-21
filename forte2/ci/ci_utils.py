from collections import OrderedDict

import numpy as np

from forte2.lib import cpp_helpers
from forte2.lib.ci_helpers import CIStrings
from forte2.state import MOSpace, StateAverageInfo
from forte2.helpers import logger
from forte2.helpers.linalg import orthonormalize_vector
from forte2.data import EH_TO_EV


def check_capability_declared(solver, **capabilities):
    """
    Check that a solver declared the capabilities a request needs.

    The capability class variables default to None on the base classes, so a subclass that
    forgets to declare one is reported here by name instead of surfacing as a confusing
    AttributeError or a TypeError from the membership test that follows.

    Parameters
    ----------
    solver
        The solver whose declaration is being checked.
    **capabilities
        The declared tuples, keyed by capability name. A value of None means the subclass
        never declared it; an empty tuple is a valid declaration meaning "not supported".

    Raises
    ------
    NotImplementedError
        If any declaration is missing.
    """
    missing = [name for name, value in capabilities.items() if value is None]
    if missing:
        raise NotImplementedError(
            f"{type(solver).__name__} does not declare {', '.join(sorted(missing))}. "
            "Every concrete solver must set its capability class variables "
            "(an empty tuple means 'not supported')."
        )


# Spin-type spellings accepted by the RDM and cumulant accessors, mapped to the canonical
# two-letter form used everywhere else.
SPIN_TYPE_ALIASES = {
    "spin_dependent": "sd",
    "spin-dependent": "sd",
    "spin_free": "sf",
    "spin-free": "sf",
    "spin_orbital": "so",
    "spin-orbital": "so",
    "spinorbital": "so",
}


def normalize_spin_type(spin_type):
    """
    Resolve a spin-type spelling to its canonical two-letter form.

    Parameters
    ----------
    spin_type : str
        The requested representation: `"sd"`, `"sf"`, or `"so"`, or one of the longer
        spellings in `SPIN_TYPE_ALIASES` (for example `"spin-free"` or `"spinorbital"`).

    Returns
    -------
    str
        The canonical spin type. An unrecognized value passes through unchanged, so the
        caller reports it against the spin types it actually supports.
    """
    return SPIN_TYPE_ALIASES.get(spin_type, spin_type)


def orthonormalize_guesses(guesses):
    """
    Orthonormalize guess vectors in order.

    Parameters
    ----------
    guesses : list[tuple[int, NDArray]]
        (absolute root, normalized vector) pairs.

    Returns
    -------
    NDArray
        The orthonormal guess vectors as columns.

    Raises
    ------
    ValueError
        If a guess is linearly dependent on the guesses before it.
    """
    basis = np.zeros((len(guesses[0][1]), 0), dtype=guesses[0][1].dtype)
    for root, vec in guesses:
        orthonormal, vec = orthonormalize_vector(vec, [basis])
        if not orthonormal:
            raise ValueError(
                f"The guess for root {root} is linearly dependent on the guesses for "
                "the roots before it."
            )
        basis = np.column_stack([basis, vec])
    return basis


def validate_single_state_rdm(
    solver, left_root, right_root, order, allowed_orders, spin_type, allowed_spin_types
):
    """
    Validate a `make_rdm`/`make_cumulant` request against a single-state solver's root count
    and its allowed (order, spin_type) combinations.

    Parameters
    ----------
    solver
        The single-state solver handling the request.
    left_root : int
        The root index for the bra state.
    right_root : int | None
        The root index for the ket state, or None (meaning the same as `left_root`).
    order : int
        The requested RDM/cumulant order.
    allowed_orders : tuple[int, ...]
        The orders this solver supports.
    spin_type : str
        The requested representation ("sd", "sf", or "so", or an alias thereof).
    allowed_spin_types : tuple[str, ...]
        The representations this solver supports.

    Returns
    -------
    str
        The canonical spin type, for the caller to use in place of the requested one.

    Raises
    ------
    ValueError
        If `order`/`spin_type` aren't in the allowed sets, or if either root is out of
        `[0, nroot)`.
    """
    check_capability_declared(
        solver, orders=allowed_orders, spin_types=allowed_spin_types
    )
    if order not in allowed_orders:
        raise ValueError(f"order must be one of {allowed_orders}, got {order}.")
    spin_type = normalize_spin_type(spin_type.lower())
    if spin_type not in allowed_spin_types:
        raise ValueError(
            f"spin_type must be one of {allowed_spin_types}, got '{spin_type}'."
        )
    nroot = solver.nroot
    for name, root in (("left_root", left_root), ("right_root", right_root)):
        if root is not None and not (0 <= root < nroot):
            raise ValueError(f"{name} must be between 0 and {nroot - 1}, got {root}.")
    return spin_type


def pretty_print_gas_info(ci_strings: CIStrings):
    num_spaces = ci_strings.ngas_spaces
    gas_sizes = ci_strings.gas_size
    alpha_occupation = ci_strings.gas_alpha_occupations
    beta_occupation = ci_strings.gas_beta_occupations
    occupation_pairs = ci_strings.gas_occupations

    logger.log_info1("\nGAS information:")
    for i in range(num_spaces):
        logger.log_info1(f"GAS{i + 1}: size = {gas_sizes[i]}, ")

    table = []  # table[space_index] = [(aocc, bocc) for each config]

    for i in range(num_spaces):
        row = []
        for aocc_idx, bocc_idx in occupation_pairs:
            aocc = alpha_occupation[aocc_idx]
            bocc = beta_occupation[bocc_idx]
            row.append((aocc[i], bocc[i]))
        table.append(row)

    # Build header
    header = "Config.    "
    for conf_num in range(len(occupation_pairs)):
        header += f"{conf_num + 1:>3}"
    table_width = len(header)
    dash = "\n" + "-" * table_width
    eq_dash = "=" * table_width

    # Print rows: one per space
    rows = [header]
    for space_idx, row in enumerate(table, start=1):
        s_row = f"\nGAS{space_idx:1d} α Occ."
        for a_val, b_val in row:
            s_row += f" {a_val:2d}"
        s_row += f"\nGAS{space_idx:1d} β Occ."
        for a_val, b_val in row:
            s_row += f" {b_val:2d}"
        rows.append(s_row)

    s = f"\nGAS Occupation Configurations:\n{eq_dash}\n"
    s += dash.join(rows)
    s += f"\n{eq_dash}"

    logger.log_info1(s)


def pretty_print_ci_summary(
    sa_info: StateAverageInfo,
    eigvals_per_solver: list[list[float]],
    header="\nCI energy summary",
):
    """
    Pretty print the CI energy summary for the given CI states and eigenvalues.

    Parameters
    ----------
    sa_info : StateAverageInfo
        An instance of `StateAverageInfo` that holds information about the states and their properties.
    eigvals_per_solver : list[list[float]]
        A list of lists containing the eigenvalues (energies) for each CI solver.
    header : str, optional, default="CI energy summary"
        A header string to display at the top of the summary.
    """
    ncis = sa_info.ncis
    mult = [state.multiplicity for state in sa_info.states]
    ms = [state.ms for state in sa_info.states]
    irrep = [state.symmetry for state in sa_info.states]
    weights = sa_info.weights
    nroots = sa_info.nroots

    logger.log_info1(f"{header}:")
    width = 64
    logger.log_info1("=" * width)
    logger.log_info1(
        f"{'Root':>6} {'Mult.':>6} {'Ms':>6} {'Irrep':>6} {'Energy':>20} {'Weight':>15}"
    )
    logger.log_info1("-" * width)
    E_avg = 0.0
    iroot = 0
    for i in range(ncis):
        for j in range(nroots[i]):
            logger.log_info1(
                f"{iroot:>6d} {mult[i]:>6d} {ms[i]:>6.1f} {irrep[i]:>6d} {eigvals_per_solver[i][j].real:>20.10f} {weights[i][j]:>15.5f}"
            )
            iroot += 1
            E_avg += eigvals_per_solver[i][j] * weights[i][j]
        logger.log_info1("-" * width)
    logger.log_info1(f"{'Ensemble average energy':<27} {E_avg.real:>20.10f}")
    logger.log_info1("=" * width)


def pretty_print_ci_nat_occ_numbers(
    sa_info: StateAverageInfo,
    mo_space: MOSpace,
    nat_occs: np.ndarray,
    nat_occs_avg: np.ndarray | None = None,
) -> None:
    """
    Pretty print the natural occupation numbers for the CI states.
    Roots are rows, orbitals are columns.

    Parameters
    ----------
    sa_info : StateAverageInfo
        An instance of `StateAverageInfo` that holds information about the states and their properties.
    mo_space : MOSpace
        An instance of `MOSpace` that holds information about the partitioning of the molecular orbitals.
    nat_occs : np.ndarray
        A 2D numpy array containing the natural occupation numbers for each root and orbital.
        This should be calculated from CISolver.compute_natural_occupation_numbers.
    nat_occs_avg : np.ndarray, optional
        A 1D numpy array containing the state-averaged natural occupation numbers,
        computed from the state-averaged 1-RDM. Only meaningful (and printed) when
        more than one root is present.
    """
    nroots = sa_info.nroots_sum
    norb = mo_space.nactv
    width = 5 + 11 * norb
    logger.log_info1("\nNatural occupation numbers*:")
    logger.log_info1("=" * width)

    # Header with orbital indices
    header = "Orb     " + "".join(
        [f"{mo_space.active_indices[i]:<11d}" for i in range(norb)]
    )
    logger.log_info1(header)
    logger.log_info1("-" * width)

    # Data rows (one per root)
    for j in range(nroots):
        line = f"Root {j:<3d}"
        line += "".join([f"{nat_occs[i, j]:<11.6f}" for i in range(norb)])
        logger.log_info1(line)
    # if state-averaging, also print the average natural occupation numbers from the average 1-RDM
    if nroots > 1 and nat_occs_avg is not None:
        logger.log_info1("-" * width)
        avg_line = "Avg     " + "".join(
            [f"{nat_occs_avg[i]:<11.6f}" for i in range(norb)]
        )
        logger.log_info1(avg_line)

    logger.log_info1("=" * width)
    logger.log_info1(
        "* The occupation numbers are sorted in descending order\n"
        "  and do not correspond one-to-one to the active MOs."
    )


def pretty_print_ci_dets(
    sa_info: StateAverageInfo, mo_space: MOSpace, top_dets: list[list[list[tuple]]]
):
    """
    Pretty print the top determinants for each root of the CI states.

    Parameters
    ----------
    sa_info : StateAverageInfo
        An instance of `StateAverageInfo` that holds information about the states and their properties.
    mo_space : MOSpace
        An instance of `MOSpace` that holds information about the partitioning of the molecular orbitals.
    top_dets : list[list[list[tuple]]]
        A list of lists containing the top determinants and their coefficients for each root.
        This should be obtained from CISolver.get_top_determinants.
    """
    # Solvers without a determinant expansion (e.g. DMRG) return no determinants
    if not any(top_dets):
        return

    width_per_det = 1 + max(12, mo_space.nactv + 2)  # '|2222000>'
    ndets_per_root = len(top_dets[0])
    width = 10 + width_per_det * ndets_per_root
    nroots = sa_info.nroots_sum
    norb = mo_space.nactv
    is_complex = isinstance(top_dets[0][0][1], complex)

    logger.log_info1("\nTop determinants:")
    logger.log_info1("=" * width)
    logger.log_info1(
        f"{'Contrib.':<10}"
        + "".join([f"{'#'+str(i+1):<{width_per_det}}" for i in range(ndets_per_root)])
    )
    logger.log_info1("-" * width)
    for i in range(nroots):
        dets = [det for det, _ in top_dets[i]]
        coeffs = [coeff for _, coeff in top_dets[i]]
        logstr = f"Root {i:<5}" + "".join(
            [f"{d.str(norb):<{width_per_det}}" for d in dets]
        )
        logstr += (
            "\n"
            + " " * 10
            + "".join([f"{c.real:<+{width_per_det}.6f}" for c in coeffs])
        )
        if is_complex:
            logstr += (
                "\n"
                + " " * 10
                + "".join([f"{f'{c.imag:<+.6f}'+'i':<{width_per_det}}" for c in coeffs])
            )
        logger.log_info1(logstr)
        if i < nroots - 1:
            logger.log_info1("-" * width)
    logger.log_info1("=" * width)


def pretty_print_ci_transition_props(
    sa_info: StateAverageInfo,
    transition_dipoles: OrderedDict,
    oscillator_strengths: OrderedDict,
    eigvals_per_solver: list[list[float]],
    thres=1e-4,
):
    """
    Pretty print the dipole moments of CI states, as well as the bright transitions between them,
    including the oscillator strengths and vertical transition energies (VTE).

    Parameters
    ----------
    sa_info : StateAverageInfo
        An instance of `StateAverageInfo` that holds information about the states and their properties.
    transition_dipoles : OrderedDict
        A dictionary with keys as tuples (i, j) representing the initial and final states,
        and values as the transition dipole moments for each component (x, y, z).
    oscillator_strengths : OrderedDict
        A dictionary with keys as tuples (i, j) representing the initial and final states,
        and values as the oscillator strengths for each transition.
    eigvals_per_solver : list[list[float]]
        A list of lists containing the eigenvalues (energies) for each CI solver.
    """

    logger.log_info1("\nDipole moments (a.u.) of CI states (nuclear + electronic):")
    width = 43
    logger.log_info1("=" * width)
    logger.log_info1(f"{'State':<12} {'Dipole moment':<30}")
    logger.log_info1("-" * width)
    for iroot in range(sa_info.nroots_sum):
        dip = transition_dipoles[(iroot, iroot)]
        dip_str = "[" + ", ".join(f"{d:>7.4f}" for d in dip) + "]"
        logger.log_info1(f"{f'{iroot}':<12} {dip_str:<30}")
    logger.log_info1("=" * width)

    logger.log_info1(f"\nBright transitions (oscillator strength > {thres:5.2e}):")
    iroot = 0
    width = 64
    logger.log_info1("=" * width)
    logger.log_info1(
        f"{'Transition':<12} {'fosc':<10} {'VTE (eV)':<10} {'Electronic trans. dip. (a.u.)':<30}"
    )
    logger.log_info1("-" * width)
    nbright = 0
    for k, v in transition_dipoles.items():
        i, j = k
        dip = v
        isolver, iroot_in_solver = sa_info.absolute_root_map[i]
        jsolver, jroot_in_solver = sa_info.absolute_root_map[j]
        vte = (
            eigvals_per_solver[jsolver][jroot_in_solver]
            - eigvals_per_solver[isolver][iroot_in_solver]
        ) * EH_TO_EV
        osc = oscillator_strengths[k]
        if osc > thres:
            nbright += 1
            info = f"{f'{i}->{j}':<12} "
            info += f"{osc:<10.6f} {vte:<10.6f} "
            dip = "[" + ", ".join(f"{d:>7.4f}" for d in dip) + "]"
            info += f"{dip:<30}"
            logger.log_info1(info)
    if nbright == 0:
        logger.log_info1("No bright transitions found.")
    logger.log_info1("=" * width)


def make_2cumulant_so(gamma1, gamma2):
    """
    Compute the 2-cumulant from the spinorbital 1- and 2-RDMs.

    This can be useful for computing averaged cumulants, since one cannot simply average
    the 2-cumulants directly, as the relation between RDMs and cumulants is nonlinear.
    See text around eq. 7 om J. Chem. Phys. 148, 124106 (2018) for more details.

    Parameters
    ----------
    gamma1 : np.ndarray
        The one-particle reduced density matrix (1-RDM).
    gamma2 : np.ndarray
        The two-particle reduced density matrix (2-RDM).

    Returns
    -------
    np.ndarray
        The two-particle cumulant (2-cumulant).
    """
    l2 = (
        gamma2
        - np.einsum("pr,qs->pqrs", gamma1, gamma1, optimize=True)
        + np.einsum("ps,qr->pqrs", gamma1, gamma1, optimize=True)
    )
    return l2


def make_3cumulant_so(gamma1, gamma2, gamma3):
    """
    Compute the 3-cumulant from the spinorbital 1-, 2-, and 3-RDMs.

    This can be useful for computing averaged cumulants, since one cannot simply average
    the 3-cumulants directly, as the relation between RDMs and cumulants is nonlinear.
    See text around eq. 7 om J. Chem. Phys. 148, 124106 (2018) for more details.

    Parameters
    ----------
    gamma1 : np.ndarray
        The one-particle reduced density matrix (1-RDM).
    gamma2 : np.ndarray
        The two-particle reduced density matrix (2-RDM).
    gamma3 : np.ndarray
        The three-particle reduced density matrix (3-RDM).

    Returns
    -------
    np.ndarray
        The three-particle cumulant (3-cumulant).
    """
    l3 = (
        gamma3
        - np.einsum("ps,qrtu->pqrstu", gamma1, gamma2)
        + np.einsum("pt,qrsu->pqrstu", gamma1, gamma2)
        + np.einsum("pu,qrts->pqrstu", gamma1, gamma2)
        - np.einsum("qt,prsu->pqrstu", gamma1, gamma2)
        + np.einsum("qs,prtu->pqrstu", gamma1, gamma2)
        + np.einsum("qu,prst->pqrstu", gamma1, gamma2)
        - np.einsum("ru,pqst->pqrstu", gamma1, gamma2)
        + np.einsum("rs,pqut->pqrstu", gamma1, gamma2)
        + np.einsum("rt,pqsu->pqrstu", gamma1, gamma2)
        + 2
        * (
            np.einsum("ps,qt,ru->pqrstu", gamma1, gamma1, gamma1)
            + np.einsum("pt,qu,rs->pqrstu", gamma1, gamma1, gamma1)
            + np.einsum("pu,qs,rt->pqrstu", gamma1, gamma1, gamma1)
        )
        - 2
        * (
            np.einsum("ps,qu,rt->pqrstu", gamma1, gamma1, gamma1)
            + np.einsum("pu,qt,rs->pqrstu", gamma1, gamma1, gamma1)
            + np.einsum("pt,qs,ru->pqrstu", gamma1, gamma1, gamma1)
        )
    )

    return l3


def pack_sd_rdm(blocks):
    """
    Pack full spin-dependent RDM blocks into the layout ``make_rdm`` returns by default.

    Parameters
    ----------
    blocks : tuple[NDArray, ...]
        The full blocks: (a, b), (aa, ab, bb), or (aaa, aab, abb, bbb).

    Returns
    -------
    tuple[NDArray, ...]
        The blocks with every same-spin index pair or triplet packed over p > q or
        p > q > r: aa and bb have shape (npair, npair), aaa and bbb (ntriplet, ntriplet),
        aab (npair, norb, npair, norb), and abb (norb, npair, norb, npair). The 1-RDM and
        the ab block stay full.
    """
    if len(blocks) == 2:
        return tuple(blocks)
    if len(blocks) == 3:
        aa, ab, bb = blocks
        return (
            cpp_helpers.tensor4_to_packed_tensor4(aa),
            ab,
            cpp_helpers.tensor4_to_packed_tensor4(bb),
        )
    aaa, aab, abb, bbb = blocks
    return (
        cpp_helpers.tensor6_to_packed_tensor6(aaa),
        cpp_helpers.tensor6_to_packed_aab_tensor6(aab),
        cpp_helpers.tensor6_to_packed_abb_tensor6(abb),
        cpp_helpers.tensor6_to_packed_tensor6(bbb),
    )


def unpack_sd_rdm(blocks, norb):
    """
    Expand the spin-dependent RDM blocks that ``make_rdm`` returns by default into full
    tensors. This is the inverse of ``pack_sd_rdm``.

    Parameters
    ----------
    blocks : tuple[NDArray, ...]
        The packed blocks: (a, b), (aa, ab, bb), or (aaa, aab, abb, bbb).
    norb : int
        The number of active orbitals.

    Returns
    -------
    tuple[NDArray, ...]
        The full blocks.
    """
    if len(blocks) == 2:
        return tuple(blocks)
    if len(blocks) == 3:
        aa, ab, bb = blocks
        return (
            cpp_helpers.packed_tensor4_to_tensor4(aa),
            ab,
            cpp_helpers.packed_tensor4_to_tensor4(bb),
        )
    aaa, aab, abb, bbb = blocks
    return (
        cpp_helpers.packed_tensor6_to_tensor6(aaa, norb),
        cpp_helpers.packed_aab_tensor6_to_tensor6(aab),
        cpp_helpers.packed_abb_tensor6_to_tensor6(abb),
        cpp_helpers.packed_tensor6_to_tensor6(bbb, norb),
    )


def make_cumulant_from_rdms(solver, root, *, order, spin_type):
    """
    Assemble a cumulant of the given order from a solver's own RDMs.

    Works with any object exposing ``make_rdm(root, order=, spin_type=)``, which covers
    both the per-state worker solvers and the state-averaged ones.

    Parameters
    ----------
    solver
        The solver supplying the RDMs.
    root : int
        The root index.
    order : int
        The cumulant order (2 or 3).
    spin_type : str
        "sf" (spin-free) or "so" (spin-orbital).

    Returns
    -------
    NDArray
        The cumulant.
    """
    rdm1 = solver.make_rdm(root, order=1, spin_type=spin_type)
    rdm2 = solver.make_rdm(root, order=2, spin_type=spin_type)
    if order == 2:
        return (make_2cumulant_so if spin_type == "so" else make_2cumulant_sf)(
            rdm1, rdm2
        )
    rdm3 = solver.make_rdm(root, order=3, spin_type=spin_type)
    return (make_3cumulant_so if spin_type == "so" else make_3cumulant_sf)(
        rdm1, rdm2, rdm3
    )


def make_2cumulant_sf(gamma1, gamma2):
    """
    Compute the spin-free 2-cumulant from the 1- and 2- spin-free RDMs.

    This can be useful for computing averaged cumulants, since one cannot simply average
    the 2-cumulants directly, as the relation between RDMs and cumulants is nonlinear.

    Parameters
    ----------
    gamma1 : np.ndarray
        The one-particle spin-free reduced density matrix (sf-1-RDM).
    gamma2 : np.ndarray
        The two-particle spin-free reduced density matrix (sf-2-RDM).

    Returns
    -------
    np.ndarray
        The two-particle spin-free cumulant (sf-2-cumulant).
    """
    l2 = (
        gamma2
        - np.einsum("pr,qs->pqrs", gamma1, gamma1, optimize=True)
        + 0.5 * np.einsum("ps,qr->pqrs", gamma1, gamma1, optimize=True)
    )
    return l2


def make_3cumulant_sf(gamma1, gamma2, gamma3):
    """
    Compute the spin-free 3-cumulant from the 1-, 2-, and 3- spin-free RDMs.

    This can be useful for computing averaged cumulants, since one cannot simply average
    the 3-cumulants directly, as the relation between RDMs and cumulants is nonlinear.
    See text around eq. 7 of J. Chem. Phys. 148, 124106 (2018) for more details.

    Parameters
    ----------
    gamma1 : np.ndarray
        The one-particle spin-free reduced density matrix (sf-1-RDM).
    gamma2 : np.ndarray
        The two-particle spin-free reduced density matrix (sf-2-RDM).
    gamma3 : np.ndarray
        The three-particle spin-free reduced density matrix (sf-3-RDM).

    Returns
    -------
    np.ndarray
        The three-particle spin-free cumulant (sf-3-cumulant).
    """
    l3 = gamma3 - (
        +np.einsum("ps,qrtu->pqrstu", gamma1, gamma2, optimize=True)
        + np.einsum("qt,prsu->pqrstu", gamma1, gamma2, optimize=True)
        + np.einsum("ru,pqst->pqrstu", gamma1, gamma2, optimize=True)
    )
    l3 += 0.5 * (
        +np.einsum("pt,qrsu->pqrstu", gamma1, gamma2, optimize=True)
        + np.einsum("pu,qrts->pqrstu", gamma1, gamma2, optimize=True)
        + np.einsum("qs,prtu->pqrstu", gamma1, gamma2, optimize=True)
        + np.einsum("qu,prst->pqrstu", gamma1, gamma2, optimize=True)
        + np.einsum("rs,pqut->pqrstu", gamma1, gamma2, optimize=True)
        + np.einsum("rt,pqsu->pqrstu", gamma1, gamma2, optimize=True)
    )
    l3 += 2.0 * np.einsum("ps,qt,ru->pqrstu", gamma1, gamma1, gamma1, optimize=True)
    l3 -= (
        np.einsum("ps,qu,rt->pqrstu", gamma1, gamma1, gamma1, optimize=True)
        + np.einsum("pu,qt,rs->pqrstu", gamma1, gamma1, gamma1, optimize=True)
        + np.einsum("pt,qs,ru->pqrstu", gamma1, gamma1, gamma1, optimize=True)
    )
    l3 += 0.5 * (
        np.einsum("pt,qu,rs->pqrstu", gamma1, gamma1, gamma1, optimize=True)
        + np.einsum("pu,qs,rt->pqrstu", gamma1, gamma1, gamma1, optimize=True)
    )
    return l3
