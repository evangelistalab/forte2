import math
from pathlib import Path

import numpy as np

from forte2.base_classes import ActiveSpaceDriver, ActiveSpaceSolver
from forte2.data import Z_TO_ATOM_SYMBOL
from forte2.integrals import overlap
from forte2.scf.scf_base import SCFBase
from forte2.system import System
from forte2.system.basis_utils import AM_LABELS

from .avas import AVAS


def write_molden(
    source,
    path="orbitals.molden",
    *,
    C=None,
    energies=None,
    occupations=None,
    symmetries=None,
    title=None,
) -> Path:
    """
    Write molecular orbitals to a Molden file.

    Parameters
    ----------
    source : Method or System
        An executed SCF, AVAS, or active-space driver or solver (``CI``,
        ``MCOptimizer``, ``CISolver``, ...), or a ``System`` together with ``C``.
    path : str or pathlib.Path, optional, default="orbitals.molden"
        Destination path.
    C : ndarray or list of ndarray, optional
        Only with a ``System``. AO coefficients of shape ``(nbf, nmo)``, or
        ``[C_alpha, C_beta]`` for unrestricted orbitals.
    energies, occupations : ndarray or list of ndarray, optional
        Only with a ``System``. Per-orbital values in the same layout as ``C``.
        Default to zero.
    symmetries : list of str or list of list of str, optional
        Only with a ``System``. Per-orbital symmetry labels. Default to ``"A"``.
    title : str, optional
        Text of the ``[Title]`` section.

    Returns
    -------
    pathlib.Path
        The path that was written.

    Notes
    -----
    SCF orbitals carry the SCF orbital energies and occupations projected from
    the SCF density. AVAS orbitals carry the reference Fock diagonal and
    projected occupations. Active-space orbitals carry the generalized Fock
    diagonal; occupations are 2 for core, the state-averaged 1-RDM diagonal for
    active, and 0 for virtual orbitals.
    """
    if isinstance(source, System):
        system = source
        C, energies, occupations, symmetries = _explicit_orbitals(
            system, C, energies, occupations, symmetries
        )
        title = title or "Forte2 orbitals"
    else:
        if any(x is not None for x in (C, energies, occupations, symmetries)):
            raise TypeError(
                "Orbital arrays can only be passed with a System. "
                "To write other orbitals of a method, pass method.system."
            )
        system = source.system
        C, energies, occupations, symmetries = _method_orbitals(source)
        title = title or f"Forte2 {type(source).__name__} orbitals"

    path = Path(path)
    path.write_text(
        _molden_text(system, title, C, energies, occupations, symmetries),
        encoding="ascii",
    )
    return path


def _explicit_orbitals(system, C, energies, occupations, symmetries):
    if C is None:
        raise TypeError("C is required when writing the orbitals of a System.")
    C = np.asarray(C)
    C = C.reshape(-1, *C.shape[-2:])
    if C.shape[0] > 2:
        raise ValueError("C must be one coefficient matrix or [C_alpha, C_beta].")
    if C.shape[1] != system.nbf:
        raise ValueError(
            f"MO coefficients must have nbf={system.nbf} rows, got {C.shape[1]}. "
            "Two-component orbitals cannot be written in Molden format."
        )
    shape = (C.shape[0], C.shape[2])
    energies = np.zeros(shape) if energies is None else np.reshape(energies, shape)
    occupations = (
        np.zeros(shape) if occupations is None else np.reshape(occupations, shape)
    )
    symmetries = (
        np.full(shape, "A") if symmetries is None else np.reshape(symmetries, shape)
    )
    return C, energies, occupations, symmetries


def _method_orbitals(method):
    name = type(method).__name__
    if not isinstance(method, (SCFBase, AVAS, ActiveSpaceDriver, ActiveSpaceSolver)):
        raise NotImplementedError(
            f"write_molden() cannot assign occupations to {name} orbitals. "
            "Pass method.system with C=..., energies=..., occupations=... instead."
        )
    if not method.executed:
        raise RuntimeError(f"{name} has not been run.")
    if method.two_component:
        raise NotImplementedError(
            "Two-component orbitals cannot be written in Molden format. Use "
            "forte2.write_orbital_cubes(..., format='2ccube') instead."
        )
    labels = method.mos.irrep_labels

    if isinstance(method, (ActiveSpaceDriver, ActiveSpaceSolver)):
        C = method.mos.C[0]
        mo_space = method.mo_space
        g1 = method.make_average_rdm(1)
        F = method.system.fock_builder.build_generalized_fock(
            C_core=C[:, mo_space.docc_indices],
            C_act=C[:, mo_space.active_indices],
            g1=g1,
        )
        occ = np.zeros(C.shape[1])
        occ[mo_space.docc_indices] = 2.0
        occ[mo_space.active_indices] = np.clip(np.diag(g1), 0.0, 2.0)
        return [C], [_diagonal(C, F)], [occ], labels[:1]

    # AVAS rotates orbitals of its RHF or ROHF parent.
    scf = method.parent_method if isinstance(method, AVAS) else method
    C = method.mos.C
    energies = [
        eps if np.array_equal(c, c_scf) else _diagonal(c, F)
        for c, c_scf, eps, F in zip(C, scf.C, scf.eps, scf.F, strict=True)
    ]
    # n_i = c_i^T S D S c_i; RHF stores only D_alpha.
    S = overlap(method.system)
    Da, Db = scf.D if len(scf.D) == 2 else (scf.D[0], scf.D[0])
    D = [Da + Db] if len(C) == 1 else [Da, Db]
    occupations = [
        np.clip(_diagonal(S @ c, d), 0.0, 2.0) for c, d in zip(C, D, strict=True)
    ]
    return C, energies, occupations, labels


def _diagonal(C, M):
    """Diagonal of C^T M C."""
    return np.einsum("mi,mn,ni->i", C, M, C)


def _molden_text(system, title, C, energies, occupations, symmetries):
    basis = system.basis
    if basis.max_l > 4:
        raise NotImplementedError(
            f"The Molden format defines shells up to g, but the basis has l={basis.max_l}."
        )

    lines = ["[Molden Format]", "[Title]", title, "", "[Atoms] AU"]
    for iatom, (Z, xyz) in enumerate(system.atoms, start=1):
        x, y, z = xyz
        symbol = Z_TO_ATOM_SYMBOL[int(Z)]
        lines.append(
            f"{symbol:<2s} {iatom:4d} {int(Z):4d} {x: .14f} {y: .14f} {z: .14f}"
        )
    lines += ["", "[5D7F]", "[9G]", "", "[GTO]"]

    # Shells are grouped by atom, in atom order.
    for iatom, (first, last) in enumerate(basis.center_first_and_last_shell, start=1):
        lines.append(f"{iatom} 0")
        for ishell in range(first, last):
            shell = basis[ishell]
            alpha = np.asarray(shell.exponents)
            # Forte2 coefficients include the primitive normalization; Molden
            # coefficients multiply normalized primitives.
            coeff = np.asarray(shell.coeff) / _primitive_norm(shell.l, alpha)
            lines.append(f" {AM_LABELS[shell.l]:<2s} {shell.nprim:4d} 1.00")
            lines += [f"  {a: .10E}  {c: .10E}" for a, c in zip(alpha, coeff)]
        lines.append("")

    offsets = basis.shell_offsets
    ao_order = [
        offsets[i] + j for i in range(basis.nshells) for j in _molden_order(basis[i].l)
    ]
    lines.append("[MO]")
    for Cs, eps, occ, sym, spin in zip(
        C, energies, occupations, symmetries, ("Alpha", "Beta")
    ):
        Cs = Cs[ao_order]
        for i in range(Cs.shape[1]):
            lines += [
                f"Sym= {sym[i]}",
                f"Ene= {eps[i]: .14f}",
                f"Spin= {spin}",
                f"Occup= {occ[i]: .14f}",
            ]
            lines += [f"{k:5d} {c: .14E}" for k, c in enumerate(Cs[:, i], start=1)]
    return "\n".join(lines) + "\n"


def _primitive_norm(l, alpha):
    """Normalization of the primitive x^l exp(-alpha r^2), as folded in by Libint."""
    double_factorial = math.prod(range(2 * l - 1, 0, -2))
    return np.sqrt(
        2.0**l * (2.0 * alpha) ** (l + 1.5) / (math.pi**1.5 * double_factorial)
    )


def _molden_order(l):
    """Forte2 index (CCA, m + l) of each function of a pure shell, in Molden order.

    Molden writes p as (x, y, z) and higher shells as m = 0, +1, -1, +2, -2, ...
    """
    if l == 1:
        return [2, 0, 1]
    return [l] + [l + s * m for m in range(1, l + 1) for s in (1, -1)]
