from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from forte2.base_classes import Method
from forte2.helpers import logger
from forte2.helpers.matrix_functions import block_eigh
from forte2.state import MOSpace

from .dsrg_base import DSRGBase, DSRGHbar
from .dsrg_mrpt2 import DSRG_MRPT2
from .sa_dsrg_base import CumulantApproximation, _check_cumulant_approximation


@dataclass
class DSRG_FNO(Method):
    """
    Frozen natural orbitals (FNOs) for the spin-adapted DSRG perturbation theories.

    Runs DSRG-MRPT2 in the full virtual space, diagonalizes the virtual block of
    its unrelaxed 1-RDM, and keeps the leading natural orbitals. A downstream DSRG
    method works in the truncated virtual space and applies a second-order
    truncation correction: the full-space DSRG-MRPT2 effective Hamiltonian minus
    the truncated-space one, both at ``flow_param`` and both with the unrelaxed
    reference.

    Parameters
    ----------
    flow_param : float, optional, default=1.5
        The flow parameter of both DSRG-MRPT2 calculations ("s1" in ref. [1]).
        It is independent of the flow parameter of the method chained on.
    occupation_fraction : float, optional
        Keep the fewest leading natural orbitals whose occupation numbers add
        up to at least this fraction, in (0, 1), of the total ("p_o" in ref. [1]).
    occupation_cutoff : float, optional
        Keep the natural orbitals with an occupation number of at least this
        value ("n_kappa" in ref. [1]).
    num_virtuals : int, optional
        Keep this many leading natural orbitals. A fixed count keeps the
        truncation the same across geometries, but it can split a degenerate
        set of natural orbitals.
    degeneracy_tol : float, optional, default=1e-2
        With ``occupation_fraction``, keep extending the retained virtual space
        while the next occupation number is within this fraction of the last
        retained one, so that near-degenerate natural orbitals are kept or
        discarded together.
    frozen_core_orbitals, frozen_virtual_orbitals : int | list[int], optional
        Orbitals left out of the correlation treatment, as for `DSRG_MRPT2`.
        Downstream methods inherit them and cannot change them.
    cumulant_approximation : {"full", "1-qdsrg", "2-qdsrg", "2p-qdsrg"}, optional, default="full"
        The cumulants retained in both DSRG-MRPT2 calculations, as for
        `DSRG_MRPT2`. It is independent of the cumulant approximation of the
        method chained on.

    Give exactly one of ``occupation_fraction``, ``occupation_cutoff`` and
    ``num_virtuals``.

    Attributes
    ----------
    hbar_shift : DSRGHbar
        The truncation correction, which the method chained on applies.
    E_pt2 : float
        The full-space DSRG-MRPT2 energy, equal to the truncated-space one plus
        ``hbar_shift.e_dsrg``.
    natural_occupations : NDArray
        The occupation numbers of all virtual natural orbitals, in descending
        order.
    mos : MO
        The orbitals, with the virtual block rotated to natural orbitals in
        descending order of occupation.
    mo_space : MOSpace
        The orbital space, with the discarded natural orbitals frozen.

    Examples
    --------
    DSRG-MRPT3 at s = 2.0 in a virtual space truncated with DSRG-MRPT2 at
    s = 1.5::

        fno = DSRG_FNO(
            flow_param=1.5, occupation_fraction=0.98, frozen_core_orbitals=2
        )(mc)
        pt3 = DSRG_MRPT3(flow_param=2.0, relax_reference="iterate")(fno)
        pt3.run()

    References
    ----------
    .. [1] C. Li, S. Mao, R. Huang, and F. A. Evangelista, "Frozen Natural Orbitals for the State-Averaged Driven Similarity Renormalization Group",
           J. Chem. Theory Comput. 2024, 20, 4170-4181.
    """

    flow_param: float = 1.5
    occupation_fraction: float | None = None
    occupation_cutoff: float | None = None
    num_virtuals: int | None = None
    degeneracy_tol: float = 1e-2
    frozen_core_orbitals: int | list[int] = None
    frozen_virtual_orbitals: int | list[int] = None
    cumulant_approximation: CumulantApproximation = "full"

    hbar_shift: DSRGHbar | None = field(init=False, default=None)

    def __post_init__(self):
        self.requires = {"system", "mos", "mo_space"}
        self.provides = {"system", "mos", "mo_space"}
        self.requires_attrs |= {"ci_solver": None, "two_component": False}
        criteria = (self.occupation_fraction, self.occupation_cutoff, self.num_virtuals)
        if sum(c is not None for c in criteria) != 1:
            raise ValueError(
                "Specify exactly one of occupation_fraction, occupation_cutoff "
                "and num_virtuals."
            )
        if self.occupation_fraction == 1:
            raise ValueError(
                "occupation_fraction=1 would keep every virtual orbital."
                "Simply run the downstream method directly."
            )
        if (
            self.occupation_fraction is not None
            and not 0 < self.occupation_fraction < 1
        ):
            raise ValueError(
                f"occupation_fraction must be in (0, 1), got {self.occupation_fraction}."
            )
        if self.occupation_cutoff is not None and self.occupation_cutoff <= 0:
            raise ValueError(
                f"occupation_cutoff must be positive, got {self.occupation_cutoff}."
            )
        if self.num_virtuals is not None and self.num_virtuals < 1:
            raise ValueError(
                f"num_virtuals must be at least 1, got {self.num_virtuals}."
            )
        if self.degeneracy_tol < 0:
            raise ValueError(
                f"degeneracy_tol must be non-negative, got {self.degeneracy_tol}."
            )
        _check_cumulant_approximation(self.cumulant_approximation)

    def __call__(self, parent_method):
        if isinstance(parent_method, (DSRGBase, DSRG_FNO)):
            raise TypeError(
                f"DSRG_FNO cannot use {type(parent_method).__name__} as its "
                "reference. Use CI or MCOptimizer."
            )
        self._register_parent_method(parent_method)
        return self

    @property
    def ci_solver(self):
        """The reference's active-space solver, passed on unchanged."""
        return self.parent_method.ci_solver

    def run(self):
        if not self.parent_method.executed:
            self.parent_method.run()
        if not isinstance(self.parent_method.mo_space, MOSpace):
            raise NotImplementedError(
                "DSRG_FNO supports only MOSpace references, got "
                f"{type(self.parent_method.mo_space).__name__}."
            )

        logger.log_info1("\nDSRG-FNO: DSRG-MRPT2 in the full virtual space")
        full = DSRG_MRPT2(
            flow_param=self.flow_param,
            frozen_core_orbitals=self.frozen_core_orbitals,
            frozen_virtual_orbitals=self.frozen_virtual_orbitals,
            cumulant_approximation=self.cumulant_approximation,
            save_hbar=True,
            do_compute_1rdm_vv=True,
        )(self.parent_method)
        full.run()

        self.system = full.system
        self.natural_occupations, self.mos, self.mo_space = self._truncate(full)
        h_full = full.hbar
        # release the full-space integrals before the truncated-space solve
        del full

        logger.log_info1("\nDSRG-FNO: DSRG-MRPT2 in the truncated virtual space")
        trunc = DSRG_MRPT2(
            flow_param=self.flow_param,
            cumulant_approximation=self.cumulant_approximation,
            save_hbar=True,
        )(_TruncatedReference(self.system, self.mos, self.mo_space, self.ci_solver))
        trunc.run()

        self.hbar_shift = h_full - trunc.hbar
        self.E_pt2 = h_full.e_dsrg

        logger.log_info1(
            f"\nDSRG-FNO: truncation energy correction {self.hbar_shift.e_dsrg:.12f}"
        )

        self.executed = True
        return self

    def _truncate(self, pt2):
        """Rotate the virtual orbitals to natural orbitals and truncate."""
        gamma = pt2.rdm1_vv
        mo_space = pt2.mo_space
        virt = mo_space.virt
        contig = pt2.mos.permute(mo_space.orig_to_contig)

        # gamma is block diagonal by irrep, and the semicanonical virtuals keep
        # the irreps of the orbitals they replace
        irreps = np.asarray(contig.irrep_indices[0])[virt]
        occ, U_no, _ = block_eigh(gamma, irreps)
        order = np.argsort(-occ, kind="stable")
        occ, U_no = occ[order], U_no[:, order]
        if occ[-1] < 0:
            logger.log_warning(
                f"DSRG-FNO: {np.sum(occ < 0)} virtual natural orbitals have negative "
                f"occupation numbers, the most negative {occ[-1]:.6e}."
            )
        nkeep = _n_retained(
            occ,
            occupation_fraction=self.occupation_fraction,
            occupation_cutoff=self.occupation_cutoff,
            num_virtuals=self.num_virtuals,
            degeneracy_tol=self.degeneracy_tol,
        )

        U_virt = pt2.semicanonicalizer.U[virt, virt] @ U_no
        contig.C[0][:, virt] = contig.C[0][:, virt] @ U_virt
        for labels in (contig.irrep_indices[0], contig.irrep_labels[0]):
            old = labels[virt]
            labels[virt] = [old[i] for i in order]
        mos = contig.permute(mo_space.contig_to_orig)
        self._log_truncation(
            occ, nkeep, contig.irrep_indices[0][virt], contig.irrep_labels[0][virt]
        )

        # The virtual block is now in descending order of occupation, so the
        # discarded orbitals are its tail. Pass both frozen sets explicitly:
        # update_frozen_orbitals otherwise unfreezes the ones it is not given.
        discarded = np.asarray(mo_space.orig_to_contig)[virt][nkeep:]
        mo_space = mo_space.update_frozen_orbitals(
            frozen_core_orbitals=mo_space.frozen_core_orbitals,
            frozen_virtual_orbitals=sorted(
                mo_space.frozen_virtual_orbitals + discarded.tolist()
            ),
        )
        return occ, mos, mo_space

    def _log_truncation(self, occ, nkeep, irreps, irrep_labels):
        """Log the truncation criterion and the retained set.

        occ is in descending order, and irreps and irrep_labels give the irrep
        of each natural orbital in that order.
        """
        criterion = next(
            (name, value)
            for name, value in (
                ("occupation_fraction", self.occupation_fraction),
                ("occupation_cutoff", self.occupation_cutoff),
                ("num_virtuals", self.num_virtuals),
            )
            if value is not None
        )
        nvirt = len(occ)
        total = occ.sum()
        kept = occ[:nkeep].sum()
        lines = [
            "\nDSRG-FNO: virtual natural orbital truncation",
            f"  Criterion:                 {criterion[0]} = {criterion[1]}",
            f"  Kept orbitals:             {nkeep} of {nvirt}",
            f"  Kept occupation:           {kept:.6e} of {total:.6e} "
            f"({100 * kept / total:.4f}%)",
            f"  Smallest kept occupation:  {occ[nkeep - 1]:.6e}",
        ]
        if nkeep < nvirt:
            lines.append(f"  Largest discarded:         {occ[nkeep]:.6e}")
        irreps = np.asarray(irreps)
        if len(set(irreps)) > 1:
            per_irrep = ", ".join(
                f"{irrep_labels[np.flatnonzero(irreps == h)[0]]} "
                f"{np.sum(irreps[:nkeep] == h)}/{np.sum(irreps == h)}"
                for h in np.unique(irreps)
            )
            lines.append(f"  Kept per irrep:            {per_irrep}")
        logger.log_info1("\n".join(lines))


def _n_retained(
    occ: NDArray,
    occupation_fraction: float | None = None,
    occupation_cutoff: float | None = None,
    num_virtuals: int | None = None,
    degeneracy_tol: float = 1e-2,
) -> int:
    """The number of leading natural orbitals to keep, given descending ``occ``.

    The degeneracy extension applies to occupation_fraction only: an absolute
    cutoff keeps the retained set independent of other, noninteracting
    fragments, and a fixed count stays fixed.
    """
    nvirt = len(occ)
    if num_virtuals is not None:
        if num_virtuals > nvirt:
            raise ValueError(
                f"num_virtuals is {num_virtuals}, but there are only {nvirt} "
                "virtual orbitals."
            )
        return num_virtuals

    if occupation_cutoff is not None:
        nkeep = int(np.sum(occ >= occupation_cutoff))
        if nkeep == 0:
            raise ValueError("The truncation criterion discards every virtual orbital.")
        return nkeep

    cumulative = np.cumsum(occ)
    nkeep = int(np.argmax(cumulative >= occupation_fraction * cumulative[-1])) + 1
    while nkeep < nvirt and (
        occ[nkeep - 1] - occ[nkeep] < degeneracy_tol * occ[nkeep - 1]
    ):
        nkeep += 1
    return nkeep


@dataclass
class _TruncatedReference(Method):
    """The parent's reference, handed to DSRG-MRPT2 in the truncated space."""

    system: object
    mos: object
    mo_space: object
    ci_solver: object

    def __post_init__(self):
        self.provides = {"system", "mos", "mo_space"}
        self.two_component = False
        self.called = True
        self.executed = True

    def __call__(self, parent_method):
        raise NotImplementedError("_TruncatedReference is never bound to a parent.")

    def run(self):
        return self
