import copy
from dataclasses import dataclass, field, fields, asdict
from typing import Literal, get_args
import numpy as np
from numpy.typing import NDArray
import json

from forte2 import integrals
from forte2.lib.ints import Basis
from forte2.data import (
    ANGSTROM_TO_BOHR,
    DEBYE_TO_AU,
    DEBYE_ANGSTROM_TO_AU,
    Z_TO_ATOM_SYMBOL,
)
from forte2.helpers import (
    logger,
    invsqrt_matrix,
    canonical_orth,
    block_diag_2x2,
    print_metric_info,
)
from forte2.x2c import X2CHelper
from forte2.params import X2CParams
from forte2.jkbuilder import FockBuilder, FockBuilderOTF, FockBuilderScreened
from .build_basis import build_basis, build_basis_from_dict
from forte2.symmetry.symmetry_basis import SymmetryBasis
from .geom_utils import (
    GeometryHelper,
    parse_geometry,
    coords_to_atoms,
    coords_to_xyz,
)


@dataclass
class System:
    """
    A class to represent a quantum chemical system.

    Parameters
    ----------
    xyz : str
        A XYZ string representing the atomic coordinates.
    basis_set : str | dict
        The basis set to be used, either as a string (e.g. "cc-pvdz") or as a dictionary
        assigning potentially different basis sets to each atom (e.g. {"H": "sto-3g", "O": "cc-pvdz"}).
    auxiliary_basis_set : str | dict, optional
        The auxiliary basis set, either as a string or a dictionary (see `basis`).
    minao_basis : str | dict, optional, default="cc-pvtz-minao"
        The minimal atomic orbital basis set, used in IAO calculations, either as a string or a dictionary (see `basis`).
    x2c : X2CParams, optional, default=X2CParams()
        The X2C Hamiltonian to use (see :class:`X2CParams` for the options). The
        default, with ``x2c_type=None``, applies no X2C transformation; None is
        accepted and means the same.
    unit : str, optional, default="angstrom"
        The unit for the atomic coordinates. Can be "angstrom" or "bohr".
    overlap_ortho_rtol : float, optional, default=1e-8
        The relative tolerance for the orthogonalization of the overlap matrix.
    df_ortho_rtol : float | None, optional, default=None
        The relative tolerance for the orthogonalization of Coulomb metric in the density fitting procedure.
        If None, a complete Cholesky decomposition of the Coulomb metric is performed without truncation.
    cholesky_tei : bool, optional, default=False
        If True, auxiliary basis sets (if any) will be disregarded, and the B tensor will be built using the Cholesky decomposition of the 4D ERI tensor instead.
    cholesky_tol : float, optional, default=1e-6
        The tolerance for the Cholesky decomposition of the 4D ERI tensor. Only used if `cholesky_tei` is True.
    symmetry : bool, optional, default=False
        Whether to automatically detect the largest Abelian point group symmetry of the molecule.
        RHF, ROHF, and UHF preserve this symmetry during Fock diagonalization.
        This will center the molecule at its center of mass, reorient it along its principal axes of inertia,
        and move each atom by at most ``symmetry_tol`` to make the geometry exactly symmetric.
    symmetry_tol : float, optional, default=1e-4
        A symmetry operation is accepted when it maps every atom to within this distance,
        in bohr, of an atom of the same element.
    use_gaussian_charges : bool, optional, default=False
        Whether to use Gaussian nuclear charge distributions instead of point charges.
    jk_mem_thres_mb : float | None, optional, default=None
        If set, the Fock builder will have a memory footprint smaller than the threshold.
        If None, the the in-core Fock builder algorithm will be used with no special memory limit.
    integral_backend : str, optional, default="auto"
        The integral backend to use. Options are "auto", "libint2", and "libcint".
    df_screening_tol : float | None, optional, default=None
        If set, store the three-center integrals of significant pairs of basis functions only.
        A pair of shells is kept if any of its products has sqrt((mn|mn)) of at least this value (1e-6 is a good choice).
        This saves memory and time for molecules with more than about ten heavy atoms.
        Requires an auxiliary basis, and excludes `jk_mem_thres_mb`.

    Attributes
    ----------
    atoms : list[list[float, list[float, float, float]]]
        A list of tuples representing the atoms in the system, where each tuple contains the atomic charge and a tuple of coordinates (x, y, z).
    natoms : int
        The number of atoms in the system.
    atomic_charges : NDArray
        An array of atomic charges, shape (N,) where N is the number of atoms.
    atomic_positions : NDArray
        An array of atomic positions, shape (N, 3) where N is the number of atoms.
    center_of_mass : NDArray
        The center of mass of the system, shape (3,).
    centroid : NDArray
        The centroid (geometric center) of the system, shape (3,).
    nuclear_repulsion : float
        The nuclear repulsion energy of the system.
    atom_counts : dict[int : int]
        A dictionary mapping atomic numbers to their numbers in the system.
    atom_to_center : dict[int : list[int]]
        A dictionary mapping atomic numbers to a list of (0-based) indices of atoms of that type in the system.
    atom_map : dict[str, NDArray]
        For each symmetry operation of the point group, the index of the atom that each atom is mapped to.
    symmetry_basis : SymmetryBasis | None
        The symmetry-adapted orbital basis of the point group, built on first use. None in C1.
    basis : ints.Basis
        The basis set for the system, built from the provided `basis_set`.
    auxiliary_basis : ints.Basis
        The auxiliary basis set for the system, built from the provided `auxiliary_basis_set`.
    minao_basis : ints.Basis
        The minimal atomic orbital basis set, built from the provided `minao_basis_set`.
    Zsum : float
        The total nuclear charge of the system, calculated as the sum of atomic charges.
    nbf : int
        The number of basis functions in the system.
    nmo : int
        The number of linearly independent combinations of atomic orbitals in the system.
    naux : int
        The number of auxiliary basis functions in the system.
    nminao : int
        The number of minimal atomic orbital basis functions in the system.
    Xorth : NDArray
        The orthogonalization matrix for the basis functions.
    """

    xyz: str
    basis_set: str | dict
    # These are the arguments that users can provide at initialization.
    auxiliary_basis_set: str | dict = None
    minao_basis_set: str | dict = "cc-pvtz-minao"
    x2c: X2CParams = field(default_factory=X2CParams)
    unit: Literal["angstrom", "bohr"] = "angstrom"
    overlap_ortho_rtol: float = 1e-8
    df_ortho_rtol: float | None = None
    cholesky_tei: bool = False
    cholesky_tol: float = 1e-6
    symmetry: bool = False
    symmetry_tol: float = 1e-4
    use_gaussian_charges: bool = False
    jk_mem_thres_mb: float | None = None
    integral_backend: Literal["auto", "libint2", "libcint"] = "auto"
    df_screening_tol: float | None = None

    ### Non-init attributes
    atoms: list[list[float, list[float, float, float]]] = field(
        init=False, default=None
    )
    Zsum: float = field(init=False, default=None)
    nbf: int = field(init=False, default=None)
    nmo: int = field(init=False, default=None)
    naux: int = field(init=False, default=None)
    nminao: int = field(init=False, default=None)
    Xorth: NDArray = field(init=False, default=None)
    two_component: bool = field(init=False, default=False)
    # Basis set objects build from arguments provided at initialization.
    auxiliary_basis: Basis = field(init=False, default=None)

    def __post_init__(self):
        self._sanity_check()
        self._common_init()

    def _sanity_check(self):
        _valid_units = get_args(type(self).__annotations__["unit"])
        if self.unit not in _valid_units:
            raise ValueError(
                f"System.unit must be one of {_valid_units}, but got {self.unit}"
            )
        if self.overlap_ortho_rtol < 0:
            raise ValueError("overlap_ortho_rtol must be non-negative.")
        if self.df_ortho_rtol is not None and self.df_ortho_rtol < 0:
            raise ValueError("df_ortho_rtol must be non-negative.")
        if self.cholesky_tol < 0:
            raise ValueError("cholesky_tol must be non-negative.")
        if self.symmetry_tol < 0:
            raise ValueError("symmetry_tol must be non-negative.")
        if self.x2c is None:
            self.x2c = X2CParams()
        if not isinstance(self.x2c, X2CParams):
            raise ValueError(
                f"x2c must be an X2CParams instance or None, but got {type(self.x2c)}."
            )
        _valid_backends = get_args(type(self).__annotations__["integral_backend"])
        if self.integral_backend not in _valid_backends:
            raise ValueError(
                f"Invalid integral_backend: {self.integral_backend}. Must be one of {_valid_backends}."
            )

    def _common_init(self, skip_basis_init=False, atoms=None):
        self._init_geometry(atoms=atoms)
        if not skip_basis_init:
            self._init_basis()
        self._init_gaussian_charges()
        self.nuclear_repulsion = integrals.nuclear_repulsion(self)
        self._hcore_nr = None
        self._init_x2c()
        _S = integrals.overlap(self)
        self.Xorth, _, info = canonical_orth(_S, self.overlap_ortho_rtol)
        print_metric_info(info)
        self.nmo = int(info["n_kept"])
        self._symmetry_basis = None
        self.fock_builder = self._init_fock_builder()
        # The B tensors here are lazily evaluated, so no overhead if not used

    def with_geometry(self, coordinates, unit="bohr"):
        """
        Return a copy of this system with the atoms moved to new positions.
        The original System object is not modified.

        Parameters
        ----------
        coordinates : array_like
            New Cartesian coordinates, shape ``(natoms, 3)``. The atom ordering
            must match :attr:`atomic_charges`.
        unit : str, optional, default="bohr"
            The unit of `coordinates`, either "bohr" or "angstrom".

        Returns
        -------
        System
            A new system at the requested geometry.

        Raises
        ------
        NotImplementedError
            If ``symmetry=True``. Symmetry detection recenters the molecule on
            its center of mass and reorients it along its principal axes, so the
            returned system would not sit at the requested coordinates.
        ValueError
            If `coordinates` does not have shape ``(natoms, 3)``, or if `unit`
            is not "bohr" or "angstrom".
        """
        if self.symmetry:
            raise NotImplementedError(
                "with_geometry requires symmetry=False: symmetry detection reorients "
                "the molecule, so the new system would not be at the requested "
                "coordinates."
            )

        atoms = coords_to_atoms(self.atomic_charges, coordinates, unit=unit)

        # shallow copy of attributes only, the heavy attributes are
        # rebuilt with _common_init
        new = copy.copy(self)
        new.xyz = coords_to_xyz(self.atomic_charges, [atom[1] for atom in atoms])
        new.unit = "bohr"
        new._common_init(atoms=atoms)
        return new

    def save(self, filename):
        """
        Save the System object to a JSON file containing the initialization arguments and basis set data.

        Parameters
        ----------
        filename : str
            The base filename to save the System object. The JSON file will be saved as {filename}.json.
        """
        # Collect all user-provided initialization arguments
        d = {f.name: getattr(self, f.name) for f in fields(self) if f.init is True}
        # These arguments are explicitly not saved because the basis set data is saved separately
        # and are sufficient to reconstruct the basis set objects during loading.
        d["basis_set"] = None
        d["auxiliary_basis_set"] = None
        d["minao_basis_set"] = None
        # json.dump can't serialize an X2CParams instance; store its fields as a dict.
        d["x2c"] = asdict(self.x2c)

        res = {"init_args": d}
        res["basis_data"] = self.basis.serialize()
        if self.auxiliary_basis is not None:
            res["aux_basis_data"] = self.auxiliary_basis.serialize()
        if self.minao_basis is not None:
            res["minao_basis_data"] = self.minao_basis.serialize()
        with open(f"{filename}.json", "w", encoding="utf-8") as f:
            json.dump(res, f)

    @classmethod
    def load(cls, filename):
        with open(f"{filename}.json", "r", encoding="utf-8") as f:
            data = json.load(f)
            init_args = data["init_args"]
            if isinstance(init_args.get("x2c"), dict):
                init_args["x2c"] = X2CParams(**init_args["x2c"])
            system = cls.__new__(cls)
            for k, v in init_args.items():
                setattr(system, k, v)
            system._sanity_check()

            # Initialize basis sets from saved data
            if "basis_data" not in data:
                raise ValueError(f"Basis data not found")
            system.basis = build_basis_from_dict(data["basis_data"])
            if "aux_basis_data" in data:
                system.auxiliary_basis = build_basis_from_dict(data["aux_basis_data"])
            else:
                system.auxiliary_basis = None
            if "minao_basis_data" in data:
                system.minao_basis = build_basis_from_dict(data["minao_basis_data"])
            else:
                system.minao_basis = None

            system.nbf = system.basis.size
            system.naux = (
                system.auxiliary_basis.size if system.auxiliary_basis else None
            )
            system.nminao = system.minao_basis.size if system.minao_basis else None

        # Skip basis initialization
        system._common_init(skip_basis_init=True)
        return system

    def _init_geometry(self, atoms=None):
        self.atoms = parse_geometry(self.xyz, self.unit) if atoms is None else atoms
        self.geom_helper = GeometryHelper(
            self.atoms, symmetry=self.symmetry, tol=self.symmetry_tol
        )
        self.atoms = self.geom_helper.atoms
        self.Zsum = self.geom_helper.Zsum
        self.natoms = self.geom_helper.natoms
        self.atomic_charges = self.geom_helper.atomic_charges
        self.atomic_masses = self.geom_helper.atomic_masses
        self.atomic_positions = self.geom_helper.atomic_positions
        self.centroid = self.geom_helper.centroid
        self.center_of_mass = self.geom_helper.center_of_mass
        self.atom_counts = self.geom_helper.atom_counts
        self.atom_to_center = self.geom_helper.atom_to_center
        self.prin_atomic_positions = self.geom_helper.prin_atomic_positions
        self.point_group = self.geom_helper.point_group
        self.atom_map = self.geom_helper.atom_map

        logger.log_info1("Principal Atomic Positions (angstrom):")
        for (Z, _), r in zip(self.atoms, self.prin_atomic_positions):
            # rounding, then adding 0.0, prints tiny negative values as 0.0, not -0.0
            coords = " ".join(
                f"{round(x / ANGSTROM_TO_BOHR, 10) + 0.0:>16.10f}" for x in r
            )
            logger.log_info1(f"   {Z_TO_ATOM_SYMBOL[Z]:<3}{coords}")

    def _init_basis(self):
        self.basis = build_basis(self.basis_set, self.geom_helper)
        logger.log_info1(
            f"Parsed {self.natoms} atoms with basis set of {self.basis.size} functions."
        )

        if not self.cholesky_tei:
            if self.auxiliary_basis_set is not None:
                self.auxiliary_basis = build_basis(
                    self.auxiliary_basis_set, self.geom_helper
                )
            else:
                self.auxiliary_basis = None
        else:
            if self.auxiliary_basis_set is not None:
                logger.log_warning(
                    "Ignoring provided auxiliary basis sets since cholesky_tei=True!"
                )

        if self.minao_basis_set is not None:
            self.minao_basis = build_basis(self.minao_basis_set, self.geom_helper)
        else:
            self.minao_basis = None

        self.nbf = self.basis.size
        self.naux = self.auxiliary_basis.size if self.auxiliary_basis else None
        self.nminao = self.minao_basis.size if self.minao_basis else None

    def _init_gaussian_charges(self):
        self.gaussian_charge_basis = None
        if self.use_gaussian_charges:
            self.gaussian_charge_basis = build_basis(
                "gaussian_charge",
                self.geom_helper,
                embed_normalization_into_coefficients=False,
            )

    def load_basis_from_file(self, file_handle):
        """
        Initialize basis objects from a previously-saved JSON file produced by `save()`.
        """
        data = json.load(file_handle)
        if "basis_data" not in data:
            raise ValueError(f"Basis data not found")
        self.basis = build_basis_from_dict(data["basis_data"])
        if "aux_basis_data" in data:
            self.auxiliary_basis = build_basis_from_dict(data["aux_basis_data"])
        else:
            self.auxiliary_basis = None
        if "minao_basis_data" in data:
            self.minao_basis = build_basis_from_dict(data["minao_basis_data"])
        else:
            self.minao_basis = None

        self.nbf = self.basis.size
        self.naux = self.auxiliary_basis.size if self.auxiliary_basis else None
        self.nminao = self.minao_basis.size if self.minao_basis else None

    def _init_x2c(self):
        if self.x2c.x2c_type is not None:
            self.x2c_helper = X2CHelper(self)
        else:
            self.x2c_helper = None
        if self.x2c.x2c_type == "so":
            self.two_component = True

    def _init_fock_builder(self):
        if self.df_screening_tol is not None:
            if self.jk_mem_thres_mb is not None:
                raise ValueError(
                    "df_screening_tol and jk_mem_thres_mb cannot be used together."
                )
            return FockBuilderScreened(self, self.df_screening_tol)
        if self.jk_mem_thres_mb is not None and self.cholesky_tei:
            raise ValueError("If cholesky_tei is True, jk_mem_thres_mb must be None.")
        if self.jk_mem_thres_mb is not None and self.auxiliary_basis is None:
            raise ValueError(
                "If jk_mem_thres_mb is set, auxiliary_basis_set must be provided to determine the size of the B tensor."
            )
        if self.jk_mem_thres_mb is None:
            return FockBuilder(self)
        b_tensor_size_mb = 8 * self.naux * self.nbf**2 / (1024**2)
        metric_size_mb = 8 * self.naux**2 / (1024**2)
        if b_tensor_size_mb + metric_size_mb > self.jk_mem_thres_mb:
            logger.log_info1(
                f"Memory threshold of {self.jk_mem_thres_mb} MB is too low to store the B tensor and metric. Using on-the-fly Fock builder."
            )
            return FockBuilderOTF(
                self,
                jk_mem_thres_mb=self.jk_mem_thres_mb,
                backend=self.integral_backend,
            )
        elif 2 * b_tensor_size_mb + metric_size_mb > self.jk_mem_thres_mb:
            logger.log_info1(
                f"Memory threshold of {self.jk_mem_thres_mb} MB is too low to store the transposed B tensor. Using in-core Fock builder without storing transposed B tensor."
            )
            return FockBuilder(self, store_B_nPm=False)
        else:
            logger.log_info1(
                f"Memory threshold of {self.jk_mem_thres_mb} MB is sufficient to store the B tensor and metric. Using in-core Fock builder with stored B tensor."
            )
            return FockBuilder(self, store_B_nPm=True)

    def __repr__(self):
        return f"System(atoms={self.atoms}, basis_set={self.basis}, auxiliary_basis_set={self.auxiliary_basis})"

    def ints_overlap(self):
        """
        Return the overlap integrals for the system.

        Returns
        -------
        NDArray
            Overlap integrals matrix.
        """
        S = integrals.overlap(self)
        if self.two_component:
            S = block_diag_2x2(S)
        return S

    def ints_hcore(self):
        """
        Return the core Hamiltonian integrals for the system.

        Returns
        -------
        NDArray
            Core Hamiltonian integrals matrix.
        """
        if self.x2c.x2c_type is not None:
            H = self.x2c_helper.hcore_x2c()
        else:
            # computed once per geometry, and copied because the caller may change it
            if self._hcore_nr is None:
                self._hcore_nr = integrals.kinetic(self) + integrals.nuclear(self)
            H = self._hcore_nr.copy()
        if self.x2c.x2c_type != "so" and self.two_component:
            H = block_diag_2x2(H)
        return H

    def get_Xorth(self):
        """
        Return the orthonormalization matrix for the basis functions.

        Returns
        -------
        NDArray
            Orthonormalization matrix.
        """
        if self.two_component:
            return block_diag_2x2(self.Xorth)
        else:
            return self.Xorth

    @property
    def symmetry_basis(self):
        """
        The symmetry-adapted orbital basis of the point group, built on first use.

        Returns
        -------
        SymmetryBasis | None
            The symmetry basis, or None if the point group is C1.
        """
        if self.point_group == "C1":
            return None
        if self._symmetry_basis is None:
            # basis_utils imports System, so it cannot be imported at module level.
            from .basis_utils import BasisInfo

            # Spatial orbitals: the one-component overlap and orthogonalizer are used
            # even after a two-component method has set two_component.
            self._symmetry_basis = SymmetryBasis(
                self, BasisInfo(self, self.basis), integrals.overlap(self), self.Xorth
            )
        return self._symmetry_basis

    def nuclear_dipole(self, origin=None, unit="debye"):
        """
        Calculate the nuclear dipole moment of the system.

        Args
        ----
        origin : tuple[float, float, float], optional
            The origin point for the dipole calculation. If None, the Cartesian
            coordinate origin (0, 0, 0) is used.
        unit : str, optional, default="debye"
            The unit for the dipole moment. Can be "debye" or "au".

        Returns
        -------
        NDArray
            Nuclear dipole moment vector, shape (3,).
        """
        assert unit in ["debye", "au"], f"Invalid unit: {unit}. Use 'debye' or 'au'."
        charges = self.atomic_charges
        positions = self.atomic_positions.copy()
        if origin is not None:
            assert len(origin) == 3, "Origin must be a 3-element vector."
            positions -= np.array(origin)[np.newaxis, :]
        conversion_factor = 1.0 / DEBYE_TO_AU if unit == "debye" else 1.0
        return np.einsum("a,ax->x", charges, positions) * conversion_factor

    def nuclear_quadrupole(self, origin=None, unit="debye"):
        """
        Calculate the nuclear quadrupole moment of the system.

        Args
        ----
        origin : tuple[float, float, float], optional
            The origin point for the quadrupole calculation. If None, the
            Cartesian coordinate origin (0, 0, 0) is used.
        unit : str, optional, default="debye"
            The unit for the quadrupole moment. Can be "debye" or "au".

        Returns
        -------
        NDArray
            Nuclear quadrupole moment tensor, shape (3, 3).
        """
        assert unit in ["debye", "au"], f"Invalid unit: {unit}. Use 'debye' or 'au'."
        charges = self.atomic_charges
        positions = self.atomic_positions.copy()
        if origin is not None:
            assert len(origin) == 3, "Origin must be a 3-element vector."
            positions -= np.array(origin)[np.newaxis, :]
        nuc_quad = np.einsum("a,ax,ay->xy", charges, positions, positions)
        nuc_quad = 0.5 * (3 * nuc_quad - np.eye(3) * nuc_quad.trace())
        conversion_factor = 1.0 / DEBYE_ANGSTROM_TO_AU if unit == "debye" else 1.0
        return nuc_quad * conversion_factor


@dataclass
class ModelSystem:
    """
    A base class for model systems.
    One needs to specify the overlap, hcore, and eri tensors.
    The number of electrons needs be set by setting charge to -nel at runtime.
    """

    overlap: NDArray = field(init=False)
    hcore: NDArray = field(init=False)
    eri: NDArray = field(init=False)

    two_component: bool = field(init=False, default=False)

    def __post_init__(self):
        self.Zsum = 0  # total nuclear charge, here set to zero, so charge can be set to -nel later
        self.x2c = X2CParams()
        self.nuclear_repulsion = 0.0
        self.nbf = self.hcore.shape[0]
        self.nmo = self.nbf
        self.naux = 0
        self.Xorth, *_ = invsqrt_matrix(self.ints_overlap(), rtol=1e-13)
        self.symmetry = False
        self.point_group = "C1"
        self.df_ortho_rtol = None
        self.fock_builder = FockBuilder(self)
        self.fock_builder_corr = self.fock_builder

    def ints_overlap(self):
        return self.overlap

    def ints_hcore(self):
        return self.hcore

    def nuclear_repulsion_energy(self):
        return self.nuclear_repulsion

    def get_Xorth(self):
        return self.Xorth


@dataclass
class HubbardModel(ModelSystem):
    r"""
    A Hubbard model system.
    For a 1D chain, the Hamiltonian is given by:

    .. math::
        \hat{H} =
        -t \sum_i\sum_{\sigma\in\{\alpha,\beta\}}(\hat{a}_{i,\sigma}^{\dagger} \hat{a}_{i+1,\sigma}
            + \hat{a}_{i+1,\sigma}^{\dagger} \hat{a}_{i,\sigma})
        + U \sum_i \hat{n}_{i,\alpha} \hat{n}_{i,\beta},

    where :math:`\hat{a}_{i,\sigma}^{\dagger}` and :math:`\hat{a}_{i,\sigma}` and :math:`\hat{n}_{i,\sigma} = \hat{a}_{i,\sigma}^{\dagger} \hat{a}_{i,\sigma}` are the creation, annihilation, and number operator for spin :math:`\sigma` at site :math:`i`.

    Parameters
    ----------
    t : float
        Hopping parameter.
    U : float
        On-site interaction strength.
    nsites : int | tuple[int, int]
        Number of sites in the 1D chain, or a tuple for number of sites in the x and y directions.
    pbc : bool | tuple[bool, bool], optional, default=False
        Whether to apply 1D periodic boundary conditions. If a bool is provided but a 2D system is specified, it will be applied in both directions.
    """

    t: float
    U: float
    nsites: int | tuple[int, int]
    pbc: bool | tuple[bool, bool] = False

    def __post_init__(self):
        if isinstance(self.nsites, int):
            self.ndim = 1
        elif isinstance(self.nsites, tuple) and len(self.nsites) == 2:
            self.ndim = 2
        else:
            raise ValueError(
                "nsites must be an int for 1D or a tuple of two ints for 2D."
            )

        if self.ndim == 1:
            self._init_1d_hubbard_ints()
        elif self.ndim == 2:
            self._init_2d_hubbard_ints()

        super().__post_init__()

    def _init_1d_hubbard_ints(self):
        self.hcore = np.zeros((self.nsites, self.nsites))
        for i in range(self.nsites - 1):
            self.hcore[i, i + 1] = self.hcore[i + 1, i] = -self.t
        # periodic boundary conditions
        if self.pbc:
            self.hcore[0, self.nsites - 1] = self.hcore[self.nsites - 1, 0] = -self.t
        self.overlap = np.eye(self.nsites)

        self.eri = np.zeros((self.nsites,) * 4)
        for i in range(self.nsites):
            self.eri[i, i, i, i] = self.U

    def _init_2d_hubbard_ints(self):
        nsites_x, nsites_y = self.nsites
        nsites_flat = nsites_x * nsites_y

        if isinstance(self.pbc, bool):
            pbc_x = pbc_y = self.pbc
        elif isinstance(self.pbc, tuple) and len(self.pbc) == 2:
            pbc_x, pbc_y = self.pbc
        else:
            raise ValueError(
                "pbc must be a bool or a tuple of two bools for 2D systems."
            )

        # helper to map 2D coordinates to 1D index
        def site_index(i, j):
            return i * nsites_y + j

        # Hopping
        self.hcore = np.zeros((nsites_flat, nsites_flat))
        for i in range(nsites_x):
            for j in range(nsites_y):
                idx = site_index(i, j)
                if i < nsites_x - 1:
                    right_idx = site_index(i + 1, j)
                    self.hcore[idx, right_idx] = self.hcore[right_idx, idx] = -self.t
                if j < nsites_y - 1:
                    up_idx = site_index(i, j + 1)
                    self.hcore[idx, up_idx] = self.hcore[up_idx, idx] = -self.t

        # periodic boundary conditions, x-direction
        if pbc_x:
            for j in range(nsites_y):
                left_idx = site_index(nsites_x - 1, j)
                right_idx = site_index(0, j)
                self.hcore[left_idx, right_idx] = self.hcore[right_idx, left_idx] = (
                    -self.t
                )

        # periodic boundary conditions, y-direction
        if pbc_y:
            for i in range(nsites_x):
                down_idx = site_index(i, nsites_y - 1)
                up_idx = site_index(i, 0)
                self.hcore[down_idx, up_idx] = self.hcore[up_idx, down_idx] = -self.t

        # Overlap
        self.overlap = np.eye(nsites_flat)

        # On-site interaction
        self.eri = np.zeros((nsites_flat,) * 4)
        for i in range(nsites_flat):
            self.eri[i, i, i, i] = self.U
