List of Forte2 capabilities
===========================

Forte2 is still under active development, with a focus on multi-reference and relativistic methods.
Here is a (non-exhaustive) list of the current capabilities of Forte2:

* Support for density-fitted or Cholesky-decomposed integrals (no support for conventional, 4-index integrals)
* Support for arbitrary model Hamiltonians
* Support for molecular symmetry (the largest Abelian subgroup) in Hartree-Fock and post-Hartree-Fock methods, including irrep occupation constraints for Hartree-Fock (see :doc:`symmetry`)
* Support for the finite (Gaussian-distributed) nuclear charge model [1]_
* Scalar and vector relativistic Hamiltonians (see :doc:`relativistic`)
  
  * Spin-free 1-electron exact two-component (sf-1eX2C) [2]_
  * Spin-orbit 1-electron exact two-component (so-1eX2C) [2]_
  * Spin-free and spin-orbit SAP-X2C with model two-electron picture-change effects [9]_
  * Various empirical scaling schemes to approximate two-electron spin-orbit couplings ("Boettger factors") [3]_
  * Picture change correction of one-electron property operators, applied by default when X2C is active

* Flavors of Hartree-Fock theory
  
  * Restricted Hartree-Fock (RHF)
  * Restricted Open-Shell Hartree-Fock (ROHF)
  * Unrestricted Hartree-Fock (UHF)
  * Generalized Hartree-Fock (GHF)

* A flexible configuration interaction (CI) module
  
  * Spin-adapted CI (CSF basis) for non-relativistic Hamiltonians
  * Support for generalized active spaces (GAS) / occupation-restricted multiple active spaces (ORMAS)
  * Two-component CI for relativistic Hamiltonians
  * Heat-bath configuration interaction (HBCI) with support for excited states and occupation restrictions [7]_
  * Overlaps between one- or two-component CI wavefunctions that differ in orbitals, geometry, or basis set [10]_ [11]_
  * Spin-adapted density matrix renormalization group (DMRG) through block2, with state averaging, point-group symmetry, spin-free and spin-dependent RDMs up to third order, DMRG-SCF, and checkpoints to restart from [17]_. This requires block2 (see :ref:`install-block2`).
  
* Multi-configuration self-consistent field (MCSCF) methods
  
  * Support for CAS-SCF and GAS-SCF/ORMAS-SCF, with state-averaging
  * Two-component CAS/GAS/ORMAS-SCF
  * Atomic valence active space (AVAS) active space selection (support for both one- and two-component Hartree-Fock) [4]_

* Multi-reference driven similarity renormalization group (MR-DSRG) methods
  
  * Non-relativistic DSRG-MRPT2 with reference relaxation and state-averaging [8]_
  * Non-relativistic DSRG-MRPT3 with reference relaxation and state-averaging [12]_
  * Frozen natural orbitals (FNOs) for non-relativistic DSRG-MRPT2 and DSRG-MRPT3, with a second-order truncation correction [18]_
  * Local natural orbital (LNO) DSRG-MRPT3 with reference relaxation and state-averaging, for non-relativistic references without point-group symmetry
  * Two-component relativistic DSRG-MRPT2 with reference relaxation and state-averaging [13]_
  * Non-relativistic (Q)DSRG with cumulant truncation for quantum-ready effective Hamiltonians [15]_, including λ₂-DSRG-MRPT2 [16]_
  
* Nuclear gradients and geometry optimization (see :doc:`gradients`)

  * Density-fitted analytic gradients for RHF, UHF, GHF, and CASSCF/GASSCF, including single roots of state-averaged CASSCF
  * Finite-difference gradients of any method
  * Geometry optimization with either kind of gradient

* Various orbital manipulation routines
  
  * Zeroth order active space embedding theory (ASET(0)) [5]_
  * Intrinsic atomic orbitals (IAO) [6]_
  * Orbital localization: intrinsic bond orbitals (IBO) [6]_ and Pipek-Mezey orbitals with IAO, Löwdin, or Mulliken charges [14]_
  * A cube file generator for visualizing molecular orbitals
  

References
----------
.. [1] Visscher, L.; Dyall, K. G. Dirac-Fock Atomic Electronic Structure Calculations Using Different Nuclear Charge Distributions. Atomic Data and Nuclear Data Tables 1997, 67 (2), 207-224. https://doi.org/10.1006/adnd.1997.0751.
.. [2] Liu, W.; Peng, D. Exact Two-Component Hamiltonians Revisited. The Journal of Chemical Physics 2009, 131 (3), 031104. https://doi.org/10.1063/1.3159445.
.. [3] Ehrman, J.; Martinez-Baez, E.; Jenkins, A. J.; Li, X. Improving One-Electron Exact-Two-Component Relativistic Methods with the Dirac-Coulomb-Breit-Parameterized Effective Spin-Orbit Coupling. J. Chem. Theory Comput. 2023, 19 (17), 5785-5790. https://doi.org/10.1021/acs.jctc.3c00479.
.. [4] Sayfutyarova, E. R.; Sun, Q.; Chan, G. K.-L.; Knizia, G. Automated Construction of Molecular Active Spaces from Atomic Valence Orbitals. J. Chem. Theory Comput. 2017, 13 (9), 4063-4078. https://doi.org/10.1021/acs.jctc.7b00128.
.. [5] He, N.; Evangelista, F. A. A Zeroth-Order Active-Space Frozen-Orbital Embedding Scheme for Multireference Calculations. The Journal of Chemical Physics 2020, 152 (9), 094107. https://doi.org/10.1063/1.5142481.
.. [6] Knizia, G. Intrinsic Atomic Orbitals: An Unbiased Bridge between Quantum Theory and Chemical Concepts. J. Chem. Theory Comput. 2013, 9 (11), 4834-4843. https://doi.org/10.1021/ct400687b.
.. [7] Holmes, A. A.; Umrigar, C. J.; Sharma, S. Excited States Using Semistochastic Heat-Bath Configuration Interaction. J. Chem. Phys. 2017, 147 (16), 164111. https://doi.org/10.1063/1.4998614.
.. [8] Li, C.; Evangelista, F. A. Multireference Driven Similarity Renormalization Group: A Second-Order Perturbative Analysis. J. Chem. Theory Comput. 2015, 11 (5), 2097-2108. https://doi.org/10.1021/acs.jctc.5b00134.
.. [9] Surjuse, K. A.; Valeev, E. F. SAP-X2C: Optimally-Simple Two-Component Relativistic Hamiltonian with Size-Intensive Picture Change. J. Chem. Theory Comput. 2026, 22 (7), 3443-3452. https://doi.org/10.1021/acs.jctc.6c00032.
.. [10] Plasser, F.; Ruckenbauer, M.; Mai, S.; Oppel, M.; Marquetand, P.; González, L. Efficient and Flexible Computation of Many-Electron Wave Function Overlaps. J. Chem. Theory Comput. 2016, 12 (3), 1207-1219. https://doi.org/10.1021/acs.jctc.5b01148.
.. [11] Malmqvist, P. Å. Calculation of Transition Density Matrices by Nonunitary Orbital Transformations. Int. J. Quantum Chem. 1986, 30 (4), 479-494. https://doi.org/10.1002/qua.560300404.
.. [12] Li, C.; Evangelista, F. A. Driven Similarity Renormalization Group: Third-Order Multireference Perturbation Theory. J. Chem. Phys. 2017, 146 (12), 124132. https://doi.org/10.1063/1.4979016.
.. [13] Zhao, Z.; Evangelista, F. A. One-Step Relativistic Driven Similarity Renormalization Group Multireference Perturbation Theory. J. Chem. Theory Comput. 2026, 22 (14), 7230-7248. https://doi.org/10.1021/acs.jctc.6c00935.
.. [14] Pipek, J.; Mezey, P. G. A Fast Intrinsic Localization Procedure Applicable for Ab Initio and Semiempirical Linear Combination of Atomic Orbital Wave Functions. J. Chem. Phys. 1989, 90 (9), 4916-4926. https://doi.org/10.1063/1.456588.
.. [15] Huang, R.; Li, C.; Evangelista, F. A. Leveraging Small-Scale Quantum Computers with Unitarily Downfolded Hamiltonians. PRX Quantum 2023, 4 (2), 020313. https://doi.org/10.1103/PRXQuantum.4.020313.
.. [16] Li, S.; Misiewicz, J. P.; Evangelista, F. A. Intruder-Free Cumulant-Truncated Driven Similarity Renormalization Group Second-Order Multireference Perturbation Theory. J. Chem. Phys. 2023, 159 (11), 114106. https://doi.org/10.1063/5.0159403.
.. [17] Zhai, H.; Larsson, H. R.; Lee, S.; Cui, Z.-H.; Zhu, T.; Sun, C.; Peng, L.; Peng, R.; Liao, K.; Tölle, J.; Yang, J.; Li, S.; Chan, G. K.-L. Block2: A Comprehensive Open Source Framework to Develop and Apply State-of-the-Art DMRG Algorithms in Electronic Structure and Beyond. J. Chem. Phys. 2023, 159 (23), 234801. https://doi.org/10.1063/5.0180424.
.. [18] Li, C.; Mao, S.; Huang, R.; Evangelista, F. A. Frozen Natural Orbitals for the State-Averaged Driven Similarity Renormalization Group. J. Chem. Theory Comput. 2024, 20 (10), 4170-4181. https://doi.org/10.1021/acs.jctc.4c00152.
