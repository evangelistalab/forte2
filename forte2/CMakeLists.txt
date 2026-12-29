if (NOT SKBUILD)
  message(WARNING "\
  This CMake file is meant to be executed using 'scikit-build'. Running
  it directly will almost certainly not produce the desired result. If
  you are a user trying to install this package, please use the command
  below, which will install all necessary build dependencies, compile
  the package in an isolated environment, and then install it.
  =====================================================================
   $ pip install .
  =====================================================================
  If you are a software developer, and this is your own package, then
  it is usually much more efficient to install the build dependencies
  in your environment once and use the following command that avoids
  a costly creation of a new virtual environment at every compilation:
  =====================================================================
   $ pip install nanobind scikit-build-core[pyproject]
   $ pip install --no-build-isolation -ve .
  =====================================================================
  You may optionally add -Ceditable.rebuild=true to auto-rebuild when
  the package is imported. Otherwise, you need to re-run the above
  after editing C++ files.")
endif()

include(FetchContent)

# Option to enable/disable libcint integration
option(USE_LIBCINT "Enable libcint integration for two-center integrals" OFF)

if (USE_LIBCINT)
  # Fetch libcint directly from GitHub
  FetchContent_Declare(
    libcint
    GIT_REPOSITORY https://github.com/sunqm/libcint.git
    GIT_TAG v6.2.1    # "master", or specific commit/tag, e.g. v6.1.3
  )

  FetchContent_Populate(libcint)     # produces ${libcint_SOURCE_DIR} and ${libcint_BINARY_DIR}

  # Set option in cache *before* add_subdirectory so the subproject sees it.
  set(PYPZPX ON CACHE BOOL "Enable PYPZPX in libcint" FORCE)

  # configure/build in an isolated build dir:
  add_subdirectory(${libcint_SOURCE_DIR} ${libcint_BINARY_DIR} EXCLUDE_FROM_ALL)
endif()

# Try to import all Python components potentially needed by nanobind
find_package(Python 3.8
  REQUIRED COMPONENTS Interpreter Development.Module
  OPTIONAL_COMPONENTS Development.SABIModule)

# Import libint2
find_package(Libint2 2.8.1 CONFIG)
if (TARGET Libint2::cxx)
    get_target_property(_loc Libint2::int2 LOCATION)
    get_target_property(Libint2_CONFIGURATION Libint2::int2 Libint2_CONFIGURATION)
    message(STATUS "${Cyan}Found Libint2 ${Libint2_MAX_AM_ERI}${ColourReset}: ${_loc} (found version ${Libint2_VERSION})")
else()
    message(FATAL_ERROR "Suitable Libint2 could not be externally located as user insists")
endif()

# Import Eigen3
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
if (TARGET Eigen3::Eigen)
    message(STATUS "${Cyan}Found Eigen3${ColourReset}: ${Eigen3_DIR}")
else()
    message(FATAL_ERROR "Suitable Eigen3 could not be externally located as user insists")
endif()  

# Import nanobind through CMake's find_package mechanism
find_package(nanobind CONFIG REQUIRED)

# In a conda env, link the generic libblas, libcblas and liblapack, so the implementation
# can be switched at install time. Pass -DBLA_VENDOR=<vendor> to link a specific
# implementation instead.
if(NOT DEFINED BLA_VENDOR)
  # Under conda-build, CONDA_PREFIX is the build env; the libraries to link are in the
  # host env, PREFIX.
  if(DEFINED ENV{CONDA_BUILD} AND DEFINED ENV{PREFIX})
    set(_conda_env "$ENV{PREFIX}")
  elseif(DEFINED ENV{CONDA_PREFIX})
    set(_conda_env "$ENV{CONDA_PREFIX}")
  endif()
endif()
if(DEFINED _conda_env)
  set(BLA_VENDOR Generic)
  set(BLAS_ROOT "${_conda_env}")
  set(LAPACK_ROOT "${_conda_env}")
endif()
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)

# helpers/blas.h calls cblas_zdotc_sub. FindBLAS does not look for CBLAS. The vendor
# libraries it finds outside conda (OpenBLAS, MKL, Accelerate) contain CBLAS, but the
# generic conda libblas does not when it is the netlib variant, which is what
# conda-forge builds against. So in a conda env, link libcblas explicitly.
set(CBLAS_LIBRARIES "")
if(DEFINED _conda_env)
  find_library(CBLAS_LIBRARY NAMES cblas PATHS "${_conda_env}/lib" NO_DEFAULT_PATH)
  if(NOT CBLAS_LIBRARY)
    message(FATAL_ERROR "libcblas was not found in ${_conda_env}/lib. Install it with: conda install libcblas")
  endif()
  set(CBLAS_LIBRARIES "${CBLAS_LIBRARY}")
endif()
message(STATUS "${Cyan}Found BLAS${ColourReset}: ${BLAS_LIBRARIES} ${CBLAS_LIBRARIES}")
message(STATUS "${Cyan}Found LAPACK${ColourReset}: ${LAPACK_LIBRARIES}")

# We are now ready to compile the actual extension module
nanobind_add_module(
  # Name of the extension
  lib

  # Target the stable ABI for Python 3.12+, which reduces
  # the number of binary wheels that must be built. This
  # does nothing on older Python versions
  STABLE_ABI

  # Build libnanobind statically and merge it into the
  # extension (which itself remains a shared library)
  #
  # If your project builds multiple extensions, you can
  # replace this flag by NB_SHARED to conserve space by
  # reusing a shared libnanobind across libraries
  NB_STATIC

  # By default nanobind_add_module appends "-Os" (optimize for size)
  # This can override earlier -O flags. Passing this option stops
  # nanobind from appending -Os
  NOMINSIZE

  # Source code goes here
  api/forte2_api.cc
  api/cpp_helpers_api.cc
  api/ints_api.cc
  api/ci_helpers_api.cc
  api/det_api.cc
  api/dsrg_utils_api.cc
  api/sparse_ops_api.cc
  api/rdms_api.cc
  helpers/combinatorial.cc
  helpers/string_algorithms.cc
  integrals/basis.cc
  integrals/nuclear_repulsion.cc
  integrals/one_electron.cc
  integrals/one_electron_deriv.cc
  integrals/two_electron.cc
  integrals/two_electron_deriv.cc
  integrals/value_at_points.cc
  ci/ci_sigma_builder.cc
  ci/ci_sigma_builder_1rdm.cc
  ci/ci_sigma_builder_1trdm.cc
  ci/ci_sigma_builder_2rdm.cc
  ci/ci_sigma_builder_3rdm.cc
  ci/ci_sigma_builder_mixed_rdms.cc
  ci/ci_sigma_builder_harrison_zarrabian.cc
  ci/ci_sigma_builder_knowles_handy.cc
  determinant/ci_spin_adapter.cc
  ci/ci_strings.cc
  ci/ci_strings_makers.cc
  ci/ci_string_address.cc
  ci/ci_string_class.cc
  ci/ci_occupation.cc
  determinant/determinant_helpers.cc
  ci/rel_ci_sigma_builder.cc
  ci/rel_ci_sigma_builder_rdm.cc
  ci/rel_ci_sigma_builder_harrison_zarrabian.cc
  determinant/slater_rules.cc
  determinant/rel_slater_rules.cc
  dsrg/dsrg_utils.cc
  sci/sci_helper.cc
  sci/sci_helper_1rdm.cc
  sci/sci_helper_1trdm.cc
  sci/sci_helper_2rdm.cc
  sci/sci_helper_pt2_determ.cc
  sci/sci_helper_pt2_semistoch.cc
  sci/sci_helper_select_hbci.cc
  sci/sci_helper_sigma_build.cc
  sci/sci_helper_spin.cc
  sci/rel_sci_helper.cc
  sci/rel_sci_helper_rdm.cc
  sci/rel_sci_helper_select_hbci.cc
  sci/rel_sci_helper_sigma_build.cc
  sci/sci_strings.cc
  sparse/sparse_exp.cc
  sparse/sparse_operator.cc
  sparse/sparse_operator_hamiltonian.cc
  sparse/sparse_state_functions.cc
  sparse/sparse_state.cc
  sparse/sq_operator_string.cc
)

target_link_libraries(lib PRIVATE Libint2::int2)
target_link_libraries(lib PRIVATE Eigen3::Eigen)
target_link_libraries(lib PRIVATE ${BLAS_LIBRARIES} ${CBLAS_LIBRARIES} ${LAPACK_LIBRARIES})

# Conditionally link libcint and expose macro to C++
if (USE_LIBCINT)
  target_link_libraries(lib PRIVATE cint)
  target_compile_definitions(lib PRIVATE FORTE2_USE_LIBCINT=1)
else()
  target_compile_definitions(lib PRIVATE FORTE2_USE_LIBCINT=0)
endif()

target_include_directories(lib
  PUBLIC
    .
)

if (USE_LIBCINT)
  # Rename the cint library output, so we don't conflict with PySCF's libcint, if any
  set_target_properties(cint PROPERTIES
      OUTPUT_NAME "cint_forte2"  # This makes it libcint_forte2.dylib
  )
endif()

# Set rpath so the installed extension looks for companion libraries next to itself
set_target_properties(lib PROPERTIES
  INSTALL_RPATH "$<$<PLATFORM_ID:Darwin>:@loader_path>$<$<NOT:$<PLATFORM_ID:Darwin>>:$ORIGIN>"
)

# Install directive for scikit-build-core
install(TARGETS lib LIBRARY DESTINATION forte2)

if (USE_LIBCINT)
  # Install "libcint_forte2.<version>.dylib/so" (and shortened symlinks)
  install(TARGETS cint 
      LIBRARY DESTINATION forte2
  )
endif()

# Enable Release build with high optimization flags if not already set
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
endif()

# Optional: explicitly define optimization flags
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
