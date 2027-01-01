#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/optional.h>

#include "determinant/determinant.h"
#include "determinant/determinant_helpers.h"
#include "determinant/configuration.hpp"
#include "determinant/slater_rules.h"
#include "determinant/rel_slater_rules.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace forte2 {

namespace {
void export_determinant_api(nb::module_& m);
void export_spinor_determinant_api(nb::module_& m);
void export_configuration_api(nb::module_& m);
void export_determinant_helpers_api(nb::module_& m);
void export_slater_rules_api(nb::module_& m);
void export_rel_slater_rules_api(nb::module_& m);
} // namespace

void export_det_api(nb::module_& m) {
    nb::module_ sub_m = m.def_submodule("det", "Determinants and their operations");

    export_determinant_api(sub_m);

    export_spinor_determinant_api(sub_m);

    export_configuration_api(sub_m);

    export_determinant_helpers_api(sub_m);

    export_slater_rules_api(sub_m);

    export_rel_slater_rules_api(sub_m);
}

namespace {
void check_spinor_bounds(size_t n) {
    if (n >= SpinorDeterminant::size()) {
        throw std::out_of_range("Spinor index " + std::to_string(n) +
                                " is out of range for SpinorDeterminant with capacity " +
                                std::to_string(SpinorDeterminant::size()) + ".");
    }
}

void export_determinant_api(nb::module_& sub_m) {
    nb::class_<Determinant>(sub_m, "Determinant")
        .def(nb::init<const Determinant&>())
        .def(
            "__init__",
            [](Determinant* d, std::string str) {
                new (d) Determinant{};
                d->clear();
                if (str.size() > Determinant::norb()) {
                    throw std::runtime_error("Determinant string must be of length " +
                                             std::to_string(Determinant::norb()));
                }
                for (int i = 0; i < str.size(); ++i) {
                    if (str[i] == '2') {
                        d->set_na(i, true);
                        d->set_nb(i, true);
                    } else if (str[i] == 'a') {
                        d->set_na(i, true);
                    } else if (str[i] == 'b') {
                        d->set_nb(i, true);
                    } else if (str[i] == '0') {
                        // do nothing, the orbital is empty
                    } else {
                        throw std::runtime_error(
                            "Determinant: Invalid character in determinant string: |" + str +
                            "> (all characters must be 0, 2, a, or b)");
                    }
                }
            },
            "str"_a, "Build a determinant from a string representation")
        .def_static("zero", &Determinant::zero, "Create a zero determinant with no electrons")
        .def_prop_ro_static(
            "maxnorb", [](nb::object /* self */) { return Determinant::norb(); },
            "The maximum number of orbitals supported by the Determinant class")
        .def(
            "__eq__", [](const Determinant& a, const Determinant& b) { return a == b; },
            "Check if two determinants are equal")
        .def(
            "__lt__", [](const Determinant& a, const Determinant& b) { return a < b; },
            "Check if a determinant is less than another determinant")
        .def(
            "__hash__", [](const Determinant& d) { return Determinant::Hash{}(d); },
            "Get the hash of the determinant")
        .def(
            "__repr__", [](Determinant& d) { return str(d); },
            "String representation of the determinant")
        .def(
            "set_na",
            [](Determinant& d, size_t n, bool value) {
                d.check_index_bounds(n, "(alpha orbital)");
                d.set_na(n, value);
            },
            "n"_a, "value"_a, "Set the occupation of an alpha orbital")
        .def(
            "set_nb",
            [](Determinant& d, size_t n, bool value) {
                d.check_index_bounds(n, "(beta orbital)");
                d.set_nb(n, value);
            },
            "n"_a, "value"_a, "Set the occupation of a beta orbital")
        .def(
            "na",
            [](const Determinant& d, size_t n) {
                d.check_index_bounds(n, "(alpha orbital)");
                return d.na(n);
            },
            "n"_a, "Is orbital n occupied by an alpha electron?")
        .def(
            "nb",
            [](const Determinant& d, size_t n) {
                d.check_index_bounds(n, "(beta orbital)");
                return d.nb(n);
            },
            "n"_a, "Is orbital n occupied by a beta electron?")
        .def("count_alpha", &Determinant::count_alpha, "Count the number of alpha electrons")
        .def("count_beta", &Determinant::count_beta, "Count the number of beta electrons")
        .def(
            "count", [](Determinant& d) { return d.count_alpha() + d.count_beta(); },
            "Count the total number of electrons")
        .def(
            "create_alpha",
            [](Determinant& d, size_t n) {
                d.check_index_bounds(n, "(alpha orbital)");
                return d.create_alpha(n);
            },
            "n"_a,
            "Apply an alpha creation operator to the determinant at the specified orbital index "
            "and return the sign")
        .def(
            "create_beta",
            [](Determinant& d, size_t n) {
                d.check_index_bounds(n, "(beta orbital)");
                return d.create_beta(n);
            },
            "n"_a,
            "Apply a beta creation operator to the determinant at the specified orbital index and "
            "return the sign")
        .def(
            "destroy_alpha",
            [](Determinant& d, size_t n) {
                d.check_index_bounds(n, "(alpha orbital)");
                return d.destroy_alpha(n);
            },
            "n"_a,
            "Apply an alpha destruction operator to the determinant at the specified orbital "
            "index and return the sign")
        .def(
            "destroy_beta",
            [](Determinant& d, size_t n) {
                d.check_index_bounds(n, "(beta orbital)");
                return d.destroy_beta(n);
            },
            "n"_a,
            "Apply a beta destruction operator to the determinant at the specified orbital index "
            "and return the sign")
        .def("excitation_connection", &Determinant::excitation_connection,
             "Describe the excitation connection of a determinant d, relative to this one."
             "The excitation connection is defined as the creation and annihilation operators that "
             "need to be applied to this determinant to obtain d. The excitation connection is a "
             "vector of 4 vectors:"
             "[[alfa annihilation], [alfa creation],"
             "[beta annihilation], [beta creation]]")
        .def("spin_flip", &Determinant::spin_flip,
             "Spin flip the determinant, i.e., swap alpha and beta orbitals")
        .def(
            "str", [](const Determinant& d, size_t n) { return str(d, n); },
            "n"_a = Determinant::norb(), "Get the string representation of the Slater determinant")
        .def(
            "_slater_sign",
            [](const Determinant& d, size_t n) {
                d.check_index_bounds(n / 2, "(orbital index)");
                return d.slater_sign(n);
            },
            "Get the sign of the Slater determinant")
        .def(
            "_slater_sign_aa",
            [](const Determinant& d, size_t n, size_t m) {
                d.check_index_bounds(n, "(first alpha orbital index)");
                d.check_index_bounds(m, "(second alpha orbital index)");
                return d.slater_sign_aa(n, m);
            },
            "n"_a, "m"_a, "Get the alpha-alpha pair sign of the Slater determinant")
        .def(
            "_slater_sign_bb",
            [](const Determinant& d, size_t n, size_t m) {
                d.check_index_bounds(n, "(first beta orbital index)");
                d.check_index_bounds(m, "(second beta orbital index)");
                return d.slater_sign_bb(n, m);
            },
            "n"_a, "m"_a, "Get the beta-beta pair sign of the Slater determinant")
        .def(
            "_slater_sign_reverse",
            [](const Determinant& d, size_t n) {
                d.check_index_bounds(n / 2, "(orbital index)");
                return d.slater_sign_reverse(n);
            },
            "Get the sign of the Slater determinant");
}

void export_spinor_determinant_api(nb::module_& sub_m) {
    nb::class_<SpinorDeterminant>(sub_m, "SpinorDeterminant")
        .def(nb::init<const SpinorDeterminant&>())
        .def(
            "__init__",
            [](SpinorDeterminant* d, const std::string& occ) {
                if (occ.size() > SpinorDeterminant::size()) {
                    throw std::invalid_argument("SpinorDeterminant string must be at most " +
                                                std::to_string(SpinorDeterminant::size()) +
                                                " characters long.");
                }
                new (d) SpinorDeterminant(SpinorDeterminant::zero());
                for (size_t p = 0; p < occ.size(); ++p) {
                    if (occ[p] == '1') {
                        d->set_bit(p, true);
                    } else if (occ[p] != '0') {
                        throw std::invalid_argument("SpinorDeterminant: invalid character in |" +
                                                    occ + "> (all characters must be 0 or 1)");
                    }
                }
            },
            "occ"_a,
            "Build a spinor determinant from a string of 0s and 1s (character p is spinor p)")
        .def_static("zero", &SpinorDeterminant::zero,
                    "Create a spinor determinant with no electrons")
        .def_prop_ro_static(
            "maxnspinor", [](nb::object /* self */) { return SpinorDeterminant::size(); },
            "The maximum number of spinors")
        .def(
            "__eq__", [](const SpinorDeterminant& a, const SpinorDeterminant& b) { return a == b; },
            "Check if two spinor determinants are equal")
        .def(
            "__lt__", [](const SpinorDeterminant& a, const SpinorDeterminant& b) { return a < b; },
            "Check if a spinor determinant is less than another")
        .def(
            "__hash__", [](const SpinorDeterminant& d) { return SpinorDeterminant::Hash{}(d); },
            "Get the hash of the spinor determinant")
        .def(
            "__repr__",
            [](const SpinorDeterminant& d) {
                return d.str(d.count() > 0 ? d.find_last_one() + 1 : 0);
            },
            "Occupation string up to the last occupied spinor")
        .def(
            "get",
            [](const SpinorDeterminant& d, size_t p) {
                check_spinor_bounds(p);
                return d.get_bit(p);
            },
            "p"_a, "Is spinor p occupied?")
        .def(
            "set",
            [](SpinorDeterminant& d, size_t p, bool value) {
                check_spinor_bounds(p);
                d.set_bit(p, value);
            },
            "p"_a, "value"_a, "Set the occupation of spinor p")
        .def(
            "create",
            [](SpinorDeterminant& d, size_t p) {
                check_spinor_bounds(p);
                return d.create(p);
            },
            "p"_a, "Apply a creation operator on spinor p and return the sign, or 0 if occupied")
        .def(
            "destroy",
            [](SpinorDeterminant& d, size_t p) {
                check_spinor_bounds(p);
                return d.destroy(p);
            },
            "p"_a, "Apply an annihilation operator on spinor p and return the sign, or 0 if empty")
        .def(
            "slater_sign",
            [](const SpinorDeterminant& d, size_t p) {
                check_spinor_bounds(p);
                return d.slater_sign(p);
            },
            "p"_a, "Parity sign of the occupied spinors below p")
        .def(
            "count", [](const SpinorDeterminant& d) { return d.count(); },
            "Count the number of electrons")
        .def(
            "str",
            [](const SpinorDeterminant& d, size_t n) {
                if (n > 0) {
                    check_spinor_bounds(n - 1);
                }
                return d.str(n);
            },
            "n"_a = SpinorDeterminant::size(), "Occupation string of the first n spinors")
        .def(
            "to_determinant", [](const SpinorDeterminant& d) { return to_determinant(d); },
            "The same bits as a Determinant, for use as a SparseState key")
        .def_static(
            "from_determinant", [](const Determinant& d) { return from_determinant(d); }, "d"_a,
            "The SparseState key d as a spinor determinant");
}

void export_configuration_api(nb::module_& sub_m) {
    nb::class_<Configuration>(sub_m, "Configuration")
        .def(nb::init<>(), "Build an empty configuration")
        .def(nb::init<const Determinant&>(), "Build a configuration from a determinant")
        .def(
            "str", [](const Configuration& a, int n) { return str(a, n); },
            "n"_a = Configuration::norb(),
            "Get the string representation of the Slater determinant")
        .def("is_empty", &Configuration::is_empty, "n"_a, "Is orbital n empty?")
        .def("is_docc", &Configuration::is_docc, "n"_a, "Is orbital n doubly occupied?")
        .def("is_socc", &Configuration::is_socc, "n"_a, "Is orbital n singly occupied?")
        .def("set_occ", &Configuration::set_occ, "n"_a, "value"_a,
             "Set the occupation value of an orbital")
        .def("count_docc", &Configuration::count_docc,
             "Count the number of doubly occupied orbitals")
        .def("count_socc", &Configuration::count_socc,
             "Count the number of singly occupied orbitals")
        .def(
            "get_docc_vec",
            [](const Configuration& c) {
                int dim = c.count_docc();
                std::vector<int> l(dim);
                c.get_docc_vec(Configuration::norb(), l);
                return l;
            },
            "Get a list of the doubly occupied orbitals")
        .def(
            "get_socc_vec",
            [](const Configuration& c) {
                int dim = c.count_socc();
                std::vector<int> l(dim);
                c.get_socc_vec(Configuration::norb(), l);
                return l;
            },
            "Get a list of the singly occupied orbitals")
        .def(
            "__repr__", [](const Configuration& a) { return str(a); },
            "Get the string representation of the configuration")
        .def(
            "__str__", [](const Configuration& a) { return str(a); },
            "Get the string representation of the configuration")
        .def(
            "__eq__", [](const Configuration& a, const Configuration& b) { return a == b; },
            "Check if two configurations are equal")
        .def(
            "__lt__", [](const Configuration& a, const Configuration& b) { return a < b; },
            "Check if a configuration is less than another configuration")
        .def(
            "__hash__", [](const Configuration& a) { return Configuration::Hash()(a); },
            "Get the hash of the configuration");
}

void export_determinant_helpers_api(nb::module_& sub_m) {
    sub_m.def(
        "hilbert_space",
        [](size_t nmo, size_t na, size_t nb, size_t nirrep, std::vector<int> mo_symmetry,
           int symmetry) { return make_hilbert_space(nmo, na, nb, nirrep, mo_symmetry, symmetry); },
        "nmo"_a, "na"_a, "nb"_a, "nirrep"_a = 1, "mo_symmetry"_a = std::vector<int>(),
        "symmetry"_a = 0,
        "Generate the Hilbert space for a given number of electrons and orbitals."
        "If information about the symmetry of the MOs is not provided, it assumes that all MOs "
        "have symmetry 0.");
    sub_m.def(
        "hilbert_space",
        [](size_t nmo, size_t na, size_t nb, Determinant ref, int truncation, size_t nirrep,
           std::vector<int> mo_symmetry, int symmetry) {
            return make_hilbert_space(nmo, na, nb, ref, truncation, nirrep, mo_symmetry, symmetry);
        },
        "nmo"_a, "na"_a, "nb"_a, "ref"_a, "truncation"_a, "nirrep"_a = 1,
        "mo_symmetry"_a = std::vector<int>(), "symmetry"_a = 0,
        "Generate the Hilbert space for a given number of electrons, orbitals, and the truncation "
        "level."
        "If information about the symmetry of the MOs is not provided, it assumes that all MOs "
        "have symmetry 0."
        "A reference determinant must be provided to establish the excitation rank.");

    sub_m.def(
        "spin2", [](const Determinant& d1, const Determinant& d2) { return spin2(d1, d2); },
        "Compute the S^2 value between two determinants");

    sub_m.def("make_s2_matrix", &make_s2_matrix, "dets"_a,
              "Build the S^2 matrix in the given determinant order.");

    sub_m.def("make_hamiltonian_matrix",
              nb::overload_cast<const det_vec&, const SlaterRules&>(&make_hamiltonian_matrix),
              "dets"_a, "slater_rules"_a,
              "Build the Hamiltonian matrix in the given determinant "
              "order using Slater rules (real case, restricted orbitals).");
    sub_m.def("make_hamiltonian_matrix",
              nb::overload_cast<const std::vector<SpinorDeterminant>&, const RelSlaterRules&>(
                  &make_hamiltonian_matrix),
              "dets"_a, "slater_rules"_a,
              "Build the complex Hermitian Hamiltonian matrix in the given spinor determinant "
              "order.");
}

void export_slater_rules_api(nb::module_& sub_m) {
    nb::class_<SlaterRules>(sub_m, "SlaterRules")
        .def(nb::init<int, double, np_matrix, np_tensor4>(), "norb"_a, "scalar_energy"_a,
             "one_electron_integrals"_a, "two_electron_integrals"_a,
             "Initialize a SlaterRules object with the number of orbitals, scalar energy, "
             "one-electron integrals, and two-electron integrals in physicist's notation.")
        .def("update_integrals", &SlaterRules::update_integrals, "norb"_a,
             "scalar_energy"_a = nb::none(), "one_electron_integrals"_a = nb::none(),
             "two_electron_integrals"_a = nb::none(),
             "Update the integrals used in evaluating Slater rules.")
        .def("energy", &SlaterRules::energy)
        .def("energies", &SlaterRules::energies, "dets"_a,
             "Compute the energies of a vector of determinants")
        .def("slater_rules", &SlaterRules::slater_rules, "lhs"_a, "rhs"_a);
}

void export_rel_slater_rules_api(nb::module_& sub_m) {
    nb::class_<RelSlaterRules>(sub_m, "RelSlaterRules")
        .def(nb::init<int, double, np_matrix_complex, np_tensor4_complex>(), "nspinor"_a,
             "scalar_energy"_a, "one_electron_integrals"_a, "two_electron_integrals"_a,
             "Initialize a RelSlaterRules object with the number of spinor(orbitals), scalar "
             "energy, one-electron integrals, and two-electron integrals in physicist's notation.")
        .def("update_integrals", &RelSlaterRules::update_integrals, "nspinor"_a,
             "scalar_energy"_a = nb::none(), "one_electron_integrals"_a = nb::none(),
             "two_electron_integrals"_a = nb::none(),
             "Update the integrals used in evaluating Slater rules.")
        .def("energy", &RelSlaterRules::energy)
        .def("energies", &RelSlaterRules::energies, "dets"_a,
             "Compute the energies of a vector of determinants")
        .def("slater_rules", &RelSlaterRules::slater_rules, "lhs"_a, "rhs"_a);
}
} // namespace
} // namespace forte2
