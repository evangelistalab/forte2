#include "rel_ci_sigma_builder.h"
#include "ci_hole_contractions.h"

namespace forte2 {

void RelCISigmaBuilder::H1_hz(std::span<std::complex<double>> basis,
                              std::span<std::complex<double>> sigma,
                              std::span<std::complex<double>> h) const {
    contract_same_spin_sigma<1, std::complex<double>>(lists_, connections_, Spin::Alpha, basis,
                                                      sigma, {}, {}, orbital_rows_, h, workspace_);
}

void RelCISigmaBuilder::H2_hz_same_spin(std::span<std::complex<double>> basis,
                                        std::span<std::complex<double>> sigma) const {
    contract_same_spin_sigma<2, std::complex<double>>(lists_, connections_, Spin::Alpha, basis,
                                                      sigma, {}, {}, spinor_pairs_, v_pr_qs,
                                                      workspace_);
}

} // namespace forte2
