#pragma once

#include <cstddef>
#include <type_traits>

#include <libint2.hpp>

namespace forte2 {

// Reinitializing libint leaks global derivative index maps. Keep one initialization
// for the lifetime of the process.
inline void ensure_libint_initialized() {
    // This is a thread-safe trick to ensure that libint2::initialize() is called exactly once, even
    // if this function is called multiple times.
    static const bool initialized = (libint2::initialize(), true);
    (void)initialized; // Silence unused variable warning
}

struct NoParams {};

// Configure a libint2 engine prototype on the calling thread. This avoids constructing engines in
// workers, which can lead to race conditions when libint grows its shared Boys table.
// See https://github.com/evangelistalab/vibemol/issues/141.
// This function is used with the following pattern:
//
// const auto prototype =
//     make_engine_prototype<Op>(max_nprim, max_l, 0, libint2::BraKet::xs_xx, params);
//
// auto kernel = [&](...) {
//     libint2::Engine engine(prototype);
//     const auto& results = engine.results();
//
template <libint2::Operator Op, typename Params = NoParams>
[[nodiscard]] libint2::Engine make_engine_prototype(std::size_t max_nprim, int max_l,
                                                    int deriv_order, libint2::BraKet braket,
                                                    const Params& params = Params{}) {
    libint2::Engine engine(Op, max_nprim, max_l, deriv_order);
    engine.set(braket);
    if constexpr (!std::is_same_v<Params, NoParams>) {
        engine.set_params(params);
    }
    return engine;
}

} // namespace forte2
