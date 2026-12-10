#pragma once

#include <libint2.hpp>

namespace forte2 {

// Reinitializing libint leaks global derivative index maps. Keep one initialization
// for the lifetime of the process (https://github.com/evangelistalab/vibemol/issues/141).
inline void ensure_libint_initialized() {
    static const bool initialized = (libint2::initialize(), true);
    (void)initialized;
}

} // namespace forte2
