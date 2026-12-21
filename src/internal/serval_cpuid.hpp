#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#include "internal/serval_types.hpp"

namespace serval {

[[nodiscard]] IsaLevel supported_isa() noexcept;
[[nodiscard]] bool isa_supported(IsaLevel level) noexcept;
namespace detail {
[[nodiscard]] IsaLevel active_isa_level() noexcept;
}  // namespace detail

#if defined(SERVAL_ENABLE_TEST_HOOKS)
bool set_forced_isa(IsaLevel level) noexcept;
void clear_forced_isa() noexcept;
[[nodiscard]] bool has_forced_isa() noexcept;

class ScopedIsaOverride {
public:
    explicit ScopedIsaOverride(IsaLevel level) noexcept
        : had_prev_(has_forced_isa()), prev_(detail::active_isa_level()), applied_(set_forced_isa(level)) {}

    ~ScopedIsaOverride() noexcept {
        if (!applied_) {
            return;
        }
        if (had_prev_) {
            (void)set_forced_isa(prev_);
        } else {
            clear_forced_isa();
        }
    }

    ScopedIsaOverride(const ScopedIsaOverride&) = delete;
    ScopedIsaOverride& operator=(const ScopedIsaOverride&) = delete;

    [[nodiscard]] bool applied() const noexcept { return applied_; }

private:
    bool had_prev_ = false;
    IsaLevel prev_ = IsaLevel::Scalar;
    bool applied_ = false;
};
#endif

}  // namespace serval
