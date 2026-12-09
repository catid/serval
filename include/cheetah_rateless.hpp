#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Umbrella public header for Cheetah-Rateless (serval).

#include "cheetah_rateless/types.hpp"
#include "cheetah_rateless/dispatch.hpp"
#include "cheetah_rateless/workspace.hpp"
#include "cheetah_rateless/thread_pool.hpp"
#include "cheetah_rateless/tower.hpp"

#if __has_include("cheetah_rateless/fountain.hpp")
# include "cheetah_rateless/fountain.hpp"
#endif

#if __has_include("cheetah_rateless/stream.hpp")
# include "cheetah_rateless/stream.hpp"
#endif
