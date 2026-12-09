#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Umbrella public header for Serval (cheetah-rateless):
//   Mode 1: Exact-MDS Horizon-Free Block Fountain (serval::FountainEncoder / FountainDecoder)
//   Mode 2: Zero-Delay Causal Sliding-Window FEC  (serval::StreamEncoder   / StreamDecoder)

#include "serval/types.hpp"
#include "serval/dispatch.hpp"
#include "serval/workspace.hpp"
#include "serval/thread_pool.hpp"
#include "serval/tower.hpp"

// Gate on the underlying codec header too (the forwarding shims are always present).
#if __has_include("cheetah_rateless/fountain.hpp") && __has_include("serval/fountain.hpp")
# include "serval/fountain.hpp"
#endif

#if __has_include("cheetah_rateless/stream.hpp") && __has_include("serval/stream.hpp")
# include "serval/stream.hpp"
#endif
