// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

//go:build serval_custom_cgo

package serval

// When built with -tags serval_custom_cgo, no repository-local include, library,
// or rpath flags are injected. Supply CGO_CFLAGS and CGO_LDFLAGS externally
// (for example via CMake/CTest or `pkg-config --cflags --libs serval_c`).
