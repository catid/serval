// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

//go:build !serval_build && !serval_static && !serval_custom_cgo

package serval

/*
#cgo CFLAGS: -I${SRCDIR}/../../../include
#cgo linux LDFLAGS: -L${SRCDIR}/../../../build-verify -Wl,-rpath,${SRCDIR}/../../../build-verify -lserval
#cgo darwin LDFLAGS: -L${SRCDIR}/../../../build-verify -Wl,-rpath,${SRCDIR}/../../../build-verify -lserval
#cgo windows LDFLAGS: -L${SRCDIR}/../../../build-verify -lserval
*/
import "C"
