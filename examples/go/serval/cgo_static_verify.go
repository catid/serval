// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

//go:build !serval_build && serval_static && !serval_custom_cgo

package serval

/*
#cgo CFLAGS: -DSERVAL_C_STATIC -I${SRCDIR}/../../../include
#cgo linux LDFLAGS: ${SRCDIR}/../../../build-verify/libserval.a ${SRCDIR}/../../../build-verify/libcheetah_rateless.a -lstdc++ -lpthread -lm
#cgo darwin LDFLAGS: ${SRCDIR}/../../../build-verify/libserval.a ${SRCDIR}/../../../build-verify/libcheetah_rateless.a -lc++ -lpthread -lm
#cgo windows LDFLAGS: ${SRCDIR}/../../../build-verify/libserval_static.a ${SRCDIR}/../../../build-verify/libcheetah_rateless.a -lstdc++ -lm
*/
import "C"
