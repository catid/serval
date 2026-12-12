// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

//go:build !serval_test_hooks

package serval

const (
	layoutBridgeInstrumentationEnabled = false
	finalizerInstrumentationEnabled    = false
)

// recordLayoutBridgeCall compiles to an inline no-op in production builds,
// eliminating global atomic cache-line contention across independent handles.
func recordLayoutBridgeCall() {}

func resetLayoutBridgeCallsForTest() {}

func layoutBridgeCallsForTest() int64 { return 0 }

// nextHandleIDForTest, setTestOnFinalize, and notifyFinalizedForTest compile
// to inline no-ops in production builds (zero global atomic ops or symbols).
func nextHandleIDForTest() uint64 { return 0 }

func setTestOnFinalize(*func(finalizeEvent)) {}

func notifyFinalizedForTest(string, uint64, Status) {}
