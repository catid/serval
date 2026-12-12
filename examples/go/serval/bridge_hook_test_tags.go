// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

//go:build serval_test_hooks

package serval

import "sync/atomic"

const (
	layoutBridgeInstrumentationEnabled = true
	finalizerInstrumentationEnabled    = true
)

var (
	testLayoutBridgeCalls atomic.Int64
	nextHandleID          atomic.Uint64
	testOnFinalize        atomic.Pointer[func(finalizeEvent)]
)

func recordLayoutBridgeCall() {
	testLayoutBridgeCalls.Add(1)
}

func resetLayoutBridgeCallsForTest() {
	testLayoutBridgeCalls.Store(0)
}

func layoutBridgeCallsForTest() int64 {
	return testLayoutBridgeCalls.Load()
}

func nextHandleIDForTest() uint64 {
	return nextHandleID.Add(1)
}

func setTestOnFinalize(fn *func(finalizeEvent)) {
	testOnFinalize.Store(fn)
}

func notifyFinalizedForTest(kind string, id uint64, st Status) {
	if fn := testOnFinalize.Load(); fn != nil && *fn != nil {
		(*fn)(finalizeEvent{kind: kind, id: id, status: st})
	}
}
