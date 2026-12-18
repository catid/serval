package serval

/*
#include <stddef.h>
#include <stdint.h>
*/
import "C"

import (
	"runtime/cgo"
	"sync/atomic"
	"unsafe"
)

// RecoverCallback is invoked synchronously in causal order when a v1 StreamDecoder recovers a packet.
// payload is valid ONLY for the duration of the callback.
// Note: If the callback closure captures its owning *StreamDecoder, call Close() explicitly when finished
// (a registered cgo.Handle roots the closure until Close() or SetRecoverCallback(nil)).
type RecoverCallback func(seq uint64, payload []byte)

type callbackEntry struct {
	dec *StreamDecoder
	cb  RecoverCallback
}

var callbackPanicHook atomic.Value // stores func(any)

// SetCallbackPanicHandler installs an optional hook invoked whenever a RecoverCallback panics
// (panics are always recovered at the cgo boundary so they never unwind across C++ frames).
func SetCallbackPanicHandler(fn func(any)) {
	callbackPanicHook.Store(fn)
}

//export servalGoRecoverCallback
func servalGoRecoverCallback(handleID C.uintptr_t, seq C.uint64_t, data *C.uint8_t, packetBytes C.size_t) {
	var dec *StreamDecoder
	defer func() {
		if r := recover(); r != nil {
			if hook, ok := callbackPanicHook.Load().(func(any)); ok && hook != nil {
				hook(r)
			}
		}
		if dec != nil {
			dec.exitCallback()
		}
	}()
	h := cgo.Handle(handleID)
	entry, ok := h.Value().(*callbackEntry)
	if !ok || entry == nil || entry.cb == nil || data == nil {
		return
	}
	dec = entry.dec
	if dec != nil {
		dec.enterCallback()
	}
	payload := unsafe.Slice((*byte)(unsafe.Pointer(data)), int(packetBytes))
	entry.cb(uint64(seq), payload)
}
