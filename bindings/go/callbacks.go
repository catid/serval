package serval

/*
#include <stddef.h>
#include <stdint.h>
*/
import "C"

import (
	"runtime/cgo"
	"unsafe"
)

// RecoverCallback is invoked synchronously in causal order when a v1 StreamDecoder recovers a packet.
// payload is valid ONLY for the duration of the callback.
type RecoverCallback func(seq uint64, payload []byte)

//export servalGoRecoverCallback
func servalGoRecoverCallback(handleID C.uintptr_t, seq C.uint64_t, data *C.uint8_t, packetBytes C.size_t) {
	defer func() {
		// Prevent Go panics from unwinding across the C trampoline.
		_ = recover()
	}()
	h := cgo.Handle(handleID)
	cb, ok := h.Value().(RecoverCallback)
	if !ok || cb == nil || data == nil {
		return
	}
	payload := unsafe.Slice((*byte)(unsafe.Pointer(data)), int(packetBytes))
	cb(uint64(seq), payload)
}
