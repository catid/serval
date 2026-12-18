package serval

/*
#include <stddef.h>
#include <stdint.h>
*/
import "C"

import (
	"bytes"
	"runtime"
	"runtime/cgo"
	"strconv"
	"sync/atomic"
	"unsafe"
)

// RecoverCallback is invoked synchronously in causal order when a v1 StreamDecoder recovers a packet.
// payload is valid ONLY for the duration of the callback.
// Note: Non-capturing callbacks do NOT root *StreamDecoder against GC finalization; if the callback
// closure explicitly captures its owning *StreamDecoder, call Close() or SetRecoverCallback(nil) when finished.
type RecoverCallback func(seq uint64, payload []byte)

type callbackEntry struct {
	st *decoderState
	cb RecoverCallback
}

var callbackPanicHook atomic.Value // stores func(any)
var testGoroutineIDHook atomic.Pointer[func() int64]

// SetCallbackPanicHandler installs an optional hook invoked whenever a RecoverCallback panics
// (panics are always recovered at the cgo boundary so they never unwind across C++ frames).
func SetCallbackPanicHandler(fn func(any)) {
	callbackPanicHook.Store(fn)
}

func currentGoroutineID() int64 {
	if fnPtr := testGoroutineIDHook.Load(); fnPtr != nil && *fnPtr != nil {
		return (*fnPtr)()
	}
	var buf [64]byte
	n := runtime.Stack(buf[:], false)
	const prefix = "goroutine "
	if n <= len(prefix) || !bytes.HasPrefix(buf[:n], []byte(prefix)) {
		return -1
	}
	s := buf[len(prefix):n]
	end := bytes.IndexByte(s, ' ')
	if end <= 0 {
		return -1
	}
	id, err := strconv.ParseInt(string(s[:end]), 10, 64)
	if err != nil {
		return -1
	}
	return id
}

func invokeCallbackPanicHookSafely(r any) {
	defer func() {
		_ = recover()
	}()
	if hook, ok := callbackPanicHook.Load().(func(any)); ok && hook != nil {
		hook(r)
	}
}

//export servalGoRecoverCallback
func servalGoRecoverCallback(handleID C.uintptr_t, seq C.uint64_t, data *C.uint8_t, packetBytes C.size_t) {
	h := cgo.Handle(handleID)
	entry, ok := h.Value().(*callbackEntry)
	if !ok || entry == nil || entry.cb == nil || data == nil {
		return
	}
	st := entry.st
	var prevGID int64
	if st != nil {
		prevGID = st.enterCallback()
		defer st.exitCallback(prevGID)
	}
	defer func() {
		if r := recover(); r != nil {
			invokeCallbackPanicHookSafely(r)
		}
	}()
	payload := unsafe.Slice((*byte)(unsafe.Pointer(data)), int(packetBytes))
	entry.cb(uint64(seq), payload)
}
