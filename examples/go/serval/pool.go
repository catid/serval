// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

package serval

/*
#include <serval/serval_c.h>
*/
import "C"

import (
	"runtime"
	"sync"
)

// ============================================================================
// Reusable Shared Thread Pool (Sync, Intrusively Reference-Counted)
// ============================================================================

type threadPoolState struct {
	mu  sync.RWMutex
	ptr *C.serval_thread_pool_t
	id  uint64
}

func (st *threadPoolState) finalize() {
	st.mu.Lock()
	destroyed := false
	var status C.serval_status_t
	if st.ptr != nil {
		status = C.serval_thread_pool_destroy(st.ptr)
		st.ptr = nil
		destroyed = true
	}
	id := st.id
	st.mu.Unlock()
	if destroyed {
		notifyFinalizedForTest("ThreadPool", id, Status(status))
	}
}

// ThreadPool is a reusable, thread-safe (Sync) Serval worker pool backed by
// intrusive atomic reference counting in C.
//
// Multiple independent codec handles (attached via New*WithPool) and concurrent
// const-emit / stateless-decode goroutines may safely share one *ThreadPool
// simultaneously without Go-side serialization. Calling Close() while attached
// codec handles remain alive is memory-safe (C keeps workers alive until the
// last attached handle closes), and Close() waits for any in-flight synchronous
// borrowed call (Emit*Const*, FountainDecodeBlock*, New*WithPool) to return
// before releasing the caller's pool reference. Always call Close() when done.
type ThreadPool struct {
	state *threadPoolState
}

// NewThreadPool creates a reusable shared worker pool with numThreads execution
// slots (0 or 1 creates a valid 1-thread zero-worker pool; 2..MaxThreads spawns
// numThreads-1 background workers; > MaxThreads returns ErrInvalidArgument).
func NewThreadPool(numThreads uint32) (*ThreadPool, error) {
	if err := ensureABI(); err != nil {
		return nil, err
	}
	var raw *C.serval_thread_pool_t
	status := C.serval_thread_pool_create(C.uint32_t(numThreads), &raw)
	if status != C.SERVAL_STATUS_OK {
		return nil, statusToError("NewThreadPool", status)
	}
	if raw == nil {
		return nil, newError("NewThreadPool", StatusInternalError, "C create returned nil thread pool")
	}
	st := &threadPoolState{ptr: raw, id: nextHandleIDForTest()}
	runtime.SetFinalizer(st, (*threadPoolState).finalize)
	return &ThreadPool{state: st}, nil
}

// Close releases the caller's reference to the underlying C thread pool.
// Attached handles retain their own C reference and continue running safely.
// Close is idempotent and safe on nil or zero-value handles.
func (p *ThreadPool) Close() error {
	if p == nil || p.state == nil {
		return nil
	}
	st := p.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return nil
	}
	status := C.serval_thread_pool_destroy(st.ptr)
	if status != C.SERVAL_STATUS_OK {
		return statusToError("ThreadPool.Close", status)
	}
	st.ptr = nil
	runtime.SetFinalizer(st, nil)
	return nil
}

// NumThreads returns the effective execution slot count in [1, MaxThreads], or 0 if closed.
func (p *ThreadPool) NumThreads() uint32 {
	if p == nil || p.state == nil {
		return 0
	}
	st := p.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint32(C.serval_thread_pool_num_threads(st.ptr))
}

// acquirePool borrows a shared read lock on pool if non-nil.
//   - pool == nil: returns (nil, nil, nil) — caller passes NULL to C.
//   - pool != nil and zero-value or closed: returns ErrClosed.
//   - pool != nil and live: caller MUST call releasePool(poolSt) before returning.
//
// Lock ordering invariant: whenever a call acquires both a codec handle lock
// and a pool read lock, ALWAYS acquire the codec handle lock first and
// acquirePool second.
func acquirePool(pool *ThreadPool, op string) (*threadPoolState, *C.serval_thread_pool_t, error) {
	if pool == nil {
		return nil, nil, nil
	}
	if pool.state == nil {
		return nil, nil, closedError(op)
	}
	st := pool.state
	st.mu.RLock()
	if st.ptr == nil {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
		return nil, nil, closedError(op)
	}
	return st, st.ptr, nil
}

func releasePool(st *threadPoolState) {
	if st != nil {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}
}
