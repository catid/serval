// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

package serval

/*
#include <serval/serval_c.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
	serval_status_t status;
	int consistent;
} serval_go_verify_extra_result_t;

typedef struct {
	serval_status_t status;
	serval_fountain_decode_stats_t stats;
} serval_go_plan_decode_result_t;

static inline serval_status_t serval_go_fountain_random_repair_index_create_u8(
	const serval_fountain_encoder_t* enc,
	serval_random_repair_index_mode_t mode,
	serval_thread_pool_t* pool,
	uint8_t* init_scratch,
	size_t init_scratch_bytes,
	serval_fountain_random_repair_index_t** out_index
) {
	return serval_fountain_random_repair_index_create(
		enc, mode, pool, (void*)init_scratch, init_scratch_bytes, out_index);
}

static inline serval_status_t serval_go_fountain_random_repair_index_emit_repair_u8(
	const serval_fountain_random_repair_index_t* index,
	uint32_t repair_idx,
	uint8_t* dst,
	size_t dst_cap,
	size_t* out_written,
	serval_thread_pool_t* pool,
	uint8_t* scratch,
	size_t scratch_bytes
) {
	return serval_fountain_random_repair_index_emit_repair(
		index, repair_idx, dst, dst_cap, out_written, pool, (void*)scratch, scratch_bytes);
}

static inline size_t serval_go_fountain_decoder_verify_extra_scratch_bytes_val(
	uint32_t k,
	size_t packet_bytes,
	int has_cfg,
	serval_fountain_config_t cfg_val,
	uint32_t max_threads
) {
	return serval_fountain_decoder_verify_extra_scratch_bytes(
		k, packet_bytes, has_cfg ? &cfg_val : NULL, max_threads);
}

static inline serval_go_verify_extra_result_t serval_go_fountain_decoder_verify_extra_packet_val(
	const serval_fountain_decoder_t* dec,
	uint32_t packet_id,
	const uint8_t* data,
	size_t data_bytes,
	serval_thread_pool_t* pool,
	uint8_t* scratch,
	size_t scratch_bytes
) {
	static const uint8_t kEmptyByte = 0;
	serval_go_verify_extra_result_t res;
	res.consistent = -1;
	res.status = serval_fountain_decoder_verify_extra_packet(
		dec, packet_id, (data == NULL && data_bytes == 0) ? &kEmptyByte : data,
		data_bytes, &res.consistent, pool, (void*)scratch, scratch_bytes);
	return res;
}

static inline size_t serval_go_fountain_decode_plan_workspace_bytes_val(
	uint32_t k,
	const uint32_t* packet_ids,
	uint32_t packet_count,
	int has_cfg,
	serval_fountain_config_t cfg_val
) {
	return serval_fountain_decode_plan_workspace_bytes(
		k, packet_ids, packet_count, has_cfg ? &cfg_val : NULL);
}

static inline size_t serval_go_fountain_decode_plan_init_scratch_bytes_val(
	uint32_t k,
	const uint32_t* packet_ids,
	uint32_t packet_count,
	int has_cfg,
	serval_fountain_config_t cfg_val,
	uint32_t max_threads
) {
	return serval_fountain_decode_plan_init_scratch_bytes(
		k, packet_ids, packet_count, has_cfg ? &cfg_val : NULL, max_threads);
}

static inline size_t serval_go_fountain_decode_plan_stripe_scratch_bytes_val(
	uint32_t k,
	size_t packet_bytes,
	uint32_t packet_count,
	int has_cfg,
	serval_fountain_config_t cfg_val,
	uint32_t max_threads
) {
	return serval_fountain_decode_plan_stripe_scratch_bytes(
		k, packet_bytes, packet_count, has_cfg ? &cfg_val : NULL, max_threads);
}

static inline serval_status_t serval_go_fountain_decode_plan_create_val(
	uint32_t k,
	const uint32_t* packet_ids,
	uint32_t packet_count,
	int has_cfg,
	serval_fountain_config_t cfg_val,
	serval_thread_pool_t* pool,
	uint8_t* init_scratch,
	size_t init_scratch_bytes,
	serval_fountain_decode_plan_t** out_plan
) {
	static const uint32_t kEmptyID = 0;
	return serval_fountain_decode_plan_create(
		k, (packet_ids == NULL && packet_count == 0) ? &kEmptyID : packet_ids,
		packet_count, has_cfg ? &cfg_val : NULL, pool,
		(void*)init_scratch, init_scratch_bytes, out_plan);
}

static inline serval_go_plan_decode_result_t serval_go_fountain_decode_plan_decode_stripe_val(
	const serval_fountain_decode_plan_t* plan,
	size_t packet_bytes,
	const uint8_t* const* packet_ptrs,
	const size_t* packet_lens,
	uint32_t packet_count,
	uint8_t* const* out_src_ptrs,
	uint32_t out_count,
	serval_thread_pool_t* pool,
	uint8_t* stripe_scratch,
	size_t stripe_scratch_bytes
) {
	serval_go_plan_decode_result_t res;
	memset(&res, 0, sizeof(res));
	res.status = serval_fountain_decode_plan_decode_stripe(
		plan, packet_bytes, packet_ptrs, packet_lens, packet_count,
		out_src_ptrs, out_count, pool, (void*)stripe_scratch, stripe_scratch_bytes,
		&res.stats);
	return res;
}

static inline serval_go_plan_decode_result_t serval_go_fountain_decode_plan_decode_stripe_contiguous_val(
	const serval_fountain_decode_plan_t* plan,
	size_t packet_bytes,
	const uint8_t* packets_data,
	size_t packets_bytes,
	size_t in_row_stride,
	const size_t* packet_lens,
	uint32_t packet_count,
	uint8_t* out_data,
	size_t out_bytes,
	size_t out_row_stride,
	serval_thread_pool_t* pool,
	uint8_t* stripe_scratch,
	size_t stripe_scratch_bytes
) {
	serval_go_plan_decode_result_t res;
	memset(&res, 0, sizeof(res));
	res.status = serval_fountain_decode_plan_decode_stripe_contiguous(
		plan, packet_bytes, packets_data, packets_bytes, in_row_stride,
		packet_lens, packet_count, out_data, out_bytes, out_row_stride,
		pool, (void*)stripe_scratch, stripe_scratch_bytes, &res.stats);
	return res;
}
*/
import "C"

import (
	"fmt"
	"math"
	"runtime"
	"sync"
	"unsafe"
)

// ============================================================================
// Mode 1 Wave D: Opt-In Random-Repair Jet Index (F2-A)
// ============================================================================

// RandomRepairIndexMode selects the RAM-vs-speed tradeoff for
// FountainRandomRepairIndex.
type RandomRepairIndexMode uint32

const (
	// RandomRepairIndexModeBalanced is the default subfield-image compressed
	// rational Hermite jet index.
	RandomRepairIndexModeBalanced RandomRepairIndexMode = C.SERVAL_RANDOM_REPAIR_INDEX_BALANCED
	// RandomRepairIndexModeFast is the near-full low-degree hybrid minimizing
	// per-query probes.
	RandomRepairIndexModeFast RandomRepairIndexMode = C.SERVAL_RANDOM_REPAIR_INDEX_FAST
	// RandomRepairIndexModeCompact is the ~4x-block low-degree hybrid minimizing
	// persistent index RAM.
	RandomRepairIndexModeCompact RandomRepairIndexMode = C.SERVAL_RANDOM_REPAIR_INDEX_COMPACT
)

// String returns the human-readable random-repair index mode name.
func (m RandomRepairIndexMode) String() string {
	switch m {
	case RandomRepairIndexModeBalanced:
		return "Balanced"
	case RandomRepairIndexModeFast:
		return "Fast"
	case RandomRepairIndexModeCompact:
		return "Compact"
	default:
		return fmt.Sprintf("UnknownRandomRepairIndexMode(%d)", uint32(m))
	}
}

// RandomRepairIndexModeName returns the canonical C library name for mode
// (empty string on ABI mismatch).
func RandomRepairIndexModeName(mode RandomRepairIndexMode) string {
	if ensureABI() != nil {
		return ""
	}
	return C.GoString(C.serval_random_repair_index_mode_name(C.serval_random_repair_index_mode_t(mode)))
}

// FountainRandomRepairIndexWorkspaceBytes returns the persistent index
// workspace bytes allocated internally by NewFountainRandomRepairIndex, or 0 on
// invalid arguments, invalid mode, overflow, or ABI mismatch.
func FountainRandomRepairIndexWorkspaceBytes(k uint32, packetBytes int, mode RandomRepairIndexMode) int {
	if ensureABI() != nil {
		return 0
	}
	s, ok := intToSize(packetBytes)
	if !ok {
		return 0
	}
	n, ok := sizeToInt(C.serval_fountain_random_repair_index_workspace_bytes(
		C.uint32_t(k), s, C.serval_random_repair_index_mode_t(mode)))
	if !ok {
		return 0
	}
	return n
}

// FountainRandomRepairIndexInitScratchBytes returns an alignment-independent
// sufficient external scratch size for NewFountainRandomRepairIndex, or 0 on
// invalid arguments, invalid mode, overflow, or ABI mismatch.
func FountainRandomRepairIndexInitScratchBytes(k uint32, packetBytes int, mode RandomRepairIndexMode, maxThreads uint32) int {
	if ensureABI() != nil {
		return 0
	}
	s, ok := intToSize(packetBytes)
	if !ok {
		return 0
	}
	n, ok := sizeToInt(C.serval_fountain_random_repair_index_init_scratch_bytes(
		C.uint32_t(k), s, C.serval_random_repair_index_mode_t(mode), C.uint32_t(maxThreads)))
	if !ok {
		return 0
	}
	return n
}

// FountainRandomRepairIndexEmitScratchBytes returns an alignment-independent
// sufficient external scratch size for FountainRandomRepairIndex.EmitRepair*
// calls, or 0 on invalid arguments, invalid mode, overflow, or ABI mismatch.
func FountainRandomRepairIndexEmitScratchBytes(k uint32, packetBytes int, mode RandomRepairIndexMode, maxThreads uint32) int {
	if ensureABI() != nil {
		return 0
	}
	s, ok := intToSize(packetBytes)
	if !ok {
		return 0
	}
	n, ok := sizeToInt(C.serval_fountain_random_repair_index_emit_scratch_bytes(
		C.uint32_t(k), s, C.serval_random_repair_index_mode_t(mode), C.uint32_t(maxThreads)))
	if !ok {
		return 0
	}
	return n
}

type fountainRandomRepairIndexState struct {
	mu  sync.RWMutex
	ptr *C.serval_fountain_random_repair_index_t
	enc *fountainEncoderState // keeps parent encoder state reachable & borrowed until destroyed
	id  uint64
}

func (st *fountainRandomRepairIndexState) finalize() {
	st.mu.Lock()
	destroyed := false
	var status C.serval_status_t
	if st.ptr != nil {
		status = C.serval_fountain_random_repair_index_destroy(st.ptr)
		st.ptr = nil
		parent := st.enc
		st.enc = nil
		destroyed = true
		if parent != nil {
			// Strict acyclic 3-level lock DAG: index.mu -> enc.mu -> pool.mu.
			// Decrement activeIndexes before unlocking st.mu so borrow release
			// is linearizable with any observer waiting on st.mu.
			parent.mu.Lock()
			parent.activeIndexes--
			parent.mu.Unlock()
			runtime.KeepAlive(parent)
		}
	}
	id := st.id
	st.mu.Unlock()
	if destroyed {
		notifyFinalizedForTest("FountainRandomRepairIndex", id, Status(status))
	}
}

// FountainRandomRepairIndex is an opt-in immutable Padé-Hermite rational jet
// index accelerating random-ID Tier-3 repair emission on a finalized
// FountainEncoder.
//
// Borrowed-encoder lifetime and immutability: while a FountainRandomRepairIndex
// is open, it holds a Go reference to its parent FountainEncoder (preventing
// premature GC) and increments the encoder's active-borrow count so mutating
// methods on the parent encoder (Close, Reset, ResetWithPolicy,
// AddSourcePacket, FinalizeSource, EncodeBlock*, mutable EmitRepair*) fail
// cleanly with ErrInvalidArgument until every open index has been closed.
// Read-only methods on the parent encoder (including concurrent
// EmitRepair*Const*) and concurrent EmitRepair* calls on the index itself
// proceed concurrently across goroutines with disjoint output/scratch buffers
// (not overlapping peer active outputs or inputs). Always call Close() before
// closing or mutating the parent encoder.
type FountainRandomRepairIndex struct {
	state *fountainRandomRepairIndexState
}

// NewFountainRandomRepairIndex builds an immutable random-repair jet index
// borrowing the finalized encoder enc.
//
// Pass pool == nil for 1T construction or a shared *ThreadPool (borrowed only
// for the duration of construction). Pass empty initScratch (nil or len == 0)
// for automatic native scratch allocation, or a buffer sized via
// FountainRandomRepairIndexInitScratchBytes for zero scratch heap allocations.
func NewFountainRandomRepairIndex(
	enc *FountainEncoder,
	mode RandomRepairIndexMode,
	pool *ThreadPool,
	initScratch []byte,
) (*FountainRandomRepairIndex, error) {
	const op = "NewFountainRandomRepairIndex"
	if err := ensureABI(); err != nil {
		return nil, err
	}
	if enc == nil || enc.state == nil {
		return nil, closedError(op)
	}

	// Lock ordering invariant (strict acyclic 3-level DAG: index.mu -> enc.mu -> pool.mu):
	// Acquire encSt.mu FIRST to verify enc is open and record the active-index
	// borrow, then unlock encSt.mu BEFORE calling acquirePool(pool, op). Register
	// the borrow-rollback defer BEFORE defer releasePool(poolSt) so LIFO defer
	// order ALWAYS unlocks pool.mu before error rollback reacquires encSt.mu.
	// Neither entry, happy path, nor any error path holds encSt.mu and pool.mu
	// simultaneously.
	encSt := enc.state
	encSt.mu.Lock()
	if encSt.ptr == nil {
		encSt.mu.Unlock()
		return nil, closedError(op)
	}
	encPtr := encSt.ptr
	encSt.activeIndexes++
	encSt.mu.Unlock()

	borrowHeld := true
	defer func() {
		if borrowHeld {
			encSt.mu.Lock()
			encSt.activeIndexes--
			encSt.mu.Unlock()
			runtime.KeepAlive(encSt)
		}
	}()

	poolSt, poolPtr, err := acquirePool(pool, op)
	if err != nil {
		return nil, err
	}
	defer releasePool(poolSt)

	var raw *C.serval_fountain_random_repair_index_t
	status := C.serval_go_fountain_random_repair_index_create_u8(
		encPtr,
		C.serval_random_repair_index_mode_t(mode),
		poolPtr,
		bytePtr(initScratch),
		C.size_t(len(initScratch)),
		&raw,
	)
	runtime.KeepAlive(initScratch)
	runtime.KeepAlive(encSt)
	if status != C.SERVAL_STATUS_OK {
		return nil, statusToError(op, status)
	}
	if raw == nil {
		return nil, newError(op, StatusInternalError, "C create returned nil random repair index")
	}

	st := &fountainRandomRepairIndexState{
		ptr: raw,
		enc: encSt,
		id:  nextHandleIDForTest(),
	}
	runtime.SetFinalizer(st, (*fountainRandomRepairIndexState).finalize)
	borrowHeld = false
	return &FountainRandomRepairIndex{state: st}, nil
}

// Close destroys the index and releases its immutability borrow on the parent
// FountainEncoder. Close is idempotent, linearizable across concurrent callers
// (parent borrow release completes before any concurrent Close returns nil),
// and safe on nil or zero-value handles.
func (idx *FountainRandomRepairIndex) Close() error {
	if idx == nil || idx.state == nil {
		return nil
	}
	st := idx.state
	st.mu.Lock()
	if st.ptr == nil {
		st.mu.Unlock()
		runtime.KeepAlive(st)
		return nil
	}
	status := C.serval_fountain_random_repair_index_destroy(st.ptr)
	if status != C.SERVAL_STATUS_OK {
		st.mu.Unlock()
		runtime.KeepAlive(st)
		return statusToError("FountainRandomRepairIndex.Close", status)
	}
	st.ptr = nil
	parent := st.enc
	st.enc = nil
	runtime.SetFinalizer(st, nil)
	if parent != nil {
		// Release parent borrow BEFORE unlocking st.mu (strict acyclic DAG:
		// index.mu -> enc.mu -> pool.mu; neither Close nor finalize ever
		// acquires pool.mu, and FountainEncoder never references or locks
		// any index.mu). This guarantees that once any concurrent Close()
		// returns nil, an immediate enc.Close() or enc.Reset() observes the
		// released borrow.
		parent.mu.Lock()
		parent.activeIndexes--
		parent.mu.Unlock()
		runtime.KeepAlive(parent)
	}
	st.mu.Unlock()
	runtime.KeepAlive(st)
	return nil
}

// EmitRepairTo concurrently emits a single repair packet at 0-based repairIdx
// directly into dst (0 Go heap allocations on the preallocated happy path) and
// returns the exact byte count written. Callers must pass disjoint dst and
// scratch buffers per goroutine (not overlapping peer active outputs or inputs).
//
// Pass empty scratch (nil or len == 0) for automatic native scratch allocation,
// or a goroutine-local buffer sized via FountainRandomRepairIndexEmitScratchBytes
// for zero C heap allocations.
func (idx *FountainRandomRepairIndex) EmitRepairTo(
	repairIdx uint32,
	dst []byte,
	pool *ThreadPool,
	scratch []byte,
) (int, error) {
	const op = "FountainRandomRepairIndex.EmitRepairTo"
	if idx == nil || idx.state == nil {
		return 0, closedError(op)
	}
	st := idx.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0, closedError(op)
	}
	poolSt, poolPtr, err := acquirePool(pool, op)
	if err != nil {
		return 0, err
	}
	defer releasePool(poolSt)

	k := C.serval_fountain_random_repair_index_source_count(st.ptr)
	s := C.serval_fountain_random_repair_index_packet_bytes(st.ptr)
	wireC := C.serval_fountain_repair_wire_bytes_for_index(s, k, C.uint32_t(repairIdx))
	if wireC == 0 {
		return 0, newError(op, StatusCapacityExceeded, "repairIdx out of range")
	}
	wireInt, ok := sizeToInt(wireC)
	if !ok || len(dst) < wireInt {
		return 0, newError(op, StatusInvalidSize, "destination buffer too small")
	}
	status := C.serval_go_fountain_random_repair_index_emit_repair_u8(
		st.ptr,
		C.uint32_t(repairIdx),
		bytePtr(dst),
		C.size_t(len(dst)),
		nil,
		poolPtr,
		bytePtr(scratch),
		C.size_t(len(scratch)),
	)
	runtime.KeepAlive(dst)
	runtime.KeepAlive(scratch)
	if status != C.SERVAL_STATUS_OK {
		return 0, statusToError(op, status)
	}
	return wireInt, nil
}

// EmitRepair concurrently emits a single repair packet at 0-based repairIdx
// into a freshly allocated capacity-clamped slice (cap == len == wire length).
func (idx *FountainRandomRepairIndex) EmitRepair(
	repairIdx uint32,
	pool *ThreadPool,
	scratch []byte,
) ([]byte, error) {
	const op = "FountainRandomRepairIndex.EmitRepair"
	if idx == nil || idx.state == nil {
		return nil, closedError(op)
	}
	st := idx.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return nil, closedError(op)
	}
	poolSt, poolPtr, err := acquirePool(pool, op)
	if err != nil {
		return nil, err
	}
	defer releasePool(poolSt)

	k := C.serval_fountain_random_repair_index_source_count(st.ptr)
	s := C.serval_fountain_random_repair_index_packet_bytes(st.ptr)
	wireC := C.serval_fountain_repair_wire_bytes_for_index(s, k, C.uint32_t(repairIdx))
	if wireC == 0 {
		return nil, newError(op, StatusCapacityExceeded, "repairIdx out of range")
	}
	wireInt, ok := sizeToInt(wireC)
	if !ok {
		return nil, newError(op, StatusInvalidSize, "wire length overflow")
	}
	if len(scratch) > 0 {
		var cMode C.serval_random_repair_index_mode_t
		if mSt := C.serval_fountain_random_repair_index_mode(st.ptr, &cMode); mSt != C.SERVAL_STATUS_OK {
			return nil, statusToError(op, mSt)
		}
		effThreads := C.uint32_t(1)
		if poolPtr != nil {
			effThreads = C.serval_thread_pool_num_threads(poolPtr)
		}
		reqC := C.serval_fountain_random_repair_index_emit_scratch_bytes(k, s, cMode, effThreads)
		if reqC == 0 {
			return nil, newError(op, StatusInvalidSize, "invalid emit scratch size")
		}
		if C.size_t(len(scratch)) < reqC {
			return nil, newError(op, StatusWorkspaceTooSmall, "scratch buffer too small")
		}
	}
	if err := preflightAlloc(op, allocPart{wireInt, 1}); err != nil {
		return nil, err
	}
	buf := make([]byte, wireInt)
	status := C.serval_go_fountain_random_repair_index_emit_repair_u8(
		st.ptr,
		C.uint32_t(repairIdx),
		bytePtr(buf),
		C.size_t(len(buf)),
		nil,
		poolPtr,
		bytePtr(scratch),
		C.size_t(len(scratch)),
	)
	runtime.KeepAlive(buf)
	runtime.KeepAlive(scratch)
	if status != C.SERVAL_STATUS_OK {
		return nil, statusToError(op, status)
	}
	return buf[:wireInt:wireInt], nil
}

// SourceCount returns the block size K of the indexed encoder (0 if closed).
func (idx *FountainRandomRepairIndex) SourceCount() uint32 {
	if idx == nil || idx.state == nil {
		return 0
	}
	st := idx.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint32(C.serval_fountain_random_repair_index_source_count(st.ptr))
}

// DomainSize returns the dyadic FFT domain size T = next_pow2(K) (0 if closed).
func (idx *FountainRandomRepairIndex) DomainSize() uint32 {
	if idx == nil || idx.state == nil {
		return 0
	}
	st := idx.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint32(C.serval_fountain_random_repair_index_domain_size(st.ptr))
}

// PacketBytes returns the configured source packet size S in bytes (0 if closed).
func (idx *FountainRandomRepairIndex) PacketBytes() int {
	if idx == nil || idx.state == nil {
		return 0
	}
	st := idx.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	n, ok := sizeToInt(C.serval_fountain_random_repair_index_packet_bytes(st.ptr))
	if !ok {
		return 0
	}
	return n
}

// Mode returns the active RandomRepairIndexMode of this index (ErrClosed if closed).
func (idx *FountainRandomRepairIndex) Mode() (RandomRepairIndexMode, error) {
	if idx == nil || idx.state == nil {
		return 0, closedError("FountainRandomRepairIndex.Mode")
	}
	st := idx.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0, closedError("FountainRandomRepairIndex.Mode")
	}
	var cMode C.serval_random_repair_index_mode_t
	status := C.serval_fountain_random_repair_index_mode(st.ptr, &cMode)
	if status != C.SERVAL_STATUS_OK {
		return 0, statusToError("FountainRandomRepairIndex.Mode", status)
	}
	return RandomRepairIndexMode(cMode), nil
}

// ============================================================================
// Mode 1 Wave D: Opt-In K+1 Extra-Packet Integrity Verification (7.4a)
// ============================================================================

// FountainDecoderVerifyExtraScratchBytes returns an alignment-independent
// sufficient external scratch size for FountainDecoder.VerifyExtraPacket, or 0
// on invalid arguments, overflow, or ABI mismatch.
func FountainDecoderVerifyExtraScratchBytes(k uint32, packetBytes int, cfg *FountainConfig, maxThreads uint32) int {
	if ensureABI() != nil {
		return 0
	}
	s, ok := intToSize(packetBytes)
	if !ok {
		return 0
	}
	var hasCfg C.int
	var cCfg C.serval_fountain_config_t
	if cfg != nil {
		cCfg = cfg.toC()
		hasCfg = 1
	}
	recordLayoutBridgeCall()
	n, ok := sizeToInt(C.serval_go_fountain_decoder_verify_extra_scratch_bytes_val(
		C.uint32_t(k), s, hasCfg, cCfg, C.uint32_t(maxThreads)))
	if !ok {
		return 0
	}
	return n
}

// VerifyExtraPacket performs an opt-in K+1 deterministic barycentric syndrome
// check of an extra packet (packetID, data) against the decoder's canonical K
// physically resident packets without mutating decoder state.
//
// Return semantics (honoring exact C99 preflight precedence):
//   - (true, nil):  algebraic syndrome is zero (packet is consistent with the K resident packets).
//   - (false, nil): algebraic syndrome is non-zero (wire corruption detected!).
//   - (false, err): preflight or operational error (ErrClosed, ErrNeedMorePackets,
//     ErrCapacityExceeded, ErrDuplicatePacket, ErrInvalidSize, ErrWorkspaceTooSmall,
//     ErrOutOfMemory, or ErrInvalidArgument on buffer aliasing).
//
// Safe for concurrent calls across goroutines on a quiescent FountainDecoder
// (acquires RLock) with disjoint scratch buffers that do not overlap any peer
// call's active input data or scratch. Pass empty scratch (nil or len == 0)
// for automatic native scratch allocation, or a buffer sized via
// FountainDecoderVerifyExtraScratchBytes for zero allocations.
func (d *FountainDecoder) VerifyExtraPacket(
	packetID uint32,
	data []byte,
	pool *ThreadPool,
	scratch []byte,
) (bool, error) {
	const op = "FountainDecoder.VerifyExtraPacket"
	if d == nil || d.state == nil {
		return false, closedError(op)
	}
	st := d.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return false, closedError(op)
	}
	poolSt, poolPtr, err := acquirePool(pool, op)
	if err != nil {
		return false, err
	}
	defer releasePool(poolSt)

	// The C helper substitutes a read-only static sentinel when data == nil and
	// len(data) == 0 so C enforces exact NeedMorePackets -> CapacityExceeded ->
	// DuplicatePacket -> InvalidSize precedence with zero Go heap allocations.
	res := C.serval_go_fountain_decoder_verify_extra_packet_val(
		st.ptr,
		C.uint32_t(packetID),
		bytePtr(data),
		C.size_t(len(data)),
		poolPtr,
		bytePtr(scratch),
		C.size_t(len(scratch)),
	)
	runtime.KeepAlive(data)
	runtime.KeepAlive(scratch)
	if res.status == C.SERVAL_STATUS_OK {
		if res.consistent != 1 {
			return false, newError(op, StatusInternalError, "C verify_extra_packet returned OK without consistent=1")
		}
		return true, nil
	}
	if res.status == C.SERVAL_STATUS_INVALID_ARGUMENT && res.consistent == 0 {
		return false, nil
	}
	return false, statusToError(op, res.status)
}

// ============================================================================
// Mode 1 Wave D: Immutable Shared-Geometry Multi-Stripe Decode Plan (7.5a)
// ============================================================================

// FountainDecodePlanWorkspaceBytes returns the persistent C++ scalar plan arena
// bytes required for (k, packetIDs, cfg), or 0 on invalid arguments, overflow,
// or ABI mismatch.
func FountainDecodePlanWorkspaceBytes(k uint32, packetIDs []uint32, cfg *FountainConfig) int {
	if ensureABI() != nil {
		return 0
	}
	countC, okCount := intToUint32(len(packetIDs))
	if !okCount {
		return 0
	}
	var hasCfg C.int
	var cCfg C.serval_fountain_config_t
	if cfg != nil {
		cCfg = cfg.toC()
		hasCfg = 1
	}
	recordLayoutBridgeCall()
	n, ok := sizeToInt(C.serval_go_fountain_decode_plan_workspace_bytes_val(
		C.uint32_t(k), uint32Ptr(packetIDs), countC, hasCfg, cCfg))
	runtime.KeepAlive(packetIDs)
	if !ok {
		return 0
	}
	return n
}

// FountainDecodePlanInitScratchBytes returns an alignment-independent sufficient
// external scratch size for NewFountainDecodePlan, or 0 on invalid arguments,
// overflow, or ABI mismatch.
func FountainDecodePlanInitScratchBytes(k uint32, packetIDs []uint32, cfg *FountainConfig, maxThreads uint32) int {
	if ensureABI() != nil {
		return 0
	}
	countC, okCount := intToUint32(len(packetIDs))
	if !okCount {
		return 0
	}
	var hasCfg C.int
	var cCfg C.serval_fountain_config_t
	if cfg != nil {
		cCfg = cfg.toC()
		hasCfg = 1
	}
	recordLayoutBridgeCall()
	n, ok := sizeToInt(C.serval_go_fountain_decode_plan_init_scratch_bytes_val(
		C.uint32_t(k), uint32Ptr(packetIDs), countC, hasCfg, cCfg, C.uint32_t(maxThreads)))
	runtime.KeepAlive(packetIDs)
	if !ok {
		return 0
	}
	return n
}

// FountainDecodePlanStripeScratchBytes returns a conservative pre-create
// alignment-independent external scratch bound for DecodeStripe /
// DecodeStripeContiguous (packetCount < k clamps to k; callers passing
// packetCount > k to NewFountainDecodePlan must pass >= actual count).
// Returns 0 on invalid arguments, overflow, or ABI mismatch.
func FountainDecodePlanStripeScratchBytes(
	k uint32,
	packetBytes int,
	packetCount uint32,
	cfg *FountainConfig,
	maxThreads uint32,
) int {
	if ensureABI() != nil {
		return 0
	}
	s, ok := intToSize(packetBytes)
	if !ok {
		return 0
	}
	var hasCfg C.int
	var cCfg C.serval_fountain_config_t
	if cfg != nil {
		cCfg = cfg.toC()
		hasCfg = 1
	}
	recordLayoutBridgeCall()
	n, ok := sizeToInt(C.serval_go_fountain_decode_plan_stripe_scratch_bytes_val(
		C.uint32_t(k), s, C.uint32_t(packetCount), hasCfg, cCfg, C.uint32_t(maxThreads)))
	if !ok {
		return 0
	}
	return n
}

type fountainDecodePlanState struct {
	mu               sync.RWMutex
	ptr              *C.serval_fountain_decode_plan_t
	id               uint64
	k                uint32
	inputPacketCount uint32
}

func (st *fountainDecodePlanState) finalize() {
	st.mu.Lock()
	destroyed := false
	var status C.serval_status_t
	if st.ptr != nil {
		status = C.serval_fountain_decode_plan_destroy(st.ptr)
		st.ptr = nil
		destroyed = true
	}
	id := st.id
	st.mu.Unlock()
	if destroyed {
		notifyFinalizedForTest("FountainDecodePlan", id, Status(status))
	}
}

// FountainDecodePlan holds precomputed immutable Mode 1 scalar inversion
// factors for a fixed (K, packetIDs) erasure geometry, amortizing scalar plan
// setup across multiple lockstep stripes concurrently across goroutines.
//
// After NewFountainDecodePlan returns, any number of goroutines may call
// DecodeStripe, DecodeStripeContiguous, PlanStripeScratchBytes, and all
// accessors concurrently with disjoint output and scratch buffers (not
// overlapping peer active inputs, outputs, or scratch). Always call Close()
// when done.
type FountainDecodePlan struct {
	state *fountainDecodePlanState
}

// NewFountainDecodePlan precomputes an immutable decode plan for block size k
// and arrival sequence packetIDs (copied internally; packetIDs does not need to
// outlive this call).
//
// Pass pool == nil for 1T construction or a shared *ThreadPool (borrowed only
// for this call). Pass empty initScratch (nil or len == 0) for automatic native
// scratch allocation, or a buffer sized via FountainDecodePlanInitScratchBytes.
func NewFountainDecodePlan(
	k uint32,
	packetIDs []uint32,
	cfg *FountainConfig,
	pool *ThreadPool,
	initScratch []byte,
) (*FountainDecodePlan, error) {
	const op = "NewFountainDecodePlan"
	if err := ensureABI(); err != nil {
		return nil, err
	}
	poolSt, poolPtr, err := acquirePool(pool, op)
	if err != nil {
		return nil, err
	}
	defer releasePool(poolSt)

	if cfg != nil {
		cfgPtr, cfgLen := fountainConfigRange(cfg)
		scPtr, scLen := bytesRange(initScratch)
		if byteRangesOverlap(cfgPtr, cfgLen, scPtr, scLen) {
			return nil, newError(op, StatusInvalidArgument, "cfg overlaps initScratch")
		}
	}
	if k == 0 || k > FountainMaxK {
		return nil, newError(op, StatusInvalidArgument, "k out of range")
	}
	countC, okCount := intToUint32(len(packetIDs))
	if !okCount {
		return nil, newError(op, StatusInvalidSize, "packet count exceeds uint32")
	}
	var hasCfg C.int
	var cCfg C.serval_fountain_config_t
	if cfg != nil {
		if cfg.NumThreads > MaxThreads {
			return nil, newError(op, StatusInvalidArgument, "NumThreads exceeds MaxThreads")
		}
		cCfg = cfg.toC()
		hasCfg = 1
	}

	var raw *C.serval_fountain_decode_plan_t
	recordLayoutBridgeCall()
	status := C.serval_go_fountain_decode_plan_create_val(
		C.uint32_t(k),
		uint32Ptr(packetIDs),
		countC,
		hasCfg,
		cCfg,
		poolPtr,
		bytePtr(initScratch),
		C.size_t(len(initScratch)),
		&raw,
	)
	runtime.KeepAlive(cfg)
	runtime.KeepAlive(packetIDs)
	runtime.KeepAlive(initScratch)
	if status != C.SERVAL_STATUS_OK {
		return nil, statusToError(op, status)
	}
	if raw == nil {
		return nil, newError(op, StatusInternalError, "C create returned nil decode plan")
	}
	st := &fountainDecodePlanState{
		ptr:              raw,
		id:               nextHandleIDForTest(),
		k:                k,
		inputPacketCount: uint32(len(packetIDs)),
	}
	runtime.SetFinalizer(st, (*fountainDecodePlanState).finalize)
	return &FountainDecodePlan{state: st}, nil
}

// Close releases the underlying C decode plan. Close is idempotent and safe on
// nil or zero-value handles.
func (p *FountainDecodePlan) Close() error {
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
	status := C.serval_fountain_decode_plan_destroy(st.ptr)
	if status != C.SERVAL_STATUS_OK {
		return statusToError("FountainDecodePlan.Close", status)
	}
	st.ptr = nil
	runtime.SetFinalizer(st, nil)
	return nil
}

// PlanStripeScratchBytes returns the tight plan-specific alignment-independent
// external scratch bound for DecodeStripe / DecodeStripeContiguous on this plan
// (always <= FountainDecodePlanStripeScratchBytes; 0 if closed or invalid).
func (p *FountainDecodePlan) PlanStripeScratchBytes(packetBytes int, maxThreads uint32) int {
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
	s, ok := intToSize(packetBytes)
	if !ok {
		return 0
	}
	n, ok := sizeToInt(C.serval_fountain_decode_plan_plan_stripe_scratch_bytes(
		st.ptr, s, C.uint32_t(maxThreads)))
	if !ok {
		return 0
	}
	return n
}

// DecodeStripe concurrently decodes one stripe of packetBytes-byte packets using
// this precomputed plan, writing recovered sources directly into caller-owned
// outSources without Go-side payload copying (using runtime.Pinner for strict
// GOEXPERIMENT=cgocheck2 safety).
//
// Surviving-source entries in outSources MAY be nil to skip copying; lost-source
// entries MUST be non-nil. Every non-nil outSources[i] must have length >=
// packetBytes and be pairwise disjoint and disjoint from all packets and
// stripeScratch. Pass empty stripeScratch (nil or len == 0) for automatic
// native scratch allocation, or a goroutine-local buffer sized via
// PlanStripeScratchBytes.
func (p *FountainDecodePlan) DecodeStripe(
	packetBytes int,
	packets [][]byte,
	outSources [][]byte,
	pool *ThreadPool,
	stripeScratch []byte,
) (FountainDecodeStats, error) {
	const op = "FountainDecodePlan.DecodeStripe"
	if p == nil || p.state == nil {
		return FountainDecodeStats{}, closedError(op)
	}
	st := p.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return FountainDecodeStats{}, closedError(op)
	}
	poolSt, poolPtr, err := acquirePool(pool, op)
	if err != nil {
		return FountainDecodeStats{}, err
	}
	defer releasePool(poolSt)

	sC, okS := intToSize(packetBytes)
	if !okS || packetBytes == 0 {
		return FountainDecodeStats{}, newError(op, StatusInvalidSize, "packetBytes must be >= 1")
	}
	inCountInt, okIn := uint32ToInt(st.inputPacketCount)
	kInt, okK := uint32ToInt(st.k)
	if !okIn || !okK || len(packets) != inCountInt || len(outSources) != kInt {
		return FountainDecodeStats{}, newError(op, StatusInvalidSize, "packets/outSources length must match plan")
	}
	for i := range packets {
		if len(packets[i]) == 0 {
			return FountainDecodeStats{}, newError(op, StatusInvalidSize, "input packet cannot be empty")
		}
	}
	for i := range outSources {
		if outSources[i] != nil && len(outSources[i]) < packetBytes {
			return FountainDecodeStats{}, newError(op, StatusInvalidSize, "non-nil output source buffer shorter than packetBytes")
		}
	}
	if err := preflightAlloc(op,
		allocPart{inCountInt, unsafe.Sizeof((*C.uint8_t)(nil))},
		allocPart{inCountInt, unsafe.Sizeof(C.size_t(0))},
		allocPart{kInt, unsafe.Sizeof((*C.uint8_t)(nil))},
	); err != nil {
		return FountainDecodeStats{}, err
	}

	if inCountInt > math.MaxInt-kInt {
		return FountainDecodeStats{}, newError(op, StatusInvalidSize, "pointer table size overflow")
	}
	totalPtrs := inCountInt + kInt

	// Pin all caller-owned Go payload slices FIRST and allocate the C pointer
	// table SECOND so LIFO defer teardown ALWAYS frees the C pointer table
	// BEFORE unpinning Go payload memory. Keeping the pointer table in C memory
	// (paired with runtime.Pinner and uint8_t* scratch) ensures DecodeStripe
	// works cleanly even when caller slices reside inside pointer-bearing Go
	// structs (e.g., sync.Pool / ring-buffer nodes) under both default
	// GODEBUG=cgocheck=1 and GOEXPERIMENT=cgocheck2.
	var pinner runtime.Pinner
	defer pinner.Unpin()

	inLens := make([]C.size_t, inCountInt)
	rawPtrs := C.calloc(C.size_t(totalPtrs), C.size_t(unsafe.Sizeof((*C.uint8_t)(nil))))
	if rawPtrs == nil {
		return FountainDecodeStats{}, newError(op, StatusOutOfMemory, "failed to allocate C pointer table")
	}
	defer C.free(rawPtrs)

	ptrSlice := unsafe.Slice((**C.uint8_t)(rawPtrs), totalPtrs)
	inPtrs := ptrSlice[:inCountInt:inCountInt]
	outPtrs := ptrSlice[inCountInt:totalPtrs:totalPtrs]
	for i, pkt := range packets {
		pinner.Pin(&pkt[0])
		inPtrs[i] = (*C.uint8_t)(unsafe.Pointer(&pkt[0]))
		inLens[i] = C.size_t(len(pkt))
	}
	for i, out := range outSources {
		if out != nil {
			pinner.Pin(&out[0])
			outPtrs[i] = (*C.uint8_t)(unsafe.Pointer(&out[0]))
		}
	}

	recordLayoutBridgeCall()
	res := C.serval_go_fountain_decode_plan_decode_stripe_val(
		st.ptr,
		sC,
		&inPtrs[0],
		sizePtr(inLens),
		C.uint32_t(st.inputPacketCount),
		&outPtrs[0],
		C.uint32_t(st.k),
		poolPtr,
		bytePtr(stripeScratch),
		C.size_t(len(stripeScratch)),
	)
	runtime.KeepAlive(packets)
	runtime.KeepAlive(outSources)
	runtime.KeepAlive(inLens)
	runtime.KeepAlive(stripeScratch)
	if res.status != C.SERVAL_STATUS_OK {
		return FountainDecodeStats{}, statusToError(op, res.status)
	}
	return fountainDecodeStatsFromC(res.stats), nil
}

// DecodeStripeContiguous concurrently decodes one contiguous stripe using this
// precomputed plan with zero Go heap allocations when packetLens == nil and
// stripeScratch is preallocated via PlanStripeScratchBytes. Concurrent callers
// must supply disjoint dst and stripeScratch buffers that do not overlap any
// peer call's active packetsData, dst, or stripeScratch.
//
// inRowStride == 0 defaults to FountainMaxRepairWireBytes(packetBytes);
// outRowStride == 0 defaults to packetBytes. If packetLens == nil, canonical
// wire lengths are inferred from the plan's packet IDs.
func (p *FountainDecodePlan) DecodeStripeContiguous(
	packetBytes int,
	packetsData []byte,
	inRowStride int,
	packetLens []int,
	dst []byte,
	outRowStride int,
	pool *ThreadPool,
	stripeScratch []byte,
) (FountainDecodeStats, error) {
	const op = "FountainDecodePlan.DecodeStripeContiguous"
	if p == nil || p.state == nil {
		return FountainDecodeStats{}, closedError(op)
	}
	st := p.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return FountainDecodeStats{}, closedError(op)
	}
	poolSt, poolPtr, err := acquirePool(pool, op)
	if err != nil {
		return FountainDecodeStats{}, err
	}
	defer releasePool(poolSt)

	sC, okS := intToSize(packetBytes)
	if !okS || packetBytes == 0 {
		return FountainDecodeStats{}, newError(op, StatusInvalidSize, "packetBytes must be >= 1")
	}
	inStrideC, okInStride := intToSize(inRowStride)
	if !okInStride {
		return FountainDecodeStats{}, newError(op, StatusInvalidSize, "negative inRowStride")
	}
	outStrideC, okOutStride := intToSize(outRowStride)
	if !okOutStride {
		return FountainDecodeStats{}, newError(op, StatusInvalidSize, "negative outRowStride")
	}
	inCountInt, okIn := uint32ToInt(st.inputPacketCount)
	kInt, okK := uint32ToInt(st.k)
	if !okIn || !okK {
		return FountainDecodeStats{}, newError(op, StatusInvalidSize, "plan counts exceed platform int")
	}
	if packetLens != nil && len(packetLens) != inCountInt {
		return FountainDecodeStats{}, newError(op, StatusInvalidSize, "len(packetLens) must equal InputPacketCount")
	}

	effOutStride := outRowStride
	if effOutStride == 0 {
		effOutStride = packetBytes
	}
	if effOutStride < packetBytes {
		return FountainDecodeStats{}, newError(op, StatusInvalidSize, "outRowStride shorter than packetBytes")
	}
	outRequired, okOut := checkedExtent(kInt, effOutStride, packetBytes)
	if !okOut || len(dst) < outRequired {
		return FountainDecodeStats{}, newError(op, StatusInvalidSize, "dst shorter than required output extent")
	}
	if len(packetsData) == 0 {
		return FountainDecodeStats{}, newError(op, StatusInvalidSize, "packetsData shorter than required extent")
	}

	var cLens []C.size_t
	if packetLens != nil {
		for _, l := range packetLens {
			if l < 0 {
				return FountainDecodeStats{}, newError(op, StatusInvalidSize, "negative packet length")
			}
		}
		// Validate Go-copied packetLens against active output extent and scratch
		// before copying into cLens (matching native C Phase-0 disjointness).
		plPtr, plLen := intsRange(packetLens)
		dstPtr, dstLen := bytesRange(dst[:outRequired])
		scPtr, scLen := bytesRange(stripeScratch)
		if byteRangesOverlap(plPtr, plLen, dstPtr, dstLen) ||
			byteRangesOverlap(plPtr, plLen, scPtr, scLen) {
			return FountainDecodeStats{}, newError(op, StatusInvalidArgument, "packetLens overlaps dst or stripeScratch")
		}
		if err := preflightAlloc(op, allocPart{len(packetLens), unsafe.Sizeof(C.size_t(0))}); err != nil {
			return FountainDecodeStats{}, err
		}
		cLens = make([]C.size_t, len(packetLens))
		for i, l := range packetLens {
			cLens[i] = C.size_t(l)
		}
	}

	recordLayoutBridgeCall()
	res := C.serval_go_fountain_decode_plan_decode_stripe_contiguous_val(
		st.ptr,
		sC,
		bytePtr(packetsData),
		C.size_t(len(packetsData)),
		inStrideC,
		sizePtr(cLens),
		C.uint32_t(st.inputPacketCount),
		bytePtr(dst),
		C.size_t(len(dst)),
		outStrideC,
		poolPtr,
		bytePtr(stripeScratch),
		C.size_t(len(stripeScratch)),
	)
	runtime.KeepAlive(packetsData)
	runtime.KeepAlive(packetLens)
	runtime.KeepAlive(cLens)
	runtime.KeepAlive(dst)
	runtime.KeepAlive(stripeScratch)
	if res.status != C.SERVAL_STATUS_OK {
		return FountainDecodeStats{}, statusToError(op, res.status)
	}
	return fountainDecodeStatsFromC(res.stats), nil
}

// SourceCount returns the planned block size K (0 if closed).
func (p *FountainDecodePlan) SourceCount() uint32 {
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
	return uint32(C.serval_fountain_decode_plan_source_count(st.ptr))
}

// DomainSize returns the dyadic FFT domain size T = next_pow2(K) (0 if closed).
func (p *FountainDecodePlan) DomainSize() uint32 {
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
	return uint32(C.serval_fountain_decode_plan_domain_size(st.ptr))
}

// InputPacketCount returns the number of input packets recorded by this plan (0 if closed).
func (p *FountainDecodePlan) InputPacketCount() uint32 {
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
	return uint32(C.serval_fountain_decode_plan_input_packet_count(st.ptr))
}

// LostSourceCount returns the number of missing sources solved by this plan (0 if closed).
func (p *FountainDecodePlan) LostSourceCount() uint32 {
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
	return uint32(C.serval_fountain_decode_plan_lost_source_count(st.ptr))
}

// DenseBlockCount returns the number of dense contiguous repair blocks in this plan (0 if closed).
func (p *FountainDecodePlan) DenseBlockCount() uint32 {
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
	return uint32(C.serval_fountain_decode_plan_dense_block_count(st.ptr))
}

// SparseRepairCount returns the number of sparse repairs in this plan (0 if closed).
func (p *FountainDecodePlan) SparseRepairCount() uint32 {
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
	return uint32(C.serval_fountain_decode_plan_sparse_repair_count(st.ptr))
}

// ActiveTier returns the Artin-Schreier field tier required by this plan (TierInvalid if closed).
func (p *FountainDecodePlan) ActiveTier() Tier {
	if p == nil || p.state == nil {
		return TierInvalid
	}
	st := p.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return TierInvalid
	}
	return Tier(C.serval_fountain_decode_plan_active_tier(st.ptr))
}
