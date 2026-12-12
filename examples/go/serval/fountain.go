// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

package serval

/*
#include <serval/serval_c.h>
#include <string.h>

typedef struct {
	serval_status_t status;
	serval_fountain_decode_stats_t stats;
} serval_go_fountain_decode_result_t;

// Value-passing wrappers avoid Go pointer-escape heap allocations for cfg/stats
// on stateless decode hot paths (FountainDecodeBlockContiguous with nil packetLens).
static inline size_t serval_go_fountain_decode_block_scratch_bytes_val(
	uint32_t k,
	size_t packet_bytes,
	uint32_t packet_count,
	int has_cfg,
	serval_fountain_config_t cfg_val,
	uint32_t max_threads
) {
	return serval_fountain_decode_block_scratch_bytes(
		k, packet_bytes, packet_count, has_cfg ? &cfg_val : NULL, max_threads);
}

static inline serval_go_fountain_decode_result_t serval_go_fountain_decode_block_contiguous_val(
	uint32_t k,
	size_t packet_bytes,
	int has_cfg,
	serval_fountain_config_t cfg_val,
	const uint32_t* packet_ids,
	const uint8_t* packets_data,
	size_t packets_bytes,
	size_t in_row_stride,
	const size_t* packet_lens,
	uint32_t packet_count,
	uint8_t* out_data,
	size_t out_bytes,
	size_t out_row_stride,
	serval_thread_pool_t* pool,
	void* scratch,
	size_t scratch_bytes
) {
	serval_go_fountain_decode_result_t res;
	memset(&res, 0, sizeof(res));
	res.status = serval_fountain_decode_block_contiguous(
		k, packet_bytes, has_cfg ? &cfg_val : NULL,
		packet_ids, packets_data, packets_bytes, in_row_stride, packet_lens,
		packet_count, out_data, out_bytes, out_row_stride, pool, scratch, scratch_bytes,
		&res.stats);
	return res;
}
*/
import "C"

import (
	"encoding"
	"encoding/binary"
	"fmt"
	"runtime"
	"slices"
	"sync"
	"unsafe"
)

var (
	_ encoding.BinaryMarshaler   = FountainPacketHeader{}
	_ encoding.BinaryUnmarshaler = (*FountainPacketHeader)(nil)
)

// FountainDecodeRegime identifies the algorithmic decode regime selected by
// FountainDecoder for the most recent decode.
type FountainDecodeRegime uint32

const (
	RegimeNone      FountainDecodeRegime = C.SERVAL_FOUNTAIN_REGIME_NONE
	RegimeZeroLoss  FountainDecodeRegime = C.SERVAL_FOUNTAIN_REGIME_ZERO_LOSS
	RegimeADirect   FountainDecodeRegime = C.SERVAL_FOUNTAIN_REGIME_A_DIRECT
	RegimeAResidual FountainDecodeRegime = C.SERVAL_FOUNTAIN_REGIME_A_RESIDUAL
	RegimeBDense    FountainDecodeRegime = C.SERVAL_FOUNTAIN_REGIME_B_DENSE
	RegimeCSparse   FountainDecodeRegime = C.SERVAL_FOUNTAIN_REGIME_C_SPARSE
	RegimeBCHybrid  FountainDecodeRegime = C.SERVAL_FOUNTAIN_REGIME_BC_HYBRID
)

// String returns the human-readable regime name.
func (r FountainDecodeRegime) String() string {
	switch r {
	case RegimeNone:
		return "None"
	case RegimeZeroLoss:
		return "ZeroLoss"
	case RegimeADirect:
		return "RegimeA_Direct"
	case RegimeAResidual:
		return "RegimeA_Residual"
	case RegimeBDense:
		return "RegimeB_Dense"
	case RegimeCSparse:
		return "RegimeC_Sparse"
	case RegimeBCHybrid:
		return "RegimeBC_Hybrid"
	default:
		return fmt.Sprintf("UnknownRegime(%d)", uint32(r))
	}
}

// FountainCachePolicy controls the Mode 1 FountainEncoder persistent workspace
// memory footprint vs cold random-access emission speed tradeoff.
type FountainCachePolicy uint32

const (
	// FountainCacheFull is the default (~3.01x block RAM): full epoch + DFS + micro cache.
	FountainCacheFull FountainCachePolicy = C.SERVAL_FOUNTAIN_CACHE_FULL
	// FountainCacheNoDFS omits the persistent DFS cache (~2.01x block RAM).
	FountainCacheNoDFS FountainCachePolicy = C.SERVAL_FOUNTAIN_CACHE_NO_DFS
	// FountainCacheMinimal stores only the canonical polynomial and mask (~1.004x block RAM).
	FountainCacheMinimal FountainCachePolicy = C.SERVAL_FOUNTAIN_CACHE_MINIMAL
)

// String returns the human-readable cache policy name.
func (p FountainCachePolicy) String() string {
	switch p {
	case FountainCacheFull:
		return "Full"
	case FountainCacheNoDFS:
		return "NoDFS"
	case FountainCacheMinimal:
		return "Minimal"
	default:
		return fmt.Sprintf("UnknownCachePolicy(%d)", uint32(p))
	}
}

// FountainConfig configures Mode 1 FountainEncoder and FountainDecoder handles.
//
// IMPORTANT: Always construct a FountainConfig starting from
// DefaultFountainConfig() (or pass nil to NewFountainEncoder/NewFountainDecoder).
// A partial struct literal like &FountainConfig{NumThreads: 4} sets
// DirectCauchyMaxErasures and ResidualFastpathMaxErasures to 0 (disabling both
// auto fastpaths instead of using FountainAutoThreshold).
//
// NumThreads is strictly local to each encoder or decoder handle (0 or 1 =
// single-threaded with zero background threads; 2..MaxThreads = private pool).
// Encoder and decoder thread counts are completely independent (T_enc != T_dec).
type FountainConfig struct {
	DirectCauchyMaxErasures     uint32
	ResidualFastpathMaxErasures uint32
	DenseBlockMinPackets        uint32
	SparseDirectMaxCount        uint32
	SingleEmitCacheRows         uint32
	NumThreads                  uint32
	// IncrementalEpochRebase enables opt-in double-buffered incremental GF(2^16)
	// Tier-3 epoch rebasing on FountainEncoder (default false = +0 B workspace).
	// Ignored by FountainDecoder, FountainDecodeBlock*, and FountainDecodePlan.
	IncrementalEpochRebase bool
}

// DefaultFountainConfig returns the frozen v1 default Mode 1 configuration.
func DefaultFountainConfig() FountainConfig {
	return FountainConfig{
		DirectCauchyMaxErasures:     FountainAutoThreshold,
		ResidualFastpathMaxErasures: FountainAutoThreshold,
		DenseBlockMinPackets:        0,
		SparseDirectMaxCount:        32,
		SingleEmitCacheRows:         16,
		NumThreads:                  1,
	}
}

// WithNumThreads returns a copy of c with NumThreads set to n.
func (c FountainConfig) WithNumThreads(n uint32) FountainConfig {
	c.NumThreads = n
	return c
}

// WithDirectCauchyMaxErasures returns a copy of c with DirectCauchyMaxErasures set.
func (c FountainConfig) WithDirectCauchyMaxErasures(n uint32) FountainConfig {
	c.DirectCauchyMaxErasures = n
	return c
}

// WithResidualFastpathMaxErasures returns a copy of c with ResidualFastpathMaxErasures set.
func (c FountainConfig) WithResidualFastpathMaxErasures(n uint32) FountainConfig {
	c.ResidualFastpathMaxErasures = n
	return c
}

// WithDenseBlockMinPackets returns a copy of c with DenseBlockMinPackets set.
func (c FountainConfig) WithDenseBlockMinPackets(n uint32) FountainConfig {
	c.DenseBlockMinPackets = n
	return c
}

// WithSparseDirectMaxCount returns a copy of c with SparseDirectMaxCount set.
func (c FountainConfig) WithSparseDirectMaxCount(n uint32) FountainConfig {
	c.SparseDirectMaxCount = n
	return c
}

// WithSingleEmitCacheRows returns a copy of c with SingleEmitCacheRows set.
func (c FountainConfig) WithSingleEmitCacheRows(n uint32) FountainConfig {
	c.SingleEmitCacheRows = n
	return c
}

// WithIncrementalEpochRebase returns a copy of c with IncrementalEpochRebase set.
func (c FountainConfig) WithIncrementalEpochRebase(enable bool) FountainConfig {
	c.IncrementalEpochRebase = enable
	return c
}

func boolToCInt(b bool) C.int {
	if b {
		return 1
	}
	return 0
}

func (c FountainConfig) toC() C.serval_fountain_config_t {
	return C.serval_fountain_config_t{
		direct_cauchy_max_erasures:     C.uint32_t(c.DirectCauchyMaxErasures),
		residual_fastpath_max_erasures: C.uint32_t(c.ResidualFastpathMaxErasures),
		dense_block_min_packets:        C.uint32_t(c.DenseBlockMinPackets),
		sparse_direct_max_count:        C.uint32_t(c.SparseDirectMaxCount),
		single_emit_cache_rows:         C.uint32_t(c.SingleEmitCacheRows),
		num_threads:                    C.uint32_t(c.NumThreads),
	}
}

// FountainDecodeStats holds diagnostics from the most recent FountainDecoder decode.
type FountainDecodeStats struct {
	Regime            FountainDecodeRegime
	ActiveTier        Tier
	K                 uint32
	DomainT           uint32
	LostSourceCount   uint32
	RepairUsedCount   uint32
	DenseBlockCount   uint32
	SparseRepairCount uint32
	MaxCoord          uint32
}

// FountainPacketHeader is the optional 16-byte little-endian Mode 1 wire header.
type FountainPacketHeader struct {
	BlockID      uint32
	PacketID     uint32
	K            uint32
	PayloadBytes uint32
}

// NewFountainPacketHeader constructs a validated Mode 1 packet header.
func NewFountainPacketHeader(blockID, packetID, k uint32, payloadBytes int) (FountainPacketHeader, error) {
	if err := ensureABI(); err != nil {
		return FountainPacketHeader{}, err
	}
	if k == 0 || k > FountainMaxK {
		return FountainPacketHeader{}, newError("NewFountainPacketHeader", StatusInvalidArgument, "k out of range")
	}
	pb, ok := intToUint32(payloadBytes)
	if !ok || pb == 0 {
		return FountainPacketHeader{}, newError("NewFountainPacketHeader", StatusInvalidSize, "payloadBytes out of uint32 range")
	}
	if !FountainIsValidPacketID(k, packetID) {
		return FountainPacketHeader{}, newError("NewFountainPacketHeader", StatusCapacityExceeded, "packetID out of domain")
	}
	return FountainPacketHeader{
		BlockID:      blockID,
		PacketID:     packetID,
		K:            k,
		PayloadBytes: uint32(pb),
	}, nil
}

// Validate checks all structural Mode 1 header invariants matching
// serval_fountain_header_validate: 1 <= K <= FountainMaxK, PayloadBytes >= 1
// with align_up(PayloadBytes, 4) representable in uintptr/size_t, and PacketID
// within the 2^32 coordinate horizon. (On 64-bit LP64 this is identical to
// legacy fixed-header serval_fountain_header_deserialize; on 32-bit ILP32 it
// additionally rejects PayloadBytes > 0xFFFFFFFC whose align_up(S, 4) overflows
// 32-bit size_t.)
func (h FountainPacketHeader) Validate() error {
	if h.K == 0 || h.K > FountainMaxK {
		return newError("FountainPacketHeader.Validate", StatusInvalidArgument, "k out of range [1, FountainMaxK]")
	}
	if h.PayloadBytes == 0 || uint64(h.PayloadBytes) > uint64(^uint(0)-3) {
		return newError("FountainPacketHeader.Validate", StatusInvalidArgument, "payloadBytes must be >= 1 and align_up(S,4) representable")
	}
	if h.PacketID >= h.K {
		t := nextPow2Uint64(h.K)
		rIdx := uint64(h.PacketID - h.K)
		if t+rIdx >= FountainInvalidCoord {
			return newError("FountainPacketHeader.Validate", StatusInvalidArgument, "packetID exceeds 2^32 coordinate horizon")
		}
	}
	return nil
}

// Encode encodes h into its canonical 16-byte little-endian fixed array (zero allocations).
func (h FountainPacketHeader) Encode() [FountainHeaderBytes]byte {
	var out [FountainHeaderBytes]byte
	binary.LittleEndian.PutUint32(out[0:4], h.BlockID)
	binary.LittleEndian.PutUint32(out[4:8], h.PacketID)
	binary.LittleEndian.PutUint32(out[8:12], h.K)
	binary.LittleEndian.PutUint32(out[12:16], h.PayloadBytes)
	return out
}

// MarshalBinary implements encoding.BinaryMarshaler, validating h and returning a 16-byte LE slice.
func (h FountainPacketHeader) MarshalBinary() ([]byte, error) {
	if err := h.Validate(); err != nil {
		return nil, newError("FountainPacketHeader.MarshalBinary", StatusInvalidArgument, err.Error())
	}
	out := h.Encode()
	return out[:], nil
}

// UnmarshalBinary implements encoding.BinaryUnmarshaler, requiring an exact 16-byte LE slice
// with semantically valid header fields.
func (h *FountainPacketHeader) UnmarshalBinary(data []byte) error {
	if h == nil {
		return newError("FountainPacketHeader.UnmarshalBinary", StatusInvalidArgument, "nil receiver")
	}
	if len(data) != FountainHeaderBytes {
		return newError("FountainPacketHeader.UnmarshalBinary", StatusInvalidSize, "buffer must be exactly 16 bytes")
	}
	parsed, err := UnmarshalFountainPacketHeader(data)
	if err != nil {
		return err
	}
	*h = parsed
	return nil
}

// UnmarshalFountainPacketHeaderRaw decodes the first 16 bytes of b as a raw
// little-endian Mode 1 header WITHOUT semantic field validation.
// Prefer UnmarshalFountainPacketHeader for untrusted wire inputs.
func UnmarshalFountainPacketHeaderRaw(b []byte) (FountainPacketHeader, error) {
	if len(b) < FountainHeaderBytes {
		return FountainPacketHeader{}, newError("UnmarshalFountainPacketHeaderRaw", StatusInvalidSize, "buffer shorter than 16 bytes")
	}
	return FountainPacketHeader{
		BlockID:      binary.LittleEndian.Uint32(b[0:4]),
		PacketID:     binary.LittleEndian.Uint32(b[4:8]),
		K:            binary.LittleEndian.Uint32(b[8:12]),
		PayloadBytes: binary.LittleEndian.Uint32(b[12:16]),
	}, nil
}

// UnmarshalFountainPacketHeader decodes and semantically validates the first
// 16 bytes of b as a little-endian Mode 1 packet header (accepts buffers >= 16
// bytes for prefix framing; rejects K == 0, K > FountainMaxK, PayloadBytes == 0,
// and out-of-domain PacketID with ErrInvalidArgument).
func UnmarshalFountainPacketHeader(b []byte) (FountainPacketHeader, error) {
	if len(b) < FountainHeaderBytes {
		return FountainPacketHeader{}, newError("UnmarshalFountainPacketHeader", StatusInvalidSize, "buffer shorter than 16 bytes")
	}
	parsed := FountainPacketHeader{
		BlockID:      binary.LittleEndian.Uint32(b[0:4]),
		PacketID:     binary.LittleEndian.Uint32(b[4:8]),
		K:            binary.LittleEndian.Uint32(b[8:12]),
		PayloadBytes: binary.LittleEndian.Uint32(b[12:16]),
	}
	if err := parsed.Validate(); err != nil {
		return FountainPacketHeader{}, newError("UnmarshalFountainPacketHeader", StatusInvalidArgument, err.Error())
	}
	return parsed, nil
}

// ============================================================================
// Pure Mode 1 Domain, Coordinate & Wire-Size Helpers
// ============================================================================

// FountainDomainSize returns the dyadic FFT domain size T = next_pow2(k), or 0 if k is invalid.
func FountainDomainSize(k uint32) uint32 {
	if ensureABI() != nil {
		return 0
	}
	return uint32(C.serval_fountain_domain_size(C.uint32_t(k)))
}

// FountainMaxRepairCount returns the exact number of valid 0-based repair indices
// for block size k (2^32 - next_pow2(k)), or 0 if k is invalid.
func FountainMaxRepairCount(k uint32) uint32 {
	if ensureABI() != nil {
		return 0
	}
	return uint32(C.serval_fountain_max_repair_count(C.uint32_t(k)))
}

// FountainIsSourcePacket reports whether packetID is a source packet ID in [0, k).
func FountainIsSourcePacket(k, packetID uint32) bool {
	if ensureABI() != nil {
		return false
	}
	return C.serval_fountain_is_source_packet(C.uint32_t(k), C.uint32_t(packetID)) != 0
}

// FountainIsValidPacketID reports whether packetID is a valid source or repair packet ID for k.
func FountainIsValidPacketID(k, packetID uint32) bool {
	if ensureABI() != nil {
		return false
	}
	return C.serval_fountain_is_valid_packet_id(C.uint32_t(k), C.uint32_t(packetID)) != 0
}

// FountainRepairPacketID returns the wire packet ID (k + repairIdx) for a 0-based repairIdx.
// Returns (0, false) if k or repairIdx is out of range.
func FountainRepairPacketID(k, repairIdx uint32) (uint32, bool) {
	if ensureABI() != nil {
		return 0, false
	}
	id := uint32(C.serval_fountain_repair_packet_id(C.uint32_t(k), C.uint32_t(repairIdx)))
	if id == 0 {
		return 0, false
	}
	return id, true
}

// FountainRepairCoord returns the evaluation domain coordinate (T + repairIdx)
// for a 0-based repairIdx, or (0, false) if out of range.
func FountainRepairCoord(k, repairIdx uint32) (uint32, bool) {
	if ensureABI() != nil {
		return 0, false
	}
	coord := uint32(C.serval_fountain_repair_coord(C.uint32_t(k), C.uint32_t(repairIdx)))
	if coord == 0 {
		return 0, false
	}
	return coord, true
}

// FountainPacketIDToCoord maps packetID to its evaluation coordinate in [0, 0xFFFFFFFF].
// Returns (0, false) if (k, packetID) is invalid (0xFFFFFFFF is unambiguous when valid).
func FountainPacketIDToCoord(k, packetID uint32) (uint32, bool) {
	if ensureABI() != nil {
		return 0, false
	}
	c := uint64(C.serval_fountain_packet_id_to_coord(C.uint32_t(k), C.uint32_t(packetID)))
	if c >= FountainInvalidCoord {
		return 0, false
	}
	return uint32(c), true
}

// FountainPacketTier returns the Artin-Schreier field tier for (k, packetID),
// or TierInvalid if invalid.
func FountainPacketTier(k, packetID uint32) Tier {
	if ensureABI() != nil {
		return TierInvalid
	}
	return Tier(C.serval_fountain_packet_tier(C.uint32_t(k), C.uint32_t(packetID)))
}

// FountainMaxRepairWireBytes returns align_up(packetBytes, 4), or 0 on invalid/overflow.
func FountainMaxRepairWireBytes(packetBytes int) int {
	if ensureABI() != nil {
		return 0
	}
	s, ok := intToSize(packetBytes)
	if !ok {
		return 0
	}
	n, ok := sizeToInt(C.serval_fountain_max_repair_wire_bytes(s))
	if !ok {
		return 0
	}
	return n
}

// FountainPacketWireBytes returns the exact canonical wire length for (k, packetID),
// or 0 on invalid arguments/overflow.
func FountainPacketWireBytes(packetBytes int, k, packetID uint32) int {
	if ensureABI() != nil {
		return 0
	}
	s, ok := intToSize(packetBytes)
	if !ok {
		return 0
	}
	n, ok := sizeToInt(C.serval_fountain_packet_wire_bytes(s, C.uint32_t(k), C.uint32_t(packetID)))
	if !ok {
		return 0
	}
	return n
}

// FountainRepairWireBytesForIndex returns the exact wire length for 0-based repairIdx,
// or 0 on invalid arguments/overflow.
func FountainRepairWireBytesForIndex(packetBytes int, k, repairIdx uint32) int {
	if ensureABI() != nil {
		return 0
	}
	s, ok := intToSize(packetBytes)
	if !ok {
		return 0
	}
	n, ok := sizeToInt(C.serval_fountain_repair_wire_bytes_for_index(s, C.uint32_t(k), C.uint32_t(repairIdx)))
	if !ok {
		return 0
	}
	return n
}

// FountainEncoderWorkspaceBytesWithPolicy returns the persistent workspace byte
// footprint required by a Mode 1 encoder for (k, packetBytes, cfg, policy),
// including cfg.IncrementalEpochRebase when cfg != nil, or 0 on invalid
// arguments/policy/overflow/ABI mismatch.
func FountainEncoderWorkspaceBytesWithPolicy(k uint32, packetBytes int, cfg *FountainConfig, policy FountainCachePolicy) int {
	if ensureABI() != nil {
		return 0
	}
	s, ok := intToSize(packetBytes)
	if !ok {
		return 0
	}
	var cCfgPtr *C.serval_fountain_config_t
	var cCfg C.serval_fountain_config_t
	var incRebase C.int
	if cfg != nil {
		cCfg = cfg.toC()
		cCfgPtr = &cCfg
		incRebase = boolToCInt(cfg.IncrementalEpochRebase)
	}
	recordLayoutBridgeCall()
	n, ok := sizeToInt(C.serval_fountain_encoder_workspace_bytes_ex(
		C.uint32_t(k), s, cCfgPtr, C.serval_fountain_cache_policy_t(policy), incRebase))
	if !ok {
		return 0
	}
	return n
}

// FountainEncoderEmitScratchBytesWithPolicy returns the temporary emit scratch
// bytes required by a Mode 1 encoder for (k, packetBytes, maxThreads, policy),
// or 0 on invalid arguments/policy/overflow/ABI mismatch.
func FountainEncoderEmitScratchBytesWithPolicy(k uint32, packetBytes int, maxThreads uint32, policy FountainCachePolicy) int {
	if ensureABI() != nil {
		return 0
	}
	s, ok := intToSize(packetBytes)
	if !ok {
		return 0
	}
	n, ok := sizeToInt(C.serval_fountain_encoder_emit_scratch_bytes_with_policy(
		C.uint32_t(k), s, C.uint32_t(maxThreads), C.serval_fountain_cache_policy_t(policy)))
	if !ok {
		return 0
	}
	return n
}

// FountainEncoderConstEmitScratchBytes returns an alignment-independent sufficient
// scratch size for EmitRepairConst / EmitRepairConstTo, or 0 on error.
func FountainEncoderConstEmitScratchBytes(k uint32, packetBytes int, maxThreads uint32) int {
	if ensureABI() != nil {
		return 0
	}
	s, ok := intToSize(packetBytes)
	if !ok {
		return 0
	}
	n, ok := sizeToInt(C.serval_fountain_encoder_const_emit_scratch_bytes(
		C.uint32_t(k), s, C.uint32_t(maxThreads)))
	if !ok {
		return 0
	}
	return n
}

// FountainEncoderConstEmitBatchScratchBytes returns an alignment-independent sufficient
// scratch size for EmitRepairBatchConst / EmitRepairBatchConstTo, or 0 on error.
func FountainEncoderConstEmitBatchScratchBytes(k uint32, packetBytes int, count, maxThreads uint32) int {
	if ensureABI() != nil {
		return 0
	}
	s, ok := intToSize(packetBytes)
	if !ok {
		return 0
	}
	n, ok := sizeToInt(C.serval_fountain_encoder_const_emit_batch_scratch_bytes(
		C.uint32_t(k), s, C.uint32_t(count), C.uint32_t(maxThreads)))
	if !ok {
		return 0
	}
	return n
}

// FountainEncoderConstEmitSetScratchBytes returns an alignment-independent sufficient
// scratch size for EmitRepairSetConst / EmitRepairSetConstTo (0 when count == 0 or error).
func FountainEncoderConstEmitSetScratchBytes(k uint32, packetBytes int, count, maxThreads uint32) int {
	if ensureABI() != nil {
		return 0
	}
	s, ok := intToSize(packetBytes)
	if !ok {
		return 0
	}
	n, ok := sizeToInt(C.serval_fountain_encoder_const_emit_set_scratch_bytes(
		C.uint32_t(k), s, C.uint32_t(count), C.uint32_t(maxThreads)))
	if !ok {
		return 0
	}
	return n
}

// ============================================================================
// Mode 1: FountainEncoder
// ============================================================================

const smallBatchLenCap = 64

type fountainEncoderState struct {
	mu            sync.RWMutex
	ptr           *C.serval_fountain_encoder_t
	id            uint64
	activeIndexes int64                      // number of live FountainRandomRepairIndex handles borrowing ptr
	written       C.size_t                   // write-lock-protected cgo out-slot avoiding per-call heap escape
	batchLens     [smallBatchLenCap]C.size_t // write-lock-protected reusable cgo out-buffer for <= 64-packet batches

	// Reusable scratch (write-lock-protected; zeroed and released on Close/finalize).
	// Concurrent const-emit methods hold RLock and MUST NEVER touch these fields.
	stage []byte     // packed K*S rows for EncodeBlock([][]byte)
	lens  []C.size_t // > 64-entry written-length tables
}

func borrowedByIndexError(op string) error {
	return newError(op, StatusInvalidArgument, "encoder is borrowed by an active FountainRandomRepairIndex")
}

func (st *fountainEncoderState) scrubScratchLocked() {
	scrubBytes(&st.stage)
	scrubSizes(&st.lens)
}

func (st *fountainEncoderState) finalize() {
	st.mu.Lock()
	destroyed := false
	var status C.serval_status_t
	if st.ptr != nil {
		status = C.serval_fountain_encoder_destroy(st.ptr)
		st.ptr = nil
		destroyed = true
	}
	st.scrubScratchLocked()
	id := st.id
	st.mu.Unlock()
	if destroyed {
		notifyFinalizedForTest("FountainEncoder", id, Status(status))
	}
}

// FountainEncoder encodes a block of K source packets of S bytes into rateless
// repair packets spanning up to 2^32 - T unique repair indices.
//
// Methods are protected by an internal RWMutex on a shared heap-allocated state
// so accidental value copies or concurrent Close() calls cannot double-free or
// use-after-free. Mutating methods (Reset, AddSourcePacket, FinalizeSource,
// EncodeBlock*, EmitRepair*, Close) serialize exclusively; read-only accessors
// and concurrent const-emit methods (EmitRepair*Const*) acquire a shared read
// lock so multiple goroutines can emit repairs in parallel on a finalized
// encoder. Always call Close() when done.
type FountainEncoder struct {
	state *fountainEncoderState
}

// NewFountainEncoder creates a Mode 1 encoder for k source packets of packetBytes
// bytes each. If cfg is nil, DefaultFountainConfig() is used.
func NewFountainEncoder(k uint32, packetBytes int, cfg *FountainConfig) (*FountainEncoder, error) {
	if err := ensureABI(); err != nil {
		return nil, err
	}
	s, ok := intToSize(packetBytes)
	if !ok {
		return nil, newError("NewFountainEncoder", StatusInvalidSize, "negative packetBytes")
	}

	var cCfgPtr *C.serval_fountain_config_t
	var cCfg C.serval_fountain_config_t
	var incRebase C.int
	if cfg != nil {
		cCfg = cfg.toC()
		cCfgPtr = &cCfg
		incRebase = boolToCInt(cfg.IncrementalEpochRebase)
	}

	var raw *C.serval_fountain_encoder_t
	status := cBridgeFountainEncoderCreateEx(
		C.uint32_t(k), s, cCfgPtr, C.SERVAL_FOUNTAIN_CACHE_FULL, incRebase, nil, &raw)
	if status != C.SERVAL_STATUS_OK {
		return nil, statusToError("NewFountainEncoder", status)
	}
	if raw == nil {
		return nil, newError("NewFountainEncoder", StatusInternalError, "C create returned nil handle")
	}

	st := &fountainEncoderState{ptr: raw, id: nextHandleIDForTest()}
	runtime.SetFinalizer(st, (*fountainEncoderState).finalize)
	return &FountainEncoder{state: st}, nil
}

// NewFountainEncoderWithPolicy creates a Mode 1 encoder with an explicit
// persistent cache policy (FountainCacheFull, FountainCacheNoDFS, or FountainCacheMinimal).
func NewFountainEncoderWithPolicy(k uint32, packetBytes int, cfg *FountainConfig, policy FountainCachePolicy) (*FountainEncoder, error) {
	if err := ensureABI(); err != nil {
		return nil, err
	}
	s, ok := intToSize(packetBytes)
	if !ok {
		return nil, newError("NewFountainEncoderWithPolicy", StatusInvalidSize, "negative packetBytes")
	}
	var cCfgPtr *C.serval_fountain_config_t
	var cCfg C.serval_fountain_config_t
	var incRebase C.int
	if cfg != nil {
		cCfg = cfg.toC()
		cCfgPtr = &cCfg
		incRebase = boolToCInt(cfg.IncrementalEpochRebase)
	}
	var raw *C.serval_fountain_encoder_t
	status := cBridgeFountainEncoderCreateEx(
		C.uint32_t(k), s, cCfgPtr, C.serval_fountain_cache_policy_t(policy), incRebase, nil, &raw)
	if status != C.SERVAL_STATUS_OK {
		return nil, statusToError("NewFountainEncoderWithPolicy", status)
	}
	if raw == nil {
		return nil, newError("NewFountainEncoderWithPolicy", StatusInternalError, "C create returned nil handle")
	}
	st := &fountainEncoderState{ptr: raw, id: nextHandleIDForTest()}
	runtime.SetFinalizer(st, (*fountainEncoderState).finalize)
	return &FountainEncoder{state: st}, nil
}

// NewFountainEncoderWithPool creates a Mode 1 encoder with an explicit cache
// policy and optional shared *ThreadPool. If pool is nil, behaves identically to
// NewFountainEncoderWithPolicy. If pool is non-nil and closed, returns ErrClosed.
// When pool is non-nil, C retains an internal pool reference and spawns zero
// private worker threads.
func NewFountainEncoderWithPool(k uint32, packetBytes int, cfg *FountainConfig, policy FountainCachePolicy, pool *ThreadPool) (*FountainEncoder, error) {
	if err := ensureABI(); err != nil {
		return nil, err
	}
	poolSt, poolPtr, err := acquirePool(pool, "NewFountainEncoderWithPool")
	if err != nil {
		return nil, err
	}
	defer releasePool(poolSt)
	s, ok := intToSize(packetBytes)
	if !ok {
		return nil, newError("NewFountainEncoderWithPool", StatusInvalidSize, "negative packetBytes")
	}

	var cCfgPtr *C.serval_fountain_config_t
	var cCfg C.serval_fountain_config_t
	var incRebase C.int
	if cfg != nil {
		cCfg = cfg.toC()
		cCfgPtr = &cCfg
		incRebase = boolToCInt(cfg.IncrementalEpochRebase)
	}
	var raw *C.serval_fountain_encoder_t
	status := cBridgeFountainEncoderCreateEx(
		C.uint32_t(k), s, cCfgPtr, C.serval_fountain_cache_policy_t(policy), incRebase, poolPtr, &raw)
	if status != C.SERVAL_STATUS_OK {
		return nil, statusToError("NewFountainEncoderWithPool", status)
	}
	if raw == nil {
		return nil, newError("NewFountainEncoderWithPool", StatusInternalError, "C create returned nil handle")
	}
	st := &fountainEncoderState{ptr: raw, id: nextHandleIDForTest()}
	runtime.SetFinalizer(st, (*fountainEncoderState).finalize)
	return &FountainEncoder{state: st}, nil
}

// Close releases the underlying C encoder handle and any private worker pool.
// Close is idempotent and safe on nil or zero-value handles. Returns
// ErrInvalidArgument without closing if an active FountainRandomRepairIndex
// still borrows this encoder.
func (e *FountainEncoder) Close() error {
	if e == nil || e.state == nil {
		return nil
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return nil
	}
	if st.activeIndexes > 0 {
		return borrowedByIndexError("FountainEncoder.Close")
	}
	status := C.serval_fountain_encoder_destroy(st.ptr)
	if status != C.SERVAL_STATUS_OK {
		return statusToError("FountainEncoder.Close", status)
	}
	st.ptr = nil
	st.scrubScratchLocked()
	runtime.SetFinalizer(st, nil)
	return nil
}

// Reset transactionally reinitializes the encoder for a new block (k, packetBytes).
// If cfg is nil, the encoder preserves its existing configuration (including
// NumThreads, CachePolicy, and IncrementalEpochRebase). If cfg is non-nil,
// cfg.IncrementalEpochRebase is applied while preserving the existing CachePolicy.
// On error (including when borrowed by an active FountainRandomRepairIndex),
// the encoder's prior initialized state remains intact.
func (e *FountainEncoder) Reset(k uint32, packetBytes int, cfg *FountainConfig) error {
	if e == nil || e.state == nil {
		return closedError("FountainEncoder.Reset")
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("FountainEncoder.Reset")
	}
	if st.activeIndexes > 0 {
		return borrowedByIndexError("FountainEncoder.Reset")
	}
	s, ok := intToSize(packetBytes)
	if !ok {
		return newError("FountainEncoder.Reset", StatusInvalidSize, "negative packetBytes")
	}

	if cfg != nil {
		cCfg := cfg.toC()
		var curPolicy C.serval_fountain_cache_policy_t
		if pSt := C.serval_fountain_encoder_cache_policy(st.ptr, &curPolicy); pSt != C.SERVAL_STATUS_OK {
			return statusToError("FountainEncoder.Reset", pSt)
		}
		return statusToError("FountainEncoder.Reset",
			cBridgeFountainEncoderResetEx(st.ptr, C.uint32_t(k), s, &cCfg, curPolicy, boolToCInt(cfg.IncrementalEpochRebase)))
	}
	return statusToError("FountainEncoder.Reset",
		cBridgeFountainEncoderReset(st.ptr, C.uint32_t(k), s, nil))
}

// ResetWithPolicy transactionally reinitializes the encoder for a new block
// (k, packetBytes) with an explicit persistent cache policy. If cfg is nil,
// existing configuration (including NumThreads and IncrementalEpochRebase) is
// preserved. If cfg is non-nil, cfg.IncrementalEpochRebase is applied. On error
// (including when borrowed by an active FountainRandomRepairIndex), prior
// initialized state remains intact.
func (e *FountainEncoder) ResetWithPolicy(k uint32, packetBytes int, cfg *FountainConfig, policy FountainCachePolicy) error {
	if e == nil || e.state == nil {
		return closedError("FountainEncoder.ResetWithPolicy")
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("FountainEncoder.ResetWithPolicy")
	}
	if st.activeIndexes > 0 {
		return borrowedByIndexError("FountainEncoder.ResetWithPolicy")
	}
	s, ok := intToSize(packetBytes)
	if !ok {
		return newError("FountainEncoder.ResetWithPolicy", StatusInvalidSize, "negative packetBytes")
	}
	if cfg != nil {
		cCfg := cfg.toC()
		return statusToError("FountainEncoder.ResetWithPolicy",
			cBridgeFountainEncoderResetEx(st.ptr, C.uint32_t(k), s, &cCfg, C.serval_fountain_cache_policy_t(policy), boolToCInt(cfg.IncrementalEpochRebase)))
	}
	return statusToError("FountainEncoder.ResetWithPolicy",
		cBridgeFountainEncoderResetWithPolicy(st.ptr, C.uint32_t(k), s, nil, C.serval_fountain_cache_policy_t(policy)))
}

// AddSourcePacket ingests one source packet (idx in [0, K), len(data) == PacketBytes)
// into the streaming online IFFT_0 pipeline without copying payload in Go.
func (e *FountainEncoder) AddSourcePacket(idx uint32, data []byte) error {
	if e == nil || e.state == nil {
		return closedError("FountainEncoder.AddSourcePacket")
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("FountainEncoder.AddSourcePacket")
	}
	if st.activeIndexes > 0 {
		return borrowedByIndexError("FountainEncoder.AddSourcePacket")
	}
	if len(data) == 0 {
		return newError("FountainEncoder.AddSourcePacket", StatusInvalidSize, "source packet cannot be empty")
	}
	status := C.serval_fountain_encoder_add_source_packet(
		st.ptr, C.uint32_t(idx), bytePtr(data), C.size_t(len(data)))
	runtime.KeepAlive(data)
	return statusToError("FountainEncoder.AddSourcePacket", status)
}

// FinalizeSource completes streaming source encoding after all K source packets
// have been added via AddSourcePacket.
func (e *FountainEncoder) FinalizeSource() error {
	if e == nil || e.state == nil {
		return closedError("FountainEncoder.FinalizeSource")
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("FountainEncoder.FinalizeSource")
	}
	if st.activeIndexes > 0 {
		return borrowedByIndexError("FountainEncoder.FinalizeSource")
	}
	return statusToError("FountainEncoder.FinalizeSource",
		C.serval_fountain_encoder_finalize_source(st.ptr))
}

// EncodeBlockFlat bulk-encodes all K source packets from a single contiguous
// buffer of exact length K * PacketBytes with zero Go-side payload copying.
func (e *FountainEncoder) EncodeBlockFlat(contiguous []byte) error {
	if e == nil || e.state == nil {
		return closedError("FountainEncoder.EncodeBlockFlat")
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("FountainEncoder.EncodeBlockFlat")
	}
	if st.activeIndexes > 0 {
		return borrowedByIndexError("FountainEncoder.EncodeBlockFlat")
	}
	kInt, okK := uint32ToInt(uint32(C.serval_fountain_encoder_source_count(st.ptr)))
	sInt, okS := sizeToInt(C.serval_fountain_encoder_packet_bytes(st.ptr))
	total, okMul := checkedMulInt(kInt, sInt)
	if !okK || !okS || !okMul || len(contiguous) != total {
		return newError("FountainEncoder.EncodeBlockFlat", StatusInvalidSize, "contiguous length must equal K*PacketBytes")
	}
	status := C.serval_fountain_encoder_encode_block_contiguous(
		st.ptr, bytePtr(contiguous), C.size_t(len(contiguous)), C.size_t(sInt))
	runtime.KeepAlive(contiguous)
	return statusToError("FountainEncoder.EncodeBlockFlat", status)
}

// EncodeBlock bulk-encodes K source packets given as a slice of slices.
// To comply strictly with cgo pointer rules (GOEXPERIMENT=cgocheck2), this
// convenience wrapper copies all K rows into a reusable handle-owned contiguous
// staging buffer (0 Go heap allocations in steady state while K*S <=
// MaxRetainedScratchBytes) before making a single cgo call. Use
// EncodeBlockFlat for zero-copy bulk encoding.
func (e *FountainEncoder) EncodeBlock(packets [][]byte) error {
	if e == nil || e.state == nil {
		return closedError("FountainEncoder.EncodeBlock")
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("FountainEncoder.EncodeBlock")
	}
	if st.activeIndexes > 0 {
		return borrowedByIndexError("FountainEncoder.EncodeBlock")
	}
	kInt, okK := uint32ToInt(uint32(C.serval_fountain_encoder_source_count(st.ptr)))
	sInt, okS := sizeToInt(C.serval_fountain_encoder_packet_bytes(st.ptr))
	if !okK || !okS || len(packets) != kInt {
		return newError("FountainEncoder.EncodeBlock", StatusInvalidSize, "packet count must equal K")
	}
	for i := range packets {
		if len(packets[i]) != sInt {
			return newError("FountainEncoder.EncodeBlock", StatusInvalidSize, "each source packet must have length PacketBytes")
		}
	}
	if err := preflightAlloc("FountainEncoder.EncodeBlock", allocPart{kInt, uintptr(sInt)}); err != nil {
		return err
	}
	flat := reuseBytes(&st.stage, kInt*sInt)
	for i, pkt := range packets {
		copy(flat[i*sInt:(i+1)*sInt], pkt)
	}
	status := C.serval_fountain_encoder_encode_block_contiguous(
		st.ptr, bytePtr(flat), C.size_t(len(flat)), C.size_t(sInt))
	runtime.KeepAlive(flat)
	return statusToError("FountainEncoder.EncodeBlock", status)
}

// EmitRepairTo emits a single repair packet at 0-based repairIdx directly into
// caller-supplied dst (0 Go heap allocations on the preallocated happy path)
// and returns the exact byte count written.
func (e *FountainEncoder) EmitRepairTo(repairIdx uint32, dst []byte) (int, error) {
	if e == nil || e.state == nil {
		return 0, closedError("FountainEncoder.EmitRepairTo")
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0, closedError("FountainEncoder.EmitRepairTo")
	}
	if st.activeIndexes > 0 {
		return 0, borrowedByIndexError("FountainEncoder.EmitRepairTo")
	}
	if C.serval_fountain_encoder_finalized(st.ptr) == 0 {
		return 0, newError("FountainEncoder.EmitRepairTo", StatusInvalidArgument, "encoder not finalized")
	}
	k := C.serval_fountain_encoder_source_count(st.ptr)
	s := C.serval_fountain_encoder_packet_bytes(st.ptr)
	wireC := C.serval_fountain_repair_wire_bytes_for_index(s, k, C.uint32_t(repairIdx))
	if wireC == 0 {
		return 0, newError("FountainEncoder.EmitRepairTo", StatusCapacityExceeded, "repairIdx out of range")
	}
	wireInt, ok := sizeToInt(wireC)
	if !ok || len(dst) < wireInt {
		return 0, newError("FountainEncoder.EmitRepairTo", StatusInvalidSize, "destination buffer too small")
	}

	st.written = 0
	status := C.serval_fountain_encoder_emit_repair(
		st.ptr, C.uint32_t(repairIdx), bytePtr(dst), C.size_t(len(dst)), &st.written)
	runtime.KeepAlive(dst)
	if status != C.SERVAL_STATUS_OK {
		return 0, statusToError("FountainEncoder.EmitRepairTo", status)
	}
	n, ok := sizeToInt(st.written)
	if !ok {
		return 0, newError("FountainEncoder.EmitRepairTo", StatusInvalidSize, "written size overflow")
	}
	return n, nil
}

// EmitRepair emits a single repair packet at 0-based repairIdx into a freshly
// allocated slice of exact wire length (S for Tier 1; align_up(S, 4) for Tier 2/3).
func (e *FountainEncoder) EmitRepair(repairIdx uint32) ([]byte, error) {
	if e == nil || e.state == nil {
		return nil, closedError("FountainEncoder.EmitRepair")
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return nil, closedError("FountainEncoder.EmitRepair")
	}
	if st.activeIndexes > 0 {
		return nil, borrowedByIndexError("FountainEncoder.EmitRepair")
	}
	if C.serval_fountain_encoder_finalized(st.ptr) == 0 {
		return nil, newError("FountainEncoder.EmitRepair", StatusInvalidArgument, "encoder not finalized")
	}
	k := C.serval_fountain_encoder_source_count(st.ptr)
	s := C.serval_fountain_encoder_packet_bytes(st.ptr)
	wireC := C.serval_fountain_repair_wire_bytes_for_index(s, k, C.uint32_t(repairIdx))
	if wireC == 0 {
		return nil, newError("FountainEncoder.EmitRepair", StatusCapacityExceeded, "repairIdx out of range")
	}
	wireInt, ok := sizeToInt(wireC)
	if !ok {
		return nil, newError("FountainEncoder.EmitRepair", StatusInvalidSize, "wire length overflow")
	}
	if err := preflightAlloc("FountainEncoder.EmitRepair", allocPart{wireInt, 1}); err != nil {
		return nil, err
	}
	buf := make([]byte, wireInt)
	st.written = 0
	status := C.serval_fountain_encoder_emit_repair(
		st.ptr, C.uint32_t(repairIdx), bytePtr(buf), C.size_t(len(buf)), &st.written)
	runtime.KeepAlive(buf)
	if status != C.SERVAL_STATUS_OK {
		return nil, statusToError("FountainEncoder.EmitRepair", status)
	}
	n, ok := sizeToInt(st.written)
	if !ok || n > len(buf) {
		return nil, newError("FountainEncoder.EmitRepair", StatusInternalError, "invalid written byte count")
	}
	return buf[:n:n], nil
}

// EmitRepairBatchTo emits count consecutive repairs starting at startRepairIdx
// directly into contiguous caller buffer dst spaced by rowStride bytes
// (rowStride == 0 defaults to FountainMaxRepairWireBytes(PacketBytes)) with no
// Go-side payload copy. If writtenLens is non-nil, its length must equal count
// and it receives the exact wire length of each emitted packet (using a
// reusable mutex-protected [64]C.size_t buffer inside the encoder state for
// count <= 64, and a reusable handle-owned []C.size_t table above 64; both are
// 0 Go heap allocations in steady state).
func (e *FountainEncoder) EmitRepairBatchTo(
	startRepairIdx, count uint32,
	dst []byte,
	rowStride int,
	writtenLens []int,
) error {
	if e == nil || e.state == nil {
		return closedError("FountainEncoder.EmitRepairBatchTo")
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("FountainEncoder.EmitRepairBatchTo")
	}
	if st.activeIndexes > 0 {
		return borrowedByIndexError("FountainEncoder.EmitRepairBatchTo")
	}
	strideC, okStride := intToSize(rowStride)
	if !okStride {
		return newError("FountainEncoder.EmitRepairBatchTo", StatusInvalidSize, "negative rowStride")
	}
	countInt, okCount := uint32ToInt(count)
	if !okCount {
		return newError("FountainEncoder.EmitRepairBatchTo", StatusInvalidSize, "count exceeds platform int")
	}
	if writtenLens != nil && len(writtenLens) != countInt {
		return newError("FountainEncoder.EmitRepairBatchTo", StatusInvalidSize, "writtenLens length must equal count")
	}
	if count == 0 {
		return statusToError("FountainEncoder.EmitRepairBatchTo",
			C.serval_fountain_encoder_emit_repair_batch_contiguous(
				st.ptr, C.uint32_t(startRepairIdx), 0, nil, 0, strideC, nil))
	}
	if C.serval_fountain_encoder_finalized(st.ptr) == 0 {
		return newError("FountainEncoder.EmitRepairBatchTo", StatusInvalidArgument, "encoder not finalized")
	}

	k := C.serval_fountain_encoder_source_count(st.ptr)
	maxRep := uint32(C.serval_fountain_max_repair_count(k))
	if startRepairIdx >= maxRep || count > maxRep-startRepairIdx {
		return newError("FountainEncoder.EmitRepairBatchTo", StatusCapacityExceeded, "repair range exceeds 2^32 horizon")
	}
	s := C.serval_fountain_encoder_packet_bytes(st.ptr)
	maxWireInt, okMaxWire := sizeToInt(C.serval_fountain_max_repair_wire_bytes(s))
	if !okMaxWire || maxWireInt == 0 {
		return newError("FountainEncoder.EmitRepairBatchTo", StatusInvalidSize, "invalid repair wire size")
	}
	effStride := rowStride
	if effStride == 0 {
		effStride = maxWireInt
	}
	// Wire lengths are non-decreasing in repair index (Tier 1 S -> Tier 2/3 align_up(S,4)),
	// so the last packet in [start, start+count) determines both max wire length and last extent.
	lastIdx := startRepairIdx + (count - 1)
	lastWireInt, okLast := sizeToInt(C.serval_fountain_repair_wire_bytes_for_index(s, k, C.uint32_t(lastIdx)))
	if !okLast || lastWireInt == 0 || effStride < lastWireInt {
		return newError("FountainEncoder.EmitRepairBatchTo", StatusInvalidSize, "rowStride shorter than emitted repair wire length")
	}
	needBytes, okExt := checkedExtent(countInt, effStride, lastWireInt)
	if !okExt || len(dst) < needBytes {
		return newError("FountainEncoder.EmitRepairBatchTo", StatusInvalidSize, "destination buffer too small")
	}
	if len(writtenLens) > 0 {
		wlPtr, wlLen := intsRange(writtenLens)
		dstPtr, dstLen := bytesRange(dst)
		if byteRangesOverlap(wlPtr, wlLen, dstPtr, dstLen) {
			return newError("FountainEncoder.EmitRepairBatchTo", StatusInvalidArgument, "writtenLens overlaps dst")
		}
	}

	var cWritten []C.size_t
	if writtenLens != nil {
		if countInt <= len(st.batchLens) {
			cWritten = st.batchLens[:countInt]
		} else {
			if err := preflightAlloc("FountainEncoder.EmitRepairBatchTo",
				allocPart{countInt, unsafe.Sizeof(C.size_t(0))}); err != nil {
				return err
			}
			cWritten = reuseSizes(&st.lens, countInt)
		}
	}

	status := C.serval_fountain_encoder_emit_repair_batch_contiguous(
		st.ptr,
		C.uint32_t(startRepairIdx),
		C.uint32_t(count),
		bytePtr(dst),
		C.size_t(len(dst)),
		strideC,
		sizePtr(cWritten),
	)
	runtime.KeepAlive(dst)
	runtime.KeepAlive(cWritten)
	if status != C.SERVAL_STATUS_OK {
		return statusToError("FountainEncoder.EmitRepairBatchTo", status)
	}
	if writtenLens != nil {
		for i, w := range cWritten {
			n, ok := sizeToInt(w)
			if !ok {
				return newError("FountainEncoder.EmitRepairBatchTo", StatusInternalError, "written length overflow")
			}
			writtenLens[i] = n
		}
	}
	return nil
}

// EmitRepairBatch emits count consecutive repairs starting at startRepairIdx.
// Each returned slice has exact wire length (S for Tier 1; align_up(S, 4) for
// Tier 2/3) and clamped capacity (cap == len) so append() on one packet cannot
// overwrite neighboring packets in the shared backing slab.
func (e *FountainEncoder) EmitRepairBatch(startRepairIdx, count uint32) ([][]byte, error) {
	if e == nil || e.state == nil {
		return nil, closedError("FountainEncoder.EmitRepairBatch")
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return nil, closedError("FountainEncoder.EmitRepairBatch")
	}
	if st.activeIndexes > 0 {
		return nil, borrowedByIndexError("FountainEncoder.EmitRepairBatch")
	}
	if count == 0 {
		status := C.serval_fountain_encoder_emit_repair_batch_contiguous(
			st.ptr, C.uint32_t(startRepairIdx), 0, nil, 0, 0, nil)
		return nil, statusToError("FountainEncoder.EmitRepairBatch", status)
	}
	if C.serval_fountain_encoder_finalized(st.ptr) == 0 {
		return nil, newError("FountainEncoder.EmitRepairBatch", StatusInvalidArgument, "encoder not finalized")
	}

	k := C.serval_fountain_encoder_source_count(st.ptr)
	maxRep := uint32(C.serval_fountain_max_repair_count(k))
	if startRepairIdx >= maxRep || count > maxRep-startRepairIdx {
		return nil, newError("FountainEncoder.EmitRepairBatch", StatusCapacityExceeded, "repair range exceeds 2^32 horizon")
	}
	countInt, okCount := uint32ToInt(count)
	s := C.serval_fountain_encoder_packet_bytes(st.ptr)
	strideInt, okStride := sizeToInt(C.serval_fountain_max_repair_wire_bytes(s))
	if !okCount || !okStride || strideInt == 0 {
		return nil, newError("FountainEncoder.EmitRepairBatch", StatusInvalidSize, "batch allocation size overflow")
	}
	if err := preflightAlloc("FountainEncoder.EmitRepairBatch",
		allocPart{countInt, uintptr(strideInt)},
		allocPart{countInt, unsafe.Sizeof(C.size_t(0))},
		allocPart{countInt, unsafe.Sizeof([]byte(nil))},
	); err != nil {
		return nil, err
	}

	flat := make([]byte, countInt*strideInt)
	cWritten := reuseSizes(&st.lens, countInt)
	status := C.serval_fountain_encoder_emit_repair_batch_contiguous(
		st.ptr,
		C.uint32_t(startRepairIdx),
		C.uint32_t(count),
		bytePtr(flat),
		C.size_t(len(flat)),
		C.size_t(strideInt),
		sizePtr(cWritten),
	)
	runtime.KeepAlive(flat)
	runtime.KeepAlive(cWritten)
	if status != C.SERVAL_STATUS_OK {
		return nil, statusToError("FountainEncoder.EmitRepairBatch", status)
	}

	return sliceSlabWithLens("FountainEncoder.EmitRepairBatch", flat, strideInt, cWritten)
}

// EmitRepairSetTo emits an arbitrary (possibly unsorted, sparse, cross-tier, or
// duplicate-containing) set of repair indices directly into contiguous caller
// buffer dst spaced by rowStride bytes (0 -> max repair wire bytes) with no
// Go-side payload copy. If writtenLens is non-nil, its length must equal
// len(repairIndices) (using a reusable mutex-protected [64]C.size_t buffer
// inside the encoder state for <= 64 entries, and a reusable handle-owned
// []C.size_t table above 64; both are 0 Go heap allocations in steady state).
func (e *FountainEncoder) EmitRepairSetTo(
	repairIndices []uint32,
	dst []byte,
	rowStride int,
	writtenLens []int,
) error {
	if e == nil || e.state == nil {
		return closedError("FountainEncoder.EmitRepairSetTo")
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("FountainEncoder.EmitRepairSetTo")
	}
	if st.activeIndexes > 0 {
		return borrowedByIndexError("FountainEncoder.EmitRepairSetTo")
	}
	strideC, okStride := intToSize(rowStride)
	if !okStride {
		return newError("FountainEncoder.EmitRepairSetTo", StatusInvalidSize, "negative rowStride")
	}
	countC, okCount := intToUint32(len(repairIndices))
	if !okCount {
		return newError("FountainEncoder.EmitRepairSetTo", StatusInvalidSize, "repairIndices length exceeds uint32")
	}
	if writtenLens != nil && len(writtenLens) != len(repairIndices) {
		return newError("FountainEncoder.EmitRepairSetTo", StatusInvalidSize, "writtenLens length must equal len(repairIndices)")
	}
	if len(repairIndices) == 0 {
		return statusToError("FountainEncoder.EmitRepairSetTo",
			C.serval_fountain_encoder_emit_repair_set_contiguous(
				st.ptr, nil, 0, nil, 0, strideC, nil))
	}
	if C.serval_fountain_encoder_finalized(st.ptr) == 0 {
		return newError("FountainEncoder.EmitRepairSetTo", StatusInvalidArgument, "encoder not finalized")
	}

	k := C.serval_fountain_encoder_source_count(st.ptr)
	maxRep := uint32(C.serval_fountain_max_repair_count(k))
	s := C.serval_fountain_encoder_packet_bytes(st.ptr)
	maxWireInt, okMaxWire := sizeToInt(C.serval_fountain_max_repair_wire_bytes(s))
	if !okMaxWire || maxWireInt == 0 {
		return newError("FountainEncoder.EmitRepairSetTo", StatusInvalidSize, "invalid repair wire size")
	}
	effStride := rowStride
	if effStride == 0 {
		effStride = maxWireInt
	}
	lastWireInt := 0
	for _, rIdx := range repairIndices {
		if rIdx >= maxRep {
			return newError("FountainEncoder.EmitRepairSetTo", StatusCapacityExceeded, "repairIdx exceeds 2^32 horizon")
		}
		w, okW := sizeToInt(C.serval_fountain_repair_wire_bytes_for_index(s, k, C.uint32_t(rIdx)))
		if !okW || w == 0 || effStride < w {
			return newError("FountainEncoder.EmitRepairSetTo", StatusInvalidSize, "rowStride shorter than emitted repair wire length")
		}
		lastWireInt = w
	}
	needBytes, okExt := checkedExtent(len(repairIndices), effStride, lastWireInt)
	if !okExt || len(dst) < needBytes {
		return newError("FountainEncoder.EmitRepairSetTo", StatusInvalidSize, "destination buffer too small")
	}
	if len(writtenLens) > 0 {
		wlPtr, wlLen := intsRange(writtenLens)
		dstPtr, dstLen := bytesRange(dst)
		idxPtr, idxLen := uint32sRange(repairIndices)
		if byteRangesOverlap(wlPtr, wlLen, dstPtr, dstLen) || byteRangesOverlap(wlPtr, wlLen, idxPtr, idxLen) {
			return newError("FountainEncoder.EmitRepairSetTo", StatusInvalidArgument, "writtenLens overlaps dst or repairIndices")
		}
	}

	var cWritten []C.size_t
	if writtenLens != nil {
		if len(repairIndices) <= len(st.batchLens) {
			cWritten = st.batchLens[:len(repairIndices)]
		} else {
			if err := preflightAlloc("FountainEncoder.EmitRepairSetTo",
				allocPart{len(repairIndices), unsafe.Sizeof(C.size_t(0))}); err != nil {
				return err
			}
			cWritten = reuseSizes(&st.lens, len(repairIndices))
		}
	}

	status := C.serval_fountain_encoder_emit_repair_set_contiguous(
		st.ptr,
		uint32Ptr(repairIndices),
		countC,
		bytePtr(dst),
		C.size_t(len(dst)),
		strideC,
		sizePtr(cWritten),
	)
	runtime.KeepAlive(repairIndices)
	runtime.KeepAlive(dst)
	runtime.KeepAlive(cWritten)
	if status != C.SERVAL_STATUS_OK {
		return statusToError("FountainEncoder.EmitRepairSetTo", status)
	}
	if writtenLens != nil {
		for i, w := range cWritten {
			n, ok := sizeToInt(w)
			if !ok {
				return newError("FountainEncoder.EmitRepairSetTo", StatusInternalError, "written length overflow")
			}
			writtenLens[i] = n
		}
	}
	return nil
}

// EmitRepairSet emits repairs at arbitrary 0-based repairIndices (unsorted,
// sparse, cross-tier, or duplicate indices allowed) preserving caller order.
// Returned slices have exact wire length and clamped capacity (cap == len).
func (e *FountainEncoder) EmitRepairSet(repairIndices []uint32) ([][]byte, error) {
	if e == nil || e.state == nil {
		return nil, closedError("FountainEncoder.EmitRepairSet")
	}
	st := e.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return nil, closedError("FountainEncoder.EmitRepairSet")
	}
	if st.activeIndexes > 0 {
		return nil, borrowedByIndexError("FountainEncoder.EmitRepairSet")
	}
	countC, okCount := intToUint32(len(repairIndices))
	if !okCount {
		return nil, newError("FountainEncoder.EmitRepairSet", StatusInvalidSize, "repairIndices length exceeds uint32")
	}
	if len(repairIndices) == 0 {
		status := C.serval_fountain_encoder_emit_repair_set_contiguous(
			st.ptr, nil, 0, nil, 0, 0, nil)
		return nil, statusToError("FountainEncoder.EmitRepairSet", status)
	}
	if C.serval_fountain_encoder_finalized(st.ptr) == 0 {
		return nil, newError("FountainEncoder.EmitRepairSet", StatusInvalidArgument, "encoder not finalized")
	}

	k := C.serval_fountain_encoder_source_count(st.ptr)
	maxRep := uint32(C.serval_fountain_max_repair_count(k))
	for _, rIdx := range repairIndices {
		if rIdx >= maxRep {
			return nil, newError("FountainEncoder.EmitRepairSet", StatusCapacityExceeded, "repairIdx exceeds 2^32 horizon")
		}
	}
	s := C.serval_fountain_encoder_packet_bytes(st.ptr)
	strideInt, okStride := sizeToInt(C.serval_fountain_max_repair_wire_bytes(s))
	if !okStride || strideInt == 0 {
		return nil, newError("FountainEncoder.EmitRepairSet", StatusInvalidSize, "repair set allocation size overflow")
	}
	if err := preflightAlloc("FountainEncoder.EmitRepairSet",
		allocPart{len(repairIndices), uintptr(strideInt)},
		allocPart{len(repairIndices), unsafe.Sizeof(C.size_t(0))},
		allocPart{len(repairIndices), unsafe.Sizeof([]byte(nil))},
	); err != nil {
		return nil, err
	}

	flat := make([]byte, len(repairIndices)*strideInt)
	cWritten := reuseSizes(&st.lens, len(repairIndices))
	status := C.serval_fountain_encoder_emit_repair_set_contiguous(
		st.ptr,
		uint32Ptr(repairIndices),
		countC,
		bytePtr(flat),
		C.size_t(len(flat)),
		C.size_t(strideInt),
		sizePtr(cWritten),
	)
	runtime.KeepAlive(repairIndices)
	runtime.KeepAlive(flat)
	runtime.KeepAlive(cWritten)
	if status != C.SERVAL_STATUS_OK {
		return nil, statusToError("FountainEncoder.EmitRepairSet", status)
	}

	return sliceSlabWithLens("FountainEncoder.EmitRepairSet", flat, strideInt, cWritten)
}

// EmitRepairConstTo emits a single repair at repairIdx into dst using the
// concurrent read-locked const C path (safe to call concurrently from multiple
// goroutines on the same finalized encoder with disjoint dst and scratch).
//
// Pass empty scratch (nil or len(scratch) == 0, e.g., make([]byte, 0)) for
// call-scoped native scratch allocation, or pass a goroutine-local buffer sized
// via FountainEncoderConstEmitScratchBytes for zero C heap allocations. Does
// not mutate encoder caches or EmittedRepairs().
func (e *FountainEncoder) EmitRepairConstTo(repairIdx uint32, dst []byte, scratch []byte) (int, error) {
	if e == nil || e.state == nil {
		return 0, closedError("FountainEncoder.EmitRepairConstTo")
	}
	st := e.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0, closedError("FountainEncoder.EmitRepairConstTo")
	}
	if C.serval_fountain_encoder_finalized(st.ptr) == 0 {
		return 0, newError("FountainEncoder.EmitRepairConstTo", StatusInvalidArgument, "encoder not finalized")
	}
	k := C.serval_fountain_encoder_source_count(st.ptr)
	s := C.serval_fountain_encoder_packet_bytes(st.ptr)
	wireC := C.serval_fountain_repair_wire_bytes_for_index(s, k, C.uint32_t(repairIdx))
	if wireC == 0 {
		return 0, newError("FountainEncoder.EmitRepairConstTo", StatusCapacityExceeded, "repairIdx out of range")
	}
	wireInt, ok := sizeToInt(wireC)
	if !ok || len(dst) < wireInt {
		return 0, newError("FountainEncoder.EmitRepairConstTo", StatusInvalidSize, "destination buffer too small")
	}
	status := C.serval_fountain_encoder_emit_repair_const(
		st.ptr,
		C.uint32_t(repairIdx),
		bytePtr(dst),
		C.size_t(len(dst)),
		nil,
		scratchVoidPtr(scratch),
		C.size_t(len(scratch)),
	)
	runtime.KeepAlive(dst)
	runtime.KeepAlive(scratch)
	if status != C.SERVAL_STATUS_OK {
		return 0, statusToError("FountainEncoder.EmitRepairConstTo", status)
	}
	return wireInt, nil
}

// EmitRepairConst emits a single repair at repairIdx into a freshly allocated
// slice using the concurrent const C path (safe across goroutines on the same
// finalized encoder with disjoint scratch).
func (e *FountainEncoder) EmitRepairConst(repairIdx uint32, scratch []byte) ([]byte, error) {
	if e == nil || e.state == nil {
		return nil, closedError("FountainEncoder.EmitRepairConst")
	}
	st := e.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return nil, closedError("FountainEncoder.EmitRepairConst")
	}
	if C.serval_fountain_encoder_finalized(st.ptr) == 0 {
		return nil, newError("FountainEncoder.EmitRepairConst", StatusInvalidArgument, "encoder not finalized")
	}
	k := C.serval_fountain_encoder_source_count(st.ptr)
	s := C.serval_fountain_encoder_packet_bytes(st.ptr)
	wireC := C.serval_fountain_repair_wire_bytes_for_index(s, k, C.uint32_t(repairIdx))
	if wireC == 0 {
		return nil, newError("FountainEncoder.EmitRepairConst", StatusCapacityExceeded, "repairIdx out of range")
	}
	wireInt, ok := sizeToInt(wireC)
	if !ok {
		return nil, newError("FountainEncoder.EmitRepairConst", StatusInvalidSize, "wire length overflow")
	}
	if err := preflightAlloc("FountainEncoder.EmitRepairConst", allocPart{wireInt, 1}); err != nil {
		return nil, err
	}
	buf := make([]byte, wireInt)
	status := C.serval_fountain_encoder_emit_repair_const(
		st.ptr,
		C.uint32_t(repairIdx),
		bytePtr(buf),
		C.size_t(len(buf)),
		nil,
		scratchVoidPtr(scratch),
		C.size_t(len(scratch)),
	)
	runtime.KeepAlive(buf)
	runtime.KeepAlive(scratch)
	if status != C.SERVAL_STATUS_OK {
		return nil, statusToError("FountainEncoder.EmitRepairConst", status)
	}
	return buf[:wireInt:wireInt], nil
}

// EmitRepairBatchConstTo concurrently emits count consecutive repairs into dst
// spaced by rowStride (0 -> max repair wire bytes) on a finalized encoder
// without mutating encoder state. Pass pool == nil for 1T execution or a shared
// *ThreadPool; pass scratch == nil for internal scratch or a per-call buffer
// sized via FountainEncoderConstEmitBatchScratchBytes.
func (e *FountainEncoder) EmitRepairBatchConstTo(
	startRepairIdx, count uint32,
	dst []byte,
	rowStride int,
	writtenLens []int,
	pool *ThreadPool,
	scratch []byte,
) error {
	const op = "FountainEncoder.EmitRepairBatchConstTo"
	if e == nil || e.state == nil {
		return closedError(op)
	}
	st := e.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError(op)
	}
	poolSt, poolPtr, err := acquirePool(pool, op)
	if err != nil {
		return err
	}
	defer releasePool(poolSt)

	strideC, okStride := intToSize(rowStride)
	if !okStride {
		return newError(op, StatusInvalidSize, "negative rowStride")
	}
	countInt, okCount := uint32ToInt(count)
	if !okCount {
		return newError(op, StatusInvalidSize, "count exceeds platform int")
	}
	if writtenLens != nil && len(writtenLens) != countInt {
		return newError(op, StatusInvalidSize, "writtenLens length must equal count")
	}
	if count == 0 {
		status := C.serval_fountain_encoder_emit_repair_batch_contiguous_const(
			st.ptr, C.uint32_t(startRepairIdx), 0, nil, 0, strideC, nil,
			poolPtr, scratchVoidPtr(scratch), C.size_t(len(scratch)))
		runtime.KeepAlive(scratch)
		return statusToError(op, status)
	}
	if C.serval_fountain_encoder_finalized(st.ptr) == 0 {
		return newError(op, StatusInvalidArgument, "encoder not finalized")
	}
	k := C.serval_fountain_encoder_source_count(st.ptr)
	maxRep := uint32(C.serval_fountain_max_repair_count(k))
	if startRepairIdx >= maxRep || count > maxRep-startRepairIdx {
		return newError(op, StatusCapacityExceeded, "repair range exceeds 2^32 horizon")
	}
	s := C.serval_fountain_encoder_packet_bytes(st.ptr)
	maxWireInt, okMaxWire := sizeToInt(C.serval_fountain_max_repair_wire_bytes(s))
	if !okMaxWire || maxWireInt == 0 {
		return newError(op, StatusInvalidSize, "invalid repair wire size")
	}
	effStride := rowStride
	if effStride == 0 {
		effStride = maxWireInt
	}
	lastWireInt, okLast := sizeToInt(C.serval_fountain_repair_wire_bytes_for_index(s, k, C.uint32_t(startRepairIdx+(count-1))))
	if !okLast || lastWireInt == 0 || effStride < lastWireInt {
		return newError(op, StatusInvalidSize, "rowStride shorter than emitted repair wire length")
	}
	needBytes, okExt := checkedExtent(countInt, effStride, lastWireInt)
	if !okExt || len(dst) < needBytes {
		return newError(op, StatusInvalidSize, "destination buffer too small")
	}

	var cWritten []C.size_t
	if writtenLens != nil {
		wlPtr, wlLen := intsRange(writtenLens)
		dstPtr, dstLen := bytesRange(dst)
		scPtr, scLen := bytesRange(scratch)
		if byteRangesOverlap(wlPtr, wlLen, dstPtr, dstLen) || byteRangesOverlap(wlPtr, wlLen, scPtr, scLen) {
			return newError(op, StatusInvalidArgument, "writtenLens overlaps dst or scratch")
		}
		if err := preflightAlloc(op, allocPart{countInt, unsafe.Sizeof(C.size_t(0))}); err != nil {
			return err
		}
		cWritten = make([]C.size_t, countInt)
	}
	status := C.serval_fountain_encoder_emit_repair_batch_contiguous_const(
		st.ptr,
		C.uint32_t(startRepairIdx),
		C.uint32_t(count),
		bytePtr(dst),
		C.size_t(len(dst)),
		strideC,
		sizePtr(cWritten),
		poolPtr,
		scratchVoidPtr(scratch),
		C.size_t(len(scratch)),
	)
	runtime.KeepAlive(dst)
	runtime.KeepAlive(cWritten)
	runtime.KeepAlive(scratch)
	if status != C.SERVAL_STATUS_OK {
		return statusToError(op, status)
	}
	if writtenLens != nil {
		for i, w := range cWritten {
			n, ok := sizeToInt(w)
			if !ok {
				return newError(op, StatusInternalError, "written length overflow")
			}
			writtenLens[i] = n
		}
	}
	return nil
}

// EmitRepairBatchConst concurrently emits count consecutive repairs into a
// freshly allocated capacity-clamped slab without mutating encoder state.
func (e *FountainEncoder) EmitRepairBatchConst(startRepairIdx, count uint32, pool *ThreadPool, scratch []byte) ([][]byte, error) {
	const op = "FountainEncoder.EmitRepairBatchConst"
	if e == nil || e.state == nil {
		return nil, closedError(op)
	}
	st := e.state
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

	if count == 0 {
		status := C.serval_fountain_encoder_emit_repair_batch_contiguous_const(
			st.ptr, C.uint32_t(startRepairIdx), 0, nil, 0, 0, nil,
			poolPtr, scratchVoidPtr(scratch), C.size_t(len(scratch)))
		runtime.KeepAlive(scratch)
		return nil, statusToError(op, status)
	}
	if C.serval_fountain_encoder_finalized(st.ptr) == 0 {
		return nil, newError(op, StatusInvalidArgument, "encoder not finalized")
	}
	k := C.serval_fountain_encoder_source_count(st.ptr)
	maxRep := uint32(C.serval_fountain_max_repair_count(k))
	if startRepairIdx >= maxRep || count > maxRep-startRepairIdx {
		return nil, newError(op, StatusCapacityExceeded, "repair range exceeds 2^32 horizon")
	}
	countInt, okCount := uint32ToInt(count)
	s := C.serval_fountain_encoder_packet_bytes(st.ptr)
	strideInt, okStride := sizeToInt(C.serval_fountain_max_repair_wire_bytes(s))
	if !okCount || !okStride || strideInt == 0 {
		return nil, newError(op, StatusInvalidSize, "batch allocation size overflow")
	}
	if err := preflightAlloc(op,
		allocPart{countInt, uintptr(strideInt)},
		allocPart{countInt, unsafe.Sizeof(C.size_t(0))},
		allocPart{countInt, unsafe.Sizeof([]byte(nil))},
	); err != nil {
		return nil, err
	}
	flat := make([]byte, countInt*strideInt)
	cWritten := make([]C.size_t, countInt)
	status := C.serval_fountain_encoder_emit_repair_batch_contiguous_const(
		st.ptr,
		C.uint32_t(startRepairIdx),
		C.uint32_t(count),
		bytePtr(flat),
		C.size_t(len(flat)),
		C.size_t(strideInt),
		sizePtr(cWritten),
		poolPtr,
		scratchVoidPtr(scratch),
		C.size_t(len(scratch)),
	)
	runtime.KeepAlive(flat)
	runtime.KeepAlive(cWritten)
	runtime.KeepAlive(scratch)
	if status != C.SERVAL_STATUS_OK {
		return nil, statusToError(op, status)
	}
	return sliceSlabWithLens(op, flat, strideInt, cWritten)
}

// EmitRepairSetConstTo concurrently emits an arbitrary set of repair indices
// into dst spaced by rowStride (0 -> max repair wire bytes) on a finalized
// encoder without mutating encoder state.
func (e *FountainEncoder) EmitRepairSetConstTo(
	repairIndices []uint32,
	dst []byte,
	rowStride int,
	writtenLens []int,
	pool *ThreadPool,
	scratch []byte,
) error {
	const op = "FountainEncoder.EmitRepairSetConstTo"
	if e == nil || e.state == nil {
		return closedError(op)
	}
	st := e.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError(op)
	}
	poolSt, poolPtr, err := acquirePool(pool, op)
	if err != nil {
		return err
	}
	defer releasePool(poolSt)

	strideC, okStride := intToSize(rowStride)
	if !okStride {
		return newError(op, StatusInvalidSize, "negative rowStride")
	}
	countC, okCount := intToUint32(len(repairIndices))
	if !okCount {
		return newError(op, StatusInvalidSize, "repairIndices length exceeds uint32")
	}
	if writtenLens != nil && len(writtenLens) != len(repairIndices) {
		return newError(op, StatusInvalidSize, "writtenLens length must equal len(repairIndices)")
	}
	if len(repairIndices) == 0 {
		status := C.serval_fountain_encoder_emit_repair_set_contiguous_const(
			st.ptr, nil, 0, nil, 0, strideC, nil,
			poolPtr, scratchVoidPtr(scratch), C.size_t(len(scratch)))
		runtime.KeepAlive(scratch)
		return statusToError(op, status)
	}
	if C.serval_fountain_encoder_finalized(st.ptr) == 0 {
		return newError(op, StatusInvalidArgument, "encoder not finalized")
	}
	k := C.serval_fountain_encoder_source_count(st.ptr)
	maxRep := uint32(C.serval_fountain_max_repair_count(k))
	s := C.serval_fountain_encoder_packet_bytes(st.ptr)
	maxWireInt, okMaxWire := sizeToInt(C.serval_fountain_max_repair_wire_bytes(s))
	if !okMaxWire || maxWireInt == 0 {
		return newError(op, StatusInvalidSize, "invalid repair wire size")
	}
	effStride := rowStride
	if effStride == 0 {
		effStride = maxWireInt
	}
	lastWireInt := 0
	for _, rIdx := range repairIndices {
		if rIdx >= maxRep {
			return newError(op, StatusCapacityExceeded, "repairIdx exceeds 2^32 horizon")
		}
		w, okW := sizeToInt(C.serval_fountain_repair_wire_bytes_for_index(s, k, C.uint32_t(rIdx)))
		if !okW || w == 0 || effStride < w {
			return newError(op, StatusInvalidSize, "rowStride shorter than emitted repair wire length")
		}
		lastWireInt = w
	}
	needBytes, okExt := checkedExtent(len(repairIndices), effStride, lastWireInt)
	if !okExt || len(dst) < needBytes {
		return newError(op, StatusInvalidSize, "destination buffer too small")
	}

	var cWritten []C.size_t
	if writtenLens != nil {
		wlPtr, wlLen := intsRange(writtenLens)
		dstPtr, dstLen := bytesRange(dst)
		scPtr, scLen := bytesRange(scratch)
		idxPtr, idxLen := uint32sRange(repairIndices)
		if byteRangesOverlap(wlPtr, wlLen, dstPtr, dstLen) ||
			byteRangesOverlap(wlPtr, wlLen, scPtr, scLen) ||
			byteRangesOverlap(wlPtr, wlLen, idxPtr, idxLen) {
			return newError(op, StatusInvalidArgument, "writtenLens overlaps dst, scratch, or repairIndices")
		}
		if err := preflightAlloc(op, allocPart{len(repairIndices), unsafe.Sizeof(C.size_t(0))}); err != nil {
			return err
		}
		cWritten = make([]C.size_t, len(repairIndices))
	}
	status := C.serval_fountain_encoder_emit_repair_set_contiguous_const(
		st.ptr,
		uint32Ptr(repairIndices),
		countC,
		bytePtr(dst),
		C.size_t(len(dst)),
		strideC,
		sizePtr(cWritten),
		poolPtr,
		scratchVoidPtr(scratch),
		C.size_t(len(scratch)),
	)
	runtime.KeepAlive(repairIndices)
	runtime.KeepAlive(dst)
	runtime.KeepAlive(cWritten)
	runtime.KeepAlive(scratch)
	if status != C.SERVAL_STATUS_OK {
		return statusToError(op, status)
	}
	if writtenLens != nil {
		for i, w := range cWritten {
			n, ok := sizeToInt(w)
			if !ok {
				return newError(op, StatusInternalError, "written length overflow")
			}
			writtenLens[i] = n
		}
	}
	return nil
}

// EmitRepairSetConst concurrently emits repairs at arbitrary repairIndices into
// freshly allocated capacity-clamped slices without mutating encoder state.
func (e *FountainEncoder) EmitRepairSetConst(repairIndices []uint32, pool *ThreadPool, scratch []byte) ([][]byte, error) {
	const op = "FountainEncoder.EmitRepairSetConst"
	if e == nil || e.state == nil {
		return nil, closedError(op)
	}
	st := e.state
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

	countC, okCount := intToUint32(len(repairIndices))
	if !okCount {
		return nil, newError(op, StatusInvalidSize, "repairIndices length exceeds uint32")
	}
	if len(repairIndices) == 0 {
		status := C.serval_fountain_encoder_emit_repair_set_contiguous_const(
			st.ptr, nil, 0, nil, 0, 0, nil,
			poolPtr, scratchVoidPtr(scratch), C.size_t(len(scratch)))
		runtime.KeepAlive(scratch)
		return nil, statusToError(op, status)
	}
	if C.serval_fountain_encoder_finalized(st.ptr) == 0 {
		return nil, newError(op, StatusInvalidArgument, "encoder not finalized")
	}
	k := C.serval_fountain_encoder_source_count(st.ptr)
	maxRep := uint32(C.serval_fountain_max_repair_count(k))
	for _, rIdx := range repairIndices {
		if rIdx >= maxRep {
			return nil, newError(op, StatusCapacityExceeded, "repairIdx exceeds 2^32 horizon")
		}
	}
	s := C.serval_fountain_encoder_packet_bytes(st.ptr)
	strideInt, okStride := sizeToInt(C.serval_fountain_max_repair_wire_bytes(s))
	if !okStride || strideInt == 0 {
		return nil, newError(op, StatusInvalidSize, "repair set allocation size overflow")
	}
	if err := preflightAlloc(op,
		allocPart{len(repairIndices), uintptr(strideInt)},
		allocPart{len(repairIndices), unsafe.Sizeof(C.size_t(0))},
		allocPart{len(repairIndices), unsafe.Sizeof([]byte(nil))},
	); err != nil {
		return nil, err
	}
	flat := make([]byte, len(repairIndices)*strideInt)
	cWritten := make([]C.size_t, len(repairIndices))
	status := C.serval_fountain_encoder_emit_repair_set_contiguous_const(
		st.ptr,
		uint32Ptr(repairIndices),
		countC,
		bytePtr(flat),
		C.size_t(len(flat)),
		C.size_t(strideInt),
		sizePtr(cWritten),
		poolPtr,
		scratchVoidPtr(scratch),
		C.size_t(len(scratch)),
	)
	runtime.KeepAlive(repairIndices)
	runtime.KeepAlive(flat)
	runtime.KeepAlive(cWritten)
	runtime.KeepAlive(scratch)
	if status != C.SERVAL_STATUS_OK {
		return nil, statusToError(op, status)
	}
	return sliceSlabWithLens(op, flat, strideInt, cWritten)
}

func sliceSlabWithLens(op string, flat []byte, stride int, cWritten []C.size_t) ([][]byte, error) {
	res := make([][]byte, len(cWritten))
	for i, w := range cWritten {
		n, ok := sizeToInt(w)
		if !ok || n > stride {
			return nil, newError(op, StatusInternalError, "invalid written packet length")
		}
		off := i * stride
		if off+n > len(flat) {
			return nil, newError(op, StatusInternalError, "packet slice exceeds slab bounds")
		}
		res[i] = flat[off : off+n : off+n]
	}
	return res, nil
}

// Finalized reports whether all K source packets have been encoded.
func (e *FountainEncoder) Finalized() bool {
	if e == nil || e.state == nil {
		return false
	}
	st := e.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return false
	}
	return C.serval_fountain_encoder_finalized(st.ptr) != 0
}

// SourceCount returns the configured block size K (0 if closed).
func (e *FountainEncoder) SourceCount() uint32 {
	if e == nil || e.state == nil {
		return 0
	}
	st := e.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint32(C.serval_fountain_encoder_source_count(st.ptr))
}

// DomainSize returns the dyadic FFT domain size T = next_pow2(K) (0 if closed).
func (e *FountainEncoder) DomainSize() uint32 {
	if e == nil || e.state == nil {
		return 0
	}
	st := e.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint32(C.serval_fountain_encoder_domain_size(st.ptr))
}

// PacketBytes returns the configured source packet size S in bytes (0 if closed).
func (e *FountainEncoder) PacketBytes() int {
	if e == nil || e.state == nil {
		return 0
	}
	st := e.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	n, ok := sizeToInt(C.serval_fountain_encoder_packet_bytes(st.ptr))
	if !ok {
		return 0
	}
	return n
}

// AddedSourceCount returns how many source packets have been added via AddSourcePacket.
func (e *FountainEncoder) AddedSourceCount() uint32 {
	if e == nil || e.state == nil {
		return 0
	}
	st := e.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint32(C.serval_fountain_encoder_added_source_count(st.ptr))
}

// BaseTier returns the initial Artin-Schreier tier determined by K (TierInvalid if closed).
func (e *FountainEncoder) BaseTier() Tier {
	if e == nil || e.state == nil {
		return TierInvalid
	}
	st := e.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return TierInvalid
	}
	return Tier(C.serval_fountain_encoder_base_tier(st.ptr))
}

// ActiveTier returns the highest Artin-Schreier tier emitted so far (TierInvalid if closed).
func (e *FountainEncoder) ActiveTier() Tier {
	if e == nil || e.state == nil {
		return TierInvalid
	}
	st := e.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return TierInvalid
	}
	return Tier(C.serval_fountain_encoder_active_tier(st.ptr))
}

// EmittedRepairs returns the cumulative count of emitted repairs since the last Reset.
func (e *FountainEncoder) EmittedRepairs() uint64 {
	if e == nil || e.state == nil {
		return 0
	}
	st := e.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint64(C.serval_fountain_encoder_emitted_repairs(st.ptr))
}

// NumThreads returns the effective local thread count owned by this encoder (0 if closed).
func (e *FountainEncoder) NumThreads() uint32 {
	if e == nil || e.state == nil {
		return 0
	}
	st := e.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint32(C.serval_fountain_encoder_num_threads(st.ptr))
}

// CachePolicy returns the active persistent cache policy of this encoder (ErrClosed if closed).
func (e *FountainEncoder) CachePolicy() (FountainCachePolicy, error) {
	if e == nil || e.state == nil {
		return 0, closedError("FountainEncoder.CachePolicy")
	}
	st := e.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0, closedError("FountainEncoder.CachePolicy")
	}
	var out C.serval_fountain_cache_policy_t
	status := C.serval_fountain_encoder_cache_policy(st.ptr, &out)
	if status != C.SERVAL_STATUS_OK {
		return 0, statusToError("FountainEncoder.CachePolicy", status)
	}
	return FountainCachePolicy(out), nil
}

// IncrementalEpochRebase reports whether opt-in double-buffered incremental
// GF(2^16) Tier-3 epoch rebasing is currently enabled on this encoder (false if closed).
func (e *FountainEncoder) IncrementalEpochRebase() bool {
	if e == nil || e.state == nil {
		return false
	}
	st := e.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return false
	}
	return C.serval_fountain_encoder_incremental_epoch_rebase(st.ptr) != 0
}

// ============================================================================
// Mode 1: FountainDecoder
// ============================================================================

type fountainDecoderState struct {
	mu  sync.RWMutex
	ptr *C.serval_fountain_decoder_t
	id  uint64

	// Reusable scratch (write-lock-protected; zeroed and released on Close/finalize).
	// Concurrent VerifyExtraPacket and const getters hold RLock and MUST NEVER touch these.
	stage []byte     // packed input rows for DecodeBlock / DecodeBlockFlat
	lens  []C.size_t // per-row input length tables
}

func (st *fountainDecoderState) scrubScratchLocked() {
	scrubBytes(&st.stage)
	scrubSizes(&st.lens)
}

func (st *fountainDecoderState) finalize() {
	st.mu.Lock()
	destroyed := false
	var status C.serval_status_t
	if st.ptr != nil {
		status = C.serval_fountain_decoder_destroy(st.ptr)
		st.ptr = nil
		destroyed = true
	}
	st.scrubScratchLocked()
	id := st.id
	st.mu.Unlock()
	if destroyed {
		notifyFinalizedForTest("FountainDecoder", id, Status(status))
	}
}

// clearFountainDecoderLocked invokes C's one-shot 0-packet decode entry point
// to establish the documented clean empty-decoder postcondition (serval_c.h)
// in-place without allocating a new workspace. On the expected
// SERVAL_STATUS_NEED_MORE_PACKETS result it preserves origErr; if C reports
// any unexpected cleanup failure, that status error is returned so a failed
// clear is never silently discarded.
func clearFountainDecoderLocked(op string, ptr *C.serval_fountain_decoder_t, origErr error) error {
	if ptr == nil {
		return origErr
	}
	st := C.serval_fountain_decoder_decode_block_contiguous(
		ptr, nil, nil, 0, 0, nil, 0, nil, 0, 0)
	if st == C.SERVAL_STATUS_NEED_MORE_PACKETS {
		return origErr
	}
	if st == C.SERVAL_STATUS_OK {
		return newError(op, StatusInternalError, "unexpected OK from empty one-shot clear")
	}
	return statusToError(op, st)
}

// FountainDecoder recovers all K source packets from any K distinct valid
// source and/or repair packets across the 2^32 horizon with 0.000% overhead.
//
// Methods are protected by an internal RWMutex on a shared heap-allocated state
// so accidental value copies or concurrent Close() calls cannot double-free or
// use-after-free. Mutating methods (Reset, AddPacket, Decode*, DecodeBlock*,
// Close) serialize exclusively; read-only accessors and VerifyExtraPacket
// acquire a shared read lock so multiple goroutines can verify extra packets
// concurrently on a quiescent decoder. Always call Close() when done.
type FountainDecoder struct {
	state *fountainDecoderState
}

// NewFountainDecoder creates a Mode 1 decoder for k source packets of packetBytes
// bytes each. If cfg is nil, DefaultFountainConfig() is used.
func NewFountainDecoder(k uint32, packetBytes int, cfg *FountainConfig) (*FountainDecoder, error) {
	if err := ensureABI(); err != nil {
		return nil, err
	}
	s, ok := intToSize(packetBytes)
	if !ok {
		return nil, newError("NewFountainDecoder", StatusInvalidSize, "negative packetBytes")
	}

	var cCfgPtr *C.serval_fountain_config_t
	var cCfg C.serval_fountain_config_t
	if cfg != nil {
		cCfg = cfg.toC()
		cCfgPtr = &cCfg
	}

	var raw *C.serval_fountain_decoder_t
	status := cBridgeFountainDecoderCreate(C.uint32_t(k), s, cCfgPtr, &raw)
	if status != C.SERVAL_STATUS_OK {
		return nil, statusToError("NewFountainDecoder", status)
	}
	if raw == nil {
		return nil, newError("NewFountainDecoder", StatusInternalError, "C create returned nil handle")
	}

	st := &fountainDecoderState{ptr: raw, id: nextHandleIDForTest()}
	runtime.SetFinalizer(st, (*fountainDecoderState).finalize)
	return &FountainDecoder{state: st}, nil
}

// NewFountainDecoderWithPool creates a Mode 1 decoder attached to an optional
// shared *ThreadPool. If pool is nil, behaves identically to NewFountainDecoder.
// If pool is non-nil and closed, returns ErrClosed.
func NewFountainDecoderWithPool(k uint32, packetBytes int, cfg *FountainConfig, pool *ThreadPool) (*FountainDecoder, error) {
	if err := ensureABI(); err != nil {
		return nil, err
	}
	poolSt, poolPtr, err := acquirePool(pool, "NewFountainDecoderWithPool")
	if err != nil {
		return nil, err
	}
	defer releasePool(poolSt)
	s, ok := intToSize(packetBytes)
	if !ok {
		return nil, newError("NewFountainDecoderWithPool", StatusInvalidSize, "negative packetBytes")
	}

	var cCfgPtr *C.serval_fountain_config_t
	var cCfg C.serval_fountain_config_t
	if cfg != nil {
		cCfg = cfg.toC()
		cCfgPtr = &cCfg
	}
	var raw *C.serval_fountain_decoder_t
	status := cBridgeFountainDecoderCreateWithPool(C.uint32_t(k), s, cCfgPtr, poolPtr, &raw)
	if status != C.SERVAL_STATUS_OK {
		return nil, statusToError("NewFountainDecoderWithPool", status)
	}
	if raw == nil {
		return nil, newError("NewFountainDecoderWithPool", StatusInternalError, "C create returned nil handle")
	}
	st := &fountainDecoderState{ptr: raw, id: nextHandleIDForTest()}
	runtime.SetFinalizer(st, (*fountainDecoderState).finalize)
	return &FountainDecoder{state: st}, nil
}

// Close releases the underlying C decoder handle and any private worker pool.
// Close is idempotent and safe on nil or zero-value handles.
func (d *FountainDecoder) Close() error {
	if d == nil || d.state == nil {
		return nil
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return nil
	}
	status := C.serval_fountain_decoder_destroy(st.ptr)
	if status != C.SERVAL_STATUS_OK {
		return statusToError("FountainDecoder.Close", status)
	}
	st.ptr = nil
	st.scrubScratchLocked()
	runtime.SetFinalizer(st, nil)
	return nil
}

// Reset transactionally reinitializes the decoder for a new block (k, packetBytes).
// If cfg is nil, the decoder preserves its existing configuration (including NumThreads).
// On error, the decoder's prior initialized state remains intact.
func (d *FountainDecoder) Reset(k uint32, packetBytes int, cfg *FountainConfig) error {
	if d == nil || d.state == nil {
		return closedError("FountainDecoder.Reset")
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("FountainDecoder.Reset")
	}
	s, ok := intToSize(packetBytes)
	if !ok {
		return newError("FountainDecoder.Reset", StatusInvalidSize, "negative packetBytes")
	}

	var cCfgPtr *C.serval_fountain_config_t
	var cCfg C.serval_fountain_config_t
	if cfg != nil {
		cCfg = cfg.toC()
		cCfgPtr = &cCfg
	}
	return statusToError("FountainDecoder.Reset",
		cBridgeFountainDecoderReset(st.ptr, C.uint32_t(k), s, cCfgPtr))
}

// AddPacket ingests a received source or repair packet without Go-side payload copying.
// Source packets and Tier-8 repairs accept len(data) == PacketBytes or
// align_up(PacketBytes, 4); Tier-16/32 repairs require exact align_up(PacketBytes, 4).
// Returns ErrDuplicatePacket if packetID is already retained by the decoder.
func (d *FountainDecoder) AddPacket(packetID uint32, data []byte) error {
	if d == nil || d.state == nil {
		return closedError("FountainDecoder.AddPacket")
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("FountainDecoder.AddPacket")
	}
	if len(data) == 0 {
		return newError("FountainDecoder.AddPacket", StatusInvalidSize, "packet data cannot be empty")
	}
	status := C.serval_fountain_decoder_add_packet(
		st.ptr, C.uint32_t(packetID), bytePtr(data), C.size_t(len(data)))
	runtime.KeepAlive(data)
	return statusToError("FountainDecoder.AddPacket", status)
}

// CanDecode reports whether at least K distinct valid packets have been accepted.
func (d *FountainDecoder) CanDecode() bool {
	if d == nil || d.state == nil {
		return false
	}
	st := d.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return false
	}
	return C.serval_fountain_decoder_can_decode(st.ptr) != 0
}

// DecodeFlat reconstructs all K source packets directly into a single contiguous
// buffer dst of exact length K * PacketBytes with zero Go-side payload copying.
func (d *FountainDecoder) DecodeFlat(dst []byte) error {
	if d == nil || d.state == nil {
		return closedError("FountainDecoder.DecodeFlat")
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("FountainDecoder.DecodeFlat")
	}
	kInt, okK := uint32ToInt(uint32(C.serval_fountain_decoder_source_count(st.ptr)))
	sInt, okS := sizeToInt(C.serval_fountain_decoder_packet_bytes(st.ptr))
	total, okMul := checkedMulInt(kInt, sInt)
	if !okK || !okS || !okMul || len(dst) != total {
		return newError("FountainDecoder.DecodeFlat", StatusInvalidSize, "dst length must equal K*PacketBytes")
	}
	status := C.serval_fountain_decoder_decode_contiguous(
		st.ptr, bytePtr(dst), C.size_t(len(dst)), C.size_t(sInt))
	runtime.KeepAlive(dst)
	return statusToError("FountainDecoder.DecodeFlat", status)
}

// Decode reconstructs all K source packets into a freshly allocated slab and
// returns K slices with clamped capacity (cap == len == PacketBytes).
func (d *FountainDecoder) Decode() ([][]byte, error) {
	if d == nil || d.state == nil {
		return nil, closedError("FountainDecoder.Decode")
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return nil, closedError("FountainDecoder.Decode")
	}
	if C.serval_fountain_decoder_can_decode(st.ptr) == 0 {
		return nil, newError("FountainDecoder.Decode", StatusNeedMorePackets, "fewer than K distinct packets received")
	}
	kInt, okK := uint32ToInt(uint32(C.serval_fountain_decoder_source_count(st.ptr)))
	sInt, okS := sizeToInt(C.serval_fountain_decoder_packet_bytes(st.ptr))
	if !okK || !okS {
		return nil, newError("FountainDecoder.Decode", StatusInvalidSize, "K*PacketBytes overflow")
	}
	if err := preflightAlloc("FountainDecoder.Decode",
		allocPart{kInt, uintptr(sInt)},
		allocPart{kInt, unsafe.Sizeof([]byte(nil))},
	); err != nil {
		return nil, err
	}
	flat := make([]byte, kInt*sInt)
	status := C.serval_fountain_decoder_decode_contiguous(
		st.ptr, bytePtr(flat), C.size_t(len(flat)), C.size_t(sInt))
	runtime.KeepAlive(flat)
	if status != C.SERVAL_STATUS_OK {
		return nil, statusToError("FountainDecoder.Decode", status)
	}
	return sliceFixedSlab(flat, kInt, sInt), nil
}

// DecodeBlockFlat resets the decoder's block state, ingests all provided packets,
// and reconstructs all K source packets directly into contiguous dst (exact
// length K*PacketBytes).
//
// Because Go's cgo rules forbid passing [][]byte pointers to C, this wrapper
// packs input rows into a reusable handle-owned contiguous staging buffer (0 Go
// heap allocations in steady state while the packed input fits within
// MaxRetainedScratchBytes) before invoking
// serval_fountain_decoder_decode_block_contiguous (output is written directly
// into dst without extra copying). Because input rows are copied into the
// staging buffer prior to calling C, caller input slices aliasing dst are read
// completely before dst is written. Use DecodeBlockContiguous for zero-copy
// input and output one-shot decoding.
//
// On success, the decoder remains populated and reusable (CanDecode() == true,
// LastStats() populated). On ANY error (Go-side validation or C-side decode
// failure), the decoder is cleanly reset to an empty initialized state.
func (d *FountainDecoder) DecodeBlockFlat(packetIDs []uint32, packets [][]byte, dst []byte) error {
	if d == nil || d.state == nil {
		return closedError("FountainDecoder.DecodeBlockFlat")
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("FountainDecoder.DecodeBlockFlat")
	}
	return decodeBlockFlatLocked(st, "FountainDecoder.DecodeBlockFlat", packetIDs, packets, dst)
}

func validateFountainPacketRowsLocked(
	op string,
	kC C.uint32_t,
	sC C.size_t,
	sInt, maxWireInt int,
	packetIDs []uint32,
	packets [][]byte,
) error {
	for i, pidGo := range packetIDs {
		pid := C.uint32_t(pidGo)
		if C.serval_fountain_is_valid_packet_id(kC, pid) == 0 {
			return newError(op, StatusCapacityExceeded, "packetID exceeds 2^32 horizon")
		}
		reqWireInt, okReq := sizeToInt(C.serval_fountain_packet_wire_bytes(sC, kC, pid))
		if !okReq || reqWireInt == 0 {
			return newError(op, StatusInvalidSize, "invalid canonical packet wire size")
		}
		pktLen := len(packets[i])
		// Source packets and Tier-8 repairs admit either exact S or align_up(S, 4).
		admissible := pktLen == reqWireInt || (reqWireInt == sInt && pktLen == maxWireInt)
		if !admissible {
			return newError(op, StatusInvalidSize, "packet length violates Mode 1 wire contract")
		}
	}
	return nil
}

// shortBlockError classifies an already range/length-validated packet set with
// fewer than K entries without allocating the K*S output. Repeated packet IDs
// are reported as ErrDuplicatePacket (matching the native one-shot ingestion
// order used by DecodeBlockContiguous); otherwise ErrNeedMorePackets. The ID
// copy is bounded by count < K <= FountainMaxK and preflighted.
func shortBlockError(op string, packetIDs []uint32) error {
	if len(packetIDs) > 1 {
		if err := preflightAlloc(op, allocPart{len(packetIDs), unsafe.Sizeof(uint32(0))}); err != nil {
			return err
		}
		sorted := slices.Clone(packetIDs)
		slices.Sort(sorted)
		for i := 1; i < len(sorted); i++ {
			if sorted[i] == sorted[i-1] {
				return newError(op, StatusDuplicatePacket, fmt.Sprintf("duplicate packetID %d", sorted[i]))
			}
		}
	}
	return newError(op, StatusNeedMorePackets, "fewer than K packets provided")
}

// decodeBlockFlatValidatedLocked packs already-validated rows into the reusable
// staging buffer. Stale bytes between a short row's end and the stride are
// never read by C because every row's exact length is passed in inLens.
func decodeBlockFlatValidatedLocked(
	st *fountainDecoderState,
	op string,
	packetIDs []uint32,
	packets [][]byte,
	countC C.uint32_t,
	sInt, maxWireInt int,
	dst []byte,
) error {
	inFlat := reuseBytes(&st.stage, len(packets)*maxWireInt)
	inLens := reuseSizes(&st.lens, len(packets))
	for i, pkt := range packets {
		inLens[i] = C.size_t(len(pkt))
		copy(inFlat[i*maxWireInt:i*maxWireInt+len(pkt)], pkt)
	}

	status := C.serval_fountain_decoder_decode_block_contiguous(
		st.ptr,
		uint32Ptr(packetIDs),
		bytePtr(inFlat),
		C.size_t(len(inFlat)),
		C.size_t(maxWireInt),
		sizePtr(inLens),
		countC,
		bytePtr(dst),
		C.size_t(len(dst)),
		C.size_t(sInt),
	)
	runtime.KeepAlive(packetIDs)
	runtime.KeepAlive(inFlat)
	runtime.KeepAlive(inLens)
	runtime.KeepAlive(dst)
	return statusToError(op, status)
}

func decodeBlockFlatLocked(
	st *fountainDecoderState,
	op string,
	packetIDs []uint32,
	packets [][]byte,
	dst []byte,
) error {
	ptr := st.ptr
	if len(packetIDs) != len(packets) {
		return clearFountainDecoderLocked(op, ptr,
			newError(op, StatusInvalidArgument, "len(packetIDs) must equal len(packets)"))
	}
	countC, okCount := intToUint32(len(packetIDs))
	if !okCount {
		return clearFountainDecoderLocked(op, ptr,
			newError(op, StatusInvalidSize, "packet count exceeds uint32"))
	}
	kC := C.serval_fountain_decoder_source_count(ptr)
	kInt, okK := uint32ToInt(uint32(kC))
	sC := C.serval_fountain_decoder_packet_bytes(ptr)
	sInt, okS := sizeToInt(sC)
	outTotal, okOut := checkedMulInt(kInt, sInt)
	if !okK || !okS || !okOut || len(dst) != outTotal {
		return clearFountainDecoderLocked(op, ptr,
			newError(op, StatusInvalidSize, "dst length must equal K*PacketBytes"))
	}

	if len(packetIDs) == 0 {
		return clearFountainDecoderLocked(op, ptr,
			newError(op, StatusNeedMorePackets, "no packets provided"))
	}

	maxWireInt, okWire := sizeToInt(C.serval_fountain_max_repair_wire_bytes(sC))
	if !okWire || maxWireInt == 0 {
		return clearFountainDecoderLocked(op, ptr,
			newError(op, StatusInvalidSize, "invalid packet wire size"))
	}

	// Validate every packet ID and admissible wire length BEFORE checking count < K or allocating.
	if err := validateFountainPacketRowsLocked(op, kC, sC, sInt, maxWireInt, packetIDs, packets); err != nil {
		return clearFountainDecoderLocked(op, ptr, err)
	}
	if len(packets) < kInt {
		return clearFountainDecoderLocked(op, ptr, shortBlockError(op, packetIDs))
	}

	if err := preflightAlloc(op,
		allocPart{len(packets), uintptr(maxWireInt)},
		allocPart{len(packets), unsafe.Sizeof(C.size_t(0))},
	); err != nil {
		return clearFountainDecoderLocked(op, ptr, err)
	}

	return decodeBlockFlatValidatedLocked(st, op, packetIDs, packets, countC, sInt, maxWireInt, dst)
}

// DecodeBlockContiguous performs a one-shot decode directly from caller-supplied
// contiguous packetsData (spaced by inRowStride, 0 -> max repair wire length)
// into contiguous dst (length K*PacketBytes) with zero payload copying.
// If packetLens is nil, C uses canonical FountainPacketWireBytes(S, K, packetIDs[i])
// (and no length table is needed); when non-nil, lengths are converted after
// validating bounds into a reusable handle-owned []C.size_t table (0 Go heap
// allocations in steady state).
//
// On success, the decoder remains populated and reusable. On ANY error (Go-side
// validation or C-side failure), the decoder is cleanly reset to an empty state.
func (d *FountainDecoder) DecodeBlockContiguous(
	packetIDs []uint32,
	packetsData []byte,
	inRowStride int,
	packetLens []int,
	dst []byte,
) error {
	if d == nil || d.state == nil {
		return closedError("FountainDecoder.DecodeBlockContiguous")
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return closedError("FountainDecoder.DecodeBlockContiguous")
	}

	const op = "FountainDecoder.DecodeBlockContiguous"
	countC, okCount := intToUint32(len(packetIDs))
	if !okCount {
		return clearFountainDecoderLocked(op, st.ptr,
			newError(op, StatusInvalidSize, "packet count exceeds uint32"))
	}
	inStrideC, okStride := intToSize(inRowStride)
	if !okStride {
		return clearFountainDecoderLocked(op, st.ptr,
			newError(op, StatusInvalidSize, "negative inRowStride"))
	}
	if packetLens != nil && len(packetLens) != len(packetIDs) {
		return clearFountainDecoderLocked(op, st.ptr,
			newError(op, StatusInvalidSize, "len(packetLens) must equal len(packetIDs)"))
	}

	kC := C.serval_fountain_decoder_source_count(st.ptr)
	kInt, okK := uint32ToInt(uint32(kC))
	sC := C.serval_fountain_decoder_packet_bytes(st.ptr)
	sInt, okS := sizeToInt(sC)
	outTotal, okOut := checkedMulInt(kInt, sInt)
	if !okK || !okS || !okOut || len(dst) != outTotal {
		return clearFountainDecoderLocked(op, st.ptr,
			newError(op, StatusInvalidSize, "dst length must equal K*PacketBytes"))
	}

	var cLens []C.size_t
	if len(packetIDs) > 0 {
		maxWireInt, okWire := sizeToInt(C.serval_fountain_max_repair_wire_bytes(sC))
		if !okWire || maxWireInt == 0 {
			return clearFountainDecoderLocked(op, st.ptr,
				newError(op, StatusInvalidSize, "invalid packet wire size"))
		}
		effStride := inRowStride
		if effStride == 0 {
			effStride = maxWireInt
		}
		if effStride == 0 {
			return clearFountainDecoderLocked(op, st.ptr,
				newError(op, StatusInvalidSize, "invalid input stride"))
		}

		// Validate IDs, admissible row lengths, stride, and checked row extents BEFORE allocating cLens.
		for i, pidGo := range packetIDs {
			pid := C.uint32_t(pidGo)
			if C.serval_fountain_is_valid_packet_id(kC, pid) == 0 {
				return clearFountainDecoderLocked(op, st.ptr,
					newError(op, StatusCapacityExceeded, "packetID exceeds 2^32 horizon"))
			}
			reqWireInt, okReq := sizeToInt(C.serval_fountain_packet_wire_bytes(sC, kC, pid))
			if !okReq || reqWireInt == 0 {
				return clearFountainDecoderLocked(op, st.ptr,
					newError(op, StatusInvalidSize, "invalid canonical packet wire size"))
			}
			rowLen := reqWireInt
			if packetLens != nil {
				rowLen = packetLens[i]
				if rowLen < 0 {
					return clearFountainDecoderLocked(op, st.ptr,
						newError(op, StatusInvalidSize, "negative packet length"))
				}
				admissible := rowLen == reqWireInt || (reqWireInt == sInt && rowLen == maxWireInt)
				if !admissible {
					return clearFountainDecoderLocked(op, st.ptr,
						newError(op, StatusInvalidSize, "packet length violates Mode 1 wire contract"))
				}
			}
			if rowLen > effStride {
				return clearFountainDecoderLocked(op, st.ptr,
					newError(op, StatusInvalidSize, "inRowStride shorter than packet length"))
			}
			endOff, okExt := checkedExtent(i+1, effStride, rowLen)
			if !okExt || len(packetsData) < endOff {
				return clearFountainDecoderLocked(op, st.ptr,
					newError(op, StatusInvalidSize, "packetsData shorter than required extent"))
			}
		}

		if packetLens != nil {
			plPtr, plLen := intsRange(packetLens)
			dstPtr, dstLen := bytesRange(dst)
			if byteRangesOverlap(plPtr, plLen, dstPtr, dstLen) {
				return clearFountainDecoderLocked(op, st.ptr,
					newError(op, StatusInvalidArgument, "packetLens overlaps dst"))
			}
			if err := preflightAlloc(op,
				allocPart{len(packetLens), unsafe.Sizeof(C.size_t(0))}); err != nil {
				return clearFountainDecoderLocked(op, st.ptr, err)
			}
			cLens = reuseSizes(&st.lens, len(packetLens))
			for i, l := range packetLens {
				cLens[i] = C.size_t(l)
			}
			runtime.KeepAlive(packetLens)
		}
	}

	status := C.serval_fountain_decoder_decode_block_contiguous(
		st.ptr,
		uint32Ptr(packetIDs),
		bytePtr(packetsData),
		C.size_t(len(packetsData)),
		inStrideC,
		sizePtr(cLens),
		countC,
		bytePtr(dst),
		C.size_t(len(dst)),
		C.size_t(sInt),
	)
	runtime.KeepAlive(packetIDs)
	runtime.KeepAlive(packetsData)
	runtime.KeepAlive(cLens)
	runtime.KeepAlive(dst)
	return statusToError(op, status)
}

// DecodeBlock performs a one-shot decode of packets and returns K slices with
// clamped capacity (cap == len == PacketBytes). Input packets are packed into a
// temporary Go-owned contiguous buffer for strict cgo safety.
//
// On success, the decoder remains populated and reusable. On ANY error (Go-side
// validation or C-side failure), the decoder is cleanly reset to an empty state.
func (d *FountainDecoder) DecodeBlock(packetIDs []uint32, packets [][]byte) ([][]byte, error) {
	if d == nil || d.state == nil {
		return nil, closedError("FountainDecoder.DecodeBlock")
	}
	st := d.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return nil, closedError("FountainDecoder.DecodeBlock")
	}
	const op = "FountainDecoder.DecodeBlock"
	if len(packetIDs) != len(packets) {
		return nil, clearFountainDecoderLocked(op, st.ptr,
			newError(op, StatusInvalidArgument, "len(packetIDs) must equal len(packets)"))
	}
	countC, okCount := intToUint32(len(packetIDs))
	if !okCount {
		return nil, clearFountainDecoderLocked(op, st.ptr,
			newError(op, StatusInvalidSize, "packet count exceeds uint32"))
	}
	kC := C.serval_fountain_decoder_source_count(st.ptr)
	kInt, okK := uint32ToInt(uint32(kC))
	sC := C.serval_fountain_decoder_packet_bytes(st.ptr)
	sInt, okS := sizeToInt(sC)
	if !okK || !okS {
		return nil, clearFountainDecoderLocked(op, st.ptr,
			newError(op, StatusInvalidSize, "K*PacketBytes overflow"))
	}

	// Validate inputs, count >= K, and aggregate allocation BEFORE allocating output flat slab!
	if len(packetIDs) == 0 {
		return nil, clearFountainDecoderLocked(op, st.ptr,
			newError(op, StatusNeedMorePackets, "no packets provided"))
	}
	maxWireInt, okWire := sizeToInt(C.serval_fountain_max_repair_wire_bytes(sC))
	if !okWire || maxWireInt == 0 {
		return nil, clearFountainDecoderLocked(op, st.ptr,
			newError(op, StatusInvalidSize, "invalid packet wire size"))
	}
	if err := validateFountainPacketRowsLocked(op, kC, sC, sInt, maxWireInt, packetIDs, packets); err != nil {
		return nil, clearFountainDecoderLocked(op, st.ptr, err)
	}
	if len(packets) < kInt {
		return nil, clearFountainDecoderLocked(op, st.ptr, shortBlockError(op, packetIDs))
	}
	if err := preflightAlloc(op,
		allocPart{kInt, uintptr(sInt)},
		allocPart{kInt, unsafe.Sizeof([]byte(nil))},
		allocPart{len(packets), uintptr(maxWireInt)},
		allocPart{len(packets), unsafe.Sizeof(C.size_t(0))},
	); err != nil {
		return nil, clearFountainDecoderLocked(op, st.ptr, err)
	}

	flat := make([]byte, kInt*sInt)
	if err := decodeBlockFlatValidatedLocked(st, op, packetIDs, packets, countC, sInt, maxWireInt, flat); err != nil {
		return nil, err
	}
	return sliceFixedSlab(flat, kInt, sInt), nil
}

func sliceFixedSlab(flat []byte, count, elemLen int) [][]byte {
	res := make([][]byte, count)
	for i := 0; i < count; i++ {
		off := i * elemLen
		res[i] = flat[off : off+elemLen : off+elemLen]
	}
	return res
}

// SourceCount returns the configured block size K (0 if closed).
func (d *FountainDecoder) SourceCount() uint32 {
	if d == nil || d.state == nil {
		return 0
	}
	st := d.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint32(C.serval_fountain_decoder_source_count(st.ptr))
}

// DomainSize returns the dyadic FFT domain size T = next_pow2(K) (0 if closed).
func (d *FountainDecoder) DomainSize() uint32 {
	if d == nil || d.state == nil {
		return 0
	}
	st := d.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint32(C.serval_fountain_decoder_domain_size(st.ptr))
}

// PacketBytes returns the configured source packet size S in bytes (0 if closed).
func (d *FountainDecoder) PacketBytes() int {
	if d == nil || d.state == nil {
		return 0
	}
	st := d.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	n, ok := sizeToInt(C.serval_fountain_decoder_packet_bytes(st.ptr))
	if !ok {
		return 0
	}
	return n
}

// ReceivedSourceCount returns how many distinct source packets have been accepted.
func (d *FountainDecoder) ReceivedSourceCount() uint32 {
	if d == nil || d.state == nil {
		return 0
	}
	st := d.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint32(C.serval_fountain_decoder_received_source_count(st.ptr))
}

// ReceivedRepairCount returns how many distinct repair packets are currently retained.
func (d *FountainDecoder) ReceivedRepairCount() uint32 {
	if d == nil || d.state == nil {
		return 0
	}
	st := d.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint32(C.serval_fountain_decoder_received_repair_count(st.ptr))
}

// ReceivedCount returns ReceivedSourceCount() + ReceivedRepairCount().
func (d *FountainDecoder) ReceivedCount() uint32 {
	if d == nil || d.state == nil {
		return 0
	}
	st := d.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint32(C.serval_fountain_decoder_received_count(st.ptr))
}

// MissingSourceCount returns how many source packets are still missing.
func (d *FountainDecoder) MissingSourceCount() uint32 {
	if d == nil || d.state == nil {
		return 0
	}
	st := d.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint32(C.serval_fountain_decoder_missing_source_count(st.ptr))
}

// ActiveTier returns the Artin-Schreier field tier required by the currently
// retained repairs, subject to the block's base tier (TierInvalid if closed).
func (d *FountainDecoder) ActiveTier() Tier {
	if d == nil || d.state == nil {
		return TierInvalid
	}
	st := d.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return TierInvalid
	}
	return Tier(C.serval_fountain_decoder_active_tier(st.ptr))
}

// LastRegime returns the decode regime used in the most recent decode (RegimeNone if closed).
func (d *FountainDecoder) LastRegime() FountainDecodeRegime {
	if d == nil || d.state == nil {
		return RegimeNone
	}
	st := d.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return RegimeNone
	}
	return FountainDecodeRegime(C.serval_fountain_decoder_last_regime(st.ptr))
}

func fountainDecodeStatsFromC(cStats C.serval_fountain_decode_stats_t) FountainDecodeStats {
	return FountainDecodeStats{
		Regime:            FountainDecodeRegime(cStats.regime),
		ActiveTier:        Tier(cStats.active_tier),
		K:                 uint32(cStats.k),
		DomainT:           uint32(cStats.domain_t),
		LostSourceCount:   uint32(cStats.lost_source_count),
		RepairUsedCount:   uint32(cStats.repair_used_count),
		DenseBlockCount:   uint32(cStats.dense_block_count),
		SparseRepairCount: uint32(cStats.sparse_repair_count),
		MaxCoord:          uint32(cStats.max_coord),
	}
}

// LastStats returns the full diagnostic stats from the most recent decode.
func (d *FountainDecoder) LastStats() (FountainDecodeStats, error) {
	if d == nil || d.state == nil {
		return FountainDecodeStats{}, closedError("FountainDecoder.LastStats")
	}
	st := d.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return FountainDecodeStats{}, closedError("FountainDecoder.LastStats")
	}
	var cStats C.serval_fountain_decode_stats_t
	status := cBridgeFountainDecoderLastStats(st.ptr, &cStats)
	if status != C.SERVAL_STATUS_OK {
		return FountainDecodeStats{}, statusToError("FountainDecoder.LastStats", status)
	}
	return fountainDecodeStatsFromC(cStats), nil
}

// NumThreads returns the effective local thread count owned by this decoder (0 if closed).
func (d *FountainDecoder) NumThreads() uint32 {
	if d == nil || d.state == nil {
		return 0
	}
	st := d.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return 0
	}
	return uint32(C.serval_fountain_decoder_num_threads(st.ptr))
}

// ============================================================================
// Mode 1: Stateless Borrowed Zero-Copy Concurrent Block Decode
// ============================================================================

// FountainDecodeBlockScratchBytes returns an alignment-independent sufficient
// scratch size for stateless FountainDecodeBlock* calls (packetCount == 0
// defaults to k; callers passing packetCount > k must pass >= actual count).
// Returns 0 on invalid arguments, overflow, or ABI mismatch.
func FountainDecodeBlockScratchBytes(k uint32, packetBytes int, packetCount uint32, cfg *FountainConfig, maxThreads uint32) int {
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
	n, ok := sizeToInt(cBridgeFountainDecodeBlockScratchBytes(
		C.uint32_t(k), s, C.uint32_t(packetCount), hasCfg, cCfg, C.uint32_t(maxThreads)))
	if !ok {
		return 0
	}
	return n
}

// FountainDecodeBlockContiguous performs a stateless, thread-safe, borrowed
// zero-copy Mode 1 decode directly from contiguous packetsData into contiguous
// dst without creating a FountainDecoder handle. When packetLens == nil, this
// call performs zero Go heap allocations in steady state (for both cfg == nil
// and cfg != nil).
//
// Parameters:
//   - inRowStride == 0 defaults to FountainMaxRepairWireBytes(packetBytes).
//   - outRowStride == 0 defaults to packetBytes.
//   - packetLens == nil infers canonical FountainPacketWireBytes(packetBytes, k, id).
//   - pool == nil executes strictly 1T; non-nil *ThreadPool dispatches via pool.
//   - empty scratch (nil or len(scratch) == 0) allocates temporary C scratch
//     internally; non-empty scratch sized via FountainDecodeBlockScratchBytes
//     executes with zero C heap allocs.
func FountainDecodeBlockContiguous(
	k uint32,
	packetBytes int,
	cfg *FountainConfig,
	packetIDs []uint32,
	packetsData []byte,
	inRowStride int,
	packetLens []int,
	dst []byte,
	outRowStride int,
	pool *ThreadPool,
	scratch []byte,
) (FountainDecodeStats, error) {
	const op = "FountainDecodeBlockContiguous"
	if err := ensureABI(); err != nil {
		return FountainDecodeStats{}, err
	}
	poolSt, poolPtr, err := acquirePool(pool, op)
	if err != nil {
		return FountainDecodeStats{}, err
	}
	defer releasePool(poolSt)
	if k == 0 || k > FountainMaxK {
		return FountainDecodeStats{}, newError(op, StatusInvalidArgument, "k out of range")
	}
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
	countC, okCount := intToUint32(len(packetIDs))
	if !okCount {
		return FountainDecodeStats{}, newError(op, StatusInvalidSize, "packet count exceeds uint32")
	}
	if packetLens != nil && len(packetLens) != len(packetIDs) {
		return FountainDecodeStats{}, newError(op, StatusInvalidSize, "len(packetLens) must equal len(packetIDs)")
	}

	var hasCfg C.int
	var cCfg C.serval_fountain_config_t
	if cfg != nil {
		if cfg.NumThreads > MaxThreads {
			return FountainDecodeStats{}, newError(op, StatusInvalidArgument, "NumThreads exceeds MaxThreads")
		}
		cCfg = cfg.toC()
		hasCfg = 1
	}

	cfgPtr, cfgLen := fountainConfigRange(cfg)
	scPtr, scLen := bytesRange(scratch)
	var cLens []C.size_t
	if len(packetIDs) == 0 {
		if byteRangesOverlap(cfgPtr, cfgLen, scPtr, scLen) {
			return FountainDecodeStats{}, newError(op, StatusInvalidArgument, "cfg overlaps scratch")
		}
	} else {
		kInt, okK := uint32ToInt(k)
		effOutStride := outRowStride
		if effOutStride == 0 {
			effOutStride = packetBytes
		}
		if !okK || effOutStride < packetBytes {
			return FountainDecodeStats{}, newError(op, StatusInvalidSize, "invalid output stride")
		}
		outRequired, okOut := checkedExtent(kInt, effOutStride, packetBytes)
		if !okOut || len(dst) < outRequired {
			return FountainDecodeStats{}, newError(op, StatusInvalidSize, "dst shorter than required output extent")
		}
		if len(packetsData) == 0 {
			return FountainDecodeStats{}, newError(op, StatusInvalidSize, "packetsData shorter than required extent")
		}
		if packetLens != nil {
			maxWireInt, okWire := sizeToInt(C.serval_fountain_max_repair_wire_bytes(sC))
			if !okWire || maxWireInt == 0 {
				return FountainDecodeStats{}, newError(op, StatusInvalidSize, "invalid packet wire size")
			}
			effInStride := inRowStride
			if effInStride == 0 {
				effInStride = maxWireInt
			}
			kC := C.uint32_t(k)
			for i, pidGo := range packetIDs {
				pid := C.uint32_t(pidGo)
				if C.serval_fountain_is_valid_packet_id(kC, pid) == 0 {
					return FountainDecodeStats{}, newError(op, StatusCapacityExceeded, "packetID exceeds 2^32 horizon")
				}
				reqWireInt, okReq := sizeToInt(C.serval_fountain_packet_wire_bytes(sC, kC, pid))
				if !okReq || reqWireInt == 0 {
					return FountainDecodeStats{}, newError(op, StatusInvalidSize, "invalid canonical packet wire size")
				}
				rowLen := packetLens[i]
				if rowLen < 0 {
					return FountainDecodeStats{}, newError(op, StatusInvalidSize, "negative packet length")
				}
				if rowLen != reqWireInt && !(reqWireInt == packetBytes && rowLen == maxWireInt) {
					return FountainDecodeStats{}, newError(op, StatusInvalidSize, "packet length violates Mode 1 wire contract")
				}
				if rowLen > effInStride {
					return FountainDecodeStats{}, newError(op, StatusInvalidSize, "inRowStride shorter than packet length")
				}
				endOff, okExt := checkedExtent(i+1, effInStride, rowLen)
				if !okExt || len(packetsData) < endOff {
					return FountainDecodeStats{}, newError(op, StatusInvalidSize, "packetsData shorter than required extent")
				}
			}
		}
		// Validate caller-side Go metadata copies (cfg, packetLens) against the
		// active output extent and caller scratch before converting to C copies.
		dstPtr, dstLen := bytesRange(dst[:outRequired])
		if byteRangesOverlap(cfgPtr, cfgLen, dstPtr, dstLen) ||
			byteRangesOverlap(cfgPtr, cfgLen, scPtr, scLen) {
			return FountainDecodeStats{}, newError(op, StatusInvalidArgument, "cfg overlaps dst or scratch")
		}
		if packetLens != nil {
			plPtr, plLen := intsRange(packetLens)
			if byteRangesOverlap(plPtr, plLen, dstPtr, dstLen) ||
				byteRangesOverlap(plPtr, plLen, scPtr, scLen) {
				return FountainDecodeStats{}, newError(op, StatusInvalidArgument, "packetLens overlaps dst or scratch")
			}
			if err := preflightAlloc(op, allocPart{len(packetLens), unsafe.Sizeof(C.size_t(0))}); err != nil {
				return FountainDecodeStats{}, err
			}
			cLens = make([]C.size_t, len(packetLens))
			for i, l := range packetLens {
				cLens[i] = C.size_t(l)
			}
		}
	}

	res := cBridgeFountainDecodeBlockContiguous(
		C.uint32_t(k),
		sC,
		hasCfg,
		cCfg,
		uint32Ptr(packetIDs),
		bytePtr(packetsData),
		C.size_t(len(packetsData)),
		inStrideC,
		sizePtr(cLens),
		countC,
		bytePtr(dst),
		C.size_t(len(dst)),
		outStrideC,
		poolPtr,
		scratchVoidPtr(scratch),
		C.size_t(len(scratch)),
	)
	runtime.KeepAlive(cfg)
	runtime.KeepAlive(packetIDs)
	runtime.KeepAlive(packetsData)
	runtime.KeepAlive(packetLens)
	runtime.KeepAlive(cLens)
	runtime.KeepAlive(dst)
	runtime.KeepAlive(scratch)
	if res.status != C.SERVAL_STATUS_OK {
		return FountainDecodeStats{}, statusToError(op, res.status)
	}
	return fountainDecodeStatsFromC(res.stats), nil
}

// validateStatelessScatterScratchAndOverlap mirrors native C's overlap and
// external-scratch validation precedence before the < K short-circuit and
// before allocating scatter staging/output buffers.
func validateStatelessScatterScratchAndOverlap(
	op string,
	k uint32,
	sC C.size_t,
	countC C.uint32_t,
	cfg *FountainConfig,
	packetIDs []uint32,
	packets [][]byte,
	dst []byte,
	poolPtr *C.serval_thread_pool_t,
	scratch []byte,
) error {
	idPtr, idLen := uint32sRange(packetIDs)
	dstPtr, dstLen := bytesRange(dst)
	cfgPtr, cfgLen := fountainConfigRange(cfg)
	if byteRangesOverlap(dstPtr, dstLen, idPtr, idLen) ||
		byteRangesOverlap(dstPtr, dstLen, cfgPtr, cfgLen) {
		return newError(op, StatusInvalidArgument, "dst overlaps packetIDs or cfg")
	}
	if len(scratch) > 0 {
		scPtr, scLen := bytesRange(scratch)
		if byteRangesOverlap(scPtr, scLen, dstPtr, dstLen) ||
			byteRangesOverlap(scPtr, scLen, idPtr, idLen) ||
			byteRangesOverlap(scPtr, scLen, cfgPtr, cfgLen) {
			return newError(op, StatusInvalidArgument, "scratch overlaps dst, packetIDs, or cfg")
		}
		for i := range packets {
			pPtr, pLen := bytesRange(packets[i])
			if byteRangesOverlap(scPtr, scLen, pPtr, pLen) {
				return newError(op, StatusInvalidArgument, "scratch overlaps input packet")
			}
		}
		effThreads := uint32(1)
		if poolPtr != nil {
			effThreads = uint32(C.serval_thread_pool_num_threads(poolPtr))
		}
		var hasCfg C.int
		var cCfg C.serval_fountain_config_t
		if cfg != nil {
			cCfg = cfg.toC()
			hasCfg = 1
		}
		reqC := cBridgeFountainDecodeBlockScratchBytes(
			C.uint32_t(k), sC, countC, hasCfg, cCfg, C.uint32_t(effThreads))
		if reqC == 0 {
			return newError(op, StatusInvalidSize, "invalid stateless decode scratch size")
		}
		if C.size_t(len(scratch)) < reqC {
			return newError(op, StatusWorkspaceTooSmall, "scratch buffer too small")
		}
	}
	return nil
}

// FountainDecodeBlockFlat performs a stateless Mode 1 decode from [][]byte input
// rows into contiguous dst (exact length k*packetBytes).
//
// Input rows are copied into a call-local contiguous staging buffer before C
// writes dst (so caller input slices aliasing dst are read completely before
// dst is overwritten). Non-empty caller scratch must be disjoint from dst,
// packetIDs, and packets and sized via FountainDecodeBlockScratchBytes; empty
// scratch (nil or len == 0) selects automatic native scratch allocation.
func FountainDecodeBlockFlat(
	k uint32,
	packetBytes int,
	cfg *FountainConfig,
	packetIDs []uint32,
	packets [][]byte,
	dst []byte,
	pool *ThreadPool,
	scratch []byte,
) (FountainDecodeStats, error) {
	const op = "FountainDecodeBlockFlat"
	if err := ensureABI(); err != nil {
		return FountainDecodeStats{}, err
	}
	poolSt, poolPtr, err := acquirePool(pool, op)
	if err != nil {
		return FountainDecodeStats{}, err
	}
	defer releasePool(poolSt)
	if k == 0 || k > FountainMaxK {
		return FountainDecodeStats{}, newError(op, StatusInvalidArgument, "k out of range")
	}
	sC, okS := intToSize(packetBytes)
	if !okS || packetBytes == 0 {
		return FountainDecodeStats{}, newError(op, StatusInvalidSize, "packetBytes must be >= 1")
	}
	if cfg != nil && cfg.NumThreads > MaxThreads {
		return FountainDecodeStats{}, newError(op, StatusInvalidArgument, "NumThreads exceeds MaxThreads")
	}
	if len(packetIDs) != len(packets) {
		return FountainDecodeStats{}, newError(op, StatusInvalidArgument, "len(packetIDs) must equal len(packets)")
	}
	countC, okCount := intToUint32(len(packetIDs))
	if !okCount {
		return FountainDecodeStats{}, newError(op, StatusInvalidSize, "packet count exceeds uint32")
	}
	kInt, okK := uint32ToInt(k)
	outTotal, okOut := checkedMulInt(kInt, packetBytes)
	if !okK || !okOut || len(dst) != outTotal {
		return FountainDecodeStats{}, newError(op, StatusInvalidSize, "dst length must equal K*packetBytes")
	}

	if len(packetIDs) == 0 {
		cfgPtr, cfgLen := fountainConfigRange(cfg)
		scPtr, scLen := bytesRange(scratch)
		if byteRangesOverlap(cfgPtr, cfgLen, scPtr, scLen) {
			return FountainDecodeStats{}, newError(op, StatusInvalidArgument, "cfg overlaps scratch")
		}
		runtime.KeepAlive(cfg)
		runtime.KeepAlive(scratch)
		return FountainDecodeStats{}, newError(op, StatusNeedMorePackets, "no packets provided")
	}
	maxWireInt, okWire := sizeToInt(C.serval_fountain_max_repair_wire_bytes(sC))
	if !okWire || maxWireInt == 0 {
		return FountainDecodeStats{}, newError(op, StatusInvalidSize, "invalid packet wire size")
	}
	if err := validateFountainPacketRowsLocked(op, C.uint32_t(k), sC, packetBytes, maxWireInt, packetIDs, packets); err != nil {
		return FountainDecodeStats{}, err
	}
	if err := validateStatelessScatterScratchAndOverlap(op, k, sC, countC, cfg, packetIDs, packets, dst, poolPtr, scratch); err != nil {
		return FountainDecodeStats{}, err
	}
	if len(packets) < kInt {
		return FountainDecodeStats{}, shortBlockError(op, packetIDs)
	}
	if err := preflightAlloc(op,
		allocPart{len(packets), uintptr(maxWireInt)},
		allocPart{len(packets), unsafe.Sizeof(C.size_t(0))},
	); err != nil {
		return FountainDecodeStats{}, err
	}
	return fountainDecodeBlockFlatValidated(op, k, sC, packetBytes, maxWireInt, cfg, packetIDs, packets, countC, dst, poolPtr, scratch)
}

func fountainDecodeBlockFlatValidated(
	op string,
	k uint32,
	sC C.size_t,
	packetBytes, maxWireInt int,
	cfg *FountainConfig,
	packetIDs []uint32,
	packets [][]byte,
	countC C.uint32_t,
	dst []byte,
	poolPtr *C.serval_thread_pool_t,
	scratch []byte,
) (FountainDecodeStats, error) {
	inFlat := make([]byte, len(packets)*maxWireInt)
	inLens := make([]C.size_t, len(packets))
	for i, pkt := range packets {
		inLens[i] = C.size_t(len(pkt))
		copy(inFlat[i*maxWireInt:i*maxWireInt+len(pkt)], pkt)
	}

	var hasCfg C.int
	var cCfg C.serval_fountain_config_t
	if cfg != nil {
		cCfg = cfg.toC()
		hasCfg = 1
	}
	res := cBridgeFountainDecodeBlockContiguous(
		C.uint32_t(k),
		sC,
		hasCfg,
		cCfg,
		uint32Ptr(packetIDs),
		bytePtr(inFlat),
		C.size_t(len(inFlat)),
		C.size_t(maxWireInt),
		sizePtr(inLens),
		countC,
		bytePtr(dst),
		C.size_t(len(dst)),
		C.size_t(packetBytes),
		poolPtr,
		scratchVoidPtr(scratch),
		C.size_t(len(scratch)),
	)
	runtime.KeepAlive(packetIDs)
	runtime.KeepAlive(inFlat)
	runtime.KeepAlive(inLens)
	runtime.KeepAlive(dst)
	runtime.KeepAlive(scratch)
	if res.status != C.SERVAL_STATUS_OK {
		return FountainDecodeStats{}, statusToError(op, res.status)
	}
	return fountainDecodeStatsFromC(res.stats), nil
}

// FountainDecodeBlock performs a stateless Mode 1 decode from [][]byte input
// rows and returns K capacity-clamped source slices (cap == len == packetBytes)
// alongside FountainDecodeStats. Empty scratch (nil or len == 0) selects
// automatic native scratch allocation.
func FountainDecodeBlock(
	k uint32,
	packetBytes int,
	cfg *FountainConfig,
	packetIDs []uint32,
	packets [][]byte,
	pool *ThreadPool,
	scratch []byte,
) ([][]byte, FountainDecodeStats, error) {
	const op = "FountainDecodeBlock"
	if err := ensureABI(); err != nil {
		return nil, FountainDecodeStats{}, err
	}
	poolSt, poolPtr, err := acquirePool(pool, op)
	if err != nil {
		return nil, FountainDecodeStats{}, err
	}
	defer releasePool(poolSt)
	if k == 0 || k > FountainMaxK {
		return nil, FountainDecodeStats{}, newError(op, StatusInvalidArgument, "k out of range")
	}
	sC, okS := intToSize(packetBytes)
	if !okS || packetBytes == 0 {
		return nil, FountainDecodeStats{}, newError(op, StatusInvalidSize, "packetBytes must be >= 1")
	}
	if cfg != nil && cfg.NumThreads > MaxThreads {
		return nil, FountainDecodeStats{}, newError(op, StatusInvalidArgument, "NumThreads exceeds MaxThreads")
	}
	if len(packetIDs) != len(packets) {
		return nil, FountainDecodeStats{}, newError(op, StatusInvalidArgument, "len(packetIDs) must equal len(packets)")
	}
	countC, okCount := intToUint32(len(packetIDs))
	if !okCount {
		return nil, FountainDecodeStats{}, newError(op, StatusInvalidSize, "packet count exceeds uint32")
	}
	kInt, okK := uint32ToInt(k)
	if !okK {
		return nil, FountainDecodeStats{}, newError(op, StatusInvalidSize, "K overflows platform int")
	}

	if len(packetIDs) == 0 {
		cfgPtr, cfgLen := fountainConfigRange(cfg)
		scPtr, scLen := bytesRange(scratch)
		if byteRangesOverlap(cfgPtr, cfgLen, scPtr, scLen) {
			return nil, FountainDecodeStats{}, newError(op, StatusInvalidArgument, "cfg overlaps scratch")
		}
		runtime.KeepAlive(cfg)
		runtime.KeepAlive(scratch)
		return nil, FountainDecodeStats{}, newError(op, StatusNeedMorePackets, "no packets provided")
	}
	maxWireInt, okWire := sizeToInt(C.serval_fountain_max_repair_wire_bytes(sC))
	if !okWire || maxWireInt == 0 {
		return nil, FountainDecodeStats{}, newError(op, StatusInvalidSize, "invalid packet wire size")
	}
	if err := validateFountainPacketRowsLocked(op, C.uint32_t(k), sC, packetBytes, maxWireInt, packetIDs, packets); err != nil {
		return nil, FountainDecodeStats{}, err
	}
	if err := validateStatelessScatterScratchAndOverlap(op, k, sC, countC, cfg, packetIDs, packets, nil, poolPtr, scratch); err != nil {
		return nil, FountainDecodeStats{}, err
	}
	if len(packets) < kInt {
		return nil, FountainDecodeStats{}, shortBlockError(op, packetIDs)
	}
	if err := preflightAlloc(op,
		allocPart{kInt, uintptr(packetBytes)},
		allocPart{kInt, unsafe.Sizeof([]byte(nil))},
		allocPart{len(packets), uintptr(maxWireInt)},
		allocPart{len(packets), unsafe.Sizeof(C.size_t(0))},
	); err != nil {
		return nil, FountainDecodeStats{}, err
	}
	flat := make([]byte, kInt*packetBytes)
	stats, err := fountainDecodeBlockFlatValidated(op, k, sC, packetBytes, maxWireInt, cfg, packetIDs, packets, countC, flat, poolPtr, scratch)
	if err != nil {
		return nil, FountainDecodeStats{}, err
	}
	return sliceFixedSlab(flat, kInt, packetBytes), stats, nil
}

// Layout-dependent C bridge entry helpers. In production builds
// recordLayoutBridgeCall() compiles to an inline no-op (zero global atomic
// contention); with -tags serval_test_hooks it counts calls for ABI-gate tests.
func cBridgeFountainEncoderCreateEx(
	k C.uint32_t,
	s C.size_t,
	cfg *C.serval_fountain_config_t,
	policy C.serval_fountain_cache_policy_t,
	incRebase C.int,
	pool *C.serval_thread_pool_t,
	out **C.serval_fountain_encoder_t,
) C.serval_status_t {
	recordLayoutBridgeCall()
	return C.serval_fountain_encoder_create_ex(k, s, cfg, policy, incRebase, pool, out)
}

func cBridgeFountainDecoderCreate(
	k C.uint32_t,
	s C.size_t,
	cfg *C.serval_fountain_config_t,
	out **C.serval_fountain_decoder_t,
) C.serval_status_t {
	recordLayoutBridgeCall()
	return C.serval_fountain_decoder_create(k, s, cfg, out)
}

func cBridgeFountainDecoderCreateWithPool(
	k C.uint32_t,
	s C.size_t,
	cfg *C.serval_fountain_config_t,
	pool *C.serval_thread_pool_t,
	out **C.serval_fountain_decoder_t,
) C.serval_status_t {
	recordLayoutBridgeCall()
	return C.serval_fountain_decoder_create_with_pool(k, s, cfg, pool, out)
}

func cBridgeFountainEncoderReset(
	ptr *C.serval_fountain_encoder_t,
	k C.uint32_t,
	s C.size_t,
	cfg *C.serval_fountain_config_t,
) C.serval_status_t {
	recordLayoutBridgeCall()
	return C.serval_fountain_encoder_reset(ptr, k, s, cfg)
}

func cBridgeFountainEncoderResetWithPolicy(
	ptr *C.serval_fountain_encoder_t,
	k C.uint32_t,
	s C.size_t,
	cfg *C.serval_fountain_config_t,
	policy C.serval_fountain_cache_policy_t,
) C.serval_status_t {
	recordLayoutBridgeCall()
	return C.serval_fountain_encoder_reset_with_policy(ptr, k, s, cfg, policy)
}

func cBridgeFountainEncoderResetEx(
	ptr *C.serval_fountain_encoder_t,
	k C.uint32_t,
	s C.size_t,
	cfg *C.serval_fountain_config_t,
	policy C.serval_fountain_cache_policy_t,
	incRebase C.int,
) C.serval_status_t {
	recordLayoutBridgeCall()
	return C.serval_fountain_encoder_reset_ex(ptr, k, s, cfg, policy, incRebase)
}

func cBridgeFountainDecoderReset(
	ptr *C.serval_fountain_decoder_t,
	k C.uint32_t,
	s C.size_t,
	cfg *C.serval_fountain_config_t,
) C.serval_status_t {
	recordLayoutBridgeCall()
	return C.serval_fountain_decoder_reset(ptr, k, s, cfg)
}

func cBridgeFountainDecoderLastStats(
	ptr *C.serval_fountain_decoder_t,
	out *C.serval_fountain_decode_stats_t,
) C.serval_status_t {
	recordLayoutBridgeCall()
	return C.serval_fountain_decoder_last_stats(ptr, out)
}

func cBridgeFountainDecodeBlockScratchBytes(
	k C.uint32_t,
	s C.size_t,
	packetCount C.uint32_t,
	hasCfg C.int,
	cfgVal C.serval_fountain_config_t,
	maxThreads C.uint32_t,
) C.size_t {
	recordLayoutBridgeCall()
	return C.serval_go_fountain_decode_block_scratch_bytes_val(
		k, s, packetCount, hasCfg, cfgVal, maxThreads)
}

func cBridgeFountainDecodeBlockContiguous(
	k C.uint32_t,
	s C.size_t,
	hasCfg C.int,
	cfgVal C.serval_fountain_config_t,
	packetIDs *C.uint32_t,
	packetsData *C.uint8_t,
	packetsBytes C.size_t,
	inRowStride C.size_t,
	packetLens *C.size_t,
	packetCount C.uint32_t,
	outData *C.uint8_t,
	outBytes C.size_t,
	outRowStride C.size_t,
	pool *C.serval_thread_pool_t,
	scratch unsafe.Pointer,
	scratchBytes C.size_t,
) C.serval_go_fountain_decode_result_t {
	recordLayoutBridgeCall()
	return C.serval_go_fountain_decode_block_contiguous_val(
		k, s, hasCfg, cfgVal, packetIDs, packetsData, packetsBytes, inRowStride, packetLens,
		packetCount, outData, outBytes, outRowStride, pool, scratch, scratchBytes)
}

func cBridgeFountainConfigDefault(dst *C.serval_fountain_config_t) {
	recordLayoutBridgeCall()
	C.serval_fountain_config_default(dst)
}

func cBridgeFountainHeaderSerialize(in *C.serval_fountain_packet_header_t, dst []byte) C.serval_status_t {
	recordLayoutBridgeCall()
	st := C.serval_fountain_header_serialize(in, bytePtr(dst), C.size_t(len(dst)))
	runtime.KeepAlive(dst)
	return st
}

func cBridgeFountainHeaderDeserialize(src []byte, out *C.serval_fountain_packet_header_t) C.serval_status_t {
	recordLayoutBridgeCall()
	st := C.serval_fountain_header_deserialize(bytePtr(src), C.size_t(len(src)), out)
	runtime.KeepAlive(src)
	return st
}

// Internal ABI-gated C-parity helpers used by serval_test.go to verify zero drift against serval_c.h.
func cDefaultFountainConfig() (FountainConfig, error) {
	if err := ensureABI(); err != nil {
		return FountainConfig{}, err
	}
	var cCfg C.serval_fountain_config_t
	cBridgeFountainConfigDefault(&cCfg)
	return FountainConfig{
		DirectCauchyMaxErasures:     uint32(cCfg.direct_cauchy_max_erasures),
		ResidualFastpathMaxErasures: uint32(cCfg.residual_fastpath_max_erasures),
		DenseBlockMinPackets:        uint32(cCfg.dense_block_min_packets),
		SparseDirectMaxCount:        uint32(cCfg.sparse_direct_max_count),
		SingleEmitCacheRows:         uint32(cCfg.single_emit_cache_rows),
		NumThreads:                  uint32(cCfg.num_threads),
	}, nil
}

func cRoundTripFountainHeader(h FountainPacketHeader) ([FountainHeaderBytes]byte, FountainPacketHeader, error) {
	var wire [FountainHeaderBytes]byte
	if err := ensureABI(); err != nil {
		return wire, FountainPacketHeader{}, err
	}
	cIn := C.serval_fountain_packet_header_t{
		block_id:      C.uint32_t(h.BlockID),
		packet_id:     C.uint32_t(h.PacketID),
		k:             C.uint32_t(h.K),
		payload_bytes: C.uint32_t(h.PayloadBytes),
	}
	if st := cBridgeFountainHeaderSerialize(&cIn, wire[:]); st != C.SERVAL_STATUS_OK {
		return wire, FountainPacketHeader{}, statusToError("cSerializeFountainHeader", st)
	}
	var cOut C.serval_fountain_packet_header_t
	if st := cBridgeFountainHeaderDeserialize(wire[:], &cOut); st != C.SERVAL_STATUS_OK {
		return wire, FountainPacketHeader{}, statusToError("cDeserializeFountainHeader", st)
	}
	return wire, FountainPacketHeader{
		BlockID:      uint32(cOut.block_id),
		PacketID:     uint32(cOut.packet_id),
		K:            uint32(cOut.k),
		PayloadBytes: uint32(cOut.payload_bytes),
	}, nil
}
