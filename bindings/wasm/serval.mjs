// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Freestanding zero-import, zero-copy ESM wrapper for Serval WebAssembly (SIMD128 & Scalar).
// Works in modern browsers, Web Workers, Deno, Bun, and Node.js V8 with zero Emscripten glue
// and zero SharedArrayBuffer requirement.

export const SERVAL_STATUS = Object.freeze({
  OK: 0,
  DEFERRED: 1,
  DUPLICATE: 2,
  DEPENDENT: 3,
  EXPIRED: 4,
  INVALID: -1,
  SIZE: -2,
  OVERFLOW: -3,
  MODE: -4,
  INCONSISTENT: -5,
  UNSUPPORTED: -6,
  EXHAUSTED: -7,
  NO_MEMORY: -8,
  EMPTY: -9,
  DRAIN: -10,
});

export const SERVAL_ISA = Object.freeze({
  AUTO: 0,
  SCALAR: 1,
  NEON: 2,
  SSSE3: 3,
  AVX128: 4,
  AVX2: 5,
  AVX2_GFNI: 6,
  AVX512: 7,
  AVX512_GFNI: 8,
  WASM_SIMD128: 9,
});

export const SERVAL_MODE = Object.freeze({
  AUTO: 0,
  GENERAL: 1,
  TINY: 2,
  PRIORITY: 3,
  PRIORITY_8: 4,
  PRIORITY_16: 5,
});

export const SERVAL_FRAMING = Object.freeze({
  VARLEN: 0,
  FIXED_SIZE: 1,
});

export const SERVAL_PRIORITY = Object.freeze({
  HIGH: 0,
  MED: 1,
  LOW: 2,
});

export const SERVAL_SCOPE = Object.freeze({
  NORMAL: 0,
  HIGH_ONLY: 1,
  HIGH_MED: 2,
  ALL: 3,
  TAIL: 4,
});

export const SERVAL_NONE = 0xffffffff;
export const SERVAL_ALIGNMENT_BYTES = 64;

const TEXT_DEC = new TextDecoder("utf-8");

function readCString(u8, ptr) {
  if (!ptr) return "";
  let end = ptr;
  while (u8[end] !== 0) end++;
  return TEXT_DEC.decode(u8.subarray(ptr, end));
}

function writeStreamParams(dv, u8, ptr, params = {}) {
  u8.fill(0, ptr, ptr + 56);
  const epoch = BigInt(params.epoch ?? 0);
  dv.setBigUint64(ptr + 0, epoch, true);
  dv.setUint32(ptr + 8, params.windowPackets ?? 128, true);
  dv.setUint32(ptr + 12, params.maxPacketBytes ?? 1408, true);
  dv.setUint32(ptr + 16, params.mode ?? SERVAL_MODE.AUTO, true);
  dv.setUint32(ptr + 20, params.framing ?? SERVAL_FRAMING.VARLEN, true);
  if (params.codeSeed) {
    if (params.codeSeed.length !== 32) {
      throw new RangeError("codeSeed must be a 32-byte Uint8Array");
    }
    u8.set(params.codeSeed, ptr + 24);
  }
}

function writeDecoderLimits(dv, u8, ptr, limits = {}) {
  u8.fill(0, ptr, ptr + 24);
  dv.setUint32(ptr + 0, limits.maxActiveErasures ?? 0, true);
  dv.setUint32(ptr + 4, limits.reorderPackets ?? 0, true);
  dv.setUint32(ptr + 8, limits.pendingRepairs ?? 0, true);
  dv.setUint32(ptr + 12, limits.isa ?? SERVAL_ISA.AUTO, true);
  dv.setUint32(ptr + 16, 0, true); // on_recovered = NULL
  dv.setUint32(ptr + 20, 0, true); // user_context = NULL
}

function readPlan(dv, ptr) {
  return {
    encoderWorkspaceBytes: dv.getUint32(ptr + 0, true),
    decoderWorkspaceBytes: dv.getUint32(ptr + 4, true),
    maxRepairBytes: dv.getUint32(ptr + 8, true),
    windowPackets: dv.getUint32(ptr + 12, true),
    maxPacketBytes: dv.getUint32(ptr + 16, true),
    resolvedMode: dv.getUint32(ptr + 20, true),
    framing: dv.getUint32(ptr + 24, true),
    maxActiveErasures: dv.getUint32(ptr + 28, true),
    reorderPackets: dv.getUint32(ptr + 32, true),
    pendingRepairs: dv.getUint32(ptr + 36, true),
    resolvedIsa: dv.getUint32(ptr + 40, true),
  };
}

export class ServalWasmModule {
  constructor(instance, module) {
    this.instance = instance;
    this.module = module;
    this.exports = instance.exports;
    if (typeof this.exports._initialize === "function") {
      this.exports._initialize();
    }
    this._buf = null;
    this._u8 = null;
    this._dv = null;
    this._refreshViews();
  }

  _refreshViews() {
    const buf = this.exports.memory.buffer;
    if (buf !== this._buf) {
      this._buf = buf;
      this._u8 = new Uint8Array(buf);
      this._dv = new DataView(buf);
    }
  }

  get memoryBuffer() {
    this._refreshViews();
    return this._buf;
  }

  get heapU8() {
    this._refreshViews();
    return this._u8;
  }

  get dataView() {
    this._refreshViews();
    return this._dv;
  }

  view(ptr, len) {
    this._refreshViews();
    return this._u8.subarray(ptr, ptr + len);
  }

  allocAligned(bytes, align = SERVAL_ALIGNMENT_BYTES) {
    const extra = align - 1;
    const raw = this.exports.malloc(bytes + extra) >>> 0;
    if (raw === 0) {
      throw new Error(`Serval WASM malloc(${bytes + extra}) failed`);
    }
    const aligned = (raw + extra) & ~extra;
    return { raw, aligned, bytes };
  }

  freeAligned(block) {
    if (block && block.raw) {
      this.exports.free(block.raw);
      block.raw = 0;
      block.aligned = 0;
    }
  }

  version() {
    const ptr = this.exports.serval_version() >>> 0;
    return readCString(this.heapU8, ptr);
  }

  statusString(status) {
    const ptr = this.exports.serval_status_string(status | 0) >>> 0;
    return readCString(this.heapU8, ptr);
  }

  activeIsa() {
    return this.exports.serval_active_isa() >>> 0;
  }

  isaSupported(isa) {
    return this.exports.serval_isa_supported(isa >>> 0) === 1;
  }

  plan(params = {}, limits = null) {
    // 56 (params) + 24 (limits) + 48 (plan) = 128 B scratch
    const blk = this.allocAligned(128, 8);
    try {
      const pPtr = blk.aligned;
      const lPtr = limits ? pPtr + 56 : 0;
      const outPtr = pPtr + 80;
      writeStreamParams(this.dataView, this.heapU8, pPtr, params);
      if (limits) {
        writeDecoderLimits(this.dataView, this.heapU8, lPtr, limits);
      }
      const st = this.exports.serval_plan(pPtr, lPtr, outPtr) | 0;
      if (st !== SERVAL_STATUS.OK) {
        throw new Error(`serval_plan failed: ${this.statusString(st)} (${st})`);
      }
      return readPlan(this.dataView, outPtr);
    } finally {
      this.freeAligned(blk);
    }
  }

  createEncoder(params = {}, isa = SERVAL_ISA.AUTO, maxBatch = 32) {
    return new ServalEncoder(this, params, isa, maxBatch);
  }

  createDecoder(params = {}, limits = {}, maxBatch = 32) {
    return new ServalDecoder(this, params, limits, maxBatch);
  }
}

export async function loadServalWasm(source) {
  let bytes;
  if (source instanceof Uint8Array || source instanceof ArrayBuffer) {
    bytes = source;
  } else if (typeof Response !== "undefined" && source instanceof Response) {
    bytes = await source.arrayBuffer();
  } else if (typeof source === "string" || source instanceof URL) {
    if (typeof process !== "undefined" && process.versions?.node) {
      const { readFile } = await import("node:fs/promises");
      bytes = await readFile(source);
    } else {
      const resp = await fetch(source);
      if (!resp.ok) throw new Error(`Failed to fetch ${source}: ${resp.status}`);
      bytes = await resp.arrayBuffer();
    }
  } else {
    throw new TypeError("loadServalWasm expected path, URL, Response, ArrayBuffer, or Uint8Array");
  }
  const mod = await WebAssembly.compile(bytes);
  const inst = await WebAssembly.instantiate(mod, {});
  return new ServalWasmModule(inst, mod);
}

export class ServalEncoder {
  constructor(wasm, params = {}, isa = SERVAL_ISA.AUTO, maxBatch = 32) {
    this.wasm = wasm;
    this.plan = wasm.plan(params, { isa });
    this.maxBatch = Math.max(1, maxBatch | 0);

    // Pre-allocate workspace + zero-hot-alloc staging arena once!
    // Scratch layout:
    //   [0..56)     serval_stream_params_t
    //   [56..64)    serval_encoder_t* out_enc + pad
    //   [64..72)    uint64_t out_seq
    //   [72..88)    serval_frame_t out_frame (16 B, 8-aligned)
    //   [88..100)   serval_request_t req (12 B)
    //   [100..104)  size_t out_emitted (4 B)
    //   [104..104 + 8*B)   serval_mut_span_t[B]
    //   [.. + 16*B)        serval_frame_t[B]
    const metaBytes = 112 + this.maxBatch * (8 + 16);
    const srcCap = Math.max(64, this.plan.maxPacketBytes);
    const repCap = Math.max(64, this.plan.maxRepairBytes);
    const arenaBytes = metaBytes + srcCap + repCap * this.maxBatch;

    this._wsBlk = wasm.allocAligned(this.plan.encoderWorkspaceBytes, SERVAL_ALIGNMENT_BYTES);
    this._arenaBlk = wasm.allocAligned(arenaBytes, SERVAL_ALIGNMENT_BYTES);

    const base = this._arenaBlk.aligned;
    this._paramsPtr = base;
    this._handleSlotPtr = base + 56;
    this._seqPtr = base + 64;
    this._framePtr = base + 72;
    this._reqPtr = base + 88;
    this._emittedPtr = base + 100;
    this._spansPtr = base + 112;
    this._framesPtr = this._spansPtr + this.maxBatch * 8;
    this._srcPtr = this._framesPtr + this.maxBatch * 16;
    this._repPtr = this._srcPtr + srcCap;
    this._srcCap = srcCap;
    this._repCap = repCap;

    writeStreamParams(wasm.dataView, wasm.heapU8, this._paramsPtr, params);
    const st =
      wasm.exports.serval_encoder_create(
        this._paramsPtr,
        isa >>> 0,
        this._wsBlk.aligned,
        this.plan.encoderWorkspaceBytes,
        this._handleSlotPtr
      ) | 0;
    if (st !== SERVAL_STATUS.OK) {
      const msg = wasm.statusString(st);
      this.destroy();
      throw new Error(`serval_encoder_create failed: ${msg} (${st})`);
    }
    this.ptr = wasm.dataView.getUint32(this._handleSlotPtr, true);
  }

  /** Zero-copy writable view into WASM linear memory for staging the next source payload. */
  sourceView(bytes = this._srcCap) {
    if (bytes > this._srcCap) throw new RangeError("bytes exceeds maxPacketBytes");
    return this.wasm.view(this._srcPtr, bytes);
  }

  /** Add source already written into `sourceView(bytes)`. Zero JS/WASM copy! */
  addSourceInPlace(bytes, priority = SERVAL_PRIORITY.HIGH) {
    const st =
      this.wasm.exports.serval_encoder_add_source(
        this.ptr,
        this._srcPtr,
        bytes >>> 0,
        priority >>> 0,
        this._seqPtr
      ) | 0;
    if (st < 0) {
      throw new Error(`serval_encoder_add_source failed: ${this.wasm.statusString(st)} (${st})`);
    }
    return this.wasm.dataView.getBigUint64(this._seqPtr, true);
  }

  addSource(payload, priority = SERVAL_PRIORITY.HIGH) {
    const len = payload.byteLength;
    if (len > this._srcCap) throw new RangeError("payload exceeds maxPacketBytes");
    if (len > 0) {
      this.wasm.heapU8.set(payload, this._srcPtr);
    }
    return this.addSourceInPlace(len, priority);
  }

  _prepareRequest(request) {
    if (!request) return 0;
    const dv = this.wasm.dataView;
    dv.setUint32(this._reqPtr + 0, request.scope ?? SERVAL_SCOPE.NORMAL, true);
    dv.setUint32(this._reqPtr + 4, request.span ?? 0, true);
    dv.setUint32(this._reqPtr + 8, request.maxSourceBytes ?? 0, true);
    return this._reqPtr;
  }

  /**
   * Emit one repair packet directly into the pre-allocated WASM buffer and return a zero-copy
   * `Uint8Array` view (`wire`) + `{end, bytes, flags}` without copying out of WASM memory.
   */
  emitRepairView(request = null) {
    const reqPtr = this._prepareRequest(request);
    const st =
      this.wasm.exports.serval_encoder_emit_repair(
        this.ptr,
        reqPtr,
        this._repPtr,
        this._repCap,
        this._framePtr
      ) | 0;
    if (st < 0) {
      throw new Error(`serval_encoder_emit_repair failed: ${this.wasm.statusString(st)} (${st})`);
    }
    const dv = this.wasm.dataView;
    const end = dv.getBigUint64(this._framePtr + 0, true);
    const bytes = dv.getUint32(this._framePtr + 8, true);
    const flags = dv.getUint32(this._framePtr + 12, true);
    return {
      wire: this.wasm.view(this._repPtr, bytes),
      end,
      bytes,
      flags,
    };
  }

  emitRepairCopy(request = null) {
    const res = this.emitRepairView(request);
    return {
      wire: res.wire.slice(),
      end: res.end,
      bytes: res.bytes,
      flags: res.flags,
    };
  }

  emitRepairBatchViews(count, request = null) {
    if (count < 0 || count > this.maxBatch) {
      throw new RangeError(`count (${count}) exceeds maxBatch (${this.maxBatch})`);
    }
    const dv = this.wasm.dataView;
    for (let i = 0; i < count; i++) {
      dv.setUint32(this._spansPtr + i * 8 + 0, this._repPtr + i * this._repCap, true);
      dv.setUint32(this._spansPtr + i * 8 + 4, this._repCap, true);
    }
    const reqPtr = this._prepareRequest(request);
    const st =
      this.wasm.exports.serval_encoder_emit_repair_batch(
        this.ptr,
        reqPtr,
        this._spansPtr,
        count >>> 0,
        this._framesPtr,
        this._emittedPtr
      ) | 0;
    if (st < 0) {
      throw new Error(`serval_encoder_emit_repair_batch failed: ${this.wasm.statusString(st)} (${st})`);
    }
    const emitted = this.wasm.dataView.getUint32(this._emittedPtr, true);
    const out = new Array(emitted);
    const dv2 = this.wasm.dataView;
    for (let i = 0; i < emitted; i++) {
      const fOff = this._framesPtr + i * 16;
      const bytes = dv2.getUint32(fOff + 8, true);
      out[i] = {
        wire: this.wasm.view(this._repPtr + i * this._repCap, bytes),
        end: dv2.getBigUint64(fOff + 0, true),
        bytes,
        flags: dv2.getUint32(fOff + 12, true),
      };
    }
    return out;
  }

  reset(epoch = 0n) {
    const st = this.wasm.exports.serval_encoder_reset(this.ptr, BigInt(epoch)) | 0;
    if (st !== SERVAL_STATUS.OK) {
      throw new Error(`serval_encoder_reset failed: ${this.wasm.statusString(st)} (${st})`);
    }
  }

  destroy() {
    if (this.ptr) {
      this.wasm.exports.serval_encoder_destroy(this.ptr);
      this.ptr = 0;
    }
    this.wasm.freeAligned(this._arenaBlk);
    this.wasm.freeAligned(this._wsBlk);
  }
}

export class ServalDecoder {
  constructor(wasm, params = {}, limits = {}, maxBatch = 32) {
    this.wasm = wasm;
    this.plan = wasm.plan(params, limits);
    this.maxBatch = Math.max(1, maxBatch | 0);

    // Scratch layout:
    //   [0..56)     serval_stream_params_t
    //   [56..80)    serval_decoder_limits_t
    //   [80..88)    serval_decoder_t* out_dec + pad
    //   [88..104)   serval_packet_t out_pkt (16 B, 8-aligned)
    //   [104..160)  serval_stats_t out_stats (56 B, 8-aligned)
    //   [160..168)  size_t out_consumed + pad
    //   [168..168 + 8*B)   serval_span_t[B]
    //   [.. + 4*B)         serval_status_t[B]
    const metaBytes = 176 + this.maxBatch * 12;
    const srcCap = Math.max(64, this.plan.maxPacketBytes);
    const repCap = Math.max(64, this.plan.maxRepairBytes);
    const arenaBytes = metaBytes + srcCap * 2 + repCap * this.maxBatch;

    this._wsBlk = wasm.allocAligned(this.plan.decoderWorkspaceBytes, SERVAL_ALIGNMENT_BYTES);
    this._arenaBlk = wasm.allocAligned(arenaBytes, SERVAL_ALIGNMENT_BYTES);

    const base = this._arenaBlk.aligned;
    this._paramsPtr = base;
    this._limitsPtr = base + 56;
    this._handleSlotPtr = base + 80;
    this._pktPtr = base + 88;
    this._statsPtr = base + 104;
    this._consumedPtr = base + 160;
    this._spansPtr = base + 168;
    this._statusesPtr = this._spansPtr + this.maxBatch * 8;
    this._srcPtr = this._statusesPtr + this.maxBatch * 4;
    this._popPtr = this._srcPtr + srcCap;
    this._repPtr = this._popPtr + srcCap;
    this._srcCap = srcCap;
    this._repCap = repCap;

    writeStreamParams(wasm.dataView, wasm.heapU8, this._paramsPtr, params);
    writeDecoderLimits(wasm.dataView, wasm.heapU8, this._limitsPtr, limits);
    const st =
      wasm.exports.serval_decoder_create(
        this._paramsPtr,
        this._limitsPtr,
        this._wsBlk.aligned,
        this.plan.decoderWorkspaceBytes,
        this._handleSlotPtr
      ) | 0;
    if (st !== SERVAL_STATUS.OK) {
      const msg = wasm.statusString(st);
      this.destroy();
      throw new Error(`serval_decoder_create failed: ${msg} (${st})`);
    }
    this.ptr = wasm.dataView.getUint32(this._handleSlotPtr, true);
  }

  sourceView(bytes = this._srcCap) {
    if (bytes > this._srcCap) throw new RangeError("bytes exceeds maxPacketBytes");
    return this.wasm.view(this._srcPtr, bytes);
  }

  repairView(bytes = this._repCap, slot = 0) {
    if (slot < 0 || slot >= this.maxBatch) throw new RangeError("invalid batch slot");
    if (bytes > this._repCap) throw new RangeError("bytes exceeds maxRepairBytes");
    return this.wasm.view(this._repPtr + slot * this._repCap, bytes);
  }

  addSourceInPlace(seq, bytes, priority = SERVAL_PRIORITY.HIGH) {
    return (
      this.wasm.exports.serval_decoder_add_source(
        this.ptr,
        BigInt(seq),
        this._srcPtr,
        bytes >>> 0,
        priority >>> 0
      ) | 0
    );
  }

  addSource(seq, payload, priority = SERVAL_PRIORITY.HIGH) {
    const len = payload.byteLength;
    if (len > this._srcCap) throw new RangeError("payload exceeds maxPacketBytes");
    if (len > 0) {
      this.wasm.heapU8.set(payload, this._srcPtr);
    }
    return this.addSourceInPlace(seq, len, priority);
  }

  addRepairInPlace(bytes, slot = 0) {
    return (
      this.wasm.exports.serval_decoder_add_repair(
        this.ptr,
        this._repPtr + slot * this._repCap,
        bytes >>> 0
      ) | 0
    );
  }

  addRepair(wire) {
    const len = wire.byteLength;
    if (len > this._repCap) throw new RangeError("wire exceeds maxRepairBytes");
    this.wasm.heapU8.set(wire, this._repPtr);
    return this.addRepairInPlace(len, 0);
  }

  addRepairBatch(wires) {
    const count = wires.length;
    if (count > this.maxBatch) throw new RangeError("wires.length exceeds maxBatch");
    const u8 = this.wasm.heapU8;
    const dv = this.wasm.dataView;
    for (let i = 0; i < count; i++) {
      const w = wires[i];
      if (w.byteLength > this._repCap) throw new RangeError("wire exceeds maxRepairBytes");
      const dst = this._repPtr + i * this._repCap;
      u8.set(w, dst);
      dv.setUint32(this._spansPtr + i * 8 + 0, dst, true);
      dv.setUint32(this._spansPtr + i * 8 + 4, w.byteLength, true);
    }
    const status =
      this.wasm.exports.serval_decoder_add_repair_batch(
        this.ptr,
        this._spansPtr,
        count >>> 0,
        this._statusesPtr,
        this._consumedPtr
      ) | 0;
    const dv2 = this.wasm.dataView;
    const consumed = dv2.getUint32(this._consumedPtr, true);
    const statuses = new Int32Array(count);
    for (let i = 0; i < count; i++) {
      statuses[i] = dv2.getInt32(this._statusesPtr + i * 4, true);
    }
    return { status, consumed, statuses };
  }

  peekRecovered() {
    const st = this.wasm.exports.serval_decoder_peek_recovered(this.ptr, this._pktPtr) | 0;
    if (st === SERVAL_STATUS.EMPTY) return null;
    if (st !== SERVAL_STATUS.OK) {
      throw new Error(`serval_decoder_peek_recovered failed: ${this.wasm.statusString(st)} (${st})`);
    }
    const dv = this.wasm.dataView;
    return {
      seq: dv.getBigUint64(this._pktPtr + 0, true),
      bytes: dv.getUint32(this._pktPtr + 8, true),
      priority: dv.getUint32(this._pktPtr + 12, true),
    };
  }

  /** Pop next recovered packet into internal WASM buffer and return a zero-copy `Uint8Array` view. */
  popRecoveredView() {
    const st =
      this.wasm.exports.serval_decoder_pop_recovered(
        this.ptr,
        this._popPtr,
        this._srcCap,
        this._pktPtr
      ) | 0;
    if (st === SERVAL_STATUS.EMPTY) return null;
    if (st !== SERVAL_STATUS.OK) {
      throw new Error(`serval_decoder_pop_recovered failed: ${this.wasm.statusString(st)} (${st})`);
    }
    const dv = this.wasm.dataView;
    const seq = dv.getBigUint64(this._pktPtr + 0, true);
    const bytes = dv.getUint32(this._pktPtr + 8, true);
    const priority = dv.getUint32(this._pktPtr + 12, true);
    return {
      seq,
      bytes,
      priority,
      payload: this.wasm.view(this._popPtr, bytes),
    };
  }

  popRecoveredCopy() {
    const rec = this.popRecoveredView();
    if (!rec) return null;
    return {
      seq: rec.seq,
      bytes: rec.bytes,
      priority: rec.priority,
      payload: rec.payload.slice(),
    };
  }

  flush() {
    return this.wasm.exports.serval_decoder_flush(this.ptr) | 0;
  }

  stats() {
    const st = this.wasm.exports.serval_decoder_stats(this.ptr, this._statsPtr) | 0;
    if (st !== SERVAL_STATUS.OK) {
      throw new Error(`serval_decoder_stats failed: ${this.wasm.statusString(st)} (${st})`);
    }
    const dv = this.wasm.dataView;
    const p = this._statsPtr;
    return {
      recovered: dv.getBigUint64(p + 0, true),
      dependent: dv.getBigUint64(p + 8, true),
      inconsistent: dv.getBigUint64(p + 16, true),
      expired: dv.getBigUint64(p + 24, true),
      projected: dv.getBigUint64(p + 32, true),
      pivots: dv.getUint32(p + 40, true),
      variables: dv.getUint32(p + 44, true),
      deferred: dv.getUint32(p + 48, true),
      queued: dv.getUint32(p + 52, true),
    };
  }

  reset(epoch = 0n) {
    const st = this.wasm.exports.serval_decoder_reset(this.ptr, BigInt(epoch)) | 0;
    if (st !== SERVAL_STATUS.OK) {
      throw new Error(`serval_decoder_reset failed: ${this.wasm.statusString(st)} (${st})`);
    }
  }

  destroy() {
    if (this.ptr) {
      this.wasm.exports.serval_decoder_destroy(this.ptr);
      this.ptr = 0;
    }
    this.wasm.freeAligned(this._arenaBlk);
    this.wasm.freeAligned(this._wsBlk);
  }
}
