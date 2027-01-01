// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Freestanding zero-import, zero-copy ESM wrapper for Serval WebAssembly (SIMD128 & Scalar).
// Works in modern browsers, Web Workers, Deno, Bun, and Node.js V8 with zero Emscripten glue
// and zero SharedArrayBuffer requirement.

function makeStatusError(wasm, fnName, st) {
  const err = new Error(`${fnName} failed: ${wasm.statusString(st)} (${st})`);
  err.status = st;
  return err;
}

export const SERVAL_STATUS = Object.freeze({
  OK: 0,
  DEFERRED: 1,
  DUPLICATE: 2,
  DEPENDENT: 3,
  EXPIRED: 4,
  INVALID: -1,
  SIZE: -2,
  ALIGNMENT: -3,
  CAPACITY: -4,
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

const MAX_ALLOC_BYTES = 0x7fffff00;
const MAX_BATCH_CAP = 65536;
const TEXT_DEC = new TextDecoder("utf-8");

function assertU32(val, name) {
  if (typeof val !== "number" || !Number.isInteger(val) || val < 0 || val > 0xffffffff) {
    throw new RangeError(`${name} must be an integer in [0, 0xffffffff]`);
  }
  return val >>> 0;
}

function assertI32(val, name) {
  if (typeof val !== "number" || !Number.isInteger(val) || val < -0x80000000 || val > 0x7fffffff) {
    throw new RangeError(`${name} must be a 32-bit signed integer`);
  }
  return val | 0;
}

function assertBoundedInt(val, min, max, name) {
  if (typeof val !== "number" || !Number.isSafeInteger(val) || val < min || val > max) {
    throw new RangeError(`${name} (${val}) must be an integer in [${min}, ${max}]`);
  }
  return val;
}

function assertU64(val, name) {
  if (typeof val === "bigint") {
    if (val < 0n || val > 0xffffffffffffffffn) {
      throw new RangeError(`${name} must be in [0, 2^64 - 1]`);
    }
    return val;
  }
  if (typeof val === "number") {
    if (!Number.isSafeInteger(val) || val < 0) {
      throw new RangeError(`${name} must be a non-negative safe integer or BigInt`);
    }
    return BigInt(val);
  }
  throw new TypeError(`${name} must be a number or BigInt`);
}

function isDetachedArrayBuffer(ab) {
  if (typeof ab.detached === "boolean") return ab.detached;
  try {
    new DataView(ab);
    return false;
  } catch {
    return true;
  }
}

function assertLiveU8(buf, name) {
  if (!(buf instanceof Uint8Array)) {
    throw new TypeError(`${name} must be a Uint8Array`);
  }
  if (isDetachedArrayBuffer(buf.buffer)) {
    throw new TypeError(`${name} is backed by a detached ArrayBuffer`);
  }
  return buf;
}

function readCString(u8, ptr) {
  if (!ptr) return "";
  let end = ptr;
  const lim = u8.byteLength;
  while (end < lim && u8[end] !== 0) end++;
  return TEXT_DEC.decode(u8.subarray(ptr, end));
}

function normalizeStreamParams(params, wasmBuf) {
  if (params === undefined) params = {};
  if (params === null || typeof params !== "object") {
    throw new TypeError("params must be an object");
  }
  const epoch = assertU64(params.epoch ?? 0n, "params.epoch");
  const windowPackets = assertU32(params.windowPackets ?? 128, "params.windowPackets");
  const maxPacketBytes = assertU32(params.maxPacketBytes ?? 1408, "params.maxPacketBytes");
  const mode = assertU32(params.mode ?? SERVAL_MODE.AUTO, "params.mode");
  const framing = assertU32(params.framing ?? SERVAL_FRAMING.VARLEN, "params.framing");
  let codeSeed = null;
  if (params.codeSeed !== undefined && params.codeSeed !== null) {
    const seed = assertLiveU8(params.codeSeed, "params.codeSeed");
    if (seed.byteLength !== 32) {
      throw new RangeError("codeSeed must be a 32-byte Uint8Array");
    }
    // Snapshot WASM-backed views before any allocAligned() call can trigger memory.grow!
    codeSeed = seed.buffer === wasmBuf ? seed.slice() : seed;
  }
  return { epoch, windowPackets, maxPacketBytes, mode, framing, codeSeed };
}

function normalizeDecoderLimits(limits) {
  if (limits === undefined) limits = {};
  if (limits === null || typeof limits !== "object") {
    throw new TypeError("limits must be an object");
  }
  return {
    maxActiveErasures: assertU32(limits.maxActiveErasures ?? 0, "limits.maxActiveErasures"),
    reorderPackets: assertU32(limits.reorderPackets ?? 0, "limits.reorderPackets"),
    pendingRepairs: assertU32(limits.pendingRepairs ?? 0, "limits.pendingRepairs"),
    isa: assertU32(limits.isa ?? SERVAL_ISA.AUTO, "limits.isa"),
  };
}

function writeNormalizedParams(dv, u8, ptr, norm) {
  u8.fill(0, ptr, ptr + 56);
  dv.setBigUint64(ptr + 0, norm.epoch, true);
  dv.setUint32(ptr + 8, norm.windowPackets, true);
  dv.setUint32(ptr + 12, norm.maxPacketBytes, true);
  dv.setUint32(ptr + 16, norm.mode, true);
  dv.setUint32(ptr + 20, norm.framing, true);
  if (norm.codeSeed) {
    u8.set(norm.codeSeed, ptr + 24);
  }
}

function writeNormalizedLimits(dv, u8, ptr, norm) {
  u8.fill(0, ptr, ptr + 24);
  dv.setUint32(ptr + 0, norm.maxActiveErasures, true);
  dv.setUint32(ptr + 4, norm.reorderPackets, true);
  dv.setUint32(ptr + 8, norm.pendingRepairs, true);
  dv.setUint32(ptr + 12, norm.isa, true);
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
    assertBoundedInt(ptr, 0, 0xffffffff, "ptr");
    assertBoundedInt(len, 0, 0xffffffff, "len");
    this._refreshViews();
    if (ptr + len > this._u8.byteLength) {
      throw new RangeError(`view(${ptr}, ${len}) exceeds WASM memory (${this._u8.byteLength})`);
    }
    return this._u8.subarray(ptr, ptr + len);
  }

  allocAligned(bytes, align = SERVAL_ALIGNMENT_BYTES) {
    assertBoundedInt(bytes, 0, MAX_ALLOC_BYTES, "bytes");
    if (
      typeof align !== "number" ||
      !Number.isSafeInteger(align) ||
      align < 8 ||
      align > 4096 ||
      (align & (align - 1)) !== 0
    ) {
      throw new RangeError(`align (${align}) must be a power of 2 in [8, 4096]`);
    }
    const extra = align - 1;
    if (bytes + extra > 0x7fffffff) {
      throw new RangeError(`allocAligned(${bytes}, ${align}) exceeds 2 GiB limit`);
    }
    const total = Math.max(1, bytes + extra);
    const raw = this.exports.malloc(total) >>> 0;
    if (raw === 0) {
      throw new Error(`Serval WASM malloc(${total}) failed`);
    }
    if (raw > 0xffffffff - extra) {
      this.exports.free(raw);
      throw new Error("Serval WASM malloc pointer alignment overflow");
    }
    const aligned = ((raw + extra) & ~extra) >>> 0;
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
    const code = assertI32(status, "status");
    const ptr = this.exports.serval_status_string(code) >>> 0;
    return readCString(this.heapU8, ptr);
  }

  activeIsa() {
    return this.exports.serval_active_isa() >>> 0;
  }

  isaSupported(isa) {
    const code = assertU32(isa, "isa");
    return this.exports.serval_isa_supported(code) === 1;
  }

  plan(params = {}, limits = null) {
    const normParams = normalizeStreamParams(params, this.memoryBuffer);
    const normLimits = limits === null || limits === undefined ? null : normalizeDecoderLimits(limits);
    // 56 (params) + 24 (limits) + 48 (plan) = 128 B scratch
    const blk = this.allocAligned(128, 8);
    try {
      const pPtr = blk.aligned;
      const lPtr = normLimits ? pPtr + 56 : 0;
      const outPtr = pPtr + 80;
      writeNormalizedParams(this.dataView, this.heapU8, pPtr, normParams);
      if (normLimits) {
        writeNormalizedLimits(this.dataView, this.heapU8, lPtr, normLimits);
      }
      const st = this.exports.serval_plan(pPtr, lPtr, outPtr) | 0;
      if (st !== SERVAL_STATUS.OK) {
        throw makeStatusError(this, "serval_plan", st);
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
    if (!(wasm instanceof ServalWasmModule)) {
      throw new TypeError("wasm must be a ServalWasmModule");
    }
    this.wasm = wasm;
    this.ptr = 0;
    this._wsBlk = null;
    this._arenaBlk = null;
    this._srcCap = 0;
    this._repCap = 0;
    this._srcPtr = 0;
    this._repPtr = 0;

    const isaCode = assertU32(isa, "isa");
    this.maxBatch = assertBoundedInt(maxBatch, 1, MAX_BATCH_CAP, "maxBatch");
    const normParams = normalizeStreamParams(params, wasm.memoryBuffer);
    this.plan = wasm.plan(normParams, { isa: isaCode });

    const metaBytes = 112 + this.maxBatch * (8 + 16);
    const srcCap = Math.max(64, this.plan.maxPacketBytes);
    const repCap = Math.max(64, this.plan.maxRepairBytes);
    const batchRepBytes = repCap * this.maxBatch;
    const arenaBytes = metaBytes + srcCap + batchRepBytes;
    if (
      !Number.isSafeInteger(batchRepBytes) ||
      batchRepBytes > 0x3fffffff ||
      !Number.isSafeInteger(arenaBytes) ||
      arenaBytes > MAX_ALLOC_BYTES
    ) {
      throw new RangeError(`ServalEncoder staging arena (${arenaBytes} B) exceeds limit`);
    }

    try {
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
      this._srcCap = this.plan.maxPacketBytes;
      this._repCap = this.plan.maxRepairBytes;
      this._repSlotStride = repCap;

      writeNormalizedParams(wasm.dataView, wasm.heapU8, this._paramsPtr, normParams);
      const st =
        wasm.exports.serval_encoder_create(
          this._paramsPtr,
          isaCode,
          this._wsBlk.aligned,
          this.plan.encoderWorkspaceBytes,
          this._handleSlotPtr
        ) | 0;
      if (st !== SERVAL_STATUS.OK) {
        throw makeStatusError(wasm, "serval_encoder_create", st);
      }
      this.ptr = wasm.dataView.getUint32(this._handleSlotPtr, true);
    } catch (err) {
      this.destroy();
      throw err;
    }
  }

  _ensureLive() {
    if (!this.ptr) {
      throw new Error("ServalEncoder has already been destroyed");
    }
  }

  /** Zero-copy writable view into WASM linear memory for staging the next source payload. */
  sourceView(bytes = this._srcCap) {
    this._ensureLive();
    const len = assertBoundedInt(bytes, 0, this._srcCap, "bytes");
    return this.wasm.view(this._srcPtr, len);
  }

  /** Add source already written into `sourceView(bytes)`. Zero JS/WASM copy! */
  addSourceInPlace(bytes, priority = SERVAL_PRIORITY.HIGH) {
    this._ensureLive();
    const len = assertBoundedInt(bytes, 0, this._srcCap, "bytes");
    const prio = assertU32(priority, "priority");
    const st =
      this.wasm.exports.serval_encoder_add_source(
        this.ptr,
        this._srcPtr,
        len,
        prio,
        this._seqPtr
      ) | 0;
    if (st < 0) {
      throw makeStatusError(this.wasm, "serval_encoder_add_source", st);
    }
    return this.wasm.dataView.getBigUint64(this._seqPtr, true);
  }

  addSource(payload, priority = SERVAL_PRIORITY.HIGH) {
    this._ensureLive();
    const buf = assertLiveU8(payload, "payload");
    const len = buf.byteLength;
    if (len > this._srcCap) {
      throw new RangeError(`payload (${len} B) exceeds maxPacketBytes (${this._srcCap} B)`);
    }
    const prio = assertU32(priority, "priority");
    if (len > 0) {
      this.wasm.heapU8.set(buf, this._srcPtr);
    }
    return this.addSourceInPlace(len, prio);
  }

  _prepareRequest(request) {
    if (request === null || request === undefined) return 0;
    if (typeof request !== "object") {
      throw new TypeError("request must be an object or null");
    }
    const scope = assertU32(request.scope ?? SERVAL_SCOPE.NORMAL, "request.scope");
    const span = assertU32(request.span ?? 0, "request.span");
    const maxSourceBytes = assertU32(request.maxSourceBytes ?? 0, "request.maxSourceBytes");
    const dv = this.wasm.dataView;
    dv.setUint32(this._reqPtr + 0, scope, true);
    dv.setUint32(this._reqPtr + 4, span, true);
    dv.setUint32(this._reqPtr + 8, maxSourceBytes, true);
    return this._reqPtr;
  }

  /**
   * Emit one repair packet directly into the pre-allocated WASM buffer and return a zero-copy
   * `Uint8Array` view (`wire`) + `{end, bytes, flags}` without copying out of WASM memory.
   */
  emitRepairView(request = null) {
    this._ensureLive();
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
      throw makeStatusError(this.wasm, "serval_encoder_emit_repair", st);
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
    this._ensureLive();
    const res = this.emitRepairView(request);
    return {
      wire: res.wire.slice(),
      end: res.end,
      bytes: res.bytes,
      flags: res.flags,
    };
  }

  emitRepairBatchViews(count, request = null) {
    this._ensureLive();
    const n = assertBoundedInt(count, 0, this.maxBatch, "count");
    const reqPtr = this._prepareRequest(request);
    const dv = this.wasm.dataView;
    dv.setUint32(this._emittedPtr, 0, true);
    for (let i = 0; i < n; i++) {
      dv.setUint32(this._spansPtr + i * 8 + 0, this._repPtr + i * this._repSlotStride, true);
      dv.setUint32(this._spansPtr + i * 8 + 4, this._repCap, true);
    }
    const st =
      this.wasm.exports.serval_encoder_emit_repair_batch(
        this.ptr,
        reqPtr,
        this._spansPtr,
        n,
        this._framesPtr,
        this._emittedPtr
      ) | 0;
    const dv2 = this.wasm.dataView;
    const rawEmitted = dv2.getUint32(this._emittedPtr, true);
    const emitted = Math.min(rawEmitted, n);
    const out = new Array(emitted);
    for (let i = 0; i < emitted; i++) {
      const fOff = this._framesPtr + i * 16;
      const bytes = dv2.getUint32(fOff + 8, true);
      out[i] = {
        wire: this.wasm.view(this._repPtr + i * this._repSlotStride, bytes),
        end: dv2.getBigUint64(fOff + 0, true),
        bytes,
        flags: dv2.getUint32(fOff + 12, true),
      };
    }
    if (st < 0) {
      const err = new Error(
        `serval_encoder_emit_repair_batch failed: ${this.wasm.statusString(st)} (${st})`
      );
      err.status = st;
      err.emitted = emitted;
      err.frames = out;
      throw err;
    }
    return out;
  }

  reset(epoch = 0n) {
    this._ensureLive();
    const ep = assertU64(epoch, "epoch");
    const st = this.wasm.exports.serval_encoder_reset(this.ptr, ep) | 0;
    if (st !== SERVAL_STATUS.OK) {
      throw makeStatusError(this.wasm, "serval_encoder_reset", st);
    }
  }

  destroy() {
    if (this.ptr) {
      this.wasm.exports.serval_encoder_destroy(this.ptr);
      this.ptr = 0;
    }
    this.wasm.freeAligned(this._arenaBlk);
    this.wasm.freeAligned(this._wsBlk);
    this._arenaBlk = null;
    this._wsBlk = null;
    this._paramsPtr = 0;
    this._handleSlotPtr = 0;
    this._seqPtr = 0;
    this._framePtr = 0;
    this._reqPtr = 0;
    this._emittedPtr = 0;
    this._spansPtr = 0;
    this._framesPtr = 0;
    this._srcPtr = 0;
    this._repPtr = 0;
    this._srcCap = 0;
    this._repCap = 0;
    this._repSlotStride = 0;
  }
}

export class ServalDecoder {
  constructor(wasm, params = {}, limits = {}, maxBatch = 32) {
    if (!(wasm instanceof ServalWasmModule)) {
      throw new TypeError("wasm must be a ServalWasmModule");
    }
    this.wasm = wasm;
    this.ptr = 0;
    this._wsBlk = null;
    this._arenaBlk = null;
    this._srcCap = 0;
    this._repCap = 0;
    this._srcPtr = 0;
    this._popPtr = 0;
    this._repPtr = 0;

    this.maxBatch = assertBoundedInt(maxBatch, 1, MAX_BATCH_CAP, "maxBatch");
    const normParams = normalizeStreamParams(params, wasm.memoryBuffer);
    const normLimits = normalizeDecoderLimits(limits);
    this.plan = wasm.plan(normParams, normLimits);

    const metaBytes = 176 + this.maxBatch * 12;
    const srcStride = Math.max(64, this.plan.maxPacketBytes);
    const repStride = Math.max(64, this.plan.maxRepairBytes);
    const batchRepBytes = repStride * this.maxBatch;
    const arenaBytes = metaBytes + srcStride * 2 + batchRepBytes;
    if (
      !Number.isSafeInteger(batchRepBytes) ||
      batchRepBytes > 0x3fffffff ||
      !Number.isSafeInteger(arenaBytes) ||
      arenaBytes > MAX_ALLOC_BYTES
    ) {
      throw new RangeError(`ServalDecoder staging arena (${arenaBytes} B) exceeds limit`);
    }

    try {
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
      this._popPtr = this._srcPtr + srcStride;
      this._repPtr = this._popPtr + srcStride;
      this._srcCap = this.plan.maxPacketBytes;
      this._repCap = this.plan.maxRepairBytes;
      this._repSlotStride = repStride;

      writeNormalizedParams(wasm.dataView, wasm.heapU8, this._paramsPtr, normParams);
      writeNormalizedLimits(wasm.dataView, wasm.heapU8, this._limitsPtr, normLimits);
      const st =
        wasm.exports.serval_decoder_create(
          this._paramsPtr,
          this._limitsPtr,
          this._wsBlk.aligned,
          this.plan.decoderWorkspaceBytes,
          this._handleSlotPtr
        ) | 0;
      if (st !== SERVAL_STATUS.OK) {
        throw makeStatusError(wasm, "serval_decoder_create", st);
      }
      this.ptr = wasm.dataView.getUint32(this._handleSlotPtr, true);
    } catch (err) {
      this.destroy();
      throw err;
    }
  }

  _ensureLive() {
    if (!this.ptr) {
      throw new Error("ServalDecoder has already been destroyed");
    }
  }

  sourceView(bytes = this._srcCap) {
    this._ensureLive();
    const len = assertBoundedInt(bytes, 0, this._srcCap, "bytes");
    return this.wasm.view(this._srcPtr, len);
  }

  repairView(bytes = this._repCap, slot = 0) {
    this._ensureLive();
    const slotIdx = assertBoundedInt(slot, 0, this.maxBatch - 1, "slot");
    const len = assertBoundedInt(bytes, 0, this._repCap, "bytes");
    return this.wasm.view(this._repPtr + slotIdx * this._repSlotStride, len);
  }

  addSourceInPlace(seq, bytes, priority = SERVAL_PRIORITY.HIGH) {
    this._ensureLive();
    const seqBig = assertU64(seq, "seq");
    const len = assertBoundedInt(bytes, 0, this._srcCap, "bytes");
    const prio = assertU32(priority, "priority");
    return (
      this.wasm.exports.serval_decoder_add_source(
        this.ptr,
        seqBig,
        this._srcPtr,
        len,
        prio
      ) | 0
    );
  }

  addSource(seq, payload, priority = SERVAL_PRIORITY.HIGH) {
    this._ensureLive();
    const seqBig = assertU64(seq, "seq");
    const buf = assertLiveU8(payload, "payload");
    const len = buf.byteLength;
    if (len > this._srcCap) {
      throw new RangeError(`payload (${len} B) exceeds maxPacketBytes (${this._srcCap} B)`);
    }
    const prio = assertU32(priority, "priority");
    if (len > 0) {
      this.wasm.heapU8.set(buf, this._srcPtr);
    }
    return this.addSourceInPlace(seqBig, len, prio);
  }

  addRepairInPlace(bytes, slot = 0) {
    this._ensureLive();
    const slotIdx = assertBoundedInt(slot, 0, this.maxBatch - 1, "slot");
    const len = assertBoundedInt(bytes, 0, this._repCap, "bytes");
    return (
      this.wasm.exports.serval_decoder_add_repair(
        this.ptr,
        this._repPtr + slotIdx * this._repSlotStride,
        len
      ) | 0
    );
  }

  addRepair(wire) {
    this._ensureLive();
    const buf = assertLiveU8(wire, "wire");
    const len = buf.byteLength;
    if (len > this._repCap) {
      throw new RangeError(`wire (${len} B) exceeds maxRepairBytes (${this._repCap} B)`);
    }
    if (len > 0) {
      this.wasm.heapU8.set(buf, this._repPtr);
    }
    return this.addRepairInPlace(len, 0);
  }

  addRepairBatch(wires) {
    this._ensureLive();
    if (!Array.isArray(wires)) {
      throw new TypeError("wires must be an Array of Uint8Array");
    }
    const count = wires.length;
    if (count > this.maxBatch) {
      throw new RangeError(`wires.length (${count}) exceeds maxBatch (${this.maxBatch})`);
    }
    const u8 = this.wasm.heapU8;
    const wasmBuf = u8.buffer;
    const arenaStart = this._arenaBlk.aligned;
    const repRegionStart = this._repPtr;
    const arenaMutEnd = repRegionStart + count * this._repSlotStride;

    // 1. Validate every element before touching WASM staging memory, and snapshot any
    //    view overlapping the decoder staging arena (metadata or repair slots) at a
    //    different offset (TA-S11 + SV-R6-06).
    let stagedWires = wires;
    let cloned = false;
    for (let i = 0; i < count; i++) {
      const w = assertLiveU8(wires[i], `wires[${i}]`);
      if (w.byteLength > this._repCap) {
        throw new RangeError(
          `wires[${i}] (${w.byteLength} B) exceeds maxRepairBytes (${this._repCap} B)`
        );
      }
      const dst = repRegionStart + i * this._repSlotStride;
      if (
        w.buffer === wasmBuf &&
        w.byteLength > 0 &&
        w.byteOffset !== dst &&
        w.byteOffset < arenaMutEnd &&
        w.byteOffset + w.byteLength > arenaStart
      ) {
        if (!cloned) {
          stagedWires = wires.slice();
          cloned = true;
        }
        stagedWires[i] = w.slice();
      }
    }

    const dv = this.wasm.dataView;
    dv.setUint32(this._consumedPtr, 0, true);
    for (let i = 0; i < count; i++) {
      const w = stagedWires[i];
      const dst = repRegionStart + i * this._repSlotStride;
      if (w.byteLength > 0 && !(w.buffer === wasmBuf && w.byteOffset === dst)) {
        u8.set(w, dst);
      }
      dv.setUint32(this._spansPtr + i * 8 + 0, dst, true);
      dv.setUint32(this._spansPtr + i * 8 + 4, w.byteLength, true);
      dv.setInt32(this._statusesPtr + i * 4, SERVAL_STATUS.INVALID, true);
    }

    const status =
      this.wasm.exports.serval_decoder_add_repair_batch(
        this.ptr,
        this._spansPtr,
        count,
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
    this._ensureLive();
    const st = this.wasm.exports.serval_decoder_peek_recovered(this.ptr, this._pktPtr) | 0;
    if (st === SERVAL_STATUS.EMPTY) return null;
    if (st !== SERVAL_STATUS.OK) {
      throw makeStatusError(this.wasm, "serval_decoder_peek_recovered", st);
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
    this._ensureLive();
    const st =
      this.wasm.exports.serval_decoder_pop_recovered(
        this.ptr,
        this._popPtr,
        this._srcCap,
        this._pktPtr
      ) | 0;
    if (st === SERVAL_STATUS.EMPTY) return null;
    if (st !== SERVAL_STATUS.OK) {
      throw makeStatusError(this.wasm, "serval_decoder_pop_recovered", st);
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
    this._ensureLive();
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
    this._ensureLive();
    return this.wasm.exports.serval_decoder_flush(this.ptr) | 0;
  }

  stats() {
    this._ensureLive();
    const st = this.wasm.exports.serval_decoder_stats(this.ptr, this._statsPtr) | 0;
    if (st !== SERVAL_STATUS.OK) {
      throw makeStatusError(this.wasm, "serval_decoder_stats", st);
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
    this._ensureLive();
    const ep = assertU64(epoch, "epoch");
    const st = this.wasm.exports.serval_decoder_reset(this.ptr, ep) | 0;
    if (st !== SERVAL_STATUS.OK) {
      throw makeStatusError(this.wasm, "serval_decoder_reset", st);
    }
  }

  destroy() {
    if (this.ptr) {
      this.wasm.exports.serval_decoder_destroy(this.ptr);
      this.ptr = 0;
    }
    this.wasm.freeAligned(this._arenaBlk);
    this.wasm.freeAligned(this._wsBlk);
    this._arenaBlk = null;
    this._wsBlk = null;
    this._paramsPtr = 0;
    this._limitsPtr = 0;
    this._handleSlotPtr = 0;
    this._pktPtr = 0;
    this._statsPtr = 0;
    this._consumedPtr = 0;
    this._spansPtr = 0;
    this._statusesPtr = 0;
    this._srcPtr = 0;
    this._popPtr = 0;
    this._repPtr = 0;
    this._srcCap = 0;
    this._repCap = 0;
    this._repSlotStride = 0;
  }
}

/** readBytes(filename) returns a BufferSource, or null if the variant is absent. */
export async function loadServalWasmAuto(readBytes) {
  for (const tier of ["relaxed_simd128", "simd128", "scalar"]) {
    const bytes = await readBytes("serval_" + tier + ".wasm");
    if (bytes != null && WebAssembly.validate(bytes)) {
      return { tier, codec: await loadServalWasm(bytes) };
    }
  }
  throw new WebAssembly.CompileError("No compatible Serval module");
}
