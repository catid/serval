// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

export declare const SERVAL_STATUS: {
  readonly OK: 0;
  readonly DEFERRED: 1;
  readonly DUPLICATE: 2;
  readonly DEPENDENT: 3;
  readonly EXPIRED: 4;
  readonly INVALID: -1;
  readonly SIZE: -2;
  readonly ALIGNMENT: -3;
  readonly CAPACITY: -4;
  readonly INCONSISTENT: -5;
  readonly UNSUPPORTED: -6;
  readonly EXHAUSTED: -7;
  readonly NO_MEMORY: -8;
  readonly EMPTY: -9;
  readonly DRAIN: -10;
};

export type ServalStatusCode = (typeof SERVAL_STATUS)[keyof typeof SERVAL_STATUS];

export interface ServalStatusError extends Error {
  status: ServalStatusCode | number;
  emitted?: number;
  frames?: ServalEmittedRepair[];
}

export declare const SERVAL_ISA: {
  readonly AUTO: 0;
  readonly SCALAR: 1;
  readonly NEON: 2;
  readonly SSSE3: 3;
  readonly AVX128: 4;
  readonly AVX2: 5;
  readonly AVX2_GFNI: 6;
  readonly AVX512: 7;
  readonly AVX512_GFNI: 8;
  readonly WASM_SIMD128: 9;
};

export declare const SERVAL_MODE: {
  readonly AUTO: 0;
  readonly GENERAL: 1;
  readonly TINY: 2;
  readonly PRIORITY: 3;
  readonly PRIORITY_8: 4;
  readonly PRIORITY_16: 5;
};

export declare const SERVAL_FRAMING: {
  readonly VARLEN: 0;
  readonly FIXED_SIZE: 1;
};

export declare const SERVAL_PRIORITY: {
  readonly HIGH: 0;
  readonly MED: 1;
  readonly LOW: 2;
};

export declare const SERVAL_SCOPE: {
  readonly NORMAL: 0;
  readonly HIGH_ONLY: 1;
  readonly HIGH_MED: 2;
  readonly ALL: 3;
  readonly TAIL: 4;
};

export declare const SERVAL_NONE = 0xffffffff;
export declare const SERVAL_ALIGNMENT_BYTES = 64;

export interface ServalAlignedBlock {
  raw: number;
  aligned: number;
  bytes: number;
}

export interface ServalStreamParams {
  epoch?: bigint | number;
  windowPackets?: number;
  maxPacketBytes?: number;
  mode?: number;
  framing?: number;
  codeSeed?: Uint8Array;
}

export interface ServalDecoderLimits {
  maxActiveErasures?: number;
  reorderPackets?: number;
  pendingRepairs?: number;
  isa?: number;
}

export interface ServalPlan {
  encoderWorkspaceBytes: number;
  decoderWorkspaceBytes: number;
  maxRepairBytes: number;
  windowPackets: number;
  maxPacketBytes: number;
  resolvedMode: number;
  framing: number;
  maxActiveErasures: number;
  reorderPackets: number;
  pendingRepairs: number;
  resolvedIsa: number;
}

export interface ServalRequest {
  scope?: number;
  span?: number;
  maxSourceBytes?: number;
}

export interface ServalEmittedRepair {
  wire: Uint8Array;
  end: bigint;
  bytes: number;
  flags: number;
}

export interface ServalBatchEmitError extends Error {
  status: number;
  emitted: number;
  frames: ServalEmittedRepair[];
}

export interface ServalRecoveredPacket {
  seq: bigint;
  bytes: number;
  priority: number;
  payload: Uint8Array;
}

export interface ServalDecoderStats {
  recovered: bigint;
  dependent: bigint;
  inconsistent: bigint;
  expired: bigint;
  projected: bigint;
  pivots: number;
  variables: number;
  deferred: number;
  queued: number;
}

export declare class ServalWasmModule {
  readonly instance: WebAssembly.Instance;
  readonly module: WebAssembly.Module;
  readonly exports: WebAssembly.Exports;
  readonly memoryBuffer: ArrayBuffer;
  readonly heapU8: Uint8Array;
  readonly dataView: DataView;
  constructor(instance: WebAssembly.Instance, module: WebAssembly.Module);
  /** Zero-copy view into WASM linear memory; invalidated if WASM memory grows. */
  view(ptr: number, len: number): Uint8Array;
  allocAligned(bytes: number, align?: number): ServalAlignedBlock;
  freeAligned(block: ServalAlignedBlock | null | undefined): void;
  version(): string;
  statusString(status: number): string;
  activeIsa(): number;
  isaSupported(isa: number): boolean;
  plan(params?: ServalStreamParams, limits?: ServalDecoderLimits | null): ServalPlan;
  createEncoder(params?: ServalStreamParams, isa?: number, maxBatch?: number): ServalEncoder;
  createDecoder(params?: ServalStreamParams, limits?: ServalDecoderLimits, maxBatch?: number): ServalDecoder;
}

export declare function loadServalWasm(
  source: string | URL | Response | ArrayBuffer | Uint8Array
): Promise<ServalWasmModule>;

export declare class ServalEncoder {
  readonly wasm: ServalWasmModule;
  readonly plan: ServalPlan;
  readonly maxBatch: number;
  ptr: number;
  constructor(wasm: ServalWasmModule, params?: ServalStreamParams, isa?: number, maxBatch?: number);
  /** Borrowed zero-copy view into internal scratch; overwritten on the next sourceView/addSource call or invalidated on destroy/memory growth. */
  sourceView(bytes?: number): Uint8Array;
  addSourceInPlace(bytes: number, priority?: number): bigint;
  addSource(payload: Uint8Array, priority?: number): bigint;
  /** Emits a repair whose `wire` is an aliased view into encoder scratch; invalidated on the next emitRepair or destroy call or WASM memory growth. */
  emitRepairView(request?: ServalRequest | null): ServalEmittedRepair;
  emitRepairCopy(request?: ServalRequest | null): ServalEmittedRepair;
  /** Emits up to `maxBatch` repairs whose `wire` slices alias encoder batch scratch; invalidated on the next emitRepair or destroy call or WASM memory growth. */
  emitRepairBatchViews(count: number, request?: ServalRequest | null): ServalEmittedRepair[];
  reset(epoch?: bigint | number): void;
  destroy(): void;
}

export declare class ServalDecoder {
  readonly wasm: ServalWasmModule;
  readonly plan: ServalPlan;
  readonly maxBatch: number;
  ptr: number;
  constructor(wasm: ServalWasmModule, params?: ServalStreamParams, limits?: ServalDecoderLimits, maxBatch?: number);
  /** Borrowed zero-copy view into internal scratch; overwritten on the next sourceView/addSource call or invalidated on destroy/memory growth. */
  sourceView(bytes?: number): Uint8Array;
  /** Borrowed zero-copy view into decoder repair scratch `slot`; overwritten on reuse of `slot` or invalidated on destroy/memory growth. */
  repairView(bytes?: number, slot?: number): Uint8Array;
  addSourceInPlace(seq: bigint | number, bytes: number, priority?: number): number;
  addSource(seq: bigint | number, payload: Uint8Array, priority?: number): number;
  addRepairInPlace(bytes: number, slot?: number): number;
  addRepair(wire: Uint8Array): number;
  addRepairBatch(wires: Uint8Array[]): { status: number; consumed: number; statuses: Int32Array };
  peekRecovered(): { seq: bigint; bytes: number; priority: number } | null;
  /** Pops a recovered packet whose `payload` aliases decoder scratch; invalidated on the next popRecovered or destroy call or WASM memory growth. */
  popRecoveredView(): ServalRecoveredPacket | null;
  popRecoveredCopy(): ServalRecoveredPacket | null;
  flush(): number;
  stats(): ServalDecoderStats;
  reset(epoch?: bigint | number): void;
  destroy(): void;
}

/** Return null from readBytes for a tier that is not installed. */
export function loadServalWasmAuto(
  readBytes: (filename: string) => ArrayBuffer | Uint8Array | null | PromiseLike<ArrayBuffer | Uint8Array | null>
): Promise<{ tier: "relaxed_simd128" | "simd128" | "scalar"; codec: ServalWasmModule }>;
