// Live Node.js V8 Zero-Import ABI, Bit-Exact Parity & SIMD128 vs Scalar Benchmark Suite for Serval.
import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

import {
  loadServalWasm,
  loadServalWasmAuto,
  SERVAL_ALIGNMENT_BYTES,
  SERVAL_FRAMING,
  SERVAL_ISA,
  SERVAL_MODE,
  SERVAL_NONE,
  SERVAL_PRIORITY,
  SERVAL_SCOPE,
  SERVAL_STATUS,
} from "./serval.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "../..");

function resolveWasmDir() {
  const cands = [
    process.env.SERVAL_WASM_DIR,
    path.join(REPO_ROOT, "build-wasm/dist"),
    __dirname,
  ].filter(Boolean);
  for (const d of cands) {
    if (
      fs.existsSync(path.join(d, "serval_simd128.wasm")) &&
      fs.existsSync(path.join(d, "serval_scalar.wasm"))
    ) {
      return d;
    }
  }
  throw new Error(
    "Could not locate serval_simd128.wasm & serval_scalar.wasm; run scripts/build_wasm.sh or set SERVAL_WASM_DIR"
  );
}

function xorshift32(seed) {
  let x = seed >>> 0 || 0x9e3779b9;
  return () => {
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    return x >>> 0;
  };
}

function makePacket(seq, len, rng) {
  const b = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    b[i] = ((rng() & 0xff) ^ ((seq * 131 + i * 17) & 0xff)) & 0xff;
  }
  return b;
}

function assertBytesEqual(a, b, label) {
  assert.equal(a.byteLength, b.byteLength, `${label}: length mismatch (${a.byteLength} vs ${b.byteLength})`);
  for (let i = 0; i < a.byteLength; i++) {
    if (a[i] !== b[i]) {
      throw new Error(`${label}: byte mismatch at offset ${i}: 0x${a[i].toString(16)} vs 0x${b[i].toString(16)}`);
    }
  }
}

function drainAll(dec, recoveredMap) {
  while (true) {
    const rec = dec.popRecoveredCopy();
    if (!rec) break;
    recoveredMap.set(Number(rec.seq), rec);
  }
}


function parseHeaderEnumsAndExports(headerText) {
  const enums = {
    status: {},
    isa: {},
    mode: {},
    framing: {},
    priority: {},
    scope: {},
  };
  for (const m of headerText.matchAll(/\bSERVAL_(OK|DEFERRED|DUPLICATE|DEPENDENT|EXPIRED|INVALID|SIZE|ALIGNMENT|CAPACITY|INCONSISTENT|UNSUPPORTED|EXHAUSTED|NO_MEMORY|EMPTY|DRAIN)\s*=\s*(-?\d+)/g)) {
    enums.status[m[1]] = Number(m[2]);
  }
  for (const m of headerText.matchAll(/\bSERVAL_(AUTO|SCALAR|NEON|SSSE3|AVX128|AVX2|AVX2_GFNI|AVX512|AVX512_GFNI|WASM_SIMD128)\s*=\s*(\d+)/g)) {
    // Disambiguate SERVAL_AUTO (0 in serval_isa_t) from mode
    enums.isa[m[1]] = Number(m[2]);
  }
  for (const m of headerText.matchAll(/\bSERVAL_MODE_(AUTO|GENERAL|TINY|PRIORITY|PRIORITY_8|PRIORITY_16)\s*=\s*(\d+)/g)) {
    enums.mode[m[1]] = Number(m[2]);
  }
  for (const m of headerText.matchAll(/\bSERVAL_(VARLEN|FIXED_SIZE)\s*=\s*(\d+)/g)) {
    enums.framing[m[1]] = Number(m[2]);
  }
  for (const m of headerText.matchAll(/\bSERVAL_(HIGH|MED|LOW)\s*=\s*(\d+)/g)) {
    enums.priority[m[1]] = Number(m[2]);
  }
  for (const m of headerText.matchAll(/\bSERVAL_(NORMAL|HIGH_ONLY|HIGH_MED|ALL|TAIL)\s*=\s*(\d+)/g)) {
    enums.scope[m[1]] = Number(m[2]);
  }
  const exports = [];
  for (const m of headerText.matchAll(/SERVAL_API\s+[^;()]+?\b(serval_[a-z0-9_]+)\s*\(/g)) {
    exports.push(m[1]);
  }
  return { enums, exports };
}

function parseDtsConstMap(dtsText, constName) {
  const re = new RegExp(`export declare const ${constName}:\\s*\\{([\\s\\S]*?)\\};`);
  const blk = dtsText.match(re);
  assert.ok(blk, `Missing ${constName} in serval.d.ts`);
  const out = {};
  for (const m of blk[1].matchAll(/readonly\s+([A-Z0-9_]+):\s*(-?\d+);/g)) {
    out[m[1]] = Number(m[2]);
  }
  return out;
}

function runHostileContractSuite(simdMod, scalarMod) {
  // (c) Header + TypeScript .d.ts + 21-export WASM ABI parity
  const hdrText = fs.readFileSync(path.join(REPO_ROOT, "include/serval/serval.h"), "utf8");
  const dtsText = fs.readFileSync(path.join(__dirname, "serval.d.ts"), "utf8");
  const { enums, exports: cExports } = parseHeaderEnumsAndExports(hdrText);
  assert.equal(cExports.length, 21, `Expected 21 SERVAL_API functions in serval.h, got ${cExports.length}`);
  assert.deepEqual({ ...SERVAL_STATUS }, enums.status, "SERVAL_STATUS mismatch vs serval.h");
  assert.deepEqual({ ...SERVAL_ISA }, enums.isa, "SERVAL_ISA mismatch vs serval.h");
  assert.deepEqual({ ...SERVAL_MODE }, enums.mode, "SERVAL_MODE mismatch vs serval.h");
  assert.deepEqual({ ...SERVAL_FRAMING }, enums.framing, "SERVAL_FRAMING mismatch vs serval.h");
  assert.deepEqual({ ...SERVAL_PRIORITY }, enums.priority, "SERVAL_PRIORITY mismatch vs serval.h");
  assert.deepEqual({ ...SERVAL_SCOPE }, enums.scope, "SERVAL_SCOPE mismatch vs serval.h");
  assert.equal(SERVAL_NONE, 0xffffffff);
  assert.equal(SERVAL_ALIGNMENT_BYTES, 64);

  assert.deepEqual(parseDtsConstMap(dtsText, "SERVAL_STATUS"), { ...SERVAL_STATUS }, "serval.d.ts SERVAL_STATUS mismatch");
  assert.deepEqual(parseDtsConstMap(dtsText, "SERVAL_ISA"), { ...SERVAL_ISA }, "serval.d.ts SERVAL_ISA mismatch");
  assert.deepEqual(parseDtsConstMap(dtsText, "SERVAL_MODE"), { ...SERVAL_MODE }, "serval.d.ts SERVAL_MODE mismatch");
  assert.deepEqual(parseDtsConstMap(dtsText, "SERVAL_FRAMING"), { ...SERVAL_FRAMING }, "serval.d.ts SERVAL_FRAMING mismatch");
  assert.deepEqual(parseDtsConstMap(dtsText, "SERVAL_PRIORITY"), { ...SERVAL_PRIORITY }, "serval.d.ts SERVAL_PRIORITY mismatch");
  assert.deepEqual(parseDtsConstMap(dtsText, "SERVAL_SCOPE"), { ...SERVAL_SCOPE }, "serval.d.ts SERVAL_SCOPE mismatch");
  assert.ok(dtsText.includes("allocAligned("), "serval.d.ts missing allocAligned");
  assert.ok(dtsText.includes("freeAligned("), "serval.d.ts missing freeAligned");
  assert.ok(dtsText.includes("constructor(instance: WebAssembly.Instance, module: WebAssembly.Module)"), "serval.d.ts missing constructor");

  for (const mod of [simdMod, scalarMod]) {
    for (const sym of cExports) {
      assert.equal(typeof mod.exports[sym], "function", `Missing WASM export ${sym}`);
    }
    for (const code of Object.values(SERVAL_STATUS)) {
      const s = mod.statusString(code);
      assert.ok(typeof s === "string" && s.length > 0, `Empty statusString(${code})`);
    }
  }

  // (a) allocAligned hostile bounds & oversized/undersized buffer rejection BEFORE heap write
  for (const badBytes of [-1, -0x80000000, 1.5, NaN, Infinity, 0x7fffff01, 0x80000000, 0x100000000]) {
    assert.throws(() => simdMod.allocAligned(badBytes, 64), RangeError);
  }
  for (const badAlign of [0, -64, 3, 7, 63, 65, 8192, 0x80000000, 1.5, NaN]) {
    assert.throws(() => simdMod.allocAligned(64, badAlign), RangeError);
  }
  assert.throws(() => simdMod.allocAligned(0x7fffff00, 4096), RangeError);
  const zeroBlk = simdMod.allocAligned(0, 64);
  assert.equal(zeroBlk.aligned % 64, 0);
  simdMod.freeAligned(zeroBlk);
  simdMod.freeAligned(zeroBlk); // idempotent

  // Constructor rollback leak test (TA-S09 / SERVAL-R2-3): bad codeSeed or maxBatch must leak 0 bytes
  const probeBefore = simdMod.allocAligned(64, 64);
  const rawBefore = probeBefore.raw;
  simdMod.freeAligned(probeBefore);
  for (let k = 0; k < 16; k++) {
    assert.throws(() => simdMod.createEncoder({ codeSeed: new Uint8Array(31) }), RangeError);
    assert.throws(() => simdMod.createDecoder({ codeSeed: new Uint8Array(33) }), RangeError);
    assert.throws(() => simdMod.createEncoder({}, SERVAL_ISA.AUTO, 0), RangeError);
    assert.throws(() => simdMod.createDecoder({}, {}, 70000), RangeError);
    assert.throws(() => simdMod.createEncoder({ windowPackets: -1 }), RangeError);
    assert.throws(() => simdMod.createDecoder({}, { maxActiveErasures: 1.25 }), RangeError);
  }
  const probeAfter = simdMod.allocAligned(64, 64);
  assert.equal(probeAfter.raw, rawBefore, "Failed constructors must not leak WASM heap blocks");
  simdMod.freeAligned(probeAfter);

  const encH = simdMod.createEncoder({ windowPackets: 32, maxPacketBytes: 64, mode: SERVAL_MODE.GENERAL }, SERVAL_ISA.AUTO, 4);
  const decH = simdMod.createDecoder({ windowPackets: 32, maxPacketBytes: 64, mode: SERVAL_MODE.GENERAL }, {}, 4);

  // Fill staging slots with 0xA5 sentinel and verify rejected calls touch 0 bytes!
  encH.sourceView(64).fill(0xa5);
  decH.sourceView(64).fill(0xa5);
  decH.repairView(decH.plan.maxRepairBytes, 0).fill(0xa5);

  assert.throws(() => encH.addSource(new Uint8Array(65)), RangeError);
  assert.throws(() => encH.addSource(new Uint8Array(16), -1), RangeError);
  assert.throws(() => encH.addSource(new Uint8Array(16), 1.5), RangeError);
  assert.throws(() => encH.addSource("not-u8"), TypeError);
  assert.throws(() => encH.sourceView(-1), RangeError);
  assert.throws(() => encH.sourceView(65), RangeError);
  assert.throws(() => encH.sourceView(1.5), RangeError);
  assert.throws(() => encH.addSourceInPlace(-1), RangeError);
  assert.throws(() => encH.addSourceInPlace(65), RangeError);
  assert.throws(() => encH.addSourceInPlace(1.5), RangeError);
  assert.ok(encH.sourceView(64).every((b) => b === 0xa5), "Rejected encoder calls must not overwrite staging buffer");

  assert.throws(() => decH.addSource(0, new Uint8Array(65)), RangeError);
  assert.throws(() => decH.addSource(-1, new Uint8Array(16)), RangeError);
  assert.throws(() => decH.addSource(1.5, new Uint8Array(16)), RangeError);
  assert.throws(() => decH.addSource(0, new Uint8Array(16), -1), RangeError);
  assert.throws(() => decH.repairView(16, -1), RangeError);
  assert.throws(() => decH.repairView(16, 4), RangeError);
  assert.throws(() => decH.repairView(16, 1.5), RangeError);
  assert.throws(() => decH.repairView(-1, 0), RangeError);
  assert.throws(() => decH.repairView(decH.plan.maxRepairBytes + 1, 0), RangeError);
  assert.throws(() => decH.addRepairInPlace(16, -1), RangeError);
  assert.throws(() => decH.addRepairInPlace(16, 4), RangeError);
  assert.throws(() => decH.addRepairInPlace(16, 0.5), RangeError);
  assert.throws(() => decH.addRepairInPlace(-1, 0), RangeError);
  assert.throws(() => decH.addRepairInPlace(decH.plan.maxRepairBytes + 1, 0), RangeError);
  assert.throws(() => decH.addRepair(new Uint8Array(decH.plan.maxRepairBytes + 1)), RangeError);
  assert.throws(() => decH.addRepairBatch([new Uint8Array(16), new Uint8Array(decH.plan.maxRepairBytes + 1)]), RangeError);
  assert.ok(decH.sourceView(64).every((b) => b === 0xa5), "Rejected decoder source calls must not overwrite staging buffer");
  assert.ok(decH.repairView(64, 0).every((b) => b === 0xa5), "Rejected decoder repair calls must not overwrite staging buffer");

  // (b) Post-destroy() throws on EVERY operational method & view getter, and preserves address 0..128!
  const lowMemSnap = simdMod.heapU8.slice(0, 128);
  encH.destroy();
  encH.destroy(); // idempotent
  decH.destroy();
  decH.destroy(); // idempotent

  for (const fn of [
    () => encH.sourceView(),
    () => encH.sourceView(8),
    () => encH.addSourceInPlace(8),
    () => encH.addSource(new Uint8Array(8)),
    () => encH.emitRepairView(),
    () => encH.emitRepairCopy(),
    () => encH.emitRepairBatchViews(1),
    () => encH.reset(1n),
    () => decH.sourceView(),
    () => decH.sourceView(8),
    () => decH.repairView(),
    () => decH.repairView(8, 0),
    () => decH.addSourceInPlace(0n, 8),
    () => decH.addSource(0n, new Uint8Array(8)),
    () => decH.addRepairInPlace(8, 0),
    () => decH.addRepair(new Uint8Array(8)),
    () => decH.addRepairBatch([new Uint8Array(8)]),
    () => decH.peekRecovered(),
    () => decH.popRecoveredView(),
    () => decH.popRecoveredCopy(),
    () => decH.flush(),
    () => decH.stats(),
    () => decH.reset(1n),
  ]) {
    assert.throws(fn, /already been destroyed/);
  }
  assertBytesEqual(simdMod.heapU8.slice(0, 128), lowMemSnap, "Post-destroy calls must not touch address [0..128)");

  // (d) Aliasing out-of-order repairView in addRepairBatch (TA-S11), early-stop trailing INVALID (TA-S16),
  //     partial emitRepairBatchViews prefix on error (TA-S10), and memory.grow view-detachment safety!
  {
    const params = { epoch: 99n, windowPackets: 32, maxPacketBytes: 64, mode: SERVAL_MODE.TINY, framing: SERVAL_FRAMING.FIXED_SIZE };
    const enc = simdMod.createEncoder(params, SERVAL_ISA.AUTO, 8);
    const dec = simdMod.createDecoder(params, {}, 8);
    const p0 = new Uint8Array(64).fill(0x11);
    const p1 = new Uint8Array(64).fill(0x22);
    enc.addSource(p0);
    enc.addSource(p1);
    const r0 = enc.emitRepairCopy();
    const r1 = enc.emitRepairCopy();

    // Stage r0 into slot 1 and r1 into slot 0, then pass [slot1View, slot0View] out-of-order!
    const vSlot1 = dec.repairView(r0.bytes, 1);
    vSlot1.set(r0.wire);
    const vSlot0 = dec.repairView(r1.bytes, 0);
    vSlot0.set(r1.wire);
    const batchRes = dec.addRepairBatch([vSlot1, vSlot0]);
    assert.equal(batchRes.status, SERVAL_STATUS.OK);
    assert.equal(batchRes.consumed, 2);
    const rec0 = dec.popRecoveredCopy();
    const rec1 = dec.popRecoveredCopy();
    assert.ok(rec0 && rec1);
    assertBytesEqual(rec0.seq === 0n ? rec0.payload : rec1.payload, p0, "TA-S11 aliased p0");
    assertBytesEqual(rec0.seq === 1n ? rec0.payload : rec1.payload, p1, "TA-S11 aliased p1");

    // TA-S16: Early-stop addRepairBatch on corrupt wire at index 1 must leave index 2 as INVALID (-1)
    const badWire = new Uint8Array(4).fill(0xff);
    const stopRes = dec.addRepairBatch([r0.wire, badWire, r1.wire]);
    assert.ok(stopRes.status < 0);
    assert.equal(stopRes.consumed, 1);
    assert.equal(stopRes.statuses[1], stopRes.status);
    assert.equal(stopRes.statuses[2], SERVAL_STATUS.INVALID, "TA-S16 unconsumed slot must be INVALID");

    // TA-S10: Partial-emission error on emitRepairBatchViews (HIGH_ONLY with 0 HIGH packets -> NEED_MORE / EMPTY;
    // or PRIORITY_16 after 32766 emits -> 2 emitted + EXHAUSTED!)
    enc.destroy();
    dec.destroy();

    const p16 = { epoch: 7n, windowPackets: 16, maxPacketBytes: 32, mode: SERVAL_MODE.PRIORITY_16 };
    const enc16 = simdMod.createEncoder(p16, SERVAL_ISA.AUTO, 8);
    enc16.addSource(new Uint8Array(16).fill(0x5a), SERVAL_PRIORITY.HIGH);
    // Emit 32766 single repairs in batches of 8 is fast (4095 * 8 = 32760 + 6 = 32766), leaving 2 before 32768 limit!
    for (let b = 0; b < 4095; b++) enc16.emitRepairBatchViews(8);
    enc16.emitRepairBatchViews(6);
    let caughtBatchErr = null;
    try {
      enc16.emitRepairBatchViews(4);
    } catch (e) {
      caughtBatchErr = e;
    }
    assert.ok(caughtBatchErr, "Expected EXHAUSTED batch error at 32768 limit");
    assert.equal(caughtBatchErr.status, SERVAL_STATUS.EXHAUSTED);
    assert.equal(caughtBatchErr.emitted, 2);
    assert.equal(caughtBatchErr.frames.length, 2);
    assert.ok(caughtBatchErr.frames[0].bytes > 0 && caughtBatchErr.frames[1].bytes > 0);
    enc16.destroy();

    // memory.grow safety: WASM-backed codeSeed + view auto-refresh + detached view rejection
    const seedBlk = simdMod.allocAligned(32, 64);
    const wasmSeedView = simdMod.view(seedBlk.aligned, 32);
    for (let i = 0; i < 32; i++) wasmSeedView[i] = (i * 13 + 7) & 0xff;
    // Force memory.grow(1) directly to detach old views and verify module auto-refreshes
    const liveSeedCopy = simdMod.view(seedBlk.aligned, 32);
    const encGrow = simdMod.createEncoder({ windowPackets: 128, maxPacketBytes: 1408, codeSeed: liveSeedCopy }, SERVAL_ISA.AUTO, 64);
    simdMod.exports.memory.grow(2);
    assert.equal(wasmSeedView.buffer.byteLength, 0);
    assert.throws(() => encGrow.addSource(wasmSeedView), TypeError);
    assert.equal(simdMod.heapU8.buffer, simdMod.exports.memory.buffer);
    const seqG = encGrow.addSource(new Uint8Array(64).fill(0x3c));
    assert.equal(seqG, 0n);
    encGrow.destroy();
    simdMod.freeAligned(seedBlk);
  }

  // (e) Unaligned maxPacketBytes sizes round-trip (VARLEN & FIXED_SIZE)
  for (const unalignedS of [1, 15, 31, 63, 65, 127, 513, 1407]) {
    for (const framing of [SERVAL_FRAMING.VARLEN, SERVAL_FRAMING.FIXED_SIZE]) {
      const p = {
        epoch: BigInt(1000 + unalignedS),
        windowPackets: 32,
        maxPacketBytes: unalignedS,
        mode: SERVAL_MODE.AUTO,
        framing,
      };
      const enc = simdMod.createEncoder(p, SERVAL_ISA.WASM_SIMD128, 4);
      const dec = scalarMod.createDecoder(p, { isa: SERVAL_ISA.SCALAR }, 4);
      const msg0 = new Uint8Array(unalignedS);
      const msg1 = new Uint8Array(framing === SERVAL_FRAMING.FIXED_SIZE ? unalignedS : Math.max(1, unalignedS >> 1));
      for (let i = 0; i < msg0.length; i++) msg0[i] = (i * 29 + unalignedS) & 0xff;
      for (let i = 0; i < msg1.length; i++) msg1[i] = (i * 53 + 17) & 0xff;
      enc.addSource(msg0);
      enc.addSource(msg1);
      const rep = enc.emitRepairCopy();
      assert.equal(dec.addSource(1n, msg1), SERVAL_STATUS.OK);
      assert.equal(dec.addRepair(rep.wire), SERVAL_STATUS.OK);
      const rec = dec.popRecoveredCopy();
      assert.ok(rec && rec.seq === 0n);
      assertBytesEqual(rec.payload, msg0, `Unaligned S=${unalignedS} framing=${framing}`);
      enc.destroy();
      dec.destroy();
    }
  }
  // (f) Multi-strip PRIORITY_8 (K=24, h=6, R=4, S=1200, wire_qwire=301) GF(2^8)->GF(2^32) promotion parity
  {
    const varLens = [
      1200, 1197, 1188,  912, 1200,   19,
      1196, 1180,  777, 1176, 1084,  333,
      1192, 1164, 1200, 1148, 1040,   63,
      1184, 1152, 1200, 1120,  676,    1,
    ];
    const p8 = {
      epoch: 0x7304n,
      windowPackets: 128,
      maxPacketBytes: 1200,
      mode: SERVAL_MODE.PRIORITY_8,
      framing: SERVAL_FRAMING.VARLEN,
    };
    const eSimd = simdMod.createEncoder(p8, SERVAL_ISA.WASM_SIMD128, 8);
    const eScal = scalarMod.createEncoder(p8, SERVAL_ISA.SCALAR, 8);
    const dSimd = simdMod.createDecoder(p8, { isa: SERVAL_ISA.WASM_SIMD128 }, 8);
    const dScal = scalarMod.createDecoder(p8, { isa: SERVAL_ISA.SCALAR }, 8);
    const pkts = varLens.map((len, idx) => {
      const u = new Uint8Array(len);
      for (let b = 0; b < len; b++) u[b] = ((idx * 157 + b * 29) ^ 0xa5) & 0xff;
      return u;
    });
    for (let i = 0; i < 24; i++) {
      const pr = i < 6 ? SERVAL_PRIORITY.HIGH : (i < 18 ? SERVAL_PRIORITY.MED : SERVAL_PRIORITY.LOW);
      eSimd.addSource(pkts[i], pr);
      eScal.addSource(pkts[i], pr);
    }
    const reps = [];
    for (let r = 0; r < 4; r++) {
      const req = { scope: r === 0 ? 1 : 3, span: 24 };
      const rS = eSimd.emitRepairCopy(req);
      const rC = eScal.emitRepairCopy(req);
      assertBytesEqual(rS.wire, rC.wire, `WASM PRIORITY_8 promoted parity r=${r}`);
      assert.equal(rS.wire[0] & 0xf0, r < 3 ? 0xb0 : 0xa0);
      reps.push(rS.wire);
    }
    const drops = new Set([1, 5, 11, 23]);
    for (let i = 0; i < 24; i++) {
      if (drops.has(i)) continue;
      const pr = i < 6 ? SERVAL_PRIORITY.HIGH : (i < 18 ? SERVAL_PRIORITY.MED : SERVAL_PRIORITY.LOW);
      assert.equal(dSimd.addSource(BigInt(i), pkts[i], pr), SERVAL_STATUS.OK);
      assert.equal(dScal.addSource(BigInt(i), pkts[i], pr), SERVAL_STATUS.OK);
    }
    for (let r = 0; r < 4; r++) {
      assert.equal(dSimd.addRepair(reps[r]), SERVAL_STATUS.OK);
      assert.equal(dScal.addRepair(reps[r]), SERVAL_STATUS.OK);
    }
    for (let k = 0; k < 4; k++) {
      const a = dSimd.popRecoveredCopy();
      const b = dScal.popRecoveredCopy();
      assert.ok(a && b && a.seq === b.seq);
      assertBytesEqual(a.payload, pkts[Number(a.seq)], "WASM SIMD128 promoted decode");
      assertBytesEqual(b.payload, pkts[Number(b.seq)], "WASM Scalar promoted decode");
    }
    eSimd.destroy(); eScal.destroy(); dSimd.destroy(); dScal.destroy();
  }
  console.log("  [PASS] Hostile WASM Contract Suite (ABI/d.ts parity, pre-write bounds, post-destroy, aliasing, memory.grow, unaligned S, PRIORITY_8 GF32 promotion)");
}

function verifyStreamingParity(simdMod, scalarMod, cfg) {
  const rng = xorshift32(cfg.seed);
  const codeSeed = new Uint8Array(32);
  for (let i = 0; i < 32; i++) codeSeed[i] = (i * 37 + cfg.seed) & 0xff;

  const params = {
    epoch: 42n,
    windowPackets: cfg.W,
    maxPacketBytes: cfg.S,
    mode: cfg.mode,
    framing: cfg.framing,
    codeSeed,
  };
  const encSimd = simdMod.createEncoder(params, SERVAL_ISA.WASM_SIMD128, 16);
  const encScal = scalarMod.createEncoder(params, SERVAL_ISA.SCALAR, 16);
  const decSimd = simdMod.createDecoder(params, { isa: SERVAL_ISA.WASM_SIMD128 }, 16);
  const decScal = scalarMod.createDecoder(params, { isa: SERVAL_ISA.SCALAR }, 16);

  assert.equal(encSimd.plan.resolvedIsa, SERVAL_ISA.WASM_SIMD128);
  assert.equal(encScal.plan.resolvedIsa, SERVAL_ISA.SCALAR);

  const sources = [];
  const priorities = [];
  const lostSet = new Set();
  const recSimd = new Map();
  const recScal = new Map();
  const hWireSimd = crypto.createHash("sha256");
  const hWireScal = crypto.createHash("sha256");
  const hRecSimd = crypto.createHash("sha256");
  const hRecScal = crypto.createHash("sha256");

  try {
    for (let seq = 0; seq < cfg.totalPackets; seq++) {
      const len =
        cfg.framing === SERVAL_FRAMING.FIXED_SIZE
          ? cfg.S
          : Math.max(1, Math.min(cfg.S, 16 + (rng() % cfg.S)));
      const prio = cfg.usePriority ? seq % 3 : SERVAL_PRIORITY.HIGH;
      const pkt = makePacket(seq, len, rng);
      sources.push(pkt);
      priorities.push(prio);

      const s0 = encSimd.addSource(pkt, prio);
      const s1 = encScal.addSource(pkt, prio);
      assert.equal(s0, BigInt(seq));
      assert.equal(s1, BigInt(seq));

      const isBurst = seq >= cfg.burstStart && seq < cfg.burstStart + cfg.burstLen;
      const isLost = isBurst || (rng() % 100 < cfg.lossPct);
      if (isLost) {
        lostSet.add(seq);
      } else {
        let stA = decSimd.addSource(seq, pkt, prio);
        if (stA === SERVAL_STATUS.DRAIN) {
          drainAll(decSimd, recSimd);
          stA = decSimd.addSource(seq, pkt, prio);
        }
        assert.ok(stA >= 0, `${cfg.label}: decSimd.addSource failed (${stA})`);

        let stB = decScal.addSource(seq, pkt, prio);
        if (stB === SERVAL_STATUS.DRAIN) {
          drainAll(decScal, recScal);
          stB = decScal.addSource(seq, pkt, prio);
        }
        assert.ok(stB >= 0, `${cfg.label}: decScal.addSource failed (${stB})`);
        drainAll(decSimd, recSimd);
        drainAll(decScal, recScal);
      }

      if ((seq + 1) % cfg.repairEvery === 0) {
        for (let r = 0; r < cfg.repairsPerStep; r++) {
          const req = cfg.usePriority
            ? { scope: r === 0 ? SERVAL_SCOPE.ALL : SERVAL_SCOPE.HIGH_MED }
            : null;
          const repA = encSimd.emitRepairCopy(req);
          const repB = encScal.emitRepairCopy(req);
          assert.equal(repA.end, repB.end, `${cfg.label}: wire end mismatch`);
          assertBytesEqual(repA.wire, repB.wire, `${cfg.label} seq=${seq} r=${r} wire`);
          hWireSimd.update(repA.wire);
          hWireScal.update(repB.wire);
          if (cfg.mode === SERVAL_MODE.TINY && cfg.S <= 64) {
            assert.equal(repA.bytes, 67, "Tiny mode wire frame must be exact 67 bytes");
          }

          let stRA = decSimd.addRepair(repA.wire);
          if (stRA === SERVAL_STATUS.DRAIN) {
            drainAll(decSimd, recSimd);
            stRA = decSimd.addRepair(repA.wire);
          }
          assert.ok(stRA >= 0, `${cfg.label}: decSimd.addRepair failed (${stRA})`);

          let stRB = decScal.addRepair(repB.wire);
          if (stRB === SERVAL_STATUS.DRAIN) {
            drainAll(decScal, recScal);
            stRB = decScal.addRepair(repB.wire);
          }
          assert.ok(stRB >= 0, `${cfg.label}: decScal.addRepair failed (${stRB})`);

          drainAll(decSimd, recSimd);
          drainAll(decScal, recScal);
        }
      }
    }

    // Emit tail burst via emitRepairBatchViews + addRepairBatch to flush all remaining erasures!
    const tailBatchA = encSimd.emitRepairBatchViews(12, { scope: SERVAL_SCOPE.TAIL }).map((x) => x.wire.slice());
    const tailBatchB = encScal.emitRepairBatchViews(12, { scope: SERVAL_SCOPE.TAIL }).map((x) => x.wire.slice());
    assert.equal(tailBatchA.length, tailBatchB.length);
    for (let i = 0; i < tailBatchA.length; i++) {
      assertBytesEqual(tailBatchA[i], tailBatchB[i], `${cfg.label} tailBatch[${i}]`);
      hWireSimd.update(tailBatchA[i]);
      hWireScal.update(tailBatchB[i]);
    }
    for (const w of tailBatchA) {
      let st = decSimd.addRepair(w);
      if (st === SERVAL_STATUS.DRAIN) {
        drainAll(decSimd, recSimd);
        st = decSimd.addRepair(w);
      }
      assert.ok(st >= 0);
      drainAll(decSimd, recSimd);
    }
    for (const w of tailBatchB) {
      let st = decScal.addRepair(w);
      if (st === SERVAL_STATUS.DRAIN) {
        drainAll(decScal, recScal);
        st = decScal.addRepair(w);
      }
      assert.ok(st >= 0);
      drainAll(decScal, recScal);
    }
    decSimd.flush();
    decScal.flush();
    drainAll(decSimd, recSimd);
    drainAll(decScal, recScal);

    assert.equal(recSimd.size, lostSet.size, `${cfg.label}: SIMD128 recovered ${recSimd.size}/${lostSet.size}`);
    assert.equal(recScal.size, lostSet.size, `${cfg.label}: Scalar recovered ${recScal.size}/${lostSet.size}`);
    for (const seq of lostSet) {
      const pA = recSimd.get(seq);
      const pB = recScal.get(seq);
      assert.ok(pA && pB, `${cfg.label}: missing seq=${seq}`);
      assert.equal(pA.priority, priorities[seq]);
      assert.equal(pB.priority, priorities[seq]);
      assertBytesEqual(pA.payload, sources[seq], `${cfg.label} SIMD128 payload seq=${seq}`);
      assertBytesEqual(pB.payload, sources[seq], `${cfg.label} Scalar payload seq=${seq}`);
      hRecSimd.update(pA.payload);
      hRecScal.update(pB.payload);
    }
    const wireDigest = hWireSimd.digest("hex");
    const recDigest = hRecSimd.digest("hex");
    assert.equal(wireDigest, hWireScal.digest("hex"), `${cfg.label}: wire SHA-256 mismatch`);
    assert.equal(recDigest, hRecScal.digest("hex"), `${cfg.label}: recovered SHA-256 mismatch`);
    return { wireDigest, recDigest };
  } finally {
    encSimd.destroy();
    encScal.destroy();
    decSimd.destroy();
    decScal.destroy();
  }
}

function benchMode(mod, isa, cfg) {
  const rng = xorshift32(0x12345678);
  const codeSeed = new Uint8Array(32);
  for (let i = 0; i < 32; i++) codeSeed[i] = (i * 19 + 7) & 0xff;
  const params = {
    epoch: 1n,
    windowPackets: cfg.W,
    maxPacketBytes: cfg.S,
    mode: cfg.mode,
    framing: SERVAL_FRAMING.FIXED_SIZE,
    codeSeed,
  };
  const enc = mod.createEncoder(params, isa, 16);
  const dec = mod.createDecoder(params, { isa }, 16);

  // Pre-generate packet pool & wire frames outside timed sections (zero JS allocs in hot loop!)
  const pkts = new Array(cfg.numPackets);
  const lost = new Uint8Array(cfg.numPackets);
  for (let i = 0; i < cfg.numPackets; i++) {
    pkts[i] = makePacket(i, cfg.S, rng);
    lost[i] = i % 5 === 2 ? 1 : 0; // deterministic 20% erasure rate
  }

  // Warmup + capture repairs for decode benchmark
  const stepRepairs = new Array(cfg.numPackets);
  for (let i = 0; i < cfg.numPackets; i++) {
    enc.addSource(pkts[i], cfg.usePriority ? i % 3 : 0);
    if (i % 5 === 4) {
      // 2 repairs per 5 sources (40% repair rate -> instant full recovery of 20% erasures)
      stepRepairs[i] = [enc.emitRepairCopy().wire, enc.emitRepairCopy().wire];
    } else {
      stepRepairs[i] = null;
    }
  }
  const tailWires = enc.emitRepairBatchViews(8, { scope: SERVAL_SCOPE.TAIL }).map((x) => x.wire.slice());

  // Timed Encode Loop (in-place zero-copy WASM buffer staging!)
  const srcView = enc.sourceView(cfg.S);
  srcView.set(pkts[0]);
  const tEnc0 = performance.now();
  for (let round = 0; round < cfg.rounds; round++) {
    enc.reset(BigInt(round + 2));
    for (let i = 0; i < cfg.numPackets; i++) {
      srcView[0] = i & 0xff;
      enc.addSourceInPlace(cfg.S, cfg.usePriority ? i % 3 : 0);
      if (i % 5 === 4) {
        enc.emitRepairView();
        enc.emitRepairView();
      }
    }
  }
  const tEnc1 = performance.now();

  // Timed Decode Loop
  let totalRecovered = 0;
  const tDec0 = performance.now();
  for (let round = 0; round < cfg.rounds; round++) {
    dec.reset(1n);
    for (let i = 0; i < cfg.numPackets; i++) {
      if (!lost[i]) {
        let st = dec.addSource(i, pkts[i], cfg.usePriority ? i % 3 : 0);
        if (st === SERVAL_STATUS.DRAIN) {
          while (dec.popRecoveredView()) totalRecovered++;
          st = dec.addSource(i, pkts[i], cfg.usePriority ? i % 3 : 0);
        }
      }
      const reps = stepRepairs[i];
      if (reps) {
        for (let r = 0; r < reps.length; r++) {
          let st = dec.addRepair(reps[r]);
          if (st === SERVAL_STATUS.DRAIN) {
            while (dec.popRecoveredView()) totalRecovered++;
            st = dec.addRepair(reps[r]);
          }
        }
      }
      while (dec.popRecoveredView()) totalRecovered++;
    }
    for (const tw of tailWires) {
      dec.addRepair(tw);
      while (dec.popRecoveredView()) totalRecovered++;
    }
  }
  const tDec1 = performance.now();

  const expectedRecovered = cfg.rounds * lost.reduce((a, b) => a + b, 0);
  assert.equal(totalRecovered, expectedRecovered, `${cfg.name}: expected ${expectedRecovered} recovered, got ${totalRecovered}`);

  enc.destroy();
  dec.destroy();

  const totalBytes = cfg.rounds * cfg.numPackets * cfg.S;
  const encMBps = totalBytes / (1024 * 1024) / ((tEnc1 - tEnc0) / 1000);
  const decMBps = totalBytes / (1024 * 1024) / ((tDec1 - tDec0) / 1000);
  return { encMBps, decMBps };
}

async function main() {
  const wasmDir = resolveWasmDir();
  const simdPath = path.join(wasmDir, "serval_simd128.wasm");
  const scalarPath = path.join(wasmDir, "serval_scalar.wasm");
  const relaxedPath = path.join(wasmDir, "serval_relaxed_simd128.wasm");
  const hasRelaxed = fs.existsSync(relaxedPath);
  const simdSize = fs.statSync(simdPath).size;
  const scalarSize = fs.statSync(scalarPath).size;

  const simdMod = await loadServalWasm(simdPath);
  const scalarMod = await loadServalWasm(scalarPath);
  const relaxedMod = hasRelaxed ? await loadServalWasm(relaxedPath) : null;

  // 1. Zero-import & C99 ABI introspection verification
  assert.equal(WebAssembly.Module.imports(simdMod.module).length, 0, "serval_simd128.wasm must have 0 host imports");
  assert.equal(WebAssembly.Module.imports(scalarMod.module).length, 0, "serval_scalar.wasm must have 0 host imports");
  assert.equal(simdMod.version(), "3.0.0");
  assert.equal(scalarMod.version(), "3.0.0");
  assert.equal(simdMod.activeIsa(), SERVAL_ISA.WASM_SIMD128);
  assert.equal(scalarMod.activeIsa(), SERVAL_ISA.SCALAR);
  assert.equal(simdMod.isaSupported(SERVAL_ISA.WASM_SIMD128), true);
  assert.equal(scalarMod.isaSupported(SERVAL_ISA.WASM_SIMD128), false);
  if (relaxedMod) {
    assert.equal(
      WebAssembly.Module.imports(relaxedMod.module).length,
      0,
      "serval_relaxed_simd128.wasm must have 0 host imports"
    );
    assert.equal(relaxedMod.version(), "3.0.0");
    assert.equal(relaxedMod.activeIsa(), SERVAL_ISA.WASM_SIMD128);
    assert.equal(relaxedMod.isaSupported(SERVAL_ISA.WASM_SIMD128), true);
  }

  // Verify loadServalWasmAuto fallback order & rejection of missing/invalid modules
  {
    const simdBytes = fs.readFileSync(simdPath);
    const scalarBytes = fs.readFileSync(scalarPath);
    const relaxedBytes = hasRelaxed ? fs.readFileSync(relaxedPath) : null;
    if (relaxedBytes && WebAssembly.validate(relaxedBytes)) {
      const autoRel = await loadServalWasmAuto((fn) =>
        fn === "serval_relaxed_simd128.wasm" ? relaxedBytes : fn === "serval_simd128.wasm" ? simdBytes : scalarBytes
      );
      assert.equal(autoRel.tier, "relaxed_simd128");
      assert.equal(autoRel.codec.activeIsa(), SERVAL_ISA.WASM_SIMD128);
    }
    const autoSimd = await loadServalWasmAuto((fn) =>
      fn === "serval_relaxed_simd128.wasm" ? new Uint8Array([0, 1, 2]) : fn === "serval_simd128.wasm" ? simdBytes : scalarBytes
    );
    assert.equal(autoSimd.tier, "simd128");
    const autoScal = await loadServalWasmAuto((fn) => (fn === "serval_scalar.wasm" ? scalarBytes : null));
    assert.equal(autoScal.tier, "scalar");
    await assert.rejects(() => loadServalWasmAuto(() => null), WebAssembly.CompileError);
  }

  console.log(
    `[Serval WASM] Loaded 0-import reactors: serval_simd128.wasm (${simdSize} B, active_isa=WASM_SIMD128)` +
      (relaxedMod ? `, serval_relaxed_simd128.wasm (${fs.statSync(relaxedPath).size} B)` : "") +
      ` & serval_scalar.wasm (${scalarSize} B, active_isa=SCALAR)`
  );

  runHostileContractSuite(simdMod, scalarMod);

  // 2. Bit-exact cross-module wire & recovery parity across all Serval engines
  const paritySuites = [
    {
      label: "GENERAL (Rolling R4 + Cauchy + M2-DEC, W=128, S=1408, VARLEN)",
      W: 128,
      S: 1408,
      mode: SERVAL_MODE.GENERAL,
      framing: SERVAL_FRAMING.VARLEN,
      usePriority: false,
      totalPackets: 320,
      lossPct: 16,
      burstStart: 110,
      burstLen: 10,
      repairEvery: 4,
      repairsPerStep: 2,
      seed: 0x101,
    },
    {
      label: "TINY (67-byte T32, W=64, S=48, VARLEN)",
      W: 64,
      S: 48,
      mode: SERVAL_MODE.TINY,
      framing: SERVAL_FRAMING.VARLEN,
      usePriority: false,
      totalPackets: 240,
      lossPct: 18,
      burstStart: 80,
      burstLen: 8,
      repairEvery: 3,
      repairsPerStep: 2,
      seed: 0x202,
    },
    {
      label: "PRIORITY_8 (3-tier GF(2^8)+GF(2^32) UEP, W=128, S=1200, VARLEN)",
      W: 128,
      S: 1200,
      mode: SERVAL_MODE.PRIORITY,
      framing: SERVAL_FRAMING.VARLEN,
      usePriority: true,
      totalPackets: 240,
      lossPct: 15,
      burstStart: 90,
      burstLen: 8,
      repairEvery: 3,
      repairsPerStep: 2,
      seed: 0x303,
    },
    {
      label: "PRIORITY_16 (3-tier GF(2^16) UEP + SIMD128 deinterleave2, W=200, S=1024, FIXED)",
      W: 200,
      S: 1024,
      mode: SERVAL_MODE.PRIORITY_16,
      framing: SERVAL_FRAMING.FIXED_SIZE,
      usePriority: true,
      totalPackets: 220,
      lossPct: 15,
      burstStart: 70,
      burstLen: 8,
      repairEvery: 3,
      repairsPerStep: 2,
      seed: 0x404,
    },
  ];


  // SV-BUG-10 [P2]: Single-call WASM throws attach err.status === SERVAL_STATUS.<CODE>
  {
    const enc = scalarMod.createEncoder({
      mode: SERVAL_MODE.GENERAL,
      framing: SERVAL_FRAMING.FIXED_SIZE,
      windowPackets: 16,
      maxPacketBytes: 64,
    });
    try {
      let caught = null;
      try {
        // Emitting repair before any source packet triggers SERVAL_EMPTY / status error
        enc.emitRepairView();
      } catch (e) {
        caught = e;
      }
      assert(caught instanceof Error, "expected emitRepair on empty encoder to throw");
      assert.strictEqual(caught.status, SERVAL_STATUS.EMPTY, `expected err.status === EMPTY, got ${caught?.status}`);

      let caughtInvalid = null;
      try {
        enc.addSource(new Uint8Array(32)); // wrong fixed size -> SERVAL_SIZE
      } catch (e) {
        caughtInvalid = e;
      }
      assert(caughtInvalid instanceof Error, "expected wrong fixed-size addSource to throw");
      assert.strictEqual(caughtInvalid.status, SERVAL_STATUS.SIZE, `expected err.status === SIZE, got ${caughtInvalid?.status}`);
      console.log("  [PASS] SV-BUG-10 single-call WASM err.status property");
    } finally {
      enc.destroy();
    }
  }

  for (const suite of paritySuites) {
    const digStrict = verifyStreamingParity(simdMod, scalarMod, suite);
    if (relaxedMod) {
      const digRelaxed = verifyStreamingParity(relaxedMod, scalarMod, suite);
      assert.equal(digRelaxed.wireDigest, digStrict.wireDigest, `${suite.label}: relaxed vs strict wire SHA-256 mismatch`);
      assert.equal(digRelaxed.recDigest, digStrict.recDigest, `${suite.label}: relaxed vs strict recovery SHA-256 mismatch`);
    }
    console.log(
      `  [PASS] Bit-exact wire & recovery parity: ${suite.label} (wire_sha256=${digStrict.wireDigest.slice(0, 16)}, rec_sha256=${digStrict.recDigest.slice(0, 16)})`
    );
  }

  // Round-6 [SV-R6-06]: Intra-arena WASM metadata view overlap in addRepairBatch + byteOffset === 0 check!
  {
    const r6Params = { windowPackets: 32, maxPacketBytes: 64, mode: SERVAL_MODE.GENERAL, framing: SERVAL_FRAMING.VARLEN };
    const enc = simdMod.createEncoder(r6Params, SERVAL_ISA.WASM_SIMD128, 8);
    const dec = simdMod.createDecoder(r6Params, { isa: SERVAL_ISA.WASM_SIMD128 }, 8);
    try {
      // byteOffset === 0 zero-length WASM view must be accepted as a valid 0-byte varlen packet
      const zeroAtZero = simdMod.view(0, 0);
      assert.equal(zeroAtZero.byteOffset, 0);
      assert.equal(enc.addSource(zeroAtZero), 0n);

      const p1 = new Uint8Array(23);
      for (let i = 0; i < p1.length; i++) p1[i] = (i * 13 + 7) & 0xff;
      assert.equal(enc.addSource(p1), 1n);

      const r0 = enc.emitRepairCopy({ scope: SERVAL_SCOPE.TAIL }).wire;
      const r1 = enc.emitRepairCopy({ scope: SERVAL_SCOPE.TAIL }).wire;

      // Stage r1 inside dec's internal metadata region [_spansPtr .. _srcPtr) BEFORE addRepairBatch
      // overwrites _spansPtr/_statusesPtr in iteration 0!
      const metaView = simdMod.view(dec._spansPtr, r1.byteLength);
      metaView.set(r1);

      const res = dec.addRepairBatch([r0, metaView]);
      assert.equal(res.status, SERVAL_STATUS.OK);
      assert.equal(res.consumed, 2);
      assert.equal(res.statuses[0], SERVAL_STATUS.OK);
      assert.equal(res.statuses[1], SERVAL_STATUS.OK);

      const rec0 = dec.popRecoveredCopy();
      assert.ok(rec0 !== null);
      assert.equal(rec0.seq, 0n);
      assert.equal(rec0.bytes, 0);

      const rec1 = dec.popRecoveredCopy();
      assert.ok(rec1 !== null);
      assert.equal(rec1.seq, 1n);
      assert.equal(rec1.bytes, p1.length);
      assert.deepEqual(rec1.payload, p1);
      console.log("  [PASS] Round-6 WASM intra-arena metadata overlap & byteOffset===0 checks");
    } finally {
      dec.destroy();
      enc.destroy();
    }
  }

  // 3. Live Node V8 SIMD128 vs Scalar Throughput Benchmarks
  const benches = [
    { name: "GENERAL R4 + M2-DEC (W=128, S=1408, 20% loss)", W: 128, S: 1408, mode: SERVAL_MODE.GENERAL, usePriority: false, numPackets: 1000, rounds: 10 },
    { name: "PRIORITY_16 UEP (W=128, S=1200, 20% loss)", W: 128, S: 1200, mode: SERVAL_MODE.PRIORITY_16, usePriority: true, numPackets: 600, rounds: 8 },
    { name: "TINY 67B T32 (W=64, S=64, 20% loss)", W: 64, S: 64, mode: SERVAL_MODE.TINY, usePriority: false, numPackets: 2000, rounds: 12 },
  ];

  console.log("\n| Workload (Node V8) | Scalar Enc (MB/s) | SIMD128 Enc (MB/s) | Enc Speedup | Scalar Dec (MB/s) | SIMD128 Dec (MB/s) | Dec Speedup |");
  console.log("|---|---:|---:|---:|---:|---:|---:|");
  for (const b of benches) {
    // Warmup both
    benchMode(scalarMod, SERVAL_ISA.SCALAR, { ...b, rounds: 2 });
    benchMode(simdMod, SERVAL_ISA.WASM_SIMD128, { ...b, rounds: 2 });
    const sc = benchMode(scalarMod, SERVAL_ISA.SCALAR, b);
    const sm = benchMode(simdMod, SERVAL_ISA.WASM_SIMD128, b);
    const encSpd = sm.encMBps / sc.encMBps;
    const decSpd = sm.decMBps / sc.decMBps;
    console.log(
      `| ${b.name} | ${sc.encMBps.toFixed(1)} | ${sm.encMBps.toFixed(1)} | **${encSpd.toFixed(2)}x** | ${sc.decMBps.toFixed(1)} | ${sm.decMBps.toFixed(1)} | **${decSpd.toFixed(2)}x** |`
    );
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
