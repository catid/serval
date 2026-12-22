// Live Node.js V8 Zero-Import ABI, Bit-Exact Parity & SIMD128 vs Scalar Benchmark Suite for Serval.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

import {
  loadServalWasm,
  SERVAL_FRAMING,
  SERVAL_ISA,
  SERVAL_MODE,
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
    }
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
  const simdSize = fs.statSync(simdPath).size;
  const scalarSize = fs.statSync(scalarPath).size;

  const simdMod = await loadServalWasm(simdPath);
  const scalarMod = await loadServalWasm(scalarPath);

  // 1. Zero-import & C99 ABI introspection verification
  assert.equal(WebAssembly.Module.imports(simdMod.module).length, 0, "serval_simd128.wasm must have 0 host imports");
  assert.equal(WebAssembly.Module.imports(scalarMod.module).length, 0, "serval_scalar.wasm must have 0 host imports");
  assert.equal(simdMod.version(), "1.0.0");
  assert.equal(scalarMod.version(), "1.0.0");
  assert.equal(simdMod.activeIsa(), SERVAL_ISA.WASM_SIMD128);
  assert.equal(scalarMod.activeIsa(), SERVAL_ISA.SCALAR);
  assert.equal(simdMod.isaSupported(SERVAL_ISA.WASM_SIMD128), true);
  assert.equal(scalarMod.isaSupported(SERVAL_ISA.WASM_SIMD128), false);

  console.log(
    `[Serval WASM] Loaded 0-import reactors: serval_simd128.wasm (${simdSize} B, active_isa=WASM_SIMD128) & serval_scalar.wasm (${scalarSize} B, active_isa=SCALAR)`
  );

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

  for (const suite of paritySuites) {
    verifyStreamingParity(simdMod, scalarMod, suite);
    console.log(`  [PASS] Bit-exact wire & recovery parity: ${suite.label}`);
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
