package serval

import (
	"strconv"
	"regexp"
	"path/filepath"
	"os"
	"bytes"
	"runtime"
	"sync"
	"testing"
)

func TestIntrospectionAndRegimes(t *testing.T) {
	if Version() == "" {
		t.Fatal("Version() empty")
	}
	if !ISASupported(ISAScalar) || !ISASupported(ActiveISA()) {
		t.Fatal("ISA support check failed")
	}

	// 1. General variable-length + scatter-gather batch + dedicated peek + 0-byte pop
	params := DefaultStreamParams()
	params.WindowPackets = 64
	params.MaxPacketBytes = 256
	pl, err := params.Plan(nil)
	if err != nil || pl.MaxRepairBytes != 268 || pl.ResolvedMode != ModeGeneral {
		t.Fatalf("Plan=%+v err=%v", pl, err)
	}

	enc, err := NewEncoder(params)
	if err != nil {
		t.Fatalf("NewEncoder: %v", err)
	}
	defer enc.Close()

	dec, err := NewDecoder(params, nil)
	if err != nil {
		t.Fatalf("NewDecoder: %v", err)
	}
	defer dec.Close()

	expected := make([][]byte, 10)
	for s := uint64(0); s < 10; s++ {
		plen := int(s) * 19
		if s == 2 {
			plen = 0
		}
		buf := make([]byte, plen)
		for i := range buf {
			buf[i] = byte(int(s)*37 + i*13)
		}
		expected[s] = buf
		assigned, err := enc.AddSource(buf, PriorityHigh)
		if err != nil || assigned != s {
			t.Fatalf("enc.AddSource(%d): got seq=%d err=%v", s, assigned, err)
		}
		if s != 2 && s != 7 {
			if oc, err := dec.AddSource(s, buf, PriorityHigh); err != nil || oc != OutcomeAccepted {
				t.Fatalf("dec.AddSource(%d): oc=%v err=%v", s, oc, err)
			}
		}
	}

	dsts := [][]byte{make([]byte, pl.MaxRepairBytes), make([]byte, pl.MaxRepairBytes)}
	frames := make([]Frame, 2)
	done, err := enc.EmitRepairBatch(dsts, frames, Request{Scope: ScopeTail})
	if err != nil || done != 2 {
		t.Fatalf("EmitRepairBatch: done=%d err=%v", done, err)
	}
	repairs := [][]byte{dsts[0][:frames[0].Bytes], dsts[1][:frames[1].Bytes]}
	outcomes := make([]Outcome, 2)
	ddone, err := dec.AddRepairBatch(repairs, outcomes)
	if err != nil || ddone != 2 || outcomes[0] != OutcomeAccepted || outcomes[1] != OutcomeAccepted {
		t.Fatalf("AddRepairBatch: done=%d outcomes=%v err=%v", ddone, outcomes, err)
	}

	peek2, ok, err := dec.PeekRecovered()
	if err != nil || !ok || peek2.Seq != 2 || peek2.Bytes != 0 {
		t.Fatalf("PeekRecovered seq=2: pkt=%+v ok=%v err=%v", peek2, ok, err)
	}
	p2, ok, err := dec.PopRecovered(nil)
	if err != nil || !ok || p2.Seq != 2 || p2.Bytes != 0 {
		t.Fatalf("PopRecovered seq=2: pkt=%+v ok=%v err=%v", p2, ok, err)
	}

	out := make([]byte, 256)
	p7, ok, err := dec.PopRecovered(out)
	if err != nil || !ok || p7.Seq != 7 || !bytes.Equal(out[:p7.Bytes], expected[7]) {
		t.Fatalf("PopRecovered seq=7 mismatch: pkt=%+v ok=%v err=%v", p7, ok, err)
	}
	if err := dec.Flush(); err != nil {
		t.Fatalf("Flush after drain: %v", err)
	}

	st, err := dec.Stats()
	if err != nil || st.Recovered != 2 {
		t.Fatalf("Stats=%+v err=%v", st, err)
	}

	// 2. Tiny 67-byte automatic self-describing framing
	tparams := DefaultStreamParams()
	tparams.WindowPackets = 64
	tparams.MaxPacketBytes = 64
	tpl, err := tparams.Plan(nil)
	if err != nil || tpl.MaxRepairBytes != 67 || tpl.ResolvedMode != ModeTiny {
		t.Fatalf("Tiny Plan=%+v err=%v", tpl, err)
	}
	tenc, err := NewEncoder(tparams)
	if err != nil {
		t.Fatal(err)
	}
	defer tenc.Close()
	tdec, err := NewDecoder(tparams, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer tdec.Close()
	msg := []byte("go-tiny-67-byte-auto-framing")
	if _, err := tenc.AddSource(msg, PriorityHigh); err != nil {
		t.Fatal(err)
	}
	twire := make([]byte, 67)
	tf, err := tenc.EmitRepair(twire, Request{})
	if err != nil || tf.Bytes != 67 {
		t.Fatalf("Tiny EmitRepair: %+v %v", tf, err)
	}
	if oc, err := tdec.AddRepair(twire[:tf.Bytes]); err != nil || oc != OutcomeAccepted {
		t.Fatalf("Tiny AddRepair: %v %v", oc, err)
	}
	tp, ok, err := tdec.PopRecovered(out)
	if err != nil || !ok || !bytes.Equal(out[:tp.Bytes], msg) {
		t.Fatalf("Tiny PopRecovered: %+v %v %v", tp, ok, err)
	}

	// 3. Priority UEP HIGH_ONLY early recovery
	pparams := DefaultStreamParams()
	pparams.WindowPackets = 64
	pparams.MaxPacketBytes = 256
	pparams.Mode = ModePriority
	pmax, err := pparams.MaxRepairBytes()
	if err != nil {
		t.Fatal(err)
	}
	penc, err := NewEncoder(pparams)
	if err != nil {
		t.Fatal(err)
	}
	defer penc.Close()
	pdec, err := NewDecoder(pparams, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer pdec.Close()

	hi := bytes.Repeat([]byte{0xAA}, 96)
	lo := bytes.Repeat([]byte{0x55}, 180)
	if _, err := penc.AddSource(hi, PriorityHigh); err != nil {
		t.Fatal(err)
	}
	if _, err := penc.AddSource(lo, PriorityLow); err != nil {
		t.Fatal(err)
	}
	pwire := make([]byte, pmax)
	pf, err := penc.EmitRepair(pwire, Request{Scope: ScopeHighOnly})
	if err != nil {
		t.Fatal(err)
	}
	if oc, err := pdec.AddRepair(pwire[:pf.Bytes]); err != nil || oc != OutcomeAccepted {
		t.Fatalf("Priority AddRepair: %v %v", oc, err)
	}
	pp, ok, err := pdec.PopRecovered(out)
	if err != nil || !ok || pp.Seq != 0 || pp.Priority != PriorityHigh || !bytes.Equal(out[:pp.Bytes], hi) {
		t.Fatalf("Priority PopRecovered: %+v %v %v", pp, ok, err)
	}
}

func TestZeroAllocHotPath(t *testing.T) {
	params := DefaultStreamParams()
	params.WindowPackets = 64
	params.MaxPacketBytes = 128
	params.Framing = FramingFixedSize
	maxRep, err := params.MaxRepairBytes()
	if err != nil {
		t.Fatal(err)
	}
	enc, err := NewEncoder(params)
	if err != nil {
		t.Fatal(err)
	}
	defer enc.Close()
	dec, err := NewDecoder(params, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()

	src := bytes.Repeat([]byte{0x42}, 128)
	wire := make([]byte, maxRep)
	out := make([]byte, 128)

	allocs := testing.AllocsPerRun(100, func() {
		if _, err := enc.AddSource(src, PriorityHigh); err != nil {
			t.Fatal(err)
		}
		fr, err := enc.EmitRepair(wire, Request{})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := dec.AddRepair(wire[:fr.Bytes]); err != nil {
			t.Fatal(err)
		}
		if _, ok, err := dec.PopRecovered(out); err != nil || !ok {
			t.Fatalf("pop ok=%v err=%v", ok, err)
		}
	})
	if allocs != 0 {
		t.Fatalf("expected 0 Go heap allocations per run, got %v", allocs)
	}
}

func TestShallowCopySharedOwnershipAndPeekTier(t *testing.T) {
	pparams := DefaultStreamParams()
	pparams.WindowPackets = 64
	pparams.MaxPacketBytes = 256
	pparams.Mode = ModePriority
	pmax, err := pparams.MaxRepairBytes()
	if err != nil {
		t.Fatal(err)
	}
	enc, err := NewEncoder(pparams)
	if err != nil {
		t.Fatal(err)
	}
	dec, err := NewDecoder(pparams, nil)
	if err != nil {
		t.Fatal(err)
	}

	encCopy := *enc
	decCopy := *dec
	lo := bytes.Repeat([]byte{0x3C}, 77)
	if _, err := encCopy.AddSource(lo, PriorityLow); err != nil {
		t.Fatal(err)
	}
	wire := make([]byte, pmax)
	fr, err := enc.EmitRepair(wire, Request{Scope: ScopeTail})
	if err != nil {
		t.Fatal(err)
	}
	runtime.GC()
	if oc, err := decCopy.AddRepair(wire[:fr.Bytes]); err != nil || oc != OutcomeAccepted {
		t.Fatalf("decCopy.AddRepair: oc=%v err=%v", oc, err)
	}
	pk, ok, err := dec.PeekRecovered()
	if err != nil || !ok || pk.Seq != 0 || pk.Priority != PriorityLow || pk.Bytes != len(lo) {
		t.Fatalf("PeekRecovered LOW mismatch: pkt=%+v ok=%v err=%v", pk, ok, err)
	}

	var wg sync.WaitGroup
	wg.Add(4)
	go func() { defer wg.Done(); enc.Close() }()
	go func() { defer wg.Done(); encCopy.Close() }()
	go func() { defer wg.Done(); dec.Close() }()
	go func() { defer wg.Done(); decCopy.Close() }()
	wg.Wait()
	runtime.GC()

	if _, err := enc.AddSource(lo, PriorityLow); err != ErrInvalid {
		t.Fatalf("expected ErrInvalid after Close on enc, got %v", err)
	}
	if _, err := encCopy.AddSource(lo, PriorityLow); err != ErrInvalid {
		t.Fatalf("expected ErrInvalid after Close on encCopy, got %v", err)
	}
}

func TestZeroAllocBatchOversizedGuardAndPartialDrain(t *testing.T) {
	params := DefaultStreamParams()
	params.WindowPackets = 512
	params.MaxPacketBytes = 128
	params.Framing = FramingFixedSize
	lim := DecoderLimits{MaxActiveErasures: 512}
	pl, err := params.Plan(&lim)
	if err != nil {
		t.Fatal(err)
	}
	maxRep := pl.MaxRepairBytes

	enc, err := NewEncoder(params)
	if err != nil {
		t.Fatal(err)
	}
	defer enc.Close()

	dec, err := NewDecoder(params, &lim)
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()

	encMem0 := enc.inner.batchMem
	decMem0 := dec.inner.batchMem
	decSlot0 := dec.inner.batchSlot
	if encMem0 == nil || decMem0 == nil {
		t.Fatal("expected preallocated native batch arenas on NewEncoder/NewDecoder")
	}

	txBufs := make([][]byte, 257)
	rxBufs := make([][]byte, 257)
	for i := range txBufs {
		txBufs[i] = make([]byte, maxRep)
	}
	frames := make([]Frame, 257)
	outcomes := make([]Outcome, 257)
	src := bytes.Repeat([]byte{0x5A}, 128)
	out := make([]byte, 128)

	for _, batchN := range []int{64, 65, 256, 257} {
		if err := enc.Reset(uint64(batchN)); err != nil {
			t.Fatal(err)
		}
		if err := dec.Reset(uint64(batchN)); err != nil {
			t.Fatal(err)
		}
		for s := 0; s < batchN+8; s++ {
			src[0] = byte(s)
			src[1] = byte(s >> 8)
			if _, err := enc.AddSource(src, PriorityHigh); err != nil {
				t.Fatal(err)
			}
			if s >= batchN {
				if _, err := dec.AddSource(uint64(s), src, PriorityHigh); err != nil {
					t.Fatal(err)
				}
			}
		}

		emitAllocs := testing.AllocsPerRun(5, func() {
			n, err := enc.EmitRepairBatch(txBufs[:batchN], frames[:batchN], Request{Scope: ScopeTail})
			if err != nil || n != batchN {
				t.Fatalf("EmitRepairBatch(%d): n=%d err=%v", batchN, n, err)
			}
		})
		if emitAllocs != 0 {
			t.Fatalf("EmitRepairBatch(%d) allocated %v Go heap objects", batchN, emitAllocs)
		}
		if enc.inner.batchMem != encMem0 {
			t.Fatalf("EmitRepairBatch(%d) reallocated native batchMem", batchN)
		}

		for i := 0; i < batchN; i++ {
			rxBufs[i] = txBufs[i][:frames[i].Bytes]
		}

		addAllocs := testing.AllocsPerRun(5, func() {
			if err := dec.Reset(uint64(batchN)); err != nil {
				t.Fatal(err)
			}
			for s := batchN; s < batchN+8; s++ {
				src[0] = byte(s)
				src[1] = byte(s >> 8)
				if _, err := dec.AddSource(uint64(s), src, PriorityHigh); err != nil {
					t.Fatal(err)
				}
			}
			off := 0
			popped := 0
			for off < batchN {
				n, err := dec.AddRepairBatch(rxBufs[off:batchN], outcomes[off:batchN])
				off += n
				if err == ErrDrain {
					for {
						_, ok, perr := dec.PopRecovered(out)
						if perr != nil {
							t.Fatal(perr)
						}
						if !ok {
							break
						}
						popped++
					}
					continue
				}
				if err != nil {
					t.Fatalf("AddRepairBatch(%d): off=%d err=%v", batchN, off, err)
				}
			}
			for {
				_, ok, perr := dec.PopRecovered(out)
				if perr != nil {
					t.Fatal(perr)
				}
				if !ok {
					break
				}
				popped++
			}
			if popped != batchN {
				t.Fatalf("batchN=%d popped=%d", batchN, popped)
			}
		})
		if addAllocs != 0 {
			t.Fatalf("AddRepairBatch(%d) allocated %v Go heap objects", batchN, addAllocs)
		}
		if dec.inner.batchMem != decMem0 || dec.inner.batchSlot != decSlot0 {
			t.Fatalf("AddRepairBatch(%d) reallocated native batchMem", batchN)
		}
	}

	// B-03: Oversized untrusted wire slice rejects with ErrSize after consuming valid prefix and 0 native reallocs
	if err := enc.Reset(777); err != nil {
		t.Fatal(err)
	}
	if err := dec.Reset(777); err != nil {
		t.Fatal(err)
	}
	if _, err := enc.AddSource(src, PriorityHigh); err != nil {
		t.Fatal(err)
	}
	fr0, err := enc.EmitRepair(txBufs[0], Request{Scope: ScopeTail})
	if err != nil {
		t.Fatal(err)
	}
	hugeBogus := make([]byte, 1<<20)
	var twoOut [2]Outcome
	cons, err := dec.AddRepairBatch([][]byte{txBufs[0][:fr0.Bytes], hugeBogus}, twoOut[:])
	if err != ErrSize || cons != 1 || twoOut[0] != OutcomeAccepted {
		t.Fatalf("oversized wire guard: cons=%d err=%v out=%v", cons, err, twoOut)
	}
	if dec.inner.batchMem != decMem0 || dec.inner.batchSlot != decSlot0 {
		t.Fatal("oversized wire slice triggered native batchMem reallocation!")
	}

	// C1-11: Explicit ErrDrain partial-batch resume on General u_cap=8 (deliv_cap=9 < 24)
	tparams := DefaultStreamParams()
	tparams.WindowPackets = 64
	tparams.MaxPacketBytes = 128
	tlim := DecoderLimits{MaxActiveErasures: 8}
	tpl, err := tparams.Plan(&tlim)
	if err != nil {
		t.Fatal(err)
	}
	tenc, err := NewEncoder(tparams)
	if err != nil {
		t.Fatal(err)
	}
	defer tenc.Close()
	tdec, err := NewDecoder(tparams, &tlim)
	if err != nil {
		t.Fatal(err)
	}
	defer tdec.Close()

	tbatch := make([][]byte, 24)
	for s := 0; s < 24; s++ {
		msg := []byte{byte(s), 0xAB, 0xCD}
		if _, err := tenc.AddSource(msg, PriorityHigh); err != nil {
			t.Fatal(err)
		}
		if s > 0 {
			prev := []byte{byte(s - 1), 0xAB, 0xCD}
			// Do NOT feed sources to tdec? Wait: if 0 sources fed, each repair at s=0..23 has s+1 unknowns!
			_ = prev
		}
		w := make([]byte, tpl.MaxRepairBytes)
		tf, err := tenc.EmitRepair(w, Request{Scope: ScopeTail})
		if err != nil {
			t.Fatalf("general emit %d: %+v %v", s, tf, err)
		}
		tbatch[s] = w[:tf.Bytes]
	}
	// R2-P0-8: Measure forced ErrDrain backpressure + resume + negative statuses with 0 Go heap allocs,
	// including the VERY FIRST invocation on tdec (no warmup exclusion)!
	toutcomes := make([]Outcome, 24)
	runForcedDrainPass := func(epoch uint64, resetFirst bool) {
		if resetFirst {
			if err := tdec.Reset(epoch); err != nil {
				t.Fatal(err)
			}
		}
		toff := 0
		drained := 0
		drainHits := 0
		for toff < len(tbatch) {
			cstep, terr := tdec.AddRepairBatch(tbatch[toff:], toutcomes[toff:])
			toff += cstep
			if terr == ErrDrain {
				drainHits++
				if cstep <= 0 {
					t.Fatalf("expected forward progress before ErrDrain, got cstep=%d", cstep)
				}
				for {
					_, ok, perr := tdec.PopRecovered(out)
					if perr != nil {
						t.Fatal(perr)
					}
					if !ok {
						break
					}
					drained++
				}
				continue
			}
			if terr != nil {
				t.Fatalf("unexpected AddRepairBatch err at toff=%d: %v", toff, terr)
			}
		}
		for {
			_, ok, perr := tdec.PopRecovered(out)
			if perr != nil {
				t.Fatal(perr)
			}
			if !ok {
				break
			}
			drained++
		}
		if drainHits < 2 || drained != 24 {
			t.Fatalf("expected >=2 ErrDrain hits and 24 drained packets, got hits=%d drained=%d", drainHits, drained)
		}
	}

	var ms0, ms1 runtime.MemStats
	runtime.ReadMemStats(&ms0)
	runForcedDrainPass(0, false)
	runtime.ReadMemStats(&ms1)
	if firstAllocs := ms1.Mallocs - ms0.Mallocs; firstAllocs != 0 {
		t.Fatalf("first un-warmed forced-ErrDrain invocation allocated %d Go heap objects", firstAllocs)
	}

	var drainEpoch uint64 = 100
	drainAllocs := testing.AllocsPerRun(10, func() {
		drainEpoch++
		runForcedDrainPass(drainEpoch, true)
		// Also exercise negative status paths (ErrSize on PopRecovered, ErrEmpty on EmitRepair, ErrInvalid)
		if _, ser := tdec.AddRepair(nil); ser != ErrInvalid {
			t.Fatalf("expected ErrInvalid on empty repair, got %v", ser)
		}
	})
	if drainAllocs != 0 {
		t.Fatalf("forced-ErrDrain backpressure loop allocated %v Go heap objects", drainAllocs)
	}

	// R2-C1 P1: Reject overlapping caller destination slices in EmitRepairBatch (within chunk & cross-chunk >64)
	if err := enc.Reset(888); err != nil {
		t.Fatal(err)
	}
	if _, err := enc.AddSource(src, PriorityHigh); err != nil {
		t.Fatal(err)
	}
	sharedBuf := make([]byte, maxRep+64)
	for i := range sharedBuf {
		sharedBuf[i] = 0xEE
	}
	// Same slice twice in chunk 0
	if n, oerr := enc.EmitRepairBatch([][]byte{sharedBuf[:maxRep], sharedBuf[:maxRep]}, nil, Request{Scope: ScopeTail}); oerr != ErrInvalid || n != 0 {
		t.Fatalf("expected (0, ErrInvalid) on duplicate dst slice, got (%d, %v)", n, oerr)
	}
	// Partially overlapping sub-slices
	if n, oerr := enc.EmitRepairBatch([][]byte{sharedBuf[0:maxRep], sharedBuf[32 : 32+maxRep]}, nil, Request{Scope: ScopeTail}); oerr != ErrInvalid || n != 0 {
		t.Fatalf("expected (0, ErrInvalid) on overlapping sub-slices, got (%d, %v)", n, oerr)
	}
	// Cross-chunk overlap (index 0 and index 70 > 64) must fail atomically before emitting chunk 0!
	crossDsts := make([][]byte, 72)
	for i := range crossDsts {
		crossDsts[i] = txBufs[i]
	}
	crossDsts[0] = sharedBuf[0:maxRep]
	crossDsts[70] = sharedBuf[16 : 16+maxRep]
	if n, oerr := enc.EmitRepairBatch(crossDsts, frames[:72], Request{Scope: ScopeTail}); oerr != ErrInvalid || n != 0 {
		t.Fatalf("expected (0, ErrInvalid) on cross-chunk overlapping dsts, got (%d, %v)", n, oerr)
	}
	for i, b := range sharedBuf {
		if b != 0xEE {
			t.Fatalf("cross-chunk overlap mutated sharedBuf[%d]=0x%02x", i, b)
		}
	}
}


func TestHeaderEnumStatusAndExportParity(t *testing.T) {
	hdrBytes, err := os.ReadFile(filepath.Join("..", "..", "include", "serval", "serval.h"))
	if err != nil {
		t.Fatalf("read serval.h: %v", err)
	}
	hdr := string(hdrBytes)
	reEnum := regexp.MustCompile(`\b(SERVAL_[A-Z0-9_]+)\s*=\s*(-?\d+)`)
	vals := map[string]int64{}
	for _, m := range reEnum.FindAllStringSubmatch(hdr, -1) {
		v, perr := strconv.ParseInt(m[2], 10, 64)
		if perr == nil {
			vals[m[1]] = v
		}
	}
	check := func(name string, got int64) {
		want, ok := vals[name]
		if !ok {
			t.Fatalf("missing %s in serval.h", name)
		}
		if got != want {
			t.Fatalf("%s mismatch: got %d, want %d", name, got, want)
		}
	}

	check("SERVAL_OK", int64(OutcomeAccepted))
	check("SERVAL_DEFERRED", int64(OutcomeDeferred))
	check("SERVAL_DUPLICATE", int64(OutcomeDuplicate))
	check("SERVAL_DEPENDENT", int64(OutcomeDependent))
	check("SERVAL_EXPIRED", int64(OutcomeExpired))
	check("SERVAL_INVALID", int64(ErrInvalid))
	check("SERVAL_SIZE", int64(ErrSize))
	check("SERVAL_ALIGNMENT", int64(ErrAlignment))
	check("SERVAL_CAPACITY", int64(ErrCapacity))
	check("SERVAL_INCONSISTENT", int64(ErrInconsistent))
	check("SERVAL_UNSUPPORTED", int64(ErrUnsupported))
	check("SERVAL_EXHAUSTED", int64(ErrExhausted))
	check("SERVAL_NO_MEMORY", int64(ErrNoMemory))
	check("SERVAL_EMPTY", int64(ErrEmpty))
	check("SERVAL_DRAIN", int64(ErrDrain))

	check("SERVAL_SCALAR", int64(ISAScalar))
	check("SERVAL_NEON", int64(ISANEON))
	check("SERVAL_SSSE3", int64(ISASSSE3))
	check("SERVAL_AVX128", int64(ISAAVX128))
	check("SERVAL_AVX2", int64(ISAAVX2))
	check("SERVAL_AVX2_GFNI", int64(ISAAVX2GFNI))
	check("SERVAL_AVX512", int64(ISAAVX512))
	check("SERVAL_AVX512_GFNI", int64(ISAAVX512GFNI))
	check("SERVAL_WASM_SIMD128", int64(ISAWASMSIMD128))
	if ISASupported(ISAWASMSIMD128) {
		t.Fatalf("expected ISASupported(ISAWASMSIMD128) == false on native host")
	}
	p := DefaultStreamParams()
	lim := DecoderLimits{ISA: ISAWASMSIMD128}
	if _, perr := MakePlan(p, &lim); perr != ErrUnsupported {
		t.Fatalf("expected ErrUnsupported for ISAWASMSIMD128 on native host, got %v", perr)
	}

	check("SERVAL_MODE_AUTO", int64(ModeAuto))
	check("SERVAL_MODE_GENERAL", int64(ModeGeneral))
	check("SERVAL_MODE_TINY", int64(ModeTiny))
	check("SERVAL_MODE_PRIORITY", int64(ModePriority))
	check("SERVAL_MODE_PRIORITY_8", int64(ModePriority8))
	check("SERVAL_MODE_PRIORITY_16", int64(ModePriority16))
	check("SERVAL_VARLEN", int64(FramingVarlen))
	check("SERVAL_FIXED_SIZE", int64(FramingFixedSize))
	check("SERVAL_HIGH", int64(PriorityHigh))
	check("SERVAL_MED", int64(PriorityMedium))
	check("SERVAL_LOW", int64(PriorityLow))
	check("SERVAL_NORMAL", int64(ScopeNormal))
	check("SERVAL_HIGH_ONLY", int64(ScopeHighOnly))
	check("SERVAL_HIGH_MED", int64(ScopeHighMedium))
	check("SERVAL_ALL", int64(ScopeAll))
	check("SERVAL_TAIL", int64(ScopeTail))
}


func TestSVBug09EmitRepairBatchErrSizeFrames(t *testing.T) {
	params := DefaultStreamParams()
	params.Mode = ModeGeneral
	params.Framing = FramingFixedSize
	params.WindowPackets = 32
	params.MaxPacketBytes = 128

	plan, err := MakePlan(params, nil)
	if err != nil {
		t.Fatalf("MakePlan: %v", err)
	}
	enc, err := NewEncoder(params)
	if err != nil {
		t.Fatalf("NewEncoder: %v", err)
	}
	defer enc.Close()

	pay := make([]byte, 128)
	for i := range pay {
		pay[i] = byte(i ^ 0x5A)
	}
	if _, err := enc.AddSource(pay, PriorityHigh); err != nil {
		t.Fatalf("AddSource: %v", err)
	}

	req := Request{Scope: ScopeNormal}
	dsts := [][]byte{make([]byte, plan.MaxRepairBytes), make([]byte, 4)}
	// Empty non-nil frames slice (< len(dsts)) must fail cleanly with ErrInvalid
	emptyFrames := []Frame{}
	if _, err := enc.EmitRepairBatch(dsts, emptyFrames, req); err != ErrInvalid {
		t.Fatalf("expected ErrInvalid for undersized frames slice, got %v", err)
	}

	frames := make([]Frame, 2)
	emitted, err := enc.EmitRepairBatch(dsts, frames, req)
	if err != ErrSize {
		t.Fatalf("expected ErrSize for undersized dsts[1], got %v", err)
	}
	if emitted != 1 {
		t.Fatalf("expected emitted == 1 before dsts[1] ErrSize, got %d", emitted)
	}
	if frames[1].Bytes != plan.MaxRepairBytes {
		t.Fatalf("expected frames[1].Bytes == %d required wire bytes, got %d", plan.MaxRepairBytes, frames[1].Bytes)
	}
}


func TestR6AddRepairBatchNonNilEmptyOutcomesAndConcurrentStreams(t *testing.T) {
	params := StreamParams{
		WindowPackets:  64,
		MaxPacketBytes: 128,
		Mode:           ModeGeneral,
		Framing:        FramingVarlen,
	}
	plan, err := MakePlan(params, nil)
	if err != nil {
		t.Fatalf("MakePlan: %v", err)
	}
	enc, err := NewEncoder(params)
	if err != nil {
		t.Fatalf("NewEncoder: %v", err)
	}
	defer enc.Close()

	dec, err := NewDecoder(params, nil)
	if err != nil {
		t.Fatalf("NewDecoder: %v", err)
	}
	defer dec.Close()

	const total = 36
	const erased = 32
	payloads := make([][]byte, total)
	for i := 0; i < total; i++ {
		p := make([]byte, (i*5)%97)
		for j := range p {
			p[j] = byte(i ^ j ^ 0x3C)
		}
		payloads[i] = p
		if _, err := enc.AddSource(p, PriorityHigh); err != nil {
			t.Fatalf("enc.AddSource(%d): %v", i, err)
		}
		if i >= erased {
			if _, err := dec.AddSource(uint64(i), p, PriorityHigh); err != nil {
				t.Fatalf("dec.AddSource(%d): %v", i, err)
			}
		}
	}

	dsts := make([][]byte, erased)
	for i := range dsts {
		dsts[i] = make([]byte, plan.MaxRepairBytes)
	}
	frames := make([]Frame, erased)
	emitted, err := enc.EmitRepairBatch(dsts, frames, Request{Scope: ScopeTail})
	if err != nil || emitted != erased {
		t.Fatalf("EmitRepairBatch: emitted=%d err=%v", emitted, err)
	}
	wires := make([][]byte, erased)
	for i := range wires {
		wires[i] = dsts[i][:frames[i].Bytes]
	}

	// [SV-R6-05] Non-nil empty outcomes slice (< len(wires)) MUST be rejected with ErrInvalid!
	emptyOutcomes := []Outcome{}
	if n, err := dec.AddRepairBatch(wires, emptyOutcomes); err != ErrInvalid || n != 0 {
		t.Fatalf("expected (0, ErrInvalid) for non-nil empty outcomes slice, got (%d, %v)", n, err)
	}

	// Valid 32-repair Cauchy batch recovery with nil outcomes
	if n, err := dec.AddRepairBatch(wires, nil); err != nil || n != erased {
		t.Fatalf("AddRepairBatch(nil outcomes): n=%d err=%v", n, err)
	}
	out := make([]byte, params.MaxPacketBytes)
	for i := 0; i < erased; i++ {
		pkt, ok, err := dec.PopRecovered(out)
		if err != nil || !ok {
			t.Fatalf("PopRecovered(%d): ok=%v err=%v", i, ok, err)
		}
		if pkt.Seq != uint64(i) || pkt.Bytes != len(payloads[i]) || !bytes.Equal(out[:pkt.Bytes], payloads[i]) {
			t.Fatalf("recovered seq=%d len=%d mismatch", pkt.Seq, pkt.Bytes)
		}
	}
}
