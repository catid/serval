package serval

import (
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
	tp, ok, err := tdec.PopRecovered(out[:64])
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
