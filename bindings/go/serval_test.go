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

	// 1. General variable-length + batch + peek
	opts := DefaultOptions()
	opts.WindowPackets = 64
	opts.MaxPacketBytes = 256
	maxRep, err := opts.RepairMaxBytes()
	if err != nil || maxRep != 268 {
		t.Fatalf("RepairMaxBytes=%d err=%v", maxRep, err)
	}

	enc, err := NewEncoder(opts)
	if err != nil {
		t.Fatalf("NewEncoder: %v", err)
	}
	defer enc.Close()

	dec, err := NewDecoder(opts)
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
		if err := enc.AddSource(s, buf, PriorityHigh); err != nil {
			t.Fatalf("enc.AddSource(%d): %v", s, err)
		}
		if s != 2 && s != 7 {
			if oc, err := dec.AddSource(s, buf, PriorityHigh); err != nil || oc != OutcomeAccepted {
				t.Fatalf("dec.AddSource(%d): oc=%v err=%v", s, oc, err)
			}
		}
	}

	batchBuf := make([]byte, 2*maxRep)
	frames := make([]Frame, 2)
	done, err := enc.EmitRepairBatch(batchBuf, maxRep, frames, Request{Scope: ScopeTail})
	if err != nil || done != 2 {
		t.Fatalf("EmitRepairBatch: done=%d err=%v", done, err)
	}
	ddone, oc, err := dec.AddRepairBatch(batchBuf, maxRep, frames)
	if err != nil || ddone != 2 || oc != OutcomeAccepted {
		t.Fatalf("AddRepairBatch: done=%d oc=%v err=%v", ddone, oc, err)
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

	st, err := dec.Stats()
	if err != nil || st.Recovered != 2 {
		t.Fatalf("Stats=%+v err=%v", st, err)
	}

	// 2. Tiny 67-byte automatic framing
	topts := DefaultOptions()
	topts.WindowPackets = 64
	topts.MaxPacketBytes = 64
	tmax, err := topts.RepairMaxBytes()
	if err != nil || tmax != 67 {
		t.Fatalf("Tiny RepairMaxBytes=%d err=%v", tmax, err)
	}
	tenc, err := NewEncoder(topts)
	if err != nil {
		t.Fatal(err)
	}
	defer tenc.Close()
	tdec, err := NewDecoder(topts)
	if err != nil {
		t.Fatal(err)
	}
	defer tdec.Close()
	msg := []byte("go-tiny-67-byte-auto-framing")
	if err := tenc.AddSource(0, msg, PriorityHigh); err != nil {
		t.Fatal(err)
	}
	twire := make([]byte, 67)
	tf, err := tenc.EmitRepair(twire, Request{})
	if err != nil || tf.Bytes != 67 {
		t.Fatalf("Tiny EmitRepair: %+v %v", tf, err)
	}
	if oc, err := tdec.AddRepair(tf.End, twire); err != nil || oc != OutcomeAccepted {
		t.Fatalf("Tiny AddRepair: %v %v", oc, err)
	}
	tp, ok, err := tdec.PopRecovered(out[:64])
	if err != nil || !ok || !bytes.Equal(out[:tp.Bytes], msg) {
		t.Fatalf("Tiny PopRecovered: %+v %v %v", tp, ok, err)
	}

	// 3. Priority UEP HIGH_ONLY early recovery
	popts := DefaultOptions()
	popts.WindowPackets = 64
	popts.MaxPacketBytes = 256
	popts.EnablePriority = true
	pmax, err := popts.RepairMaxBytes()
	if err != nil {
		t.Fatal(err)
	}
	penc, err := NewEncoder(popts)
	if err != nil {
		t.Fatal(err)
	}
	defer penc.Close()
	pdec, err := NewDecoder(popts)
	if err != nil {
		t.Fatal(err)
	}
	defer pdec.Close()

	hi := bytes.Repeat([]byte{0xAA}, 96)
	lo := bytes.Repeat([]byte{0x55}, 180)
	if err := penc.AddSource(0, hi, PriorityHigh); err != nil {
		t.Fatal(err)
	}
	if err := penc.AddSource(1, lo, PriorityLow); err != nil {
		t.Fatal(err)
	}
	pwire := make([]byte, pmax)
	pf, err := penc.EmitRepair(pwire, Request{Scope: ScopeHighOnly})
	if err != nil {
		t.Fatal(err)
	}
	if oc, err := pdec.AddRepair(pf.End, pwire[:pf.Bytes]); err != nil || oc != OutcomeAccepted {
		t.Fatalf("Priority AddRepair: %v %v", oc, err)
	}
	pp, ok, err := pdec.PopRecovered(out)
	if err != nil || !ok || pp.Seq != 0 || pp.Priority != PriorityHigh || !bytes.Equal(out[:pp.Bytes], hi) {
		t.Fatalf("Priority PopRecovered: %+v %v %v", pp, ok, err)
	}
}

func TestZeroAllocHotPath(t *testing.T) {
	opts := DefaultOptions()
	opts.WindowPackets = 64
	opts.MaxPacketBytes = 128
	opts.FixedSize = true
	maxRep, err := opts.RepairMaxBytes()
	if err != nil {
		t.Fatal(err)
	}
	enc, err := NewEncoder(opts)
	if err != nil {
		t.Fatal(err)
	}
	defer enc.Close()
	dec, err := NewDecoder(opts)
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()

	src := bytes.Repeat([]byte{0x42}, 128)
	wire := make([]byte, maxRep)
	out := make([]byte, 128)
	var seq uint64

	allocs := testing.AllocsPerRun(100, func() {
		if err := enc.AddSource(seq, src, PriorityHigh); err != nil {
			t.Fatal(err)
		}
		fr, err := enc.EmitRepair(wire, Request{})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := dec.AddRepair(fr.End, wire[:fr.Bytes]); err != nil {
			t.Fatal(err)
		}
		if _, ok, err := dec.PopRecovered(out); err != nil || !ok {
			t.Fatalf("pop ok=%v err=%v", ok, err)
		}
		seq++
	})
	if allocs != 0 {
		t.Fatalf("expected 0 Go heap allocations per run, got %v", allocs)
	}
}

func TestShallowCopySharedOwnershipAndPeekTier(t *testing.T) {
	// P1-04: Priority peek reports LOW tier accurately
	popts := DefaultOptions()
	popts.WindowPackets = 64
	popts.MaxPacketBytes = 256
	popts.EnablePriority = true
	pmax, err := popts.RepairMaxBytes()
	if err != nil {
		t.Fatal(err)
	}
	enc, err := NewEncoder(popts)
	if err != nil {
		t.Fatal(err)
	}
	dec, err := NewDecoder(popts)
	if err != nil {
		t.Fatal(err)
	}

	// P1-06: Shallow struct copies share one owner without double-free or invalidation during GC
	encCopy := *enc
	decCopy := *dec
	lo := bytes.Repeat([]byte{0x3C}, 77)
	if err := encCopy.AddSource(0, lo, PriorityLow); err != nil {
		t.Fatal(err)
	}
	wire := make([]byte, pmax)
	fr, err := enc.EmitRepair(wire, Request{Scope: ScopeTail})
	if err != nil {
		t.Fatal(err)
	}
	runtime.GC()
	if oc, err := decCopy.AddRepair(fr.End, wire[:fr.Bytes]); err != nil || oc != OutcomeAccepted {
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

	if err := enc.AddSource(1, lo, PriorityLow); err != ErrInvalid {
		t.Fatalf("expected ErrInvalid after Close on enc, got %v", err)
	}
	if err := encCopy.AddSource(1, lo, PriorityLow); err != ErrInvalid {
		t.Fatalf("expected ErrInvalid after Close on encCopy, got %v", err)
	}
}
