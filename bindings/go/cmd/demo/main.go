package main

import (
	"bytes"
	"fmt"
	"log"

	serval "github.com/catid/serval/bindings/go"
)

func makePayload(seq uint64, n int) []byte {
	out := make([]byte, n)
	for i := range out {
		out[i] = byte((seq*131 ^ uint64(i)*17) & 0xff)
	}
	return out
}

func demoV1(threads uint32) error {
	cfg := serval.DefaultStreamConfig()
	cfg.PacketBytes = 1408
	cfg.WindowSize = 128

	var pool *serval.ThreadPool
	var err error
	if threads > 1 {
		pool, err = serval.NewThreadPool(threads)
		if err != nil {
			return err
		}
		defer pool.Close()
	}

	var enc *serval.StreamEncoder
	var dec *serval.StreamDecoder
	if pool != nil {
		enc, err = serval.NewStreamEncoderWithPool(cfg, pool)
		if err != nil {
			return err
		}
		dec, err = serval.NewStreamDecoderWithPool(cfg, pool)
		if err != nil {
			enc.Close()
			return err
		}
	} else {
		enc, err = serval.NewStreamEncoder(cfg)
		if err != nil {
			return err
		}
		dec, err = serval.NewStreamDecoder(cfg)
		if err != nil {
			enc.Close()
			return err
		}
	}
	defer enc.Close()
	defer dec.Close()

	dropped := map[uint64]bool{10: true, 11: true, 12: true, 42: true, 43: true}
	truth := map[uint64][]byte{}
	for seq := uint64(0); seq < 64; seq++ {
		p := makePayload(seq, cfg.PacketBytes)
		if err := enc.AddSourcePacket(seq, p); err != nil {
			return err
		}
		if dropped[seq] {
			truth[seq] = p
		} else if err := dec.AddSourcePacket(seq, p); err != nil {
			return err
		}
	}

	hdrs, reps, err := enc.EmitRepairBatch(uint32(len(dropped)))
	if err != nil {
		return err
	}
	if err := dec.AddRepairBatch(hdrs, reps); err != nil {
		return err
	}

	rec := 0
	for {
		seq, data, ok, err := dec.PopRecovered()
		if err != nil {
			return err
		}
		if !ok {
			break
		}
		if !bytes.Equal(truth[seq], data) {
			return fmt.Errorf("v1 mismatch on seq %d", seq)
		}
		rec++
	}
	if rec != len(dropped) {
		return fmt.Errorf("v1 recovered %d != %d", rec, len(dropped))
	}
	fmt.Printf("[Go   v1 %dT] W=128 S=1408B  dropped=%d repairs=%d  OK (%d packets recovered)\n",
		threads, len(dropped), len(reps), rec)
	return nil
}

func demoV2R(label string, law serval.V2CodingLaw) error {
	opts, err := serval.DefaultV2Options(serval.WireV2StreamR4)
	if err != nil {
		return err
	}
	opts.SetWindow(64)
	opts.SetPacketBytes(1408)
	opts.SetCodingLaw(law)
	var seed [32]byte
	for i := range seed {
		seed[i] = 0x2A
	}
	opts.SetCodeSeed(seed)

	enc, err := serval.NewStreamV2Encoder(opts)
	if err != nil {
		return err
	}
	defer enc.Close()
	dec, err := serval.NewStreamV2Decoder(opts)
	if err != nil {
		return err
	}
	defer dec.Close()

	dropped := map[uint64]bool{5: true, 6: true, 18: true, 19: true}
	truth := map[uint64][]byte{}
	got := map[uint64][]byte{}
	rOrd := uint64(0)

	for seq := uint64(0); seq < 32; seq++ {
		p := makePayload(seq, 1408)
		if err := enc.AddSource(seq, serval.UepTierHigh, p); err != nil {
			return err
		}
		if dropped[seq] {
			truth[seq] = p
		} else if err := dec.AddSource(seq, serval.UepTierHigh, p); err != nil {
			return err
		}
		if seq == 8 || seq == 22 || seq == 31 {
			for k := 0; k < 2; k++ {
				wire, err := enc.EmitRepair(rOrd)
				if err != nil {
					return err
				}
				if err := dec.AddRepair(rOrd, seq, wire); err != nil && err != serval.ErrDependentRepair {
					return err
				}
				recs, err := dec.DrainRecovered()
				if err != nil {
					return err
				}
				for _, rec := range recs {
					got[rec.Seq] = rec.Payload
				}
				rOrd++
			}
		}
	}
	for d := range dropped {
		if !bytes.Equal(truth[d], got[d]) {
			return fmt.Errorf("v2 %s mismatch on seq %d", label, d)
		}
	}
	fmt.Printf("[Go   v2 %-3s] W=64  S=1408B  dropped=%d repairs=%d  OK (%d packets recovered)\n",
		label, len(dropped), rOrd, len(dropped))
	return nil
}

func demoV2T32() error {
	opts, err := serval.DefaultV2Options(serval.WireV2StreamT32)
	if err != nil {
		return err
	}
	enc, err := serval.NewStreamV2Encoder(opts)
	if err != nil {
		return err
	}
	defer enc.Close()
	dec, err := serval.NewStreamV2Decoder(opts)
	if err != nil {
		return err
	}
	defer dec.Close()

	dropped := map[uint64]bool{2: true, 9: true, 10: true}
	truth := map[uint64][]byte{}
	got := map[uint64][]byte{}
	rOrd := uint64(0)

	for seq := uint64(0); seq < 20; seq++ {
		p := makePayload(seq, int((seq*11)%65))
		if err := enc.AddSource(seq, serval.UepTierHigh, p); err != nil {
			return err
		}
		if dropped[seq] {
			truth[seq] = p
		} else if err := dec.AddSource(seq, serval.UepTierHigh, p); err != nil {
			return err
		}
		if seq == 4 || seq == 12 || seq == 19 {
			wire, err := enc.EmitRepair(rOrd)
			if err != nil {
				return err
			}
			if err := dec.AddRepair(rOrd, seq, wire); err != nil && err != serval.ErrDependentRepair {
				return err
			}
			recs, err := dec.DrainRecovered()
			if err != nil {
				return err
			}
			for _, rec := range recs {
				got[rec.Seq] = rec.Payload
			}
			rOrd++
		}
	}
	for d := range dropped {
		if !bytes.Equal(truth[d], got[d]) {
			return fmt.Errorf("v2 T32 mismatch on seq %d", d)
		}
	}
	fmt.Printf("[Go   v2 T32] W=64  S=0..64B dropped=%d repairs=%d (67B wire) OK (%d packets recovered)\n",
		len(dropped), rOrd, len(dropped))
	return nil
}

func main() {
	fmt.Printf("Serval Go demo (active ISA: %s)\n", serval.ActiveISAName())
	if err := demoV1(1); err != nil {
		log.Fatal(err)
	}
	if err := demoV1(4); err != nil {
		log.Fatal(err)
	}
	if err := demoV2R("R4", serval.V2LawDefault); err != nil {
		log.Fatal(err)
	}
	if err := demoV2R("R6", serval.V2LawR6Ortho); err != nil {
		log.Fatal(err)
	}
	if err := demoV2T32(); err != nil {
		log.Fatal(err)
	}
}
