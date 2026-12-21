package main

import (
	"fmt"
	"log"

	"github.com/catid/serval/bindings/go"
)

func main() {
	fmt.Printf("Serval %s (active ISA: %d)\n", serval.Version(), serval.ActiveISA())

	params := serval.DefaultStreamParams()
	params.WindowPackets = 64
	params.MaxPacketBytes = 256
	maxWire, err := params.MaxRepairBytes()
	if err != nil {
		log.Fatal(err)
	}

	enc, err := serval.NewEncoder(params)
	if err != nil {
		log.Fatal(err)
	}
	defer enc.Close()

	dec, err := serval.NewDecoder(params, nil)
	if err != nil {
		log.Fatal(err)
	}
	defer dec.Close()

	for i := 0; i < 6; i++ {
		msg := []byte(fmt.Sprintf("go-packet-%d", i))
		seq, err := enc.AddSource(msg, serval.PriorityHigh)
		if err != nil {
			log.Fatal(err)
		}
		if seq != 1 && seq != 4 {
			if _, err := dec.AddSource(seq, msg, serval.PriorityHigh); err != nil {
				log.Fatal(err)
			}
		}
	}

	wire := make([]byte, maxWire)
	for i := 0; i < 2; i++ {
		fr, err := enc.EmitRepair(wire, serval.Request{Scope: serval.ScopeTail})
		if err != nil {
			log.Fatal(err)
		}
		if _, err := dec.AddRepair(wire[:fr.Bytes]); err != nil {
			log.Fatal(err)
		}
	}

	out := make([]byte, 256)
	for {
		pkt, ok, err := dec.PopRecovered(out)
		if err != nil {
			log.Fatal(err)
		}
		if !ok {
			break
		}
		fmt.Printf("Recovered seq=%d (%d bytes): %s\n", pkt.Seq, pkt.Bytes, string(out[:pkt.Bytes]))
	}
}
