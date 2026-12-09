// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// End-to-End File-Over-Time Streaming Transfer Demo (Pure Rust std, Zero External Crates)
//   Demonstrates:
//     1. Incremental streaming of an arbitrary-length file (default ~1.5 MiB synthetic stream,
//        or an optional OS-native CLI file path read via `BufReader` without buffering whole-file copies)
//        using odd chunk size S = 1397 B with an 8-byte u64 length prefix for exact tail stripping
//     2. Strict encoder/decoder thread-count independence (enc=3T -> dec=1T)
//     3. Simulated bursty erasure channel (isolated drops + multi-packet bursts + repair loss)
//     4. Continuous proactive + NACK-triggered causal repair emission & poll-based recovery
//     5. Incremental in-order chunk delivery, bounded receiver reassembly map, and end-to-end
//        pure-std FIPS 180-4 SHA-256 verification

use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::PathBuf;
use std::time::Instant;

use serval::{
    active_isa_name, version, RepairHeader, ServalError, StreamConfig, StreamDecoder,
    StreamEncoder, StreamParityField,
};

/// Minimal self-contained FIPS 180-4 SHA-256 hasher (zero external crates).
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self
            .total_bits
            .wrapping_add((data.len() as u64).wrapping_mul(8));
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            Self::compress(&mut self.state, &block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for slot in &mut self.buf[self.buf_len..64] {
                *slot = 0;
            }
            let block = self.buf;
            Self::compress(&mut self.state, &block);
            self.buf_len = 0;
        }
        for slot in &mut self.buf[self.buf_len..56] {
            *slot = 0;
        }
        self.buf[56..64].copy_from_slice(&bits.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.state, &block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn digest(data: &[u8]) -> [u8; 32] {
        let mut h = Self::new();
        h.update(data);
        h.finalize()
    }
}

fn hex_digest(d: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in d {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

/// Deterministic bursty packet-loss channel model (multi-packet bursts + isolated drops).
fn is_packet_dropped(seq: u64, total_chunks: u64) -> bool {
    let in_burst = ((seq % 173) >= 40 && (seq % 173) < 54)
        || ((seq % 401) >= 200 && (seq % 401) < 224)
        || (seq == 0 && total_chunks > 16); // Also drop chunk 0 to prove header recovery!
    let isolated = (seq % 29) == 7;
    in_burst || isolated
}

enum InputStream {
    /// Regular file with its advertised (metadata) length still remaining to be read.
    File {
        reader: BufReader<File>,
        remaining: u64,
        /// Length advertised by `fstat` at open time.
        advertised: u64,
    },
    Synthetic {
        state: u64,
        remaining: u64,
    },
}

impl InputStream {
    /// Reads exactly `min(dst.len(), remaining)` bytes (bounded by the advertised length), and
    /// returns `UnexpectedEof` if the source ends early (e.g. the file shrank mid-transfer).
    fn read_bounded(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::File {
                reader, remaining, ..
            } => {
                let want = usize::try_from((*remaining).min(dst.len() as u64))
                    .expect("bounded by dst.len()");
                let mut total = 0usize;
                while total < want {
                    let n = match reader.read(&mut dst[total..want]) {
                        Ok(n) => n,
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(e),
                    };
                    if n == 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            format!(
                                "input ended {} bytes before its advertised length",
                                *remaining - total as u64
                            ),
                        ));
                    }
                    total += n;
                }
                *remaining -= want as u64;
                Ok(want)
            }
            Self::Synthetic { state, remaining } => {
                let want = (*remaining).min(dst.len() as u64) as usize;
                for slot in &mut dst[..want] {
                    *state ^= *state >> 12;
                    *state ^= *state << 25;
                    *state ^= *state >> 27;
                    *slot = ((state.wrapping_mul(0x2545_F491_4F6C_DD1D)) >> 56) as u8;
                }
                *remaining -= want as u64;
                Ok(want)
            }
        }
    }

    /// After the advertised length has been consumed, verifies the source is really at EOF
    /// (rejects inputs that grew during the transfer).
    fn verify_eof(&mut self) -> io::Result<()> {
        match self {
            Self::File {
                reader,
                remaining,
                advertised,
            } => {
                debug_assert_eq!(*remaining, 0);
                // `BufReader` read-ahead can mask a concurrent truncation that happened after the
                // last fill, so also re-check the live file length against the advertised one.
                let now = reader.get_ref().metadata()?.len();
                if now != *advertised {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "input length changed during the transfer ({} -> {now} bytes)",
                            *advertised
                        ),
                    ));
                }
                let mut probe = [0u8; 1];
                loop {
                    match reader.read(&mut probe) {
                        Ok(0) => return Ok(()),
                        Ok(_) => {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "input grew beyond its advertised length during the transfer",
                            ))
                        }
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(e),
                    }
                }
            }
            Self::Synthetic { .. } => Ok(()),
        }
    }
}

/// Incremental receiver that delivers contiguous chunks in order straight into SHA-256
/// and drops delivered chunks immediately (bounded memory proportional to window width).
struct IncrementalReceiver {
    pending: BTreeMap<u64, Vec<u8>>,
    delivered_up_to: u64,
    total_received_chunks: u64,
    decoded_len: Option<u64>,
    remaining_payload: u64,
    sha: Sha256,
}

impl IncrementalReceiver {
    fn new() -> Self {
        Self {
            pending: BTreeMap::new(),
            delivered_up_to: 0,
            total_received_chunks: 0,
            decoded_len: None,
            remaining_payload: 0,
            sha: Sha256::new(),
        }
    }

    fn insert_chunk(&mut self, seq: u64, data: Vec<u8>) {
        if seq < self.delivered_up_to {
            return;
        }
        if self.pending.insert(seq, data).is_none() {
            self.total_received_chunks += 1;
        }
        self.flush_contiguous();
    }

    /// Drains recovered packets, rejecting any recovered `seq` beyond the latest source
    /// sequence the sender has actually submitted (`send_frontier`), which would indicate a
    /// forged / corrupted recovery rather than a genuine erasure repair.
    fn drain_decoder(
        &mut self,
        dec: &mut StreamDecoder,
        send_frontier: u64,
    ) -> Result<(), ServalError> {
        for item in dec.drain_recovered() {
            let pkt = item?;
            if pkt.seq > send_frontier {
                eprintln!(
                    "recovered seq {} beyond sender frontier {}",
                    pkt.seq, send_frontier
                );
                return Err(ServalError::InternalError);
            }
            self.insert_chunk(pkt.seq, pkt.data);
        }
        Ok(())
    }

    fn flush_contiguous(&mut self) {
        while let Some(chunk) = self.pending.remove(&self.delivered_up_to) {
            let payload_slice: &[u8] = if self.delivered_up_to == 0 {
                let len_bytes: [u8; 8] = chunk[0..8].try_into().expect("chunk >= 8 bytes");
                let total_len = u64::from_le_bytes(len_bytes);
                self.decoded_len = Some(total_len);
                self.remaining_payload = total_len;
                let take = self.remaining_payload.min((chunk.len() - 8) as u64);
                let take_usize = usize::try_from(take).expect("chunk slice fits in usize");
                let end = 8usize
                    .checked_add(take_usize)
                    .expect("chunk end fits in usize");
                chunk.get(8..end).expect("validated chunk subslice")
            } else {
                let take = self.remaining_payload.min(chunk.len() as u64);
                let take_usize = usize::try_from(take).expect("chunk slice fits in usize");
                chunk.get(..take_usize).expect("validated chunk subslice")
            };
            self.sha.update(payload_slice);
            self.remaining_payload -= payload_slice.len() as u64;
            self.delivered_up_to += 1;
        }
    }
}

/// Opens `path` read-only; on Linux/Android/macOS/iOS/FreeBSD with `O_NONBLOCK` so a path that
/// was swapped for a writer-less FIFO after the pre-open check cannot block the open (the
/// opened handle is re-verified as a regular file by the caller). Regular-file reads ignore
/// `O_NONBLOCK`.
fn open_input_nonblocking(path: &std::path::Path) -> io::Result<File> {
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(0o4000); // O_NONBLOCK
    }
    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(0x0004); // O_NONBLOCK
    }
    opts.open(path)
}

fn run() -> Result<(), ServalError> {
    // Sanity-verify our pure-std SHA-256 implementation against NIST "abc" vector.
    assert_eq!(
        hex_digest(&Sha256::digest(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    const CHUNK_BYTES: usize = 1397; // Odd chunk payload size (>= 8 bytes for length prefix)
    const WINDOW_SIZE: u32 = 256;
    const SYNTHETIC_FILE_BYTES: u64 = 1_572_869; // ~1.5 MiB, non-multiple of 1397

    let mut args = env::args_os();
    let prog = args
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("file_transfer_demo"));
    let input_path = args.next().map(PathBuf::from);
    if args.next().is_some() {
        eprintln!("Usage: {} [input_file]", prog.display());
        std::process::exit(2);
    }

    let (mut input_stream, original_len): (InputStream, u64) = match input_path {
        Some(path) => {
            // Stable-length input requirement: only regular files have a trustworthy advertised
            // length (FIFOs, sockets, devices, /proc and sysfs entries report 0 or a fake size).
            // Classify BEFORE opening (opening a writer-less FIFO would block), open
            // non-blocking where supported, then re-verify the opened handle (TOCTOU-safe).
            let not_regular = |what: &str| -> ! {
                eprintln!(
                    "Usage: {} [input_file] -- `{}` is not a regular file ({what})",
                    prog.display(),
                    path.display()
                );
                std::process::exit(2);
            };
            match std::fs::metadata(&path) {
                Ok(m) if m.is_file() => {}
                Ok(_) => not_regular("pre-open check"),
                Err(e) => {
                    eprintln!("Failed to stat `{}`: {e}", path.display());
                    std::process::exit(1);
                }
            }
            let file = open_input_nonblocking(&path).unwrap_or_else(|e| {
                eprintln!("Failed to open `{}`: {e}", path.display());
                std::process::exit(1);
            });
            let meta = file.metadata().unwrap_or_else(|e| {
                eprintln!("Failed to stat `{}`: {e}", path.display());
                std::process::exit(1);
            });
            if !meta.is_file() {
                not_regular("changed type after open");
            }
            let len = meta.len();
            (
                InputStream::File {
                    reader: BufReader::new(file),
                    remaining: len,
                    advertised: len,
                },
                len,
            )
        }
        None => (
            InputStream::Synthetic {
                state: 0x9E37_79B9_7F4A_7C15,
                remaining: SYNTHETIC_FILE_BYTES,
            },
            SYNTHETIC_FILE_BYTES,
        ),
    };

    // Overflow-safe ceil((original_len + 8) / CHUNK_BYTES) for every u64 length (never forms
    // `original_len + 8`): (len % chunk) + 8 <= chunk + 6 cannot overflow.
    let chunk_u64 = CHUNK_BYTES as u64;
    let total_chunks =
        original_len / chunk_u64 + ((original_len % chunk_u64) + 8 + chunk_u64 - 1) / chunk_u64;

    // Asymmetric thread counts: encoder=3T, decoder=1T (strict T_enc != T_dec independence!).
    let enc_cfg = StreamConfig::new(WINDOW_SIZE, CHUNK_BYTES)
        .with_parity_field(StreamParityField::Gf16)
        .with_key_seed(0xF11E)
        .with_threads(3);
    let dec_cfg = StreamConfig::new(WINDOW_SIZE, CHUNK_BYTES)
        .with_parity_field(StreamParityField::Gf16)
        .with_key_seed(0xF11E)
        .with_threads(1);

    let mut encoder = StreamEncoder::new(&enc_cfg)?;
    let mut decoder = StreamDecoder::new(&dec_cfg)?;

    let t0 = Instant::now();
    let mut sender_sha = Sha256::new();
    let mut receiver = IncrementalReceiver::new();
    let mut dropped_sources: u64 = 0;
    let mut repairs_sent: u64 = 0;
    let mut repairs_dropped: u64 = 0;
    let mut chunk_buf = vec![0u8; CHUNK_BYTES];
    let mut repair_buf = vec![0u8; encoder.repair_wire_bytes()];
    let mut hdr_wire = [0u8; RepairHeader::ENCODED_BYTES];

    for seq in 0..total_chunks {
        let payload_start = if seq == 0 {
            chunk_buf[0..8].copy_from_slice(&original_len.to_le_bytes());
            8usize
        } else {
            0usize
        };
        let n_read = input_stream
            .read_bounded(&mut chunk_buf[payload_start..CHUNK_BYTES])
            .unwrap_or_else(|e| {
                eprintln!("Read error at chunk {seq}: {e}");
                std::process::exit(1);
            });
        sender_sha.update(&chunk_buf[payload_start..payload_start + n_read]);
        for slot in &mut chunk_buf[payload_start + n_read..CHUNK_BYTES] {
            *slot = 0;
        }

        encoder.add_source_packet(seq, &chunk_buf)?;

        if is_packet_dropped(seq, total_chunks) {
            dropped_sources += 1;
        } else {
            decoder.add_source_packet(seq, &chunk_buf)?;
            receiver.insert_chunk(seq, chunk_buf.clone());
            receiver.drain_decoder(&mut decoder, seq)?;
        }

        // Send proactive FEC (~20% rate) plus catch-up bursts whenever receiver gap grows.
        let need_proactive = (seq % 5) == 4;
        let missing_in_window = (seq + 1).saturating_sub(receiver.total_received_chunks);
        let burst_repairs: u32 = if seq + 1 == total_chunks || missing_in_window >= 20 {
            let deficit = (seq + 1)
                .saturating_sub(receiver.total_received_chunks)
                .min(48) as u32;
            deficit.saturating_add(if deficit > 0 { 2 } else { 0 })
        } else if need_proactive {
            1
        } else {
            0
        };

        for r in 0..burst_repairs {
            let (hdr, wire_len) = encoder.emit_repair_into(&mut repair_buf)?;
            repairs_sent += 1;
            // Also drop ~5% of repair packets on the wire to prove resilience to repair loss!
            if (repairs_sent % 23) == 11 && r + 1 < burst_repairs {
                repairs_dropped += 1;
                continue;
            }
            hdr.write_to(&mut hdr_wire)?;
            let rx_hdr = RepairHeader::from_slice(&hdr_wire)?;
            decoder.add_repair_packet(&rx_hdr, &repair_buf[..wire_len])?;
            receiver.drain_decoder(&mut decoder, seq)?;
        }

        // Receiver ACKs contiguous in-order prefix -> advance encoder sliding window cleanly.
        if receiver.delivered_up_to > encoder.window_start() {
            encoder.advance_window(receiver.delivered_up_to)?;
        }
    }

    // Final top-up if any tail packets remain unrecovered due to dropped repairs.
    input_stream.verify_eof().unwrap_or_else(|e| {
        eprintln!("Read error after final chunk: {e}");
        std::process::exit(1);
    });
    let mut safety_rounds = 0u32;
    while receiver.delivered_up_to < total_chunks && safety_rounds < 64 {
        let (hdr, wire_len) = encoder.emit_repair_into(&mut repair_buf)?;
        repairs_sent += 1;
        hdr.write_to(&mut hdr_wire)?;
        let rx_hdr = RepairHeader::from_slice(&hdr_wire)?;
        decoder.add_repair_packet(&rx_hdr, &repair_buf[..wire_len])?;
        receiver.drain_decoder(&mut decoder, total_chunks - 1)?;
        safety_rounds += 1;
    }

    assert_eq!(
        receiver.delivered_up_to, total_chunks,
        "incomplete file transfer: delivered {}/{total_chunks} chunks",
        receiver.delivered_up_to
    );
    assert!(receiver.pending.is_empty());
    assert_eq!(receiver.decoded_len, Some(original_len));
    assert_eq!(receiver.remaining_payload, 0);

    let original_sha = sender_sha.finalize();
    let recovered_sha = receiver.sha.finalize();
    assert_eq!(recovered_sha, original_sha, "SHA-256 mismatch!");

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    let st = decoder.stats();
    println!(
        "file_transfer_demo (serval {} via {}): PASS — {} B ({} chunks x {} B, enc={}T -> dec={}T) | dropped {} src + {} rep | sent {} rep | recovered {} pkts in {:.2} ms | SHA-256={} (VERIFIED)",
        version()?,
        active_isa_name()?,
        original_len,
        total_chunks,
        CHUNK_BYTES,
        encoder.num_threads(),
        decoder.num_threads(),
        dropped_sources,
        repairs_dropped,
        repairs_sent,
        st.packets_recovered,
        elapsed_ms,
        hex_digest(&recovered_sha),
    );
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("file_transfer_demo failed: {err}");
        std::process::exit(1);
    }
}
