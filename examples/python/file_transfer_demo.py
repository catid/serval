#!/usr/bin/env python3
# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.

"""Mode 2 App: File-Over-Time Causal Streaming Transfer with Burst Loss & SHA-256 Verification.

Simulates streaming a file over a lossy packet network using Serval's Mode 2
zero-delay causal sliding-window FEC (StreamEncoder / StreamDecoder):
  - Frames a compact 48-byte file header (magic, file size, SHA-256 digest)
    followed by raw file payload chunks of odd size S = 1397 bytes (arbitrary
    final tail length cleanly preserved).
  - Streams packets over time through a deterministic Gilbert-Elliott burst-loss
    channel with periodic proactive repairs, ACK window advancement, and a final
    tail flush so even late-stream bursts recover cleanly.
  - Uses independent encoder/decoder thread counts (default T_enc=2, T_dec=1)
    and verifies end-to-end SHA-256 + exact byte equality using Python stdlib only.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import math
import os
import random
import stat
import struct
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import serval

_META_MAGIC = b"SRVLFILE"
_META_STRUCT = struct.Struct("<8sQ32s")  # magic (8B) + file_size (u64) + sha256 (32B) = 48B

_U64_MAX = 0xFFFFFFFFFFFFFFFF
_MIN_WINDOW = 16  # SERVAL_STREAM_MIN_WINDOW
_MAX_WINDOW = 16384  # SERVAL_STREAM_MAX_WINDOW
_MAX_THREADS = 128  # SERVAL_MAX_THREADS
_MAX_LOSS_RATE = 0.6  # exclusive upper bound
_MAX_BURST_LEN = 1_000_000
_MAX_PACKET_BYTES = 1 << 24  # 16 MiB: fits native size_t and Python buffer limits with margin
_READ_CHUNK = 1 << 20


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _fmt(value: object) -> str:
    """repr() that never fails or floods on huge ints (int->str digit limits on 3.11+)."""
    if _is_int(value) and value.bit_length() > 64:  # type: ignore[union-attr]
        return f"<{'negative ' if value < 0 else ''}integer of {value.bit_length()} bits>"  # type: ignore[operator,union-attr]
    return repr(value)


def validate_transfer_config(
    *,
    packet_bytes: int,
    window_size: int,
    loss_rate: float,
    burst_len: int,
    seed: int,
    enc_threads: int,
    dec_threads: int,
) -> Tuple[float, float]:
    """Validate transfer parameters and return the Gilbert-Elliott ``(p_exit, p_enter)`` pair.

    Shared by :func:`run_transfer` and the CLI so both reject the same inputs before any
    payload is read or generated. Every diagnostic names the corresponding CLI flag.
    Raises :class:`ValueError` (never ``OverflowError``) on invalid input.
    """
    if not _is_int(packet_bytes) or not (_META_STRUCT.size <= packet_bytes <= _MAX_PACKET_BYTES):
        raise ValueError(
            f"--packet-bytes must be an integer in [{_META_STRUCT.size}, {_MAX_PACKET_BYTES}] "
            f"(got {_fmt(packet_bytes)})"
        )
    if not _is_int(window_size) or not (_MIN_WINDOW <= window_size <= _MAX_WINDOW):
        raise ValueError(
            f"--window/--window-size must be an integer in [{_MIN_WINDOW}, {_MAX_WINDOW}] "
            f"(got {_fmt(window_size)})"
        )
    if not _is_int(enc_threads) or not (0 <= enc_threads <= _MAX_THREADS):
        raise ValueError(
            f"--enc-threads must be an integer in [0, {_MAX_THREADS}] (got {_fmt(enc_threads)})"
        )
    if not _is_int(dec_threads) or not (0 <= dec_threads <= _MAX_THREADS):
        raise ValueError(
            f"--dec-threads must be an integer in [0, {_MAX_THREADS}] (got {_fmt(dec_threads)})"
        )
    if not _is_int(seed) or not (0 <= seed <= _U64_MAX):
        raise ValueError(f"--seed must be an integer in [0, 2^64 - 1] (got {_fmt(seed)})")
    if (
        isinstance(loss_rate, bool)
        or not isinstance(loss_rate, (int, float))
        or (isinstance(loss_rate, float) and not math.isfinite(loss_rate))
        or not (0.0 <= loss_rate < _MAX_LOSS_RATE)
    ):
        raise ValueError(
            f"--loss-rate must be a finite number in [0.0, {_MAX_LOSS_RATE}) (got {_fmt(loss_rate)})"
        )
    # Integer range check first so huge values (e.g. 10**309) never reach float conversion.
    if not _is_int(burst_len) or not (1 <= burst_len <= _MAX_BURST_LEN):
        raise ValueError(
            f"--burst-len must be an integer in [1, {_MAX_BURST_LEN}] (got {_fmt(burst_len)})"
        )
    p_exit = 1.0 / float(burst_len)
    p_enter = (float(loss_rate) * p_exit) / (1.0 - float(loss_rate))
    if p_enter > 1.0:
        raise ValueError(
            f"invalid channel parameters: --loss-rate {loss_rate!r} with --burst-len {burst_len} "
            f"requires p_enter={p_enter:.4f} > 1.0 (increase --burst-len or lower --loss-rate)"
        )
    return p_exit, p_enter


def read_regular_file_with_identity(path: Path) -> Tuple[bytes, Tuple[int, int]]:
    """Read a regular file exactly once; return ``(data, (st_dev, st_ino))``.

    The descriptor is opened once (``O_NONBLOCK`` where available, so a FIFO with no writer
    cannot block the open), checked with ``fstat`` before any read, read with a bound of
    ``st_size + 1`` bytes (so growth is detected without unbounded buffering), and its
    ``st_size`` / ``st_mtime_ns`` are compared before and after the read. The descriptor
    is always closed, including on rejection.
    Raises :class:`ValueError` on any rejection; :class:`OSError` propagates from ``open``.
    """
    flags = os.O_RDONLY
    for name in ("O_NONBLOCK", "O_NOCTTY", "O_BINARY", "O_CLOEXEC"):
        flags |= getattr(os, name, 0)
    fd = os.open(os.fspath(path), flags)
    try:
        st_before = os.fstat(fd)
        if not stat.S_ISREG(st_before.st_mode):
            raise ValueError(f"--file must be a regular file (got non-regular file {str(path)!r})")
        expected = st_before.st_size
        limit = expected + 1  # one extra byte detects growth since fstat
        buf = bytearray()
        while len(buf) < limit:
            try:
                chunk = os.read(fd, min(_READ_CHUNK, limit - len(buf)))
            except InterruptedError:
                continue
            except BlockingIOError as exc:
                raise ValueError(f"--file {str(path)!r} would block on read") from exc
            if not chunk:
                break
            buf += chunk
        st_after = os.fstat(fd)
    finally:
        os.close(fd)
    if len(buf) != expected:
        raise ValueError(
            f"--file {str(path)!r} changed during read (fstat size {expected}, "
            f"read {'more than ' if len(buf) > expected else ''}{min(len(buf), expected)} bytes)"
        )
    if (st_after.st_size, st_after.st_mtime_ns) != (st_before.st_size, st_before.st_mtime_ns):
        raise ValueError(
            f"--file {str(path)!r} changed during read (size/mtime differ before and after)"
        )
    return bytes(buf), (st_before.st_dev, st_before.st_ino)


def read_regular_file(path: Path) -> bytes:
    """Convenience wrapper around :func:`read_regular_file_with_identity` returning only data."""
    return read_regular_file_with_identity(path)[0]


_STAGING_PREFIX = ".srvtmp-"  # Short fixed prefix: valid long basenames never overflow NAME_MAX.


def _dir_fd_supported() -> bool:
    return (
        hasattr(os, "O_DIRECTORY")
        and os.open in os.supports_dir_fd
        and os.stat in os.supports_dir_fd
        and os.unlink in os.supports_dir_fd
        and os.rename in os.supports_dir_fd  # os.replace uses renameat; CPython registers os.rename.
    )


def _open_dir_fd(directory: Path) -> int:
    """Open ``directory`` for ``*at`` calls; ``O_PATH``/``O_SEARCH`` need no read permission."""
    flags = os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0)
    path_flag = getattr(os, "O_PATH", 0) or getattr(os, "O_SEARCH", 0)
    if path_flag:
        try:
            return os.open(os.fspath(directory), flags | path_flag)
        except OSError:
            pass
    return os.open(os.fspath(directory), flags | os.O_RDONLY)


def write_file_atomic(
    path: Path,
    data: bytes,
    *,
    forbid_identity: Optional[Tuple[int, int]] = None,
) -> None:
    """Atomically write ``data`` to ``path`` (stage in the same directory, fsync, replace).

    Where supported, every step (alias check against ``forbid_identity`` -- the input
    file's ``(st_dev, st_ino)`` --, staging, permission choice, replacement and cleanup)
    is anchored to ONE opened destination directory descriptor (``O_PATH``/``O_SEARCH``
    where available, so write+search-only directories work), so retargeting a symlinked
    parent between steps cannot redirect the write onto the input. Elsewhere the parent
    is resolved to an absolute path once. A new destination's staged file is created
    exclusively with mode ``0o666`` (the OS applies the process umask; the umask is never
    modified). When replacing an existing *regular-file* destination, the stage is
    created private (``0o600``) and only the destination's ordinary ``0o777`` bits are
    applied via the open descriptor before the atomic replace (never set-ID bits; a
    symlinked destination is not followed for its mode). Errors inspecting the
    destination entry other than "not found" (e.g. ``ELOOP``) propagate.
    Raises :class:`ValueError` if the destination entry is the input file.
    """
    name = path.name
    if not name or name in (".", ".."):
        raise ValueError(f"--out must be a regular file path (got {str(path)!r})")
    raw_dir = path.parent if str(path.parent) else Path(".")
    use_dirfd = _dir_fd_supported()
    directory = raw_dir if use_dirfd else Path(os.path.abspath(os.fspath(raw_dir)))
    dfd: Optional[int] = None

    def entry(entry_name: str) -> str:
        return entry_name if dfd is not None else os.fspath(directory / entry_name)

    def stat_entry(entry_name: str, follow: bool) -> os.stat_result:
        if dfd is not None:
            return os.stat(entry(entry_name), dir_fd=dfd, follow_symlinks=follow)
        return os.stat(entry(entry_name)) if follow else os.lstat(entry(entry_name))

    def check_not_input() -> None:
        try:
            st = stat_entry(name, follow=True)
        except FileNotFoundError:
            return
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                return
            raise  # e.g. ELOOP on a self-referential --out symlink.
        if forbid_identity is not None and (st.st_dev, st.st_ino) == forbid_identity:
            raise ValueError(f"--out must not refer to the same file as --file (got {str(path)!r})")

    def unlink_stage(stage: str) -> None:
        if os.name == "nt":
            # Windows refuses to delete read-only files: restore writability first.
            try:
                os.chmod(entry(stage), stat.S_IREAD | stat.S_IWRITE)
            except OSError:
                pass
        try:
            if dfd is not None:
                os.unlink(stage, dir_fd=dfd)
            else:
                os.unlink(entry(stage))
        except OSError:
            pass

    try:
        if use_dirfd:
            dfd = _open_dir_fd(directory)
        check_not_input()
        preserve_mode: Optional[int] = None
        try:
            lst = stat_entry(name, follow=False)
            if stat.S_ISREG(lst.st_mode):
                preserve_mode = lst.st_mode & 0o777
            elif stat.S_ISDIR(lst.st_mode):
                raise ValueError(f"--out must be a regular file path (got {str(path)!r})")
        except FileNotFoundError:
            pass
        create_mode = 0o600 if preserve_mode is not None else 0o666
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        for flag_name in ("O_CLOEXEC", "O_BINARY", "O_NOFOLLOW"):
            flags |= getattr(os, flag_name, 0)
        stage = ""
        fd = -1
        for _ in range(100):
            cand = f"{_STAGING_PREFIX}{os.urandom(6).hex()}.tmp"
            try:
                fd = (
                    os.open(entry(cand), flags, create_mode, dir_fd=dfd)
                    if dfd is not None
                    else os.open(entry(cand), flags, create_mode)
                )
                stage = cand
                break
            except FileExistsError:
                continue
        if fd < 0:
            raise OSError(errno.EEXIST, "could not create a unique staging file", os.fspath(directory))
        try:
            try:
                view = memoryview(data)
                while view:
                    n = os.write(fd, view)
                    view = view[n:]
                if preserve_mode is not None and hasattr(os, "fchmod"):
                    os.fchmod(fd, preserve_mode)
                os.fsync(fd)
            finally:
                os.close(fd)
            if preserve_mode is not None and not hasattr(os, "fchmod"):
                os.chmod(entry(stage), preserve_mode)
            check_not_input()  # Final anchored recheck right before the atomic replace.
            if dfd is not None:
                os.replace(stage, name, src_dir_fd=dfd, dst_dir_fd=dfd)
            else:
                os.replace(entry(stage), entry(name))
            stage = ""
        finally:
            if stage:
                unlink_stage(stage)
    finally:
        if dfd is not None:
            os.close(dfd)


def _generate_deterministic_payload(size: int, seed: int) -> bytes:
    """Fast deterministic pseudo-random file payload using stdlib hashlib."""
    if size < 0:
        raise ValueError(f"size must be >= 0 (got {size})")
    if not (0 <= seed <= 0xFFFFFFFFFFFFFFFF):
        raise ValueError(f"seed must be in [0, 2^64 - 1] (got {seed})")
    out = bytearray(size)
    offset = 0
    counter = 0
    seed_bytes = struct.pack("<Q", seed)
    while offset < size:
        block = hashlib.blake2b(seed_bytes + struct.pack("<Q", counter), digest_size=64).digest()
        take = min(len(block), size - offset)
        out[offset : offset + take] = block[:take]
        offset += take
        counter += 1
    return bytes(out)


def run_transfer(
    payload: bytes,
    *,
    packet_bytes: int = 1397,
    window_size: int = 256,
    loss_rate: float = 0.12,
    burst_len: int = 10,
    seed: int = 2026,
    enc_threads: int = 2,
    dec_threads: int = 1,
    parity_field: serval.StreamParityField = serval.StreamParityField.GF16,
) -> Dict[str, object]:
    p_exit, p_enter = validate_transfer_config(
        packet_bytes=packet_bytes,
        window_size=window_size,
        loss_rate=loss_rate,
        burst_len=burst_len,
        seed=seed,
        enc_threads=enc_threads,
        dec_threads=dec_threads,
    )

    orig_size = len(payload)
    orig_sha256 = hashlib.sha256(payload).digest()

    # Frame: [48B metadata header][raw file bytes] split into exact S-byte packets.
    framed = _META_STRUCT.pack(_META_MAGIC, orig_size, orig_sha256) + payload
    total_packets = (len(framed) + packet_bytes - 1) // packet_bytes

    def source_packet(seq: int) -> bytes:
        start = seq * packet_bytes
        chunk = framed[start : start + packet_bytes]
        if len(chunk) < packet_bytes:
            return chunk + bytes(packet_bytes - len(chunk))
        return chunk

    # Deterministic Gilbert-Elliott two-state burst-loss channel (p_enter <= 1.0 validated above).
    rng = random.Random(seed)
    in_burst = False

    def channel_drops() -> bool:
        nonlocal in_burst
        if in_burst:
            if rng.random() < p_exit:
                in_burst = False
        else:
            if rng.random() < p_enter:
                in_burst = True
        return in_burst

    enc_cfg = serval.StreamConfig(
        window_size=window_size,
        packet_bytes=packet_bytes,
        parity_field=parity_field,
        chunk_schedule=serval.StreamChunkSchedule.FLAT256,
        key_seed=seed & 0xFFFFFFFF,
        num_threads=enc_threads,
    )
    dec_cfg = serval.StreamConfig(
        window_size=window_size,
        packet_bytes=packet_bytes,
        parity_field=parity_field,
        chunk_schedule=serval.StreamChunkSchedule.FLAT256,
        key_seed=seed & 0xFFFFFFFF,
        num_threads=dec_threads,
    )

    repair_wire = serval.stream_repair_wire_bytes(packet_bytes, parity_field)
    received_packets: Dict[int, bytes] = {}
    contiguous_acked = 0  # Highest seq where [0, contiguous_acked) are all delivered/recovered.
    highest_submitted = -1  # Highest seq handed to the encoder so far.

    src_dropped = 0
    repairs_sent = 0
    repairs_delivered = 0
    repairs_dropped = 0
    ack_advances = 0

    # Proactive repair cadence: emit ~1 repair every 4 source packets (~25% FEC budget)
    # so burst losses well above the average 12% rate still recover smoothly in-flight.
    proactive_interval = 4
    repair_buf = bytearray(repair_wire)
    pop_buf = bytearray(packet_bytes)

    t0 = time.perf_counter()
    with serval.StreamEncoder(enc_cfg) as encoder, serval.StreamDecoder(dec_cfg) as decoder:

        def collect_recovered() -> None:
            nonlocal contiguous_acked
            while True:
                rec_seq = decoder.pop_recovered_into(pop_buf)
                if rec_seq is None:
                    break
                if rec_seq >= total_packets:
                    raise RuntimeError(
                        f"recovered out-of-range sequence {rec_seq} (total_packets={total_packets})"
                    )
                if rec_seq > highest_submitted:
                    raise RuntimeError(
                        f"recovered future sequence {rec_seq} beyond highest submitted "
                        f"sequence {highest_submitted}"
                    )
                if rec_seq in received_packets:
                    raise RuntimeError(f"duplicate recovery for sequence {rec_seq}")
                received_packets[rec_seq] = bytes(pop_buf)
            while contiguous_acked in received_packets:
                contiguous_acked += 1

        def transmit_repair(allow_loss: bool = True) -> None:
            nonlocal repairs_sent, repairs_delivered, repairs_dropped
            hdr, written = encoder.emit_repair_into(repair_buf)
            if written != repair_wire:
                raise RuntimeError(f"unexpected repair wire length {written} != {repair_wire}")
            repairs_sent += 1
            if allow_loss and channel_drops():
                repairs_dropped += 1
                return
            # Round-trip 32-byte LE wire header as over a real UDP socket.
            wire_hdr = hdr.to_bytes()
            decoder.add_repair_packet(serval.RepairHeader.from_bytes(wire_hdr), repair_buf)
            repairs_delivered += 1
            collect_recovered()

        retry_budget = max(window_size * 4, 128)
        for seq in range(total_packets):
            pkt = source_packet(seq)
            encoder.add_source_packet(seq, pkt)
            highest_submitted = seq

            if channel_drops():
                src_dropped += 1
            else:
                if seq in received_packets:
                    raise RuntimeError(f"duplicate systematic delivery for sequence {seq}")
                decoder.add_source_packet(seq, pkt)
                received_packets[seq] = pkt
                collect_recovered()

            # Emit proactive causal repair packets on schedule.
            if (seq + 1) % proactive_interval == 0:
                transmit_repair(allow_loss=True)

            # Simulated receiver feedback: whenever contiguous progress advances ahead of
            # encoder.window_start, ACK to retire already-delivered packets from the window.
            if contiguous_acked > encoder.window_start and (seq + 1) % 32 == 0:
                encoder.advance_window(contiguous_acked)
                ack_advances += 1

            # Safety valve: before a missing packet could slide out of the active window,
            # emit on-demand recovery repairs (modeling receiver NACK before window expiry).
            margin = max(4, window_size // 4)
            if contiguous_acked < seq and (seq - contiguous_acked) >= (window_size - margin):
                guard = 0
                while contiguous_acked < seq and guard < retry_budget:
                    transmit_repair(allow_loss=True)
                    guard += 1
                if contiguous_acked > encoder.window_start:
                    encoder.advance_window(contiguous_acked)
                    ack_advances += 1

            # After adding seq, the encoder window is [max(start, seq - W + 1), seq + 1), so the
            # oldest missing packet leaves it on the next add once contiguous_acked + W <= seq + 1.
            # At that last covering position the retry budget above has just been spent: fail now
            # rather than streaming on with repairs that can no longer cover the lost packet.
            if (
                seq + 1 < total_packets
                and contiguous_acked <= seq
                and contiguous_acked + window_size <= seq + 1
            ):
                raise RuntimeError(
                    f"sequence {contiguous_acked} unrecoverable: retry budget of {retry_budget} "
                    f"repairs exhausted before it leaves the encoder window (W={window_size}) "
                    f"at sequence {seq + 1}"
                )

        # End-of-stream tail flush: emit repairs until all remaining missing packets recover.
        tail_guard = 0
        while contiguous_acked < total_packets and tail_guard < max(window_size * 4, 256):
            transmit_repair(allow_loss=True)
            tail_guard += 1

        stats = decoder.stats

    elapsed_s = time.perf_counter() - t0

    if contiguous_acked != total_packets:
        missing = [i for i in range(total_packets) if i not in received_packets]
        raise RuntimeError(
            f"transfer incomplete: delivered {contiguous_acked}/{total_packets} "
            f"(missing {len(missing)}: {missing[:10]})"
        )

    # Reassemble framed byte stream, parse metadata header from packet 0, strip padding, verify SHA-256.
    magic, recv_size, expected_sha256 = _META_STRUCT.unpack_from(received_packets[0], 0)
    if magic != _META_MAGIC:
        raise RuntimeError(f"corrupted stream metadata magic: {magic!r}")
    reassembled_framed = b"".join(received_packets[i] for i in range(total_packets))
    if recv_size > len(reassembled_framed) - _META_STRUCT.size:
        raise RuntimeError(
            f"wire header file size {recv_size} exceeds framed capacity "
            f"{len(reassembled_framed) - _META_STRUCT.size}"
        )
    if recv_size != orig_size:
        raise RuntimeError(f"file size mismatch: got {recv_size}, expected {orig_size}")

    recovered_payload = reassembled_framed[_META_STRUCT.size : _META_STRUCT.size + recv_size]
    actual_sha256 = hashlib.sha256(recovered_payload).digest()
    if actual_sha256 != expected_sha256 or actual_sha256 != orig_sha256:
        raise RuntimeError("SHA-256 verification failed!")
    if recovered_payload != payload:
        raise RuntimeError("byte-for-byte payload mismatch!")

    return {
        "orig_size": orig_size,
        "total_packets": total_packets,
        "packet_bytes": packet_bytes,
        "repair_wire_bytes": repair_wire,
        "src_dropped": src_dropped,
        "repairs_sent": repairs_sent,
        "repairs_delivered": repairs_delivered,
        "repairs_dropped": repairs_dropped,
        "ack_advances": ack_advances,
        "packets_recovered": stats.packets_recovered,
        "sha256": actual_sha256.hex(),
        "elapsed_s": elapsed_s,
        "recovered_payload": recovered_payload,
    }


def _out_aliases_input(out_path: Path, in_path: Optional[Path]) -> bool:
    """True iff ``out_path`` and ``in_path`` both exist and name the same file (incl. hard links)."""
    if in_path is None:
        return False
    try:
        return os.path.samefile(os.fspath(in_path), os.fspath(out_path))
    except FileNotFoundError:
        return False
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR):
            return False
        raise


def _check_out_path(parser: argparse.ArgumentParser, out_path: Path, in_path: Optional[Path]) -> None:
    try:
        os.stat(os.fspath(out_path))  # Surfaces ELOOP etc. even without --file.
    except FileNotFoundError:
        pass
    if _out_aliases_input(out_path, in_path):
        parser.error(f"--out must not refer to the same file as --file (got {str(out_path)!r})")
    if os.path.exists(os.fspath(out_path)) and not os.path.isfile(os.fspath(out_path)):
        parser.error(f"--out must be a regular file path (got {str(out_path)!r})")
    parent = out_path.parent if str(out_path.parent) else Path(".")
    if not parent.is_dir():
        parser.error(f"--out parent directory does not exist (got {str(out_path)!r})")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mode 2 causal sliding-window file transfer demo with burst loss & SHA-256 check."
    )
    parser.add_argument("--file", type=Path, default=None, help="Optional input file path to stream")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write recovered file")
    parser.add_argument(
        "--size", type=int, default=1024 * 1024, help="Synthetic payload size in bytes (default: 1 MiB)"
    )
    parser.add_argument(
        "--packet-bytes", type=int, default=1397, help="Odd source packet payload size (default: 1397)"
    )
    parser.add_argument(
        "--window",
        "--window-size",
        dest="window",
        type=int,
        default=256,
        help=f"Causal window size W in [{_MIN_WINDOW}, {_MAX_WINDOW}] (default: 256)",
    )
    parser.add_argument(
        "--loss-rate", type=float, default=0.12, help="Simulated average packet loss in [0.0, 0.6)"
    )
    parser.add_argument(
        "--burst-len",
        type=int,
        default=10,
        help=f"Mean burst loss length in packets [1, {_MAX_BURST_LEN}]",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed in [0, 2^64-1]")
    parser.add_argument(
        "--enc-threads", type=int, default=2, help=f"Encoder thread count T_enc in [0, {_MAX_THREADS}]"
    )
    parser.add_argument(
        "--dec-threads", type=int, default=1, help=f"Decoder thread count T_dec in [0, {_MAX_THREADS}]"
    )
    args = parser.parse_args(argv)

    # Validate every option before touching the input file or generating a payload.
    if args.size < 0:
        parser.error(f"--size must be >= 0 (got {args.size})")
    try:
        validate_transfer_config(
            packet_bytes=args.packet_bytes,
            window_size=args.window,
            loss_rate=args.loss_rate,
            burst_len=args.burst_len,
            seed=args.seed,
            enc_threads=args.enc_threads,
            dec_threads=args.dec_threads,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.out is not None:
        try:
            _check_out_path(parser, args.out, args.file)
        except OSError as exc:
            parser.error(f"--out cannot be written: {str(args.out)!r}: {exc.strerror or exc}")

    in_identity: Optional[Tuple[int, int]] = None
    if args.file is not None:
        try:
            payload, in_identity = read_regular_file_with_identity(args.file)
        except ValueError as exc:
            parser.error(str(exc))
        except OSError as exc:
            parser.error(f"--file cannot be read: {str(args.file)!r}: {exc.strerror or exc}")
        src_desc = f"file {args.file} ({len(payload):,} B)"
    else:
        try:
            payload = _generate_deterministic_payload(args.size, args.seed)
        except (MemoryError, OverflowError):
            parser.error(f"--size is too large to allocate in memory (got {_fmt(args.size)})")
        src_desc = f"synthetic payload ({len(payload):,} B)"

    print(
        f"Serval v{serval.version()} (ABI v{serval.abi_version()}, ISA={serval.active_isa_name()})"
    )
    print(
        f"File Transfer Demo: streaming {src_desc} | W={args.window}, S={args.packet_bytes} B, "
        f"loss~{args.loss_rate * 100:.1f}% (burst={args.burst_len}), "
        f"T_enc={args.enc_threads} -> T_dec={args.dec_threads}"
    )

    res = run_transfer(
        payload,
        packet_bytes=args.packet_bytes,
        window_size=args.window,
        loss_rate=args.loss_rate,
        burst_len=args.burst_len,
        seed=args.seed,
        enc_threads=args.enc_threads,
        dec_threads=args.dec_threads,
    )

    if args.out is not None:
        # Re-check aliasing right before writing; the atomic replace never truncates in place.
        try:
            # Authoritative alias check + staging + replace, anchored to one opened directory.
            write_file_atomic(
                args.out, res["recovered_payload"], forbid_identity=in_identity  # type: ignore[arg-type]
            )
        except ValueError as exc:
            parser.error(str(exc))
        except OSError as exc:
            parser.error(f"--out cannot be written: {str(args.out)!r}: {exc.strerror or exc}")

    mb = float(res["orig_size"]) / (1024.0 * 1024.0)
    mb_s = mb / max(1e-9, float(res["elapsed_s"]))
    print(
        f"  streamed {res['total_packets']} src pkts ({res['src_dropped']} lost in bursts), "
        f"sent {res['repairs_sent']} repairs ({res['repairs_delivered']} delivered, "
        f"{res['repairs_dropped']} lost), {res['ack_advances']} ACK advances"
    )
    print(
        f"file_transfer_demo: PASS — {mb:.2f} MiB in {res['elapsed_s'] * 1000.0:.1f} ms "
        f"({mb_s:.1f} MiB/s end-to-end incl. Python channel sim) | "
        f"SHA-256={res['sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
