#!/usr/bin/env python3
"""
Realistic Real-UDP Application Scenario Matrix Runner for Serval vs. Competitors.

Executes all 4 real-UDP simulation applications:
  1. udp_file_transfer  (Mode 1: reliable object/file delivery)
  2. udp_data_diode     (Mode 1: one-way optical diode / staggered multi-receiver carousel)
  3. udp_live_video     (Mode 2: 60/120 fps real-time live video with Gilbert loss & blackouts)
  4. udp_voip_gaming    (Mode 2: 50-500 Hz tiny-packet VoIP & multiplayer game state)

Compares Serval against the best available competitor (Wirehair V1/V2, RaptorQ,
Siamese, CauchyCaterpillar) under identical random seeds and real Linux AF_INET /
SOCK_DGRAM loopback UDP datagrams, verifying zero kernel drops, exact app/codec
identity, required table metrics, and 100% byte-exact recovery on every decoded
file/frame/packet.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import dataclasses
import errno
import json
import math
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


MAX_U32 = (1 << 32) - 1
MAX_I64 = (1 << 63) - 1
MAX_U64 = (1 << 64) - 1
MAX_SEED_OFFSET = 32
MAX_BLACKOUT_COUNT_U64 = 1_000_000_000_000
MAX_BLACKOUT_COUNT_DBL = 1e12
MAX_DELAY_MS = 1e9
MIN_PACING_RATE_MBPS = 1e-6
MAX_PACING_RATE_MBPS = 1e9
MAX_SIMULATED_FRAMES = 5_000_000
MAX_SIMULATED_PACKETS = 10_000_000

BINARY_TO_USE_CASE: dict[str, str] = {
    "udp_file_transfer": "file",
    "udp_data_diode": "diode",
    "udp_live_video": "video",
    "udp_voip_gaming": "voip",
}


@dataclasses.dataclass(frozen=True)
class VariantSpec:
    label: str
    expected_codec: str
    args: list[str]
    expected_skip_statuses: frozenset[str] = frozenset()


@dataclasses.dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    use_case: str       # "file" | "diode" | "video" | "voip"
    binary: str         # executable filename
    title: str
    description: str
    seed_offset: int
    base_args: list[str]
    variants: list[VariantSpec]
    quick: bool = False


def build_scenario_matrix(seed: int) -> list[ScenarioSpec]:
    def seed_str(offset: int) -> str:
        val = seed + offset
        if val < 0 or val > MAX_U64:
            raise ValueError(f"Derived scenario seed {val} out of uint64 range [0, {MAX_U64}]")
        return str(val)

    return [
        # =====================================================================
        # Use Case 1: Reliable UDP File / Object Transfer (Mode 1)
        # =====================================================================
        ScenarioSpec(
            scenario_id="file_wan_5pct",
            use_case="file",
            binary="udp_file_transfer",
            title="Use Case 1a: WAN File Transfer (K=1024, S=1408 B, 5% random loss + 5% reorder)",
            description="4 blocks (~5.5 MiB) over lossy, reordered WAN UDP.",
            seed_offset=0,
            base_args=[
                "--k", "1024",
                "--packet-bytes", "1408",
                "--blocks", "4",
                "--loss-model", "random",
                "--loss-rate", "0.05",
                "--reorder-prob", "0.05",
                "--reorder-max-delay-ms", "8",
                "--seed", seed_str(0),
                "--json",
            ],
            variants=[
                VariantSpec("Serval (compact M1-Var)", "serval", ["--codec", "serval", "--framing", "compact", "--policy", "full"]),
                VariantSpec("Serval (legacy16)", "serval", ["--codec", "serval", "--framing", "legacy16", "--policy", "full"]),
                VariantSpec("Serval (session6)", "serval", ["--codec", "serval", "--framing", "session6", "--policy", "full"]),
                VariantSpec("Wirehair V1", "wirehair", ["--codec", "wirehair"]),
                VariantSpec("Wirehair V2", "wirehair_v2", ["--codec", "wirehair_v2"]),
                VariantSpec("RaptorQ (RFC 6330)", "raptorq", ["--codec", "raptorq"]),
            ],
            quick=True,
        ),
        ScenarioSpec(
            scenario_id="file_wifi_gilbert",
            use_case="file",
            binary="udp_file_transfer",
            title="Use Case 1b: Bursty Wi-Fi File Transfer (K=1024, S=1408 B, Gilbert 10% loss, burst=6)",
            description="4 blocks over correlated Wi-Fi burst loss + jitter.",
            seed_offset=1,
            base_args=[
                "--k", "1024",
                "--packet-bytes", "1408",
                "--blocks", "4",
                "--loss-model", "gilbert",
                "--loss-rate", "0.10",
                "--mean-burst", "6",
                "--jitter-ms", "4",
                "--seed", seed_str(1),
                "--json",
            ],
            variants=[
                VariantSpec("Serval (compact M1-Var)", "serval", ["--codec", "serval", "--framing", "compact", "--policy", "full"]),
                VariantSpec("Wirehair V1", "wirehair", ["--codec", "wirehair"]),
                VariantSpec("Wirehair V2", "wirehair_v2", ["--codec", "wirehair_v2"]),
                VariantSpec("RaptorQ (RFC 6330)", "raptorq", ["--codec", "raptorq"]),
            ],
            quick=False,
        ),
        ScenarioSpec(
            scenario_id="file_heavy_loss_4k",
            use_case="file",
            binary="udp_file_transfer",
            title="Use Case 1c: Large-Block Heavy Loss (K=4096, S=1408 B, 30% random loss)",
            description="2 large 5.5 MiB blocks under severe 30% packet loss.",
            seed_offset=2,
            base_args=[
                "--k", "4096",
                "--packet-bytes", "1408",
                "--blocks", "2",
                "--loss-model", "random",
                "--loss-rate", "0.30",
                "--seed", seed_str(2),
                "--json",
            ],
            variants=[
                VariantSpec("Serval (compact M1-Var)", "serval", ["--codec", "serval", "--framing", "compact", "--policy", "full"]),
                VariantSpec("Wirehair V1", "wirehair", ["--codec", "wirehair"]),
                VariantSpec("Wirehair V2", "wirehair_v2", ["--codec", "wirehair_v2"]),
                VariantSpec("RaptorQ (RFC 6330)", "raptorq", ["--codec", "raptorq"]),
            ],
            quick=False,
        ),
        ScenarioSpec(
            scenario_id="file_verify_extra_74a",
            use_case="file",
            binary="udp_file_transfer",
            title="Use Case 1d (Wave D 7.4a): Single-Packet Corruption Catch via K+1 Syndrome Check (K=1024, S=1408 B)",
            description=(
                "4 blocks over 5% loss + 5% reordered WAN UDP; Serval verifies the (K+1)-th UDP packet via "
                "FountainDecoder::verify_extra_packet() and catches an injected 1-bit payload flip per block "
                "with zero wire-format changes, benchmarked alongside fair baselines without K+1 syndrome verification."
            ),
            seed_offset=3,
            base_args=[
                "--k", "1024",
                "--packet-bytes", "1408",
                "--blocks", "4",
                "--loss-model", "random",
                "--loss-rate", "0.05",
                "--reorder-prob", "0.05",
                "--reorder-max-delay-ms", "8",
                "--seed", seed_str(3),
                "--json",
            ],
            variants=[
                VariantSpec(
                    "Serval (Wave D 7.4a K+1 verify + bitflip catch)",
                    "serval",
                    ["--codec", "serval", "--framing", "compact", "--policy", "full", "--verify-extra-packet", "--inject-bitflip"],
                ),
                VariantSpec("Serval (compact M1-Var baseline)", "serval", ["--codec", "serval", "--framing", "compact", "--policy", "full"]),
                VariantSpec("Wirehair V1", "wirehair", ["--codec", "wirehair"]),
                VariantSpec("Wirehair V2", "wirehair_v2", ["--codec", "wirehair_v2"]),
                VariantSpec("RaptorQ (RFC 6330)", "raptorq", ["--codec", "raptorq"]),
            ],
            quick=True,
        ),

        # =====================================================================
        # Use Case 2: One-Way Optical Data Diode / Asynchronous Carousel (Mode 1)
        # =====================================================================
        ScenarioSpec(
            scenario_id="diode_staggered_join",
            use_case="diode",
            binary="udp_data_diode",
            title="Use Case 2a: Optical Data Diode Staggered Joins (K=1024, S=1408 B, joins 0/200/500 ms)",
            description="3 asynchronous receivers joining a 100 Mbps one-way UDP carousel at 0, 200, and 500 ms with 5% loss.",
            seed_offset=10,
            base_args=[
                "--k", "1024",
                "--packet-bytes", "1408",
                "--start-repair-id", "0",
                "--rate-mbps", "100",
                "--join-times", "0,200,500",
                "--loss-model", "random",
                "--loss-rate", "0.05",
                "--seed", seed_str(10),
                "--json",
            ],
            variants=[
                VariantSpec("Serval (compact M1-Var)", "serval", ["--codec", "serval", "--framing", "compact"]),
                VariantSpec("Wirehair V1", "wirehair", ["--codec", "wirehair"]),
                VariantSpec("Wirehair V2", "wirehair_v2", ["--codec", "wirehair_v2"]),
                VariantSpec("RaptorQ (RFC 6330)", "raptorq", ["--codec", "raptorq"]),
            ],
            quick=True,
        ),
        ScenarioSpec(
            scenario_id="diode_horizon_1m",
            use_case="diode",
            binary="udp_data_diode",
            title="Use Case 2b: Mid-Carousel High-Offset Sample (start_repair_id=1,000,000, joins 0/200 ms)",
            description=(
                "Short sample from a fresh encoder starting at repair offset 1,000,000 "
                "(first packet ID 1,001,024; ~116 s offset at 100 Mbps, 5% loss)."
            ),
            seed_offset=11,
            base_args=[
                "--k", "1024",
                "--packet-bytes", "1408",
                "--start-repair-id", "1000000",
                "--rate-mbps", "100",
                "--join-times", "0,200",
                "--loss-model", "random",
                "--loss-rate", "0.05",
                "--seed", seed_str(11),
                "--json",
            ],
            variants=[
                VariantSpec("Serval (compact M1-Var)", "serval", ["--codec", "serval", "--framing", "compact"]),
                VariantSpec("Wirehair V1", "wirehair", ["--codec", "wirehair"]),
                VariantSpec("Wirehair V2", "wirehair_v2", ["--codec", "wirehair_v2"]),
                VariantSpec("RaptorQ (RFC 6330)", "raptorq", ["--codec", "raptorq"]),
            ],
            quick=False,
        ),
        ScenarioSpec(
            scenario_id="diode_horizon_4b",
            use_case="diode",
            binary="udp_data_diode",
            title="Use Case 2c: Deep-Offset Horizon Sample (start_repair_id=4,000,000,000 — beyond RaptorQ 2^24)",
            description=(
                "Short high-offset sample starting at repair offset 4,000,000,000 "
                "(first packet ID 4,000,001,024; 5% loss), past RaptorQ's RFC 6330 24-bit ESI cap; "
                "Serval's full 2^32 exact-MDS horizon follows from its GF(2^32) domain."
            ),
            seed_offset=12,
            base_args=[
                "--k", "1024",
                "--packet-bytes", "1408",
                "--start-repair-id", "4000000000",
                "--rate-mbps", "100",
                "--join-times", "0,200",
                "--loss-model", "random",
                "--loss-rate", "0.05",
                "--seed", seed_str(12),
                "--json",
            ],
            variants=[
                VariantSpec("Serval (compact M1-Var)", "serval", ["--codec", "serval", "--framing", "compact"]),
                VariantSpec("Wirehair V1", "wirehair", ["--codec", "wirehair"]),
                VariantSpec("Wirehair V2", "wirehair_v2", ["--codec", "wirehair_v2"]),
                VariantSpec(
                    "RaptorQ (RFC 6330)",
                    "raptorq",
                    ["--codec", "raptorq"],
                    expected_skip_statuses=frozenset({"unsupported_horizon"}),
                ),
            ],
            quick=True,
        ),
        ScenarioSpec(
            scenario_id="diode_epoch_rebase_f3alt",
            use_case="diode",
            binary="udp_data_diode",
            title="Use Case 2d (Wave D F3-Alt): Epoch-Boundary Carousel Emit Tail Latency (K=16384, S=1408 B, crosses 65,536)",
            description=(
                "2 staggered receivers (0 / 400 ms) on a 1 Gbps one-way carousel starting at repair offset 0 "
                "(packet ID 16,384 -> crosses Epoch 0/1 boundary at 65,536 with rx1 epoch-straddling under 5% loss), "
                "comparing Serval opt-in F3-Alt incremental epoch rebase vs. default rebase and Wirehair V1/V2 + RaptorQ."
            ),
            seed_offset=13,
            base_args=[
                "--k", "16384",
                "--packet-bytes", "1408",
                "--start-repair-id", "0",
                "--rate-mbps", "1000",
                "--join-times", "0,400",
                "--loss-model", "random",
                "--loss-rate", "0.05",
                "--seed", seed_str(13),
                "--json",
            ],
            variants=[
                VariantSpec(
                    "Serval (Wave D F3-Alt inc_rebase)",
                    "serval",
                    ["--codec", "serval", "--framing", "compact", "--incremental-epoch-rebase"],
                ),
                VariantSpec("Serval (default rebase)", "serval", ["--codec", "serval", "--framing", "compact"]),
                VariantSpec("Wirehair V1", "wirehair", ["--codec", "wirehair"]),
                VariantSpec("Wirehair V2", "wirehair_v2", ["--codec", "wirehair_v2"]),
                VariantSpec("RaptorQ (RFC 6330)", "raptorq", ["--codec", "raptorq"]),
            ],
            quick=True,
        ),

        # =====================================================================
        # Use Case 3: Live Video / Real-Time Media over Lossy UDP (Mode 2)
        # =====================================================================
        ScenarioSpec(
            scenario_id="video_60fps_wifi_gilbert",
            use_case="video",
            binary="udp_live_video",
            title="Use Case 3a: 60 fps 25 Mbps Live Video over Bursty Wi-Fi (W=1024, r=0.25, Gilbert 5% burst=5)",
            description="3 s (180 frames, S=1200 B) over Gilbert-Elliott Wi-Fi loss + 3 ms jitter + 5% reorder.",
            seed_offset=20,
            base_args=[
                "--fps", "60",
                "--bitrate-mbps", "25",
                "--packet-bytes", "1200",
                "--frames", "180",
                "--window", "1024",
                "--repair-rate", "0.25",
                "--loss-model", "gilbert",
                "--loss-rate", "0.05",
                "--mean-burst", "5",
                "--jitter-ms", "3",
                "--reorder-prob", "0.05",
                "--reorder-max-delay-ms", "10",
                "--seed", seed_str(20),
                "--json",
            ],
            variants=[
                VariantSpec("Serval GF16 (compact M2-Var)", "serval", ["--codec", "serval", "--framing", "compact", "--field", "gf16"]),
                VariantSpec("Serval GF16 (legacy32)", "serval", ["--codec", "serval", "--framing", "legacy32", "--field", "gf16"]),
                VariantSpec("Serval GF16 (relative M2-R + 24 B auth*)", "serval", ["--codec", "serval", "--framing", "relative", "--field", "gf16"]),
                VariantSpec("Serval GF16 (relative_f2 F2 + 24 B auth*)", "serval", ["--codec", "serval", "--framing", "relative_f2", "--field", "gf16"]),
                VariantSpec("Serval GF32 (compact M2-Var)", "serval", ["--codec", "serval", "--framing", "compact", "--field", "gf32"]),
                VariantSpec("Siamese (native compact varint)", "siamese", ["--codec", "siamese"]),
                VariantSpec(
                    "CauchyCaterpillar (native compact LEB128)",
                    "ccat",
                    ["--codec", "ccat"],
                    expected_skip_statuses=frozenset({"unsupported_w"}),
                ),
            ],
            quick=True,
        ),
        ScenarioSpec(
            scenario_id="video_120fps_lowlat_w128",
            use_case="video",
            binary="udp_live_video",
            title="Use Case 3b: 120 fps Low-Latency Video (W=128, r=0.25, Gilbert 4% burst=3 — all 3 codecs)",
            description="2 s (240 frames, 15 Mbps, S=1200 B) at W=128 where Serval, Siamese, and CCat all compete head-to-head.",
            seed_offset=21,
            base_args=[
                "--fps", "120",
                "--bitrate-mbps", "15",
                "--packet-bytes", "1200",
                "--frames", "240",
                "--window", "128",
                "--repair-rate", "0.25",
                "--loss-model", "gilbert",
                "--loss-rate", "0.04",
                "--mean-burst", "3",
                "--jitter-ms", "2",
                "--seed", seed_str(21),
                "--json",
            ],
            variants=[
                VariantSpec("Serval GF16 (compact M2-Var)", "serval", ["--codec", "serval", "--framing", "compact", "--field", "gf16"]),
                VariantSpec("Serval GF16 (short M2-Short)", "serval", ["--codec", "serval", "--framing", "short", "--field", "gf16"]),
                VariantSpec("Serval GF16 (relative M2-R + 24 B auth*)", "serval", ["--codec", "serval", "--framing", "relative", "--field", "gf16"]),
                VariantSpec("Serval GF16 (relative_f2 F2 + 24 B auth*)", "serval", ["--codec", "serval", "--framing", "relative_f2", "--field", "gf16"]),
                VariantSpec("Siamese (native compact varint)", "siamese", ["--codec", "siamese"]),
                VariantSpec("CauchyCaterpillar (native compact LEB128)", "ccat", ["--codec", "ccat"]),
            ],
            quick=True,
        ),
        ScenarioSpec(
            scenario_id="video_blackout_e128",
            use_case="video",
            binary="udp_live_video",
            title="Use Case 3c: 60 fps Video + Deterministic E=128 Blackout (W=1024, r=0.25)",
            description="2.5 s (150 frames, 25 Mbps) with a 128-datagram RF fade blackout at TX packet 500 (within Siamese E<=255).",
            seed_offset=22,
            base_args=[
                "--fps", "60",
                "--bitrate-mbps", "25",
                "--packet-bytes", "1200",
                "--frames", "150",
                "--window", "1024",
                "--repair-rate", "0.25",
                "--loss-model", "blackout",
                "--blackout-start", "500",
                "--blackout-len", "128",
                "--seed", seed_str(22),
                "--json",
            ],
            variants=[
                VariantSpec("Serval GF16 (compact M2-Var)", "serval", ["--codec", "serval", "--framing", "compact", "--field", "gf16"]),
                VariantSpec("Siamese (native compact varint)", "siamese", ["--codec", "siamese"]),
                VariantSpec(
                    "CauchyCaterpillar (native compact LEB128)",
                    "ccat",
                    ["--codec", "ccat"],
                    expected_skip_statuses=frozenset({"unsupported_w"}),
                ),
            ],
            quick=False,
        ),
        ScenarioSpec(
            scenario_id="video_blackout_e512",
            use_case="video",
            binary="udp_live_video",
            title="Use Case 3d: 60 fps Video + Severe E=512 Blackout (W=4096, r=0.25 — past Siamese E<=255)",
            description="5 s (300 frames, 25 Mbps) with a 512-datagram (~410 source pkts) blackout at TX packet 500.",
            seed_offset=23,
            base_args=[
                "--fps", "60",
                "--bitrate-mbps", "25",
                "--packet-bytes", "1200",
                "--frames", "300",
                "--window", "4096",
                "--repair-rate", "0.25",
                "--loss-model", "blackout",
                "--blackout-start", "500",
                "--blackout-len", "512",
                "--seed", seed_str(23),
                "--json",
            ],
            variants=[
                VariantSpec("Serval GF16 (compact M2-Var)", "serval", ["--codec", "serval", "--framing", "compact", "--field", "gf16"]),
                VariantSpec("Serval GF32 (compact M2-Var)", "serval", ["--codec", "serval", "--framing", "compact", "--field", "gf32"]),
                VariantSpec("Siamese (native compact varint)", "siamese", ["--codec", "siamese"]),
                VariantSpec(
                    "CauchyCaterpillar (native compact LEB128)",
                    "ccat",
                    ["--codec", "ccat"],
                    expected_skip_statuses=frozenset({"unsupported_w"}),
                ),
            ],
            quick=True,
        ),
        ScenarioSpec(
            scenario_id="video_late_join",
            use_case="video",
            binary="udp_live_video",
            title="Use Case 3e: Live Video Viewer Late-Join (+1000 ms join delay, Gilbert 5% loss, W=1024)",
            description="Viewer tunes into an in-progress 60 fps live stream 1 second late over bursty Wi-Fi.",
            seed_offset=24,
            base_args=[
                "--fps", "60",
                "--bitrate-mbps", "25",
                "--packet-bytes", "1200",
                "--frames", "180",
                "--window", "1024",
                "--repair-rate", "0.25",
                "--loss-model", "gilbert",
                "--loss-rate", "0.05",
                "--mean-burst", "4",
                "--join-delay-ms", "1000",
                "--seed", seed_str(24),
                "--json",
            ],
            variants=[
                VariantSpec("Serval GF16 (compact M2-Var)", "serval", ["--codec", "serval", "--framing", "compact", "--field", "gf16"]),
                VariantSpec("Serval GF16 (relative M2-R + 24 B auth*)", "serval", ["--codec", "serval", "--framing", "relative", "--field", "gf16"]),
                VariantSpec("Siamese (native compact varint)", "siamese", ["--codec", "siamese"]),
            ],
            quick=False,
        ),
        ScenarioSpec(
            scenario_id="video_blackout_e2048",
            use_case="video",
            binary="udp_live_video",
            title="Use Case 3f (Wave D 4B.1/4B.2/4B.4): Extreme 2,048-Datagram Blackout (1,280 source erasures, ~5x Siamese E<=255 limit)",
            description=(
                "4 s (240 frames, 60 fps, 25 Mbps, S=1200 B, W=4096, r=0.60) with a 2,048-datagram blackout "
                "(1,280 source erasures, ~5x Siamese's E<=255 simultaneous source-erasure cap) exercising Wave D "
                "Mode 2 big-burst batched elimination (4B.1/4B.2/4B.4) with default trust-transport (verify_wire_consistency=false)."
            ),
            seed_offset=25,
            base_args=[
                "--fps", "60",
                "--bitrate-mbps", "25",
                "--packet-bytes", "1200",
                "--frames", "240",
                "--window", "4096",
                "--repair-rate", "0.60",
                "--loss-model", "blackout",
                "--blackout-start", "500",
                "--blackout-len", "2048",
                "--seed", seed_str(25),
                "--json",
            ],
            variants=[
                VariantSpec("Serval GF16 (compact M2-Var)", "serval", ["--codec", "serval", "--framing", "compact", "--field", "gf16"]),
                VariantSpec("Serval GF32 (compact M2-Var)", "serval", ["--codec", "serval", "--framing", "compact", "--field", "gf32"]),
                VariantSpec("Siamese (native compact varint)", "siamese", ["--codec", "siamese"]),
                VariantSpec(
                    "CauchyCaterpillar (native compact LEB128)",
                    "ccat",
                    ["--codec", "ccat"],
                    expected_skip_statuses=frozenset({"unsupported_w"}),
                ),
            ],
            quick=True,
        ),

        # =====================================================================
        # Use Case 4: Tiny-Packet VoIP / Multiplayer Game State (Mode 2)
        # =====================================================================
        ScenarioSpec(
            scenario_id="voip_50hz_64b",
            use_case="voip",
            binary="udp_voip_gaming",
            title="Use Case 4a: 50 Hz Opus VoIP (S=64 B, W=64, r=0.25, 50 ms deadline, Gilbert 5% burst=2.5)",
            description="1000 voice frames (20 s virtual) over lossy mobile/Wi-Fi link (5 ms base delay + 3 ms jitter).",
            seed_offset=30,
            base_args=[
                "--packet-bytes", "64",
                "--pps", "50",
                "--packets", "1000",
                "--deadline-ms", "50",
                "--window", "64",
                "--repair-rate", "0.25",
                "--loss-model", "gilbert",
                "--loss-rate", "0.05",
                "--mean-burst", "2.5",
                "--base-delay-ms", "5",
                "--jitter-ms", "3",
                "--seed", seed_str(30),
                "--json",
            ],
            variants=[
                VariantSpec("Serval GF16 (legacy32)", "serval", ["--codec", "serval", "--framing", "legacy32", "--field", "gf16"]),
                VariantSpec("Serval GF16 (compact M2-Var)", "serval", ["--codec", "serval", "--framing", "compact", "--field", "gf16"]),
                VariantSpec("Serval GF16 (short M2-Short)", "serval", ["--codec", "serval", "--framing", "short", "--field", "gf16"]),
                VariantSpec("Serval GF16 (relative M2-R + 24 B auth*)", "serval", ["--codec", "serval", "--framing", "relative", "--field", "gf16"]),
                VariantSpec("Serval GF16 (relative_f2 F2 + 24 B auth*)", "serval", ["--codec", "serval", "--framing", "relative_f2", "--field", "gf16"]),
                VariantSpec("Siamese (native compact varint)", "siamese", ["--codec", "siamese"]),
                VariantSpec("CauchyCaterpillar (native compact LEB128)", "ccat", ["--codec", "ccat"]),
            ],
            quick=True,
        ),
        ScenarioSpec(
            scenario_id="gaming_128hz_64b",
            use_case="voip",
            binary="udp_voip_gaming",
            title="Use Case 4b: 128 Hz Competitive FPS Game State (S=64 B, W=64, r=0.25, 20 ms deadline)",
            description="2000 tiny 64 B ticks over 3% Gilbert loss (burst=2) + 4 ms delay + 2 ms jitter.",
            seed_offset=31,
            base_args=[
                "--packet-bytes", "64",
                "--pps", "128",
                "--packets", "2000",
                "--deadline-ms", "20",
                "--window", "64",
                "--repair-rate", "0.25",
                "--loss-model", "gilbert",
                "--loss-rate", "0.03",
                "--mean-burst", "2.0",
                "--base-delay-ms", "4",
                "--jitter-ms", "2",
                "--seed", seed_str(31),
                "--json",
            ],
            variants=[
                VariantSpec("Serval GF16 (legacy32)", "serval", ["--codec", "serval", "--framing", "legacy32", "--field", "gf16"]),
                VariantSpec("Serval GF16 (compact M2-Var)", "serval", ["--codec", "serval", "--framing", "compact", "--field", "gf16"]),
                VariantSpec("Serval GF16 (short M2-Short)", "serval", ["--codec", "serval", "--framing", "short", "--field", "gf16"]),
                VariantSpec("Serval GF16 (relative M2-R + 24 B auth*)", "serval", ["--codec", "serval", "--framing", "relative", "--field", "gf16"]),
                VariantSpec("Serval GF16 (relative_f2 F2 + 24 B auth*)", "serval", ["--codec", "serval", "--framing", "relative_f2", "--field", "gf16"]),
                VariantSpec("Siamese (native compact varint)", "siamese", ["--codec", "siamese"]),
                VariantSpec("CauchyCaterpillar (native compact LEB128)", "ccat", ["--codec", "ccat"]),
            ],
            quick=True,
        ),
        ScenarioSpec(
            scenario_id="gaming_128hz_128b_burst",
            use_case="voip",
            binary="udp_voip_gaming",
            title="Use Case 4c: 128 Hz 128 B Game State + Bursty 8% Loss & Reorder (W=128, r=0.25, 40 ms deadline)",
            description="2000 128 B state snapshots over Gilbert 8% loss (burst=4) + 3% reorder + 2 ms jitter.",
            seed_offset=32,
            base_args=[
                "--packet-bytes", "128",
                "--pps", "128",
                "--packets", "2000",
                "--deadline-ms", "40",
                "--window", "128",
                "--repair-rate", "0.25",
                "--loss-model", "gilbert",
                "--loss-rate", "0.08",
                "--mean-burst", "4.0",
                "--base-delay-ms", "5",
                "--jitter-ms", "2",
                "--reorder-prob", "0.03",
                "--reorder-max-delay-ms", "6",
                "--seed", seed_str(32),
                "--json",
            ],
            variants=[
                VariantSpec("Serval GF16 (legacy32)", "serval", ["--codec", "serval", "--framing", "legacy32", "--field", "gf16"]),
                VariantSpec("Serval GF16 (compact M2-Var)", "serval", ["--codec", "serval", "--framing", "compact", "--field", "gf16"]),
                VariantSpec("Serval GF16 (short M2-Short)", "serval", ["--codec", "serval", "--framing", "short", "--field", "gf16"]),
                VariantSpec("Serval GF16 (relative M2-R + 24 B auth*)", "serval", ["--codec", "serval", "--framing", "relative", "--field", "gf16"]),
                VariantSpec("Serval GF16 (relative_f2 F2 + 24 B auth*)", "serval", ["--codec", "serval", "--framing", "relative_f2", "--field", "gf16"]),
                VariantSpec("Siamese (native compact varint)", "siamese", ["--codec", "siamese"]),
                VariantSpec("CauchyCaterpillar (native compact LEB128)", "ccat", ["--codec", "ccat"]),
            ],
            quick=False,
        ),
    ]


def _is_int(v: Any) -> bool:
    return type(v) is int


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _no_dup_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"Duplicate JSON object key rejected: {k!r}")
        obj[k] = v
    return obj


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant rejected: {token!r}")


def _assert_all_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError(f"Non-finite number at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{idx}]")


def extract_json_line(stdout: str) -> dict[str, Any]:
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    if len(lines) != 1:
        raise ValueError(
            f"Expected exactly 1 non-empty JSON line on stdout, got {len(lines)} lines:\n{stdout[:500]}"
        )
    obj = json.loads(
        lines[0],
        object_pairs_hook=_no_dup_pairs_hook,
        parse_constant=_reject_json_constant,
    )
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object on stdout, got {type(obj).__name__}")
    _assert_all_finite(obj)
    return obj


RESERVED_RUNNER_KEYS = frozenset({
    "scenario_id",
    "use_case",
    "binary",
    "variant_label",
    "expected_codec",
    "run_order_mode",
    "run_repeat_index",
    "run_order_position",
})

SHARED_CHANNEL_BOOL_FLAGS = frozenset({
    "--unicast-pacing",
    "--realtime",
})

SHARED_CHANNEL_VALUE_FLAGS = frozenset({
    "--loss-model",
    "--loss-rate",
    "--mean-burst",
    "--burst-len",
    "--p-gb",
    "--p-bg",
    "--blackout-start",
    "--blackout-len",
    "--blackout-period",
    "--reorder-prob",
    "--reorder-max-delay-ms",
    "--dup-prob",
    "--base-delay-ms",
    "--jitter-ms",
    "--rate-mbps",
    "--join-delay-ms",
    "--join-after-packets",
    "--seed",
})

APP_BOOL_FLAGS: dict[str, frozenset[str]] = {
    "file": SHARED_CHANNEL_BOOL_FLAGS | {
        "--json",
        "--incremental-epoch-rebase",
        "--verify-extra-packet",
        "--inject-bitflip",
    },
    "diode": SHARED_CHANNEL_BOOL_FLAGS | {
        "--json",
        "--shared-loss",
        "--include-systematic",
        "--incremental-epoch-rebase",
    },
    "video": SHARED_CHANNEL_BOOL_FLAGS | {"--json"},
    "voip": SHARED_CHANNEL_BOOL_FLAGS | {"--json"},
}

APP_VALUE_FLAGS: dict[str, frozenset[str]] = {
    "file": SHARED_CHANNEL_VALUE_FLAGS | {
        "--codec",
        "--framing",
        "--policy",
        "--k",
        "--packet-bytes",
        "--blocks",
        "--start-repair-id",
        "--max-tx-per-block",
    },
    "diode": SHARED_CHANNEL_VALUE_FLAGS | {
        "--codec",
        "--framing",
        "--policy",
        "--k",
        "--packet-bytes",
        "--start-repair-id",
        "--join-times",
        "--join-times-ms",
        "--max-packets",
    },
    "video": SHARED_CHANNEL_VALUE_FLAGS | {
        "--codec",
        "--framing",
        "--transport",
        "--field",
        "--window",
        "--packet-bytes",
        "--fps",
        "--bitrate-mbps",
        "--duration-sec",
        "--frames",
        "--keyframe-interval",
        "--repair-rate",
        "--tail-flush-repairs",
        "--key-seed",
        "--ccat-window-msec",
        "--max-playout-delay-ms",
    },
    "voip": SHARED_CHANNEL_VALUE_FLAGS | {
        "--codec",
        "--framing",
        "--transport",
        "--field",
        "--window",
        "--packet-bytes",
        "--pps",
        "--duration-sec",
        "--packets",
        "--deadline-ms",
        "--repair-rate",
        "--tail-flush-repairs",
        "--key-seed",
        "--ccat-window-msec",
    },
}

BOOLEAN_CLI_FLAGS = frozenset().union(*APP_BOOL_FLAGS.values())
ALL_VALUE_CLI_FLAGS = frozenset().union(*APP_VALUE_FLAGS.values())

FLAG_ALIASES: dict[str, str] = {
    "--join-times-ms": "--join-times",
}

_CPP_DEC_FLOAT_RE = re.compile(r"\A[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
_CPP_HEX_FLOAT_RE = re.compile(
    r"\A[+-]?0[xX](?:[0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?|\.[0-9a-fA-F]+)(?:[pP][+-]?[0-9]+)?\Z"
)
_CPP_UINT_RE = re.compile(r"\A[0-9]+\Z")
_CPP_U64_SUFFIX_RE = re.compile(r"\A([0-9]+)([kKmMbBgG])?\Z")


def _load_libc_strtod() -> Any | None:
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        fn = libc.strtod
        fn.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        fn.restype = ctypes.c_double
        return fn
    except Exception:
        return None


_LIBC_STRTOD = _load_libc_strtod()


def _parse_cpp_double(raw: str, flag_name: str = "") -> float:
    """Mirror C++ parse_double_arg() (strict ASCII decimal/hex strtod, accepting nonzero subnormals)."""
    ctx = f" for {flag_name}" if flag_name else ""
    if not isinstance(raw, str) or not raw:
        raise AssertionError(f"Empty floating-point argument{ctx}")
    is_hex = bool(_CPP_HEX_FLOAT_RE.fullmatch(raw))
    if not is_hex and not _CPP_DEC_FLOAT_RE.fullmatch(raw):
        raise AssertionError(f"Invalid C++ floating-point grammar{ctx}: {raw!r}")
    if _LIBC_STRTOD is None:
        raise RuntimeError(
            "Host libc strtod() binding is unavailable; cannot verify C++ parse_double_arg() parity"
        )
    raw_bytes = raw.encode("ascii")
    buf = ctypes.create_string_buffer(raw_bytes)
    end_ptr = ctypes.c_void_p()
    ctypes.set_errno(0)
    val = float(_LIBC_STRTOD(buf, ctypes.byref(end_ptr)))
    err_no = ctypes.get_errno()
    if end_ptr.value != ctypes.addressof(buf) + len(raw_bytes) or not math.isfinite(val):
        raise AssertionError(f"Floating-point argument out of range or non-finite{ctx}: {raw!r}")
    if err_no != 0:
        if err_no != errno.ERANGE or val == 0.0 or abs(val) > sys.float_info.min:
            raise AssertionError(f"Floating-point argument out of range{ctx}: {raw!r}")
    return val


def _parse_cpp_u64(raw: str, flag_name: str = "") -> int:
    """Mirror C++ parse_u64_arg() (strict ASCII decimal uint64, arbitrary leading zeros allowed)."""
    ctx = f" for {flag_name}" if flag_name else ""
    if not isinstance(raw, str) or not _CPP_UINT_RE.fullmatch(raw):
        raise AssertionError(f"Invalid unsigned 64-bit integer{ctx}: {raw!r}")
    digits = raw.lstrip("0") or "0"
    if len(digits) > 20:
        raise AssertionError(f"Unsigned 64-bit integer overflow{ctx}: {raw!r}")
    val = int(digits)
    if val < 0 or val > MAX_U64:
        raise AssertionError(f"Unsigned 64-bit integer overflow{ctx}: {raw!r}")
    return val


def _parse_cpp_u32(raw: str, flag_name: str = "") -> int:
    """Mirror C++ parse_u32_arg() (strict ASCII decimal uint32)."""
    val = _parse_cpp_u64(raw, flag_name)
    if val > MAX_U32:
        ctx = f" for {flag_name}" if flag_name else ""
        raise AssertionError(f"Unsigned 32-bit integer overflow{ctx}: {raw!r}")
    return val


def _canonicalize_flag_name(flag: str) -> str:
    return FLAG_ALIASES.get(flag, flag)


def normalize_cli_args(use_case: str | None, args: list[str]) -> list[str]:
    """Expand supported --key=value options into two tokens and validate flag names & boolean arity."""
    if use_case is not None:
        if use_case not in APP_BOOL_FLAGS:
            raise AssertionError(f"Unknown use_case: {use_case!r}")
        bool_flags = APP_BOOL_FLAGS[use_case]
        value_flags = APP_VALUE_FLAGS[use_case]
    else:
        bool_flags = BOOLEAN_CLI_FLAGS
        value_flags = ALL_VALUE_CLI_FLAGS

    out: list[str] = []
    i = 0
    while i < len(args):
        tok = args[i]
        if not isinstance(tok, str) or not tok.startswith("--"):
            raise AssertionError(f"Unexpected positional or invalid CLI argument: {tok!r}")
        if "=" in tok:
            raw_k, v = tok.split("=", 1)
            if raw_k in bool_flags:
                raise AssertionError(f"Boolean CLI flag {raw_k!r} does not take a value: {tok!r}")
            if raw_k not in value_flags:
                raise AssertionError(f"Unknown CLI flag {raw_k!r} for use_case={use_case!r}: {tok!r}")
            out.append(raw_k)
            out.append(v)
            i += 1
        elif tok in bool_flags:
            out.append(tok)
            i += 1
        elif tok in value_flags:
            if i + 1 >= len(args):
                raise AssertionError(f"Missing value for CLI flag {tok!r}")
            out.append(tok)
            out.append(args[i + 1])
            i += 2
        else:
            raise AssertionError(f"Unknown CLI flag {tok!r} for use_case={use_case!r}")
    return out


def _llround_nonneg(val: float) -> int:
    """Match C++ std::llround() half-away-from-zero semantics for nonnegative finite floats within int64."""
    if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val) or val < 0.0:
        raise ValueError(f"_llround_nonneg requires a finite nonnegative float, got {val!r}")
    whole = math.floor(val)
    res = whole + (1 if (val - whole) >= 0.5 else 0)
    if res > MAX_I64:
        raise ValueError(f"_llround_nonneg result {res} exceeds signed int64 max ({MAX_I64})")
    return res


def _normalize_loss_model(raw: str) -> str:
    if raw == "none":
        return "none"
    if raw in ("random", "bernoulli"):
        return "random"
    if raw in ("gilbert", "ge", "gilbert-elliott"):
        return "gilbert"
    if raw in ("blackout", "burst"):
        return "blackout"
    raise AssertionError(f"Invalid --loss-model: {raw!r} (expected none|random|gilbert|blackout|burst)")


def _normalize_codec(use_case: str, raw: str) -> str:
    if raw in ("serval", "cheetah", "cheetah-rateless"):
        return "serval"
    if use_case in ("file", "diode"):
        if raw in ("wirehair", "wirehair_v1", "wirehair-v1"):
            return "wirehair"
        if raw in ("wirehair_v2", "wirehair-v2", "whv2"):
            return "wirehair_v2"
        if raw in ("raptorq", "rq"):
            return "raptorq"
        raise AssertionError(f"Invalid Mode 1 --codec: {raw!r} (expected serval|wirehair|wirehair_v2|raptorq)")
    if use_case in ("video", "voip"):
        if raw == "siamese":
            return "siamese"
        if raw in ("ccat", "cauchycaterpillar", "cauchy_caterpillar"):
            return "ccat"
        raise AssertionError(f"Invalid Mode 2 --codec: {raw!r} (expected serval|siamese|ccat)")
    raise AssertionError(f"Unknown use_case={use_case!r} for --codec={raw!r}")


def _normalize_mode1_framing(raw: str) -> str:
    if raw in ("legacy16", "compact", "session4", "session6", "session8"):
        return raw
    raise AssertionError(
        f"Invalid Mode 1 --framing: {raw!r} (expected legacy16|compact|session4|session6|session8)"
    )


def _normalize_mode1_policy(raw: str) -> str:
    if raw in ("full", "nodfs", "minimal"):
        return raw
    raise AssertionError(f"Invalid Mode 1 --policy: {raw!r} (expected full|nodfs|minimal)")


def _normalize_mode2_framing(raw: str) -> str:
    if raw in ("compact", "m2-var", "m2var"):
        return "compact"
    if raw in ("short", "m2-short", "m2short"):
        return "short"
    if raw == "legacy32":
        return "legacy32"
    if raw in ("relative", "relative_v1", "relative-v1", "m2-r", "m2r"):
        return "relative"
    if raw in ("relative_f2", "relative-f2", "relative15", "f2", "m2-f2", "m2f2"):
        return "relative_f2"
    raise AssertionError(
        f"Invalid Mode 2 --framing: {raw!r} (expected compact|short|legacy32|relative|relative_f2)"
    )


def _normalize_mode2_transport(raw: str) -> str:
    if raw == "auto":
        return "auto"
    if raw == "bare":
        return "bare"
    if raw in ("authenticated24", "auth24"):
        return "authenticated24"
    raise AssertionError(f"Invalid Mode 2 --transport: {raw!r} (expected auto|bare|authenticated24)")


def _normalize_mode2_field(raw: str) -> str:
    if raw in ("gf16", "GF16"):
        return "gf16"
    if raw in ("gf32", "GF32"):
        return "gf32"
    raise AssertionError(f"Invalid Mode 2 --field: {raw!r} (expected gf16|gf32)")


def _parse_u64_suffix(raw: str, flag_name: str = "--start-repair-id") -> int:
    """Mirror C++ parse_u64_with_suffix() (strict ASCII digits + optional single K/M/B/G suffix)."""
    if not isinstance(raw, str):
        raise AssertionError(f"Invalid {flag_name}: {raw!r}")
    m = _CPP_U64_SUFFIX_RE.fullmatch(raw)
    if not m:
        raise AssertionError(f"Invalid {flag_name}: {raw!r}")
    digits = m.group(1).lstrip("0") or "0"
    if len(digits) > 20:
        raise AssertionError(f"Unsigned 64-bit overflow for {flag_name}: {raw!r}")
    base = int(digits)
    suf = m.group(2)
    mult = 1
    if suf in ("k", "K"):
        mult = 1_000
    elif suf in ("m", "M"):
        mult = 1_000_000
    elif suf in ("b", "B", "g", "G"):
        mult = 1_000_000_000
    val = base * mult
    if val > MAX_U64:
        raise AssertionError(f"Unsigned 64-bit overflow for {flag_name}: {raw!r}")
    return val


def _parse_join_times_str(raw: str) -> list[float]:
    """Mirror udp_data_diode.cpp parse_join_times_ms() (strict comma-separated finite [0, 1e9] floats)."""
    if not isinstance(raw, str) or raw == "":
        raise AssertionError("Empty --join-times value")
    out: list[float] = []
    for part in raw.split(","):
        ms = _parse_cpp_double(part, "--join-times")
        if ms < 0.0 or ms > MAX_DELAY_MS:
            raise AssertionError(f"Invalid join time ms in --join-times (must be in [0, 1e9]): {part!r}")
        out.append(ms)
    return out


def parse_invocation_flags(args: list[str], use_case: str | None = None) -> dict[str, str]:
    """Normalize and parse ordered CLI flags, validating parse-time grammar/enums/ranges as consumed."""
    norm_args = normalize_cli_args(use_case, args)
    bool_flags = APP_BOOL_FLAGS[use_case] if use_case is not None else BOOLEAN_CLI_FLAGS
    flags: dict[str, str] = {}
    saw_join_times = False
    saw_join_delay = False

    i = 0
    while i < len(norm_args):
        raw_k = norm_args[i]
        k = _canonicalize_flag_name(raw_k)
        if raw_k in bool_flags:
            flags[k] = "true"
            i += 1
            continue

        v = norm_args[i + 1]
        i += 2

        # Validate shared channel parse-time grammar & ranges identically to udp_channel.hpp:parse_channel_flag.
        if k == "--loss-model":
            _normalize_loss_model(v)
        elif k == "--loss-rate":
            _parse_cpp_double(v, raw_k)
        elif k == "--mean-burst":
            if _parse_cpp_double(v, raw_k) < 1.0:
                raise AssertionError(f"Invalid --mean-burst (must be >= 1.0): {v!r}")
        elif k == "--burst-len":
            if _parse_cpp_double(v, raw_k) < 1.0:
                raise AssertionError(f"Invalid --burst-len (must be >= 1.0): {v!r}")
        elif k in ("--p-gb", "--p-bg"):
            pv = _parse_cpp_double(v, raw_k)
            if pv < 0.0 or pv > 1.0:
                raise AssertionError(f"Invalid {raw_k} (must be in [0, 1]): {v!r}")
        elif k in ("--blackout-start", "--blackout-len", "--blackout-period", "--join-after-packets", "--seed"):
            _parse_cpp_u64(v, raw_k)
        elif k in (
            "--reorder-prob",
            "--reorder-max-delay-ms",
            "--dup-prob",
            "--base-delay-ms",
            "--jitter-ms",
            "--rate-mbps",
            "--join-delay-ms",
        ):
            _parse_cpp_double(v, raw_k)
            if k == "--join-delay-ms":
                saw_join_delay = True
        elif use_case is not None:
            # Validate app-specific parse-time grammar & ranges identically to each binary's parse_cli().
            if k == "--codec":
                _normalize_codec(use_case, v)
            elif use_case in ("file", "diode"):
                if k == "--framing":
                    _normalize_mode1_framing(v)
                elif k == "--policy":
                    _normalize_mode1_policy(v)
                elif k in ("--k", "--packet-bytes", "--blocks"):
                    if _parse_cpp_u32(v, raw_k) == 0:
                        raise AssertionError(f"Invalid {raw_k} (must be >= 1): {v!r}")
                elif k == "--start-repair-id":
                    _parse_u64_suffix(v, raw_k)
                elif k in ("--max-tx-per-block", "--max-packets"):
                    _parse_cpp_u64(v, raw_k)
                elif k == "--join-times":
                    _parse_join_times_str(v)
                    saw_join_times = True
            else:
                if k == "--framing":
                    _normalize_mode2_framing(v)
                elif k == "--transport":
                    _normalize_mode2_transport(v)
                elif k == "--field":
                    _normalize_mode2_field(v)
                elif k in ("--window", "--packet-bytes", "--key-seed"):
                    _parse_cpp_u32(v, raw_k)
                elif k == "--fps":
                    fv = _parse_cpp_double(v, raw_k)
                    if fv <= 0.0 or fv > 1e6:
                        raise AssertionError(f"Invalid --fps (must be in (0, 1e6]): {v!r}")
                elif k == "--bitrate-mbps":
                    bv = _parse_cpp_double(v, raw_k)
                    if bv <= 0.0 or bv > 1e6:
                        raise AssertionError(f"Invalid --bitrate-mbps (must be in (0, 1e6]): {v!r}")
                elif k == "--pps":
                    pv = _parse_cpp_double(v, raw_k)
                    if pv <= 0.0 or pv > 1e7:
                        raise AssertionError(f"Invalid --pps (must be in (0, 1e7]): {v!r}")
                elif k == "--duration-sec":
                    dv = _parse_cpp_double(v, raw_k)
                    if dv <= 0.0 or dv > 86400.0:
                        raise AssertionError(f"Invalid --duration-sec (must be in (0, 86400]): {v!r}")
                elif k == "--frames":
                    fv_i = _parse_cpp_u32(v, raw_k)
                    if fv_i == 0 or fv_i > MAX_SIMULATED_FRAMES:
                        raise AssertionError(f"Invalid --frames (must be in [1, {MAX_SIMULATED_FRAMES}]): {v!r}")
                elif k == "--packets":
                    pv_i = _parse_cpp_u32(v, raw_k)
                    if pv_i == 0 or pv_i > MAX_SIMULATED_PACKETS:
                        raise AssertionError(f"Invalid --packets (must be in [1, {MAX_SIMULATED_PACKETS}]): {v!r}")
                elif k == "--keyframe-interval":
                    if _parse_cpp_u32(v, raw_k) == 0:
                        raise AssertionError(f"Invalid --keyframe-interval (must be >= 1): {v!r}")
                elif k == "--repair-rate":
                    rv = _parse_cpp_double(v, raw_k)
                    if rv < 0.0 or rv > 4.0:
                        raise AssertionError(f"Invalid --repair-rate (must be in [0, 4]): {v!r}")
                elif k == "--tail-flush-repairs":
                    if _parse_cpp_u32(v, raw_k) > 1_000_000:
                        raise AssertionError(f"Invalid --tail-flush-repairs (must be <= 1000000): {v!r}")
                elif k == "--ccat-window-msec":
                    cv = _parse_cpp_u32(v, raw_k)
                    if cv != 0 and (cv < 10 or cv > 2_000_000):
                        raise AssertionError(f"Invalid --ccat-window-msec (0 or [10, 2000000]): {v!r}")
                elif k == "--max-playout-delay-ms":
                    mv = _parse_cpp_double(v, raw_k)
                    if mv < 0.0 or mv > MAX_DELAY_MS:
                        raise AssertionError(f"Invalid --max-playout-delay-ms (must be in [0, 1e9]): {v!r}")
                elif k == "--deadline-ms":
                    dlv = _parse_cpp_double(v, raw_k)
                    if dlv <= 0.0 or dlv > MAX_DELAY_MS:
                        raise AssertionError(f"Invalid --deadline-ms (must be in (0, 1e9]): {v!r}")

        # Mirror udp_channel.hpp ordered alias handling between --burst-len and --mean-burst:
        if k == "--mean-burst":
            flags.pop("--burst-len", None)
            flags["--mean-burst"] = v
        elif k == "--burst-len":
            flags["--burst-len"] = v
            flags["--mean-burst"] = v
        else:
            flags[k] = v

    if use_case == "diode" and saw_join_times and saw_join_delay:
        raise AssertionError(
            "Cannot specify both --join-times and --join-delay-ms; use --join-times for per-receiver delays"
        )
    if use_case == "file" and ("--inject-bitflip" in flags) and ("--verify-extra-packet" not in flags):
        raise AssertionError("--inject-bitflip requires --verify-extra-packet")
    return flags


def _derive_expected_gilbert(
    loss_model: str,
    loss_rate: float,
    mean_burst: float,
    p_gb_explicit: float | None,
    p_bg_explicit: float | None,
    *,
    has_explicit_loss_rate: bool = False,
    has_explicit_burst: bool = False,
) -> tuple[float | None, float | None, float | None]:
    if loss_model != "gilbert":
        return None, None, None
    if not math.isfinite(mean_burst) or mean_burst < 1.0 or mean_burst > MAX_BLACKOUT_COUNT_DBL:
        raise AssertionError(f"Gilbert mean_burst must be finite and in [1.0, 1e12], got {mean_burst!r}")

    if p_bg_explicit is not None:
        p_bg = p_bg_explicit
        if has_explicit_burst or mean_burst != 1.0:
            expected_p_bg = 1.0 / mean_burst
            if p_bg != expected_p_bg:
                raise AssertionError(
                    f"Gilbert explicit p_bg={p_bg!r} conflicts with explicit mean_burst={mean_burst!r} "
                    f"(expected p_bg=1/mean_burst={expected_p_bg!r})"
                )
    else:
        p_bg = 1.0 / mean_burst

    if not math.isfinite(p_bg) or p_bg < 0.0 or p_bg > 1.0:
        raise AssertionError(f"Gilbert p_bg must be in [0.0, 1.0], got {p_bg!r}")

    if p_gb_explicit is not None:
        p_gb = p_gb_explicit
    else:
        if loss_rate < 0.0 or loss_rate > 1.0:
            raise AssertionError(f"Gilbert loss_rate must be in [0.0, 1.0], got {loss_rate!r}")
        pi_b = loss_rate  # p_loss_good=0.0, p_loss_bad=1.0
        if pi_b <= 0.0:
            p_gb = 0.0
        elif pi_b >= 1.0:
            if p_bg == 0.0:
                p_gb = 1.0
            else:
                raise AssertionError("Gilbert loss_rate >= 1.0 requires p_bg == 0.0")
        else:
            if p_bg == 0.0:
                raise AssertionError("Gilbert p_bg == 0.0 cannot achieve an interior stationary loss_rate")
            p_gb = (pi_b / (1.0 - pi_b)) * p_bg
            if math.isfinite(p_gb) and p_gb > 1.0:
                p_gb = 1.0

    if not math.isfinite(p_gb) or p_gb < 0.0 or p_gb > 1.0:
        raise AssertionError(f"Invalid Gilbert p_gb={p_gb!r} outside [0.0, 1.0]")

    if p_gb == 0.0 and p_bg == 0.0:
        raise AssertionError("Invalid Gilbert transitions: p_gb and p_bg cannot both be 0")

    is_absorbing = False
    if p_gb == 0.0:
        eff_loss = 0.0
        is_absorbing = True
    elif p_bg == 0.0:
        eff_loss = 1.0
        is_absorbing = True
    else:
        eff_loss = p_gb / (p_gb + p_bg)

    if has_explicit_loss_rate or loss_rate != 0.0:
        if loss_rate == 1.0 and not (p_gb > 0.0 and p_bg == 0.0):
            raise AssertionError(
                f"Gilbert loss_rate=1.0 requires absorbing Bad state (p_gb > 0 and p_bg == 0), "
                f"got p_gb={p_gb!r}, p_bg={p_bg!r}"
            )
        if loss_rate == 0.0 and p_gb > 0.0:
            raise AssertionError(
                f"Gilbert explicit loss_rate=0.0 requires p_gb == 0.0, got p_gb={p_gb!r}"
            )
        exact_required = is_absorbing or (p_gb_explicit is not None) or (p_gb == 1.0)
        if exact_required:
            mismatch = eff_loss != loss_rate
        else:
            scale = max(abs(eff_loss), abs(loss_rate))
            mismatch = abs(eff_loss - loss_rate) > 16.0 * sys.float_info.epsilon * scale
        if mismatch:
            raise AssertionError(
                f"Gilbert transitions (p_gb={p_gb!r}, p_bg={p_bg!r}) produce effective loss "
                f"{eff_loss!r}, conflicting with target loss_rate={loss_rate!r}"
            )

    return p_gb, p_bg, eff_loss


@dataclasses.dataclass(frozen=True)
class ExpectedInvocationConfig:
    app: str
    codec: str
    seed: int
    loss_model: str
    loss_rate_cfg: float
    mean_burst_cfg: float
    gilbert_p_gb: float | None
    gilbert_p_bg: float | None
    gilbert_effective_loss_rate: float | None
    blackout_start: int
    blackout_len: int
    blackout_period: int
    reorder_prob: float
    reorder_max_delay_ms: float
    dup_prob: float
    base_delay_ms: float
    jitter_ms: float
    rate_mbps: float
    pacing_mode: str
    realtime_pacing: bool
    independent_loss_per_rx: bool
    join_delay_ms: float
    join_after_packets: int
    packet_bytes: int
    # Mode 1
    k: int | None = None
    framing: str | None = None
    policy: str | None = None
    incremental_epoch_rebase: bool = False
    verify_extra_packet: bool = False
    inject_bitflip: bool = False
    blocks: int | None = None
    start_repair_id: int | None = None
    include_systematic: bool = False
    join_times_ms: tuple[float, ...] = ()
    # Mode 2
    window: int | None = None
    repair_rate: float | None = None
    tail_flush_repairs: int | None = None
    field: str | None = None
    transport_mode: str | None = None
    key_seed: int | None = None
    ccat_window_msec: int | None = None
    fps: float | None = None
    bitrate_mbps: float | None = None
    frames_total: int | None = None
    keyframe_interval: int | None = None
    max_playout_delay_ms: float | None = None
    pps: float | None = None
    packets_total: int | None = None
    deadline_ms: float | None = None


def build_expected_config(sc: ScenarioSpec, var: VariantSpec | None = None) -> ExpectedInvocationConfig:
    argv = list(sc.base_args) + (list(var.args) if var is not None else [])
    flags = parse_invocation_flags(argv, use_case=sc.use_case)
    eff_codec = _normalize_codec(sc.use_case, flags.get("--codec", "serval"))
    if var is not None:
        exp_var_codec = _normalize_codec(sc.use_case, var.expected_codec)
        if eff_codec != exp_var_codec:
            raise AssertionError(
                f"[{sc.scenario_id} / {var.label}] Effective --codec={eff_codec!r} disagrees with "
                f"VariantSpec.expected_codec={exp_var_codec!r}"
            )
    codec = eff_codec

    loss_model = _normalize_loss_model(flags.get("--loss-model", "none"))
    has_explicit_loss_rate = "--loss-rate" in flags
    loss_rate_cfg = _parse_cpp_double(flags["--loss-rate"], "--loss-rate") if has_explicit_loss_rate else 0.0
    if loss_model == "gilbert":
        if loss_rate_cfg < 0.0 or loss_rate_cfg > 1.0:
            raise AssertionError(f"Gilbert loss_rate must be in [0.0, 1.0], got {loss_rate_cfg!r}")
    elif loss_rate_cfg < 0.0 or loss_rate_cfg >= 1.0:
        raise AssertionError(f"loss_rate must be in [0.0, 1.0), got {loss_rate_cfg!r}")

    has_burst_len = "--burst-len" in flags
    has_explicit_burst = ("--mean-burst" in flags) or has_burst_len
    mean_burst_raw = _parse_cpp_double(flags["--mean-burst"], "--mean-burst") if "--mean-burst" in flags else 1.0
    burst_len_raw = _parse_cpp_double(flags["--burst-len"], "--burst-len") if has_burst_len else 0.0
    if mean_burst_raw < 1.0 or mean_burst_raw > MAX_BLACKOUT_COUNT_DBL:
        raise AssertionError(f"mean_burst must be in [1.0, 1e12], got {mean_burst_raw!r}")
    if has_burst_len and (burst_len_raw < 1.0 or burst_len_raw > MAX_BLACKOUT_COUNT_DBL):
        raise AssertionError(f"burst_len must be in [1.0, 1e12], got {burst_len_raw!r}")
    mean_burst_cfg = burst_len_raw if (loss_model != "blackout" and has_burst_len) else mean_burst_raw

    p_gb_explicit = _parse_cpp_double(flags["--p-gb"], "--p-gb") if "--p-gb" in flags else None
    p_bg_explicit = _parse_cpp_double(flags["--p-bg"], "--p-bg") if "--p-bg" in flags else None
    g_p_gb, g_p_bg, g_eff_loss = _derive_expected_gilbert(
        loss_model,
        loss_rate_cfg,
        mean_burst_cfg,
        p_gb_explicit,
        p_bg_explicit,
        has_explicit_loss_rate=has_explicit_loss_rate,
        has_explicit_burst=has_explicit_burst,
    )

    blackout_start = _parse_cpp_u64(flags["--blackout-start"], "--blackout-start") if "--blackout-start" in flags else 0
    explicit_bl = _parse_cpp_u64(flags["--blackout-len"], "--blackout-len") if "--blackout-len" in flags else 0
    if explicit_bl > MAX_BLACKOUT_COUNT_U64:
        raise AssertionError(f"blackout_len must be in [0, 1e12], got {explicit_bl}")
    if explicit_bl > 0:
        blackout_len = explicit_bl
    elif loss_model == "blackout":
        eff_b = burst_len_raw if has_burst_len else mean_burst_raw
        if not math.isfinite(eff_b) or eff_b < 1.0 or eff_b > MAX_BLACKOUT_COUNT_DBL:
            raise AssertionError(f"Effective blackout count must be finite in [1.0, 1e12], got {eff_b!r}")
        blackout_len = _llround_nonneg(eff_b)
    else:
        blackout_len = 0
    blackout_period = (
        _parse_cpp_u64(flags["--blackout-period"], "--blackout-period") if "--blackout-period" in flags else 0
    )

    reorder_prob = _parse_cpp_double(flags["--reorder-prob"], "--reorder-prob") if "--reorder-prob" in flags else 0.0
    if reorder_prob < 0.0 or reorder_prob > 1.0:
        raise AssertionError(f"reorder_prob must be in [0.0, 1.0], got {reorder_prob!r}")
    raw_reorder_max = (
        _parse_cpp_double(flags["--reorder-max-delay-ms"], "--reorder-max-delay-ms")
        if "--reorder-max-delay-ms" in flags
        else 0.0
    )
    if raw_reorder_max < 0.0 or raw_reorder_max > MAX_DELAY_MS:
        raise AssertionError(f"reorder_max_delay_ms must be in [0, 1e9], got {raw_reorder_max!r}")
    reorder_max_delay_ms = (
        (raw_reorder_max if raw_reorder_max > 0.0 else 15.0) if reorder_prob > 0.0 else raw_reorder_max
    )
    dup_prob = _parse_cpp_double(flags["--dup-prob"], "--dup-prob") if "--dup-prob" in flags else 0.0
    if dup_prob < 0.0 or dup_prob > 1.0:
        raise AssertionError(f"dup_prob must be in [0.0, 1.0], got {dup_prob!r}")
    base_delay_ms = (
        _parse_cpp_double(flags["--base-delay-ms"], "--base-delay-ms") if "--base-delay-ms" in flags else 0.0
    )
    if base_delay_ms < 0.0 or base_delay_ms > MAX_DELAY_MS:
        raise AssertionError(f"base_delay_ms must be in [0, 1e9], got {base_delay_ms!r}")
    jitter_ms = _parse_cpp_double(flags["--jitter-ms"], "--jitter-ms") if "--jitter-ms" in flags else 0.0
    if jitter_ms < 0.0 or jitter_ms > MAX_DELAY_MS:
        raise AssertionError(f"jitter_ms must be in [0, 1e9], got {jitter_ms!r}")

    default_rate = 100.0 if sc.use_case == "diode" else 0.0
    rate_mbps = _parse_cpp_double(flags["--rate-mbps"], "--rate-mbps") if "--rate-mbps" in flags else default_rate
    if rate_mbps < 0.0 or (rate_mbps > 0.0 and (rate_mbps < MIN_PACING_RATE_MBPS or rate_mbps > MAX_PACING_RATE_MBPS)):
        raise AssertionError(f"rate_mbps must be 0 or in [1e-6, 1e9], got {rate_mbps!r}")
    pacing_mode = "unicast" if "--unicast-pacing" in flags else "multicast"
    realtime_pacing = "--realtime" in flags
    independent_loss_per_rx = ("--shared-loss" not in flags) if sc.use_case == "diode" else False
    join_delay_ms = (
        _parse_cpp_double(flags["--join-delay-ms"], "--join-delay-ms") if "--join-delay-ms" in flags else 0.0
    )
    if join_delay_ms < 0.0 or join_delay_ms > MAX_DELAY_MS:
        raise AssertionError(f"join_delay_ms must be in [0, 1e9], got {join_delay_ms!r}")
    join_after_packets = (
        _parse_cpp_u64(flags["--join-after-packets"], "--join-after-packets")
        if "--join-after-packets" in flags
        else 0
    )
    seed = _parse_cpp_u64(flags["--seed"], "--seed") if "--seed" in flags else 0x5E4BA12026

    if sc.use_case in ("file", "diode"):
        packet_bytes = _parse_cpp_u32(flags["--packet-bytes"], "--packet-bytes") if "--packet-bytes" in flags else 1408
        k = _parse_cpp_u32(flags["--k"], "--k") if "--k" in flags else 1024
        framing = _normalize_mode1_framing(flags.get("--framing", "compact"))
        policy = _normalize_mode1_policy(flags.get("--policy", "full"))
        incremental_epoch_rebase = "--incremental-epoch-rebase" in flags
        start_repair_id = _parse_u64_suffix(flags.get("--start-repair-id", "0"), "--start-repair-id")
        if sc.use_case == "file":
            blocks = _parse_cpp_u32(flags["--blocks"], "--blocks") if "--blocks" in flags else 4
            verify_extra_packet = "--verify-extra-packet" in flags
            inject_bitflip = "--inject-bitflip" in flags
            return ExpectedInvocationConfig(
                app=sc.binary,
                codec=codec,
                seed=seed,
                loss_model=loss_model,
                loss_rate_cfg=loss_rate_cfg,
                mean_burst_cfg=mean_burst_cfg,
                gilbert_p_gb=g_p_gb,
                gilbert_p_bg=g_p_bg,
                gilbert_effective_loss_rate=g_eff_loss,
                blackout_start=blackout_start,
                blackout_len=blackout_len,
                blackout_period=blackout_period,
                reorder_prob=reorder_prob,
                reorder_max_delay_ms=reorder_max_delay_ms,
                dup_prob=dup_prob,
                base_delay_ms=base_delay_ms,
                jitter_ms=jitter_ms,
                rate_mbps=rate_mbps,
                pacing_mode=pacing_mode,
                realtime_pacing=realtime_pacing,
                independent_loss_per_rx=independent_loss_per_rx,
                join_delay_ms=join_delay_ms,
                join_after_packets=join_after_packets,
                packet_bytes=packet_bytes,
                k=k,
                framing=framing,
                policy=policy,
                incremental_epoch_rebase=incremental_epoch_rebase,
                verify_extra_packet=verify_extra_packet,
                inject_bitflip=inject_bitflip,
                blocks=blocks,
                start_repair_id=start_repair_id,
            )
        include_systematic = "--include-systematic" in flags
        if "--join-times" in flags:
            join_times_ms = tuple(_parse_join_times_str(flags["--join-times"]))
        elif "--join-delay-ms" in flags:
            join_times_ms = (join_delay_ms,)
        else:
            join_times_ms = (0.0, 200.0, 500.0)
        return ExpectedInvocationConfig(
            app=sc.binary,
            codec=codec,
            seed=seed,
            loss_model=loss_model,
            loss_rate_cfg=loss_rate_cfg,
            mean_burst_cfg=mean_burst_cfg,
            gilbert_p_gb=g_p_gb,
            gilbert_p_bg=g_p_bg,
            gilbert_effective_loss_rate=g_eff_loss,
            blackout_start=blackout_start,
            blackout_len=blackout_len,
            blackout_period=blackout_period,
            reorder_prob=reorder_prob,
            reorder_max_delay_ms=reorder_max_delay_ms,
            dup_prob=dup_prob,
            base_delay_ms=base_delay_ms,
            jitter_ms=jitter_ms,
            rate_mbps=rate_mbps,
            pacing_mode=pacing_mode,
            realtime_pacing=realtime_pacing,
            independent_loss_per_rx=independent_loss_per_rx,
            join_delay_ms=join_delay_ms,
            join_after_packets=join_after_packets,
            packet_bytes=packet_bytes,
            k=k,
            framing=framing,
            policy=policy,
            incremental_epoch_rebase=incremental_epoch_rebase,
            start_repair_id=start_repair_id,
            include_systematic=include_systematic,
            join_times_ms=join_times_ms,
        )

    tail_flush_repairs = (
        _parse_cpp_u32(flags["--tail-flush-repairs"], "--tail-flush-repairs")
        if "--tail-flush-repairs" in flags
        else 0
    )
    if sc.use_case == "video":
        packet_bytes = _parse_cpp_u32(flags["--packet-bytes"], "--packet-bytes") if "--packet-bytes" in flags else 1200
        window = _parse_cpp_u32(flags["--window"], "--window") if "--window" in flags else 1024
        fps = _parse_cpp_double(flags["--fps"], "--fps") if "--fps" in flags else 60.0
        bitrate_mbps = (
            _parse_cpp_double(flags["--bitrate-mbps"], "--bitrate-mbps") if "--bitrate-mbps" in flags else 25.0
        )
        if "--frames" in flags:
            frames_total = _parse_cpp_u32(flags["--frames"], "--frames")
        else:
            duration_sec = (
                _parse_cpp_double(flags["--duration-sec"], "--duration-sec") if "--duration-sec" in flags else 5.0
            )
            raw_frames = fps * duration_sec
            if not math.isfinite(raw_frames) or raw_frames < 0.5 or raw_frames > float(MAX_SIMULATED_FRAMES):
                raise AssertionError(
                    f"Derived frame count (fps * duration_sec={raw_frames!r}) out of valid range [1, {MAX_SIMULATED_FRAMES}]"
                )
            frames_total = _llround_nonneg(raw_frames)
            if frames_total < 1 or frames_total > MAX_SIMULATED_FRAMES:
                raise AssertionError(f"Derived frame count {frames_total} out of valid range [1, {MAX_SIMULATED_FRAMES}]")
        keyframe_interval = (
            _parse_cpp_u32(flags["--keyframe-interval"], "--keyframe-interval") if "--keyframe-interval" in flags else 60
        )
        repair_rate = (
            _parse_cpp_double(flags["--repair-rate"], "--repair-rate") if "--repair-rate" in flags else 0.25
        )
        max_playout_delay_ms = (
            _parse_cpp_double(flags["--max-playout-delay-ms"], "--max-playout-delay-ms")
            if "--max-playout-delay-ms" in flags
            else 0.0
        )
        parsed_framing = _normalize_mode2_framing(flags.get("--framing", "compact"))
        parsed_field = _normalize_mode2_field(flags.get("--field", "gf16"))
        parsed_transport = _normalize_mode2_transport(flags.get("--transport", "auto"))
        parsed_key_seed = _parse_cpp_u32(flags["--key-seed"], "--key-seed") if "--key-seed" in flags else 0
        parsed_ccat_win = (
            _parse_cpp_u32(flags["--ccat-window-msec"], "--ccat-window-msec")
            if "--ccat-window-msec" in flags
            else 0
        )
        framing = parsed_framing if codec == "serval" else "native"
        field = parsed_field if codec == "serval" else "gf256"
        eff_key_seed = parsed_key_seed if codec == "serval" else 0
        is_rel = codec == "serval" and framing in ("relative", "relative_f2")
        eff_transport = (
            "authenticated24"
            if (parsed_transport == "authenticated24" or (parsed_transport == "auto" and is_rel))
            else "bare"
        )
        if codec == "ccat":
            if parsed_ccat_win != 0:
                eff_ccat_win = parsed_ccat_win
            elif packet_bytes == 0:
                eff_ccat_win = 60_000
            else:
                avg_frame_bytes = (bitrate_mbps * 1e6 / 8.0) / fps
                kf_weight = 2.0 if keyframe_interval > 1 else 1.0
                avg_weight = (kf_weight + float(keyframe_interval - 1)) / float(keyframe_interval)
                total_src_pkts = 0
                byte_credit = 0.0
                for fi in range(frames_total):
                    weight = kf_weight if (fi % keyframe_interval == 0) else 1.0
                    byte_credit += avg_frame_bytes * (weight / avg_weight)
                    pkt_cnt = int(math.floor((byte_credit + 1e-6) / float(packet_bytes)))
                    if fi + 1 == frames_total and total_src_pkts + pkt_cnt == 0:
                        pkt_cnt = 1
                    byte_credit -= float(pkt_cnt * packet_bytes)
                    total_src_pkts += pkt_cnt
                nominal_dur_s = float(frames_total) / fps
                offered_pps = (float(total_src_pkts) / nominal_dur_s) if nominal_dur_s > 0.0 else fps
                if offered_pps > 0.0:
                    span_ms = (float(window) / offered_pps) * 1000.0 + 1000.0
                    if not math.isfinite(span_ms) or span_ms >= 2_000_000.0:
                        eff_ccat_win = 2_000_000
                    else:
                        eff_ccat_win = int(min(2_000_000.0, max(60_000.0, math.ceil(span_ms))))
                else:
                    eff_ccat_win = 60_000
        else:
            eff_ccat_win = 0
        return ExpectedInvocationConfig(
            app=sc.binary,
            codec=codec,
            seed=seed,
            loss_model=loss_model,
            loss_rate_cfg=loss_rate_cfg,
            mean_burst_cfg=mean_burst_cfg,
            gilbert_p_gb=g_p_gb,
            gilbert_p_bg=g_p_bg,
            gilbert_effective_loss_rate=g_eff_loss,
            blackout_start=blackout_start,
            blackout_len=blackout_len,
            blackout_period=blackout_period,
            reorder_prob=reorder_prob,
            reorder_max_delay_ms=reorder_max_delay_ms,
            dup_prob=dup_prob,
            base_delay_ms=base_delay_ms,
            jitter_ms=jitter_ms,
            rate_mbps=rate_mbps,
            pacing_mode=pacing_mode,
            realtime_pacing=realtime_pacing,
            independent_loss_per_rx=independent_loss_per_rx,
            join_delay_ms=join_delay_ms,
            join_after_packets=join_after_packets,
            packet_bytes=packet_bytes,
            window=window,
            repair_rate=repair_rate,
            tail_flush_repairs=tail_flush_repairs,
            framing=framing,
            field=field,
            transport_mode=eff_transport,
            key_seed=eff_key_seed,
            ccat_window_msec=eff_ccat_win,
            fps=fps,
            bitrate_mbps=bitrate_mbps,
            frames_total=frames_total,
            keyframe_interval=keyframe_interval,
            max_playout_delay_ms=max_playout_delay_ms,
        )

    # voip
    packet_bytes = _parse_cpp_u32(flags["--packet-bytes"], "--packet-bytes") if "--packet-bytes" in flags else 64
    window = _parse_cpp_u32(flags["--window"], "--window") if "--window" in flags else 64
    pps = _parse_cpp_double(flags["--pps"], "--pps") if "--pps" in flags else 50.0
    if "--packets" in flags:
        packets_total = _parse_cpp_u32(flags["--packets"], "--packets")
    else:
        duration_sec = (
            _parse_cpp_double(flags["--duration-sec"], "--duration-sec") if "--duration-sec" in flags else 10.0
        )
        raw_pkts = pps * duration_sec
        if not math.isfinite(raw_pkts) or raw_pkts < 0.5 or raw_pkts > float(MAX_SIMULATED_PACKETS):
            raise AssertionError(
                f"Derived packet count (pps * duration_sec={raw_pkts!r}) out of valid range [1, {MAX_SIMULATED_PACKETS}]"
            )
        packets_total = _llround_nonneg(raw_pkts)
        if packets_total < 1 or packets_total > MAX_SIMULATED_PACKETS:
            raise AssertionError(
                f"Derived packet count {packets_total} out of valid range [1, {MAX_SIMULATED_PACKETS}]"
            )
    deadline_ms = _parse_cpp_double(flags["--deadline-ms"], "--deadline-ms") if "--deadline-ms" in flags else 50.0
    repair_rate = _parse_cpp_double(flags["--repair-rate"], "--repair-rate") if "--repair-rate" in flags else 0.25
    parsed_framing = _normalize_mode2_framing(flags.get("--framing", "compact"))
    parsed_field = _normalize_mode2_field(flags.get("--field", "gf16"))
    parsed_transport = _normalize_mode2_transport(flags.get("--transport", "auto"))
    parsed_key_seed = _parse_cpp_u32(flags["--key-seed"], "--key-seed") if "--key-seed" in flags else 0
    parsed_ccat_win = (
        _parse_cpp_u32(flags["--ccat-window-msec"], "--ccat-window-msec")
        if "--ccat-window-msec" in flags
        else 0
    )
    framing = parsed_framing if codec == "serval" else "native"
    field = parsed_field if codec == "serval" else "gf256"
    eff_key_seed = parsed_key_seed if codec == "serval" else 0
    is_rel = codec == "serval" and framing in ("relative", "relative_f2")
    eff_transport = (
        "authenticated24"
        if (parsed_transport == "authenticated24" or (parsed_transport == "auto" and is_rel))
        else "bare"
    )
    if codec == "ccat":
        if parsed_ccat_win != 0:
            eff_ccat_win = parsed_ccat_win
        else:
            span_ms = (float(window) / pps) * 1000.0 + 1000.0
            if not math.isfinite(span_ms) or span_ms >= 2_000_000.0:
                eff_ccat_win = 2_000_000
            else:
                eff_ccat_win = int(min(2_000_000.0, max(60_000.0, math.ceil(span_ms))))
    else:
        eff_ccat_win = 0
    return ExpectedInvocationConfig(
        app=sc.binary,
        codec=codec,
        seed=seed,
        loss_model=loss_model,
        loss_rate_cfg=loss_rate_cfg,
        mean_burst_cfg=mean_burst_cfg,
        gilbert_p_gb=g_p_gb,
        gilbert_p_bg=g_p_bg,
        gilbert_effective_loss_rate=g_eff_loss,
        blackout_start=blackout_start,
        blackout_len=blackout_len,
        blackout_period=blackout_period,
        reorder_prob=reorder_prob,
        reorder_max_delay_ms=reorder_max_delay_ms,
        dup_prob=dup_prob,
        base_delay_ms=base_delay_ms,
        jitter_ms=jitter_ms,
        rate_mbps=rate_mbps,
        pacing_mode=pacing_mode,
        realtime_pacing=realtime_pacing,
        independent_loss_per_rx=independent_loss_per_rx,
        join_delay_ms=join_delay_ms,
        join_after_packets=join_after_packets,
        packet_bytes=packet_bytes,
        window=window,
        repair_rate=repair_rate,
        tail_flush_repairs=tail_flush_repairs,
        framing=framing,
        field=field,
        transport_mode=eff_transport,
        key_seed=eff_key_seed,
        ccat_window_msec=eff_ccat_win,
        pps=pps,
        packets_total=packets_total,
        deadline_ms=deadline_ms,
    )


def parse_expected_join_times(sc: ScenarioSpec, var: VariantSpec | None = None) -> list[float]:
    return list(build_expected_config(sc, var).join_times_ms)


def mode1_max_packet_id(codec: str, k: int) -> int:
    if codec == "raptorq":
        return (1 << 24) - 1
    if codec == "serval":
        t = 1
        while t < k:
            t <<= 1
        return 0xFFFFFFFF - (t - k)
    return 0xFFFFFFFF


def _mode1_coord(codec: str, k: int, pid: int) -> int:
    if codec != "serval" or pid < k:
        return pid
    t = (1 << (k - 1).bit_length()) if k > 1 else 1
    return t + (pid - k)


def _expected_diode_epoch_crossings(codec: str, k: int, first_pid: int, final_pid: int) -> int:
    """Exact mid-stream 65,536-coordinate epoch crossings for contiguous packet IDs [first_pid, final_pid]."""
    if final_pid <= first_pid:
        return 0
    if codec != "serval":
        return (final_pid >> 16) - (first_pid >> 16)
    crossings = 0
    if first_pid < k:
        sys_end = min(final_pid, k - 1)
        crossings += (_mode1_coord(codec, k, sys_end) >> 16) - (_mode1_coord(codec, k, first_pid) >> 16)
        if final_pid >= k:
            if (_mode1_coord(codec, k, k) >> 16) != (_mode1_coord(codec, k, k - 1) >> 16):
                crossings += 1
    if final_pid >= k:
        rep_start = max(first_pid, k)
        crossings += (_mode1_coord(codec, k, final_pid) >> 16) - (_mode1_coord(codec, k, rep_start) >> 16)
    return crossings


def _expected_mode1_variant(exp: ExpectedInvocationConfig) -> str:
    assert exp.framing is not None and exp.policy is not None
    if exp.codec == "serval":
        suffix = "+inc_rebase" if exp.incremental_epoch_rebase else ""
        return f"{exp.policy}/{exp.framing}{suffix}"
    if exp.codec == "wirehair":
        return f"v1/{exp.framing}"
    if exp.codec == "wirehair_v2":
        return f"v2_borrowed/{exp.framing}"
    if exp.codec == "raptorq":
        return f"rfc6330/{exp.framing}"
    raise AssertionError(f"Unknown Mode 1 codec for variant binding: {exp.codec!r}")


def resolve_executable(build_dir: Path, binary: str) -> Path:
    exe = (build_dir.resolve() / binary).resolve()
    if not exe.is_file() or not os.access(exe, os.X_OK):
        raise FileNotFoundError(f"Executable not found or not executable: {exe}")
    return exe


def run_one(exe: Path, args: list[str], timeout_s: int = 180) -> dict[str, Any]:
    abs_exe = exe.resolve()
    if not abs_exe.is_file() or not os.access(abs_exe, os.X_OK):
        raise FileNotFoundError(f"Executable not found or not executable: {abs_exe}")
    uc = BINARY_TO_USE_CASE.get(abs_exe.name)
    exec_args = normalize_cli_args(uc, args) if uc is not None else list(args)
    t0 = time.monotonic()
    proc = subprocess.run(
        [str(abs_exe), *exec_args],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {abs_exe.name} {' '.join(exec_args)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    data = extract_json_line(proc.stdout)
    data["_runner_wall_ms"] = round(elapsed_ms, 2)
    return data


def _require_num(ctx: str, row: dict[str, Any], key: str, min_val: float | None = None) -> float:
    if key not in row or not _is_finite_num(row[key]):
        raise AssertionError(f"{ctx} Missing or non-numeric required field {key!r}: {row.get(key)!r}")
    val = float(row[key])
    if min_val is not None and val < min_val:
        raise AssertionError(f"{ctx} Field {key!r}={val} below minimum {min_val}")
    return val


def _require_int(ctx: str, row: dict[str, Any], key: str, min_val: int = 0) -> int:
    v = row.get(key)
    if not _is_int(v) or v < min_val:
        raise AssertionError(f"{ctx} Missing or invalid integer field {key!r}: {v!r}")
    return v


def _require_opt_num(ctx: str, row: dict[str, Any], key: str, count_key: str) -> None:
    cnt = _require_int(ctx, row, count_key, 0)
    if key not in row:
        raise AssertionError(f"{ctx} Missing required field {key!r}")
    v = row[key]
    if cnt == 0:
        if v is not None:
            raise AssertionError(f"{ctx} Expected None for {key!r} when {count_key}==0, got {v!r}")
    else:
        if not _is_finite_num(v) or float(v) < 0.0:
            raise AssertionError(
                f"{ctx} Expected finite nonnegative number for {key!r} with {count_key}={cnt}, got {v!r}"
            )


def _require_eq_str(ctx: str, row: dict[str, Any], key: str, expected: str) -> None:
    got = row.get(key)
    if got != expected:
        raise AssertionError(f"{ctx} Field {key!r} mismatch: expected {expected!r}, got {got!r}")


def _require_eq_int(ctx: str, row: dict[str, Any], key: str, expected: int) -> None:
    got = row.get(key)
    if not _is_int(got) or got != expected:
        raise AssertionError(f"{ctx} Field {key!r} mismatch: expected {expected!r}, got {got!r}")


def _require_eq_bool(ctx: str, row: dict[str, Any], key: str, expected: bool) -> None:
    got = row.get(key)
    if not isinstance(got, bool) or got != expected:
        raise AssertionError(f"{ctx} Field {key!r} mismatch: expected {expected!r}, got {got!r}")


def _require_exact_float(ctx: str, row: dict[str, Any], key: str, expected: float) -> None:
    if key not in row or not _is_finite_num(row[key]):
        raise AssertionError(f"{ctx} Missing or non-numeric required field {key!r}: {row.get(key)!r}")
    got = row[key]
    if got != float(expected):
        raise AssertionError(f"{ctx} Field {key!r} exact mismatch: expected {expected!r}, got {got!r}")


def _expected_scheduled_repairs(src_sent: int, repair_rate: float, tail_flush: int) -> int:
    if src_sent <= 0 or repair_rate <= 0.0:
        sched = 0
    else:
        exact_prod = float(src_sent) * repair_rate
        exact_target = exact_prod + 1e-12 * max(1.0, exact_prod)
        sched = int(math.floor(exact_target)) if exact_target > 0.0 else 0
    return sched + tail_flush


def _expected_mode2_repair_payload_wire_bytes(codec: str, field: str, packet_bytes: int) -> int:
    if codec == "serval":
        align = 4 if field == "gf32" else 2
        return ((packet_bytes + align - 1) // align) * align
    return packet_bytes


def _require_exact_opt_float(
    ctx: str, row: dict[str, Any], key: str, expected: float | None
) -> None:
    if key not in row:
        raise AssertionError(f"{ctx} Missing required field {key!r}")
    got = row[key]
    if expected is None:
        if got is not None:
            raise AssertionError(f"{ctx} Expected None for {key!r}, got {got!r}")
    else:
        if not _is_finite_num(got) or got != float(expected):
            raise AssertionError(f"{ctx} Field {key!r} exact mismatch: expected {expected!r}, got {got!r}")


def _require_approx(
    ctx: str,
    row: dict[str, Any],
    key: str,
    expected: float,
    decimals: int,
    extra_tol: float = 0.0,
) -> float:
    got = _require_num(ctx, row, key)
    tol = 0.55 * (10.0 ** (-decimals)) + 1e-9 * max(1.0, abs(expected)) + extra_tol
    if abs(got - expected) > tol:
        raise AssertionError(
            f"{ctx} Field {key!r} arithmetic invariant failed: expected {expected:.{decimals + 2}f} "
            f"(±{tol:.6g}), got {got!r}"
        )
    return got


def _require_ratio_with_denom_rounding(
    ctx: str,
    row: dict[str, Any],
    key: str,
    numerator: float,
    denom_printed: float,
    denom_decimals: int,
    out_decimals: int,
) -> float:
    got = _require_num(ctx, row, key, min_val=0.0)
    half_step = 0.500001 * (10.0 ** (-denom_decimals))
    hi_denom = denom_printed + half_step
    lo_val = numerator / hi_denom if hi_denom > 0.0 else 0.0
    if denom_printed > half_step:
        lo_denom = denom_printed - half_step
        hi_val = numerator / lo_denom
        out_tol = 0.55 * (10.0 ** (-out_decimals)) + 1e-9 * max(1.0, hi_val)
        if got < lo_val - out_tol or got > hi_val + out_tol:
            raise AssertionError(
                f"{ctx} Field {key!r} ratio invariant failed: numerator={numerator}, "
                f"denom={denom_printed} (±{half_step:g}) => expected in "
                f"[{lo_val - out_tol:.{out_decimals + 2}f}, {hi_val + out_tol:.{out_decimals + 2}f}], "
                f"got {got!r}"
            )
    else:
        out_tol = 0.55 * (10.0 ** (-out_decimals)) + 1e-9 * max(1.0, lo_val)
        if got != 0.0 and got < lo_val - out_tol:
            raise AssertionError(
                f"{ctx} Field {key!r} ratio invariant failed near zero denom={denom_printed}: "
                f"expected 0 or >= {lo_val - out_tol:.{out_decimals + 2}f}, got {got!r}"
            )
    return got


def _verify_invocation_binding(
    ctx: str,
    sc: ScenarioSpec,
    var: VariantSpec,
    row: dict[str, Any],
    exp: ExpectedInvocationConfig,
) -> None:
    _require_eq_str(ctx, row, "app", exp.app)
    _require_eq_str(ctx, row, "codec", exp.codec)
    _require_eq_int(ctx, row, "seed", exp.seed)
    _require_eq_str(ctx, row, "loss_model", exp.loss_model)
    _require_eq_int(ctx, row, "packet_bytes", exp.packet_bytes)

    _require_exact_float(ctx, row, "loss_rate_cfg", exp.loss_rate_cfg)
    _require_exact_float(ctx, row, "mean_burst_cfg", exp.mean_burst_cfg)
    _require_exact_opt_float(ctx, row, "gilbert_p_gb", exp.gilbert_p_gb)
    _require_exact_opt_float(ctx, row, "gilbert_p_bg", exp.gilbert_p_bg)
    _require_exact_opt_float(ctx, row, "gilbert_effective_loss_rate", exp.gilbert_effective_loss_rate)
    _require_eq_int(ctx, row, "blackout_start", exp.blackout_start)
    _require_eq_int(ctx, row, "blackout_len", exp.blackout_len)
    _require_eq_int(ctx, row, "blackout_period", exp.blackout_period)
    _require_exact_float(ctx, row, "reorder_prob", exp.reorder_prob)
    _require_exact_float(ctx, row, "reorder_max_delay_ms", exp.reorder_max_delay_ms)
    _require_exact_float(ctx, row, "dup_prob", exp.dup_prob)
    _require_exact_float(ctx, row, "base_delay_ms", exp.base_delay_ms)
    _require_exact_float(ctx, row, "jitter_ms", exp.jitter_ms)
    _require_exact_float(ctx, row, "rate_mbps", exp.rate_mbps)
    _require_eq_str(ctx, row, "pacing_mode", exp.pacing_mode)
    _require_eq_bool(ctx, row, "realtime_pacing", exp.realtime_pacing)
    _require_eq_bool(ctx, row, "independent_loss_per_rx", exp.independent_loss_per_rx)
    _require_exact_float(ctx, row, "join_delay_ms", exp.join_delay_ms)
    _require_eq_int(ctx, row, "join_after_packets", exp.join_after_packets)

    if sc.use_case in ("file", "diode"):
        assert exp.k is not None and exp.framing is not None and exp.policy is not None
        assert exp.start_repair_id is not None
        _require_eq_int(ctx, row, "k", exp.k)
        _require_eq_str(ctx, row, "framing", exp.framing)
        _require_eq_str(ctx, row, "policy", exp.policy)
        _require_eq_bool(ctx, row, "incremental_epoch_rebase", exp.incremental_epoch_rebase)
        _require_eq_int(ctx, row, "start_repair_id", exp.start_repair_id)
        if sc.use_case == "file":
            assert exp.blocks is not None
            _require_eq_int(ctx, row, "blocks", exp.blocks)
            _require_eq_bool(ctx, row, "verify_extra_packet", exp.verify_extra_packet)
            _require_eq_bool(ctx, row, "inject_bitflip", exp.inject_bitflip)
        else:
            _require_eq_bool(ctx, row, "include_systematic", exp.include_systematic)
            _require_eq_int(ctx, row, "num_receivers", len(exp.join_times_ms))
            if "join_times_ms" not in row:
                raise AssertionError(f"{ctx} Missing required diode field 'join_times_ms'")
            jt = row["join_times_ms"]
            if not isinstance(jt, list) or len(jt) != len(exp.join_times_ms):
                raise AssertionError(
                    f"{ctx} join_times_ms mismatch: expected {list(exp.join_times_ms)!r}, got {jt!r}"
                )
            for idx, (got_j, exp_j) in enumerate(zip(jt, exp.join_times_ms)):
                if not _is_finite_num(got_j) or got_j != float(exp_j):
                    raise AssertionError(
                        f"{ctx} join_times_ms[{idx}] exact mismatch: expected {exp_j!r}, got {got_j!r}"
                    )
    elif sc.use_case in ("video", "voip"):
        assert exp.window is not None and exp.repair_rate is not None
        assert exp.tail_flush_repairs is not None
        assert exp.framing is not None and exp.field is not None
        assert exp.transport_mode is not None and exp.key_seed is not None
        _require_eq_int(ctx, row, "window", exp.window)
        _require_exact_float(ctx, row, "repair_rate", exp.repair_rate)
        _require_eq_int(ctx, row, "tail_flush_repairs", exp.tail_flush_repairs)
        _require_eq_str(ctx, row, "framing", exp.framing)
        _require_eq_str(ctx, row, "field", exp.field)
        _require_eq_str(ctx, row, "transport_mode", exp.transport_mode)
        _require_eq_int(ctx, row, "key_seed", exp.key_seed)
        if sc.use_case == "video":
            assert exp.fps is not None and exp.bitrate_mbps is not None
            assert exp.frames_total is not None and exp.keyframe_interval is not None
            assert exp.max_playout_delay_ms is not None
            _require_exact_float(ctx, row, "fps", exp.fps)
            _require_exact_float(ctx, row, "bitrate_mbps", exp.bitrate_mbps)
            _require_eq_int(ctx, row, "frames_total", exp.frames_total)
            _require_eq_int(ctx, row, "keyframe_interval", exp.keyframe_interval)
            _require_exact_float(ctx, row, "max_playout_delay_ms", exp.max_playout_delay_ms)
        else:
            assert exp.pps is not None and exp.packets_total is not None and exp.deadline_ms is not None
            _require_exact_float(ctx, row, "pps", exp.pps)
            _require_eq_int(ctx, row, "packets_total", exp.packets_total)
            _require_exact_float(ctx, row, "deadline_ms", exp.deadline_ms)


def verify_row_invariants(
    sc: ScenarioSpec,
    var: VariantSpec,
    row: dict[str, Any],
    require_competitors: bool = False,
) -> str:
    """Validate result row against strict schema, invocation binding, arithmetic, drop, and byte-exact invariants.

    Returns:
      - "ok" for a certified passing run
      - "expected_skip" for an explicitly expected protocol ceiling
      - "unbuilt_skip" for an optional non-Serval competitor compiled out
    Raises AssertionError on any violation or unexpected non-ok status.
    """
    ctx = f"[{sc.scenario_id} / {var.label}]"
    if not isinstance(row, dict):
        raise AssertionError(f"{ctx} Result row must be a JSON object")
    reserved_found = RESERVED_RUNNER_KEYS.intersection(row.keys())
    if reserved_found:
        raise AssertionError(
            f"{ctx} Child result contains reserved runner attribution key(s): {sorted(reserved_found)}"
        )
    _assert_all_finite(row)

    st = row.get("status")
    if not isinstance(st, str) or not st:
        raise AssertionError(f"{ctx} Missing or invalid 'status' field: {st!r}")

    exp = build_expected_config(sc, var)
    _verify_invocation_binding(ctx, sc, var, row, exp)

    kdrops = row.get("kernel_udp_drops")
    if not _is_int(kdrops) or kdrops != 0:
        raise AssertionError(f"{ctx} kernel_udp_drops must be integer 0, got {kdrops!r} ({type(kdrops).__name__})")

    if st != "ok":
        if st == "unsupported_codec":
            if exp.codec != "serval" and not require_competitors:
                return "unbuilt_skip"
            raise AssertionError(
                f"{ctx} Required codec {exp.codec!r} reported status='unsupported_codec': {row.get('error', '')}"
            )
        if st in var.expected_skip_statuses:
            return "expected_skip"
        raise AssertionError(
            f"{ctx} Unexpected non-ok status={st!r} "
            f"(expected 'ok' or {sorted(var.expected_skip_statuses)}): {row.get('error', '')}"
        )

    if row.get("byte_exact_verified") is not True:
        raise AssertionError(
            f"{ctx} byte_exact_verified must be boolean True, got {row.get('byte_exact_verified')!r}"
        )

    if "decoder_nonfatal_errors" in row:
        nf = row["decoder_nonfatal_errors"]
        if not _is_int(nf) or nf != 0:
            raise AssertionError(f"{ctx} decoder_nonfatal_errors must be integer 0, got {nf!r}")

    if "auth_mac_failures" in row:
        mf = row["auth_mac_failures"]
        if not _is_int(mf) or mf != 0:
            raise AssertionError(f"{ctx} auth_mac_failures must be integer 0, got {mf!r}")

    if "sha256_match" in row:
        _require_eq_bool(ctx, row, "sha256_match", True)

    # Validate required per-application metrics and arithmetic invariants (S10, D-10, D-11, S3, S1).
    if sc.use_case == "file":
        assert exp.blocks is not None and exp.k is not None
        if exp.packet_bytes < 1:
            raise AssertionError(f"{ctx} Status 'ok' impossible with packet_bytes={exp.packet_bytes}")
        _require_eq_str(ctx, row, "variant", _expected_mode1_variant(exp))
        _require_eq_bool(ctx, row, "sha256_match", True)
        _require_eq_int(ctx, row, "blocks_completed", exp.blocks)
        exp_src_bytes = exp.blocks * exp.k * exp.packet_bytes
        _require_eq_int(ctx, row, "total_source_bytes", exp_src_bytes)
        tx_pkts = _require_int(ctx, row, "tx_packets", exp.blocks * exp.k)
        tx_hdr_b = _require_int(ctx, row, "tx_codec_header_bytes", 0)
        tx_pay_wire_b = _require_int(ctx, row, "tx_payload_wire_bytes", 0)
        tx_udp_pay_b = _require_int(ctx, row, "tx_udp_payload_bytes", 0)
        if tx_udp_pay_b != tx_hdr_b + tx_pay_wire_b:
            raise AssertionError(
                f"{ctx} tx_udp_payload_bytes={tx_udp_pay_b} != tx_codec_header_bytes ({tx_hdr_b}) + "
                f"tx_payload_wire_bytes ({tx_pay_wire_b})"
            )
        exp_tx_wire = tx_udp_pay_b + 28 * tx_pkts
        _require_eq_int(ctx, row, "tx_wire_bytes", exp_tx_wire)
        desc_b = _require_int(ctx, row, "session_descriptor_bytes_total", 0)
        exp_tx_wire_desc = exp_tx_wire + desc_b
        _require_eq_int(ctx, row, "tx_wire_bytes_incl_descriptor", exp_tx_wire_desc)

        _require_approx(
            ctx, row, "wire_overhead_pct",
            100.0 * (exp_tx_wire - exp_src_bytes) / float(exp_src_bytes), 4,
        )
        _require_approx(
            ctx, row, "wire_overhead_incl_descriptor_pct",
            100.0 * (exp_tx_wire_desc - exp_src_bytes) / float(exp_src_bytes), 4,
        )
        _require_approx(
            ctx, row, "udp_payload_overhead_pct",
            100.0 * (tx_udp_pay_b - exp_src_bytes) / float(exp_src_bytes), 4,
        )
        _require_approx(
            ctx, row, "udp_payload_overhead_incl_descriptor_pct",
            100.0 * (tx_udp_pay_b + desc_b - exp_src_bytes) / float(exp_src_bytes), 4,
        )

        tot_extra = _require_int(ctx, row, "total_extra_packets_above_k", 0)
        _require_approx(ctx, row, "mean_extra_packets_above_k", tot_extra / float(exp.blocks), 4)

        wall_ms = _require_num(ctx, row, "wall_elapsed_ms", min_val=0.0)
        wall_mbs = _require_ratio_with_denom_rounding(
            ctx, row, "wall_goodput_mbs", float(exp_src_bytes) / 1000.0, wall_ms, 3, 3
        )
        _require_ratio_with_denom_rounding(
            ctx, row, "wall_goodput_mbps", 8.0 * float(exp_src_bytes) / 1000.0, wall_ms, 3, 3
        )
        _require_approx(ctx, row, "wall_goodput_mbps", 8.0 * wall_mbs, 3, extra_tol=8.0 * 0.00055)

        p_gen = _require_num(ctx, row, "phase_payload_gen_ms", min_val=0.0)
        p_enc = _require_num(ctx, row, "phase_codec_encode_ms", min_val=0.0)
        p_io = _require_num(ctx, row, "phase_channel_io_ms", min_val=0.0)
        p_dec = _require_num(ctx, row, "phase_codec_decode_ms", min_val=0.0)
        p_ver = _require_num(ctx, row, "phase_verify_ms", min_val=0.0)
        phase_sum = p_gen + p_enc + p_io + p_dec + p_ver
        if phase_sum > wall_ms + 0.01:
            raise AssertionError(
                f"{ctx} Sum of disjoint phase timers ({phase_sum:.3f} ms) exceeds wall_elapsed_ms ({wall_ms:.3f} ms)"
            )
        xfer_ms = _require_approx(
            ctx, row, "transfer_only_wall_ms", p_enc + p_io + p_dec, 3, extra_tol=0.002
        )
        _require_ratio_with_denom_rounding(
            ctx, row, "transfer_only_goodput_mbs", float(exp_src_bytes) / 1000.0, xfer_ms, 3, 3
        )

        _require_num(ctx, row, "encode_setup_total_us", min_val=0.0)
        _require_num(ctx, row, "emit_cpu_total_us", min_val=0.0)
        ep50 = _require_num(ctx, row, "emit_p50_us", min_val=0.0)
        ep99 = _require_num(ctx, row, "emit_p99_us", min_val=0.0)
        epmax = _require_num(ctx, row, "emit_max_us", min_val=0.0)
        if ep50 > ep99 + 1e-6 or ep99 > epmax + 1e-6:
            raise AssertionError(
                f"{ctx} Non-monotone file emit latencies: p50={ep50}, p99={ep99}, max={epmax}"
            )
        _require_num(ctx, row, "decode_cpu_total_us", min_val=0.0)
        s50 = _require_num(ctx, row, "decode_solve_p50_us", min_val=0.0)
        s99 = _require_num(ctx, row, "decode_solve_p99_us", min_val=0.0)
        if s50 > s99 + 1e-6:
            raise AssertionError(f"{ctx} decode_solve_p50_us={s50} > decode_solve_p99_us={s99}")
        c50 = _require_num(ctx, row, "decode_cpu_p50_us", min_val=0.0)
        c99 = _require_num(ctx, row, "decode_cpu_p99_us", min_val=0.0)
        if c50 > c99 + 1e-6:
            raise AssertionError(f"{ctx} decode_cpu_p50_us={c50} > decode_cpu_p99_us={c99}")
        exp_ver_blocks = exp.blocks if exp.verify_extra_packet else 0
        exp_flips = exp.blocks if exp.inject_bitflip else 0
        _require_eq_int(ctx, row, "verify_extra_blocks_checked", exp_ver_blocks)
        _require_eq_int(ctx, row, "verify_extra_bitflips_injected", exp_flips)
        _require_eq_int(ctx, row, "verify_extra_bitflips_caught", exp_flips)
        _require_num(ctx, row, "verify_extra_cpu_total_us", min_val=0.0)
        _require_opt_num(ctx, row, "verify_extra_cpu_p50_us", "verify_extra_blocks_checked")
        _require_opt_num(ctx, row, "verify_extra_cpu_p99_us", "verify_extra_blocks_checked")
        if exp_ver_blocks > 0:
            if tx_pkts < exp.blocks * (exp.k + 1):
                raise AssertionError(
                    f"{ctx} verify_extra_packet requires tx_packets >= blocks*(k+1) "
                    f"({exp.blocks * (exp.k + 1)}), got {tx_pkts}"
                )
            vp50 = float(row["verify_extra_cpu_p50_us"])
            vp99 = float(row["verify_extra_cpu_p99_us"])
            if vp50 > vp99 + 1e-6:
                raise AssertionError(f"{ctx} verify_extra_cpu_p50_us={vp50} > verify_extra_cpu_p99_us={vp99}")
    elif sc.use_case == "diode":
        assert exp.k is not None and exp.start_repair_id is not None
        if exp.packet_bytes < 1:
            raise AssertionError(f"{ctx} Status 'ok' impossible with packet_bytes={exp.packet_bytes}")
        _require_eq_str(ctx, row, "variant", _expected_mode1_variant(exp))
        exp_joins = exp.join_times_ms
        exp_n_rx = len(exp_joins)
        exp_obj_bytes = exp.k * exp.packet_bytes
        _require_eq_int(ctx, row, "object_bytes", exp_obj_bytes)
        _require_eq_int(ctx, row, "completed_receivers", exp_n_rx)
        total_tx = _require_int(ctx, row, "total_tx_packets", 1)
        total_tx_wire = _require_int(ctx, row, "total_tx_wire_bytes", 28 * total_tx)
        desc_b = _require_int(ctx, row, "session_descriptor_bytes", 0)
        _require_eq_int(ctx, row, "total_tx_wire_bytes_incl_descriptor", total_tx_wire + desc_b)

        rxs = row.get("receivers")
        if not isinstance(rxs, list) or len(rxs) != exp_n_rx:
            raise AssertionError(
                f"{ctx} Expected {exp_n_rx} receiver entries, got {len(rxs) if isinstance(rxs, list) else type(rxs).__name__}"
            )
        sum_j2c = 0.0
        max_j2c = 0.0
        sum_extra = 0
        sum_ov = 0.0
        sum_ov_desc = 0.0
        sum_need_ov = 0.0
        sum_need_ov_desc = 0.0
        for idx, (rx, exp_j) in enumerate(zip(rxs, exp_joins)):
            rctx = f"{ctx} receivers[{idx}]"
            if not isinstance(rx, dict):
                raise AssertionError(f"{rctx} is not an object")
            _require_eq_str(rctx, rx, "name", f"rx{idx}")
            _require_exact_float(rctx, rx, "join_ms", float(exp_j))
            _require_eq_int(rctx, rx, "join_after_packets", exp.join_after_packets)
            _require_eq_bool(rctx, rx, "completed", True)
            _require_eq_bool(rctx, rx, "verified", True)
            j2c = _require_num(rctx, rx, "join_to_complete_ms", min_val=0.0)
            sum_j2c += j2c
            max_j2c = max(max_j2c, j2c)

            rx_recvd = _require_int(rctx, rx, "rx_packets_received", exp.k)
            rx_need_pkts = _require_int(rctx, rx, "rx_packets_needed", exp.k)
            uniq = _require_int(rctx, rx, "unique_packets_used", exp.k)
            if uniq > total_tx:
                raise AssertionError(
                    f"{rctx} unique_packets_used={uniq} exceeds total_tx_packets={total_tx}"
                )
            if rx_recvd > 2 * total_tx:
                raise AssertionError(
                    f"{rctx} rx_packets_received={rx_recvd} exceeds 2 * total_tx_packets ({2 * total_tx})"
                )
            if rx_need_pkts > rx_recvd:
                raise AssertionError(
                    f"{rctx} rx_packets_needed={rx_need_pkts} exceeds rx_packets_received={rx_recvd}"
                )
            if uniq > rx_need_pkts:
                raise AssertionError(
                    f"{rctx} unique_packets_used={uniq} exceeds rx_packets_needed={rx_need_pkts}"
                )
            extra = _require_eq_int(rctx, rx, "extra_packets_above_k", uniq - exp.k)
            _ = extra
            sum_extra += uniq - exp.k

            rx_wire = _require_int(rctx, rx, "rx_wire_bytes", 0)
            rx_wire_desc = rx_wire + desc_b
            _require_eq_int(rctx, rx, "rx_wire_bytes_incl_descriptor", rx_wire_desc)
            rx_need = _require_int(rctx, rx, "rx_wire_bytes_needed", 0)
            if rx_need > rx_wire:
                raise AssertionError(
                    f"{rctx} rx_wire_bytes_needed={rx_need} exceeds rx_wire_bytes={rx_wire}"
                )
            rx_need_desc = rx_need + desc_b
            _require_eq_int(rctx, rx, "rx_wire_bytes_needed_incl_descriptor", rx_need_desc)

            ov = 100.0 * (rx_wire - exp_obj_bytes) / float(exp_obj_bytes)
            ov_d = 100.0 * (rx_wire_desc - exp_obj_bytes) / float(exp_obj_bytes)
            nov = 100.0 * (rx_need - exp_obj_bytes) / float(exp_obj_bytes)
            nov_d = 100.0 * (rx_need_desc - exp_obj_bytes) / float(exp_obj_bytes)
            _require_approx(rctx, rx, "rx_wire_overhead_pct", ov, 4)
            _require_approx(rctx, rx, "rx_wire_overhead_incl_descriptor_pct", ov_d, 4)
            _require_approx(rctx, rx, "rx_wire_needed_overhead_pct", nov, 4)
            _require_approx(rctx, rx, "rx_wire_needed_overhead_incl_descriptor_pct", nov_d, 4)
            sum_ov += ov
            sum_ov_desc += ov_d
            sum_need_ov += nov
            sum_need_ov_desc += nov_d

        first_pid = _require_int(ctx, row, "first_tx_packet_id", 0)
        final_pid = _require_int(ctx, row, "final_tx_packet_id", first_pid)
        exp_first_pid = (
            0 if (exp.include_systematic and exp.start_repair_id == 0) else (exp.start_repair_id + exp.k)
        )
        exp_final_pid = first_pid + total_tx - 1
        max_pid = mode1_max_packet_id(exp.codec, exp.k)
        if first_pid != exp_first_pid:
            raise AssertionError(
                f"{ctx} first_tx_packet_id mismatch: expected {exp_first_pid}, got {first_pid}"
            )
        if final_pid != exp_final_pid:
            raise AssertionError(
                f"{ctx} final_tx_packet_id={final_pid} != first_tx_packet_id + total_tx_packets - 1 ({exp_final_pid})"
            )
        if final_pid > max_pid:
            raise AssertionError(
                f"{ctx} final_tx_packet_id={final_pid} exceeds {exp.codec} max_packet_id={max_pid}"
            )
        _require_approx(ctx, row, "mean_join_to_complete_ms", sum_j2c / float(exp_n_rx), 3, extra_tol=0.001)
        _require_approx(ctx, row, "max_join_to_complete_ms", max_j2c, 3)
        _require_approx(ctx, row, "mean_extra_packets_above_k", sum_extra / float(exp_n_rx), 4)
        _require_approx(ctx, row, "mean_rx_wire_overhead_pct", sum_ov / float(exp_n_rx), 4)
        _require_approx(ctx, row, "mean_rx_wire_overhead_incl_descriptor_pct", sum_ov_desc / float(exp_n_rx), 4)
        _require_approx(ctx, row, "mean_rx_wire_needed_overhead_pct", sum_need_ov / float(exp_n_rx), 4)
        _require_approx(
            ctx, row, "mean_rx_wire_needed_overhead_incl_descriptor_pct", sum_need_ov_desc / float(exp_n_rx), 4
        )
        ep50 = _require_num(ctx, row, "emit_p50_us", min_val=0.0)
        ep99 = _require_num(ctx, row, "emit_p99_us", min_val=0.0)
        ep999 = _require_num(ctx, row, "emit_p999_us", min_val=0.0)
        epmax = _require_num(ctx, row, "emit_max_us", min_val=0.0)
        if ep50 > ep99 + 1e-6 or ep99 > ep999 + 1e-6 or ep999 > epmax + 1e-6:
            raise AssertionError(
                f"{ctx} Non-monotone diode emit latencies: p50={ep50}, p99={ep99}, p999={ep999}, max={epmax}"
            )
        ep_xings = _require_int(ctx, row, "epoch_crossings", 0)
        exp_ep_xings = _expected_diode_epoch_crossings(exp.codec, exp.k, first_pid, final_pid)
        if ep_xings != exp_ep_xings:
            raise AssertionError(
                f"{ctx} epoch_crossings={ep_xings} != expected {exp_ep_xings} "
                f"for pid range [{first_pid}..{final_pid}] (codec={exp.codec}, k={exp.k})"
            )
        _require_opt_num(ctx, row, "epoch_crossing_emit_max_us", "epoch_crossings")
        if ep_xings > 0:
            ep_x_max = float(row["epoch_crossing_emit_max_us"])
            if ep_x_max > epmax + 1e-6:
                raise AssertionError(
                    f"{ctx} epoch_crossing_emit_max_us={ep_x_max} > emit_max_us={epmax}"
                )
        rx_straddle_count = 0
        for idx, rx in enumerate(rxs):
            rctx = f"{ctx} receivers[{idx}]"
            st_flag = rx.get("straddled_epoch")
            if not isinstance(st_flag, bool):
                raise AssertionError(f"{rctx} Missing or non-bool 'straddled_epoch': {st_flag!r}")
            if exp.reorder_prob == 0.0:
                rx_fp = _require_int(rctx, rx, "first_packet_id", 0)
                rx_lp = _require_int(rctx, rx, "last_packet_id", rx_fp)
                exp_rx_straddle = (
                    (_mode1_coord(exp.codec, exp.k, rx_fp) >> 16)
                    != (_mode1_coord(exp.codec, exp.k, rx_lp) >> 16)
                )
                if st_flag != exp_rx_straddle:
                    raise AssertionError(
                        f"{rctx} straddled_epoch={st_flag} != expected {exp_rx_straddle} "
                        f"for pids [{rx_fp}..{rx_lp}]"
                    )
            if st_flag:
                rx_straddle_count += 1
        _require_eq_int(ctx, row, "epoch_straddle_receivers", rx_straddle_count)
        if sc.scenario_id == "diode_epoch_rebase_f3alt":
            if ep_xings < 1 or row["epoch_crossing_emit_max_us"] is None:
                raise AssertionError(
                    f"{ctx} diode_epoch_rebase_f3alt must cross >= 1 epoch boundary with non-null "
                    f"epoch_crossing_emit_max_us, got crossings={ep_xings}"
                )
            if len(rxs) < 2 or rxs[1].get("straddled_epoch") is not True:
                raise AssertionError(
                    f"{ctx} diode_epoch_rebase_f3alt requires receivers[1]['straddled_epoch'] == True"
                )
        s50 = _require_num(ctx, row, "decode_solve_p50_us", min_val=0.0)
        s99 = _require_num(ctx, row, "decode_solve_p99_us", min_val=0.0)
        if s50 > s99 + 1e-6:
            raise AssertionError(f"{ctx} decode_solve_p50_us={s50} > decode_solve_p99_us={s99}")
    elif sc.use_case == "video":
        assert exp.ccat_window_msec is not None and exp.frames_total is not None
        assert exp.max_playout_delay_ms is not None
        if exp.packet_bytes < 1:
            raise AssertionError(f"{ctx} Status 'ok' impossible with packet_bytes={exp.packet_bytes}")
        exp_variant = f"{exp.field}/{exp.framing}" if exp.codec == "serval" else "gf256/native"
        _require_eq_str(ctx, row, "variant", exp_variant)
        _require_eq_int(ctx, row, "ccat_window_msec", exp.ccat_window_msec)
        exp_anchor_mode = (
            "per_datagram_hmac_sha256_replay_window_24b"
            if exp.transport_mode == "authenticated24"
            else "none"
        )
        _require_eq_str(ctx, row, "relative_anchor_mode", exp_anchor_mode)
        _require_int(ctx, row, "backpressure_retries", 0)
        bp_pre_drains = _require_int(ctx, row, "backpressure_pre_drains", 0)
        if exp.codec != "ccat" and bp_pre_drains != 0:
            raise AssertionError(
                f"{ctx} backpressure_pre_drains={bp_pre_drains} must be 0 for non-CCat codec {exp.codec!r}"
            )

        src_sent = _require_int(ctx, row, "source_packets_sent", 1)
        rep_sent = _require_int(ctx, row, "repair_packets_sent", 0)
        rep_need_more = _require_int(ctx, row, "emit_repair_need_more", 0)
        assert exp.repair_rate is not None and exp.tail_flush_repairs is not None and exp.field is not None
        exp_sched_repairs = _expected_scheduled_repairs(
            src_sent, exp.repair_rate, exp.tail_flush_repairs
        )
        if rep_sent + rep_need_more != exp_sched_repairs:
            raise AssertionError(
                f"{ctx} repair_packets_sent ({rep_sent}) + emit_repair_need_more ({rep_need_more}) "
                f"!= expected scheduled repairs ({exp_sched_repairs})"
            )
        if exp.codec == "serval" and rep_need_more != 0:
            raise AssertionError(
                f"{ctx} Serval emit_repair_need_more={rep_need_more} must be 0"
            )
        total_sent = src_sent + rep_sent
        exp_auth_bytes = 24 * total_sent if exp.transport_mode == "authenticated24" else 0
        _require_eq_int(ctx, row, "transport_auth_header_bytes_total", exp_auth_bytes)

        exp_raw_media = src_sent * exp.packet_bytes
        _require_eq_int(ctx, row, "raw_media_bytes", exp_raw_media)
        exp_ip_udp = 28 * total_sent
        _require_eq_int(ctx, row, "ip_udp_header_bytes_total", exp_ip_udp)
        codec_hdr_b = _require_int(ctx, row, "codec_header_bytes_total", 0)
        exp_rep_pay_wire = rep_sent * _expected_mode2_repair_payload_wire_bytes(
            exp.codec, exp.field, exp.packet_bytes
        )
        _require_eq_int(ctx, row, "repair_payload_wire_bytes_total", exp_rep_pay_wire)
        exp_udp_pay = exp_raw_media + exp_rep_pay_wire + codec_hdr_b + exp_auth_bytes
        _require_eq_int(ctx, row, "udp_tx_payload_bytes", exp_udp_pay)
        exp_total_wire = exp_udp_pay + exp_ip_udp
        _require_eq_int(ctx, row, "total_udp_wire_bytes", exp_total_wire)
        _require_eq_int(ctx, row, "udp_tx_wire_bytes", exp_total_wire)

        dup_dgrams = _require_int(ctx, row, "duplicated_datagrams", 0)
        dup_ign = _require_int(ctx, row, "dup_packets_ignored", 0)
        dup_src_ign = _require_int(ctx, row, "dup_source_packets_ignored", 0)
        dup_rep_ign = _require_int(ctx, row, "dup_repair_packets_ignored", 0)
        if dup_src_ign + dup_rep_ign != dup_ign:
            raise AssertionError(
                f"{ctx} dup_source_packets_ignored ({dup_src_ign}) + dup_repair_packets_ignored "
                f"({dup_rep_ign}) != dup_packets_ignored ({dup_ign})"
            )
        tdup_src = _require_int(ctx, row, "transport_dup_source_datagrams", 0)
        tdup_rep = _require_int(ctx, row, "transport_dup_repair_datagrams", 0)
        auth_rep_rej_v = _require_int(ctx, row, "auth_replays_rejected", 0)
        if tdup_src + tdup_rep > dup_dgrams:
            raise AssertionError(
                f"{ctx} transport_dup_source_datagrams ({tdup_src}) + transport_dup_repair_datagrams "
                f"({tdup_rep}) > duplicated_datagrams ({dup_dgrams})"
            )
        if auth_rep_rej_v == 0 and tdup_src + tdup_rep != dup_dgrams:
            raise AssertionError(
                f"{ctx} transport_dup_source_datagrams ({tdup_src}) + transport_dup_repair_datagrams "
                f"({tdup_rep}) != duplicated_datagrams ({dup_dgrams}) with auth_replays_rejected==0"
            )

        avg_src_hdr = _require_num(ctx, row, "avg_source_header_bytes", min_val=0.0)
        avg_rep_hdr = _require_num(ctx, row, "avg_repair_header_bytes", min_val=0.0)
        if src_sent > 0 and avg_src_hdr <= 0.0:
            raise AssertionError(f"{ctx} avg_source_header_bytes={avg_src_hdr} must be > 0 with src_sent={src_sent}")
        if rep_sent == 0:
            if avg_rep_hdr != 0.0:
                raise AssertionError(f"{ctx} avg_repair_header_bytes={avg_rep_hdr} must be 0.0 with rep_sent==0")
        elif avg_rep_hdr <= 0.0:
            raise AssertionError(f"{ctx} avg_repair_header_bytes={avg_rep_hdr} must be > 0 with rep_sent={rep_sent}")
        hdr_recon = src_sent * avg_src_hdr + rep_sent * avg_rep_hdr
        hdr_tol = 0.0055 * float(total_sent) + 1e-6
        if abs(hdr_recon - float(codec_hdr_b)) > hdr_tol:
            raise AssertionError(
                f"{ctx} avg header bytes do not reconcile with codec_header_bytes_total: "
                f"{src_sent}*{avg_src_hdr} + {rep_sent}*{avg_rep_hdr} = {hdr_recon:.4f} vs {codec_hdr_b} (±{hdr_tol:.4f})"
            )
        _require_approx(
            ctx, row, "codec_framing_overhead_pct",
            100.0 * codec_hdr_b / float(exp_raw_media), 4,
        )
        _require_approx(
            ctx, row, "total_udp_wire_overhead_pct",
            100.0 * (exp_total_wire - exp_raw_media) / float(exp_raw_media), 4,
        )

        # Packet loss & recovery consistency.
        src_elig = _require_int(ctx, row, "source_packets_eligible", 0)
        if src_elig > src_sent:
            raise AssertionError(f"{ctx} source_packets_eligible={src_elig} > source_packets_sent={src_sent}")
        src_drop_raw = _require_int(ctx, row, "source_packets_dropped_raw", 0)
        src_direct = _require_int(ctx, row, "source_packets_direct", 0)
        if src_drop_raw + src_direct != src_elig:
            raise AssertionError(
                f"{ctx} source_packets_dropped_raw ({src_drop_raw}) + source_packets_direct ({src_direct}) "
                f"!= source_packets_eligible ({src_elig})"
            )
        src_pf_dir = _require_int(ctx, row, "source_packets_post_fec_direct", 0)
        src_rec_fec = _require_int(ctx, row, "source_packets_recovered_fec", 0)
        src_unrec = _require_int(ctx, row, "source_packets_unrecovered", 0)
        if src_pf_dir + src_rec_fec + src_unrec != src_elig:
            raise AssertionError(
                f"{ctx} source_packets_post_fec_direct ({src_pf_dir}) + source_packets_recovered_fec ({src_rec_fec}) "
                f"+ source_packets_unrecovered ({src_unrec}) != source_packets_eligible ({src_elig})"
            )
        _require_eq_int(ctx, row, "pkt_g2g_samples", src_pf_dir + src_rec_fec)
        exp_raw_pkt_loss = (100.0 * src_drop_raw / float(src_elig)) if src_elig > 0 else 0.0
        exp_pf_pkt_loss = (100.0 * src_unrec / float(src_elig)) if src_elig > 0 else 0.0
        _require_approx(ctx, row, "raw_packet_loss_pct", exp_raw_pkt_loss, 4)
        _require_approx(ctx, row, "post_fec_packet_loss_pct", exp_pf_pkt_loss, 4)

        # Frame completion, survivor-bias breakdown, unconditional CDF & unconditional quantiles (S3).
        f_nonempty = _require_int(ctx, row, "frames_nonempty", 0)
        f_elig = _require_int(ctx, row, "frames_eligible", 0)
        if f_elig > f_nonempty or f_nonempty > exp.frames_total:
            raise AssertionError(
                f"{ctx} Invalid frame counts: eligible={f_elig}, nonempty={f_nonempty}, total={exp.frames_total}"
            )
        f_raw_ok = _require_int(ctx, row, "frames_raw_complete", 0)
        f_pf_ok = _require_int(ctx, row, "frames_post_fec_complete", 0)
        f_inc = _require_int(ctx, row, "frames_incomplete", 0)
        f_on_time = _require_int(ctx, row, "frames_completed_on_time", 0)
        f_late = _require_int(ctx, row, "frames_completed_late", 0)
        f_perm_lost = _require_int(ctx, row, "frames_permanently_lost", 0)
        if f_raw_ok > f_elig:
            raise AssertionError(f"{ctx} frames_raw_complete={f_raw_ok} > frames_eligible={f_elig}")
        if f_pf_ok + f_inc != f_elig:
            raise AssertionError(
                f"{ctx} frames_post_fec_complete ({f_pf_ok}) + frames_incomplete ({f_inc}) != frames_eligible ({f_elig})"
            )
        if f_on_time + f_late != f_pf_ok:
            raise AssertionError(
                f"{ctx} frames_completed_on_time ({f_on_time}) + frames_completed_late ({f_late}) "
                f"!= frames_post_fec_complete ({f_pf_ok})"
            )
        if exp.max_playout_delay_ms <= 0.0 and f_late != 0:
            raise AssertionError(
                f"{ctx} frames_completed_late={f_late} must be 0 when max_playout_delay_ms<=0"
            )
        if f_perm_lost != f_inc:
            raise AssertionError(
                f"{ctx} frames_permanently_lost ({f_perm_lost}) != frames_incomplete ({f_inc})"
            )
        _require_eq_int(ctx, row, "frame_g2g_samples", f_pf_ok)
        for suf in ("p50_ms", "p99_ms", "p999_ms"):
            _require_opt_num(ctx, row, f"frame_g2g_{suf}", "frame_g2g_samples")
        exp_raw_fl = (100.0 * (f_elig - f_raw_ok) / float(f_elig)) if f_elig > 0 else 0.0
        exp_pf_fl = (100.0 * f_inc / float(f_elig)) if f_elig > 0 else 0.0
        exp_playout_pct = (100.0 * f_on_time / float(f_elig)) if f_elig > 0 else 0.0
        _require_approx(ctx, row, "raw_frame_loss_pct", exp_raw_fl, 4)
        _require_approx(ctx, row, "post_fec_frame_loss_pct", exp_pf_fl, 4)
        _require_approx(ctx, row, "frames_within_playout_pct", exp_playout_pct, 4)

        cdf_keys = (
            "unconditional_delivery_cdf_16_7ms_pct",
            "unconditional_delivery_cdf_33ms_pct",
            "unconditional_delivery_cdf_50ms_pct",
            "unconditional_delivery_cdf_100ms_pct",
            "unconditional_delivery_cdf_200ms_pct",
            "unconditional_delivery_cdf_500ms_pct",
            "unconditional_delivery_eventual_pct",
        )
        uncond_q_specs = (
            (0.50, "unconditional_frame_g2g_p50_ms", "frame_g2g_p50_ms"),
            (0.99, "unconditional_frame_g2g_p99_ms", "frame_g2g_p99_ms"),
            (0.999, "unconditional_frame_g2g_p999_ms", "frame_g2g_p999_ms"),
        )
        if f_elig == 0:
            for ck in cdf_keys:
                if ck not in row or row[ck] is not None:
                    raise AssertionError(f"{ctx} Expected None for {ck!r} when frames_eligible==0, got {row.get(ck)!r}")
            for _q, ukey, _ckey in uncond_q_specs:
                if ukey not in row or row[ukey] is not None:
                    raise AssertionError(f"{ctx} Expected None for {ukey!r} when frames_eligible==0, got {row.get(ukey)!r}")
        else:
            prev_cdf = -1.0
            for ck in cdf_keys:
                cv = _require_num(ctx, row, ck, min_val=0.0)
                if cv > 100.0 + 1e-6:
                    raise AssertionError(f"{ctx} {ck}={cv} exceeds 100%")
                if cv + 1e-9 < prev_cdf:
                    raise AssertionError(f"{ctx} Non-monotone unconditional delivery CDF at {ck}: {cv} < {prev_cdf}")
                prev_cdf = cv
            _require_approx(
                ctx, row, "unconditional_delivery_eventual_pct",
                100.0 * f_pf_ok / float(f_elig), 4,
            )
            prev_uncond_q: float | None = -1.0
            saw_uncond_inf = False
            for q, ukey, ckey in uncond_q_specs:
                if ukey not in row:
                    raise AssertionError(f"{ctx} Missing required field {ukey!r}")
                hi_idx = math.ceil(q * float(f_elig - 1))
                exp_finite = (f_pf_ok > 0) and (hi_idx < f_pf_ok)
                uv = row[ukey]
                if not exp_finite:
                    if uv is not None:
                        raise AssertionError(
                            f"{ctx} Expected None (+inf) for {ukey!r} (hi_idx={hi_idx} >= complete={f_pf_ok}), got {uv!r}"
                        )
                    saw_uncond_inf = True
                else:
                    if saw_uncond_inf:
                        raise AssertionError(
                            f"{ctx} Non-monotone unconditional quantile: finite {ukey}={uv!r} after earlier None (+inf)"
                        )
                    if not _is_finite_num(uv) or float(uv) < 0.0:
                        raise AssertionError(
                            f"{ctx} Expected finite nonnegative number for {ukey!r} (hi_idx={hi_idx} < complete={f_pf_ok}), got {uv!r}"
                        )
                    uf = float(uv)
                    if prev_uncond_q is not None and uf + 1e-4 < prev_uncond_q:
                        raise AssertionError(
                            f"{ctx} Non-monotone unconditional frame G2G quantiles at {ukey}: {uf} < {prev_uncond_q}"
                        )
                    prev_uncond_q = uf
                    cond_v = _require_num(ctx, row, ckey, min_val=0.0)
                    if uf + 1e-4 < cond_v:
                        raise AssertionError(
                            f"{ctx} Unconditional {ukey}={uf} is below conditional {ckey}={cond_v}"
                        )
                    if f_pf_ok == f_elig:
                        _require_approx(ctx, row, ukey, cond_v, 4)

        first_dep = _require_int(ctx, row, "first_departure_us", 0)
        last_dep = _require_int(ctx, row, "last_departure_us", first_dep)
        span_us = last_dep - first_dep
        if span_us > 0 and total_sent < 2:
            raise AssertionError(
                f"{ctx} Positive TX span ({span_us} us) requires >= 2 submitted datagrams, "
                f"got source_packets_sent={src_sent}, repair_packets_sent={rep_sent}"
            )
        exp_span_s = float(span_us) / 1e6
        _require_exact_float(ctx, row, "actual_tx_span_s", exp_span_s)
        if "achieved_wire_bitrate_mbps" not in row:
            raise AssertionError(f"{ctx} Missing required field 'achieved_wire_bitrate_mbps'")
        ach_mbps = row["achieved_wire_bitrate_mbps"]
        if span_us == 0:
            if ach_mbps is not None:
                raise AssertionError(
                    f"{ctx} Expected None for 'achieved_wire_bitrate_mbps' on zero TX span, got {ach_mbps!r}"
                )
        else:
            exp_mbps = (float(exp_total_wire) * 8.0) / (exp_span_s * 1e6)
            if not _is_finite_num(ach_mbps) or ach_mbps != exp_mbps:
                raise AssertionError(
                    f"{ctx} achieved_wire_bitrate_mbps={ach_mbps!r} exact mismatch with "
                    f"wire_bytes/span ({exp_mbps!r})"
                )

        b_drop = _require_int(ctx, row, "blackout_source_dropped", 0)
        b_rec = _require_int(ctx, row, "blackout_source_recovered", 0)
        if b_rec > b_drop:
            raise AssertionError(f"{ctx} blackout_source_recovered={b_rec} > blackout_source_dropped={b_drop}")
        _require_opt_num(ctx, row, "blackout_recovery_pct", "blackout_source_dropped")
        if b_drop > 0:
            _require_approx(ctx, row, "blackout_recovery_pct", 100.0 * b_rec / float(b_drop), 4)
        if (
            exp.loss_model == "blackout"
            and exp.blackout_len > 0
            and exp.blackout_period == 0
            and exp.join_delay_ms == 0.0
            and exp.join_after_packets == 0
            and exp.blackout_start + exp.blackout_len <= total_sent
        ):
            _require_eq_int(ctx, row, "dropped_impairment", exp.blackout_len)
            if b_drop <= 0 or b_drop != src_drop_raw:
                raise AssertionError(
                    f"{ctx} Deterministic blackout requires blackout_source_dropped == "
                    f"source_packets_dropped_raw > 0, got b_drop={b_drop}, src_drop_raw={src_drop_raw}"
                )
            if b_rec != src_rec_fec:
                raise AssertionError(
                    f"{ctx} Deterministic blackout requires blackout_source_recovered ({b_rec}) "
                    f"== source_packets_recovered_fec ({src_rec_fec})"
                )
        if sc.scenario_id == "video_blackout_e2048" and b_drop != 1280:
            raise AssertionError(
                f"{ctx} video_blackout_e2048 expects exactly 1280 blackout source erasures, got {b_drop}"
            )

        # Complete histogram sample-count & decode-feed cross-checks (D-11, P1-6).
        _require_eq_int(ctx, row, "emit_repair_samples", rep_sent)
        udp_rx_dg = _require_int(ctx, row, "udp_recv_datagrams", 0)
        auth_rep_rej = _require_int(ctx, row, "auth_replays_rejected", 0)
        dec_samples = _require_int(ctx, row, "decode_feed_samples", 0)
        if dec_samples + auth_rep_rej != udp_rx_dg:
            raise AssertionError(
                f"{ctx} decode_feed_samples ({dec_samples}) + auth_replays_rejected ({auth_rep_rej}) "
                f"!= udp_recv_datagrams ({udp_rx_dg})"
            )
        for prefix, cnt_key in (
            ("pkt_g2g", "pkt_g2g_samples"),
            ("fec_recovery", "fec_recovery_samples"),
            ("frame_g2g", "frame_g2g_samples"),
        ):
            for suf in ("p50_ms", "p99_ms", "p999_ms"):
                _require_opt_num(ctx, row, f"{prefix}_{suf}", cnt_key)
        for prefix, cnt_key in (
            ("emit_repair", "emit_repair_samples"),
            ("decode_feed", "decode_feed_samples"),
        ):
            for suf in ("p50_us", "p99_us", "p999_us"):
                _require_opt_num(ctx, row, f"{prefix}_{suf}", cnt_key)
    elif sc.use_case == "voip":
        assert exp.ccat_window_msec is not None and exp.packets_total is not None
        if exp.packet_bytes < 1:
            raise AssertionError(f"{ctx} Status 'ok' impossible with packet_bytes={exp.packet_bytes}")
        exp_variant = f"{exp.field}/{exp.framing}" if exp.codec == "serval" else "gf256/native"
        _require_eq_str(ctx, row, "variant", exp_variant)
        _require_eq_int(ctx, row, "ccat_window_msec", exp.ccat_window_msec)
        exp_anchor_mode = (
            "per_datagram_hmac_sha256_replay_window_24b"
            if exp.transport_mode == "authenticated24"
            else "none"
        )
        _require_eq_str(ctx, row, "relative_anchor_mode", exp_anchor_mode)
        _require_int(ctx, row, "backpressure_retries", 0)
        bp_pre_drains = _require_int(ctx, row, "backpressure_pre_drains", 0)
        if exp.codec != "ccat" and bp_pre_drains != 0:
            raise AssertionError(
                f"{ctx} backpressure_pre_drains={bp_pre_drains} must be 0 for non-CCat codec {exp.codec!r}"
            )

        src_sent = _require_int(ctx, row, "source_packets_sent", 1)
        _require_eq_int(ctx, row, "source_packets_sent", exp.packets_total)
        rep_sent = _require_int(ctx, row, "repair_packets_sent", 0)
        rep_need_more = _require_int(ctx, row, "emit_repair_need_more", 0)
        assert exp.repair_rate is not None and exp.tail_flush_repairs is not None and exp.field is not None
        exp_sched_repairs = _expected_scheduled_repairs(
            src_sent, exp.repair_rate, exp.tail_flush_repairs
        )
        if rep_sent + rep_need_more != exp_sched_repairs:
            raise AssertionError(
                f"{ctx} repair_packets_sent ({rep_sent}) + emit_repair_need_more ({rep_need_more}) "
                f"!= expected scheduled repairs ({exp_sched_repairs})"
            )
        if exp.codec == "serval" and rep_need_more != 0:
            raise AssertionError(
                f"{ctx} Serval emit_repair_need_more={rep_need_more} must be 0"
            )
        total_sent = src_sent + rep_sent
        exp_auth_bytes = 24 * total_sent if exp.transport_mode == "authenticated24" else 0
        _require_eq_int(ctx, row, "transport_auth_header_bytes_total", exp_auth_bytes)

        exp_raw_pay = src_sent * exp.packet_bytes
        _require_eq_int(ctx, row, "raw_payload_bytes_total", exp_raw_pay)
        exp_ip_udp = 28 * total_sent
        _require_eq_int(ctx, row, "ip_udp_header_bytes_total", exp_ip_udp)
        codec_hdr_b = _require_int(ctx, row, "codec_header_bytes_total", 0)
        exp_rep_pay_wire = rep_sent * _expected_mode2_repair_payload_wire_bytes(
            exp.codec, exp.field, exp.packet_bytes
        )
        _require_eq_int(ctx, row, "repair_payload_wire_bytes_total", exp_rep_pay_wire)
        exp_total_wire = exp_raw_pay + exp_rep_pay_wire + codec_hdr_b + exp_auth_bytes + exp_ip_udp
        _require_eq_int(ctx, row, "total_udp_wire_bytes", exp_total_wire)
        _require_eq_int(ctx, row, "udp_tx_wire_bytes", exp_total_wire)

        dup_dgrams = _require_int(ctx, row, "duplicated_datagrams", 0)
        dup_ign = _require_int(ctx, row, "dup_packets_ignored", 0)
        dup_src_ign = _require_int(ctx, row, "dup_source_packets_ignored", 0)
        dup_rep_ign = _require_int(ctx, row, "dup_repair_packets_ignored", 0)
        if dup_src_ign + dup_rep_ign != dup_ign:
            raise AssertionError(
                f"{ctx} dup_source_packets_ignored ({dup_src_ign}) + dup_repair_packets_ignored "
                f"({dup_rep_ign}) != dup_packets_ignored ({dup_ign})"
            )
        tdup_src = _require_int(ctx, row, "transport_dup_source_datagrams", 0)
        tdup_rep = _require_int(ctx, row, "transport_dup_repair_datagrams", 0)
        auth_rep_rej_v = _require_int(ctx, row, "auth_replays_rejected", 0)
        if tdup_src + tdup_rep > dup_dgrams:
            raise AssertionError(
                f"{ctx} transport_dup_source_datagrams ({tdup_src}) + transport_dup_repair_datagrams "
                f"({tdup_rep}) > duplicated_datagrams ({dup_dgrams})"
            )
        if auth_rep_rej_v == 0 and tdup_src + tdup_rep != dup_dgrams:
            raise AssertionError(
                f"{ctx} transport_dup_source_datagrams ({tdup_src}) + transport_dup_repair_datagrams "
                f"({tdup_rep}) != duplicated_datagrams ({dup_dgrams}) with auth_replays_rejected==0"
            )

        avg_src_hdr = _require_num(ctx, row, "avg_source_header_bytes", min_val=0.0)
        avg_rep_hdr = _require_num(ctx, row, "avg_repair_header_bytes", min_val=0.0)
        if src_sent > 0 and avg_src_hdr <= 0.0:
            raise AssertionError(f"{ctx} avg_source_header_bytes={avg_src_hdr} must be > 0 with src_sent={src_sent}")
        if rep_sent == 0:
            if avg_rep_hdr != 0.0:
                raise AssertionError(f"{ctx} avg_repair_header_bytes={avg_rep_hdr} must be 0.0 with rep_sent==0")
        elif avg_rep_hdr <= 0.0:
            raise AssertionError(f"{ctx} avg_repair_header_bytes={avg_rep_hdr} must be > 0 with rep_sent={rep_sent}")
        hdr_recon = src_sent * avg_src_hdr + rep_sent * avg_rep_hdr
        hdr_tol = 0.0055 * float(total_sent) + 1e-6
        if abs(hdr_recon - float(codec_hdr_b)) > hdr_tol:
            raise AssertionError(
                f"{ctx} avg header bytes do not reconcile with codec_header_bytes_total: "
                f"{src_sent}*{avg_src_hdr} + {rep_sent}*{avg_rep_hdr} = {hdr_recon:.4f} vs {codec_hdr_b} (±{hdr_tol:.4f})"
            )
        _require_approx(
            ctx, row, "codec_header_overhead_pct",
            100.0 * codec_hdr_b / float(exp_raw_pay), 4,
        )
        _require_approx(
            ctx, row, "total_wire_overhead_pct",
            100.0 * (exp_total_wire - exp_raw_pay) / float(exp_raw_pay), 4,
        )

        # Packet loss, delivery, and deadline-hit consistency.
        src_elig = _require_int(ctx, row, "source_packets_eligible", 0)
        if src_elig > src_sent:
            raise AssertionError(f"{ctx} source_packets_eligible={src_elig} > source_packets_sent={src_sent}")
        src_dir = _require_int(ctx, row, "source_packets_direct", 0)
        raw_on_time = _require_int(ctx, row, "raw_on_time_count", 0)
        pf_on_time = _require_int(ctx, row, "post_fec_on_time_count", 0)
        unrec = _require_int(ctx, row, "unrecovered_count", 0)
        if src_dir > src_elig or raw_on_time > src_dir or unrec > src_elig:
            raise AssertionError(
                f"{ctx} Invalid VoIP packet counters: elig={src_elig}, direct={src_dir}, "
                f"raw_on_time={raw_on_time}, unrecovered={unrec}"
            )
        pf_delivered = src_elig - unrec
        if pf_on_time > pf_delivered:
            raise AssertionError(
                f"{ctx} post_fec_on_time_count={pf_on_time} > post_fec_delivered={pf_delivered}"
            )
        src_pf_dir = _require_int(ctx, row, "source_packets_post_fec_direct", 0)
        rec_on_time = _require_int(ctx, row, "recovered_on_time_count", 0)
        drop_rec_on_time = _require_int(ctx, row, "dropped_recovered_on_time_count", 0)
        preempt_saves = _require_int(ctx, row, "preemptive_fec_deadline_saves", 0)
        rec_late = _require_int(ctx, row, "recovered_late_count", 0)
        if drop_rec_on_time + preempt_saves != rec_on_time:
            raise AssertionError(
                f"{ctx} dropped_recovered_on_time_count ({drop_rec_on_time}) + "
                f"preemptive_fec_deadline_saves ({preempt_saves}) != recovered_on_time_count ({rec_on_time})"
            )
        if rec_on_time > pf_on_time:
            raise AssertionError(
                f"{ctx} recovered_on_time_count={rec_on_time} > post_fec_on_time_count={pf_on_time}"
            )
        if pf_on_time > raw_on_time + rec_on_time:
            raise AssertionError(
                f"{ctx} post_fec_on_time_count={pf_on_time} > raw_on_time_count ({raw_on_time}) + "
                f"recovered_on_time_count ({rec_on_time})"
            )
        if raw_on_time + rec_on_time > src_elig:
            raise AssertionError(
                f"{ctx} raw_on_time_count ({raw_on_time}) + recovered_on_time_count ({rec_on_time}) "
                f"> source_packets_eligible ({src_elig})"
            )
        if src_pf_dir > src_dir:
            raise AssertionError(
                f"{ctx} source_packets_post_fec_direct ({src_pf_dir}) > source_packets_direct ({src_dir})"
            )
        if drop_rec_on_time > src_elig - src_dir:
            raise AssertionError(
                f"{ctx} dropped_recovered_on_time_count ({drop_rec_on_time}) > "
                f"raw dropped ({src_elig - src_dir})"
            )
        if pf_on_time + rec_late > pf_delivered:
            raise AssertionError(
                f"{ctx} post_fec_on_time_count ({pf_on_time}) + recovered_late_count ({rec_late}) "
                f"> post_fec_delivered ({pf_delivered})"
            )
        if src_pf_dir + drop_rec_on_time + rec_late > pf_delivered:
            raise AssertionError(
                f"{ctx} source_packets_post_fec_direct ({src_pf_dir}) + dropped_recovered_on_time_count "
                f"({drop_rec_on_time}) + recovered_late_count ({rec_late}) > post_fec_delivered ({pf_delivered})"
            )
        _require_eq_int(ctx, row, "g2g_samples", pf_delivered)
        exp_raw_loss = (100.0 * (src_elig - src_dir) / float(src_elig)) if src_elig > 0 else 0.0
        exp_pf_loss = (100.0 * unrec / float(src_elig)) if src_elig > 0 else 0.0
        exp_raw_hit = (100.0 * raw_on_time / float(src_elig)) if src_elig > 0 else 0.0
        exp_pf_hit = (100.0 * pf_on_time / float(src_elig)) if src_elig > 0 else 0.0
        exp_pf_deliv = (100.0 * pf_delivered / float(src_elig)) if src_elig > 0 else 0.0
        _require_approx(ctx, row, "raw_packet_loss_pct", exp_raw_loss, 4)
        _require_approx(ctx, row, "post_fec_packet_loss_pct", exp_pf_loss, 4)
        _require_approx(ctx, row, "raw_deadline_hit_pct", exp_raw_hit, 4)
        _require_approx(ctx, row, "deadline_hit_rate_pct", exp_pf_hit, 4)
        _require_approx(ctx, row, "post_fec_delivery_pct", exp_pf_deliv, 4)

        first_dep = _require_int(ctx, row, "first_departure_us", 0)
        last_dep = _require_int(ctx, row, "last_departure_us", first_dep)
        span_us = last_dep - first_dep
        if span_us > 0 and total_sent < 2:
            raise AssertionError(
                f"{ctx} Positive TX span ({span_us} us) requires >= 2 submitted datagrams, "
                f"got source_packets_sent={src_sent}, repair_packets_sent={rep_sent}"
            )
        exp_span_s = float(span_us) / 1e6
        _require_exact_float(ctx, row, "actual_tx_span_s", exp_span_s)
        for rkey in ("achieved_wire_kbps", "wire_kbps"):
            if rkey not in row:
                raise AssertionError(f"{ctx} Missing required field {rkey!r}")
            ach_kbps = row[rkey]
            if span_us == 0:
                if ach_kbps is not None:
                    raise AssertionError(
                        f"{ctx} Expected None for {rkey!r} on zero TX span, got {ach_kbps!r}"
                    )
            else:
                exp_kbps = (float(exp_total_wire) * 8.0) / (exp_span_s * 1000.0)
                if not _is_finite_num(ach_kbps) or ach_kbps != exp_kbps:
                    raise AssertionError(
                        f"{ctx} {rkey}={ach_kbps!r} exact mismatch with wire_bytes/span ({exp_kbps!r})"
                    )

        # Complete histogram sample-count & decode-feed cross-checks (D-11, P1-6).
        _require_eq_int(ctx, row, "emit_repair_samples", rep_sent)
        udp_rx_dg = _require_int(ctx, row, "udp_recv_datagrams", 0)
        auth_rep_rej = _require_int(ctx, row, "auth_replays_rejected", 0)
        dec_samples = _require_int(ctx, row, "decode_feed_samples", 0)
        if dec_samples + auth_rep_rej != udp_rx_dg:
            raise AssertionError(
                f"{ctx} decode_feed_samples ({dec_samples}) + auth_replays_rejected ({auth_rep_rej}) "
                f"!= udp_recv_datagrams ({udp_rx_dg})"
            )
        for prefix, cnt_key in (
            ("g2g", "g2g_samples"),
            ("fec_recovery", "fec_recovery_samples"),
        ):
            for suf in ("p50_ms", "p99_ms", "p999_ms"):
                _require_opt_num(ctx, row, f"{prefix}_{suf}", cnt_key)
        for prefix, cnt_key in (
            ("emit_repair", "emit_repair_samples"),
            ("decode_feed", "decode_feed_samples"),
        ):
            for suf in ("p50_us", "p99_us"):
                _require_opt_num(ctx, row, f"{prefix}_{suf}", cnt_key)
    else:
        raise AssertionError(f"{ctx} Unknown use_case={sc.use_case!r}")

    return "ok"


def fmt_num(val: Any, digits: int = 2, suffix: str = "") -> str:
    if val is None or isinstance(val, bool):
        return "—"
    if isinstance(val, (int, float)):
        return f"{val:.{digits}f}{suffix}"
    return str(val)


def sanitize_md_cell(text: str, max_len: int = 48) -> str:
    cleaned = " ".join(text.replace("\r", " ").replace("\n", " ").split())
    cleaned = cleaned.replace("|", "\\|").replace("`", "'")
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3].rstrip("\\") + "..."
    return cleaned


def fmt_status_cell(row: dict[str, Any]) -> str:
    st = sanitize_md_cell(str(row.get("status", "unknown")), max_len=32)
    if st == "ok":
        return "ok"
    err = sanitize_md_cell(str(row.get("error", "")), max_len=48)
    return f"`{st}`" + (f" ({err})" if err else "")


def render_scenario_markdown(
    sc: ScenarioSpec,
    rows: list[tuple[str | VariantSpec, dict[str, Any]]],
) -> str:
    out: list[str] = [f"### {sc.title}", "", sc.description, ""]

    def _unpack(item: tuple[str | VariantSpec, dict[str, Any]]) -> tuple[str, VariantSpec | None, dict[str, Any]]:
        ident, r = item
        if isinstance(ident, VariantSpec):
            return ident.label, ident, r
        matched = next((v for v in sc.variants if v.label == ident), None)
        return ident, matched, r

    if sc.use_case == "file":
        has_74a = any(r.get("verify_extra_packet") is True for _ident, r in rows)
        if has_74a:
            out.append(
                "| Codec / Variant | Status | Extra Pkts > K | Wire Overhead | Wall Goodput | Transfer-Only Goodput | Decode Solve p50 / p99 | 7.4a Verify / Flips Caught | Exact |"
            )
            out.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |")
        else:
            out.append(
                "| Codec / Variant | Status | Extra Pkts > K | Wire Overhead | Wall Goodput | Transfer-Only Goodput | Decode Solve p50 / p99 | Exact |"
            )
            out.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |")
        for item in rows:
            label, _var, r = _unpack(item)
            if r.get("status") != "ok":
                if has_74a:
                    out.append(f"| {label} | {fmt_status_cell(r)} | — | — | — | — | — | — | — |")
                else:
                    out.append(f"| {label} | {fmt_status_cell(r)} | — | — | — | — | — | — |")
                continue
            extra = r["mean_extra_packets_above_k"]
            ovh = r["wire_overhead_pct"]
            gp = r["wall_goodput_mbs"]
            xgp = r.get("transfer_only_goodput_mbs")
            p50 = r["decode_solve_p50_us"]
            p99 = r["decode_solve_p99_us"]
            exact = "YES" if r["byte_exact_verified"] is True else "NO"
            if has_74a:
                if r.get("verify_extra_packet") is True:
                    vb = r.get("verify_extra_blocks_checked", 0)
                    blks = r.get("blocks_completed", 0)
                    fc = r.get("verify_extra_bitflips_caught", 0)
                    fi = r.get("verify_extra_bitflips_injected", 0)
                    vp50 = r.get("verify_extra_cpu_p50_us")
                    v_str = (
                        f"{vb}/{blks} ({fmt_num(vp50, 1)} us; flips {fc}/{fi})"
                        if _is_int(fi) and fi > 0
                        else f"{vb}/{blks} ({fmt_num(vp50, 1)} us)"
                    )
                else:
                    v_str = "—"
                out.append(
                    f"| {label} | ok | {fmt_num(extra, 2)} | {fmt_num(ovh, 2, '%')} | "
                    f"{fmt_num(gp, 1, ' MB/s')} | {fmt_num(xgp, 1, ' MB/s')} | "
                    f"{fmt_num(p50, 1)} / {fmt_num(p99, 1)} us | {v_str} | {exact} |"
                )
            else:
                out.append(
                    f"| {label} | ok | {fmt_num(extra, 2)} | {fmt_num(ovh, 2, '%')} | "
                    f"{fmt_num(gp, 1, ' MB/s')} | {fmt_num(xgp, 1, ' MB/s')} | "
                    f"{fmt_num(p50, 1)} / {fmt_num(p99, 1)} us | {exact} |"
                )

    elif sc.use_case == "diode":
        has_ep_xing = any(_is_int(r.get("epoch_crossings")) and r["epoch_crossings"] > 0 for _ident, r in rows)
        if has_ep_xing:
            out.append(
                "| Codec / Variant | Status | Receivers Done | Packet IDs Tested | Join-to-Complete (ms) | Avg Extra Pkts | RX Wire Ovh | Emit p50 / p999 / max (us) | Epoch-Xing Max (us) | Solve p50 (us) | Exact |"
            )
            out.append("| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
        else:
            out.append(
                "| Codec / Variant | Status | Receivers Done | Packet IDs Tested | Join-to-Complete (ms) | Avg Extra Pkts | RX Wire Ovh | Emit p50 / p999 / max (us) | Solve p50 (us) | Exact |"
            )
            out.append("| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
        for item in rows:
            label, var, r = _unpack(item)
            if r.get("status") != "ok":
                if has_ep_xing:
                    out.append(f"| {label} | {fmt_status_cell(r)} | — | — | — | — | — | — | — | — | — |")
                else:
                    out.append(f"| {label} | {fmt_status_cell(r)} | — | — | — | — | — | — | — | — |")
                continue
            exp_n_rx = len(build_expected_config(sc, var).join_times_ms)
            rxs = r["receivers"]
            done_cnt = sum(1 for rx in rxs if rx.get("completed") is True and rx.get("verified") is True)
            rx_str = f"{done_cnt}/{exp_n_rx}"
            pid_range = f"{r['first_tx_packet_id']}..{r['final_tx_packet_id']}"
            j2c_vals = [rx["join_to_complete_ms"] for rx in rxs]
            j2c_str = " / ".join(f"{v:.1f}" for v in j2c_vals)
            avg_extra = r["mean_extra_packets_above_k"]
            ovh = (
                r["mean_rx_wire_needed_overhead_pct"]
                if "mean_rx_wire_needed_overhead_pct" in r
                else r["mean_rx_wire_overhead_pct"]
            )
            emit_str = (
                f"{fmt_num(r.get('emit_p50_us'), 2)} / "
                f"{fmt_num(r.get('emit_p999_us'), 1)} / "
                f"{fmt_num(r.get('emit_max_us'), 1)}"
            )
            solve_p50 = r["decode_solve_p50_us"]
            exact = "YES" if r["byte_exact_verified"] is True else "NO"
            if has_ep_xing:
                ep_str = fmt_num(r.get("epoch_crossing_emit_max_us"), 1)
                out.append(
                    f"| {label} | ok | {rx_str} | {pid_range} | {j2c_str} | {fmt_num(avg_extra, 2)} | "
                    f"{fmt_num(ovh, 2, '%')} | {emit_str} | {ep_str} | {fmt_num(solve_p50, 1)} | {exact} |"
                )
            else:
                out.append(
                    f"| {label} | ok | {rx_str} | {pid_range} | {j2c_str} | {fmt_num(avg_extra, 2)} | "
                    f"{fmt_num(ovh, 2, '%')} | {emit_str} | {fmt_num(solve_p50, 1)} | {exact} |"
                )

    elif sc.use_case == "video":
        out.append(
            "| Codec / Variant | Status | Raw -> Post-FEC Frame Loss | Blackout Recov | Cond. G2G p99 (ok/elig) | Uncond. G2G p99 | Uncond. CDF <=50/200/500ms | Emit Repair p99 | Header (src/rep) | Total Wire Ovh | Exact |"
        )
        out.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
        for item in rows:
            label, _var, r = _unpack(item)
            if r.get("status") != "ok":
                out.append(f"| {label} | {fmt_status_cell(r)} | — | — | — | — | — | — | — | — | — |")
                continue
            fl = f"{fmt_num(r['raw_frame_loss_pct'], 2)}% -> {fmt_num(r['post_fec_frame_loss_pct'], 2)}%"
            b_drop = r["blackout_source_dropped"]
            b_str = f"{fmt_num(r['blackout_recovery_pct'], 1)}%" if b_drop > 0 else "—"
            f_ok = r["frames_post_fec_complete"]
            f_elig = r["frames_eligible"]
            cond_p99 = f"{fmt_num(r['frame_g2g_p99_ms'], 2, ' ms')} ({f_ok}/{f_elig})"
            up99 = r.get("unconditional_frame_g2g_p99_ms")
            if f_elig == 0:
                uncond_p99_str = "—"
                cdf_str = "—"
            else:
                uncond_p99_str = "inf" if up99 is None else fmt_num(up99, 2, " ms")
                cdf_str = (
                    f"{fmt_num(r['unconditional_delivery_cdf_50ms_pct'], 1)} / "
                    f"{fmt_num(r['unconditional_delivery_cdf_200ms_pct'], 1)} / "
                    f"{fmt_num(r['unconditional_delivery_cdf_500ms_pct'], 1)}%"
                )
            hdr = f"{fmt_num(r['avg_source_header_bytes'], 1)} / {fmt_num(r['avg_repair_header_bytes'], 1)} B"
            exact = "YES" if r["byte_exact_verified"] is True else "NO"
            out.append(
                f"| {label} | ok | {fl} | {b_str} | {cond_p99} | {uncond_p99_str} | {cdf_str} | "
                f"{fmt_num(r['emit_repair_p99_us'], 2, ' us')} | {hdr} | "
                f"{fmt_num(r['total_udp_wire_overhead_pct'], 2, '%')} | {exact} |"
            )

    elif sc.use_case == "voip":
        out.append(
            "| Codec / Variant | Status | Raw -> Post-FEC Loss | Raw -> Post-FEC Deadline Hit | FEC Recov p99 | Header (src/rep) | Codec Hdr Ovh | Total Wire Ovh | Wire kbps | Exact |"
        )
        out.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
        for item in rows:
            label, _var, r = _unpack(item)
            if r.get("status") != "ok":
                out.append(f"| {label} | {fmt_status_cell(r)} | — | — | — | — | — | — | — | — |")
                continue
            pl = f"{fmt_num(r['raw_packet_loss_pct'], 2)}% -> {fmt_num(r['post_fec_packet_loss_pct'], 2)}%"
            dh = f"{fmt_num(r['raw_deadline_hit_pct'], 2)}% -> {fmt_num(r['deadline_hit_rate_pct'], 2)}%"
            hdr = f"{fmt_num(r['avg_source_header_bytes'], 1)} / {fmt_num(r['avg_repair_header_bytes'], 1)} B"
            exact = "YES" if r["byte_exact_verified"] is True else "NO"
            out.append(
                f"| {label} | ok | {pl} | {dh} | {fmt_num(r['fec_recovery_p99_ms'], 2, ' ms')} | {hdr} | "
                f"{fmt_num(r['codec_header_overhead_pct'], 2, '%')} | "
                f"{fmt_num(r['total_wire_overhead_pct'], 2, '%')} | "
                f"{fmt_num(r['achieved_wire_kbps'], 1)} | {exact} |"
            )

    out.append("")
    return "\n".join(out)


def schedule_variant_order(
    variants: list[VariantSpec],
    order_mode: str,
    repeat_idx: int,
    seed: int,
    scenario_id: str,
) -> list[int]:
    """Return variant indices in execution order for a given repeat (S1 order bias control)."""
    idxs = list(range(len(variants)))
    if order_mode == "fixed":
        return idxs
    if order_mode == "reversed":
        return list(reversed(idxs))
    if order_mode == "counterbalanced":
        return idxs if (repeat_idx % 2 == 0) else list(reversed(idxs))
    if order_mode == "shuffled":
        rng = random.Random(f"{seed}:{scenario_id}:{repeat_idx}")
        rng.shuffle(idxs)
        return idxs
    raise ValueError(f"Unknown order_mode: {order_mode!r}")


DETERMINISTIC_REPEAT_KEYS = frozenset({
    "status",
    "codec",
    "variant",
    "framing",
    "field",
    "transport_mode",
    "incremental_epoch_rebase",
    "verify_extra_packet",
    "inject_bitflip",
    "verify_extra_blocks_checked",
    "verify_extra_bitflips_injected",
    "verify_extra_bitflips_caught",
    "byte_exact_verified",
    "kernel_udp_drops",
    "blocks_completed",
    "total_source_bytes",
    "tx_packets",
    "tx_wire_bytes",
    "total_extra_packets_above_k",
    "stale_datagrams_ignored",
    "object_bytes",
    "completed_receivers",
    "total_tx_packets",
    "total_tx_wire_bytes",
    "total_tx_wire_bytes_incl_descriptor",
    "session_descriptor_bytes",
    "epoch_crossings",
    "epoch_straddle_receivers",
    "active_tier",
    "first_tx_packet_id",
    "final_tx_packet_id",
    "source_packets_sent",
    "repair_packets_sent",
    "emit_repair_need_more",
    "repair_payload_wire_bytes_total",
    "raw_media_bytes",
    "raw_payload_bytes_total",
    "total_udp_wire_bytes",
    "codec_header_bytes_total",
    "transport_auth_header_bytes_total",
    "frames_eligible",
    "frames_post_fec_complete",
    "frames_incomplete",
    "source_packets_eligible",
    "source_packets_direct",
    "source_packets_recovered_fec",
    "source_packets_unrecovered",
    "unrecovered_count",
    "blackout_source_dropped",
    "blackout_source_recovered",
    "udp_recv_datagrams",
    "duplicated_datagrams",
    "dup_packets_ignored",
    "dup_source_packets_ignored",
    "dup_repair_packets_ignored",
    "transport_dup_source_datagrams",
    "transport_dup_repair_datagrams",
    "auth_replays_rejected",
    "backpressure_pre_drains",
    "backpressure_retries",
    "decode_feed_samples",
})

DETERMINISTIC_RECEIVER_KEYS = frozenset({
    "name",
    "join_ms",
    "join_after_packets",
    "completed",
    "verified",
    "rx_packets_received",
    "rx_packets_needed",
    "unique_packets_used",
    "extra_packets_above_k",
    "rx_wire_bytes",
    "rx_wire_bytes_needed",
    "rx_wire_bytes_incl_descriptor",
    "rx_wire_bytes_needed_incl_descriptor",
    "stale_datagrams_ignored",
    "first_packet_id",
    "last_packet_id",
    "straddled_epoch",
    "active_regime",
    "active_tier",
})

_MISSING = object()


def _repeat_values_equal(ref: Any, got: Any) -> bool:
    if (ref is _MISSING) != (got is _MISSING):
        return False
    if ref is _MISSING:
        return True
    if isinstance(ref, bool) != isinstance(got, bool):
        return False
    return bool(ref == got)


def _fmt_repeat_val(val: Any) -> str:
    return "<missing>" if val is _MISSING else repr(val)


def _aggregate_repeat_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate repeated runs of the same (scenario, variant) via per-metric median for table display.

    Verifies that strictly deterministic seed-invariant counters (top-level and per-receiver) match
    identically across all repeats before taking medians over timing/deadline-sensitive metrics
    (P2-6, a63-5 B-03, #1821 P1-2/P2-1).
    """
    if not rows:
        raise AssertionError("Cannot aggregate empty repeat list")
    if len(rows) == 1:
        return rows[0]
    runner_errs = [r for r in rows if r.get("status") == "runner_error"]
    if runner_errs:
        return runner_errs[0]
    ref_status = rows[0].get("status", _MISSING)
    for ridx, rr in enumerate(rows[1:], start=1):
        got_status = rr.get("status", _MISSING)
        if not _repeat_values_equal(ref_status, got_status):
            raise AssertionError(
                f"Deterministic repeat invariant mismatch on 'status': "
                f"repeat 0 had {_fmt_repeat_val(ref_status)}, repeat {ridx} had {_fmt_repeat_val(got_status)}"
            )
    if ref_status != "ok":
        return rows[0]
    for key in DETERMINISTIC_REPEAT_KEYS:
        if any(key in r for r in rows):
            ref = rows[0].get(key, _MISSING)
            for ridx, rr in enumerate(rows[1:], start=1):
                got = rr.get(key, _MISSING)
                if not _repeat_values_equal(ref, got):
                    raise AssertionError(
                        f"Deterministic repeat invariant mismatch on {key!r}: "
                        f"repeat 0 had {_fmt_repeat_val(ref)}, repeat {ridx} had {_fmt_repeat_val(got)}"
                    )
    all_keys = list(dict.fromkeys(k for r in rows for k in r.keys()))
    agg: dict[str, Any] = dict(rows[0])
    for key in all_keys:
        if key == "receivers":
            first_val = rows[0].get("receivers", _MISSING)
            if not isinstance(first_val, list):
                raise AssertionError(
                    f"Deterministic repeat invariant mismatch on 'receivers': "
                    f"repeat 0 had {_fmt_repeat_val(first_val)}"
                )
            for ridx, rr in enumerate(rows[1:], start=1):
                r_rxs = rr.get("receivers", _MISSING)
                if not isinstance(r_rxs, list) or len(r_rxs) != len(first_val):
                    raise AssertionError(
                        f"Deterministic repeat invariant mismatch on 'receivers' length: "
                        f"repeat 0 had {len(first_val)}, repeat {ridx} had "
                        f"{len(r_rxs) if isinstance(r_rxs, list) else _fmt_repeat_val(r_rxs)}"
                    )
            agg_rxs: list[dict[str, Any]] = []
            for ridx in range(len(first_val)):
                rx_dicts = [r["receivers"][ridx] for r in rows]
                for rep_i, rxd in enumerate(rx_dicts):
                    if not isinstance(rxd, dict):
                        raise AssertionError(
                            f"Deterministic repeat invariant mismatch on receivers[{ridx}]: "
                            f"repeat {rep_i} had non-object {type(rxd).__name__}"
                        )
                for rkey in DETERMINISTIC_RECEIVER_KEYS:
                    if any(rkey in rxd for rxd in rx_dicts):
                        rref = rx_dicts[0].get(rkey, _MISSING)
                        for rep_i, rxd in enumerate(rx_dicts[1:], start=1):
                            rgot = rxd.get(rkey, _MISSING)
                            if not _repeat_values_equal(rref, rgot):
                                raise AssertionError(
                                    f"Deterministic repeat invariant mismatch on receivers[{ridx}][{rkey!r}]: "
                                    f"repeat 0 had {_fmt_repeat_val(rref)}, repeat {rep_i} had {_fmt_repeat_val(rgot)}"
                                )
                rx_base = dict(rx_dicts[0])
                rx_keys = list(dict.fromkeys(rk for rxd in rx_dicts for rk in rxd.keys()))
                for rkey in rx_keys:
                    if rkey in DETERMINISTIC_RECEIVER_KEYS:
                        continue
                    if any(isinstance(rxd.get(rkey), float) for rxd in rx_dicts):
                        rvals = [float(rxd[rkey]) for rxd in rx_dicts if _is_finite_num(rxd.get(rkey))]
                        if len(rvals) != len(rx_dicts):
                            raise AssertionError(
                                f"Repeat invariant mismatch on receivers[{ridx}][{rkey!r}]: "
                                f"mixed finite and null/missing values across repeats"
                            )
                        rx_base[rkey] = float(statistics.median(rvals))
                agg_rxs.append(rx_base)
            agg[key] = agg_rxs
            continue
        first_val = rows[0].get(key, _MISSING)
        if isinstance(first_val, bool):
            agg[key] = all(bool(r.get(key)) for r in rows)
            continue
        if key.startswith("unconditional_frame_g2g_"):
            vals = [math.inf if r.get(key) is None else float(r[key]) for r in rows]
            med = float(statistics.median(vals))
            agg[key] = None if math.isinf(med) else med
            continue
        if any(isinstance(r.get(key), float) for r in rows):
            fvals = [float(r[key]) for r in rows if _is_finite_num(r.get(key))]
            if len(fvals) != len(rows):
                raise AssertionError(
                    f"Repeat invariant mismatch on {key!r}: "
                    f"mixed finite and null/missing values across repeats"
                )
            agg[key] = float(statistics.median(fvals))
    return agg


def auto_build_simulations(repo_root: Path, build_dir: Path) -> None:
    sims_src = repo_root / "simulations"
    gen = "Ninja" if shutil.which("ninja") else "Unix Makefiles"
    subprocess.run(
        [
            "cmake",
            "-S", str(sims_src),
            "-B", str(build_dir),
            "-G", gen,
            "-DCMAKE_BUILD_TYPE=Release",
        ],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "-j", str(os.cpu_count() or 4)],
        check=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Serval vs. competitor real-UDP simulation scenarios."
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=None,
        help="Path to built simulations/ binary directory (or pass --auto-build)",
    )
    parser.add_argument(
        "--auto-build",
        action="store_true",
        help="Configure and build simulations/ into --build-dir (or a temporary directory cleaned on exit)",
    )
    parser.add_argument(
        "--suite",
        choices=["all", "mode1", "mode2", "file", "diode", "video", "voip", "quick"],
        default="all",
        help="Scenario subset to run (default: all)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260401,
        help=f"Deterministic base PRNG seed in [0, {MAX_U64 - MAX_SEED_OFFSET}]",
    )
    parser.add_argument(
        "--order",
        choices=["fixed", "reversed", "counterbalanced", "shuffled"],
        default="fixed",
        help="Variant execution order within each scenario (default: fixed; counterbalanced alternates forward/reverse across repeats)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="Number of repeats per scenario (default: 2 for --order counterbalanced, 1 otherwise)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional directory to write scenarios_results.json, scenarios_results.csv, and scenarios_report.md",
    )
    parser.add_argument(
        "--require-competitors",
        action="store_true",
        help="Fail if any optional competitor codec returns unsupported_codec (not built)",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately on first error (including missing binaries or unexpected status)",
    )
    args = parser.parse_args(argv)

    repeats = args.repeats if args.repeats is not None else (2 if args.order == "counterbalanced" else 1)
    if repeats < 1:
        print(f"[ERROR] --repeats must be >= 1, got {repeats}", file=sys.stderr)
        return 2
    if args.order == "counterbalanced" and (repeats < 2 or (repeats % 2) != 0):
        print(
            f"[ERROR] --order counterbalanced requires an even --repeats >= 2 (got {repeats})",
            file=sys.stderr,
        )
        return 2

    if args.seed < 0 or args.seed > MAX_U64 - MAX_SEED_OFFSET:
        print(
            f"[ERROR] --seed {args.seed} out of valid range [0, {MAX_U64 - MAX_SEED_OFFSET}]",
            file=sys.stderr,
        )
        return 2

    repo_root = Path(__file__).resolve().parent.parent
    tmp_ctx = None
    build_dir = args.build_dir
    if args.auto_build:
        if build_dir is None:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="serval_sims_build_")
            build_dir = Path(tmp_ctx.name)
        print(f"[run_scenarios] Building simulations/ into {build_dir} ...", file=sys.stderr)
        auto_build_simulations(repo_root, build_dir)
    elif build_dir is None:
        default_dir = Path("/tmp/build_sims_run")
        if default_dir.is_dir():
            build_dir = default_dir
        else:
            print(
                "[ERROR] Provide --build-dir <dir> or pass --auto-build to compile simulations/",
                file=sys.stderr,
            )
            return 2

    build_dir = build_dir.resolve()

    try:
        scenarios = build_scenario_matrix(args.seed)
        if args.suite == "quick":
            scenarios = [s for s in scenarios if s.quick]
        elif args.suite == "mode1":
            scenarios = [s for s in scenarios if s.use_case in ("file", "diode")]
        elif args.suite == "mode2":
            scenarios = [s for s in scenarios if s.use_case in ("video", "voip")]
        elif args.suite in ("file", "diode", "video", "voip"):
            scenarios = [s for s in scenarios if s.use_case == args.suite]

        all_records: list[dict[str, Any]] = []
        md_sections: list[str] = [
            "# Serval Real-UDP Simulation Scenario Report",
            "",
            f"- **Host:** `{platform.machine()}` / `{platform.system()} {platform.release()}`",
            f"- **Suite:** `{args.suite}` (`{len(scenarios)}` scenarios, base seed `{args.seed}`, order `{args.order}`, repeats `{repeats}`)",
            "- **Transport:** Real Linux `AF_INET` / `SOCK_DGRAM` loopback UDP (`127.0.0.1` ephemeral ports, `kernel_udp_drops == 0` verified)",
            "- **Note on `M2-R` / `relative_f2 (F2) + 24 B auth*`:** `relative` (`M2-R`, 5/7 B) and `relative_f2` (`StreamRelativeFrame` F2, 2 B source / 5–7 B repair, span < 32,768) wrap each UDP datagram in an explicit 24 B authenticated transport envelope (`8 B dseq + 8 B anchor + 8 B HMAC-SHA256` with an OS CSPRNG key and sliding replay window, charged to `total_udp_wire_bytes`); `compact` (`M2-Var`) and `short` (`M2-Short`) are 100% stateless over bare UDP.",
            "",
        ]

        total_runs = 0
        ok_runs = 0
        expected_skips = 0
        unbuilt_skips = 0
        error_runs = 0
        aggregation_errors = 0

        for sc in scenarios:
            per_variant_runs: list[list[dict[str, Any]]] = [[] for _ in sc.variants]
            for rep_idx in range(repeats):
                order_indices = schedule_variant_order(
                    sc.variants, args.order, rep_idx, args.seed, sc.scenario_id
                )
                for pos, vidx in enumerate(order_indices):
                    var = sc.variants[vidx]
                    total_runs += 1
                    rep_tag = f" [rep {rep_idx + 1}/{repeats}]" if repeats > 1 else ""
                    print(
                        f"[run_scenarios] {sc.scenario_id} :: {var.label}{rep_tag} ...",
                        file=sys.stderr,
                        flush=True,
                    )
                    try:
                        exe = resolve_executable(build_dir, sc.binary)
                        norm_args = normalize_cli_args(sc.use_case, sc.base_args + var.args)
                        res = run_one(exe, norm_args)
                        outcome = verify_row_invariants(
                            sc, var, res, require_competitors=args.require_competitors
                        )
                        if outcome == "ok":
                            ok_runs += 1
                        elif outcome == "expected_skip":
                            expected_skips += 1
                        elif outcome == "unbuilt_skip":
                            unbuilt_skips += 1
                        else:
                            raise AssertionError(f"Unexpected outcome: {outcome!r}")
                    except Exception as exc:
                        error_runs += 1
                        if args.fail_fast:
                            raise
                        res = {"status": "runner_error", "error": str(exc)}

                    per_variant_runs[vidx].append(res)
                    flat: dict[str, Any] = {
                        "scenario_id": sc.scenario_id,
                        "use_case": sc.use_case,
                        "binary": sc.binary,
                        "variant_label": var.label,
                        "expected_codec": var.expected_codec,
                        "run_order_mode": args.order,
                        "run_repeat_index": rep_idx,
                        "run_order_position": pos,
                    }
                    for k, v in res.items():
                        if k in RESERVED_RUNNER_KEYS:
                            continue
                        if isinstance(v, (list, dict)):
                            flat[k] = json.dumps(v, separators=(",", ":"), allow_nan=False)
                        else:
                            flat[k] = v
                    all_records.append(flat)

            sc_rows: list[tuple[str | VariantSpec, dict[str, Any]]] = []
            for vidx, var in enumerate(sc.variants):
                try:
                    agg_row = _aggregate_repeat_rows(per_variant_runs[vidx])
                except Exception as exc:
                    aggregation_errors += 1
                    if args.fail_fast:
                        raise
                    agg_row = {"status": "runner_error", "error": str(exc)}
                    all_records.append(
                        {
                            "scenario_id": sc.scenario_id,
                            "use_case": sc.use_case,
                            "binary": sc.binary,
                            "variant_label": var.label,
                            "expected_codec": var.expected_codec,
                            "run_order_mode": args.order,
                            "run_repeat_index": -1,
                            "run_order_position": -1,
                            "status": "runner_error",
                            "error": str(exc),
                        }
                    )
                sc_rows.append((var, agg_row))
            try:
                md_sections.append(render_scenario_markdown(sc, sc_rows))
            except Exception as exc:
                aggregation_errors += 1
                if args.fail_fast:
                    raise
                all_records.append(
                    {
                        "scenario_id": sc.scenario_id,
                        "use_case": sc.use_case,
                        "binary": sc.binary,
                        "variant_label": "__scenario_render__",
                        "expected_codec": "",
                        "run_order_mode": args.order,
                        "run_repeat_index": -1,
                        "run_order_position": -1,
                        "status": "runner_error",
                        "error": str(exc),
                    }
                )
                md_sections.append(f"### {sc.title}\n\n_Scenario rendering error: `{exc}`_\n")

        agg_err_note = (
            f", `{aggregation_errors}` aggregation/render errors" if aggregation_errors > 0 else ""
        )
        md_sections.append(
            f"**Summary:** `{ok_runs}` passed (0 kernel drops, 100% byte-exact), "
            f"`{expected_skips}` expected protocol-limit skips, "
            f"`{unbuilt_skips}` unbuilt optional competitor skips, "
            f"`{error_runs}` errors out of `{total_runs}` runs{agg_err_note}."
        )
        report_md = "\n".join(md_sections) + "\n"
        print(report_md)

        if args.out_dir is not None:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir / "scenarios_report.md").write_text(report_md, encoding="utf-8")
            (args.out_dir / "scenarios_results.json").write_text(
                json.dumps(
                    {
                        "suite": args.suite,
                        "seed": args.seed,
                        "order": args.order,
                        "repeats": repeats,
                        "total_runs": total_runs,
                        "ok_runs": ok_runs,
                        "expected_skips": expected_skips,
                        "unbuilt_skips": unbuilt_skips,
                        "error_runs": error_runs,
                        "aggregation_errors": aggregation_errors,
                        "results": all_records,
                    },
                    indent=2,
                    allow_nan=False,
                )
                + "\n",
                encoding="utf-8",
            )
            fieldnames: list[str] = []
            seen: set[str] = set()
            for rec in all_records:
                for k in rec.keys():
                    if k not in seen:
                        seen.add(k)
                        fieldnames.append(k)
            with (args.out_dir / "scenarios_results.csv").open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(all_records)
            print(
                f"[run_scenarios] Saved JSON/CSV/Markdown report to {args.out_dir}",
                file=sys.stderr,
            )

        return 0 if (error_runs == 0 and aggregation_errors == 0 and ok_runs > 0) else 1
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    sys.exit(main())
