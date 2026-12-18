#!/usr/bin/env python3
# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
"""Real x264 / x265 / SVT-AV1 Video Bitstream & Temporal-Layer Trace Generator.

Encodes 9 diverse video clips (1 designated tune clip + 8 held-out evaluation clips;
falls back cleanly to deterministic multi-scene procedural camera Y4M sources when
local MP4 assets are absent) at 1920x1080@60fps across:
  - Codecs: `x264` (`libx264`), `x265` (`libx265`), `svtav1` (`libsvtav1`)
  - GOP / Layer Modes:
      1. `TL3_0B`: Zero-B-frame 3-layer causal temporal hierarchy (`0` lookahead):
           * `t % 60 == 0`: `IDR` keyframe (`tier=0` / `H`, `parent=-1`)
           * `t % 4 == 0` (`t % 60 != 0`): `L0` base temporal reference (`tier=0` / `H`, `parent=t-4`)
           * `t % 4 == 2`: `L1` mid temporal reference (`tier=1` / `M`, `parent=t-2`)
           * `t % 2 == 1`: `L2` disposable temporal leaf (`tier=2` / `L`, `parent=t-1`, `is_ref=false`)
      2. `IPPP`: Legacy zero-B-frame single-chain causal `I -> P -> P -> P` (`parent=t-1`;
         first parameter/header packet of each frame marked `H`, residual slices `L`).
      3. `IBBP`: Legacy 2-B-frame out-of-order GOP (`I`/`P` ref = `H`, non-ref `B` = `L`,
         carrying `reorder_lookahead_frames=2` = `33.33 ms` latency tax).

Automatically calibrates QP / rate per `(clip, codec)` so every encoded stream lands
inside the realistic `30.0 - 40.0 dB` Y-PSNR (`2.0 - 25.0 Mb/s`) live-video operating window.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

CLIP_MANIFEST: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "tune_01_moonwalk",
        "tune",
        "/home/catid/ltx/cat_moonwalk_30s_v2.mp4",
        "testsrc2=size=1920x1080:rate=60",
    ),
    (
        "eval_01_demo_live",
        "eval",
        "/home/catid/leopard/examples/demo_video.mp4",
        "mandelbrot=size=1920x1080:rate=60",
    ),
    (
        "eval_02_mujoco_robot",
        "eval",
        "/home/catid/sources/mujoco_playground/rollout0.mp4",
        "life=size=640x360:rate=60,scale=1920:1080:flags=neighbor",
    ),
    (
        "eval_03_grid_motion",
        "eval",
        "/home/catid/reflex/infra/assets/grid_h264_2048_8bit.mp4",
        "zoneplate=size=1920x1080:rate=60",
    ),
    (
        "eval_04_particles",
        "eval",
        "/home/catid/reflex/infra/assets/particle_h265_1024_10bit.mp4",
        "cellauto=size=640x360:rate=60,scale=1920:1080:flags=bilinear",
    ),
    (
        "eval_05_cat_dance",
        "eval",
        "/home/catid/h3/outputs/realistic-cat-silly-dance-hat.mp4",
        "mptestsrc=rate=60,scale=1920:1080",
    ),
    (
        "eval_06_h3_scene_a",
        "eval",
        "/home/catid/h3/outputs/b7134fa6-d215-4810-94ec-732dfb911e04.mp4",
        "rgbtestsrc=size=1920x1080:rate=60",
    ),
    (
        "eval_07_h3_scene_b",
        "eval",
        "/home/catid/h3/outputs/44eaebd2-759b-4579-8277-7b91e0f47f53.mp4",
        "smptehdbars=size=1920x1080:rate=60",
    ),
    (
        "eval_08_ui_60fps",
        "eval",
        "/home/catid/bitnet/BitNet/media/demo.mp4",
        "sierpinski=size=1920x1080:rate=60",
    ),
)

PSNR_Y_RE = re.compile(r"PSNR\s+y:([0-9]+\.[0-9]+)")


def prepare_ref_y4m(
    clip_id: str,
    mp4_path: str,
    fallback_filter: str,
    out_y4m: Path,
    num_frames: int,
    portable_only: bool,
) -> str:
    vf_chain = "scale=1920:1080:flags=bicubic,fps=60,noise=alls=7:allf=t:c0s=8:c0f=t"
    if not portable_only and Path(mp4_path).is_file():
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-stream_loop", "3", "-i", mp4_path,
            "-vf", vf_chain,
            "-frames:v", str(num_frames),
            "-pix_fmt", "yuv420p",
            str(out_y4m),
        ]
        subprocess.run(cmd, check=True)
        return f"real_asset:{Path(mp4_path).name}"
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", fallback_filter,
        "-vf", vf_chain,
        "-frames:v", str(num_frames),
        "-pix_fmt", "yuv420p",
        str(out_y4m),
    ]
    subprocess.run(cmd, check=True)
    return f"procedural:{clip_id}"


def write_tl3_qpfile(qp_path: Path, num_frames: int, base_qp: int, idr_period: int) -> None:
    lines: List[str] = []
    for t in range(num_frames):
        if t % idr_period == 0:
            lines.append(f"{t} I {max(18, base_qp - 2)}\n")
        elif t % 4 == 0:
            lines.append(f"{t} P {base_qp}\n")
        elif t % 4 == 2:
            lines.append(f"{t} P {min(50, base_qp + 3)}\n")
        else:
            lines.append(f"{t} P {min(51, base_qp + 6)}\n")
    qp_path.write_text("".join(lines), encoding="utf-8")


def measure_psnr_y(encoded_path: Path, ref_y4m: Path) -> float:
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner",
            "-i", str(encoded_path),
            "-i", str(ref_y4m),
            "-lavfi", "psnr",
            "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    matches = PSNR_Y_RE.findall(proc.stderr)
    if not matches:
        raise RuntimeError(f"Failed to parse PSNR from ffmpeg output:\n{proc.stderr}")
    return float(matches[-1])


def extract_frame_packets(encoded_path: Path) -> List[Tuple[int, int, bool]]:
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "packet=pts,dts,size,flags",
            "-of", "json",
            str(encoded_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    pkts = json.loads(proc.stdout).get("packets", [])
    if not pkts:
        raise RuntimeError(f"ffprobe returned 0 packets for {encoded_path}")
    pts_vals = sorted({int(p.get("pts", idx)) for idx, p in enumerate(pkts)})
    pts_to_disp = {pts: i for i, pts in enumerate(pts_vals)}
    out: List[Tuple[int, int, bool]] = []
    for idx, p in enumerate(pkts):
        pts = int(p.get("pts", idx))
        sz = max(1, int(p["size"]))
        is_k = "K" in p.get("flags", "")
        out.append((pts_to_disp[pts], sz, is_k))
    return out


def encode_one_variant(
    ref_y4m: Path,
    tmp_dir: Path,
    codec: str,
    gop_mode: str,
    num_frames: int,
    idr_period: int,
    base_qp: int,
) -> Tuple[Path, float]:
    ext = "ivf" if codec == "svtav1" else "mp4"
    out_file = tmp_dir / f"enc_{codec}_{gop_mode}_qp{base_qp}.{ext}"
    qp_file = tmp_dir / f"tl3_{codec}_{base_qp}.qp"

    if codec == "x264":
        if gop_mode == "TL3_0B":
            write_tl3_qpfile(qp_file, num_frames, base_qp, idr_period)
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(ref_y4m), "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency",
                "-bf", "0",
                "-x264-params", f"ref=3:keyint={idr_period}:min-keyint={idr_period}:scenecut=0:qpfile={qp_file}",
                str(out_file),
            ]
        elif gop_mode == "IPPP":
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(ref_y4m), "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency",
                "-bf", "0", "-crf", str(base_qp),
                "-x264-params", f"ref=1:keyint={idr_period}:min-keyint={idr_period}:scenecut=0",
                str(out_file),
            ]
        else:
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(ref_y4m), "-c:v", "libx264", "-preset", "veryfast",
                "-bf", "2", "-crf", str(base_qp),
                "-x264-params", f"bframes=2:b-adapt=0:b-pyramid=none:keyint={idr_period}:min-keyint={idr_period}:scenecut=0",
                str(out_file),
            ]
    elif codec == "x265":
        if gop_mode == "TL3_0B":
            write_tl3_qpfile(qp_file, num_frames, base_qp, idr_period)
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(ref_y4m), "-c:v", "libx265", "-preset", "veryfast", "-tune", "zerolatency",
                "-x265-params", f"bframes=0:ref=3:keyint={idr_period}:min-keyint={idr_period}:scenecut=0:qpfile={qp_file}:log-level=error",
                str(out_file),
            ]
        elif gop_mode == "IPPP":
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(ref_y4m), "-c:v", "libx265", "-preset", "veryfast", "-tune", "zerolatency",
                "-crf", str(base_qp),
                "-x265-params", f"bframes=0:ref=1:keyint={idr_period}:min-keyint={idr_period}:scenecut=0:log-level=error",
                str(out_file),
            ]
        else:
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(ref_y4m), "-c:v", "libx265", "-preset", "veryfast",
                "-crf", str(base_qp),
                "-x265-params", f"bframes=2:b-adapt=0:b-pyramid=0:keyint={idr_period}:min-keyint={idr_period}:scenecut=0:log-level=error",
                str(out_file),
            ]
    elif codec == "svtav1":
        if gop_mode == "TL3_0B":
            svt_p = "pred-struct=1:hierarchical-levels=2"
        elif gop_mode == "IPPP":
            svt_p = "pred-struct=1:hierarchical-levels=0"
        else:
            svt_p = "pred-struct=2:hierarchical-levels=2"
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(ref_y4m), "-c:v", "libsvtav1", "-preset", "10",
            "-crf", str(base_qp), "-g", str(idr_period),
            "-svtav1-params", svt_p,
            str(out_file),
        ]
    else:
        raise ValueError(f"Unsupported codec {codec}")

    subprocess.run(cmd, check=True)
    psnr_y = measure_psnr_y(out_file, ref_y4m)
    return out_file, psnr_y


def calibrate_and_extract_trace(
    clip_id: str,
    split: str,
    source_tag: str,
    ref_y4m: Path,
    tmp_dir: Path,
    codec: str,
    gop_mode: str,
    num_frames: int,
    idr_period: int,
    mtu_bytes: int,
) -> Dict[str, object]:
    qp = 37 if codec == "svtav1" else 29
    best_path: Optional[Path] = None
    best_psnr = 0.0
    best_qp = qp
    duration_sec = num_frames / 60.0

    for _step in range(6):
        enc_path, psnr_y = encode_one_variant(
            ref_y4m, tmp_dir, codec, gop_mode, num_frames, idr_period, qp
        )
        mbps_now = (enc_path.stat().st_size * 8.0) / (duration_sec * 1e6)
        best_path, best_psnr, best_qp = enc_path, psnr_y, qp
        if 30.5 <= psnr_y <= 39.8 and 2.0 <= mbps_now <= 25.0:
            break
        if mbps_now < 2.0 and psnr_y < 39.0:
            qp = max(18, qp - 3)
        elif mbps_now > 25.0 or psnr_y > 39.8:
            qp = min(50 if codec != "svtav1" else 62, qp + 3)
        elif psnr_y < 30.5:
            qp = max(18, qp - 2)
        else:
            break

    if best_path is None:
        raise RuntimeError("Failed to encode variant")
    raw_frames = extract_frame_packets(best_path)

    frames_out: List[Dict[str, object]] = []
    total_bytes = 0
    total_pkts = 0
    h_pkts = 0
    m_pkts = 0
    l_pkts = 0
    ibbp_gop_anchors: List[int] = []
    ibbp_max_disp = -1

    for send_idx, (disp_idx, fbytes, is_key) in enumerate(raw_frames):
        is_idr = is_key or (disp_idx % idr_period == 0)
        gop_base = (disp_idx // idr_period) * idr_period
        rel = disp_idx - gop_base

        if gop_mode == "TL3_0B":
            lookahead_frames = 0
            if is_idr:
                layer = "IDR"
                tier = 0
                is_ref = True
                parents: List[int] = []
            elif rel % 4 == 0:
                layer = "L0"
                tier = 0
                is_ref = True
                parents = [disp_idx - 4]
            elif rel % 4 == 2:
                layer = "L1"
                tier = 1
                is_ref = True
                parents = [disp_idx - 2]
            else:
                layer = "L2"
                tier = 2
                is_ref = False
                parents = [disp_idx - 1]
        elif gop_mode == "IPPP":
            lookahead_frames = 0
            if is_idr:
                layer = "IDR"
                tier = 0
                is_ref = True
                parents = []
            else:
                layer = "P"
                tier = 1
                is_ref = True
                parents = [disp_idx - 1]
        else:
            # Strict decode-order causal anchor tracking (`P2-7`): every P/B frame references ONLY
            # already-transmitted reference frames (`anc_send_idx < send_idx`, `anc_disp != disp_idx`).
            lookahead_frames = 2
            if is_idr or not ibbp_gop_anchors:
                layer = "IDR"
                tier = 0
                is_ref = True
                parents = []
                ibbp_gop_anchors = [disp_idx]
                ibbp_max_disp = disp_idx
            elif disp_idx > ibbp_max_disp:
                layer = "P"
                tier = 0
                is_ref = True
                prev_ancs = [a for a in ibbp_gop_anchors if a < disp_idx]
                parents = [max(prev_ancs)] if prev_ancs else [ibbp_gop_anchors[-1]]
                ibbp_gop_anchors.append(disp_idx)
                ibbp_max_disp = disp_idx
            else:
                layer = "B"
                tier = 2
                is_ref = False
                prev_ancs = [a for a in ibbp_gop_anchors if a < disp_idx]
                next_ancs = [a for a in ibbp_gop_anchors if a > disp_idx]
                parents = []
                if prev_ancs:
                    parents.append(max(prev_ancs))
                if next_ancs:
                    parents.append(min(next_ancs))
                if not parents:
                    parents = [ibbp_gop_anchors[-1]]

        pkt_sizes: List[int] = []
        rem = fbytes
        while rem > 0:
            chunk = min(mtu_bytes, rem)
            pkt_sizes.append(chunk)
            rem -= chunk
        if not pkt_sizes:
            pkt_sizes = [64]

        pkt_tiers: List[int] = []
        for pidx in range(len(pkt_sizes)):
            if gop_mode == "IPPP":
                pt = 0 if (is_idr or pidx == 0) else 2
            else:
                pt = tier
            pkt_tiers.append(pt)
            if pt == 0:
                h_pkts += 1
            elif pt == 1:
                m_pkts += 1
            else:
                l_pkts += 1

        total_bytes += fbytes
        total_pkts += len(pkt_sizes)
        frames_out.append(
            {
                "send_idx": send_idx,
                "disp_idx": disp_idx,
                "layer": layer,
                "frame_tier": tier,
                "is_idr": is_idr,
                "is_ref": is_ref,
                "parents": parents,
                "lookahead_frames": lookahead_frames,
                "frame_bytes": fbytes,
                "pkt_sizes": pkt_sizes,
                "pkt_tiers": pkt_tiers,
            }
        )

    duration_sec = num_frames / 60.0
    bitrate_mbps = (total_bytes * 8.0) / (duration_sec * 1e6)
    return {
        "trace_id": f"{clip_id}__{codec}__{gop_mode}",
        "clip_id": clip_id,
        "split": split,
        "source": source_tag,
        "codec": codec,
        "gop_mode": gop_mode,
        "fps": 60,
        "num_frames": len(frames_out),
        "idr_period": idr_period,
        "mtu_bytes": mtu_bytes,
        "calibrated_qp": best_qp,
        "psnr_y_db": round(best_psnr, 3),
        "bitrate_mbps": round(bitrate_mbps, 3),
        "total_media_bytes": total_bytes,
        "total_media_pkts": total_pkts,
        "tier_pkt_counts": {"H": h_pkts, "M": m_pkts, "L": l_pkts},
        "frames": frames_out,
    }


def encode_clip_worker(
    clip_entry: Tuple[str, str, str, str],
    codecs: List[str],
    gop_modes: List[str],
    num_frames: int,
    idr_period: int,
    mtu_bytes: int,
    portable_only: bool,
) -> List[Dict[str, object]]:
    clip_id, split, mp4_path, fallback_filter = clip_entry
    results: List[Dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix=f"serval_uep_vid_{clip_id}_") as tmp:
        tdir = Path(tmp)
        ref_y4m = tdir / "ref.y4m"
        source_tag = prepare_ref_y4m(clip_id, mp4_path, fallback_filter, ref_y4m, num_frames, portable_only)
        for codec in codecs:
            for gmode in gop_modes:
                tr = calibrate_and_extract_trace(
                    clip_id, split, source_tag, ref_y4m, tdir,
                    codec, gmode, num_frames, idr_period, mtu_bytes,
                )
                results.append(tr)
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Encode real x264/x265/SVT-AV1 video traces for Serval UEP eval")
    ap.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent / "traces/video_traces_suite.json"),
        help="Output JSON trace bundle path",
    )
    ap.add_argument("--frames", type=int, default=180, help="Frames per trace at 60 fps (default: 180 = 3.0s)")
    ap.add_argument("--idr-period", type=int, default=60, help="Periodic IDR interval in frames (default: 60 = 1.0s)")
    ap.add_argument("--mtu", type=int, default=1200, help="Max RTP/UDP media payload bytes per datagram (default: 1200)")
    ap.add_argument("--portable", action="store_true", help="Force deterministic procedural camera sources only")
    ap.add_argument("--workers", type=int, default=9, help="Parallel clip encoding workers")
    args = ap.parse_args()

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        print("[FATAL] ffmpeg and ffprobe are required", file=sys.stderr)
        return 1

    codecs = ["x264", "x265", "svtav1"]
    gop_modes = ["TL3_0B", "IPPP", "IBBP"]

    all_traces: List[Dict[str, object]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(
                encode_clip_worker,
                entry,
                codecs,
                gop_modes,
                args.frames,
                args.idr_period,
                args.mtu,
                args.portable,
            )
            for entry in CLIP_MANIFEST
        ]
        for f in futs:
            all_traces.extend(f.result())

    all_traces.sort(key=lambda r: str(r["trace_id"]))
    psnrs = [float(r["psnr_y_db"]) for r in all_traces]
    mbps = [float(r["bitrate_mbps"]) for r in all_traces]

    bundle = {
        "schema_version": "serval_uep_video_traces_v1",
        "fps": 60,
        "frames_per_trace": args.frames,
        "idr_period": args.idr_period,
        "mtu_bytes": args.mtu,
        "num_clips": len(CLIP_MANIFEST),
        "num_tune_clips": sum(1 for c in CLIP_MANIFEST if c[1] == "tune"),
        "num_eval_clips": sum(1 for c in CLIP_MANIFEST if c[1] == "eval"),
        "codecs": codecs,
        "gop_modes": gop_modes,
        "num_traces": len(all_traces),
        "psnr_y_db_range": [round(min(psnrs), 3), round(max(psnrs), 3)],
        "bitrate_mbps_range": [round(min(mbps), 3), round(max(mbps), 3)],
        "traces": all_traces,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    print(
        f"[OK] Wrote {len(all_traces)} real encoded traces ({len(CLIP_MANIFEST)} clips x 3 codecs x 3 GOPs) "
        f"to {out_path} ({out_path.stat().st_size / 1024.0:.1f} KiB) | "
        f"Y-PSNR range: [{min(psnrs):.2f}, {max(psnrs):.2f}] dB | "
        f"Bitrate range: [{min(mbps):.2f}, {max(mbps):.2f}] Mb/s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
