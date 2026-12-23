# Copy this to cudnn_frontend_oss/benchmark/conv/frost before using.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""Benchmark FROST 3D convolution (fprop, dgrad, wgrad) across a curated shape suite.

Uses B200-tuned tile configurations and split-K slices hardcoded per shape rather
than the runtime heuristics. Delegates to the sibling ``benchmark_conv.py``,
``benchmark_conv_dgrad.py``, and ``benchmark_conv_wgrad.py`` scripts.

Methodology (defaults):
* 10 warmup iterations and 100 measured iterations per kernel.
* Automatic tensor-buffer rotation (``--rotate-buffers auto``) for cold-L2 timing.
* Nsight Systems ``cudaProfilerApi`` GPU kernel timing (``cuda_gpu_kern_sum``).
* Non-unit-stride shapes are automatically excluded from ``dgrad``.

Adding or removing a shape:
Edit the ``SHAPES`` tuple below — add, remove, or comment out a ``ShapeSpec``
entry. No other code changes are required.

Examples:

    # Run the full suite (fprop, dgrad, wgrad) with defaults (10 warmup, 100 iters)
    python benchmark/conv/frost/benchmark_conv_suite.py

    # Run only fprop on a subset of shapes
    python benchmark/conv/frost/benchmark_conv_suite.py --ops fprop --shapes V1,R1,c96-01

    # Run and save machine-readable JSON + Markdown report + logs
    python benchmark/conv/frost/benchmark_conv_suite.py -o /path/to/results_dir
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

# FROST convolution is opt-in while it is experimental.
os.environ.setdefault("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

BackendEngineArg = Union[int, str, tuple[int, dict]]


# ---------------------------------------------------------------------------
# Tile configuration aliases (canonical ConvTileConfig names)
# ---------------------------------------------------------------------------
CFG_128x256x128_2 = "CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma"
CFG_128x256x128_1 = "CONFIG_sm100_128x256x128_128x256x32_cluster1x1_1ctamma"
CFG_128x192x64_2 = "CONFIG_sm100_128x192x64_128x192x32_cluster2x1_2ctamma"
CFG_128x128x256_2 = "CONFIG_sm100_128x128x256_128x128x32_cluster2x1_2ctamma"
CFG_128x128x128_2 = "CONFIG_sm100_128x128x128_128x128x32_cluster2x1_2ctamma"
CFG_128x128x128_1 = "CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma"
CFG_128x128x64_2 = "CONFIG_sm100_128x128x64_128x128x32_cluster2x1_2ctamma"
CFG_128x96x256_2 = "CONFIG_sm100_128x96x256_128x96x32_cluster2x1_2ctamma"
CFG_128x96x256_1 = "CONFIG_sm100_128x96x256_128x96x32_cluster1x1_1ctamma"
CFG_128x96x128_2 = "CONFIG_sm100_128x96x128_128x96x32_cluster2x1_2ctamma"
CFG_128x96x128_1 = "CONFIG_sm100_128x96x128_128x96x32_cluster1x1_1ctamma"
CFG_128x96x64_2 = "CONFIG_sm100_128x96x64_128x96x32_cluster2x1_2ctamma"
CFG_128x64x128_2 = "CONFIG_sm100_128x64x128_128x64x32_cluster2x1_2ctamma"
CFG_128x64x128_1 = "CONFIG_sm100_128x64x128_128x64x32_cluster1x1_1ctamma"
CFG_64x256x256_2 = "CONFIG_sm100_64x256x256_64x256x32_cluster2x1_2ctamma"
CFG_64x128x256_2 = "CONFIG_sm100_64x128x256_64x128x32_cluster2x1_2ctamma"
CFG_64x64x256_1 = "CONFIG_sm100_64x64x256_64x64x32_cluster1x1_1ctamma"


@dataclass(frozen=True)
class ShapeSpec:
    """Declarative specification for one benchmark shape and its B200-tuned knobs.

    ``ndhwc`` is ``(N, D, H, W, C)`` and ``ktrs`` is ``(K, T, R, S)``.
    Set ``dgrad_tile=None`` (or use a non-unit ``stride``) to exclude the shape
    from ``dgrad``.

    ``*_backend_engine`` optionally pins the native cuDNN baseline instead of
    using heuristic mode A. Each field accepts ``None`` (heuristic mode A), an
    engine id (``73`` or ``"eng73"``), an exact plan name
    (``"eng73_k13=3_..."``), explicit knobs (``"73:TILE_M=4,TILE_N=3"`` or
    ``"73:"`` for empty knobs), or a ``(engine_id, knobs_dict)`` tuple.
    """

    shape_id: str
    ndhwc: tuple[int, int, int, int, int]
    ktrs: tuple[int, int, int, int]
    pre_pad: tuple[int, int, int]
    post_pad: tuple[int, int, int]
    stride: tuple[int, int, int] = (1, 1, 1)
    dilation: tuple[int, int, int] = (1, 1, 1)
    fprop_tile: Optional[str] = None
    dgrad_tile: Optional[str] = None
    wgrad_tile: Optional[str] = None
    wgrad_split_k: int = 1
    fprop_backend_engine: Optional[BackendEngineArg] = None
    dgrad_backend_engine: Optional[BackendEngineArg] = None
    wgrad_backend_engine: Optional[BackendEngineArg] = None

    @property
    def ncdhw_ktrs_str(self) -> str:
        """Format as ``N,C,D,H,W,K,T,R,S`` for ``benchmark_conv*.py --shape``."""
        n, d, h, w, c = self.ndhwc
        k, t, r, s = self.ktrs
        return f"{n},{c},{d},{h},{w},{k},{t},{r},{s}"

    @property
    def is_unit_stride(self) -> bool:
        return self.stride == (1, 1, 1)

    def output_spatial(self) -> tuple[int, int, int]:
        _n, d, h, w, _c = self.ndhwc
        _k, t, r, s = self.ktrs
        return tuple(
            (img + p0 + p1 - dil * (flt - 1) - 1) // st + 1
            for img, flt, p0, p1, st, dil in zip((d, h, w), (t, r, s), self.pre_pad, self.post_pad, self.stride, self.dilation)
        )

    def flops(self, op: str) -> int:
        n, d, h, w, c = self.ndhwc
        k, t, r, s = self.ktrs
        if op == "dgrad":
            return 2 * n * c * d * h * w * k * t * r * s
        z, p, q = self.output_spatial()
        return 2 * n * k * z * p * q * c * t * r * s


# ---------------------------------------------------------------------------
# Curated shape suite (edit this tuple to add or remove shapes)
# ---------------------------------------------------------------------------
SHAPES: tuple[ShapeSpec, ...] = (
    # Video / large 3D causal shapes (V1...V5: pre-validated B200 configs)
    ShapeSpec(
        "V1",
        (1, 2, 88, 160, 1024),
        (1024, 3, 3, 3),
        (2, 1, 1),
        (0, 1, 1),
        (1, 1, 1),
        fprop_tile=CFG_128x256x128_2,
        dgrad_tile=CFG_128x256x128_2,
        wgrad_tile=CFG_128x256x128_2,
        wgrad_split_k=1,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    ShapeSpec(
        "V2",
        (1, 4, 176, 320, 1024),
        (512, 3, 3, 3),
        (2, 1, 1),
        (0, 1, 1),
        (1, 1, 1),
        fprop_tile=CFG_128x256x128_2,
        dgrad_tile=CFG_128x256x128_2,
        wgrad_tile=CFG_128x256x128_2,
        wgrad_split_k=2,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    ShapeSpec(
        "V3",
        (1, 4, 176, 320, 512),
        (512, 3, 3, 3),
        (2, 1, 1),
        (0, 1, 1),
        (1, 1, 1),
        fprop_tile=CFG_128x256x128_2,
        dgrad_tile=CFG_128x256x128_2,
        wgrad_tile=CFG_128x256x128_2,
        wgrad_split_k=2,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    ShapeSpec(
        "V4",
        (1, 4, 352, 640, 512),
        (256, 3, 3, 3),
        (2, 1, 1),
        (0, 1, 1),
        (1, 1, 1),
        fprop_tile=CFG_128x256x128_2,
        dgrad_tile=CFG_128x256x128_2,
        wgrad_tile=CFG_128x256x128_2,
        wgrad_split_k=8,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    ShapeSpec(
        "V5",
        (1, 4, 352, 640, 256),
        (256, 3, 3, 3),
        (2, 1, 1),
        (0, 1, 1),
        (1, 1, 1),
        fprop_tile=CFG_128x256x128_2,
        dgrad_tile=CFG_128x256x128_2,
        wgrad_tile=CFG_128x256x128_2,
        wgrad_split_k=8,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    # ResNet-50 3x3 shapes (R2, R4, R6 have stride (1,2,2) -> excluded from dgrad)
    ShapeSpec(
        "R1",
        (64, 1, 56, 56, 64),
        (64, 1, 3, 3),
        (0, 1, 1),
        (0, 1, 1),
        (1, 1, 1),
        fprop_tile=CFG_128x64x128_2,
        dgrad_tile=CFG_128x64x128_1,
        wgrad_tile=CFG_64x64x256_1,
        wgrad_split_k=16,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    ShapeSpec(
        "R2",
        (64, 1, 56, 56, 128),
        (128, 1, 3, 3),
        (0, 1, 1),
        (0, 1, 1),
        (1, 2, 2),
        fprop_tile=CFG_128x128x128_2,
        dgrad_tile=None,
        wgrad_tile=CFG_64x128x256_2,
        wgrad_split_k=8,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    ShapeSpec(
        "R3",
        (64, 1, 28, 28, 128),
        (128, 1, 3, 3),
        (0, 1, 1),
        (0, 1, 1),
        (1, 1, 1),
        fprop_tile=CFG_128x128x128_2,
        dgrad_tile=CFG_128x128x128_1,
        wgrad_tile=CFG_64x128x256_2,
        wgrad_split_k=8,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    ShapeSpec(
        "R4",
        (64, 1, 28, 28, 256),
        (256, 1, 3, 3),
        (0, 1, 1),
        (0, 1, 1),
        (1, 2, 2),
        fprop_tile=CFG_128x96x128_2,
        dgrad_tile=None,
        wgrad_tile=CFG_64x128x256_2,
        wgrad_split_k=2,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    ShapeSpec(
        "R5",
        (64, 1, 14, 14, 256),
        (256, 1, 3, 3),
        (0, 1, 1),
        (0, 1, 1),
        (1, 1, 1),
        fprop_tile=CFG_128x96x128_2,
        dgrad_tile=CFG_128x256x128_1,
        wgrad_tile=CFG_64x128x256_2,
        wgrad_split_k=2,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    ShapeSpec(
        "R6",
        (64, 1, 14, 14, 512),
        (512, 1, 3, 3),
        (0, 1, 1),
        (0, 1, 1),
        (1, 2, 2),
        fprop_tile=CFG_128x128x128_2,
        dgrad_tile=None,
        wgrad_tile=CFG_64x256x256_2,
        wgrad_split_k=1,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    ShapeSpec(
        "R7",
        (64, 1, 7, 7, 512),
        (512, 1, 3, 3),
        (0, 1, 1),
        (0, 1, 1),
        (1, 1, 1),
        fprop_tile=CFG_128x128x128_2,
        dgrad_tile=CFG_128x128x128_1,
        wgrad_tile=CFG_128x128x256_2,
        wgrad_split_k=1,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    # C=96 causal Conv3D shapes
    ShapeSpec(
        "c96-01",
        (1, 1, 256, 256, 96),
        (96, 3, 3, 3),
        (2, 1, 1),
        (0, 1, 1),
        (1, 1, 1),
        fprop_tile=CFG_128x96x64_2,
        dgrad_tile=None,
        wgrad_tile=None,
        wgrad_split_k=1,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    ShapeSpec(
        "c96-02",
        (1, 1, 128, 128, 96),
        (192, 3, 3, 3),
        (2, 1, 1),
        (0, 1, 1),
        (1, 1, 1),
        fprop_tile=CFG_128x192x64_2,
        dgrad_tile=None,
        wgrad_tile=None,
        wgrad_split_k=1,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    ShapeSpec(
        "c96-03",
        (1, 5, 256, 256, 96),
        (96, 3, 3, 3),
        (1, 1, 1),
        (0, 1, 1),
        (1, 1, 1),
        fprop_tile=CFG_128x96x64_2,
        dgrad_tile=None,
        wgrad_tile=None,
        wgrad_split_k=1,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    ShapeSpec(
        "c96-04",
        (1, 5, 128, 128, 96),
        (192, 3, 3, 3),
        (1, 1, 1),
        (0, 1, 1),
        (1, 1, 1),
        fprop_tile=CFG_128x192x64_2,
        dgrad_tile=None,
        wgrad_tile=None,
        wgrad_split_k=1,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    ShapeSpec(
        "c96-05",
        (1, 6, 256, 256, 96),
        (96, 3, 3, 3),
        (0, 1, 1),
        (0, 1, 1),
        (1, 1, 1),
        fprop_tile=CFG_128x96x64_2,
        dgrad_tile=None,
        wgrad_tile=None,
        wgrad_split_k=1,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    ShapeSpec(
        "c96-06",
        (1, 6, 128, 128, 96),
        (192, 3, 3, 3),
        (0, 1, 1),
        (0, 1, 1),
        (1, 1, 1),
        fprop_tile=CFG_128x192x64_2,
        dgrad_tile=None,
        wgrad_tile=None,
        wgrad_split_k=1,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    ShapeSpec(
        "c96-07",
        (1, 1, 512, 512, 96),
        (96, 3, 3, 3),
        (2, 1, 1),
        (0, 1, 1),
        (1, 1, 1),
        fprop_tile=CFG_128x96x64_2,
        dgrad_tile=None,
        wgrad_tile=None,
        wgrad_split_k=1,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    ShapeSpec(
        "c96-08",
        (1, 1, 256, 256, 96),
        (192, 3, 3, 3),
        (2, 1, 1),
        (0, 1, 1),
        (1, 1, 1),
        fprop_tile=CFG_128x192x64_2,
        dgrad_tile=None,
        wgrad_tile=None,
        wgrad_split_k=1,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    ShapeSpec(
        "c96-09",
        (1, 5, 512, 512, 96),
        (96, 3, 3, 3),
        (1, 1, 1),
        (0, 1, 1),
        (1, 1, 1),
        fprop_tile=CFG_128x96x64_2,
        dgrad_tile=None,
        wgrad_tile=None,
        wgrad_split_k=1,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    ShapeSpec(
        "c96-10",
        (1, 5, 256, 256, 96),
        (192, 3, 3, 3),
        (1, 1, 1),
        (0, 1, 1),
        (1, 1, 1),
        fprop_tile=CFG_128x192x64_2,
        dgrad_tile=None,
        wgrad_tile=None,
        wgrad_split_k=1,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    ShapeSpec(
        "c96-11",
        (1, 6, 512, 512, 96),
        (96, 3, 3, 3),
        (0, 1, 1),
        (0, 1, 1),
        (1, 1, 1),
        fprop_tile=CFG_128x96x64_2,
        dgrad_tile=None,
        wgrad_tile=None,
        wgrad_split_k=1,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
    ShapeSpec(
        "c96-12",
        (1, 6, 256, 256, 96),
        (192, 3, 3, 3),
        (0, 1, 1),
        (0, 1, 1),
        (1, 1, 1),
        fprop_tile=CFG_128x192x64_2,
        dgrad_tile=None,
        wgrad_tile=None,
        wgrad_split_k=1,
        fprop_backend_engine=None,
        dgrad_backend_engine=None,
        wgrad_backend_engine=None,
    ),
)


def _short_tile(tile_name: str) -> str:
    m = re.search(r"CONFIG_sm100_(\d+x\d+x\d+)_.*_(\d)ctamma", tile_name)
    return f"{m.group(1)}_g{m.group(2)}" if m else tile_name


def _triplet_str(vals: tuple[int, int, int]) -> str:
    return ",".join(str(v) for v in vals)


def _parse_captured_kernels(output: str, header_prefix: str) -> list[dict]:
    """Extract per-kernel times (in us) from ``benchmark_utils.print_kernel_breakdown``."""
    kernels: list[dict] = []
    in_section = False
    target = f"{header_prefix} captured kernels:"
    for line in output.splitlines():
        if target in line:
            in_section = True
            kernels = []
            continue
        if in_section:
            m = re.match(r"^\s+([0-9.]+)\s+ms/iteration\s+(\d+)\s+launches\s+(.*)$", line)
            if m:
                kernels.append({"us": float(m.group(1)) * 1000.0, "launches": int(m.group(2)), "name": m.group(3).strip()})
            else:
                in_section = False
    return kernels


def _parse_selected_cudnn_plan(output: str) -> Optional[str]:
    m = re.search(r"\[worker\]\s+cudnn:\s+selected\s+'([^']+)'", output)
    return m.group(1) if m else None


def _parse_fprop_stdout(output: str, tile_config: str) -> dict:
    cudnn_us = None
    cudnn_tflops = None
    m_cudnn = re.search(r"^\s*cuDNN backend\s+([0-9.]+)\s+([0-9.]+)(?:\s+[0-9.]+x)?\s*$", output, re.MULTILINE)
    if m_cudnn:
        cudnn_tflops = float(m_cudnn.group(1))
        cudnn_us = float(m_cudnn.group(2)) * 1000.0

    m_frost = re.search(rf"^\s*{re.escape(tile_config)}\s+([0-9.]+)\s+([0-9.]+)(?:\s+[0-9.]+x)?\s*$", output, re.MULTILINE)
    if not m_frost:
        raise RuntimeError(f"Failed to parse {tile_config} from benchmark_conv.py output:\n{output[-2000:]}")
    frost_tflops = float(m_frost.group(1))
    frost_us = float(m_frost.group(2)) * 1000.0
    kernels = _parse_captured_kernels(output, tile_config)
    return {
        "frost_us": frost_us,
        "frost_tflops": frost_tflops,
        "frost_kernels": kernels,
        "cudnn_us": cudnn_us,
        "cudnn_tflops": cudnn_tflops,
        "cudnn_plan": _parse_selected_cudnn_plan(output),
    }


def _parse_grad_stdout(output: str, tile_config: str, *, has_split_k: bool) -> dict:
    lines = output.splitlines()
    try:
        idx = next(i for i, line in enumerate(lines) if line.strip() == tile_config)
    except StopIteration as exc:
        raise RuntimeError(f"Could not find {tile_config} table section:\n{output[-2000:]}") from exc

    row = None
    for line in lines[idx + 2 :]:
        s = line.strip()
        if not s or s.startswith("geomean") or s.startswith("==="):
            break
        if has_split_k:
            m = re.match(
                r"^S1\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)(?:\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)x)?\s+(\d+|-)$",
                s,
            )
            if m:
                row = {
                    "split_k": int(m.group(1)),
                    "frost_us": float(m.group(2)),
                    "frost_tflops": float(m.group(3)),
                    "cudnn_us": float(m.group(4)) if m.group(4) else None,
                    "cudnn_tflops": float(m.group(5)) if m.group(5) else None,
                }
                break
        else:
            m = re.match(
                r"^S1\s+([0-9.]+)\s+([0-9.]+)(?:\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)x)?\s+(\d+|-)$",
                s,
            )
            if m:
                row = {
                    "frost_us": float(m.group(1)),
                    "frost_tflops": float(m.group(2)),
                    "cudnn_us": float(m.group(3)) if m.group(3) else None,
                    "cudnn_tflops": float(m.group(4)) if m.group(4) else None,
                }
                break
    if row is None:
        raise RuntimeError(f"Failed to parse S1 row for {tile_config}:\n{output[-2000:]}")
    row["frost_kernels"] = _parse_captured_kernels(output, tile_config)
    row["cudnn_plan"] = _parse_selected_cudnn_plan(output)
    return row


def _resolve_backend_engine(spec: ShapeSpec, op: str, args) -> Optional[str]:
    from benchmark_utils import format_backend_engine

    raw = args.backend_engine if args.backend_engine is not None else getattr(spec, f"{op}_backend_engine")
    return format_backend_engine(raw)


def _run_subprocess(cmd: list[str], log_file) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if log_file is not None:
        log_file.write(f"$ {' '.join(cmd)}\nrc={proc.returncode}\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n\n")
        log_file.flush()
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}")
    return proc.stdout


def _bench_fprop(spec: ShapeSpec, bench_dir: Path, args, log_file, backend_engine: Optional[str]) -> dict:
    assert spec.fprop_tile is not None
    cmd = [
        sys.executable,
        "-u",
        str(bench_dir / "benchmark_conv.py"),
        "--shape",
        spec.ncdhw_ktrs_str,
        "--pre-padding",
        _triplet_str(spec.pre_pad),
        "--post-padding",
        _triplet_str(spec.post_pad),
        "--stride",
        _triplet_str(spec.stride),
        "--dilation",
        _triplet_str(spec.dilation),
        "--configs",
        spec.fprop_tile,
        "--warmup",
        str(args.warmup),
        "--iters",
        str(args.iters),
        "--rotate-buffers",
        str(args.rotate_buffers),
        "-v",
    ]
    if backend_engine is not None:
        cmd.extend(["--backend-engine", backend_engine])
    if args.check_correctness:
        cmd.append("--check-correctness")
    out = _run_subprocess(cmd, log_file)
    rec = _parse_fprop_stdout(out, spec.fprop_tile)
    rec["shape_id"] = spec.shape_id
    rec["tile"] = spec.fprop_tile
    rec["backend_engine"] = backend_engine
    return rec


def _bench_dgrad(spec: ShapeSpec, bench_dir: Path, args, log_file, backend_engine: Optional[str]) -> dict:
    assert spec.dgrad_tile is not None
    cmd = [
        sys.executable,
        "-u",
        str(bench_dir / "benchmark_conv_dgrad.py"),
        "--dtype",
        args.dtype,
        "--shape",
        spec.ncdhw_ktrs_str,
        "--pre-padding",
        _triplet_str(spec.pre_pad),
        "--post-padding",
        _triplet_str(spec.post_pad),
        "--stride",
        _triplet_str(spec.stride),
        "--dilation",
        _triplet_str(spec.dilation),
        "--configs",
        spec.dgrad_tile,
        "--warmup",
        str(args.warmup),
        "--iters",
        str(args.iters),
        "--rotate-buffers",
        str(args.rotate_buffers),
        "-v",
    ]
    if backend_engine is not None:
        cmd.extend(["--backend-engine", backend_engine])
    if args.check_correctness:
        cmd.append("--check-correctness")
    out = _run_subprocess(cmd, log_file)
    rec = _parse_grad_stdout(out, spec.dgrad_tile, has_split_k=False)
    rec["shape_id"] = spec.shape_id
    rec["tile"] = spec.dgrad_tile
    rec["backend_engine"] = backend_engine
    return rec


def _bench_wgrad(spec: ShapeSpec, bench_dir: Path, args, log_file, backend_engine: Optional[str]) -> dict:
    assert spec.wgrad_tile is not None
    cmd = [
        sys.executable,
        "-u",
        str(bench_dir / "benchmark_conv_wgrad.py"),
        "--dtype",
        args.dtype,
        "--shape",
        spec.ncdhw_ktrs_str,
        "--pre-padding",
        _triplet_str(spec.pre_pad),
        "--post-padding",
        _triplet_str(spec.post_pad),
        "--stride",
        _triplet_str(spec.stride),
        "--dilation",
        _triplet_str(spec.dilation),
        "--configs",
        spec.wgrad_tile,
        "--split-k",
        str(spec.wgrad_split_k),
        "--warmup",
        str(args.warmup),
        "--iters",
        str(args.iters),
        "--rotate-buffers",
        str(args.rotate_buffers),
        "-v",
    ]
    if backend_engine is not None:
        cmd.extend(["--backend-engine", backend_engine])
    if args.check_correctness:
        cmd.append("--check-correctness")
    out = _run_subprocess(cmd, log_file)
    rec = _parse_grad_stdout(out, spec.wgrad_tile, has_split_k=True)
    rec["shape_id"] = spec.shape_id
    rec["tile"] = spec.wgrad_tile
    rec["split_k"] = spec.wgrad_split_k
    rec["backend_engine"] = backend_engine
    return rec


def _format_kernel_times(rec: dict) -> str:
    kernels = rec.get("frost_kernels") or []
    if len(kernels) <= 1:
        return "-"
    return " + ".join(f"{k['us']:.2f}" for k in kernels)


def _format_table(op: str, rows: list[dict]) -> str:
    has_sk = op == "wgrad"
    show_kernels = any(len(r.get("frost_kernels") or []) > 1 for r in rows)
    show_backend = any(r.get("backend_engine") is not None for r in rows)
    id_width = max(8, *(len(r["shape_id"]) for r in rows)) if rows else 8
    sk_hdr = f" {'split_k':>7s}" if has_sk else ""
    kern_hdr = f" {'kernels (us)':>18s}" if show_kernels else ""
    be_width = max((len(str(r.get("backend_engine") or "heurA")) for r in rows), default=7)
    be_width = max(7, min(32, be_width))
    be_hdr = f" {'backend':{be_width}s}" if show_backend else ""
    header = (
        f"  {'shape_id':{id_width}s} {'tile':18s}{sk_hdr} "
        f"{'time (us)':>10s}{kern_hdr} {'TFLOPS':>9s}{be_hdr} "
        f"{'cuDNN (us)':>11s} {'cuDNN TF':>9s} {'vs cuDNN':>9s}"
    )
    rule = "=" * len(header)
    lines = [f"\n=== conv_{op} (BF16) ===", rule, header, rule]
    ratios: list[float] = []
    for r in rows:
        sk_col = f" {r['split_k']:7d}" if has_sk else ""
        kern_col = f" {_format_kernel_times(r):>18s}" if show_kernels else ""
        be_val = str(r.get("backend_engine") or "heurA")
        if len(be_val) > be_width:
            be_val = be_val[: be_width - 3] + "..."
        be_col = f" {be_val:{be_width}s}" if show_backend else ""
        if r.get("error"):
            lines.append(f"  {r['shape_id']:{id_width}s} {_short_tile(r['tile']):18s}{sk_col} {'FAILED':>10s}  {r['error']}")
            continue
        cudnn_us = r.get("cudnn_us")
        cudnn_tf = r.get("cudnn_tflops")
        if cudnn_us is not None and cudnn_tf is not None:
            ratio = cudnn_us / r["frost_us"]
            ratios.append(ratio)
            c_cols = f"{cudnn_us:11.2f} {cudnn_tf:9.2f} {ratio:8.2f}x"
        else:
            c_cols = f"{'-':>11s} {'-':>9s} {'-':>9s}"
        lines.append(
            f"  {r['shape_id']:{id_width}s} {_short_tile(r['tile']):18s}{sk_col} {r['frost_us']:10.2f}{kern_col} {r['frost_tflops']:9.2f}{be_col} {c_cols}"
        )
    lines.append(rule)
    if ratios:
        gm = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
        lines.append(f"  geomean vs cuDNN: {gm:.2f}x across {len(ratios)} shape(s)")
    return "\n".join(lines)


def _format_markdown(results: dict[str, list[dict]], meta: dict) -> str:
    lines = [
        f"# FROST Conv Benchmark Suite ({meta.get('gpu', 'unknown')})",
        "",
        f"- Timestamp: `{meta.get('timestamp')}`",
        f"- Warmup: `{meta.get('warmup')}`, Iterations: `{meta.get('iters')}`, Rotate buffers: `{meta.get('rotate_buffers')}`",
        "",
    ]
    for op, rows in results.items():
        has_sk = op == "wgrad"
        show_kernels = any(len(r.get("frost_kernels") or []) > 1 for r in rows)
        show_backend = any(r.get("backend_engine") is not None for r in rows)
        lines.append(f"## conv_{op}")
        lines.append("")
        sk_h = " split_k |" if has_sk else ""
        sk_s = "---:|" if has_sk else ""
        kh_h = " kernels (us) |" if show_kernels else ""
        kh_s = "---:|" if show_kernels else ""
        be_h = " backend |" if show_backend else ""
        be_s = "---|" if show_backend else ""
        lines.append(f"| shape_id | tile |{sk_h} time (us) |{kh_h} TFLOPS |{be_h} cuDNN (us) | cuDNN TFLOPS | vs cuDNN |")
        lines.append(f"|---|---|{sk_s}---:|{kh_s}---:|{be_s}---:|---:|---:|")
        for r in rows:
            sk_c = f" {r['split_k']} |" if has_sk else ""
            kh_c = f" {_format_kernel_times(r)} |" if show_kernels else ""
            be_c = f" `{r.get('backend_engine') or 'heurA'}` |" if show_backend else ""
            if r.get("error"):
                lines.append(f"| {r['shape_id']} | `{_short_tile(r['tile'])}` |{sk_c} FAILED |{kh_c} - |{be_c} - | - | - |")
                continue
            cu = f"{r['cudnn_us']:.2f}" if r.get("cudnn_us") is not None else "-"
            ct = f"{r['cudnn_tflops']:.2f}" if r.get("cudnn_tflops") is not None else "-"
            sp = f"{r['cudnn_us'] / r['frost_us']:.2f}x" if r.get("cudnn_us") is not None else "-"
            lines.append(
                f"| {r['shape_id']} | `{_short_tile(r['tile'])}` |{sk_c} {r['frost_us']:.2f} |{kh_c} {r['frost_tflops']:.2f} |{be_c} {cu} | {ct} | {sp} |"
            )
        lines.append("")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    from benchmark_utils import BACKEND_ENGINE_HELP

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--ops",
        default="fprop,dgrad,wgrad",
        help="comma-separated subset of fprop,dgrad,wgrad (default: fprop,dgrad,wgrad)",
    )
    parser.add_argument(
        "--shapes",
        default="all",
        help="comma-separated shape_ids to run, or 'all' (default: all)",
    )
    parser.add_argument("--dtype", default="bf16", choices=("bf16",), help="operand dtype (default: bf16)")
    parser.add_argument("--warmup", type=int, default=10, help="warmup iterations (default: 10)")
    parser.add_argument("--iters", type=int, default=100, help="measured iterations (default: 100)")
    parser.add_argument(
        "--rotate-buffers",
        default="auto",
        metavar="N",
        help="independent tensor sets to rotate; 'auto' sizes pool > L2 (default: auto)",
    )
    parser.add_argument(
        "--bench-dir",
        type=Path,
        default=_SCRIPT_DIR,
        help=f"directory containing benchmark_conv*.py (default: {_SCRIPT_DIR})",
    )
    parser.add_argument(
        "--backend-engine",
        default=None,
        metavar="SPEC",
        help=f"{BACKEND_ENGINE_HELP}; overrides per-shape *_backend_engine in SHAPES",
    )
    parser.add_argument("--check-correctness", action="store_true", help="check each FROST config against cuDNN before timing")
    parser.add_argument("-o", "--output-dir", type=Path, default=None, help="optional directory to save results.json, summary.md, and raw logs")
    parser.add_argument("-v", "--verbose", action="store_true", help="accepted for compatibility (delegated benchmarks run with -v)")
    return parser


def main() -> int:
    args = _build_parser().parse_args()

    import torch
    from benchmark_utils import frost_conv_unsupported_reason, parse_backend_engine

    if not torch.cuda.is_available():
        print("No CUDA device is available.", file=sys.stderr)
        return 1
    reason = frost_conv_unsupported_reason()
    if reason is not None:
        print(reason, file=sys.stderr)
        return 1

    ops = [op.strip().lower() for op in args.ops.split(",") if op.strip()]
    for op in ops:
        if op not in ("fprop", "dgrad", "wgrad"):
            raise SystemExit(f"Unsupported op {op!r}; choose from fprop, dgrad, wgrad")

    if args.shapes.strip().lower() == "all":
        selected_shapes = list(SHAPES)
    else:
        by_id = {s.shape_id: s for s in SHAPES}
        wanted = [token.strip() for token in args.shapes.split(",") if token.strip()]
        unknown = [sid for sid in wanted if sid not in by_id]
        if unknown:
            raise SystemExit(f"Unknown shape_id(s): {', '.join(unknown)}")
        selected_shapes = [by_id[sid] for sid in wanted]

    # Validate CLI and per-shape backend_engine specs before starting any GPU work.
    try:
        parse_backend_engine(args.backend_engine)
        for spec in selected_shapes:
            for op in ops:
                parse_backend_engine(getattr(spec, f"{op}_backend_engine"))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    bench_dir = args.bench_dir.resolve()
    out_dir = args.output_dir.resolve() if args.output_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name()
    cc = torch.cuda.get_device_capability()
    meta = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gpu": f"{gpu_name} (sm{cc[0]}{cc[1]})",
        "bench_dir": str(bench_dir),
        "ops": ops,
        "dtype": args.dtype,
        "warmup": args.warmup,
        "iters": args.iters,
        "rotate_buffers": args.rotate_buffers,
        "backend_engine": args.backend_engine,
        "check_correctness": args.check_correctness,
    }
    print(f"=== FROST Conv Benchmark Suite — {meta['gpu']} ===", flush=True)
    print(f"  [warmup={args.warmup}, iters={args.iters}, rotate-buffers={args.rotate_buffers}, ops={','.join(ops)}]", flush=True)
    if args.backend_engine is not None:
        print(f"  [backend-engine override: {args.backend_engine}]", flush=True)
    print(f"  [delegating to {bench_dir}]", flush=True)

    results: dict[str, list[dict]] = {}
    status = 0

    for op in ops:
        rows: list[dict] = []
        log_file = (out_dir / f"{op}.log").open("w") if out_dir is not None else None
        try:
            op_shapes = []
            for spec in selected_shapes:
                if op == "dgrad" and (not spec.is_unit_stride or spec.dgrad_tile is None):
                    continue
                if op == "fprop" and spec.fprop_tile is None:
                    continue
                if op == "wgrad" and spec.wgrad_tile is None:
                    continue
                op_shapes.append(spec)

            print(f"\n--- Running conv_{op} ({len(op_shapes)} shapes) ---", flush=True)
            for idx, spec in enumerate(op_shapes, start=1):
                tile = getattr(spec, f"{op}_tile")
                backend_engine = _resolve_backend_engine(spec, op, args)
                sk_info = f" split_k={spec.wgrad_split_k}" if op == "wgrad" else ""
                be_info = f" backend={backend_engine}" if backend_engine is not None else ""
                print(f"  [{idx:02d}/{len(op_shapes):02d}] {spec.shape_id:6s} {_short_tile(tile)}{sk_info}{be_info} ...", end=" ", flush=True)
                try:
                    if op == "fprop":
                        rec = _bench_fprop(spec, bench_dir, args, log_file, backend_engine)
                    elif op == "dgrad":
                        rec = _bench_dgrad(spec, bench_dir, args, log_file, backend_engine)
                    else:
                        rec = _bench_wgrad(spec, bench_dir, args, log_file, backend_engine)
                    k_part = f" [{_format_kernel_times(rec)}]" if len(rec.get("frost_kernels") or []) > 1 else ""
                    print(f"{rec['frost_us']:.2f} us{k_part} ({rec['frost_tflops']:.2f} TFLOPS)", flush=True)
                except Exception as exc:
                    status = 1
                    msg = str(exc).splitlines()[-1][:160]
                    rec = {"shape_id": spec.shape_id, "tile": tile, "backend_engine": backend_engine, "error": msg}
                    if op == "wgrad":
                        rec["split_k"] = spec.wgrad_split_k
                    print(f"FAILED: {msg}", flush=True)
                rows.append(rec)
        finally:
            if log_file is not None:
                log_file.close()

        results[op] = rows
        print(_format_table(op, rows), flush=True)
        if out_dir is not None:
            (out_dir / "results.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2) + "\n")
            (out_dir / "summary.md").write_text(_format_markdown(results, meta))

    if out_dir is not None:
        print(f"\nSaved results to {out_dir}", flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
