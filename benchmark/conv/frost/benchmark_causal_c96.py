# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reproduce the CUDA 13 C96 Conv3D tables from https://github.com/NVIDIA/cudnn-frontend/pull/2089.

Run with an editable cuDNN frontend checkout, CUDA 13 PyTorch, Triton, NumPy
and a cu13 CuTe DSL with im2col. The original run used frontend fafa9cb,
DRIVE P2021 (68 SMs), torch 2.14.1+cu130, cuDNN 9.24.0.43 and DSL 4.9.0a0.
The merged commit a736a06 includes a subsequent dynamic geometry change.

    python benchmark/conv/frost/benchmark_causal_c96.py --check-only
    python benchmark/conv/frost/benchmark_causal_c96.py
    python benchmark/conv/frost/benchmark_causal_c96.py --rows 1 2 9 10 --batches 5 --batch-ms 100

The original Wan2.1 activations were external. Supply --inputs DIR containing
c96-01.pt through c96-12.pt (torch.save dictionaries with BF16 x, weight,
bias and history, None for frame 0). Otherwise each row uses fixed synthetic
values. Only the three table columns are specified in full by the PR.
Additional controls here are plain FROST and cuDNN, explicitly padded cuDNN
and PyTorch conv3d. All complete calls return NCDHW output and a new cache.
"""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

import numpy as np

# (current depth, spatial side, history depth, output channels), in table order.
ROWS = [(1 if h == 0 else 4, side * 96 // k, h, k) for side in (256, 512) for h in (0, 1, 2) for k in (96, 192)]
TABLE = ("cudnn", "frost", "c128")
ALTERNATIVES = ("cudnn", "c128", "plain_cudnn", "explicit_cudnn", "torch")


def inputs(row, directory):
    d, s, h, k = ROWS[row - 1]
    shapes = {"x": (1, 96, d, s, s), "weight": (k, 96, 3, 3, 3), "bias": (k,), "history": (1, 96, h, s, s) if h else None}
    if directory:
        data = torch.load(directory / f"c96-{row:02d}.pt", map_location="cpu", weights_only=True)
    else:
        torch.manual_seed(9600 + row)
        data = {key: torch.randn(shape, device="cuda", dtype=torch.bfloat16) if shape else None for key, shape in shapes.items()}
        data["weight"].mul_(0.02)
    for key, shape in shapes.items():
        value = data[key]
        if shape is None and value is None:
            continue
        if value is None or value.dtype != torch.bfloat16 or value.shape != shape:
            raise ValueError(f"Expected BF16 {key} of shape {shape}")
        data[key] = value.cuda()
    return tuple(data[key] for key in shapes)


def compact(tensor):
    return torch.empty_like(tensor, memory_format=torch.channels_last_3d).copy_(tensor)


def pad_channels(tensor):
    return torch.nn.functional.pad(tensor, (0, 0, 0, 0, 0, 0, 0, 32))


def build_plan(image, weight, output, pre, backend):
    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    x, w = g.tensor_like(image), g.tensor_like(weight)
    y = g.conv_fprop(x, w, pre_padding=(pre, 1, 1), post_padding=(0, 1, 1), stride=(1, 1, 1), dilation=(1, 1, 1))
    y.set_output(True).set_data_type(cudnn.data_type.BFLOAT16).set_dim(output.shape).set_stride(output.stride())
    g.validate()
    g.build_operation_graph()
    if backend:
        # Plan tags use backend knob numbers. The frontend enum has different integer values.
        small = weight.size(0) == 96
        kt = cudnn.knob_type
        knobs = {
            kt.TILEK: 3,
            kt.SPLIT_K_SLC: 1,
            kt.TILE_CGA_M: 8 if small else 2,
            kt.TILE_CGA_N: 1,
            kt.CTA_COUNT: 1,
            kt.STREAM_K: int(small),
            kt.TILE_M: 4,
            kt.TILE_N: 3 if small else 4,
        }
        g.create_execution_plan(73, knobs)
        index = 0
    else:
        g.create_execution_plans([cudnn.heur_mode.A])
        names = [g.get_plan_name_at_index(i).split("[")[0] for i in range(len(g.plans))]
        index = next((i for i, name in enumerate(names) if name in ("frost_conv", "frost_conv_fprop")), None)
        if index is None:
            raise RuntimeError(f"Missing FROST convolution plan in {names}")
    g.select_plan(index)
    g.check_support()
    g.build_plans()
    name = g.get_plan_name_at_index(index)
    if backend:
        suffix = "8_k28=1_k37=1_k38=1_k40=4_k41=3" if small else "2_k28=1_k37=1_k38=0_k40=4_k41=4"
        if not name.endswith("eng73_k13=3_k17=1_k27=" + suffix):
            raise RuntimeError(f"Unexpected engine-73 plan {name}")
    size = g.get_workspace_size()
    if size > 1 << 30:
        raise RuntimeError(f"{name} exceeds the 1 GiB workspace limit")
    workspace = torch.empty(max(1, size), device="cuda", dtype=torch.uint8)

    def execute(source, dest):
        g.execute({x: source, w: weight, y: dest}, workspace)
        return dest

    return execute, {"plan": name, "workspace_bytes": size}


def make_calls(row, directory):
    from causal_c96_layout import pack, unpack_bias

    d, s, h, k = ROWS[row - 1]
    x, weight, bias, history = inputs(row, directory)
    pre = 2 - h
    channel_bias = bias.view(1, k, 1, 1, 1)

    def join():
        return x if history is None else torch.cat((history, x), dim=2)

    def explicit():
        return torch.nn.functional.pad(join(), (0, 0, 0, 0, pre, 0))

    with torch.backends.cudnn.flags(allow_tf32=False):
        ref = torch.nn.functional.conv3d(explicit().float(), weight.float(), padding=(0, 1, 1)).bfloat16()
    expected = ref + channel_bias
    cache = x[:, :, -2:]

    def output():
        return torch.empty((1, k, d, s, s), dtype=x.dtype, device=x.device, memory_format=torch.channels_last_3d)

    packed = compact(weight)
    image = pack(x, history)
    prepared, complete, plans = {}, {}, {}

    def register(name, source, filt, padding, backend):
        dest = output()
        execute, plans[name] = build_plan(source, filt, dest, padding, backend)
        prepared[name] = lambda: execute(source, dest)
        return execute

    def tiled(execute):
        def call():
            saved = cache.clone()
            return unpack_bias(execute(pack(x, history), output()), bias), saved

        return call

    def plain(execute, assemble):
        def call():
            saved = cache.clone()
            result = execute(compact(assemble()), output())
            return result.add_(channel_bias).contiguous(), saved

        return call

    for name in ("cudnn", "frost"):
        execute = register(name, image, packed, pre, name == "cudnn")
        complete[name] = tiled(execute)
        complete["plain_" + name] = plain(execute, join)

    padded = register("c128", compact(pad_channels(join())), compact(pad_channels(weight)), pre, False)
    complete["c128"] = plain(padded, lambda: pad_channels(join()))
    direct = register("explicit_cudnn", compact(explicit()), packed, 0, True)
    complete["explicit_cudnn"] = plain(direct, explicit)

    def pytorch():
        saved = cache.clone()
        return torch.nn.functional.conv3d(explicit(), weight, padding=(0, 1, 1)).add_(channel_bias), saved

    complete["torch"] = pytorch
    return prepared, complete, plans, ref, expected, cache


def check(actual, expected):
    torch.testing.assert_close(actual.float(), expected.float(), atol=0.015625, rtol=0.015625)


def validate_and_capture(prepared, complete, ref, expected, cache):
    for call in prepared.values():
        check(call(), ref)
    replay = {}
    for name, call in complete.items():
        print(f"  checking {name}", flush=True)
        out, saved = call()
        check(out, expected)
        torch.testing.assert_close(saved, cache, atol=0, rtol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out, saved = call()
        out.fill_(float("nan"))
        saved.zero_()
        graph.replay()
        check(out, expected)
        torch.testing.assert_close(saved, cache, atol=0, rtol=0)
        replay[name] = graph.replay
    return replay


def elapsed_ms(call, repetitions):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repetitions):
        call()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / repetitions


def measure(calls, args):
    # Calibrate separately so the much slower C128 caller gets the same time budget.
    samples = {}
    for name, call in calls.items():
        for _ in range(5):
            call()
        count = max(1, round(args.batch_ms / elapsed_ms(call, 10)))
        samples[name] = {"iterations": count, "batches_ms": []}
    for i in range(args.batches):
        for name in (reversed(calls) if i % 2 else calls):
            entry = samples[name]
            entry["batches_ms"].append(elapsed_ms(calls[name], entry["iterations"]))
    for entry in samples.values():
        entry["median_ms"] = float(np.median(entry["batches_ms"]))
    return samples


def summarize(rows):
    rng = np.random.default_rng(96)
    summary = {}
    for mode in ("prepared", "complete", "replay"):
        # Independently resample rounds within each fixed row, preserving route pairing.
        ratios = {"cudnn": [], "c128": []}
        if mode != "prepared":
            ratios["best"] = []
        for row in rows:
            samples = row[mode]
            n = len(samples["frost"]["batches_ms"])
            indices = rng.integers(n, size=(10000, n))
            medians = {}
            for name, entry in samples.items():
                values = np.asarray(entry["batches_ms"])
                medians[name] = np.r_[entry["median_ms"], np.median(values[indices], axis=1)]
            if mode != "prepared":
                medians["best"] = np.minimum.reduce([medians[name] for name in ALTERNATIVES])
            for baseline in ratios:
                ratios[baseline].append(medians["frost"] / medians[baseline])
        summary[mode] = {}
        for baseline, values in ratios.items():
            means = np.exp(np.log(values).mean(axis=0))
            low, high = np.quantile(means[1:], [0.025, 0.975])
            summary[mode][baseline] = {"ratio": float(means[0]), "ci95": [float(low), float(high)]}
            print(f"{mode:9} C96 / {baseline:5}  {means[0]:.4f} [{low:.4f}, {high:.4f}]")
    if len(rows) == len(ROWS):
        result = summary["complete"]["best"]
        summary["complete_target_met"] = result["ratio"] <= 0.90 and result["ci95"][1] < 1
        print("Complete target met:", summary["complete_target_met"])
    return summary


def run_row(row, args):
    d, s, h, k = ROWS[row - 1]
    print(f"c96-{row:02d}  X=[1,96,{d},{s},{s}]  history={h}  K={k}")
    prepared, complete, plans, ref, expected, cache = make_calls(row, args.inputs)
    replay = validate_and_capture(prepared, complete, ref, expected, cache)
    result = dict(row=row, depth=d, side=s, history=h, k=k, plans=plans, validated=list(complete))
    if not args.check_only:
        for mode, calls in (("prepared", prepared), ("complete", complete), ("replay", replay)):
            result[mode] = measure(calls, args)
            scale, unit = (1000, "us") if mode == "prepared" else (1, "ms")
            backend, native, padded = [scale * result[mode][name]["median_ms"] for name in TABLE]
            print(
                f"  {mode:9} ({unit})  cuDNN {backend:.4f}  C96 {native:.4f}  C128 {padded:.4f}  C96/cuDNN {native/backend:.4f}  C96/C128 {native/padded:.4f}"
            )
            if mode != "prepared":
                best = min(ALTERNATIVES, key=lambda name: result[mode][name]["median_ms"])
                result[mode + "_best"] = best
    return result


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def run(args, directory):
    global cudnn, torch
    os.environ["CUDNN_FRONTEND_ENABLE_FROST_ENGINES"] = "1"
    import torch
    import cudnn
    from cutlass.base_dsl.version_info import CUDA_VERSION

    repo = Path(cudnn.__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "test/python/conv/frost/examples"))
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    metadata = {
        "frontend": cudnn.__file__,
        "revision": subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": cudnn.backend_version(),
        "cutlass": version("nvidia-cutlass-dsl"),
        "compiler": str(CUDA_VERSION),
        "triton": version("triton"),
        "device": str(props),
        "input_source": str(args.inputs.resolve()) if args.inputs else "synthetic",
    }
    print(json.dumps(metadata, indent=2))
    save(directory / "environment.json", metadata)
    if not torch.version.cuda.startswith("13.") or CUDA_VERSION.major != 13:
        raise RuntimeError("Both PyTorch and the loaded CuTe DSL compiler must use CUDA 13")
    if (props.major, props.minor) != (10, 0):
        raise RuntimeError(f"Expected an SM100 GPU, found {props}")
    if args.gpu is not None and props.name != args.gpu:
        raise RuntimeError(f"Expected {args.gpu}, found {props.name}")
    rows = []
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for row in args.rows:
            result = run_row(row, args)
            rows.append(result)
            save(directory / f"c96-{row:02d}.json", result)
    print(f"Validated {len(rows)} rows")
    if not args.check_only:
        save(directory / "summary.json", summarize(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, nargs="+", choices=range(1, 13), default=list(range(1, 13)))
    parser.add_argument("--batches", type=int, default=9)
    parser.add_argument("--batch-ms", type=float, default=200)
    parser.add_argument("--check-only", action="store_true", help="validate eager and captured calls without collecting timings")
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--gpu", help="optionally require an exact device name, e.g. 'NVIDIA B200' (default: any SM100 GPU)")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.batches < 1 or not 0 < args.batch_ms < math.inf or len(set(args.rows)) != len(args.rows):
        parser.error("Use positive batch settings and distinct rows")
    if args.worker:
        run(args, args.worker)
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    directory = Path(tempfile.mkdtemp(prefix=now.strftime("c96-%Y%m%dT%H%M%SZ-"), dir=args.output_dir)).resolve()
    print(f"Results in {directory}", flush=True)
    context = {
        "start": now.isoformat(),
        "hostname": socket.gethostname(),
        "slurm_job": os.getenv("SLURM_JOB_ID"),
        "cwd": os.getcwd(),
        "command": [sys.executable, *sys.argv],
        "python": sys.version,
    }
    save(directory / "context.json", context)
    code = 1
    try:
        with (directory / "gpu.txt").open("w") as gpu:
            subprocess.run(
                ["nvidia-smi", "--query-gpu=name,uuid,driver_version,clocks.sm,clocks.mem,power.limit,power.draw", "--format=csv"],
                stdout=gpu,
                stderr=subprocess.STDOUT,
                check=True,
            )
        # Tee the worker's file descriptors to include native diagnostics and preserve its status.
        with (
            subprocess.Popen(["tee", directory / "stdout.log"], stdin=subprocess.PIPE) as out,
            subprocess.Popen(["tee", directory / "stderr.log"], stdin=subprocess.PIPE, stdout=sys.stderr) as err,
        ):
            code = subprocess.call([sys.executable, "-u", *sys.argv, "--worker", directory], stdout=out.stdin, stderr=err.stdin)
            if code < 0:
                code = 128 - code
    finally:
        context.update(end=datetime.now(timezone.utc).isoformat(), exit_code=code)
        save(directory / "context.json", context)
        print(f"Exit {code}, results in {directory}")
    return code


if __name__ == "__main__":
    sys.exit(main())
