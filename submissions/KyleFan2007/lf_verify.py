"""Optional numerical checks and a synthetic wall-time benchmark.

From the repository root, on a compute node after running this folder's build.sh:
    python3 submissions/KyleFan2007/lf_verify.py [--stress] [--seed 123] [--fp64 | --double-grid]
Only imported by this command, never by the solver. No files or downloads needed
beyond the submitted build and public starter repository.
"""
import argparse
import importlib.util
import math
import json
import re
from pathlib import Path
import secrets
import statistics
import sys
from time import perf_counter_ns

sys.dont_write_bytecode = True
import numpy as np


def load_solver(fp64, double_grid):
    # Resolve relative to this script, not the starter's root solution.py.
    path = Path(__file__).resolve().with_name("solution.py")
    entry = importlib.util.spec_from_file_location("lf_candidate", path)
    candidate = importlib.util.module_from_spec(entry)
    entry.loader.exec_module(candidate)
    if double_grid:
        return candidate.solve_double_grid
    return candidate.solve_fp64 if fp64 else candidate.solve


def verify(label, got, expected, spec):
    ok, ma, mr, reasons = spec.check_accuracy(*got, *expected)
    if not ok:
        raise AssertionError(f"{label}: " + "; ".join(reasons))
    # Scale each error by its own allclose tolerance, in bounded chunks.
    worst = 0.0
    for test, ref in zip(got, expected):
        a, b = test.ravel(), ref.ravel()
        for i in range(0, b.size, 131072):
            x, y = a[i:i + 131072], b[i:i + 131072]
            tol = spec.MAX_ABS_ERR + spec.MAX_REL_ERR * np.abs(y)
            worst = max(worst, float(np.max(np.abs(x-y) / tol)))
    print(f"PASS {label:24} max_abs={ma:.3e} max_rel={mr:.3e} "
          f"worst/tolerance={worst:.3e}", flush=True)


def small_cases(spec):
    # Preserve Python scalar operation order by using legacy_sim on these.
    for i, shape in enumerate([
        (1, 1, 2, 2, 0), (2, 3, 2, 2, 3), (5, 7, 3, 13, 1),
        (17, 5, 17, 33, 7), (33, 9, 11, 65, 8), (65, 5, 9, 35, 0),
        (9, 11, 9, 29, 3), (31, 4, 5, 11, 30), (16, 8, 3, 17, 2),
        (3, 12, 19, 7, 5), (4, 3, 1, 1, 9),
    ]):
        n, d, h, w, steps = shape
        dt = 0.0 if i == 6 else (0.25 if i in (1, 7) else 0.05)
        case = spec.CaseSpec(f"small_{i}", n, d, h, w, steps, dt, 42000+i)
        data = spec.generate_inputs(case)
        p, m, grid, xy = data[:4]
        name = case.name
        if i == 2:
            name = "asymmetric_antidiagonal"
            m[:] = np.fliplr(np.diag(np.linspace(-1.0, 2.0, d)))
            xy[0], xy[1] = (0, 0), (h-1, w-1)
        if i == 5:
            name = "collisions_no_steps"
            xy[:] = (h-1, w-1)
        if i == 6:
            name = "zero_dt"
        if i == 7:
            name = "periodic_spikes"
            grid.fill(0)
            grid[0, 0], grid[-1, -1] = 999.0, -999.0
            xy[:] = (0, w-1)
        if i == 8:
            name = "cancelling_logits"
            p *= 180.0
            p[:, d//2:] = p[:, :d//2]
            m *= 120.0
            m[d//2:] = -m[:d//2]
        if i == 9:
            name = "zero_metric"
            m.fill(0.0)
            xy[:] = (0, 0)
        yield name, data
    # Large score terms nearly cancel. A negative initial cell exposes
    # errors from regrouping even in a float64 GEMM implementation.
    for offset in (0.015, 0.4):
        d = 128
        p = np.full((2, d), 7.0)
        p[1] *= -1
        m = np.full((d, d), 1e-12)
        m[:32], m[-32:] = 7.5, -7.5
        m[-1, -1] += offset * math.sqrt(d) / 49
        xy = np.array([[0, 0], [0, 1]], dtype=np.int64)
        grid = np.zeros((2, 2))
        import legacy_sim
        grid[0, 0] = -legacy_sim.solve(p, m, grid, xy, 0, 0.05)[1][0]
        yield f"score_cancel_{offset}", (p, m, grid, xy, 0, 0.05)


def numpy_reference(p, m, grid, xy, steps, dt):
    # Keep the host memory cost of attention O(ND + 256N).
    n, d = p.shape
    q = p @ m
    energy = np.empty(n, dtype=np.float64)
    for start in range(0, n, 256):
        rows = slice(start, start+256)
        logits = (q[rows] @ p.T) / math.sqrt(d)
        logits -= logits.max(axis=1, keepdims=True)
        np.exp(logits, out=logits)
        logits /= logits.sum(axis=1, keepdims=True)
        u = logits @ p
        energy[rows] = np.sum(u*u, axis=1)
    y = grid.copy()
    np.add.at(y, (xy[:, 0], xy[:, 1]), energy)
    for _ in range(steps):
        lap = (np.roll(y, 1, 0) + np.roll(y, -1, 0)
               + np.roll(y, 1, 1) + np.roll(y, -1, 1) - 4.0*y)
        y = y + dt*(0.2*lap - 0.1*np.tanh(y) + 0.05*np.sin(y))
    return y, energy


def normal_checks(solve, spec, legacy, root):
    with np.load(root/"tests"/"public_refs.npz", allow_pickle=False) as refs:
        for c in spec.PUBLIC_CASES:
            expected = refs[c.name+"__grid"], refs[c.name+"__energy"]
            verify(c.name, solve(*spec.generate_inputs(c)), expected, spec)
    for name, data in small_cases(spec):
        expected = legacy.solve(*data)
        verify(name, solve(*data), expected, spec)
    # At tiny dt, individual updates can round to zero in float32 even
    # when their cumulative effect is visible in the reference.
    case = spec.CaseSpec("tiny_dt", 136, 32, 721, 729, 160, 8.4e-8, 61319)
    data = spec.generate_inputs(case)
    data[2][6:9, 6:9] = 0.0
    data[2][7, 7] = 1.001
    verify(case.name, solve(*data), numpy_reference(*data), spec)
    for i, (n, d, h, w, t, ps, ms, mode) in enumerate([
        (2304, 48, 127, 133, 5, 0.15, 0.4, "uniform"),
        (2304, 48, 128, 257, 12, 1.0, 0.5, "hotspot"),
        (2371, 49, 59, 63, 3, 1.35, 0.85, "uniform"),
        (4096, 64, 256, 331, 0, 1.0, 0.5, "uniform"),
        (4096, 64, 491, 517, 17, 1.0, 0.5, "hotspot"),
        (4099, 65, 177, 193, 7, 0.45, 1.2, "uniform"),
        (257, 32, 721, 729, 13, 1.0, 0.5, "hotspot"),
        (264, 40, 729, 724, 66, 1.0, 0.5, "uniform"),
    ]):
        c = spec.CaseSpec(f"numpy_{i}_{n}x{d}", n, d, h, w, t, 0.05, 20100+i,
                          scale_p=ps, scale_m=ms, collision_mode=mode)
        data = spec.generate_inputs(c)
        expected = numpy_reference(*data)
        verify(c.name, solve(*data), expected, spec)


def torch_reference(data, torch):
    # Independent, unoptimized CUDA FP64 reference. ~40 MiB per logits slab at
    # N=10240, plus softmax output and linear workspace. Never time this path.
    p, m, y, xy = [torch.from_numpy(a).to("cuda") for a in data[:4]]
    steps, dt = data[4:]
    n, d = p.shape
    q = p @ m
    energy = torch.empty(n, device="cuda", dtype=torch.float64)
    for start in range(0, n, 512):
        rows = slice(start, start+512)
        logits = (q[rows] @ p.T) / math.sqrt(d)
        u = torch.softmax(logits, dim=1) @ p
        energy[rows] = (u*u).sum(dim=1)
    y.index_put_((xy[:, 0], xy[:, 1]), energy, accumulate=True)
    for _ in range(steps):
        lap = (torch.roll(y, 1, 0) + torch.roll(y, -1, 0)
               + torch.roll(y, 1, 1) + torch.roll(y, -1, 1) - 4.0*y)
        y = y + dt*(0.2*lap - 0.1*torch.tanh(y) + 0.05*torch.sin(y))
    return y.cpu().numpy(), energy.cpu().numpy()


def benchmark(solve, spec, seed):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("--stress needs the PyTorch CUDA module and a GPU")
    print(f"SYNTHETIC PROXY ONLY | GPU={torch.cuda.get_device_name(0)} | seed={seed}")
    # Representative dimensions published in docs/story/facts.json.
    # The distributions, dt and seeds here are our own test settings.
    facts = json.loads(Path("docs/story/facts.json").read_text(encoding="utf-8"))
    published = facts["hardware"]["hidden_bench_shapes"]
    shapes = []
    for name in ("attention", "diffusion", "hotspot"):
        values = dict(re.findall(r"(N|D|H|W|steps)=(\d+)", published[name]))
        dims = [int(values[k]) for k in ("N", "D", "H", "W", "steps")]
        shapes.append((name, *dims, "hotspot" if name == "hotspot" else "uniform"))
    totals = []
    for trial in range(4):
        times = []
        for i, (name, n, d, h, w, t, mode) in enumerate(shapes):
            c = spec.CaseSpec(name, n, d, h, w, t, 0.05, seed + 3*trial + i,
                              collision_mode=mode)
            data = spec.generate_inputs(c)
            with torch.inference_mode():
                expected = torch_reference(data, torch)
            torch.cuda.synchronize()
            t0 = perf_counter_ns()
            got = solve(*data)
            torch.cuda.synchronize()
            ms = (perf_counter_ns() - t0)*1e-6
            verify(f"proxy_{trial}_{name}", got, expected, spec)
            times.append(ms)
            del expected, got, data
        if trial:
            totals.append(sum(times))
            print(f"Trial {trial} | attention={times[0]:.3f} ms "
                  f"diffusion={times[1]:.3f} ms hotspot={times[2]:.3f} ms "
                  f"sum={sum(times):.3f} ms", flush=True)
        else:
            print("Proxy warmup checked; excluded from timings.", flush=True)
    print(f"Median of three synthetic totals = {statistics.median(totals):.3f} ms "
          "(not an official score).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress", action="store_true",
                        help="also compare and time three synthetic workload suites")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--double-grid", action="store_true",
                         help="keep the stencil in FP64 while retaining mixed attention")
    variant.add_argument("--fp64", action="store_true",
                        help="check and time the dedicated solve_fp64 baseline")
    parser.add_argument("--seed", type=int, help="reproducible nonnegative stress seed")
    args = parser.parse_args()
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    root = Path.cwd()
    if not (root/"spec.py").is_file() or not (root/"tests"/"public_refs.npz").is_file():
        parser.error("Run this command from the repository root.")
    sys.path.append(str(root))
    import legacy_sim
    import spec
    solve = load_solver(args.fp64, args.double_grid)
    print(f"Testing {solve.__name__}", flush=True)
    normal_checks(solve, spec, legacy_sim, root)
    if args.stress:
        benchmark(solve, spec, secrets.randbits(32) if args.seed is None else args.seed)
    print("All requested comparisons passed.")


if __name__ == "__main__":
    main()
