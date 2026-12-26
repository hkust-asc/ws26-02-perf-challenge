#!/usr/bin/env python3
"""
Public Evaluation & Benchmark Harness for Operation LegacyFlow.

Usage:
  python3 eval.py                                # Check all public cases + benchmark public_bench
  python3 eval.py --suite demo                   # Run only smoke + public_small (for slow baseline demo)
  python3 eval.py --solution my_sol.py           # Evaluate a custom solution file
  python3 eval.py --verify-hack hack.npz --solution target.py
"""

import argparse
import importlib.util
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import legacy_sim
from spec import PUBLIC_CASES, check_accuracy, generate_inputs, validate_inputs_for_hack


def load_solution_module(path: Path):
    spec = importlib.util.spec_from_file_location("contestant_solution", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(module)
    if not hasattr(module, "solve"):
        raise AttributeError(f"{path} must define a `solve(P, M, grid, coords, steps, dt)` function.")
    return module


def maybe_run_build(solution_dir: Path, skip_build: bool):
    build_script = solution_dir / "build.sh"
    if skip_build or not build_script.exists():
        return
    print(f"[build] Running {build_script} ...")
    subprocess.run(["bash", str(build_script)], cwd=str(solution_dir), check=True)


def load_public_refs(ref_path: Path):
    if not ref_path.exists():
        return {}
    data = np.load(ref_path)
    refs = {}
    for case in PUBLIC_CASES:
        gk = f"{case.name}__grid"
        ek = f"{case.name}__energy"
        if gk in data and ek in data:
            refs[case.name] = (data[gk], data[ek])
    return refs


def maybe_cuda_sync():
    for mod_name in ("torch", "cupy"):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        try:
            if mod_name == "torch" and mod.cuda.is_available():
                mod.cuda.synchronize()
            elif mod_name == "cupy":
                mod.cuda.Stream.null.synchronize()
        except Exception:
            pass


def verify_hack_case(hack_path: Path, solve_fn):
    try:
        with np.load(hack_path, allow_pickle=False) as data:
            P, M, grid, coords = (data[key] for key in ("P", "M", "grid", "coords"))
            if any(array.dtype != np.float64 for array in (P, M, grid)) or coords.dtype != np.int64:
                raise ValueError("Expected float64 P, M, grid and int64 coords")
            steps, dt = data["steps"].item(), data["dt"].item()
            if type(steps) is not int or type(dt) not in (float, int):
                raise ValueError("Expected integer steps and numeric dt")
    except (OSError, KeyError, TypeError, ValueError, EOFError) as exc:
        print(f"[HACK INVALID] {exc}")
        return 2

    errs = validate_inputs_for_hack(P, M, grid, coords, steps, dt)
    if errs:
        print("[HACK INVALID] Case violates allowed bounds:")
        for e in errs:
            print(f"  - {e}")
        return 2

    print(f"[HACK VALID] Shape: N={P.shape[0]}, D={P.shape[1]}, H={grid.shape[0]}, W={grid.shape[1]}, steps={steps}, dt={dt}")
    print("[HACK] Computing exact baseline reference via legacy_sim.py (may take a moment for large N)...")
    ref_grid, ref_energy = legacy_sim.solve(P.copy(), M.copy(), grid.copy(), coords.copy(), steps, dt)

    t0 = time.perf_counter()
    try:
        got_grid, got_energy = solve_fn(P.copy(), M.copy(), grid.copy(), coords.copy(), steps, dt)
        maybe_cuda_sync()
    except Exception as exc:
        print(f"[HACK SUCCEEDED] Target raised exception: {exc!r}")
        return 0
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    ok, max_abs, max_rel, reasons = check_accuracy(got_grid, got_energy, ref_grid, ref_energy)
    if ok:
        print(f"[HACK DEFENDED] Target PASSED ({elapsed_ms:.2f} ms, max_abs={max_abs:.2e}, max_rel={max_rel:.2e})")
        return 1
    print(f"[HACK SUCCEEDED] Target FAILED accuracy: {'; '.join(reasons)}")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Operation LegacyFlow Public Evaluator")
    parser.add_argument("--solution", type=Path, default=Path("solution.py"), help="Path to solution.py")
    parser.add_argument(
        "--suite",
        choices=["demo", "public"],
        default="public",
        help="`demo` runs smoke + public_small (baseline-friendly); `public` runs all 4 public cases + benchmark.",
    )
    parser.add_argument("--trials", type=int, default=3, help="Number of timed benchmark trials on public_bench")
    parser.add_argument("--refs", type=Path, default=Path("tests/public_refs.npz"), help="Precomputed public reference outputs")
    parser.add_argument("--skip-build", action="store_true", help="Skip running build.sh")
    parser.add_argument("--verify-hack", type=Path, default=None, help="Verify a custom .npz adversarial case against --solution")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")

    sol_path = args.solution.resolve()
    maybe_run_build(sol_path.parent, args.skip_build)
    mod = load_solution_module(sol_path)
    solve_fn = mod.solve

    if args.verify_hack is not None:
        sys.exit(verify_hack_case(args.verify_hack, solve_fn))

    refs = load_public_refs(args.refs)
    selected = PUBLIC_CASES[:2] if args.suite == "demo" else PUBLIC_CASES

    print(f"=== Operation LegacyFlow Evaluator | solution={args.solution} | suite={args.suite} ===")
    print(f"{'Case':<15} {'Shape (N,D,H,W,T)':<24} {'Status':<8} {'Time (ms)':>11} {'MaxAbs':>10} {'MaxRel':>10}")
    print("-" * 86)

    all_ok = True
    for case in selected:
        P, M, grid, coords, steps, dt = generate_inputs(case, seed_offset=0)
        if case.name in refs:
            ref_grid, ref_energy = refs[case.name]
        elif case.name in ("smoke", "public_small"):
            ref_grid, ref_energy = legacy_sim.solve(P.copy(), M.copy(), grid.copy(), coords.copy(), steps, dt)
        else:
            raise RuntimeError(
                f"Missing reference file {args.refs} for case '{case.name}'. "
                "Ask instructor to generate tests/public_refs.npz."
            )

        t0 = time.perf_counter()
        try:
            got_grid, got_energy = solve_fn(P.copy(), M.copy(), grid.copy(), coords.copy(), steps, dt)
            maybe_cuda_sync()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            ok, max_abs, max_rel, reasons = check_accuracy(got_grid, got_energy, ref_grid, ref_energy)
        except Exception as exc:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            ok, max_abs, max_rel, reasons = False, float("inf"), float("inf"), [repr(exc)]

        shape_str = f"({case.N},{case.D},{case.H},{case.W},{case.steps})"
        status = "PASS" if ok else "FAIL"
        print(f"{case.name:<15} {shape_str:<24} {status:<8} {dt_ms:>11.2f} {max_abs:>10.2e} {max_rel:>10.2e}")
        if not ok:
            all_ok = False
            for r in reasons:
                print(f"    -> {r}")

    if not all_ok:
        print("\n[RESULT] FAILED correctness checks. Fix accuracy before benchmarking.")
        sys.exit(1)

    if args.suite == "public":
        bench_case = PUBLIC_CASES[-1]
        print(f"\n=== Steady-State Benchmark on `{bench_case.name}` (1 separate warmup + {args.trials} distinct seeded runs) ===")
        w_inputs = generate_inputs(bench_case, seed_offset=9999)
        _ = solve_fn(*w_inputs)
        maybe_cuda_sync()

        times_ms = []
        for trial in range(args.trials):
            t_inputs = generate_inputs(bench_case, seed_offset=100 + trial)
            t0 = time.perf_counter()
            out_g, out_e = solve_fn(*t_inputs)
            maybe_cuda_sync()
            elapsed = (time.perf_counter() - t0) * 1000.0
            if not (np.all(np.isfinite(out_g)) and np.all(np.isfinite(out_e))):
                print(f"[RESULT] FAIL: Trial {trial + 1} produced NaN/Inf.")
                sys.exit(1)
            times_ms.append(elapsed)
            print(f"  Trial {trial + 1}: {elapsed:.2f} ms")

        med_ms = statistics.median(times_ms)
        print(f"\n[PUBLIC SCORE] Median wall time on `public_bench`: {med_ms:.2f} ms")
        print("  (Official leaderboard ranking runs on the hidden large suite on 1x Tesla V100-32GB via Slurm.)")
    else:
        print("\n[DEMO COMPLETE] All selected checks passed.")


if __name__ == "__main__":
    main()
