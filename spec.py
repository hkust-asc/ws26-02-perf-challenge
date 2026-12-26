"""
Deterministic test-case specifications and validation bounds for Operation LegacyFlow.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CaseSpec:
    name: str
    N: int
    D: int
    H: int
    W: int
    steps: int
    dt: float
    seed: int
    scale_p: float = 1.0
    scale_m: float = 0.5
    collision_mode: str = "uniform"  # "uniform" or "hotspot"
    description: str = ""


# Accuracy thresholds against the FP64 reference implementation
MAX_ABS_ERR = 1e-6
MAX_REL_ERR = 1e-5

# Allowed bounds for student-submitted adversarial ("Hack") test cases
HACK_BOUNDS = {
    "N": (1, 1024),
    "D": (1, 128),
    "H": (2, 512),
    "W": (2, 512),
    "steps": (0, 30),
    "dt": (0.0, 0.25),
    "max_abs_val": 1e3,
}

PUBLIC_CASES = [
    CaseSpec(
        name="smoke",
        N=16,
        D=8,
        H=16,
        W=16,
        steps=3,
        dt=0.05,
        seed=202601,
        collision_mode="hotspot",
        description="Tiny sanity check with duplicate coordinates",
    ),
    CaseSpec(
        name="public_small",
        N=128,
        D=24,
        H=96,
        W=96,
        steps=6,
        dt=0.05,
        seed=202602,
        collision_mode="uniform",
        description="Live-demo baseline case (runs in a few seconds on legacy_sim.py)",
    ),
    CaseSpec(
        name="public_medium",
        N=256,
        D=32,
        H=128,
        W=128,
        steps=10,
        dt=0.05,
        seed=202603,
        collision_mode="hotspot",
        description="Medium correctness test with collisions",
    ),
    CaseSpec(
        name="public_bench",
        N=1024,
        D=64,
        H=512,
        W=512,
        steps=20,
        dt=0.05,
        seed=202604,
        collision_mode="uniform",
        description="Public self-benchmark (CPU/GPU speed check)",
    ),
]


def generate_inputs(spec: CaseSpec, seed_offset: int = 0):
    rng = np.random.default_rng(spec.seed + seed_offset)
    P = rng.normal(0.0, spec.scale_p, size=(spec.N, spec.D)).astype(np.float64)
    M = rng.normal(0.0, spec.scale_m, size=(spec.D, spec.D)).astype(np.float64)
    grid = rng.uniform(-1.5, 1.5, size=(spec.H, spec.W)).astype(np.float64)

    if spec.collision_mode == "hotspot":
        hotspots_r = rng.integers(0, spec.H, size=max(1, min(6, spec.H)))
        hotspots_c = rng.integers(0, spec.W, size=max(1, min(6, spec.W)))
        idx = rng.integers(0, min(len(hotspots_r), len(hotspots_c)), size=spec.N)
        coords = np.stack([hotspots_r[idx], hotspots_c[idx]], axis=1).astype(np.int64)
    else:
        r = rng.integers(0, spec.H, size=spec.N, dtype=np.int64)
        c = rng.integers(0, spec.W, size=spec.N, dtype=np.int64)
        coords = np.stack([r, c], axis=1)

    return P, M, grid, coords, int(spec.steps), float(spec.dt)


def validate_inputs_for_hack(P, M, grid, coords, steps, dt):
    errors = []
    if P.ndim != 2 or M.ndim != 2 or grid.ndim != 2 or coords.ndim != 2:
        return ["All array inputs must be 2D."]
    N, D = P.shape
    H, W = grid.shape
    if M.shape != (D, D):
        errors.append(f"M shape {M.shape} != ({D}, {D})")
    if coords.shape != (N, 2):
        errors.append(f"coords shape {coords.shape} != ({N}, 2)")
    for name, val in [("N", N), ("D", D), ("H", H), ("W", W), ("steps", steps)]:
        lo, hi = HACK_BOUNDS[name]
        if not (lo <= val <= hi):
            errors.append(f"{name}={val} out of bounds [{lo}, {hi}]")
    dt_lo, dt_hi = HACK_BOUNDS["dt"]
    if not (dt_lo <= dt <= dt_hi) or not np.isfinite(dt):
        errors.append(f"dt={dt} out of bounds [{dt_lo}, {dt_hi}]")
    for arr_name, arr in [("P", P), ("M", M), ("grid", grid)]:
        if not np.all(np.isfinite(arr)):
            errors.append(f"{arr_name} contains NaN or Inf")
        elif arr.size and np.max(np.abs(arr)) > HACK_BOUNDS["max_abs_val"]:
            errors.append(f"{arr_name} exceeds max_abs_val {HACK_BOUNDS['max_abs_val']}")
    if coords.size > 0 and coords.shape == (N, 2):
        if np.min(coords[:, 0]) < 0 or np.max(coords[:, 0]) >= H:
            errors.append("coords row out of [0, H)")
        if np.min(coords[:, 1]) < 0 or np.max(coords[:, 1]) >= W:
            errors.append("coords col out of [0, W)")
    return errors


def check_accuracy(got_grid, got_energy, ref_grid, ref_energy):
    reasons = []
    if not isinstance(got_grid, np.ndarray) or not isinstance(got_energy, np.ndarray):
        return False, float("inf"), float("inf"), ["Outputs must be numpy.ndarray"]
    if got_grid.dtype != np.float64 or got_energy.dtype != np.float64:
        reasons.append("Both outputs must have dtype float64")
    if got_grid.shape != ref_grid.shape:
        reasons.append(f"grid shape {got_grid.shape} != {ref_grid.shape}")
    if got_energy.shape != ref_energy.shape:
        reasons.append(f"energy shape {got_energy.shape} != {ref_energy.shape}")
    if reasons:
        return False, float("inf"), float("inf"), reasons
    if not (np.all(np.isfinite(got_grid)) and np.all(np.isfinite(got_energy))):
        return False, float("inf"), float("inf"), ["Output contains NaN or Inf"]

    g_abs = float(np.max(np.abs(got_grid - ref_grid)))
    e_abs = float(np.max(np.abs(got_energy - ref_energy)))
    max_abs = max(g_abs, e_abs)

    g_rel = float(np.max(np.abs(got_grid - ref_grid) / np.maximum(np.abs(ref_grid), 1e-12)))
    e_rel = float(np.max(np.abs(got_energy - ref_energy) / np.maximum(np.abs(ref_energy), 1e-12)))
    max_rel = max(g_rel, e_rel)

    passed = bool(
        np.allclose(got_grid, ref_grid, rtol=MAX_REL_ERR, atol=MAX_ABS_ERR)
        and np.allclose(got_energy, ref_energy, rtol=MAX_REL_ERR, atol=MAX_ABS_ERR)
    )
    if not passed:
        reasons.append(
            f"accuracy exceeded tolerance (max_abs={max_abs:.3e}, max_rel={max_rel:.3e})"
        )
    return passed, max_abs, max_rel, reasons
