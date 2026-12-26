# 0ash-0 – LegacyFlow

- **Stack:** `python/3.12-sci`
- **Approach:** Replaced nested Python loops in `legacy_sim.solve` with vectorized NumPy `float64` operations (matrix-multiply attention, `np.add.at` scatter-add, and `np.roll` periodic 5-point stencil for reaction-diffusion).
- **Public results (`v100_pcie`, `eval.py --suite public --trials 5`):**
  - `smoke`, `public_small`, `public_medium`, `public_bench`: all PASS (max abs `5.68e-14`, max rel `5.86e-13`)
  - `public_bench` median wall time: 243.56 ms
- **Notes:** Tested edge cases via Slurm public suite.
