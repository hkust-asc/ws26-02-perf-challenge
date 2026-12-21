# LegacyFlow — NumPy V1

## Approach
- Factorized pairwise scores into matrix multiplications.
- Implemented numerically stable, vectorized softmax.
- Used np.add.at for duplicate-safe scatter-add.
- Vectorized periodic reaction-diffusion using np.roll.

## Public results
- Smoke: PASS
- Public small: PASS
- Public medium: PASS
- Public bench: PASS
- Median benchmark: 270.56 ms (5 trials, slurm-cn02)

## AI usage
AI-assisted mathematical explanations, code review,
and debugging during implementation.
