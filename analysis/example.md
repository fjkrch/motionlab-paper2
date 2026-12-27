# One mixed-mask Flow fit on a CPU

Run `python example.py` in a Python environment with NumPy and PyTorch. The script generates its own data, reads no archive and writes only to the console. The complete run took about 25 seconds with two CPU threads on Windows, Python 3.12.10, NumPy 2.5.5 and PyTorch 2.6.0+cpu.

## What to look for

The same trained network responds differently when its temporal radius changes. This run printed

```text
Training 2400 updates, seed 931501, a=0.8, p=0.2
r=1  Q+=2.366912  Q-=2.676217  Delta=-0.309305  Y=-11.646 pp
r=8  Q+=2.547642  Q-=2.514927  Delta=+0.032715  Y=+1.232 pp
Y8 - Y1 = +12.877 pp
```

The last line uses unrounded responses. At radius 1, the positive perturbation produces smoother outputs on average than the negative perturbation. At radius 8, the order reverses.

## How it works

1. **Fit once.** For seed 931501, draw length-32 Gaussian targets with covariance `0.8^|i-j|`. Train a two-block convolutional velocity field to predict `x-z` from `(1-t)z + tx` at uniform time `t`. Adam uses 64 sequences per update and a learning rate of 0.0015 for 1,600 updates, then 0.0006 for 800. Each shuffled group of 20 updates has four wide masks and 16 short masks. The entire batch and both blocks share the selected radius.
2. **Pair the four evaluations.** Transform the same 2,048 white vectors by the symmetric square roots of `I+H` and `I-H`. The entries of `H` are 0.05 at absolute lag 2, 0.30 at lag 3 and zero elsewhere. Both inputs have the same expected mean squared third difference. Run 32 Euler steps per input at each radius with the final weights held fixed.
3. **Measure the change.** Average the 29 squared third differences per output in double precision. The two means are `Q+` and `Q-`. Compute `Delta` as the mean paired difference and `Y = 100 × Delta / 2.656` in percentage points (pp). The denominator is the target's expected roughness.

## Scope and checks

This illustrative refit uses CPU arithmetic and non-fused Adam. Accelerator arithmetic, library versions and hardware can change the weights and responses. Here the 2,400 radii matched the original schedule exactly and the largest initial parameter discrepancy was below 3 × 10⁻⁸. A separate check using the archived trained weights reproduced all four archived mean scores within 3 × 10⁻⁸. These checks used slot 1 of `A_flow_conv_00`, rows 1 and 2 by the archive's zero-based index.

One training seed at one exposure illustrates the within-checkpoint comparison. The 2,048 pairs measure that fit's response. Estimating variation across training seeds requires the full study.
