# Measurement-based quantum correlations (MbQC)

How much does the conditional state of B change when A is measured? This
Python implementation finds a projective measurement that maximises the change.
It accepts pure or mixed bipartite density matrices, including unequal subsystem
dimensions. MbQC can detect classical correlations as well as entanglement.

## Quick start

Run these commands in the directory containing `mbqc.py`. The examples and tests
have been run with Python 3.12 and 3.14.

```bash
python -m pip install -r requirements.txt
python example.py
python -m pytest -q
python verify.py
python famous_states.py
```

NumPy and SciPy are required for the metric. Matplotlib generates the example
figure, and pytest runs the tests. On Windows, `py` can replace `python`.

```python
import numpy as np
from mbqc import disturbance, mbqc

bell = np.outer([1, 0, 0, 1], [1, 0, 0, 1]) / 2
value, basis = mbqc(bell, dims=(2, 2), distance="trace")
print(round(value, 6))  # 0.5
assert np.isclose(value, disturbance(bell, (2, 2), basis))
```

Supply `rho` in A tensor B order, with shape `(dA*dB, dA*dB)`. It must be
Hermitian, positive semidefinite and have trace one. The columns of `basis`
are the orthonormal measurement vectors on the selected subsystem.

## Two choices of maximum

For an orthonormal basis $U$ with columns $a_k$, the outcome probability $p_k$
and conditional state $\rho_B^k$ satisfy

```math
p_k\rho_B^k = \langle a_k|\rho_{AB}|a_k\rangle,\qquad
\rho_B = \operatorname{Tr}_A(\rho_{AB}).
```

`mode="average"` (default) maximises the probability-weighted sum for a
**single common basis**. `mode="max"` finds the largest change from any
one possible outcome.

```math
Q_D = \max_U \sum_{k:p_k>0} p_k D(\rho_B,\rho_B^k),\qquad
C_D = \sup_{U,k:p_k>0} D(\rho_B,\rho_B^k).
```

For example, take a classical mixture of $|00\rangle$ and $|11\rangle$
with weights 0.99 and 0.01. In the computational basis, the rare outcome
changes the state of B by trace distance 0.99. The weighted average is 0.0198.

```python
rho = np.diag([0.99, 0, 0, 0.01])
average, _ = mbqc(rho, (2, 2), mode="average")  # 0.0198
maximum, _ = mbqc(rho, (2, 2), mode="max")      # 0.99
```

Use `measured="B"` to measure B and compute the change on A. The input stays
in A tensor B order. For a fixed basis, `measure_A` returns probabilities and
unnormalised blocks, and `disturbance` evaluates the objective directly.
Both helpers measure the first subsystem.

## When is MbQC zero?

For every distance and both modes, MbQC is zero **if and only if** the state is a
product, $\rho_{AB}=\rho_A\otimes\rho_B$. If no measurement on A changes B, then
$\langle a|\rho_{AB}|a\rangle=\langle a|\rho_A|a\rangle\,\rho_B$ for every ket
$|a\rangle$, which fixes $\rho_{AB}$ completely. Separable and purely classical
correlations therefore give a nonzero value.

Near a product state the average goes to zero smoothly. The `"max"` mode does not:
a very rare outcome can still change B completely, so tiny errors in `rho` can
matter there.

## Distance conventions

Write $H_2=\operatorname{tr}[(\sqrt{\rho}-\sqrt{\sigma})^2]$.

| `distance` | $D(\rho,\sigma)$ |
|---|---|
| `"trace"` (default) | $\tfrac12\operatorname{tr}\lvert\rho-\sigma\rvert$ |
| `"hellinger"` | $H_2$ |
| `"hellinger-normalized"` | $\sqrt{H_2/2}$ |
| `"bures"` | $\sqrt{2-2\operatorname{tr}\sqrt{\sqrt{\rho}\sigma\sqrt{\rho}}}$ |
| `"hilbert-schmidt"` | $\operatorname{tr}[(\rho-\sigma)^2]$ |

The squared Hilbert–Schmidt distance can increase under noise on the unmeasured
subsystem; the other distances cannot. Each distance is applied to individual
outcomes before averaging.

## How the maximum is found

- **Analytic cases.** For `mode="average"` the code solves a three-dimensional
  eigenvalue problem for two-qubit trace distance and for squared
  Hilbert–Schmidt distance whenever the measured subsystem is a qubit.
  These solutions are global up to floating-point accuracy.
- **Other averages.** A qubit basis uses two angles on the Bloch sphere.
  Higher dimensions use complex QR decomposition. The numerical search
  starts from the measured marginal's eigenbasis and random bases.
- **Maximum outcome.** Every unit vector can be completed to a basis. The
  search therefore optimises one vector on the support of the measured
  marginal. Rescaling by the inverse square root of that marginal helps
  resolve rare outcomes. The returned basis is always scored in full.

Numerical searches use BFGS on the negative objective and keep the best
measurement evaluated. The result is an attainable lower bound up to
roundoff. **A global maximum is not guaranteed in the numerical cases.**
For a result you intend to report, increase `n_starts` (default 50), try
several `seed` values (default 0), and compare the values. Different bases
can attain the same maximum.

Calculations use double precision. Probabilities at or below
`P_MIN = 16 * np.finfo(float).eps` (about $3.6\times10^{-15}$) are treated
as zero. Eigenvalues at the numerical noise level are also filtered when
factoring a state. Results for very rare outcomes can be sensitive to
roundoff in the supplied matrix, especially in `mode="max"`.

## Examples and verification

`python famous_states.py` prints a table and writes `famous_states.png` in
the current directory. It evaluates eight families at 37 parameter values
using the four original distance conventions in average mode.

![Average MbQC for eight families of quantum states](famous_states.png)

The Werner state has trace-distance MbQC $p/2$, including in the separable
region $0<p\leq1/3$. For the isotropic qutrit state all four curves vanish
at $F=1/9$, where the state is maximally mixed.

`python -m pytest -q` checks the returned bases, rare and impossible outcomes,
local unitary invariance, input validation, subsystem order and qubit grid
searches. `python verify.py` also compares both modes with explicit projectors,
checks analytic formulas for random and named states, and compares qutrit
results against 3,000 random bases per distance. It returns a nonzero exit
status if a check fails.

The state-discrimination reference values were read from a plotted curve and are approximate.
The largest observed discrepancy was about 0.0021 for squared Hellinger.
The separate exact trace-distance check uses
$\zeta(1-\zeta^2)\sqrt{(1+\zeta^2)/2}$.

## License

MIT, see [LICENSE](LICENSE).
