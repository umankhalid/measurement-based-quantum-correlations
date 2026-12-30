"""
Checks the correctness of mbqc.py. Run:  python verify.py

  1. Definition        an independent, plain implementation of the formula
  2. Two-qubit states  exact solution for random mixed states
  3. Famous states     exact values worked out by hand
  4. Reference values  a state-discrimination state, approximate plotted values
  5. mode="max"        exact values for noisy maximally entangled states
  6. Two qutrits       random search over measurement bases
  7. Rare outcomes     weighted average and maximum for a classical mixture

The reported errors include floating-point and numerical optimisation error.
"""

import numpy as np
from scipy.linalg import eigh, sqrtm
from famous_states import state_discrimination
from mbqc import DISTANCES, disturbance, mbqc

PAULI = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]


def random_state(size, rng):
    G = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
    rho = G @ G.conj().T
    return rho / np.trace(rho).real


def random_basis(d, rng):
    return np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))[0]


def trace_out_A(rho, dA, dB):
    bras = [np.kron(np.eye(dA)[[i]], np.eye(dB)) for i in range(dA)]
    return sum(bra @ rho @ bra.T for bra in bras)


PLAIN_DISTANCES = {
    "trace": lambda r, s: np.trace(sqrtm((r - s) @ (r - s))).real / 2,
    "hellinger": lambda r, s: np.trace((sqrtm(r) - sqrtm(s)) @ (sqrtm(r) - sqrtm(s))).real,
    "hellinger-normalized": lambda r, s: np.linalg.norm(sqrtm(r) - sqrtm(s)) / np.sqrt(2),
    "bures": lambda r, s: np.sqrt(2 - 2 * np.trace(sqrtm(sqrtm(r) @ s @ sqrtm(r))).real),
    "hilbert-schmidt": lambda r, s: np.trace((r - s) @ (r - s)).real,
}


def plain_disturbance(rho, dA, dB, basis, D, mode):
    """Evaluate the definition with full projectors Pi_k (tensor) I."""
    before = trace_out_A(rho, dA, dB)
    outcomes = []
    for a in basis.T:
        projector = np.kron(np.outer(a, a.conj()), np.eye(dB))
        after = projector @ rho @ projector
        p = np.trace(after).real
        if p > 0:
            d = D(before, trace_out_A(after, dA, dB) / p)
            outcomes.append(p * d if mode == "average" else d)
    return sum(outcomes) if mode == "average" else max(outcomes)


# Let a, b be the Bloch vectors of A and B, T_ij = tr(rho s_i x s_j) and
# C = T - a b^T. Measuring A along the unit vector n gives
#     trace distance:   |C^T n| / 2
#     Hilbert-Schmidt:  |C^T n|^2 / (2 (1 - (a.n)^2))
# The maxima over n are a singular value and a generalised eigenvalue.


def exact_two_qubits(rho):
    I = np.eye(2)
    a = np.array([np.trace(rho @ np.kron(s, I)).real for s in PAULI])
    b = np.array([np.trace(rho @ np.kron(I, s)).real for s in PAULI])
    T = np.array([[np.trace(rho @ np.kron(s, t)).real for t in PAULI] for s in PAULI])
    C = T - np.outer(a, b)
    return {"trace": np.linalg.norm(C, 2) / 2,
            "hilbert-schmidt": eigh(C @ C.T, np.eye(3) - np.outer(a, a))[0][-1] / 2}


def pure_state(q):
    """Two-qudit pure state with Schmidt probabilities q."""
    psi = np.diag(np.sqrt(q)).ravel()
    return np.outer(psi, psi)


def bell_diagonal(c):
    return (np.eye(4) + sum(ci * np.kron(s, s) for ci, s in zip(c, PAULI))) / 4


def werner(m, x):
    I = np.eye(m * m)
    swap = I.reshape(m, m, m, m).transpose(0, 1, 3, 2).reshape(m * m, m * m)
    return (1 - x) / (m * (m + 1)) * (I + swap) + x / (m * (m - 1)) * (I - swap)


def isotropic(m, y):
    return ((1 - y) * np.eye(m * m) + (m * m * y - 1) * pure_state(np.ones(m) / m)) / (m * m - 1)


def main():
    rng = np.random.default_rng(0)
    all_passed = True

    def report(name, error, tolerance):
        nonlocal all_passed
        passed = bool(np.isfinite(error) and error < tolerance)
        all_passed = all_passed and passed
        print(f"  {'PASS' if passed else 'FAIL'}  {name}: largest error {error:.1e}")

    print("1. Definition: independent implementation, random states and bases")
    for name, D in PLAIN_DISTANCES.items():
        errors = []
        for dA, dB in [(2, 2), (2, 3), (3, 2), (3, 3), (4, 2)] * 4:
            rho, basis = random_state(dA * dB, rng), random_basis(dA, rng)
            for mode in ("average", "max"):
                expected = plain_disturbance(rho, dA, dB, basis, D, mode)
                actual = disturbance(rho, (dA, dB), basis, name, mode)
                errors.append(abs(expected - actual))
        report(name, np.max(errors), 1e-10)

    print("\n2. Exact solution for 30 random two-qubit mixed states")
    states = [random_state(4, rng) for _ in range(30)]
    for name in ("trace", "hilbert-schmidt"):
        report(name, max(abs(mbqc(rho, (2, 2), name)[0] - exact_two_qubits(rho)[name])
                         for rho in states), 1e-7)

    print("\n3. Famous states: exact values (Hilbert-Schmidt distance)")

    examples = []  # (name, state, dimension, exact value)
    for q in ([0.5, 0.5], [0.9, 0.1], [0.6, 0.3, 0.1]):
        exact = 1 - np.sum(np.square(q))
        examples.append((f"pure, Schmidt {q}", pure_state(q), len(q), exact))
    for c in ([1, -1, 1], [0.6, 0, 0], [0.5, -0.2, 0.1]):
        exact = max(np.abs(c)) ** 2 / 2
        examples.append((f"Bell-diagonal {c}", bell_diagonal(c), 2, exact))
    for m in (2, 3, 4):
        for x in (0, 0.8, 1):
            exact = (m - 2 * m * x - 1) ** 2 / (m * (m + 1) ** 2 * (m - 1))
            examples.append((f"Werner m={m}, x={x}", werner(m, x), m, exact))
    for m in (2, 3, 4):
        for y in (0, 0.5, 1):
            exact = (m * m * y - 1) ** 2 / (m * (m + 1) ** 2 * (m - 1))
            examples.append((f"isotropic m={m}, y={y}", isotropic(m, y), m, exact))

    print(f"  {'state':32}{'mbqc.py':>9}{'exact':>9}")
    errors = []
    for name, rho, m, exact in examples:
        value = mbqc(rho, (m, m), "hilbert-schmidt", n_starts=4)[0]
        errors.append(abs(value - exact))
        print(f"  {name:32}{value:9.4f}{exact:9.4f}")
    report("mbqc.py against exact", max(errors), 1e-7)

    print("\n4. State-discrimination state: approximate values from the reference curve")
    # These rounded readings of a plotted curve are approximate, not exact maxima.
    zeta = [0.2, 0.4, 0.6, 0.75, 0.9]
    reference = {"bures": [0.1403, 0.2720, 0.3764, 0.4099, 0.3416],
                 "trace": [0.1385, 0.2559, 0.3167, 0.2900, 0.1627],
                 "hellinger": [0.0230, 0.0859, 0.1684, 0.2039, 0.1573]}

    print(f"  {'zeta':22}" + "".join(f"{z:9.2f}" for z in zeta))
    for name, expected in reference.items():
        values = [mbqc(state_discrimination(z), (2, 2), name)[0] for z in zeta]
        print(f"  {name + ', mbqc.py':22}" + "".join(f"{v:9.4f}" for v in values))
        print(f"  {name + ', reference':22}" + "".join(f"{v:9.4f}" for v in expected))
        report(name, np.max(np.abs(np.subtract(values, expected))), 0.005)

    exact = [z * (1 - z**2) * np.sqrt((1 + z**2) / 2) for z in zeta]
    values = [mbqc(state_discrimination(z), (2, 2), "trace")[0] for z in zeta]
    report("trace, exact formula", np.max(np.abs(np.subtract(values, exact))), 1e-7)

    print('\n5. mode="max": maximally entangled states with white or depolarizing noise')
    # Depolarizing noise of strength p on both sides gives an isotropic state in which
    # the entangled part has weight (1-p)^2.
    errors_trace, errors_hs = [], []
    for m in (2, 3):
        for p in (0, 0.2, 0.5, 0.8):
            w = (1 - p) ** 2
            rho = w * pure_state(np.ones(m) / m) + (1 - w) * np.eye(m * m) / m**2
            trace = mbqc(rho, (m, m), "trace", mode="max", n_starts=10)[0]
            hs = mbqc(rho, (m, m), "hilbert-schmidt", mode="max", n_starts=10)[0]
            errors_trace.append(abs(trace - (1 - 1 / m) * w))
            errors_hs.append(abs(hs - (1 - 1 / m) * w**2))
    report("trace", max(errors_trace), 1e-7)
    report("hilbert-schmidt", max(errors_hs), 1e-7)

    print("\n6. Two qutrits: optimiser vs 3000 random bases")
    for name in DISTANCES:
        rho = random_state(9, rng)
        best_random = max(disturbance(rho, (3, 3), random_basis(3, rng), name) for _ in range(3000))
        value = mbqc(rho, (3, 3), name)[0]
        print(f"  {name:18} mbqc.py {value:.5f}   best random basis {best_random:.5f}")
        report(name, np.maximum(0, best_random - value), 1e-9)

    print("\n7. Rare outcomes: trace distance for a classical binary mixture")
    for p in (1e-2, 5e-7, 1e-10):
        rho = np.diag([1 - p, 0, 0, p])
        for mode, exact in (("average", 2 * p * (1 - p)), ("max", 1 - p)):
            value, basis = mbqc(rho, (2, 2), mode=mode, n_starts=4)
            fixed = plain_disturbance(rho, 2, 2, basis, PLAIN_DISTANCES["trace"], mode)
            report(f"{mode} p={p:g}", max(abs(value - exact), abs(fixed - exact)), 1e-12)

    print("\nAll checks passed." if all_passed else "\nSOME CHECKS FAILED.")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
