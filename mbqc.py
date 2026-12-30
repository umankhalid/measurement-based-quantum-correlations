"""
Measurement-based quantum correlations (MbQC) of a bipartite state rho_AB.

Idea: measure A in an orthonormal basis {|a_k>}. If A and B are correlated, the
state of B changes. MbQC is the size of that change for the most disturbing basis:

    average:  Q(rho) = max_{basis} sum_k p_k D(rho_B, rho_B^k)
    max:      C(rho) = max_{basis} max_k     D(rho_B, rho_B^k)

    p_k      probability of outcome k
    rho_B    state of B before the measurement
    rho_B^k  state of B after outcome k
    D        a distance between density matrices
"""

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize

# Numerical zero for unit-trace matrices in double precision.
P_MIN = 16 * np.finfo(float).eps


# ---------------------------------------------------------------- distances

def sqrtm_psd(rho):
    """Square root of a positive semidefinite matrix."""
    values, vectors = np.linalg.eigh(rho)
    # Zero eigenvalues come out as ~1e-17, whose square root (~1e-8) is large
    # enough to spoil the optimiser's numerical gradients. Set them to zero.
    values[values < np.finfo(float).eps * len(rho) * values[-1]] = 0
    return (vectors * np.sqrt(values)) @ vectors.conj().T


def trace_distance(rho, sigma):
    """(1/2) tr|rho - sigma|"""
    return 0.5 * np.abs(np.linalg.eigvalsh(rho - sigma)).sum()


def hellinger_distance(rho, sigma):
    """tr (sqrt(rho) - sqrt(sigma))^2"""
    return np.sum(np.abs(sqrtm_psd(rho) - sqrtm_psd(sigma)) ** 2)


def normalized_hellinger_distance(rho, sigma):
    """sqrt( tr (sqrt(rho) - sqrt(sigma))^2 / 2 ), which lies between 0 and 1"""
    return np.sqrt(hellinger_distance(rho, sigma) / 2)


def bures_distance(rho, sigma):
    """sqrt(2 - 2 F), with F = tr sqrt( sqrt(rho) sigma sqrt(rho) )"""
    # Equivalent minimum over unitaries W of ||sqrt(rho) - sqrt(sigma) W||_F.
    # This avoids subtracting two nearly equal numbers when F is close to 1.
    r, s = sqrtm_psd(rho), sqrtm_psd(sigma)
    u, _, vh = np.linalg.svd(s @ r)
    return np.linalg.norm(r - s @ (u @ vh))


def hilbert_schmidt_distance(rho, sigma):
    """tr (rho - sigma)^2, i.e. the squared Hilbert-Schmidt norm"""
    return np.sum(np.abs(rho - sigma) ** 2)


DISTANCES = {
    "trace": trace_distance,
    "hellinger": hellinger_distance,
    "hellinger-normalized": normalized_hellinger_distance,
    "bures": bures_distance,
    "hilbert-schmidt": hilbert_schmidt_distance,
}


# -------------------------------------------------------------- measurement

def measure_A(rho, dims, basis):
    """
    Measure A in the orthonormal basis given by the columns of `basis`.

    Returns the probabilities p_k and the unnormalised states p_k * rho_B^k.
    """
    _, factor = _prepare_state(rho, dims)
    basis = _check_basis(basis, dims[0])
    return _measure(factor, dims, basis)


def _measure(factor, dims, basis):
    dA, dB = dims
    # rho = L L^dagger. Form <a_k|L first so that even a rare outcome
    # produces a positive block instead of a difference of large terms.
    projected = basis.conj().T @ factor.reshape(dA, -1)
    projected = projected.reshape(basis.shape[1], dB, -1)
    unnormalised = projected @ projected.conj().swapaxes(1, 2)
    probabilities = np.trace(unnormalised, axis1=1, axis2=2).real
    return probabilities, unnormalised


def disturbance(rho, dims, basis, distance="trace", mode="average"):
    """How much measuring A in one given basis disturbs B (no optimisation)."""
    _check_options(distance, mode, "A")
    rho, factor = _prepare_state(rho, dims)
    basis = _check_basis(basis, dims[0])
    rho_A, rho_B = _marginals(rho, dims)
    if _is_product(rho, rho_A, rho_B):
        return 0.0
    return _score(factor, dims, basis, rho_B, DISTANCES[distance], mode)


def _marginals(rho, dims):
    blocks = rho.reshape(*dims, *dims)
    return np.trace(blocks, axis1=1, axis2=3), np.trace(blocks, axis1=0, axis2=2)


def _is_product(rho, rho_A, rho_B):
    # Avoid magnifying roundoff in an uncorrelated state by dividing by a
    # very small outcome probability in max mode.
    return np.linalg.norm(rho - np.kron(rho_A, rho_B)) <= P_MIN


def _score(factor, dims, basis, rho_B, D, mode):
    probabilities, blocks = _measure(factor, dims, basis)
    outcomes = ((p, D(rho_B, block / p))
                for p, block in zip(probabilities, blocks) if p > P_MIN)
    if mode == "average":
        return sum(p * d for p, d in outcomes)
    # During the single-ket search a trial can lie in the numerical kernel.
    return max((d for _, d in outcomes), default=0.0)


# ------------------------------------------------------------- optimisation

def basis_from_parameters(x, d):
    """Turn 2 d^2 real numbers into an orthonormal basis (columns), using QR."""
    real, imag = x.reshape(2, d, d)
    return np.linalg.qr(real + 1j * imag)[0]


def _qubit_basis(blocks, rho_B, distance):
    """Global optimum for average squared HS (2 x d) or trace (2 x 2)."""
    # S_i = Tr_A[(Pauli_i x I) rho]. For a measurement along n, the
    # conditional shifts are +/- sum_i n_i C_i / (1 +/- a.n).
    S = np.array([blocks[0, :, 1, :] + blocks[1, :, 0, :],
                  1j * (blocks[0, :, 1, :] - blocks[1, :, 0, :]),
                  blocks[0, :, 0, :] - blocks[1, :, 1, :]])
    a = np.trace(S, axis1=1, axis2=2).real
    C = (S - a[:, None, None] * rho_B).reshape(3, -1)
    G = (C @ C.conj().T).real
    # Average HS = n.T G n / (1 - (a.n)^2).
    # For a qubit B, average trace distance = sqrt(n.T G n / 2).
    metric = np.eye(3) - np.outer(a, a) if distance == "hilbert-schmidt" else None
    x, y, z = eigh(G, metric)[1][:, -1]
    return np.linalg.eigh([[z, x - 1j * y], [x + 1j * y, -z]])[1]


def _search(score, starts):
    """Maximise a nonnegative score, retaining every unrefined candidate too."""
    values = [score(x) for x in starts]
    best = starts[np.argmax(values)]
    best_value = max(values)
    # Use relative accuracy for weak correlations. An absolute gradient
    # tolerance can stop BFGS at its starting point when the score is small.
    scale = max(best_value, 1e-7)

    def cost(x):
        nonlocal best, best_value
        value = score(x)
        # A line search can stop at a cusp. Keep the strongest measurement
        # actually evaluated, including trials before a stalled step.
        if np.isfinite(value) and value > best_value:
            best, best_value = x.copy(), value
        return -value / scale

    for x in starts:
        minimize(cost, x, method="BFGS")
    return best


def _average_basis(score, eigenbasis, n_starts, rng):
    """Search full measurement bases starting with the marginal eigenbasis."""
    d = len(eigenbasis)
    if d == 2:
        # Two angles cover the Bloch sphere. Column phases do not affect
        # the projectors, and the second ket is fixed by orthogonality.
        def basis(x):
            t, phi = x
            c, s, phase = np.cos(t), np.sin(t), np.exp(1j * phi)
            return np.array([[c, -s], [phase * s, phase * c]])

        a, b = eigenbasis[:, 0]
        starts = [np.array([np.arctan2(abs(b), abs(a)), np.angle(b) - np.angle(a)])]
        for _ in range(n_starts - 1):
            starts.append(np.array([np.arccos(rng.uniform(-1, 1)) / 2,
                                    rng.uniform(0, 2 * np.pi)]))
    else:
        def basis(x):
            return basis_from_parameters(x, d)

        starts = [np.stack([eigenbasis.real, eigenbasis.imag]).ravel()]
        starts.extend(rng.normal(size=2 * d**2) for _ in range(n_starts - 1))

    best = _search(lambda x: score(basis(x)), starts)
    return basis(best)


def _max_basis(score, weights, eigenbasis, n_starts, rng):
    """Optimise a single outcome, then complete its ket to a full basis."""
    # Every unit vector extends to an orthonormal basis. In the support of
    # rho_A parametrise the ket as rho_A^(-1/2) v, then normalise. This
    # spreads out narrow peaks associated with rare measurement outcomes.
    keep = weights > P_MIN
    support = eigenbasis[:, keep]
    transform = support / np.sqrt(weights[keep])
    rank = transform.shape[1]

    def ket(x):
        real, imag = x.reshape(2, rank)
        a = transform @ (real + 1j * imag)
        return (a / np.linalg.norm(a))[:, None]

    first = np.argmax([score(a[:, None]) for a in support.T])
    x0 = np.zeros(2 * rank)
    x0[first] = 1
    starts = [x0] + [rng.normal(size=2 * rank) for _ in range(n_starts - 1)]
    best = _search(lambda x: score(ket(x)), starts)
    return np.linalg.qr(ket(best), mode="complete")[0]


def mbqc(rho, dims, distance="trace", mode="average", measured="A",
         n_starts=50, seed=0):
    """
    Return (MbQC, basis) for a density matrix ordered as A tensor B.

    dims      (dA, dB)
    distance  a key of DISTANCES (see README for the two Hellinger conventions)
    mode      "average" (weighted by p_k) or "max" (most disturbing outcome)
    measured  "A" or "B" specifies which side is measured
    n_starts  positive number of starting points for numerical searches
    seed      makes the random starting points reproducible

    The columns of basis are the measurement vectors on the chosen side.
    Except for the analytic qubit cases the best attainable value found is
    a numerical lower bound. Check stability by varying n_starts and seed.
    """
    _check_options(distance, mode, measured)
    rho, factor = _prepare_state(rho, dims)
    if not _positive_integer(n_starts):
        raise ValueError("n_starts must be a positive integer")
    if measured == "B":
        factor = factor.reshape(*dims, -1).swapaxes(0, 1).reshape(factor.shape)
        rho, dims = swap_subsystems(rho, dims), (dims[1], dims[0])
    dA, dB = dims
    rho_A, rho_B = _marginals(rho, dims)
    if _is_product(rho, rho_A, rho_B):
        return 0.0, np.eye(dA, dtype=complex)
    weights, eigenbasis = np.linalg.eigh(rho_A)
    rng = np.random.default_rng(seed)

    def score(basis):
        return _score(factor, dims, basis, rho_B, DISTANCES[distance], mode)

    if mode == "max":
        basis = _max_basis(score, weights, eigenbasis, n_starts, rng)
    elif dA == 2 and ((distance == "hilbert-schmidt" and weights[0] > P_MIN)
                      or (distance == "trace" and dB == 2)):
        basis = _qubit_basis(rho.reshape(*dims, *dims), rho_B, distance)
    else:
        basis = _average_basis(score, eigenbasis, n_starts, rng)
    # Always include the original eigenbasis, even when reconstructing it
    # from floats would move an exactly singular conditional state.
    best = max((eigenbasis, basis), key=score)
    return score(best), best


# ------------------------------------------------------------------ helpers

def swap_subsystems(rho, dims):
    """Reorder rho_AB as rho_BA."""
    dA, dB = dims
    return rho.reshape(dA, dB, dA, dB).transpose(1, 0, 3, 2).reshape(dA * dB, dA * dB)


def _positive_integer(n):
    return isinstance(n, (int, np.integer)) and not isinstance(n, bool) and n > 0


def _check_basis(basis, d):
    basis = np.asarray(basis, dtype=complex)
    if (basis.shape != (d, d) or not np.isfinite(basis).all() or
            not np.allclose(basis.conj().T @ basis, np.eye(d), atol=1e-10, rtol=0)):
        raise ValueError(f"basis must be a {d} by {d} matrix with orthonormal columns")
    return basis


def check_inputs(rho, dims, distance, mode, measured):
    """Raise a clear error for invalid input; return rho as a complex array."""
    _check_options(distance, mode, measured)
    return _prepare_state(rho, dims)[0]


def _prepare_state(rho, dims):
    """Validate once per input and factor the state for stable projections."""
    rho = np.asarray(rho, dtype=complex)
    if (not isinstance(dims, (tuple, list, np.ndarray)) or np.ndim(dims) != 1
            or len(dims) != 2 or not all(_positive_integer(d) for d in dims)):
        raise ValueError("dims must contain two positive integers")
    size = int(dims[0]) * int(dims[1])
    if not np.isfinite(rho).all():
        raise ValueError("rho must contain only finite values")
    if rho.shape != (size, size):
        raise ValueError(f"rho has shape {rho.shape}, but dims={dims} needs {(size, size)}")
    if not np.allclose(rho, rho.conj().T, atol=1e-10, rtol=0):
        raise ValueError("rho is not Hermitian")
    if not np.isclose(np.trace(rho).real, 1, atol=1e-10, rtol=0):
        raise ValueError("rho does not have trace 1")
    rho = (rho + rho.conj().T) / (2 * np.trace(rho).real)
    values, vectors = np.linalg.eigh(rho)
    if values[0] < -1e-12:
        raise ValueError("rho has negative eigenvalues")
    keep = values > np.finfo(float).eps * size * values[-1]
    weights = values[keep] / values[keep].sum()
    factor = vectors[:, keep] * np.sqrt(weights)
    # Keep the marginals consistent if roundoff required a PSD projection.
    if not keep.all():
        rho = factor @ factor.conj().T
    return rho, factor


def _check_options(distance, mode, measured):
    if distance not in DISTANCES:
        raise ValueError(f"distance must be one of {list(DISTANCES)}")
    if mode not in ("average", "max"):
        raise ValueError('mode must be "average" or "max"')
    if measured not in ("A", "B"):
        raise ValueError('measured must be "A" or "B"')
