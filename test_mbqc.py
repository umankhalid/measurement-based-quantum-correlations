"""Checks against exact results and brute force. Run: python test_mbqc.py"""

import numpy as np
import pytest
from mbqc import DISTANCES, bures_distance, disturbance, mbqc, measure_A

X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])


def random_state(size, rank, rng):
    G = rng.normal(size=(size, rank)) + 1j * rng.normal(size=(size, rank))
    rho = G @ G.conj().T
    return rho / np.trace(rho).real


def random_unitary(d, rng):
    return np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))[0]


@pytest.mark.parametrize("distance", DISTANCES)
def test_zero_for_product_states(distance):
    rng = np.random.default_rng(1)
    rho = np.kron(random_state(2, 2, rng), random_state(3, 3, rng))
    assert mbqc(rho, (2, 3), distance, n_starts=2)[0] == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("distance, exact", [
    ("trace", 1 / 2), ("hilbert-schmidt", 1 / 2),
    ("hellinger", 2 - np.sqrt(2)), ("bures", np.sqrt(2 - np.sqrt(2))),
    ("hellinger-normalized", np.sqrt(1 - 1 / np.sqrt(2)))])
def test_bell_state(distance, exact):
    bell = np.outer([1, 0, 0, 1], [1, 0, 0, 1]) / 2
    for mode in ("average", "max"):
        assert mbqc(bell, (2, 2), distance, mode, n_starts=2)[0] == pytest.approx(exact)


def test_pure_state_hilbert_schmidt():
    """For Schmidt probabilities q_i the exact value is 1 - sum q_i^2."""
    q = np.array([0.6, 0.3, 0.1])
    psi = np.diag(np.sqrt(q)).ravel()
    value, _ = mbqc(np.outer(psi, psi), (3, 3), "hilbert-schmidt", n_starts=3)
    assert value == pytest.approx(1 - np.sum(q**2))


def test_bell_diagonal_state():
    """Exact values with c = max|c_i|: c/2 (trace) and c^2/2 (Hilbert-Schmidt)."""
    rho = (np.eye(4) + 0.5 * np.kron(X, X) - 0.2 * np.kron(Y, Y) + 0.1 * np.kron(Z, Z)) / 4
    assert mbqc(rho, (2, 2), "trace")[0] == pytest.approx(0.5 / 2)
    assert mbqc(rho, (2, 2), "hilbert-schmidt")[0] == pytest.approx(0.5**2 / 2)


@pytest.mark.parametrize("rank", [1, 2, 6])
@pytest.mark.parametrize("mode", ["average", "max"])
@pytest.mark.parametrize("distance", DISTANCES)
def test_optimiser_beats_brute_force(distance, mode, rank):
    """For a qubit A, scan every direction on the Bloch sphere on a grid."""
    rho = random_state(6, rank, np.random.default_rng(rank))
    grid = 0
    for t in np.linspace(0, np.pi / 2, 25):
        for phi in np.linspace(0, np.pi, 49):
            phase = np.exp(1j * phi)
            basis = np.array([[np.cos(t), -np.sin(t)], [phase * np.sin(t), phase * np.cos(t)]])
            grid = max(grid, disturbance(rho, (2, 3), basis, distance, mode))
    value, basis = mbqc(rho, (2, 3), distance, mode)
    np.testing.assert_allclose(basis.conj().T @ basis, np.eye(2), atol=1e-12)
    assert value >= grid - 1e-9
    assert value == pytest.approx(disturbance(rho, (2, 3), basis, distance, mode))


def test_narrow_maximum_is_found():
    """Here the best basis (computational) is a narrow peak next to a broad, lower one."""
    gamma = 0.58
    rho = np.diag([1 / 3, 1 / 3, 0, 1 / 3])
    rho[0, 3] = rho[3, 0] = gamma / 2
    peak = disturbance(rho, (2, 2), np.eye(2), "bures")
    assert mbqc(rho, (2, 2), "bures")[0] >= peak - 1e-6


def test_invariant_under_local_unitaries():
    rng = np.random.default_rng(2)
    rho = random_state(6, 6, rng)
    U = np.kron(random_unitary(2, rng), random_unitary(3, rng))
    before = mbqc(rho, (2, 3))[0]
    assert mbqc(U @ rho @ U.conj().T, (2, 3))[0] == pytest.approx(before, abs=1e-6)


def test_measuring_B_equals_swapping_and_measuring_A():
    rho_A, rho_B = np.diag([1, 0]), np.diag([0.2, 0.3, 0.5])
    rng = np.random.default_rng(3)
    a, b = random_state(2, 2, rng), random_state(3, 3, rng)
    rho_AB = 0.5 * np.kron(rho_A, rho_B) + 0.5 * np.kron(a, b)
    rho_BA = 0.5 * np.kron(rho_B, rho_A) + 0.5 * np.kron(b, a)
    assert mbqc(rho_AB, (2, 3), measured="B")[0] == pytest.approx(
        mbqc(rho_BA, (3, 2), measured="A")[0], abs=1e-6)


@pytest.mark.parametrize("rho, dims", [
    (np.eye(4) / 4, (2, 3)),                 # wrong dimensions
    (np.eye(4), (2, 2)),                     # trace is not 1
    (np.eye(4) / 4 + 1e-6 * np.eye(4), (2, 2)),
    (np.eye(4) / 4 + np.eye(4, k=1), (2, 2)),
    (np.diag([np.nan, 0, 0, 1]), (2, 2)),
    (np.diag([1.5, -0.5, 0, 0]), (2, 2)),    # negative eigenvalue
])
def test_invalid_states_are_rejected(rho, dims):
    with pytest.raises(ValueError):
        mbqc(rho, dims)


@pytest.mark.parametrize("p", [0.01, 5e-7, 1e-10])
def test_rare_outcome_contributes_to_both_modes(p):
    rho = np.diag([1 - p, 0, 0, p])
    for mode, expected in [("average", 2 * p * (1 - p)), ("max", 1 - p)]:
        actual = disturbance(rho, (2, 2), np.eye(2), mode=mode)
        value, _ = mbqc(rho, (2, 2), mode=mode, n_starts=3)
        assert actual == pytest.approx(expected, abs=1e-15)
        assert value == pytest.approx(expected, abs=1e-15)


def test_rotated_rare_outcome_is_physical():
    rng = np.random.default_rng(55)
    u = random_unitary(2, rng)
    p = 1e-10
    U = np.kron(u, np.eye(2))
    rho = U @ np.diag([1 - p, 0, 0, p]) @ U.conj().T
    value, basis = mbqc(rho, (2, 2), mode="max", n_starts=3)
    assert value == pytest.approx(1 - p, abs=1e-11)
    assert value <= 1
    probs, blocks = measure_A(rho, (2, 2), basis)
    assert np.linalg.eigvalsh(blocks / probs[:, None, None]).min() >= -1e-15
    product = np.kron((u * [1 - p, p]) @ u.conj().T, random_state(2, 2, rng))
    assert mbqc(product, (2, 2), mode="max", n_starts=3)[0] == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("distance", DISTANCES)
def test_null_outcome_and_measuring_B(distance):
    # Support of the qutrit marginal has rank two. The third outcome has p=0.
    rho = np.diag([0.8, 0, 0, 0, 0.2, 0])
    expected = DISTANCES[distance](np.diag([0.8, 0.2]), np.diag([0, 1]))
    value, basis = mbqc(rho, (2, 3), distance, "max", measured="B", n_starts=3)
    assert value == pytest.approx(expected, abs=1e-12)
    np.testing.assert_allclose(basis.conj().T @ basis, np.eye(3), atol=1e-12)
    swapped = np.diag([0.8, 0, 0, 0.2, 0, 0])
    assert disturbance(swapped, (3, 2), basis, distance, "max") == pytest.approx(value)


@pytest.mark.parametrize("distance", ["trace", "hilbert-schmidt"])
def test_analytic_maximum_off_computational_axis(distance):
    # Only the Pauli Y measurement achieves the maximum for this state.
    c = 1e-4
    rho = (np.eye(4) + c * np.kron(Y, X)) / 4
    expected = c / 2 if distance == "trace" else c**2 / 2
    value, basis = mbqc(rho, (2, 2), distance, n_starts=1)
    assert value == pytest.approx(expected, rel=1e-9, abs=1e-16)
    assert disturbance(rho, (2, 2), basis, distance) == pytest.approx(value)


def test_bures_for_nearby_distributions():
    p, q = np.array([0.5, 0.5]), np.array([0.5 + 1e-10, 0.5 - 1e-10])
    expected = np.linalg.norm(np.sqrt(p) - np.sqrt(q))
    assert bures_distance(np.diag(p), np.diag(q)) == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize("dims", [None, (), (4,), (2, 2, 1), (2.0, 2), (-2, -2), (True, 4)])
def test_invalid_dimensions(dims):
    with pytest.raises(ValueError, match="dims"):
        mbqc(np.eye(4) / 4, dims)


@pytest.mark.parametrize("options", [
    {"mode": "typo"}, {"distance": "typo"}, {"measured": "C"},
    {"n_starts": 0}, {"n_starts": -1}, {"n_starts": 1.5}, {"n_starts": True},
])
def test_invalid_options(options):
    with pytest.raises(ValueError):
        mbqc(np.eye(4) / 4, (2, 2), **options)


def test_invalid_fixed_measurements():
    rho = np.eye(4) / 4
    with pytest.raises(ValueError, match="mode"):
        disturbance(rho, (2, 2), np.eye(2), mode="typo")
    with pytest.raises(ValueError, match="basis"):
        measure_A(rho, (2, 2), np.ones((2, 2)))


def test_maximum_away_from_marginal_eigenbasis():
    # B stores a classical label. On A the two possible kets almost coincide.
    # Outcome |1> identifies the less likely label with certainty at p=1e-9.
    ket = np.array([np.sqrt(1 - 1e-8), 1e-4])
    rho = 0.9 * np.diag([1, 0, 0, 0]) + 0.1 * np.kron(np.outer(ket, ket), np.diag([0, 1]))
    value, basis = mbqc(rho, (2, 2), mode="max", n_starts=6)
    assert value == pytest.approx(0.9, abs=1e-10)
    assert min(measure_A(rho, (2, 2), basis)[0]) == pytest.approx(1e-9, rel=1e-4)


def test_small_schmidt_weight_can_still_produce_coherence():
    p = 1e-16
    vector = np.sqrt([1 - p, 0, 0, p])
    rho = np.outer(vector, vector)
    value, _ = mbqc(rho, (2, 2), "trace")
    assert value == pytest.approx(np.sqrt(p * (1 - p)), abs=1e-14)


def test_more_starts_retain_the_best_candidate():
    rho = random_state(6, 5, np.random.default_rng(72))
    for mode in ("average", "max"):
        scores = [mbqc(rho, (3, 2), "bures", mode, n_starts=n, seed=7)[0]
                  for n in (1, 4, 8)]
        assert np.min(np.diff(scores)) >= -1e-10


if __name__ == "__main__":
    import os

    # Pass a relative filename because pytest interprets brackets in
    # absolute Windows paths as test parameter selectors.
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    raise SystemExit(pytest.main(["-q", "test_mbqc.py"]))
