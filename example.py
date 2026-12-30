"""How to use mbqc(). Run:  python example.py"""

import numpy as np
from mbqc import mbqc


def main():
    # Some two-qubit states, written as density matrices (A tensor B).
    bell_vector = np.array([1, 0, 0, 1]) / np.sqrt(2)      # (|00> + |11>) / sqrt(2)
    bell = np.outer(bell_vector, bell_vector)
    noisy_bell = 0.5 * bell + 0.5 * np.eye(4) / 4          # half Bell state, half white noise
    classical = np.diag([0.5, 0, 0, 0.5])                  # classically correlated, not entangled
    product = np.kron(np.diag([0.8, 0.2]), np.diag([0.6, 0.4]))

    states = {"Bell state": bell, "noisy Bell state": noisy_bell,
              "classically correlated": classical, "product state": product}
    distances = ["trace", "hellinger", "bures", "hilbert-schmidt"]

    print(f"{'':24}" + "".join(f"{name:>17}" for name in distances))
    for name, rho in states.items():
        values = [mbqc(rho, dims=(2, 2), distance=D)[0] for D in distances]
        print(f"{name:24}" + "".join(f"{v:17.4f}" for v in values))

    # The function also returns the best measurement: its columns are the basis vectors.
    value, basis = mbqc(classical, dims=(2, 2))
    print("\nBest basis for the classically correlated state (|columns|^2):")
    print(np.round(np.abs(basis) ** 2, 3))

    # A rare outcome makes the two measurement criteria very different.
    rare = np.diag([0.99, 0, 0, 0.01])
    print("\nTrace distance for a 99:1 classical mixture of |00> and |11>:")
    for mode in ("average", "max"):
        value, _ = mbqc(rare, (2, 2), mode=mode)
        print(f"  {mode:8} {value:.4f}")


if __name__ == "__main__":
    main()
