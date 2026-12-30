"""
MbQC of well-known quantum states, plotted against their parameter.

Run:  python famous_states.py
It prints a few values and saves the plot as famous_states.png.
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from mbqc import mbqc


# ------------------------------------------------------------------- states

def pure(psi):
    """Density matrix |psi><psi|"""
    return np.outer(psi, np.conj(psi))


def partially_entangled(theta):
    """cos(theta)|00> + sin(theta)|11>"""
    return pure([np.cos(theta), 0, 0, np.sin(theta)])


def werner(p):
    """Singlet (|01> - |10>)/sqrt(2) with weight p, plus white noise."""
    singlet = pure(np.array([0, 1, -1, 0]) / np.sqrt(2))
    return p * singlet + (1 - p) * np.eye(4) / 4


def isotropic_qutrits(F):
    """Isotropic qutrit state with overlap F with the maximally entangled state."""
    phi = pure(np.eye(3).ravel() / np.sqrt(3))
    return (1 - F) / 8 * (np.eye(9) - phi) + F * phi


def mems(gamma):
    """Maximally entangled mixed state with concurrence gamma."""
    g = gamma / 2 if gamma >= 2 / 3 else 1 / 3
    rho = np.diag([g, 1 - 2 * g, 0, g])
    rho[0, 3] = rho[3, 0] = gamma / 2
    return rho


def ghz_w_mixture(p):
    """Three qubits: GHZ state with weight p mixed with the W state. A is the first qubit."""
    ghz = pure(np.array([1, 0, 0, 0, 0, 0, 0, 1]) / np.sqrt(2))  # |000> + |111>
    w = pure(np.array([0, 1, 1, 0, 1, 0, 0, 0]) / np.sqrt(3))    # |001> + |010> + |100>
    return p * ghz + (1 - p) * w


def depolarized_bell(p):
    """(|00> + |11>)/sqrt(2) after depolarizing noise of strength p on each qubit."""
    bell = pure(np.array([1, 0, 0, 1]) / np.sqrt(2))
    # Each channel keeps the state with probability 1-p and randomises it otherwise.
    return (1 - p) ** 2 * bell + (1 - (1 - p) ** 2) * np.eye(4) / 4


def state_discrimination(z):
    """
    State used to tell two non-orthogonal qubit states apart with an auxiliary qubit.
    The auxiliary qubit A is measured; the success probability is 1 - z^2.
    """
    P0, P1 = np.diag([1, 0]), np.diag([0, 1])
    X = np.array([[0, 1], [1, 0]])
    coherence = z * np.sqrt((1 - z**2) / 2)
    return (1 - z**2) / 2 * np.kron(P0, np.eye(2)) + np.kron(z**2 * P1 + coherence * X, P0)


def horodecki(b):
    """Horodecki bound entangled state of a qubit and a ququart, for 0 < b < 1."""
    rho = np.diag([b, b, b, b, (1 + b) / 2, b, b, (1 + b) / 2])
    for i, j in [(0, 5), (1, 6), (2, 7)]:
        rho[i, j] = rho[j, i] = b
    rho[4, 7] = rho[7, 4] = np.sqrt(1 - b**2) / 2
    return rho / (7 * b + 1)


# (title, state, dims, parameter name, parameter range)
STATES = [
    (r"Pure state $\cos\theta|00\rangle + \sin\theta|11\rangle$", partially_entangled, (2, 2), r"angle $\theta$", (0, np.pi / 2)),
    ("Werner state", werner, (2, 2), "singlet weight p", (0, 1)),
    ("Isotropic state, two qutrits", isotropic_qutrits, (3, 3), "fidelity F", (0, 1)),
    ("Maximally entangled mixed state", mems, (2, 2), r"concurrence $\gamma$", (0, 1)),
    ("GHZ-W mixture, one qubit vs two", ghz_w_mixture, (2, 4), "GHZ weight p", (0, 1)),
    ("Horodecki bound entangled state", horodecki, (2, 4), "parameter b", (0, 1)),
    ("Bell state, depolarizing noise", depolarized_bell, (2, 2), "noise strength p", (0, 1)),
    ("Assisted state discrimination", state_discrimination, (2, 2), r"parameter $\zeta$", (0, 1)),
]

# distance: (label, colour, line style)
CURVES = {
    "bures": ("Bures", "#257de0", "-"),
    "hellinger": ("Hellinger (squared)", "#d85b15", "--"),
    "trace": ("Trace", "#009778", "-."),
    "hilbert-schmidt": ("Hilbert-Schmidt (squared)", "#c08400", ":"),
}


# 37 points, so that the special values 1/9, 1/3 and 2/3 are included.
N_POINTS = 37


def compute_point(job):
    """MbQC of state number i, at one parameter value, for one distance."""
    i, x, distance = job
    _, state, dims, _, _ = STATES[i]
    return mbqc(state(x), dims, distance)[0]


# --------------------------------------------------------------------- plot

def main():
    grids = [np.linspace(start, stop, N_POINTS) for *_, (start, stop) in STATES]
    jobs = [(i, x, D) for i, grid in enumerate(grids) for D in CURVES for x in grid]
    # Limit memory use on machines with many cores, particularly on Windows.
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        values = list(pool.map(compute_point, jobs, chunksize=4))
    values = np.reshape(values, (len(STATES), len(CURVES), N_POINTS))
    if not np.isfinite(values).all():
        raise ArithmeticError("A computed MbQC value is not finite")

    import matplotlib
    matplotlib.use("Agg")  # write the figure without a display
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "text.color": "#191919",
                         "axes.labelcolor": "#666666", "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.edgecolor": "#c8c8c8"})
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.2), sharey=True)

    for ax, example, parameters, results in zip(axes.flat, STATES, grids, values):
        title, state, _, xlabel, (start, stop) = example

        print(f"\n{state.__name__}")
        print(f"  {'parameter':26}" + "".join(f"{x:8.3f}" for x in parameters[::9]))
        for (label, colour, style), curve in zip(CURVES.values(), results):
            ax.plot(parameters, curve, style, color=colour, linewidth=2.2, label=label)
            print(f"  {label:26}" + "".join(f"{v:8.4f}" for v in curve[::9]))

        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel(xlabel)
        ax.set_xlim(start, stop)
        ax.set_ylim(0, 1)
        ax.grid(color="#ebebeb", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0, 0].set_xticks([0, np.pi / 4, np.pi / 2], ["0", r"$\pi/4$", r"$\pi/2$"])
    for ax in axes[:, 0]:
        ax.set_ylabel("MbQC (average over outcomes)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, handlelength=3.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2)
    fig.savefig("famous_states.png", dpi=160)
    plt.close(fig)
    print("\nSaved famous_states.png")


if __name__ == "__main__":
    main()
