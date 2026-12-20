import numpy as np
from scipy import sparse


def discretized_hamiltonian(dx: float, NX: int, omega: float) -> sparse.dia_matrix:
    domain = np.linspace(dx, dx * NX, NX, True)
    off_diag = np.ones(NX - 1) * (-1 / dx / dx / 2)
    harmonic = (omega * omega / 2) * (domain**2)
    kinetic = 1 / dx / dx
    diag = harmonic + kinetic
    return sparse.diags([off_diag, diag, off_diag], [-1, 0, 1])
