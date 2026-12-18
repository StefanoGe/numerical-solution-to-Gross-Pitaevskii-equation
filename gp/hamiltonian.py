from typing import Any

import numpy as np
from scipy import sparse


def discretized_hamiltonian(dx, size, omega, domain: np.ndarray[Any]):
    off_diag: np.ndarray[Any] = np.ones(size - 1) * (-1 / dx / dx / 2)
    harmonic = (omega * omega / 2) * (domain**2)
    kinetic = 1 / dx / dx
    diag = harmonic + kinetic
    return sparse.diags([off_diag, diag, off_diag], [-1, 0, 1])
