from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.linalg import solve_banded

from gp.packets import normalize

ArrayFloat = npt.NDArray[np.float64]


def forward_euler(
    u: ArrayFloat, hamiltonian: sparse.dia_matrix, NT: int, dt: float, dx: float
):
    for i in range(NT):
        u -= dt * hamiltonian.dot(u)
        normalize(u, dx)
        # print(i, NT, NT // 100, (i // (NT // 100)))
        if (i % (NT // 100)) == 0:
            print(f"{i * 100 // NT:d}%")


def backward_euler(
    u: ArrayFloat,
    hamiltonian: sparse.dia_matrix,
    NT: int,
    dt: float,
    dx: float,
    NX: int,
):
    ones = np.ones(NX)
    Hplus1: sparse.dia_matrix = hamiltonian.dot(dt) + sparse.diags([ones], [0])
    diag = Hplus1.diagonal(0)
    off_diag = np.pad(Hplus1.diagonal(1), (0, 1), "constant", constant_values=0)
    tridiagonal = np.array([off_diag, diag, off_diag])
    for i in range(NT):
        u = solve_banded(
            (1, 1),
            tridiagonal,
            u,
            False,
            True,
        )
        normalize(u, dx)
    return u
