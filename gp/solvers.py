from typing import Any

import numpy as np
from scipy import sparse
from scipy.linalg import solve_banded

from gp.packets import normalize


def forward_euler(
    starting_packet: np.ndarray[Any], hamiltonian: sparse.dia_matrix, NT, dt, dx
):
    for i in range(NT):
        starting_packet -= dt * hamiltonian.dot(starting_packet)
        normalize(starting_packet, dx)
        # print(i, NT, NT // 100, (i // (NT // 100)))
        if (i % (NT // 100)) == 0:
            print(f"{i * 100 // NT:d}%")


def backward_euler(
    starting_packet: np.ndarray[Any], hamiltonian: sparse.dia_matrix, NT, dt, dx, NX
):
    ones: np.ndarray[Any] = np.ones(NX)
    Hplus1: sparse.dia_matrix = hamiltonian.dot(dt) + sparse.diags([ones], [0])
    diag = Hplus1.diagonal(0)
    off_diag = np.pad(Hplus1.diagonal(1), (0, 1), "constant", constant_values=0)
    tridiagonal = np.array([off_diag, diag, off_diag])
    for i in range(NT):
        starting_packet = solve_banded(
            (1, 1),
            tridiagonal,
            starting_packet,
            False,
            True,
        )
        normalize(starting_packet, dx)
    return starting_packet
