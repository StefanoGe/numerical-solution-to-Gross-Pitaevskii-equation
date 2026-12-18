from typing import Any

import numpy as np
from scipy import sparse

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
