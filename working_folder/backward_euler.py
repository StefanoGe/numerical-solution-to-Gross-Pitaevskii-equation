from typing import Any

import numpy as np
from matplotlib import pyplot as plt
from scipy import sparse

from gp.hamiltonian import discretized_hamiltonian
from gp.packets import gaussian, normalize
from gp.solvers import backward_euler

omega = 1


def energy(packet: np.ndarray[Any], hamiltonian: sparse.dia_matrix, dx):
    Hu: np.ndarray[Any] = hamiltonian.dot(packet)
    energy: np.ndarray = np.vdot(Hu, packet) * dx
    difference: np.ndarray[Any] = np.abs(Hu - energy * packet) * dx
    return energy, np.max(difference)


N = 4_000_000
NT = 100
dx = 0.0000025
dt = 1


domain: np.ndarray[tuple[int], np.dtype[np.float64]] = np.linspace(0, dx * N, N, False)
# print(domain)

SIGMA = 1
starting_packet = gaussian(domain, SIGMA)
normalize(starting_packet, dx)

hamiltonian = discretized_hamiltonian(dx, N, omega, domain)

backward_euler(starting_packet, hamiltonian, NT, dt, dx, N)

print(energy(starting_packet, hamiltonian, dx))

plt.plot(domain, starting_packet)
plt.show()
