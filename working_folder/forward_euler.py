from typing import Any

import numpy as np
from matplotlib import pyplot as plt
from scipy import sparse

from gp.hamiltonian import discretized_hamiltonian
from gp.packets import gaussian, normalize
from gp.solvers import forward_euler

hbar = 1
M = 1
omega = 1


def energy(packet: np.ndarray[Any], hamiltonian: sparse.dia_matrix, dx):
    Hu: np.ndarray[Any] = hamiltonian.dot(packet)
    energy: np.ndarray = np.vdot(Hu, packet) * dx
    difference: np.ndarray[Any] = np.abs(Hu - energy * packet) * dx
    return energy, np.max(difference)


# this way it takes a minute
N = 4000
NT = 1_000_000
dx = 0.005
dt = 0.000005


domain: np.ndarray[tuple[int], np.dtype[np.float64]] = np.linspace(0, dx * N, N, False)
# print(domain)

SIGMA = 1
starting_packet = gaussian(domain, SIGMA)
normalize(starting_packet, dx)

hamiltonian = discretized_hamiltonian(dx, N, omega, domain)

forward_euler(starting_packet, hamiltonian, NT, dt, dx)

print(energy(starting_packet, hamiltonian, dx))

plt.plot(domain, starting_packet)
plt.show()
