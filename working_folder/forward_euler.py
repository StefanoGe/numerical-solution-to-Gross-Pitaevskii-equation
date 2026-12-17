from typing import Any

import numpy as np
from matplotlib import pyplot as plt
from scipy import sparse

hbar = 1
M = 1
omega = 1


def gaussian(x, sigma):
    return np.exp(-((x / sigma) ** 2))


def normalize(vector, dx=1):
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("cannot normalize a zero vector")
    vector /= norm * np.sqrt(dx)


def discretized_hamiltonian(dx, size, omega, domain: np.ndarray[Any]):
    off_diag: np.ndarray[Any] = np.ones(size - 1) * (hbar / 2 / M / dx / dx)
    harmonic = (-M * omega * omega / hbar / 2) * (domain**2)
    kinetic = -hbar / M / dx / dx
    diag = harmonic + kinetic
    return sparse.diags([off_diag, diag, off_diag], [-1, 0, 1])


def solver(
    starting_packet: np.ndarray[Any], hamiltonian: sparse.dia_matrix, NT, dt, dx
):
    for i in range(NT):
        starting_packet += dt * hamiltonian.dot(starting_packet)
        normalize(starting_packet, dx)
        # print(i, NT, NT // 100, (i // (NT // 100)))
        if (i % (NT // 100)) == 0:
            print(f"{i * 100 // NT:d}%")


def energy(packet: np.ndarray[Any], hamiltonian: sparse.dia_matrix):
    product: np.ndarray[Any] = hamiltonian.dot(packet)
    ratio: np.ndarray | Any = np.divide(
        product, packet, out=np.zeros_like(packet), where=packet != 0
    )
    energy: float = np.mean(ratio[0:50])
    print(energy)
    difference: np.ndarray[Any] = np.abs(product - energy * packet)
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

solver(starting_packet, hamiltonian, NT, dt, dx)

print(energy(starting_packet, hamiltonian))

plt.plot(domain, starting_packet)
plt.show()
