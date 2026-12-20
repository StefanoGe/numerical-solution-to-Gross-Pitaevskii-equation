# from typing import Any

import numpy as np
from matplotlib import pyplot as plt

from gp.hamiltonian import discretized_hamiltonian
from gp.observables import *
from gp.observables import energy, value_in_0
from gp.packets import gaussian, normalize
from gp.solvers import backward_euler

omega = 1


NX = 400_000
NT = 100
dx = 0.000025
dt = 1


domain = np.linspace(dx, dx * NX, NX, True)

SIGMA = 1
starting_packet = gaussian(domain, SIGMA)
normalize(starting_packet, dx)

hamiltonian: sparse.dia_matrix = discretized_hamiltonian(dx, NX, omega)

backward_euler(starting_packet, hamiltonian, NT, dt, dx, NX)

print(energy(starting_packet, hamiltonian))
print(radius_rms(starting_packet, dx))
print(value_in_0(starting_packet, dx) / np.sqrt(4 * np.pi))

plt.plot(domain, starting_packet)
plt.show()
