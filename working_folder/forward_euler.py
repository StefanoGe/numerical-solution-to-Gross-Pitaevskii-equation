import numpy as np
from matplotlib import pyplot as plt
from scipy import sparse

from gp.hamiltonian import discretized_hamiltonian
from gp.observables import energy
from gp.packets import gaussian, normalize
from gp.solvers import forward_euler

omega = 1

# this way it takes a minute
NX = 4000
NT = 1_000_000
dx = 0.005
dt = 0.000005


domain = np.linspace(0, dx * NX, NX, False)

SIGMA = 1
starting_packet = gaussian(domain, SIGMA)
normalize(starting_packet, dx)

hamiltonian: sparse.dia_matrix = discretized_hamiltonian(dx, NX, omega)

forward_euler(starting_packet, hamiltonian, NT, dt, dx)

print(energy(starting_packet, hamiltonian))

plt.plot(domain, starting_packet)
plt.show()
