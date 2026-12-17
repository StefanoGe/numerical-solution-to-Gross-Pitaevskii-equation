import numpy as np
from matplotlib import pyplot as plt


def gaussian(x, sigma):
    return np.exp(-((x / sigma) ** 2))


def normalize(vector, dx=1):
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("cannot normalize a zero vector")
    vector /= norm * dx


N = 1000
NT = 100
dx = 0.1


domain = np.linspace(0, 0.1 * N, N, False)
print(domain)

SIGMA = 1
starting_packet = gaussian(domain, SIGMA)
normalize(starting_packet, dx)

print(starting_packet)

plt.plot(domain, starting_packet)
plt.show()