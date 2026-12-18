import numpy as np


def gaussian(x, sigma):
    return np.exp(-((x / sigma) ** 2))


def normalize(vector, dx=1):
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("cannot normalize a zero vector")
    vector /= norm * np.sqrt(dx)
