from numpy.typing import ArrayLike
import numpy as np


def gaussian(x: ArrayLike, sigma: float):
    return np.exp(-((x / sigma) ** 2))


def normalize(state, dx: float = 1, radii=None):
    if radii is None:
        radii = np.arange(1, state.size + 1) * dx

    norm = np.linalg.norm(state * radii)
    if norm == 0:
        raise ValueError("cannot normalize a zero vector")
    state /= norm * np.sqrt(dx)
