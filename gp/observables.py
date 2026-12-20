import numpy as np
import numpy.typing as npt
from scipy import sparse

from gp.packets import *

ArrayFloat = npt.NDArray[np.float64]


def energy(u: ArrayFloat, hamiltonian: sparse.dia_matrix):
    Hu = hamiltonian.dot(u)
    energy = np.vdot(Hu, u) / np.vdot(u, u)
    difference = np.abs(Hu - energy * u) / np.linalg.norm(u)
    return energy, np.max(difference)


def R_state(u: ArrayFloat, dx: float) -> ArrayFloat:
    radii = dx * np.arange(1, u.size + 1)
    R = u / radii
    normalize(R, dx)
    return R


def radius_rms(u: ArrayFloat, dx: float):
    radii = dx * np.arange(1, u.size + 1)
    R = R_state(u, dx)
    r2 = radii * radii
    return np.sqrt(np.vdot(R * r2, R * r2) * dx)


def value_in_0(u: ArrayFloat, dx: float) -> float:
    R = R_state(u, dx)
    return R[0]
