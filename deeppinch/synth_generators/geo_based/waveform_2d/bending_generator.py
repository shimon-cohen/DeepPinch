import numpy as np
from numpy.random import Generator as Gen
from numpy.typing import NDArray

from ..geo_utils import apply_shift
from ...utils import GEN_SHAPE


# region: Global-Bending

def generate_global_linear_bending(rng: Gen) -> NDArray:
    """
    Returns:
        NDArray: Array of shape (nx) containing shifts for each x coordinate.
                        z = a * (X - X_c).
    """
    a = -rng.uniform(low=0.01, high=0.25)
    x_c = (GEN_SHAPE[0] // 2)
    x = np.arange(GEN_SHAPE[0])
    z = a * (x - x_c)
    return z


# endregion: Global-Bending


# region Local-Bending

def generate_gaussian_surfaces(rng: Gen, n_bends) -> NDArray:
    """
    Creates n normal distributions (without normalizing by sigma)
            for each distribution, set amplitude factor s.t the value in the center of the distribution is the amplitude.
    Args:
        n_bends: Number of bending surfaces to generate

    Returns:
        NDArray: Array of shape (n_bends, nx) containing n_bends gaussian lines.
    """
    # Generate bends params.
    x_centers = rng.uniform(low=0, high=GEN_SHAPE[0], size=(n_bends, 1))  # (n_bends, 1)
    stds = rng.uniform(low=GEN_SHAPE[0] * 0.1, high=GEN_SHAPE[0] * 0.5, size=(n_bends, 1))  # (n_bends, 1)
    amp = rng.uniform(low=GEN_SHAPE[1] / 50, high=GEN_SHAPE[1] / 10, size=(n_bends, 1))  # (n_bends, 1)

    # Create the lines
    x = np.arange(GEN_SHAPE[0])
    x = np.repeat(x[np.newaxis, :], n_bends, axis=0)  # (n_bends, nx)
    bends = np.exp(-0.5 * ((x - x_centers) / stds) ** 2) * amp  # (n_bends, nx)
    return bends


def generate_local_bending(rng: Gen) -> NDArray:
    """
    Generate local bending cube.
    The bending are varying from low to medium scale and all around the cube.

    Returns:
        NDArray: Array of shape (nx, nz) containing z shifts for each (x, z) coordinate.
    """
    # Create k bending surfaces
    n_points = GEN_SHAPE[0]
    n_bends = rng.integers(low=n_points // 50, high=n_points // 10)
    surfaces = generate_gaussian_surfaces(rng, n_bends)  # (k, nx)

    # Add direction pos or neg.
    sign = rng.choice([-1, 1], replace=True, size=(n_bends, 1))
    surfaces *= sign

    # Generate delta Z params
    # create z min, max val (the modified range)
    min_sizes = np.minimum(np.max(np.abs(surfaces), axis=1) * 5, GEN_SHAPE[1])
    z_end = rng.integers(low=0, high=GEN_SHAPE[1] - min_sizes)  # (k)
    z_start = rng.integers(low=z_end + min_sizes, high=GEN_SHAPE[1])  # (k)


    # change some of the z ranges to full z axis.
    n_full_z = rng.integers(low=0, high=n_bends)
    full_idx = rng.choice(n_bends, size=n_full_z, replace=False)
    z_end[full_idx] = 0
    z_start[full_idx] = GEN_SHAPE[1]

    # generate the hardest z idx
    z_range = z_start - z_end
    hardest_idx = rng.uniform(low=z_end + z_range / 4, high=z_start - z_range / 4)

    # Create the bending shifts
    Z = np.zeros(GEN_SHAPE, dtype=float)
    for ze, zs, hz, surface in zip(z_end, z_start, hardest_idx, surfaces):
        z_factor = np.interp(np.arange(ze, zs), xp=[ze, hz, zs], fp=[0, 1, 0])
        Z[:, ze:zs] += surface[:, np.newaxis] * z_factor
    return Z


# endregion Local-Bending


def generate_bending(rng: Gen, slices: list[NDArray]) -> NDArray:
    global_shift = generate_global_linear_bending(rng)  # (nx)
    local_shift = generate_local_bending(rng)  # (nx, nz)
    Z_shift = np.expand_dims(global_shift, axis=-1) + local_shift
    return apply_shift(slices, X_shift=0, Z_shift=Z_shift, fill_value=0)
