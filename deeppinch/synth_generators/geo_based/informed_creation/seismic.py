import numpy as np
from numpy.typing import NDArray
from scipy import signal


from .facies import generate_facies, remove_empty_surfaces
from ..faults_generator import generate_and_apply_faults
from ..geo_utils import extract_pinchouts_from_map
from ...utils import GEN_SHAPE

"""
For the entire file assume surfaces are sorted from lowest to highest.
"""

def _extract_curve_from_mask(mask: NDArray) -> NDArray:
    """
    Extract shore point from a 1D mask using edge detection.

    1. Apply a convolution kernel to detect edges in the mask.
    2. Extracts the coordinates of non-zero points which represent pinchouts.

    Args:
        mask (NDArray): Array with True on the pinched and False in any other place.

    Returns:
        NDArray: The coordinates of the pinchouts along the mask.

    """
    kernel = np.array([1, -1], dtype=np.float32)
    pinchouts_mask = signal.convolve(mask.astype(np.float32), kernel, mode='same')
    pinchouts_mask[0] = 0  # Exclude the edge point
    pinchouts = np.nonzero(pinchouts_mask >= 0.5)[0]
    return pinchouts


def __get_points(surface: NDArray, idx: NDArray) -> NDArray:
    """
    Create 2d indexing points of idx on surface.

    Args:
        surface (NDArray): 1D array to sample from
        idx (NDArray): Indexes to be sampled from surface.

    Returns:
        NDArray: 2D array of shape (len(idx), 2) with the idx coordinate as x and surface value as y
    """
    depth = surface[idx]
    return np.stack([idx, depth], axis=1).astype(int)


def _find_pinchouts(surfaces: list[NDArray[np.float64]], seismic: NDArray[np.float64]) -> list[NDArray[np.float64]]:

    """
    The pinchouts is define as cutting points of two surfaces.
        Because surface don't intersect each other it enough to check only successive surfaces.
    After finding a cutting points check if the signs are correct - it should have alternating signs
        It's not enough to check it with convolution on depth since there might be more than 1 width.

    Note that in contrast to the 3D case, here the NDArray is just the (x, depth) "tuple".
    """
    seismic = seismic.copy()
    sign_mask = np.sign(seismic)

    pinchouts = []

    for i in range(len(surfaces) - 1):
        surface_a, surface_b = surfaces[i], surfaces[i + 1]

        # width per coordinate.
        width = surface_a - surface_b
        curves_idx = _extract_curve_from_mask(width >= 1)

        lower_points = __get_points(surface_a, curves_idx)
        middle_points = lower_points.copy()
        middle_points[:, 1] -= 1
        upper_points = __get_points(surface_b, curves_idx)
        upper_points[:, 1] -= 1
        good_idx = sign_mask[tuple(lower_points.T)] == sign_mask[tuple(upper_points.T)]
        good_idx &= sign_mask[tuple(lower_points.T)] == -sign_mask[tuple(middle_points.T)]
        curr_pinchouts = middle_points[good_idx]

        if len(curr_pinchouts) > 0:
            pinchouts.append(curr_pinchouts)

    if len(pinchouts) > 0:
        pinchouts = np.concatenate(pinchouts, axis=0)
    return pinchouts


def _create_reflectors_slice(surfaces: list[NDArray[np.float64]], values: NDArray[np.float64]) ->  NDArray[np.float64]:
    reflectors = np.zeros(GEN_SHAPE)
    z_idx = np.arange(GEN_SHAPE[1])

    for lower, upper, val in zip(surfaces[:-1], surfaces[1:], values):
        surface_idx = lower[:, np.newaxis] > z_idx[np.newaxis, :]
        surface_idx &= upper[:, np.newaxis] <= z_idx[np.newaxis, :]
        reflectors[surface_idx] = val

    return reflectors


def normalize_seismic(seismic: NDArray) -> NDArray:
    std = seismic.std()
    if std == 0:
        raise ValueError('Seismic std is 0')
    return seismic / std


def create_ricker_kernel(size, scale):
    """
    Alternative to scipy.signal.ricker (they removed it).
    """
    A = 2 / (np.sqrt(3 * scale) * (np.pi ** 0.25))
    f = lambda x: A * (1 - (x / scale) ** 2) * np.exp(-0.5 *( x / scale) ** 2)
    ker = np.arange(size) - size // 2
    return f(ker)


def _apply_ricker(rng: np.random.Generator, seismic: NDArray):
    # Apply mexican hat in depth.
    ker_size = rng.integers(low=3, high=5, endpoint=True)
    ker_scale = 1
    ker = create_ricker_kernel(size=ker_size, scale=ker_scale)
    ker = ker[np.newaxis, :]
    seismic = signal.convolve(seismic, ker, mode='same')
    return seismic


def _smooth_seismic(seismic: NDArray):
    # Apply in Width
    ker = np.array([1, 1, 1]) / 3
    ker = ker[:, np.newaxis]
    seismic = signal.convolve(seismic, ker, mode='same')

    return seismic


def _finish_seismic(rng: np.random.Generator, seismic):
    seismic = _smooth_seismic(seismic)

    # Add noise
    seismic = normalize_seismic(seismic)
    noise_scale = rng.uniform(0.001, 0.2)
    seismic += rng.normal(loc=0, scale=noise_scale, size=seismic.shape)

    return seismic


def _add_line_noise(rng: np.random.Generator, seismic: NDArray) -> NDArray:
    # Generate params.
    n_lines = rng.integers(low=0, high=10, endpoint=True)
    if n_lines == 0:
        return seismic
    len_x = rng.integers(low=1, high=15, endpoint=True, size=n_lines)
    width = rng.integers(low=1, high=5, endpoint=True, size=n_lines)
    x0, z0 = [rng.integers(low=0, high=size, size=n_lines) for size in GEN_SHAPE]
    val = rng.uniform(low=-1, high=1, size=n_lines)

    theta = rng.uniform(low=0, high=2 * np.pi, size=n_lines)
    ct, st = np.cos(theta), np.sin(theta)
    r_mat = np.array([[ct, -st], [st, ct]]).transpose((2, 0, 1))


    # Create each line.
    for i in range(n_lines):
        # Create coords.
        xs = np.arange(x0[i], x0[i] + len_x[i])
        zs = np.arange(z0[i], z0[i] + width[i])
        xx, zz = np.meshgrid(xs, zs, indexing='ij')
        coords = np.stack([xx.flatten(), zz.flatten()], axis=0)

        # Apply rotation.
        r = r_mat[i]
        c = coords.mean(axis=1)[:, np.newaxis]
        coords = r @ (coords - c) + c

        for j, size in enumerate(GEN_SHAPE):
            coords[j, :] = coords[j, :].round().clip(0, size-1)

        coords = coords.astype(int)
        seismic[tuple(coords)] = val[i]

    return seismic


def generate_seismic(rng: np.random.Generator) -> tuple[NDArray, NDArray]:
    surfaces, values = generate_facies(rng)

    surfaces = [surface.round() for surface in surfaces]
    surfaces = remove_empty_surfaces(surfaces)

    reflectors = _create_reflectors_slice(surfaces, values)
    pinchouts = _find_pinchouts(surfaces, reflectors)
    pinchouts_slice = np.zeros(GEN_SHAPE)
    if len(pinchouts) > 0:
        pinchouts_slice[tuple(pinchouts.T)] = 1
    (reflectors, pinchouts_slice), _ = generate_and_apply_faults(rng, [reflectors, pinchouts_slice])
    pinchouts = extract_pinchouts_from_map(pinchouts_slice)
    seismic = _add_line_noise(rng, reflectors)
    seismic = _apply_ricker(rng, seismic)
    seismic = _finish_seismic(rng, seismic)


    return seismic, pinchouts
