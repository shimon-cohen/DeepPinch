import numpy as np
from numpy.typing import NDArray
from numpy.random import Generator as Gen

from ..geo_utils import apply_shift
from ...utils import GEN_SHAPE


def generate_pinchouts_distance_map(rng: Gen, n_pinchouts: int) -> tuple[NDArray, NDArray]:
    """
    Generates n linear sea-land maps.
    For each shore:
        - Values at land areas are 0
        - Values at sea areas are the distance to the shore (pinchout)

    Args:
        n_pinchouts (int): The number of pinchouts to generate. Must be positive.

    Returns:
        - pinchouts (NDArray): A 1D NumPy arrays with shape n_pinchouts representing the x coordinate of each pinchout.
        - distance_to_shore (NDArray): A 2D NumPy array of shape (n_pinchouts, nx) containing the calculated
                                        distance surfaces from each point on the surface to the pinchout line.
                                        Points on land have distance 0.

    """
    # Some variables
    nx, d = GEN_SHAPE[0], 5

    # Generate random pinchouts
    x_c = rng.uniform(low=d, high=nx - d, size=n_pinchouts).round()  # (n_pinchouts)

    # Create matrix
    x = np.arange(nx)[np.newaxis, :]  # (1, nx)
    x_c = x_c[:, np.newaxis]  # (n_pinchouts, 1)
    vals = x - x_c  # (n_pinchouts, nx)
    return x_c, vals


def generate_transformations(rng: Gen, distances: NDArray) -> NDArray:
    """
    Generates transformation from distances map.

    Args:
        distances (NDArray): 2D NumPy array of shape (n_pinchouts, nx) representing
            the *distances* between each x coordinate and each pinchout.

    Returns:
        - transformations (NDArray): A 2D NumPy array of shape (n_pinchouts, nx) representing
            the *transformation* between each x coordinate and each pinchout.

    """
    transformations = np.zeros_like(distances)
    for i, d in enumerate(distances):
        if rng.random() < 0.5:
            angle = rng.uniform(low=0.1, high=0.25)
            transformations[i] = d * angle
            transformations[i, d < 0] = 0
        else:
            scale = rng.uniform(low=5, high=20)
            sharpness = rng.uniform(low=0.1, high=1)
            shift = rng.uniform(low=-10, high=5)
            transformations[i] = scale / (1 + np.exp(-sharpness * (d - shift)))

    return transformations




def apply_pinchout_transformation(rng: Gen, seismic: NDArray, pinchouts_mask: NDArray,
                                  transformation: NDArray, z0: int, alpha: float) -> tuple[NDArray, NDArray]:
    """
    Apply a pinchout transformation to seismic data and pinchouts mask.

    The transformation modifies the original arrays in-place!!!

    Args:
        seismic (NDArray): 2D NumPy array of shape (nx, nz) representing seismic data to which the pinchout will be applied.
        pinchouts_mask (NDArray): 2D NumPy array of shape (nx, nz) representing the pinchouts mask that tracks pinchout boundaries.
        transformation (NDArray): A 1D NumPy array of size nx defining the maximum shifts along the z-axis for each x location.
        z0 (int): The depth (z-coordinate) of the upper surface from which the pinchout transformation originates.
        alpha (float): A scalar factor controlling the vertical decay rate of the pinchout effect.
            It modulates how the 'transformation' is applied across depths; smaller values lead to a more localized effect.

    Note:
        This function modifies the input arrays in-place!!!.

    """
    max_z = GEN_SHAPE[1] - z0
    z_vec = np.arange(max_z)[np.newaxis, :]  # (1, max_z)
    transformation = transformation[:, np.newaxis]  # (nx, 1)

    # Calculate the transformation factor that varies with depth
    dz = z_vec - transformation  # (nx, max_z)
    t = 1 + (dz / max_z) * (alpha - 1)  # (nx, max_z) - decay factor
    shifts = -t * transformation  # (nx, max_z) - actual shifts

    # Apply shift to both seismic and shores-mask
    cutted_slices = [slice_2d[:, z0:] for slice_2d in (seismic, pinchouts_mask)]
    new_seismic, new_pinchout = apply_shift(slices=cutted_slices, X_shift=0, Z_shift=shifts, fill_value=np.nan)

    pinchout_x = np.where(np.isnan(new_pinchout[:, 1]))[0]
    if len(pinchout_x) == 0:  # No new pinchout.
        return None

    # the transformation starts at index 1 (one layer below z0)
    # Update pinchouts mask.
    pinchout_x = pinchout_x[0]
    new_pinchout[np.isnan(new_pinchout)] = 0.
    if pinchout_x > 0:  # Otherwise the wedge is already open at the image border.
        new_pinchout[pinchout_x, 1] = 1.
    pinchouts_mask[:, z0 + 1:] = new_pinchout[:, 1:]

    # Add missing values to the seismic slice
    sign = -np.sign(seismic[0, z0]) if seismic[0, z0] != 0 else rng.choice([-1, 1])
    fill_val = rng.uniform(low=0.1, high=1) * sign
    if rng.random() < 0.5:
        scale = rng.uniform(low=0, high=np.abs(fill_val))
        n_pixels_to_fill = np.isnan(new_seismic).sum()
        fill_val = rng.normal(loc=fill_val, scale=scale, size=n_pixels_to_fill)

    new_seismic[np.isnan(new_seismic)] = fill_val
    seismic[:, z0 + 1:] = new_seismic[:, 1:]


def generate_pinchouts(rng: Gen, seismic_slice: NDArray) -> tuple[NDArray, NDArray]:
    """
    Generate multiple pinchouts in a seismic slice with random parameters.

    This function creates a semi-realistic pinchout scenario by generating multiple
    shores at different depths with varying transformation parameters.
    The pinchouts are applied sequentially from deepest to shallowest to
    avoid interference between different pinchout layers.

    Args:
        seismic_slice (NDArray): 2D NumPy array of shape (nx, nz) representing
                               the seismic data to which pinchouts will be applied.

    Returns:
        Tuple[NDArray, NDArray]: A tuple containing:
            - seismic_slice (NDArray): The modified seismic data with all pinchouts applied
            - pinchouts_mask (NDArray): A 2D mask of shape (nx, nz) where 1 indicates
                                       pinchout boundaries and 0 indicates normal areas

    """

    n_pinchouts = rng.integers(low=1, high=10)
    _, pinchouts_distances = generate_pinchouts_distance_map(rng=rng, n_pinchouts=n_pinchouts)
    transformations = generate_transformations(rng, pinchouts_distances)
    z0s = np.sort(rng.integers(low=10, high=GEN_SHAPE[1] - 10, size=n_pinchouts))[::-1]
    alphas = rng.uniform(low=0.001, high=1, size=n_pinchouts)

    # Initialize pinchout mask
    pinchouts_mask = np.zeros_like(seismic_slice)
    seismic_slice = seismic_slice.copy()

    for i in range(n_pinchouts):
        is_applied = apply_pinchout_transformation(
            rng, seismic=seismic_slice, pinchouts_mask=pinchouts_mask,
            transformation=transformations[i], z0=z0s[i], alpha=alphas[i],
        )

    return seismic_slice, pinchouts_mask
