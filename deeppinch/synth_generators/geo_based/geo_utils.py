
import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import RegularGridInterpolator
from sklearn.cluster import DBSCAN

from ..utils import GEN_SHAPE



def create_cube_indexes(add_y=True) -> NDArray:
    """
    Generates mesh-grid coordinates for the default shape (GEN_SHAPE).

    Args:
        add_y (bool): If True (default), a y-axis of zeros is added to create
                      3D coordinates. Otherwise, 2D coordinates are returned.

    Returns:
        NDArray: Coordinate grid indexes. A 2D array of shape
                 (3, GEN_SHAPE[0] * GEN_SHAPE[1]) if add_y is True, or
                 (2, GEN_SHAPE[0] * GEN_SHAPE[1]) if add_y is False.
    """
    axes = tuple([np.arange(s, dtype=float) for s in GEN_SHAPE])
    points = np.meshgrid(*axes, indexing='ij')
    points = [axis.reshape(-1) for axis in points]

    if add_y:
        points = np.stack([points[0], np.zeros_like(points[0]), points[1]], axis=0)
    else:
        points = np.stack(points, axis=0)

    return points


def apply_shift(slices: list[NDArray], X_shift: NDArray, Z_shift: NDArray, fill_value: float=0) -> list[NDArray]:
    """
    Apply coordinate shifts to a list of 2D slices.
    This function applies coordinate transformations to seismic slices by interpolating
        them at new coordinate positions defined by the shift arrays.
    Useful for applying structural transformations like fault displacements or
        coordinate system changes.

    Args:
        slices (list[NDArray]): List of 2D slices to shift, each of shape (nx, nz)
        X_shift (NDArray): X-coordinate shift array broadcast to shape (nx, nz) or scalar
        Z_shift (NDArray): Z-coordinate shift array broadcast to shape (nx, nz) or scalar
        fill_value (float, optional): Value to use for out-of-bounds interpolation, Defaults to 0.

    Returns:
        list[NDArray]: List of the shifted cubes, each of shape (nx, nz).
    """

    lengths = [shift.shape[i] if isinstance(shift, np.ndarray) else GEN_SHAPE[i]
                for i, shift in enumerate((X_shift, Z_shift))]
    axes = tuple([np.arange(len, dtype=float) for len in lengths])
    oX, oZ = np.meshgrid(*axes, indexing='ij')
    X, Z = (oX + X_shift, oZ + Z_shift)

    shifted_slices = []
    for slice_2d in slices:
        interpolator = RegularGridInterpolator(axes, slice_2d, bounds_error=False, fill_value=fill_value)
        shifted_slice = interpolator((X, Z))
        shifted_slices.append(shifted_slice)
    return shifted_slices


def extract_pinchouts_from_map(pinchouts_map: NDArray) -> NDArray:
    coords = np.argwhere(pinchouts_map)
    if len(coords) == 0:
        return np.zeros((0, 2), dtype=int)
    vals = pinchouts_map[pinchouts_map > 0]
    clusters = DBSCAN(eps=2, min_samples=1, metric='manhattan').fit(coords)
    unique_labels = np.unique(clusters.labels_)

    pinchouts = []
    for l in unique_labels[unique_labels != -1]:
        mask = (clusters.labels_ == l)
        cluster_values = vals[mask]

        # this index is relative to the subset (cluster_values)
        max_idx_in_cluster = np.argmax(cluster_values)
        max_point_coords = coords[mask][max_idx_in_cluster]

        pinchouts.append(max_point_coords)

    pinchouts = np.array(pinchouts).round().astype(int)

    return pinchouts

