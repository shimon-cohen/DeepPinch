"""
Seismic volumes and coordinate conversion.

Points refer to numpy coordinates (starting at 0).
Coords refer to real i-line/x-line/depth coordinates.
The cube is assumed ordered as (i-line, x-line, depth); whenever i-line/in_line is
mentioned it refers to the first axis of the cube.
e.g. if the cube is ordered as (x-line, i-line, depth) and you want to predict i-line slices,
    use axis = AxisName.XLINE, since this traverses the second axis.

Design note: a single 2D slice is just a "volume" of length 1 (see NumpySeismicVolume).
Treating it that way means the same inference loop handles a lone
slice and a full 3D cube without any special-casing.
"""

import os
from abc import ABC, abstractmethod
from enum import Enum

import h5py
import hdf5plugin  # noqa: F401  (required for HDF5 compression support)
import numpy as np
import pandas as pd
from numpy.typing import NDArray


class AxisName(Enum):
    ILINE = 0
    XLINE = 1
    DEPTH = 2


def not_implemented_for_axis(axis: AxisName, op_name = '') -> NotImplementedError:
    return NotImplementedError(f'Operation {op_name} not implemented for axis {axis.name}')


# region: Volumes

class SeismicVolume(ABC):
    """A sequence of 2D slices along one axis of a seismic cube."""

    axis: AxisName

    @abstractmethod
    def __len__(self) -> int:
        raise NotImplementedError()

    @abstractmethod
    def __getitem__(self, idx: int) -> NDArray:
        raise NotImplementedError()

    def close(self):
        """Releases the underlying file, if there is one."""

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # context-manager support: `with SomeVolume(...) as vol:`
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class HDF5SeismicVolume(SeismicVolume):
    """Wraps a 3D dataset stored in an HDF5 file, read slice by slice."""

    def __init__(self, path: str, volume_key: str, axis: AxisName) -> None:
        if axis == AxisName.DEPTH:
            raise not_implemented_for_axis(axis=axis, op_name='Depth prediction')

        self.axis = axis

        if not os.path.exists(path):
            raise FileNotFoundError(f'HDF5 file not found: {path}')

        self._file = h5py.File(path, 'r')
        if volume_key not in self._file:
            raise KeyError(
                f'Dataset key {volume_key!r} not found in {path}. '
                f'Available keys: {list(self._file.keys())}'
            )

        self._ds = self._file[volume_key]
        if self._ds.ndim != 3:
            raise ValueError(f'Dataset {volume_key!r} must be 3D. Found ndim={self._ds.ndim}.')

    def __len__(self) -> int:
        return self._ds.shape[self.axis.value]

    def __getitem__(self, idx: int) -> NDArray:
        if not (0 <= idx < len(self)):
            raise IndexError(f'slice index {idx} out of range (0..{len(self) - 1})')

        if self.axis == AxisName.ILINE:
            return np.array(self._ds[idx, :, :])
        elif self.axis == AxisName.XLINE:
            return np.array(self._ds[:, idx, :])
        else:
            raise not_implemented_for_axis(self.axis)

    def close(self):
        self._file.close()


class NumpySeismicVolume(SeismicVolume):
    """
    Wraps an in-memory numpy array. A 2D array is treated as a single-slice
    volume (length 1); a 3D array is treated as a full cube. Either way it is
    processed by the exact same inference loop as an HDF5SeismicVolume.
    """

    def __init__(self, arr: NDArray, axis: AxisName) -> None:
        if axis == AxisName.DEPTH:
            raise not_implemented_for_axis(axis=axis, op_name='Depth prediction')

        if arr.ndim == 2:
            arr = np.expand_dims(arr, axis.value)  # treat a single slice as a length-1 volume
        elif arr.ndim != 3:
            raise ValueError(f'Expected a 2D slice or a 3D cube. Found ndim={arr.ndim}.')

        self.axis = axis
        self._cube = arr

    def __len__(self) -> int:
        return self._cube.shape[self.axis.value]

    def __getitem__(self, idx: int) -> NDArray:
        if not (0 <= idx < len(self)):
            raise IndexError(f'slice index {idx} out of range (0..{len(self) - 1})')
        if self.axis == AxisName.ILINE:
            return self._cube[idx, :, :]
        elif self.axis == AxisName.XLINE:
            return self._cube[:, idx, :]
        else:
            raise not_implemented_for_axis(self.axis)


def load_as_volume(path: str, volume_key, axis: AxisName) -> SeismicVolume:
    """
    Inspects a file extension and wraps it in the right SeismicVolume:
      .h5 / .hdf5  -> HDF5SeismicVolume, iterated slice by slice from disk
      .npy / .npz  -> NumpySeismicVolume (2D array = single slice, 3D array = full cube)
    Both are then processed identically by scripts/predict.py.
    """
    ext = os.path.splitext(path)[1].lower()

    if ext in ('.h5', '.hdf5'):
        return HDF5SeismicVolume(path, volume_key=volume_key, axis=axis)

    if ext == '.npz':
        arr = np.load(path)[volume_key]
        return NumpySeismicVolume(arr, axis=axis)

    if ext == '.npy':
        arr = np.load(path)
        return NumpySeismicVolume(arr, axis=axis)

    raise ValueError(
        f"Don't know how to read {path!r}. Expected a .h5/.hdf5 volume or a .npy/.npz slice/cube."
    )

# endregion: Volumes


# region: Coordinate conversion


def convert_2d_point_cloud_to_3d(points2d: NDArray, slice_idx: int, axis: AxisName) -> NDArray:
    """
    Adds the slice index to the points that were found in a single 2D slice.

    Args:
        points2d (NDArray): Point cloud with rows of (position in the slice, depth, value).
        slice_idx (int): The index of the slice in the 3D volume.
        axis (AxisName): The axis that the slices were taken along.
    Returns:
        NDArray: Point cloud with rows of (i-line, x-line, depth, value).
    """
    slice_indexes = np.full(len(points2d), fill_value=slice_idx, dtype=float)
    if axis == AxisName.ILINE:
        return np.stack([slice_indexes, points2d[:, 0], points2d[:, 1], points2d[:, 2]], axis=1)
    elif axis == AxisName.XLINE:
        return np.stack([points2d[:, 0], slice_indexes, points2d[:, 1], points2d[:, 2]], axis=1)
    else:
        raise not_implemented_for_axis(axis)


class Converter:
    """Converts between numpy voxel-space (points) and seismic voxel-space (coords)."""

    def __init__(self, min_iline: int, min_xline: int, depth_interval: float):
        self.min_iline = min_iline
        self.min_xline = min_xline
        self.depth_interval = depth_interval

    def convert_points_to_coords(self, points: NDArray) -> NDArray:
        """Converts zero-indexed numpy points to seismic coordinates."""
        assert points.ndim == 2
        assert points.shape[1] >= 3

        converted = points.copy()
        converted[:, 0] += self.min_iline
        converted[:, 1] += self.min_xline
        converted[:, 2] *= self.depth_interval
        return converted

    def convert_coords_to_points(self, coords: NDArray) -> NDArray:
        """Converts seismic coordinates to zero-indexed numpy points."""
        assert coords.ndim == 2
        assert coords.shape[1] >= 3

        converted = coords.copy()
        converted[:, 0] -= self.min_iline
        converted[:, 1] -= self.min_xline
        converted[:, 2] /= self.depth_interval
        return converted


def convert_np_to_df(coords: NDArray) -> pd.DataFrame:
    """Converts a (numpy) point cloud into a pandas DataFrame."""
    coords = coords.copy()
    coords[:, 3] = coords[:, 3].round(decimals=3)
    return pd.DataFrame(coords, columns=['i-line', 'x-line', 'sample', 'confidence'])

# endregion: Coordinate conversion
