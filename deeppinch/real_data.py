import os
import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset

from typing import Iterator
from numpy.typing import NDArray
from numpy.random import Generator as Gen

from .synth_generators import augmentations as aug
from .synth_generators.augmentations import MODEL_SHAPE

ZERO_THRESHOLD: float = 0.5


# region: Transforms

def mask_transform(pinchouts) -> NDArray:
    mask = np.zeros(MODEL_SHAPE)
    mask[tuple(pinchouts.T)] = 1
    return mask


def seismic_transform(seismic) -> NDArray:
    return seismic / seismic.std()


def sample_transform(seismic, pinchouts) -> tuple[torch.Tensor, torch.Tensor]:
    seismic = seismic_transform(seismic)
    pinchouts = mask_transform(pinchouts)

    seismic, pinchouts = aug.np2tensor_transform(seismic, pinchouts)

    return seismic, pinchouts

# endregion: Transforms


class RealSeismicDataset(Dataset):
    """
    PyTorch Dataset for loading and processing seismic slices with pinchout labels
    from a single .npz file.
    """

    def __init__(self, file_path: str, slice_shift: int):
        """
        Initializes the dataset by loading the specified .npz file and
        pre-calculating the valid (start_row, start_col) crop locations.

        Args:
            file_path: Path to the single .npz file containing 'seismic' and 'label' arrays.
            slice_shift: the shift between each taken slices

        """
        self.slice_shift = slice_shift
        self.name = os.path.splitext(os.path.basename(file_path))[0]

        # Load the entire seismic slice and labels into memory
        data = np.load(file_path)
        self.seismic: NDArray = data['seismic'].astype(np.float32)
        self.pinchouts: NDArray = data['label']  # (N, 2) array of (x, depth)

        # Init slicing info
        self.sliced_seismic, self.sliced_pinchouts = self._create_slices()
        print(f'Loaded dataset {self.name} with {len(self)} samples')


    def _extract_pinchouts(self, x, d):
        in_range_idx = (x <= self.pinchouts[:, 0]) & (self.pinchouts[:, 0] < x + MODEL_SHAPE[0])
        in_range_idx &= (d <= self.pinchouts[:, 1]) & (self.pinchouts[:, 1] < d + MODEL_SHAPE[0])
        return self.pinchouts[in_range_idx] - [(x, d)]


    def _create_slices(self):
        # Create slicing params
        x_non_zeros, d_non_zeros = self.seismic.nonzero()
        mins = np.array([np.min(x_non_zeros), np.min(d_non_zeros)])
        maxs = np.array([np.max(x_non_zeros), np.max(d_non_zeros)]) + 1
        mins = np.maximum(mins - self.slice_shift // 2, 0)
        maxs = np.minimum(maxs + self.slice_shift // 2, self.seismic.shape) - MODEL_SHAPE
        (min_x, min_d), (max_x, max_d) = mins, maxs

        # Create the slices
        slices = []
        pinchouts = []
        zero_threshold = MODEL_SHAPE[0] * MODEL_SHAPE[1] * ZERO_THRESHOLD
        for x in range(min_x, max_x, self.slice_shift):
            for d in range(min_d, max_d, self.slice_shift):
                sample = self.seismic[x:x+MODEL_SHAPE[0], d:d+MODEL_SHAPE[1]]
                if len(sample.nonzero()[0]) >= zero_threshold:
                    pinchouts.append(self._extract_pinchouts(x, d))
                    slices.append(sample.copy())

        return slices, pinchouts


    def __len__(self) -> int:
        """Returns the total number of samples (valid crops) in the dataset."""
        return len(self.sliced_seismic)


    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        """
        Loads and preprocesses one sample (a cropped slice and its labels).

        Returns:
            A tuple of (seismic_sample, pinchout_mask).
        """
        seismic, pinchouts = self.sliced_seismic[idx], self.sliced_pinchouts[idx]
        seismic, pinchouts = sample_transform(seismic, pinchouts)
        return seismic, pinchouts, 0


def create_real_datasets(path: str, slice_shift: int = 50):
    """
    :param path: path to directory or a single file.
        if directory then each file will have it's own dataset
    """
    if path.endswith('.npz'):
        files = [path]
    else:
        files = [f'{path}/{f}' for f in os.listdir(path) if f.endswith('.npz')]
    datasets = [RealSeismicDataset(f, slice_shift) for f in files]
    return datasets


class RandomRealSlices(IterableDataset):

    @staticmethod
    def _remove_zero_padding(seismic: NDArray, pinchouts: NDArray):
        """
        remove the zeros padding excluding up to 20 pixels
                (we want some zeros but not the whole sample).
        """
        nz = np.argwhere(seismic > 0)
        min_x, min_d = np.maximum(nz.min(0) - 20, 0)
        max_x, max_d = np.minimum(nz.max(0) + 21, seismic.shape)
        seismic = seismic[min_x: max_x, min_d: max_d]
        # there is no points on zeros so we don't need to remove anything
        pinchouts = pinchouts - (min_x, min_d)
        return seismic, pinchouts


    def __init__(self, data_path: str, length: int, n_augs: int, rng: Gen = None):
        """
        Initializes the dataset by loading the specified .npz file and
        pre-calculating the relevant bounds of non-zero data.

        Args:
            data_path: Path to directory or a single .npz file containing 'seismic' and 'label' arrays.
            length: The number of samples to yield.
            rng: for all randomness.
        """
        self.rng = rng or np.random.default_rng()
        self.length = length

        if os.path.isdir(data_path):
            self.name = os.path.basename(data_path.rstrip('/'))
            file_paths = [f'{data_path}/{fn}' for fn in os.listdir(data_path) if fn.endswith('.npz')]
        else:
            self.name = os.path.splitext(os.path.basename(data_path))[0]
            file_paths = [data_path]

        # Load the entire seismic slices and labels into memory
        tr = aug.ResizeableRandomAffine(self.rng, degrees=25, scale=(0.5, 2), shear=([30]*2))
        self.samples = []
        for fp in file_paths:
            data = np.load(fp)
            seismic = data['seismic'].astype(np.float32)
            pinchouts = data['label']  # (N, 2)
            seismic, pinchouts = self._remove_zero_padding(seismic, pinchouts)
            self.samples.append((seismic, pinchouts))
            self.samples += [self._remove_zero_padding(*tr.transform(seismic, pinchouts)) for _ in range(n_augs)]


    def __len__(self) -> int:
        return self.length


    def _crop_from_slice(self, seismic: NDArray, pinchouts: NDArray) -> tuple[NDArray, NDArray]:
        w_idx = self.rng.integers(low=0, high=seismic.shape[0] - MODEL_SHAPE[0], endpoint=True)
        h_idx = self.rng.integers(low=0, high=seismic.shape[1] - MODEL_SHAPE[1], endpoint=True)
        w_end, h_end = w_idx + MODEL_SHAPE[0], h_idx + MODEL_SHAPE[1]

        seismic = seismic[w_idx:w_end, h_idx:h_end]
        p_in_range_mask = (w_idx <= pinchouts[:, 0]) & (pinchouts[:, 0] < w_end)
        p_in_range_mask &= (h_idx <= pinchouts[:, 1]) & (pinchouts[:, 1] < h_end)
        pinchouts = pinchouts[p_in_range_mask] - [(w_idx, h_idx)]
        return seismic, pinchouts


    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, int]]:
        """
        Yields random slices.
        """
        for _ in range(self.length):
            sample_idx = self.rng.integers(len(self.samples))
            seismic, pinchouts = self.samples[sample_idx]

            cropped_seismic, cropped_pinchouts = self._crop_from_slice(seismic, pinchouts)

            # Re sample crop in case of mostly zeros
            while len(np.nonzero(cropped_seismic)[0]) < 0.3 * MODEL_SHAPE[0] * MODEL_SHAPE[1]:
                cropped_seismic, cropped_pinchouts = self._crop_from_slice(seismic, pinchouts)

            seismic, pinchouts = sample_transform(cropped_seismic, cropped_pinchouts)
            seismic, pinchouts = aug.aug_transform(seismic, pinchouts)
            seismic = aug.neg_transform(seismic)
            yield seismic, pinchouts, 0
