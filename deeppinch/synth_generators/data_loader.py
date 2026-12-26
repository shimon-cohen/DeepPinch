import multiprocessing as mp
import os

import numpy as np
from numpy.random import Generator as Gen
from numpy.typing import NDArray
import torch
from torch import Tensor


from .mp_data_iterators import Waveform, Informed, Naive, MPDataIterator
from .utils import GEN_SHAPE
from .augmentations import aug_transform, np2tensor_transform, MODEL_SHAPE


assert np.all(GEN_SHAPE >= MODEL_SHAPE)
starts_idx = (GEN_SHAPE - MODEL_SHAPE) // 2
ends_idx = starts_idx + MODEL_SHAPE
min_x, min_d = starts_idx
max_x, max_d = ends_idx


def get_cpu_count() -> int:
    """
    Best-effort count of CPUs available to this process, used as the default
    `n_workers` for `CombinedDataLoader` when none is given.

    Tries, in order: OS scheduler affinity, the `SLURM_CPUS_PER_TASK` env var,
    then `multiprocessing.cpu_count()`.

    Returns:
        int: Number of usable CPUs.
    """
    # 1. Check for affinity (Works on SLURM, Docker, and Linux)
    try:
        count = len(os.sched_getaffinity(0))
        if count > 0:
            return count
    except AttributeError:
        pass

    # 2. Check for SLURM specific environment variables
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm_cpus:
        return int(slurm_cpus)

    # 3. Local Machine Fallback
    return mp.cpu_count()


# region: Transforms

def mask_transform(pinchouts: NDArray) -> NDArray:
    """
    Rasterize `(x, y)` pinchout coordinates into a dense `MODEL_SHAPE` binary mask.

    Args:
        pinchouts: `(N, 2)` int array of `(x, y)` pinchout coordinates, already
            in `MODEL_SHAPE` (cropped) coordinate space.

    Returns:
        NDArray: `MODEL_SHAPE` float array with `1` at each pinchout location and `0` elsewhere.
    """
    mask = np.zeros(MODEL_SHAPE)
    mask[tuple(pinchouts.T)] = 1
    return mask


def pinchouts_jitter_transform(rng: Gen, pinchouts: NDArray) -> NDArray:
    """
    Randomly shift each pinchout coordinate by up to +/-3 pixels (label augmentation).

    Args:
        rng: Random number generator used to draw the shifts.
        pinchouts: `(N, 2)` int array of `(x, y)` pinchout coordinates.

    Returns:
        NDArray: `(N, 2)` int array of jittered pinchout coordinates.
    """
    shifts = rng.integers(low=-3, high=3, endpoint=True, size=pinchouts.shape)
    return np.floor(pinchouts + shifts).astype(int)


def seismic_transform(seismic: NDArray) -> NDArray:
    """Normalize a seismic slice to unit standard deviation (in-place)."""
    seismic /= seismic.std()
    return seismic


def cut_transform(seismic: NDArray, pinchouts: NDArray) -> tuple[NDArray, NDArray]:
    """
    Center-crop a `GEN_SHAPE` seismic slice down to `MODEL_SHAPE`, dropping and
    re-basing any pinchouts that fall outside the cropped region.

    Args:
        seismic: `GEN_SHAPE` seismic slice.
        pinchouts: `(N, 2)` int array of `(x, y)` pinchout coordinates in `GEN_SHAPE` space.

    Returns:
        tuple[NDArray, NDArray]: The cropped `MODEL_SHAPE` seismic slice and the
            surviving pinchouts, re-based to `MODEL_SHAPE` coordinate space.
    """
    seismic = seismic[min_x:max_x, min_d:max_d]

    if len(pinchouts) == 0:
        return seismic, pinchouts

    pinchouts_idx = (pinchouts > starts_idx) & (pinchouts < ends_idx)
    pinchouts_idx = np.all(pinchouts_idx, axis=1)
    pinchouts = pinchouts[pinchouts_idx] - starts_idx

    return seismic, pinchouts


def transform(seismic: NDArray, pinchouts: NDArray) -> tuple[Tensor, Tensor, int]:
    """
    Full per-sample pipeline applied before batching: crop to `MODEL_SHAPE`,
    normalize the seismic slice, rasterize pinchouts to a mask, convert both
    to tensors, then apply `augmentations.aug_transform`.

    Args:
        seismic: `GEN_SHAPE` seismic slice.
        pinchouts: `(N, 2)` int array of `(x, y)` pinchout coordinates in `GEN_SHAPE` space.

    Returns:
        tuple[Tensor, Tensor, int]: `(seismic, pinchouts_mask, n_pinchouts)`, where
            `seismic` and `pinchouts_mask` are `MODEL_SHAPE` tensors and `n_pinchouts`
            is the pinchout count after cropping (before augmentation).
    """
    seismic, pinchouts = cut_transform(seismic, pinchouts)

    seismic = seismic_transform(seismic)
    n_pinchouts = len(pinchouts)
    pinchouts = mask_transform(pinchouts)

    seismic, pinchouts = np2tensor_transform(seismic, pinchouts)
    seismic, pinchouts = aug_transform(seismic, pinchouts)
    return seismic, pinchouts, n_pinchouts


def to_tensor_transform(x: list[NDArray]) -> Tensor:
    """Stack a list of same-shaped arrays into a single `float32` tensor."""
    as_np = np.stack(x, axis=0, dtype=np.float32)
    as_tensor = torch.as_tensor(as_np)
    return as_tensor


def batch_stacks(batch: list[tuple[Tensor, Tensor, int]]) -> tuple[Tensor, Tensor, Tensor]:
    """
    Stack a list of `transform()` outputs into batched tensors.

    Args:
        batch: List of `(seismic, pinchouts_mask, n_pinchouts)` samples.

    Returns:
        tuple[Tensor, Tensor, Tensor]: Batched `(seismic, pinchouts_mask, n_pinchouts)`,
            with shapes `(B, C, H, W)`, `(B, C, H, W)`, and `(B,)` respectively.
    """
    seismic, pinchouts, n_pinchouts = zip(*batch)
    seismic = torch.stack(seismic)
    pinchouts = torch.stack(pinchouts)
    n_pinchouts = torch.as_tensor(n_pinchouts)
    return seismic, pinchouts, n_pinchouts


# endregion: Transforms


class DatasetFlags:
    """
    3-bit bitmask selecting which of `{Naive, Informed, Waveform}` a
    `CombinedDataLoader` should include.

    `NAIVE = 1`, `INFORMED = 2`, `WAVEFORM = 4`; combine by summing/OR-ing,
    e.g. `DatasetFlags(5)` enables Naive + Waveform, `DatasetFlags(7)` enables all three.
    """

    _NAIVE_MASK = 1
    _INFORMED_MASK = 2
    _WAVEFORM_MASK = 4

    def __init__(self, flags: int):
        """
        Args:
            flags: Bitmask in `[0, 7]`; see class docstring for bit meanings.

        Raises:
            ValueError: If `flags` is outside `[0, 7]`.
        """
        if flags < 0 or flags > 7:
             raise ValueError(f"Flags integer must be in the range [0, 7], got {flags}")

        self.naive = bool(flags & self._NAIVE_MASK)
        self.informed = bool(flags & self._INFORMED_MASK)
        self.waveform = bool(flags & self._WAVEFORM_MASK)

    @property
    def name(self) -> str:
        """Short code for the enabled datasets, e.g. `'NIW'`, `'NW'`, or `'E'` if none are enabled."""
        types = ''
        if self.naive:
            types += 'N'
        if self.informed:
            types += 'I'
        if self.waveform:
            types += 'W'

        if types == '':
            types = 'E'

        return types

    def is_empty(self) -> bool:
        """True if no dataset is enabled (equivalent to `flags == 0`)."""
        return self.name == 'E'



class CombinedDataLoader:
    """
    Batches interleaved samples from multiple parallel `MPDataIterator`s, one
    per dataset enabled in `dataset_flags`.

    `length` and `n_workers` are split as evenly as possible across the
    enabled datasets (remainder going to the first datasets). Each epoch
    (`for batch in loader`) reshuffles the interleaving order, then for every
    sample pulls the next item from that sample's assigned dataset, applies
    `pinchouts_jitter_transform` (if `add_jitter`) and `transform`, and stacks
    completed batches with `batch_stacks`.
    """

    def __init__(self, dataset_flags: DatasetFlags, length: int, batch_size: int, add_jitter: bool,
                 rng: Gen = None, n_workers: int = None, chunk_size: int = 25):
        """
        Args:
            dataset_flags: Selects which of `{Naive, Informed, Waveform}` to include; must not be empty.
            length: Total number of samples per epoch, split across the enabled datasets.
            batch_size: Number of samples per yielded batch.
            add_jitter: If True, jitter pinchout coordinates by up to +/-3px before cropping.
            rng: Random number generator for shuffling and per-dataset seeding. Defaults
                to `np.random.default_rng()`.
            n_workers: Total worker processes, split across the enabled datasets' `MPDataIterator`s.
                Must be `>= len(enabled datasets)`. Defaults to `get_cpu_count()`.
            chunk_size: Samples generated per worker task, forwarded to each `MPDataIterator`.

        Raises:
            ValueError: If `n_workers` is fewer than the number of enabled datasets.
        """

        assert not dataset_flags.is_empty()

        # Init self
        self._n_samples = length
        self._batch_size = batch_size
        self._rng = rng or np.random.default_rng()
        self.t_length = int(np.ceil(self._n_samples / self._batch_size))
        self.add_jitter = add_jitter

        # Init DataGenerator(s)
        datasets = []
        if dataset_flags.naive:
            datasets.append(Naive())
        if dataset_flags.informed:
            datasets.append(Informed())
        if dataset_flags.waveform:
            datasets.append(Waveform())

        # Init datasets lengths
        lengths = [length // len(datasets)] * len(datasets)
        for i in range(length % len(datasets)):
            lengths[i] += 1

        # Init datasets indexes
        idx = [np.full(length, i, dtype=int) for i, length in enumerate(lengths)]
        self.datasets_idx = np.concatenate(idx)

        # Init n_workers
        n_workers = n_workers if n_workers is not None else get_cpu_count()
        print(f'Using n_workers: {n_workers}')
        if n_workers < len(datasets):
            raise ValueError('Number of workers should be at least as the number of datasets')

        n_workers_per_dataset = [n_workers // len(datasets)] * len(datasets)
        for i in range(n_workers % len(datasets)):
            n_workers_per_dataset[i] += 1

        # Init data iterators
        self.data_iterators = []
        for dataset, length, n_workers in zip(datasets, lengths, n_workers_per_dataset):
            self.data_iterators.append(
                MPDataIterator(
                    data_generator=dataset,
                    length=length,
                    num_workers=n_workers,
                    chunk_size=chunk_size,
                    rng=self._rng.spawn(1)[0]
                )
            )


    def __len__(self) -> int:
        """Number of batches yielded per epoch (`ceil(length / batch_size)`)."""
        return self.t_length


    def __iter__(self):
        """Yield `(seismic, pinchouts_mask, n_pinchouts)` batches for one epoch, in a freshly shuffled dataset order."""
        dataset_idx = self._rng.permutation(self.datasets_idx)
        datasets = [iter(it) for it in self.data_iterators]

        batch = []
        for i in dataset_idx:
            seismic, pinchouts = next(datasets[i])
            if self.add_jitter:
                pinchouts = pinchouts_jitter_transform(self._rng, pinchouts)
            sample = transform(seismic, pinchouts)
            batch.append(sample)
            if len(batch) == self._batch_size:
                yield batch_stacks(batch)
                batch = []
        if len(batch) > 0:
            yield batch_stacks(batch)
