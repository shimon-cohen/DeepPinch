from abc import ABC, abstractmethod
import numpy as np
from numpy.random import Generator as Gen
from numpy.typing import NDArray
import multiprocessing as mp
from collections import deque

from .geo_based import waveform_generate_seismic, informed_generate_seismic
from .naive_lines import naive_generate_seismic


# region: DataGenerators

class DataGenerator(ABC):
    """
    Base class for a synthetic (seismic, pinchouts) sample generator.

    Subclasses implement `_generate_sample` around one of the module-level
    `*_generate_seismic` functions; `generate_chunk` is the unit of work a
    `MPDataIterator` dispatches to a worker process.
    """

    @abstractmethod
    def _generate_sample(self, rng: Gen) -> tuple[NDArray, NDArray]:
        """Generate a single sample using the provided random number generator.

        Args:
            rng: Random number generator to use for sample generation

        Returns:
            tuple[NDArray, NDArray]: `(seismic, pinchouts)`, where `seismic` is a
                `GEN_SHAPE` float array and `pinchouts` is an `(N, 2)` int array
                of `(x, y)` pinchout coordinates.
        """
        raise NotImplementedError('Subclasses must implement generate_sample method')


    def __try_until_success_warper(self, rng: Gen) -> tuple[NDArray, NDArray]:
        """Call `_generate_sample`, retrying up to 10 times on any exception."""
        for _ in range(10):
            try:
                return self._generate_sample(rng)
            except Exception:
                continue
        raise Exception('Failed to generate data after 10 tries')


    def generate_chunk(self, seed: int, chunk_size: int) -> list[tuple[NDArray, NDArray]]:
        """Generate `chunk_size` samples from a single seed.

        This is the function submitted to worker processes by `MPDataIterator`;
        each call owns its own `np.random.default_rng(seed)` so chunks are
        independent and reproducible.

        Args:
            seed: Seed used to build this chunk's random number generator.
            chunk_size: Number of samples to generate.

        Returns:
            list[tuple[NDArray, NDArray]]: `chunk_size` `(seismic, pinchouts)` samples.
        """
        rng = np.random.default_rng(seed)
        chunk = [self.__try_until_success_warper(rng) for _ in range(chunk_size)]
        return chunk


class Waveform(DataGenerator):
    """Generator wrapping `geo_based.waveform_generate_seismic` (waveform-based geological modeling)."""

    def _generate_sample(self, rng) -> tuple[NDArray, NDArray]:
        return waveform_generate_seismic(rng)


class Informed(DataGenerator):
    """Generator wrapping `geo_based.informed_generate_seismic` (facies/surface-based geological modeling)."""

    def _generate_sample(self, rng) -> tuple[NDArray, NDArray]:
        return informed_generate_seismic(rng)


class Naive(DataGenerator):
    """Generator wrapping `naive_lines.naive_generate_seismic` (simple layered-impedance modeling)."""

    def _generate_sample(self, rng) -> tuple[NDArray, NDArray]:
        return naive_generate_seismic(rng)

# endregion: DataGenerators


# region: MPDataIterator

class MPDataIterator():
    """
    Parallel sample iterator for a single `DataGenerator`.

    On each `__iter__`, `length` samples are split into `chunk_size`-sized,
    independently-seeded chunks. Every chunk is submitted as a
    `DataGenerator.generate_chunk` call to a `multiprocessing.Pool` of
    `num_workers` processes, so chunks are generated concurrently. Samples
    are yielded chunk-by-chunk in submission order (not completion order),
    making output deterministic for a fixed `rng` regardless of scheduling.
    """

    def __init__(
        self,
        data_generator: DataGenerator,
        length : int,
        num_workers: int,
        chunk_size: int,
        rng: Gen = None
    ):
        """
        Args:
            data_generator: Generator used to produce each chunk's samples.
            length: Total number of samples to yield per full iteration.
            num_workers: Number of worker processes in the `multiprocessing.Pool`.
            chunk_size: Number of samples generated per worker task.
            rng: Random number generator used to derive per-chunk seeds. Defaults
                to `np.random.default_rng()`.
        """
        self.data_generator = data_generator
        self.length = length
        self.num_workers = num_workers
        self.chunk_size = chunk_size
        self.rng = rng or np.random.default_rng()


    def __len__(self):
        """Return the total number of samples produced per full iteration."""
        return self.length


    def __iter__(self):
        """Yield `length` `(seismic, pinchouts)` samples, generated in parallel chunks."""
        # Init params
        seeds = self.rng.choice(2**32, size=self.length // self.chunk_size + 1, replace=False)
        chunk_sizes = np.full_like(seeds, fill_value=self.chunk_size)
        if self.length % self.chunk_size == 0:
            seeds = seeds[:-1]
            chunk_sizes = chunk_sizes[:-1]
        else:
            chunk_sizes[-1] = self.length % self.chunk_size

        # Run
        with mp.Pool(processes=self.num_workers) as pool:
            results = deque()
            for params in zip(seeds, chunk_sizes):
                results.append(pool.apply_async(self.data_generator.generate_chunk, params))

            for _ in range(len(results)):
                chunk_res_async = results.popleft()
                for res in chunk_res_async.get():
                    yield res


# endregion: MPDataIterator
