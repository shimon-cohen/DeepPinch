# Synthetic generators

Three generators create labeled synthetic seismic slices: `Naive`, `Informed` and `Waveform`. Each sample is a `(seismic, pinchouts)` pair:

- `seismic`: a 2D `float` array, ordered `(x, depth)`. The shape is `(150, 150)` (`GEN_SHAPE` in `utils.py`), or `(150, 149)` for `Naive`.
- `pinchouts`: an `(N, 2)` integer array of `(x, depth)` pinch-out coordinates.

## Quick start: the combined, multiprocess data loader

The primary entry point is `CombinedDataLoader`. It runs all three
generators (`Naive`, `Informed`, `Waveform`) in parallel worker processes,
interleaves their output, and yields ready-to-train `torch.Tensor` batches:

```python
import numpy as np
from deeppinch.synth_generators.data_loader import CombinedDataLoader, DatasetFlags

rng = np.random.default_rng(seed=5457445)

data_loader = CombinedDataLoader(
    dataset_flags=DatasetFlags(7),   # 1=Naive, 2=Informed, 4=Waveform, combine by summing
    length=100,                      # total samples per epoch, split ~evenly across enabled datasets
    batch_size=32,
    add_jitter=True,                 # randomly jitter pinchout coordinates by up to 3px
    n_workers=5,                     # must be >= number of enabled datasets; defaults to CPU count
    chunk_size=10,                   # samples generated per worker task
    rng=rng,
)

print(len(data_loader))  # number of batches per epoch

for seismic, pinchouts, n_pinchouts in data_loader:
    # seismic: (B, C, H, W) torch.Tensor
    # pinchouts: (B, C, H, W) torch.Tensor mask
    # n_pinchouts: (B,) torch.Tensor, count of pinchouts per sample
    ...
```

`DatasetFlags` is a 3-bit bitmask selecting which generators to include:

| Flag | Value | Enables |
|---|---|---|
| `NAIVE` | `1` | `Naive` |
| `INFORMED` | `2` | `Informed` |
| `WAVEFORM` | `4` | `Waveform` |

Combine flags by adding/OR-ing the values, e.g. `5` = `Naive + Waveform`,
`7` = all three. `dataset_flags` cannot be empty.

Each epoch (`for batch in data_loader`) reshuffles the interleaving order of
dataset samples. Samples are center-cropped from `GEN_SHAPE` (`utils.py`,
default `150x150`) down to `MODEL_SHAPE` (`augmentations.py`, default
`128x128`) before batching.

## Architecture

```
CombinedDataLoader (data_loader.py)
├─ DatasetFlags            selects a subset of {Naive, Informed, Waveform}
├─ MPDataIterator (Naive)      \
├─ MPDataIterator (Informed)    >  one per enabled dataset, run in parallel
├─ MPDataIterator (Waveform)   /
└─ per-sample transform: crop to MODEL_SHAPE, jitter, augment, batch to Tensor
```

**1. Generators.** Each dataset type is a `DataGenerator` subclass
(`mp_data_iterators.py`) wrapping one sample function:

| Class | Sample function | Module |
|---|---|---|
| `Naive` | `naive_generate_seismic` | `naive_lines/seismic_generator.py` |
| `Informed` | `informed_generate_seismic` | `geo_based/informed_creation/seismic.py` |
| `Waveform` | `waveform_generate_seismic` | `geo_based/waveform_2d/seismic_generator.py` |

`DataGenerator.generate_chunk(seed, chunk_size)`
retries a failed sample (e.g. degenerate geometry) up to 10 times before
raising, and is the unit of work dispatched to worker processes.

**2. Wrapping a single dataset with `MPDataIterator`.** `MPDataIterator`
(`mp_data_iterators.py`) takes one `DataGenerator`, a total `length`, and
`num_workers`. On iteration it:

1. Splits `length` into `chunk_size`-sized chunks, each assigned an
   independent random seed.
2. Submits every chunk to a `multiprocessing.Pool(num_workers)` via
   `apply_async`, so chunks are generated concurrently across worker
   processes.
3. Yields samples chunk-by-chunk in submission order (`popleft` on a FIFO
   queue of pending results). Computation is parallel, and output order is
   deterministic given the same `rng`.

**3. Combining multiple loaders with `CombinedDataLoader`.**
`CombinedDataLoader` (`data_loader.py`) instantiates one `MPDataIterator` per
dataset enabled in `dataset_flags`, splitting both `length` and `n_workers`
as evenly as possible across them (remainder going to the first datasets).
On each epoch it:

1. Builds an array of dataset indices, sized `length`, each value
   pre-assigned to one dataset in proportion to that dataset's share of
   `length`, and shuffles it with `rng.permutation`.
2. Walks the shuffled index array, pulling the next sample from the
   corresponding dataset's `MPDataIterator` and applying jitter, cropping,
   normalization, and torch augmentation (`augmentations.py`) to it.
3. Groups the transformed samples into `batch_size` batches and stacks them
   into `torch.Tensor`s.

This means the three generators run as independent worker pools that are
merged only at the sample level, not the process level. Each dataset type
keeps its own dedicated workers for the whole epoch.

## Single-sample usage (no torch, no multiprocessing)

For raw samples without batching/augmentation, call the generators directly:

```python
import numpy as np
from deeppinch.synth_generators.naive_lines import naive_generate_seismic
from deeppinch.synth_generators.geo_based import informed_generate_seismic, waveform_generate_seismic

rng = np.random.default_rng(seed=42)

seismic, pinchouts = naive_generate_seismic(rng)
seismic, pinchouts = informed_generate_seismic(rng)
seismic, pinchouts = waveform_generate_seismic(rng)
```

Or via the `DataGenerator` wrapper (used internally by `MPDataIterator`),
which retries failed generations:

```python
from deeppinch.synth_generators.mp_data_iterators import Naive

chunk = Naive().generate_chunk(seed=42, chunk_size=8)  # list[(seismic, pinchouts)]
```

## Configuration

- `utils.py: GEN_SHAPE`, the `(150, 150)` full generation canvas size used by all three generators. Changing it affects every generator (they all read `from ...utils import GEN_SHAPE`).
- `augmentations.py: MODEL_SHAPE`, the `(128, 128)` size samples are center-cropped to before batching in `CombinedDataLoader`. Must be `<= GEN_SHAPE` in both dimensions.
