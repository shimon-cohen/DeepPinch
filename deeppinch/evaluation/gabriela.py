"""Loading of the labeled Gabriela crops, see data/README.md for the file format."""
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .metrics import _points_to_mask
from .stats import FpMode

# Values of label_mask
UNLABELED, PINCHOUT, MAYBE, NEGATIVE = 0, 1, 2, 3

# How false positives are counted in each benchmark
BENCHMARKS = {
    'hard_commit': FpMode.DISTANCE_BASED,        # everything that is not a pinch-out is negative
    'partial_labels': FpMode.ON_NEGATIVE_PIXEL,  # only the pixels marked as negative count
    'three_way': FpMode.ON_UNLABELED_PIXEL,      # everything except the "maybe" pixels counts
}


@dataclass
class Crops:
    files: list[str]
    seismic: NDArray           # (n, 128, 128), ordered (x, depth)
    label_coords: list[NDArray]  # n arrays of (x, depth) points, each (n_pinchouts, 2)
    label_mask: NDArray        # (n, 128, 128), see the values above

    @property
    def pinchouts(self) -> NDArray:
        """(n, 128, 128) masks, 1 at each pinch-out."""
        return np.stack([_points_to_mask(c, m.shape) for c, m in zip(self.label_coords, self.label_mask)])


def load_benchmark(data_dir: str, name: str) -> Crops:
    """Loads one benchmark, in the order of crops.csv (which is also the order of predictions.npz)."""
    data_dir = Path(data_dir)
    with open(data_dir / 'crops.csv', newline='') as f:
        files = [row['file'] for row in csv.DictReader(f) if row['benchmark'] == name]
    if not files:
        raise ValueError(f'No crops of benchmark {name!r} in {data_dir / "crops.csv"}')

    seismic, coords, masks = [], [], []
    for file in files:
        with np.load(data_dir / name / file) as crop:
            seismic.append(crop['seismic'])
            coords.append(crop['label_coords'])
            masks.append(crop['label_mask'])
    return Crops(files, np.stack(seismic), coords, np.stack(masks))


def negative_masks(label_mask: NDArray, fp_mode: FpMode) -> NDArray | None:
    if fp_mode == FpMode.DISTANCE_BASED:
        return None
    if fp_mode == FpMode.ON_UNLABELED_PIXEL:
        return (label_mask != PINCHOUT) & (label_mask != MAYBE)
    return label_mask == NEGATIVE
