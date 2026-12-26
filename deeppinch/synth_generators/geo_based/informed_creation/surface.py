"""
## Model Constants

- **Domain size**: SIZE
- **Control points per layer**: 3-10 (random integer)
- **Base layer vertical variation**: ±5 units
- **Number of stratigraphic layers**: 3-6 (random integer)
- **Layer vertical spacing**: 10 to (SIZE-11) units
- **Rotation angle range**: -π/2 to 0 radians
- **Layer depth values**: 0-25 units
- **Interpolation points per layer**: SIZE/4
- **Global deformation probability**: 0.2
- **Local deformation probability**: 0.5
- **Local perturbation points**: 15±5 (normal distribution, clipped 1-50)
- **Local deformation amplitude**: ±5 units

"""


import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import RBFInterpolator

from ...utils import GEN_SHAPE


def _generate_global_bending_points(rng: np.random.Generator) -> NDArray:
    # Create lines
    n_base_points = rng.integers(low=0, high=6)
    base_x = np.sort(np.concatenate([[0], rng.uniform(0, GEN_SHAPE[0], size=n_base_points), [GEN_SHAPE[0] - 1]]))
    base_y = np.sort(rng.uniform(low=0, high=25, size=n_base_points + 2))

    return np.stack([base_x, base_y], axis=1)



def create_surface_from_points(points: NDArray) -> NDArray[np.float64]:
    interp = RBFInterpolator(y=points[:, :1], d=points[:, 1], smoothing=9)

    grid_x = np.arange(GEN_SHAPE[0])
    grid_y = interp(grid_x[:, np.newaxis])
    return grid_y


def generate_surface(rng: np.random.Generator) -> NDArray[np.float64]:
    # Create base bending surface
    if rng.random() < 0.3:
        points = _generate_global_bending_points(rng)
        surface = create_surface_from_points(points)
    else:
        surface = np.zeros(GEN_SHAPE[0])

    # Create local bending
    if rng.random() < 0.5:
        n_bending_points = int(np.clip(rng.normal(loc=5, scale=2), a_min=1, a_max=10))
        x = np.concatenate([[0], rng.uniform(low=0, high=GEN_SHAPE[0] - 1, size=n_bending_points), [GEN_SHAPE[0] - 1]])
        y_diff = np.concatenate([[0], rng.uniform(low=-5, high=5, size=n_bending_points), [0]])

        points = np.stack([x, y_diff], axis=1)

        surface += create_surface_from_points(points)

    return surface

