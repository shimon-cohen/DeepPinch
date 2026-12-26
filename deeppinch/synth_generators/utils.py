import numpy as np
from numpy.typing import NDArray


GEN_SHAPE = np.array([150, 150])


# Used for plotting
def heat_map_transform(points) -> NDArray:
    # [(y, x)]
    heat_map = np.zeros(GEN_SHAPE)
    # (e^-l2)
    x_idx, d_idx = np.indices(GEN_SHAPE)
    for p in points:
        x, d = p
        temp = (x_idx - x) ** 2 + (d_idx - d) ** 2
        temp = np.e ** (-0.1 * temp)
        heat_map = np.maximum(temp, heat_map)
    return heat_map
