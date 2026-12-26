import numpy as np
from numpy.random import Generator as Gen
from enum import Enum
from numpy.typing import NDArray

from ..utils import GEN_SHAPE


# region: Line-Utils
class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y


class Line:
    def __init__(self, x, y, impedance_class=None):
        self.x: NDArray[np.integer] = x.astype(int)
        self.y: NDArray = y
        self.impedance_class = impedance_class


class Slope(Enum):
    FLAT = 1  # almost flat (up to 0.2)
    MIDDLE = 2  # middle (up to 1)
    HARD = 3  # hard (up to 3)

    def generate_value(self, rng: Gen):
        if self == Slope.FLAT:
            return -rng.uniform(0, 0.1)
        elif self == Slope.MIDDLE:
            return -rng.uniform(0.1, 0.5)
        elif self == Slope.HARD:
            return -rng.uniform(0.5, 1)


all_slopes_combinations = [
    (Slope.FLAT, Slope.FLAT, Slope.FLAT),
    (Slope.FLAT, Slope.FLAT, Slope.MIDDLE),
    (Slope.FLAT, Slope.FLAT, Slope.HARD),
    (Slope.FLAT, Slope.MIDDLE, Slope.MIDDLE),
    (Slope.FLAT, Slope.MIDDLE, Slope.HARD),
    (Slope.MIDDLE, Slope.MIDDLE, Slope.MIDDLE),
]

# The slopes can be in any order so we need to use weighted probabilities.
all_slopes_probs = []
for c in all_slopes_combinations:
    # it easier than calculating it mathematically
    if len(set(c)) == 1:
        all_slopes_probs.append(1)
    elif len(set(c)) == 2:
        all_slopes_probs.append(3)
    else:
        all_slopes_probs.append(6)
all_slopes_probs = np.array(all_slopes_probs) / np.sum(all_slopes_probs)


# endregion: Line-Utils


# region: Line-Generator

def smooth_line(line: Line, ker_size) -> None:
    """
    Apply smooth on the valid points and leave the edges as they are.
    The smooth is a simple averaging filter.
    """
    if ker_size == 0:
        return

    if ker_size % 2 == 0:
        ker_size -= 1
    ker = np.ones(ker_size) / ker_size
    smoothed = np.convolve(line.y, ker, mode='valid')
    line.y[ker_size // 2: len(line.y) - (ker_size // 2)] = smoothed


def _create_simple_line(x0, x1, slope, y0):
    x = np.arange(x0, x1 + 1, dtype=int)
    y = slope * (x - x0) + y0
    return x, y


def create_line(xs, slopes, ker_size=11):
    x0, y0 = xs[0], 0
    x, y = np.empty(1, dtype=int), np.empty(1)
    for x1, slope in zip(xs[1:], slopes):
        curr_x, curr_y = _create_simple_line(x0, x1, slope, y0)
        x, y = np.concatenate([x[:-1], curr_x]), np.concatenate([y[:-1], curr_y])
        x0, y0 = x1, y[-1]  # x1 == x[-1]

    line = Line(x, y)
    smooth_line(line, ker_size)
    line.y = line.y.astype(int)
    return line


def generate_line_slopes(rng: Gen) -> list[Slope]:
    #  Generate slope types
    slope_types: list[Slope] = rng.choice(all_slopes_combinations, p=all_slopes_probs)
    rng.shuffle(slope_types)

    prev_slope_type = None
    slopes = []
    for slope_type in slope_types:
        if slope_type != prev_slope_type:
            slopes.append(slope_type.generate_value(rng))
            prev_slope_type = slope_type

    return slopes


def generate_line_part_indexes(rng: Gen, n_parts):
    idx = [0] * (n_parts + 1)
    idx[1:-1] = rng.integers(GEN_SHAPE[0] // 5, 4 * GEN_SHAPE[0] // 5, size=n_parts - 1)
    idx[-1] = GEN_SHAPE[0] - 1
    idx = np.array(sorted(idx))
    return idx


def generate_line(rng: Gen) -> Line:
    slopes = generate_line_slopes(rng)
    xs = generate_line_part_indexes(rng, len(slopes))
    return create_line(xs, slopes, ker_size=rng.integers(5, 21))


def generate_single_noise_line(rng: Gen):
    x0, y0 = rng.integers(low=0, high=GEN_SHAPE)
    x1 = x0 + rng.integers(1, 10)
    slope_prob = rng.uniform()
    if slope_prob < 1 / 3:
        slope = rng.uniform(-5, 5)
    elif slope_prob < 2 / 3:
        slope = rng.uniform(-1, 1)
    else:
        slope = rng.uniform(-0.1, 0.1)

    line = create_line([x0, x1], [slope], ker_size=1)
    line.y += y0
    return line


# endregion: Line-Generator
