import numpy as np
from numpy.random import Generator as Gen
from scipy import signal
from enum import Enum

from numpy.typing import NDArray

from . import multiple_lines_generator as mlg
from ..utils import GEN_SHAPE



class CutKerMode(Enum):
    CUT_ABOVE = 0
    CUT_BELOW = 1
    CUT_SIDES = 2  # cuts above and bellow
    NO_CUT = 3  # shrinks and expands the kernel


def generate_impedance_vals(rng: Gen, size: int = None) -> NDArray:
    return rng.uniform(2.5, 6, size=size)


def generate_near_water_vals(rng: Gen, size: int = None) -> NDArray:
    return rng.uniform(1.48, 2.3, size=size)


def add_noise_line(rng: Gen, impedance: NDArray) -> NDArray:
    noise_lines = mlg.generate_noise_lines(rng)
    for line in noise_lines:
        base_val, widths = generate_impedance_vals(rng), rng.integers(1, 5, endpoint=True, size=len(line.x))
        val_noise_scale = base_val / 10
        for x, y, w in zip(line.x, line.y, widths):
            y_len = min(y + w, GEN_SHAPE[1]) - y
            impedance[y:y + y_len, x] = base_val + rng.uniform(-val_noise_scale, val_noise_scale, size=y_len)

    return impedance


def cut_impedance_ker(base_ker: NDArray, ker_sizes: NDArray, ker_mode: CutKerMode) -> list[NDArray]:
    cut_lens = len(base_ker) - ker_sizes
    base_y_idx = np.linspace(0, len(base_ker), num=len(base_ker), endpoint=False)
    kernels = []
    for cut_len, ker_size in zip(cut_lens, ker_sizes):
        if ker_mode == CutKerMode.CUT_ABOVE:
            kernels.append(base_ker[cut_len:])
        if ker_mode == CutKerMode.CUT_BELOW:
            kernels.append(base_ker[:ker_size])
        elif ker_mode == CutKerMode.CUT_SIDES:
            if cut_len % 2 == 0:
                kernels.append(base_ker[cut_len // 2:len(base_ker) - (cut_len // 2)])
            else:
                kernels.append(base_ker[cut_len // 2 + 1:len(base_ker) - (cut_len // 2)])
        elif ker_mode == CutKerMode.NO_CUT:
            y_idx = np.linspace(0, len(base_ker), num=ker_size, endpoint=False)
            kernels.append(np.interp(y_idx, base_y_idx, base_ker))
        else:
            raise ValueError('Invalid ker_mode')

    return kernels


def generate_impedance_ker(rng: Gen, ys: NDArray, lower_ys: NDArray,
                           ker_mode: CutKerMode, base_value: float, base_width: int) -> list[NDArray]:
    kernels_sizes = lower_ys - ys
    # Calculate kernels size.
    if ker_mode == CutKerMode.NO_CUT:
        ker_size = int(np.mean(kernels_sizes))
    else:
        ker_size = int(np.max(kernels_sizes))

    # Create base kernel
    n_min_max_points = ker_size // base_width
    if n_min_max_points < 1:
        base_ker = np.full(ker_size, fill_value=base_value)
    else:
        min_max_points_idx = np.sort(rng.integers(1, ker_size, size=n_min_max_points, endpoint=False))
        min_max_points_vals = generate_impedance_vals(rng, size=n_min_max_points)
        min_max_points_idx[0], min_max_points_vals[0] = 0, base_value
        base_ker = np.interp(x=np.arange(ker_size), xp=min_max_points_idx, fp=min_max_points_vals)

    # Create (and return all kernels)
    return cut_impedance_ker(base_ker, kernels_sizes, ker_mode)


def generate_ker_modes(rng: Gen, n_lines: int) -> list[CutKerMode]:
    all_modes = np.array([CutKerMode.CUT_BELOW, CutKerMode.CUT_SIDES, CutKerMode.NO_CUT])
    if rng.uniform() < 0.9:
        return [rng.choice(all_modes)] * n_lines
    else:
        return list(rng.choice(all_modes, size=n_lines, replace=True))


def create_impedance(rng: Gen, lines: list[mlg.Line], points: list[mlg.Point]) -> tuple[NDArray, list[mlg.Point]]:
    """
    Assume lines are sorted.
    """
    points = [mlg.Point(p.x, -p.y) for p in points]
    lines = [mlg.Line(l.x, -l.y, l.impedance_class) for l in lines]

    # Values are in 10k, There should be normalization at the end so it doesn't matter.
    # Init with water.
    impedance = np.full(GEN_SHAPE, fill_value=1.48, dtype=float)
    lower_y = np.full(GEN_SHAPE[0], fill_value=GEN_SHAPE[0], dtype=int)

    impedance_classes, used_impedance_classes = {l.impedance_class for l in lines}, set()
    base_values = {c: generate_impedance_vals(rng) for c in impedance_classes}
    base_widths = {c: rng.integers(1, 6, endpoint=True) for c in impedance_classes}
    same_value, same_width = rng.uniform() < 1, rng.uniform() < 0.5
    ker_modes = generate_ker_modes(rng, len(lines))

    for i, (l, ker_mode) in enumerate(reversed(list(zip(lines, ker_modes)))):
        base_value = base_values[l.impedance_class] if same_value else generate_impedance_vals(rng)
        base_width = base_widths[l.impedance_class] if same_width else rng.integers(1, 6, endpoint=True)

        curr_lower_y = lower_y[l.x]

        kernels = generate_impedance_ker(rng, l.y, curr_lower_y, ker_mode, base_value, base_width)
        for x, y, low_y, ker in zip(l.x, l.y, curr_lower_y, kernels):
            impedance[y:low_y, x] = ker

        lower_y[l.x] = l.y

    impedance = add_noise_line(rng, impedance)
    noise_level = rng.uniform(0.001, 0.3)
    impedance += rng.normal(loc=0, scale=noise_level, size=impedance.shape)
    return impedance, points


def create_ricker_kernel(size, scale) -> NDArray:
    """
    Alternative to scipy.signal.ricker (they removed it).
    """
    A = 2 / (np.sqrt(3 * scale) * (np.pi ** 0.25))
    f = lambda x: A * (1 - (x / scale) ** 2) * np.exp(-0.5 *( x / scale) ** 2)
    ker = np.arange(size) - size // 2
    return f(ker)


def create_seismic(rng: Gen, impedance: NDArray) -> NDArray:
    upper, lower = impedance[:-1], impedance[1:]
    reflection = (upper - lower) / (upper + lower)
    ricker_kernel = create_ricker_kernel(rng.integers(3, 5, endpoint=True), 1)
    seismic = signal.convolve(reflection, ricker_kernel[:, np.newaxis], mode='same')
    return seismic


def create_sample(rng: Gen) -> tuple[NDArray, NDArray]:
    lines, pinchouts = mlg.generate_lines_with_pinchouts(rng)
    impedance, pinchouts = create_impedance(rng, lines, pinchouts)
    seismic = create_seismic(rng, impedance)

    seismic = seismic.T
    pinchouts = np.array([[p.x, p.y] for p in pinchouts])

    if len(pinchouts) == 0:
        pinchouts = np.zeros((0, 2))

    pinchouts = pinchouts.round().astype(int)
    return seismic, pinchouts
