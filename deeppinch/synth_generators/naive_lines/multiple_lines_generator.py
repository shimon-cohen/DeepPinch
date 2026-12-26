import numpy as np
from numpy.random import Generator as Gen
from itertools import combinations
import networkx as nx

from .single_line_generator import Line, Point, generate_line, generate_single_noise_line
from ..utils import GEN_SHAPE



# region: Seismic-Lines

class BadException(Exception):
    counter = 0

    def __init__(self, msg):
        BadException.counter += 1
        super().__init__(msg)


def select_continuous_sequence(rng: Gen, line: Line) -> None:
    # 1. Split the array into continuous sequences
    # Calculate differences between consecutive elements
    diffs = np.diff(line.x)

    # Find where sequences break (diff > 1)
    break_points = np.where(diffs > 1)[0]

    # Use break points to create slice indices
    indices = np.zeros(len(break_points) + 2, dtype=int)
    indices[1:-1] = break_points + 1
    indices[-1] = len(line.x)

    # 2. Create array with size of each slice
    slice_sizes = np.diff(indices)

    # 3. Generate the slice to save based on probability proportional to size
    probs = slice_sizes / np.sum(slice_sizes)
    selected_idx = rng.choice(len(slice_sizes), p=probs)

    # 4. Return the selected slice
    start_idx = indices[selected_idx]
    end_idx = indices[selected_idx + 1]
    line.x, line.y = line.x[start_idx:end_idx], line.y[start_idx:end_idx]


def cut_l2_based_on_l1(rng: Gen, l1: Line, l2: Line) -> None:
    _, comm1, comm2 = np.intersect1d(l1.x, l2.x, assume_unique=True, return_indices=True)
    if len(comm1) > 0:
        if np.any(comm2[l2.y[comm2] >= l1.y[comm1]]):
            # delete instead of create new one directly to keep the not common part.
            l2_not_above_l1 = comm2[l2.y[comm2] <= l1.y[comm1]]
            l2.x, l2.y = np.delete(l2.x, l2_not_above_l1), np.delete(l2.y, l2_not_above_l1)

        _, comm1, comm2 = np.intersect1d(l1.x, l2.x, assume_unique=True, return_indices=True)
        if np.all(np.abs(l1.y[comm1] - l2.y[comm2]) < 5):
            l2.x, l2.y = np.array([]), np.array([])


def generate_multiple_lines(rng: Gen):
    # Generate lines
    n_main_lines = rng.integers(5, 20)
    lines = [generate_line(rng) for _ in range(n_main_lines)]
    y0s = rng.integers(0, GEN_SHAPE[1], size=len(lines))
    for line, y0 in zip(lines, y0s):
        line.y -= y0

    # Delete out of image points
    for line, y0 in zip(lines, y0s):
        idx = line.y > -GEN_SHAPE[1]
        line.x, line.y = line.x[idx], line.y[idx]

    # Delete cutting points
    for l1, l2 in combinations(lines, 2):
        cut_l2_based_on_l1(rng, l1, l2)

    lines = [line for line in lines if len(line.x) > 5]
    [select_continuous_sequence(rng, line) for line in lines]
    lines = [line for line in lines if len(line.x) > 5]
    return lines


def make_pinchout_points(lines: list[Line], min_len=15, min_diff=10) -> list[Point]:
    pinchouts = []
    impedance_class = 0
    for l1, l2 in combinations(lines, 2):
        # Add impedance class for main line.
        if l1.impedance_class is None:
            l1.impedance_class = impedance_class
            impedance_class += 1

        _, comm1, comm2 = np.intersect1d(l1.x, l2.x, assume_unique=True, return_indices=True)
        close_points_idx = comm2[np.abs(l1.y[comm1] - l2.y[comm2]) <= 5]

        for idx in close_points_idx:
            # A line that starts at the image border was not cut there, so it's not a pinchout.
            if l2.x[idx] > 0 and (idx == 0 or l2.x[idx - 1] < l2.x[idx] - min_diff) and \
                    (len(l2.x) > idx + min_len and np.abs(l2.x[idx + min_len] - l2.x[idx] - min_len) < 3):
                pinchouts.append(Point(l2.x[idx], l2.y[idx]))
                l2.impedance_class = l1.impedance_class

    if lines[-1].impedance_class is None:
        lines[-1].impedance_class = impedance_class

    return pinchouts


def sort_lines(lines: list[Line]) -> list[Line]:
    def l1_le_l2(l1, l2):
        _, comm1, comm2 = np.intersect1d(l1.x, l2.x, assume_unique=True, return_indices=True)
        if len(comm1) == 0:
            return None
        if np.all(l1.y[comm1] <= l2.y[comm2]):
            return False
        elif np.all(l1.y[comm1] >= l2.y[comm2]):
            return True
        else:
            raise BadException('Cutting')

    G = nx.DiGraph()
    G.add_nodes_from(lines)

    # Add edges for known relations
    for l1, l2 in combinations(lines, 2):
        rel = l1_le_l2(l1, l2)
        # None, T, F, Rules: T: 1 < 2, F: 2 < 1, N: Continue
        # This is equal to check if None continue else add edge.
        if rel:
            G.add_edge(l1, l2)
        elif rel is not None:
            G.add_edge(l2, l1)

    # Compute transitive closure
    tc = nx.transitive_closure(G)

    # Perform topological sort on the transitive closure
    try:
        return list(nx.topological_sort(tc))
    except nx.NetworkXUnfeasible:
        # Handle cycles if they exist
        raise BadException('Cycle')


def generate_lines_with_pinchouts(rng: Gen) -> tuple[list[Line], list[Point]]:
    lines = generate_multiple_lines(rng)
    pinchouts = make_pinchout_points(lines)
    lines = sort_lines(lines)
    return lines, pinchouts


# endregion: Seismic-Lines


# region: Noise-Lines

def generate_noise_lines(rng: Gen):
    n_lines = rng.integers(1, 50)
    noise_lines = [generate_single_noise_line(rng) for _ in range(n_lines)]
    for line in noise_lines:
        condition = (0 < line.x) & (line.x < GEN_SHAPE[0] - 10)
        condition &= (0 < line.y) & (line.y < GEN_SHAPE[1] - 10)
        line.x, line.y = line.x[condition], line.y[condition]
    noise_lines = [line for line in noise_lines if len(line.x) > 0]
    return noise_lines

# endregion: Noise-Lines
