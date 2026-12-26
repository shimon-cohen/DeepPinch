import numpy as np
from numpy.typing import NDArray
from itertools import combinations, product
import networkx as nx


from .surface import generate_surface
from ...utils import GEN_SHAPE


def sort_surfaces(surfaces: list[NDArray[np.float64]], low_to_high=False) -> list[NDArray[np.float64]]:
    """
    Assuming there is not fully equal surfaces.
    """
    G = nx.DiGraph()
    n = len(surfaces)
    G.add_nodes_from(range(n))  # Use indices as nodes

    # Add edges for known relations
    for i, j in combinations(range(n), 2):
        l1, l2 = surfaces[i], surfaces[j]
        rel = np.all(l1 <= l2)
        if rel:
            G.add_edge(i, j)
        else:
            G.add_edge(j, i)

    # Compute transitive closure
    tc = nx.transitive_closure(G)

    # Perform topological sort on the transitive closure
    sorted_indices = list(nx.topological_sort(tc))
    if low_to_high:
        sorted_indices = sorted_indices[::-1]
    return [surfaces[i] for i in sorted_indices]


def _generate_surfaces(rng: np.random.Generator) -> list[NDArray[np.float64]]:
    n_surfaces = rng.integers(low=5, high=15)
    y_idx = rng.choice(GEN_SHAPE[1] + 5, size=n_surfaces, replace=False) - 5

    # Add lowest surface so the entire image will be filled.
    if rng.random() < 0.5:
        lowest_idx = np.argmax(y_idx)
        y_idx[lowest_idx] = GEN_SHAPE[1] + 25

    surfaces = [generate_surface(rng) + base_y for base_y in y_idx]
    return surfaces


def _repeat_surface(rng: np.random.Generator, surface: NDArray[np.float64], diff) -> list[NDArray[np.float64]]:
    n_repeats = rng.uniform(low=diff * 0.1, high=diff * 0.5)
    n_repeats = int(np.clip(n_repeats, a_min=1, a_max=None))
    repeats_idx = np.sort(rng.choice(int(diff), size=n_repeats, replace=False))

    # Remove very close repetitions. after that the n_repeats is no longer correct value.
    spaced_repeat_idx = [repeats_idx[0]]
    for idx in repeats_idx[1:]:
        # Check if the difference between the current element and the last
        # element added to our result list meets the 'diff' requirement.
        if idx - spaced_repeat_idx[-1] >= 2:
            spaced_repeat_idx.append(idx)
    repeats_idx = np.array(spaced_repeat_idx)

    # Mode 1: Just copy surfaces.
    # Mode 2: Interpolate to some flat line.
    # Important!!! make sure the repeats don't cut each other.

    n_options = 2
    mode = rng.random()
    if mode < 1 / n_options:
        return list(surface[np.newaxis, :] - repeats_idx[:, np.newaxis])
    else:
        flat_top_val = surface.min() - diff
        t = repeats_idx / diff
        # broadcast beforehand just to make the code clearer
        surface, t = surface[np.newaxis, :], t[:, np.newaxis]
        return list((1 - t) * surface + t * flat_top_val)


def remove_empty_surfaces(surfaces: list[NDArray[np.float64]]) -> list[NDArray[np.float64]]:
    """
    IMPORTANT!!!
    Assuming the surfaces are sorted from lowest to highest.
    """
    good_surfaces = [surfaces[0]]
    # this also remove list of surfaces like (s1 - s0) = (s2 - s1) = 1. but it's "never" happens
    for low, high in zip(surfaces[:-1], surfaces[1:]):
        if np.any(high < low):
            good_surfaces.append(high)
    return good_surfaces


def _add_semi_surfaces(rng: np.random.Generator, surfaces: list[NDArray[np.float64]]) -> list[NDArray[np.float64]]:
    """
    IMPORTANT!!!
    Assuming the surfaces are sorted from lowest to highest.
    """
    all_surfaces = surfaces.copy()

    # Don't add surfaces above the topmost one (with prob half)
    # note that in the for loop we use surfaces[topmost_idx - 1]
    # so it's not enough to remove the las one from the list
    topmost_idx = len(surfaces)
    if rng.random() < 0.5:
        topmost_idx -= 1

    for i, surface in enumerate(surfaces[:topmost_idx]):
        diff = surface - (0 if i == len(surfaces) - 1 else surfaces[i + 1])
        max_diff = diff.max()

        semi_surfaces = _repeat_surface(rng, surface, diff=max_diff + 5)
        for strong, weak in product(surfaces[i + 1:], semi_surfaces):
            weak = np.maximum(strong, weak, out=weak)

        all_surfaces.extend(semi_surfaces)

    return all_surfaces


def _cut_surface_intersection(rng: np.random.Generator, surfaces: list[NDArray[np.float64]]) -> list[NDArray[np.float64]]:
    """
    Assuming len(surfaces) >= 2
    """
    n_pixels = surfaces[0].size
    for strong, weak in combinations(surfaces, 2):
        n_bellow = np.nonzero(weak > strong)[0].size
        if rng.random() < (n_bellow / n_pixels):
            weak = np.maximum(strong, weak, out=weak)
        else:
            weak = np.minimum(strong, weak, out=weak)
    return surfaces


def _cut_surface_above_zero(surfaces: list[NDArray[np.float64]]) -> list[NDArray[np.float64]]:
    return [np.maximum(surface, 0) for surface in surfaces]


def _cut_surface_out_of_range(surfaces: list[NDArray[np.float64]], min_v=0, max_v=GEN_SHAPE[1] - 1) -> list[NDArray[np.float64]]:
    surfaces = [np.clip(surface, a_min=min_v, a_max=max_v) for surface in surfaces]
    return surfaces


def generate_facies(rng: np.random.Generator) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]:
    """
    Returns list of surfaces sorted from lowest to highest, and the corresponding reflective values.
        Each face is the interval between two consecutive surfaces.
    """
    # generates with random order.
    surfaces = _generate_surfaces(rng)
    surfaces = _cut_surface_above_zero(surfaces)
    # cut according to order - the first one will never be cut.
    surfaces = _cut_surface_intersection(rng, surfaces)
    # sort from lowest to highest.
    surfaces = sort_surfaces(surfaces, low_to_high=True)
    # cut surfaces that are way much out of range to save compute time.
    surfaces = _cut_surface_out_of_range(surfaces, min_v=-10, max_v=GEN_SHAPE[1]*2)

    # Generate semi-facies (face inside main face)
    # prevent a bug with diff.
    surfaces = remove_empty_surfaces(surfaces)
    # ordered as [main (low to high)] + [semi of lowest (low to high)] + ... + [semi of highest (low to high)].
    # also enforce that semi-surfaces are cut correctly.
    surfaces = _add_semi_surfaces(rng, surfaces)
    # ordered as lowest to highest.
    surfaces = sort_surfaces(surfaces, low_to_high=True)


    # cut out of range.
    surfaces = _cut_surface_out_of_range(surfaces)
    # remove empty surfaces.
    surfaces = remove_empty_surfaces(surfaces)

    # Flip vertically
    if rng.random() < 0.5:
        surfaces = [(GEN_SHAPE[1] - 1) - surface for surface in surfaces[::-1]]


    values = rng.uniform(low=-1, high=1, size=len(surfaces) - 1)

    return surfaces, values
