import numpy as np
import torch
from itertools import product
from scipy.ndimage import maximum_filter
from numpy.typing import NDArray


SLICE_SIZE = 128


# region: Inference

def _create_idx_array(arr_len: int, slide: int) -> NDArray:
    """Returns sliding window starting indexes along a given array length."""
    if arr_len < SLICE_SIZE:
        raise ValueError(f'Each side of the slice must be at least {SLICE_SIZE} pixels, got {arr_len}')
    idx = np.arange(arr_len - SLICE_SIZE)[::slide]
    idx = np.concatenate([idx, [arr_len - SLICE_SIZE]])
    return idx


def _prepare_slice(seismic: NDArray, flip: bool, slide: int, device: torch.device = None) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """
    Slices a 2D seismic section into overlapping sub-patches ready for neural network inference.

    Args:
        seismic (NDArray): 2D seismic slice of shape (x_len, d_len).
        flip (bool): Whether to mirror the slice along its first (lateral) axis before processing.
        slide (int): Stride/step size between adjacent patches. Assuming slide < SLICE_SIZE (=128)
        device (torch.device, optional): Target device for the output tensor.

    Returns:
        tuple[torch.Tensor, list[tuple[int, int]]]:
            1. Batch of normalized seismic sub-patches.
            2. Top-left coordinates of each patch in the original 2D slice.
    """
    x_len, d_len = seismic.shape
    x_idx, d_idx = _create_idx_array(x_len, slide), _create_idx_array(d_len, slide)

    indexes = list(product(x_idx, d_idx))
    seismic_batch = []

    if flip:
        seismic = seismic[::-1]

    for x, d in indexes:
        seismic_batch.append(seismic[x:x + SLICE_SIZE, d:d + SLICE_SIZE])

    seismic_batch = np.stack(seismic_batch).astype(np.float32)

    # Normalize each sub-patch to a standard deviation of 1
    normalization_factor = seismic_batch.std(axis=(1, 2))
    normalization_factor[np.abs(normalization_factor) < 1e-3] = 1
    seismic_batch /= normalization_factor[:, None, None]

    # Convert to PyTorch tensor
    seismic_batch = torch.tensor(seismic_batch, device=device, dtype=torch.float32)
    seismic_batch = seismic_batch.unsqueeze(dim=1)

    return seismic_batch, indexes


def _merge_slices(slice_batch: torch.Tensor, indexes: list[tuple[int, int]], flip: bool) -> NDArray:
    """
    Reconstructs the full 2D slice from predicted sub-patches by averaging overlapping regions.

    Args:
        slice_batch (torch.Tensor): Model predictions for each sub-patch.
        indexes (list[tuple[int, int]]): Top-left index of each patch in the original 2D space.
        flip (bool): Whether the original input was flipped. If True, reverses the flip.

    Returns:
        NDArray: Reconstructed 2D prediction probability map.
    """
    # Prepare empty full 2D slices
    slice_batch = slice_batch.detach().squeeze(dim=1).cpu().numpy()
    max_w, max_d = indexes[-1]
    shape = (max_w + SLICE_SIZE, max_d + SLICE_SIZE)
    full_slice, cnt_mask = np.zeros(shape), np.zeros(shape)

    # Reconstruct prediction maps
    for pred, (w, d) in zip(slice_batch, indexes):
        full_slice[w:w + SLICE_SIZE, d:d + SLICE_SIZE] += pred
        cnt_mask[w:w + SLICE_SIZE, d:d + SLICE_SIZE] += 1

    full_slice /= cnt_mask

    if flip:
        full_slice = full_slice[::-1]

    return full_slice


def pred_slice(model: torch.nn.Module, seismic: NDArray, flip: bool, slide: int = 50, batch_size: int = 64, device: torch.device = None) -> NDArray:
    """
    Performs model prediction on a full 2D seismic slice using sliding window inference.

    Args:
        model (torch.nn.Module): The prediction model.
        seismic (NDArray): 2D seismic slice.
        flip (bool): Whether to mirror the slice laterally. The model detects pinch-outs that open
            toward increasing indexes, so use True for data that opens the other way.
            The returned prediction is in the original orientation.
        slide (int): Window stride step.
        batch_size (int): Size of batches fed into the model.
        device (torch.device, optional): Device on which to perform inference.

    Returns:
        NDArray: Complete 2D prediction map.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()
    sliced_seismic, indexes = _prepare_slice(seismic, flip, slide, device=device)

    with torch.no_grad():
        sliced_pred_chunks = []
        chunk_idx = list(range(0, len(sliced_seismic), batch_size)) + [len(sliced_seismic)]
        for j in range(len(chunk_idx[:-1])):
            l, h = chunk_idx[j], chunk_idx[j + 1]
            chunk_seismic = sliced_seismic[l:h]
            chunk_pred = torch.sigmoid(model(chunk_seismic)).detach().cpu()
            sliced_pred_chunks.append(chunk_pred)
        sliced_pred = torch.concatenate(sliced_pred_chunks, dim=0)
    return _merge_slices(sliced_pred, indexes, flip)


def create_2d_point_cloud_from_heatmap(pred: NDArray, threshold: float = 0.1) -> NDArray:
    """
    Extracts local maxima coordinates from a 2D prediction probability map.

    Args:
        pred (NDArray): Reconstructed 2D prediction heatmap.
        threshold (float): Predictions below this value are ignored.
            Used to reduce a lot of points with small prediction value.
    Returns:
        NDArray: Point cloud representation with rows of (position in the slice, depth, value).
    """

    # note: the condition also removes nan values.
    max_filtered = maximum_filter(pred, size=5)
    condition = np.isclose(pred, max_filtered) & (pred > threshold)

    indexes = np.nonzero(condition)
    vals = pred[condition]

    return np.stack([indexes[0], indexes[1], vals], axis=1)


# endregion: Inference
