import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import maximum_filter, label as cc_label

from .stats import FpMode, Stats


# --- Peak extraction -----------------------------------------------------


def _find_peaks(heatmap: NDArray, min_score: float = 0.0) -> NDArray:
    """Find local maxima in a 2D heatmap.

    A pixel is a peak if it equals the max of its 3x3 neighborhood AND
    its score is strictly above ``min_score``. Returns an (N, 3) array
    of (row, col, score) rows.
    """
    if heatmap.ndim != 2:
        raise ValueError(f'_find_peaks expects a 2D heatmap, got shape {heatmap.shape}')
    max_filtered = maximum_filter(heatmap, size=3)
    is_peak = (heatmap > min_score) & np.isclose(heatmap, max_filtered)
    rows, cols = np.where(is_peak)
    scores = heatmap[rows, cols]
    return np.stack([rows, cols, scores], axis=1) if rows.size else np.empty((0, 3), dtype=float)


# --- Per-image sample collection ----------------------------------------


def _collect_samples_from_image(
    pred_heatmap: NDArray,
    gt_points: NDArray,
    max_dist: int,
    fp_mode: FpMode,
    neg_mask: NDArray | None = None,
) -> tuple[NDArray, NDArray]:
    """Build the (scores, labels) sample list for a single image.

    Procedure
    ---------
    1. Find all predicted peaks (local maxima with score > 0).
    2. For each GT point: score = max prediction value among peaks within
       the (2*max_dist + 1)x(2*max_dist + 1) Chebyshev window. If no peak
       falls inside the window, score = 0. Append (score, label=1).
    3. Partition peaks into "near some GT" vs "not near any GT" using the
       same max_dist Chebyshev rule.
    4. Peaks not near any GT are candidate negative samples. Filter by mode:
        - DISTANCE_BASED        : all of them
        - ON_NEGATIVE_PIXEL     : those landing on neg_mask
        - ON_UNLABELED_PIXEL    : those landing on neg_mask
        - ON_NEGATIVE_COMPONENT : neg_mask is partitioned into connected
                                  components; each component contributes one
                                  negative whose score is the max far-peak
                                  value inside it (components with no peak
                                  contribute nothing).
       (For pixel/component modes, neg_mask is whatever the caller decided
       counts as a "negative pixel" — that's the call site's responsibility.)

    Returns
    -------
    scores : (M,) float array
    labels : (M,) int array of {0, 1}, same length as scores
    """
    pixel_based_fp = fp_mode in (
        FpMode.ON_NEGATIVE_PIXEL,
        FpMode.ON_UNLABELED_PIXEL,
        FpMode.ON_NEGATIVE_COMPONENT,
    )
    if pixel_based_fp and neg_mask is None:
        raise ValueError(f'neg_mask must be provided when fp_mode={fp_mode.value}')

    peaks = _find_peaks(pred_heatmap, min_score=0.0)  # (P, 3) rows of (r, c, s)

    # in_win_mask[g, p] is True iff peak p is within max_dist of GT g.
    # Shared by the positive- and negative-sample blocks below.
    if peaks.size and len(gt_points):
        dist_mat = np.max(np.abs(gt_points[:, None, :] - peaks[None, :, :2]), axis=2)  # (G, P)
        in_win_mask = dist_mat <= max_dist
        pos_scores = (in_win_mask * peaks[:, 2]).max(axis=1)
    else:
        in_win_mask = np.zeros((len(gt_points), len(peaks)), dtype=bool)
        pos_scores = np.zeros(len(gt_points), dtype=float)

    # --- negative samples: peaks not near any GT, gated by mode --------
    far_peaks = peaks[~in_win_mask.any(axis=0)]
    if fp_mode == FpMode.DISTANCE_BASED:
        neg_scores = far_peaks[:, 2]
    elif fp_mode == FpMode.ON_NEGATIVE_COMPONENT:
        # Label connected components of the negative mask; each component
        # contributes at most one negative sample, scored by the max far-
        # peak value falling inside it. Components with no peak are skipped.
        labeled, _ = cc_label(neg_mask.astype(bool))
        rr, cc = far_peaks[:, :2].astype(int).T
        comp_ids = labeled[rr, cc]  # 0 == background
        scores = far_peaks[:, 2]
        neg_scores = np.array([
            scores[comp_ids == cid].max()
            for cid in np.unique(comp_ids) if cid != 0
        ], dtype=float)
    else:
        rr, cc = far_peaks[:, :2].astype(int).T
        neg_scores = far_peaks[neg_mask[rr, cc].astype(bool), 2]

    scores = np.concatenate([pos_scores, neg_scores])
    labels = np.concatenate([
        np.ones(len(pos_scores), dtype=int),
        np.zeros(len(neg_scores), dtype=int),
    ])
    return scores, labels


# --- Per-variance aggregation -------------------------------------------


def eval_over_variance(
    predictions: NDArray,
    gt_label_masks: NDArray,
    max_dist: int,
    fp_mode: FpMode = FpMode.DISTANCE_BASED,
    neg_masks: NDArray | None = None,
) -> Stats:
    """Aggregate sample lists across a batch of images at one max_dist.

    Args:
        predictions:     (B, H, W) predicted heatmaps.
        gt_label_masks:  (B, H, W) sparse GT point masks (nonzero == GT).
        max_dist:        Chebyshev radius for windowing + near-GT filter.
        fp_mode:         FpMode (see stats.FpMode).
        neg_masks:       (B, H, W) boolean masks of negative pixels, required
                         when fp_mode is pixel-based.

    Returns:
        A single Stats containing the concatenated (scores, labels) over
        the whole batch.
    """
    pixel_based_fp = fp_mode in (
        FpMode.ON_NEGATIVE_PIXEL,
        FpMode.ON_UNLABELED_PIXEL,
        FpMode.ON_NEGATIVE_COMPONENT,
    )
    if pixel_based_fp and neg_masks is None:
        raise ValueError(f'neg_masks must be provided when fp_mode={fp_mode.value}')

    all_scores, all_labels = [], []
    for i in range(predictions.shape[0]):
        gt_pts = np.argwhere(gt_label_masks[i] > 0)
        neg = neg_masks[i] if pixel_based_fp else None
        s, l = _collect_samples_from_image(
            pred_heatmap=predictions[i],
            gt_points=gt_pts,
            max_dist=max_dist,
            fp_mode=fp_mode,
            neg_mask=neg,
        )
        all_scores.append(s)
        all_labels.append(l)

    if all_scores:
        scores = np.concatenate(all_scores)
        labels = np.concatenate(all_labels)
    else:
        scores = np.empty(0, dtype=float)
        labels = np.empty(0, dtype=int)
    return Stats(scores=scores, labels=labels)


def _points_to_mask(points: NDArray, shape: tuple[int, int]) -> NDArray:
    """Convert (N, 2) point coordinates to a binary mask of the given shape."""
    mask = np.zeros(shape, dtype=np.float32)
    for x, y in points:
        if 0 <= int(x) < shape[0] and 0 <= int(y) < shape[1]:
            mask[int(x), int(y)] = 1.0
    return mask
