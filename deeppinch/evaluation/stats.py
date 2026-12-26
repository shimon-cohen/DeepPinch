from enum import Enum

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, precision_recall_curve


class FpMode(Enum):
    """Strategy for deciding which 'far-from-GT' peaks count as negative samples.

    In ALL modes, predicted peaks within ``max_dist`` of any GT point are
    excluded from FP consideration (they're either the matched detection
    via the GT-window-max, or noise around a true positive).

    DISTANCE_BASED
        Every remaining peak (i.e. every peak not near any GT) is a
        negative sample.

    ON_NEGATIVE_PIXEL
        Of the peaks not near any GT, only those landing on a NOT-class
        pixel in ``gt_mask`` are negative samples.

    ON_UNLABELED_PIXEL
        Of the peaks not near any GT, those landing on a pixel that is
        neither PINCHOUT nor MAYBE are negative samples. Intended for the
        ``pos_and_maybe`` category where unlabeled regions are known to
        contain no positives.

    ON_NEGATIVE_COMPONENT
        The negative mask is partitioned into connected components via
        ``scipy.ndimage.label``. Each component contributes at most ONE
        negative sample, whose score is the maximum prediction-peak value
        among peaks (not near any GT) that fall inside that component.
        Components containing no such peak contribute no sample.
    """
    DISTANCE_BASED        = "distance_based"
    ON_NEGATIVE_PIXEL     = "on_negative_pixel"
    ON_UNLABELED_PIXEL    = "on_unlabeled_pixel"
    ON_NEGATIVE_COMPONENT = "on_negative_component"


class Stats:
    """A log of (score, label) samples for one evaluation.

    Each sample is one row:
        - label == 1 : a GT point. Its score is the max prediction value
                       among peaks inside its window (or 0 if no peak).
        - label == 0 : a predicted peak counted as FP under the active mode.

    Samples are stored sorted by score descending. Metrics (AP, F1) are
    computed via sklearn over these arrays.
    """

    def __init__(self, scores: NDArray, labels: NDArray):
        scores = np.asarray(scores, dtype=float)
        labels = np.asarray(labels, dtype=int)
        if scores.shape != labels.shape:
            raise ValueError(f'scores and labels must have the same shape, got {scores.shape} vs {labels.shape}')
        # Sort descending by score (stable so equal scores keep insertion order)
        order = np.argsort(-scores, kind='stable')
        self.scores = scores[order]
        self.labels = labels[order]

    # --- Derived metrics -------------------------------------------------

    @property
    def ap(self) -> float:
        """Average precision via sklearn.

        Edge case: if there are no positive samples, AP is undefined;
        we return 0.0.
        """
        if self.labels.sum() == 0:
            return 0.0
        return float(average_precision_score(self.labels, self.scores))

    def precision_recall_curve(self) -> tuple[NDArray, NDArray, NDArray]:
        """Return (precision, recall, thresholds) from sklearn.

        sklearn appends a sentinel (precision=1, recall=0) with no
        corresponding threshold, so len(thresholds) == len(precision) - 1.
        """
        if self.labels.sum() == 0:
            # No positives - return an empty/degenerate curve
            empty = np.array([], dtype=float)
            return np.array([1.0]), np.array([0.0]), empty
        return precision_recall_curve(self.labels, self.scores)

    def f1_curve(self) -> tuple[NDArray, NDArray]:
        """Return (f1, thresholds) over the sklearn PR sweep.

        The sentinel (P=1, R=0) point is dropped — it has no threshold
        and gives F1=0 spuriously.
        """
        p, r, t = self.precision_recall_curve()
        # Drop the sentinel at the end
        p = p[:-1]
        r = r[:-1]
        with np.errstate(divide='ignore', invalid='ignore'):
            f1 = np.where((p + r) > 0, 2 * p * r / (p + r), 0.0)
        return f1, t

    @property
    def max_f1(self) -> tuple[float, float]:
        """Return (max_f1, optimal_threshold).

        If there are no positive samples or no thresholds, returns (0.0, 0.0).
        """
        f1, t = self.f1_curve()
        if f1.size == 0:
            return 0.0, 0.0
        idx = int(np.argmax(f1))
        return float(f1[idx]), float(t[idx])

    def f1_at_threshold(self, threshold: float) -> float:
        """F1 score at a given threshold.

        Walks the sorted samples to count TP/FP/FN at the given cutoff,
        rather than relying on sklearn's threshold grid (which only contains
        values that appear in self.scores).
        """
        n_pos_total = int(self.labels.sum())
        if n_pos_total == 0:
            return 0.0
        predicted = self.scores >= threshold
        tp = int(np.sum(predicted & (self.labels == 1)))
        fp = int(np.sum(predicted & (self.labels == 0)))
        fn = n_pos_total - tp
        denom = 2 * tp + fp + fn
        return float(2 * tp / denom) if denom > 0 else 0.0

    # --- Serialization ---------------------------------------------------

    def to_dict(self) -> dict:
        return {
            'scores': self.scores.tolist(),
            'labels': self.labels.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'Stats':
        return cls(scores=np.array(data['scores']), labels=np.array(data['labels']))

    def __len__(self) -> int:
        return self.scores.shape[0]

    def __repr__(self) -> str:
        n_pos = int(self.labels.sum())
        n_neg = len(self) - n_pos
        return f'Stats(n_pos={n_pos}, n_neg={n_neg})'
