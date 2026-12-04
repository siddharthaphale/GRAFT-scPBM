"""Destination prediction error, identification and conditional graph effects."""

from typing import Self

import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator
from sklearn.preprocessing import normalize


def profile_scores(
    predicted: np.ndarray, observed: np.ndarray, block_size: int = 512
) -> np.ndarray:
    """Compare each prediction with every profile in a fixed destination gallery.

    Args:
        predicted (np.ndarray): Query predictions in gallery order.
        observed (np.ndarray): Measured destination profiles in the same order.
        block_size (int): Number of predictions per similarity matrix.

    Returns:
        np.ndarray: Per-query RMSE and centred cosine percentile, giving ties half credit.
    """
    if predicted.ndim != 2 or predicted.shape != observed.shape or len(predicted) < 2:
        raise ValueError("Predicted and observed profiles must align for at least two queries.")
    if (
        not predicted.shape[1]
        or not np.isfinite(predicted).all()
        or not np.isfinite(observed).all()
    ):
        raise ValueError("Expected finite responses on a nonempty gene panel.")
    if type(block_size) is not int or block_size < 1:
        raise ValueError("The block size must be a positive integer.")
    n = len(observed)
    errors = np.sqrt(np.mean(np.square(predicted - observed), axis=1))
    queries = normalize(predicted - predicted.mean(axis=1, keepdims=True))
    gallery = normalize(observed - observed.mean(axis=1, keepdims=True))
    ranks = np.empty(n)
    for start in range(0, n, block_size):
        scores = queries[start : start + block_size] @ gallery.T
        rows = np.arange(len(scores))
        match = scores[rows, start + rows, None]
        lower = (scores < match).sum(axis=1)
        tied = (scores == match).sum(axis=1) - 1
        ranks[start + rows] = (lower + 0.5 * tied) / (n - 1)
    return np.column_stack((errors, ranks))


class PanelScores(BaseModel):
    """Paired scores indexed by predictor, anchor set, target and metric."""

    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", arbitrary_types_allowed=True
    )

    groups: np.ndarray
    methods: dict[str, np.ndarray]
    coverage: np.ndarray

    @model_validator(mode="after")
    def check_gallery(self) -> Self:
        """Ensure all comparisons use the same gallery and sets.

        Returns:
            Self: Aligned errors, ranks and network coverage.
        """
        if self.groups.ndim != 1 or self.groups.dtype.kind not in "iu":
            raise ValueError("Expected one integer group per query.")
        if self.coverage.ndim != 2 or self.coverage.shape[1] != len(self.groups):
            raise ValueError("Coverage must identify each query for each set.")
        if not self.coverage.size or not np.isin(self.coverage, [0, 1, 2]).all():
            raise ValueError("Coverage must distinguish absent, shared and direct links.")
        if not self.methods:
            raise ValueError("Expected at least one predictor.")
        for scores in self.methods.values():
            if scores.shape != (*self.coverage.shape, 2) or not np.isfinite(scores).all():
                raise ValueError("Expected a finite RMSE and rank per query and set.")
            if np.any(scores < 0) or np.any(scores[..., 1] > 1):
                raise ValueError("Expected nonnegative errors and ranks between zero and one.")
        return self

    def summary(self, mask: np.ndarray | None = None) -> dict[str, dict[str, float]]:
        """Average over anchor sets and then equally weighted targets.

        Args:
            mask (np.ndarray | None): Boolean selection on the target axis.

        Returns:
            dict[str, dict[str, float]]: Mean RMSE and identification rank per predictor.
        """
        if mask is None:
            mask = np.ones(len(self.groups), dtype=bool)
        if mask.shape != self.groups.shape or mask.dtype.kind != "b" or not mask.any():
            raise ValueError("Choose at least one query from the gallery with a boolean mask.")
        result = {}
        for method, scores in self.methods.items():
            rmse, rank = scores.mean(axis=0)[mask].mean(axis=0)
            result[method] = {"rmse": float(rmse), "rank": float(rank)}
        return result

    def errors(self, method: str) -> np.ndarray:
        """Average a predictor's RMSE across anchor sets for each target.

        Args:
            method (str): Predictor name.

        Returns:
            np.ndarray: One error per query in gallery order.
        """
        return self.methods[method][:, :, 0].mean(axis=0)

    def ranks(self, method: str) -> np.ndarray:
        """Average a predictor's identification rank across sets for each target.

        Args:
            method (str): Predictor name.

        Returns:
            np.ndarray: Percentile for each query in gallery order.
        """
        return self.methods[method][:, :, 1].mean(axis=0)

    def coverage_effects(self) -> dict[str, dict[str, float | None]]:
        """Pool query and anchor-set pairs within each connectivity category.

        Returns:
            dict[str, dict[str, float | None]]: Percentage coverage and reduction in RMSE.
        """
        result = {}
        for level, label in enumerate(("neither", "shared_only", "direct")):
            mask = self.coverage == level
            benefit = None
            if mask.any():
                reference = self.methods["response_only"][..., 0][mask].mean()
                full = self.methods["fixed_string"][..., 0][mask].mean()
                if reference > 0:
                    benefit = float(100 * (1 - full / reference))
            result[label] = {"coverage": float(100 * mask.mean()), "gain": benefit}
        return result
