"""Calibrated ridge and attention corrections on paired perturbations."""

from dataclasses import dataclass
from typing import Self

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import softmax


def response_matrix(values: np.ndarray, name: str) -> np.ndarray:
    """Validate a real matrix at the model boundary.

    Args:
        values (np.ndarray): Rows of responses or similarities.
        name (str): Input name for error messages.

    Returns:
        np.ndarray: Nonempty, finite matrix in double precision.
    """
    data = np.asarray(values)
    if data.ndim != 2 or not data.size or data.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a nonempty real matrix.")
    data = data.astype(np.float64, copy=False)
    if not np.isfinite(data).all():
        raise ValueError(f"{name} contains nonfinite values.")
    return data


def agreement(half_a: np.ndarray, half_b: np.ndarray, full: np.ndarray) -> np.ndarray:
    """Estimate source reliability from two cell partitions before any query scoring.

    Args:
        half_a (np.ndarray): Source responses from the first half of the cells.
        half_b (np.ndarray): Source responses from the second half in the same order.
        full (np.ndarray): Full responses under the control convention for reliability.

    Returns:
        np.ndarray: One shrinkage factor in [0, 1] per perturbation.
    """
    first = response_matrix(half_a, "half_a")
    second = response_matrix(half_b, "half_b")
    reference = response_matrix(full, "full")
    if first.shape != second.shape or first.shape != reference.shape:
        raise ValueError("Split and full responses must have matching axes.")
    numerator = np.sum(first * second, axis=1)
    denominator = np.maximum(np.sum(reference**2, axis=1), 1e-15)
    return np.clip(numerator / denominator, 0.0, 1.0)


def aggregate_messages(
    residual: np.ndarray, similarity: np.ndarray, overlap: np.ndarray, beta: float
) -> np.ndarray:
    """Compute the dense equivalent of incoming residual messages for each query.

    Args:
        residual (np.ndarray): Anchor residuals with one column per readout.
        similarity (np.ndarray): Source cosines with queries in rows and anchors in columns.
        overlap (np.ndarray): Biological similarity on the same axes.
        beta (float): Positive inverse temperature.

    Returns:
        np.ndarray: Weighted residuals with one row per query.
    """
    messages = response_matrix(residual, "residual")
    source = response_matrix(similarity, "similarity")
    graph = response_matrix(overlap, "overlap")
    if graph.shape != source.shape or source.shape[1] != len(messages):
        raise ValueError("Similarity columns must align with anchor residuals.")
    if isinstance(beta, bool) or not np.isfinite(beta) or beta <= 0:
        raise ValueError("Inverse temperature must be positive and finite.")
    return softmax(beta * (source + graph), axis=1) @ messages


def _unit_rows(values: np.ndarray) -> np.ndarray:
    """Normalise nonzero profiles and leave zero profiles at the origin.

    Args:
        values (np.ndarray): Centred response profiles.

    Returns:
        np.ndarray: Direction vectors on the original axes.
    """
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.where(norms > 0.0, norms, 1.0)


@dataclass(frozen=True)
class Calibration:
    """Paired means, common slope and anchor residuals for one fitting set."""

    source: np.ndarray
    source_mean: np.ndarray
    destination_mean: np.ndarray
    slope: float
    residual: np.ndarray
    directions: np.ndarray
    gram: np.ndarray
    column_mean: np.ndarray
    normalisation: float

    @classmethod
    def fit(cls, source: np.ndarray, destination: np.ndarray, max_slope: float) -> Self:
        """Fit a shared slope and normalise the centred source Gram matrix to trace n.

        Args:
            source (np.ndarray): Validated source anchor profiles.
            destination (np.ndarray): Aligned destination anchor profiles.
            max_slope (float): Upper bound for the nonnegative calibration slope.

        Returns:
            Self: Fitted calibration with quantities shared by both corrections.
        """
        source_mean = source.mean(axis=0)
        destination_mean = destination.mean(axis=0)
        x = source - source_mean
        y = destination - destination_mean
        slope = np.clip(np.sum(x * y) / max(np.sum(x * x), 1e-16), 0.0, max_slope)
        gram = source @ source.T
        column_mean = gram.mean(axis=0)
        gram -= column_mean
        gram -= gram.mean(axis=1, keepdims=True)
        n = len(source)
        trace = np.trace(gram)
        normalisation = n / trace if trace > np.finfo(float).eps * n else 0.0
        return cls(
            source=source,
            source_mean=source_mean,
            destination_mean=destination_mean,
            slope=float(slope),
            residual=y - slope * x,
            directions=_unit_rows(x),
            gram=gram * normalisation,
            column_mean=column_mean,
            normalisation=float(normalisation),
        )

    def baseline(self, queries: np.ndarray) -> np.ndarray:
        """Apply the common slope in the fitted coordinate system.

        Args:
            queries (np.ndarray): Source query profiles.

        Returns:
            np.ndarray: Calibrated destination predictions.
        """
        return self.destination_mean + self.slope * (queries - self.source_mean)

    def cosine(self, queries: np.ndarray) -> np.ndarray:
        """Compare query and anchor directions relative to the source anchor mean.

        Args:
            queries (np.ndarray): Source query profiles.

        Returns:
            np.ndarray: Query-by-anchor source cosine matrix.
        """
        return _unit_rows(queries - self.source_mean) @ self.directions.T

    def linear_kernel(self, queries: np.ndarray) -> np.ndarray:
        """Centre and scale linear similarities using only fitting anchors.

        Args:
            queries (np.ndarray): Source query profiles.

        Returns:
            np.ndarray: Query-by-anchor kernel with the training trace normalisation.
        """
        kernel = queries @ self.source.T - self.column_mean
        kernel -= kernel.mean(axis=1, keepdims=True)
        return kernel * self.normalisation

    def ridge_coefficients(self, penalty: float) -> np.ndarray:
        """Fit ridge regression on the calibration residuals in the dual representation.

        Args:
            penalty (float): Penalty on the trace-normalised Gram matrix.

        Returns:
            np.ndarray: Dual coefficients for all readouts.
        """
        system = self.gram + penalty * np.eye(len(self.source))
        centred = self.residual - self.residual.mean(axis=0)
        return cho_solve(cho_factor(system), centred)


@dataclass(frozen=True)
class ResponsePredictions:
    """Unshrunk response-only branches and the terms needed to change graph weights."""

    ridge: np.ndarray
    local: np.ndarray
    cosine: np.ndarray
    attention: np.ndarray
    residual: np.ndarray
    beta: float
    scale: float

    def blend(self, alpha: float) -> np.ndarray:
        """Interpolate between the global and local predictions.

        Args:
            alpha (float): Weight assigned to local attention.

        Returns:
            np.ndarray: Response-only prediction before source shrinkage.
        """
        return self.ridge + alpha * (self.local - self.ridge)

    def correction(self, similarity: np.ndarray, alpha: float) -> np.ndarray:
        """Isolate the increment from redistributing the same anchor residuals.

        Args:
            similarity (np.ndarray): Query-by-anchor biological similarities.
            alpha (float): Weight assigned to local attention.

        Returns:
            np.ndarray: Difference between full and response-only predictions.
        """
        weights = softmax(self.beta * (self.cosine + similarity), axis=1)
        return (alpha * self.scale) * ((weights - self.attention) @ self.residual)


@dataclass(frozen=True)
class ResponseBranches:
    """Calibrated ridge and residual attention fitted on the same anchors."""

    calibration: Calibration
    coefficients: np.ndarray
    ridge_penalty: float
    ridge_scale: float
    beta: float
    scale: float

    def predict_ridge(self, queries: np.ndarray) -> np.ndarray:
        """Add the scaled global correction to the calibrated mean.

        Args:
            queries (np.ndarray): Aligned query source profiles.

        Returns:
            np.ndarray: Unshrunk global destination profiles.
        """
        delta = self.calibration.linear_kernel(queries) @ self.coefficients
        return self.calibration.baseline(queries) + self.ridge_scale * delta

    def predict(self, queries: np.ndarray) -> ResponsePredictions:
        """Evaluate both fitted branches before introducing a biological network.

        Args:
            queries (np.ndarray): Aligned query source profiles.

        Returns:
            ResponsePredictions: Predictions and attention terms shared across networks.
        """
        cosine = self.calibration.cosine(queries)
        attention = softmax(self.beta * cosine, axis=1)
        message = attention @ self.calibration.residual
        return ResponsePredictions(
            ridge=self.predict_ridge(queries),
            local=self.calibration.baseline(queries) + self.scale * message,
            cosine=cosine,
            attention=attention,
            residual=self.calibration.residual,
            beta=self.beta,
            scale=self.scale,
        )
