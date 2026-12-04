"""Zo-1 mean transfer, direct ridge and the correction step of Correct and Smooth."""

from collections.abc import Iterator

import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize_scalar
from scipy.sparse.csgraph import connected_components

from .settings import BaselineSettings


def anchor_folds(folds: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Split the anchors without changing their relative order.

    Args:
        folds (np.ndarray): Validated three-way fold assignments.

    Yields:
        tuple[np.ndarray, np.ndarray]: Fitting and validation row indices.
    """
    for index in range(3):
        yield np.flatnonzero(folds != index), np.flatnonzero(folds == index)


def zo1(
    x: np.ndarray, y: np.ndarray, queries: np.ndarray, settings: BaselineSettings
) -> np.ndarray:
    """Fit the Zo-1 diagonal rescaling and residual ridge with an inactive rank cap.

    Args:
        x (np.ndarray): Source anchor profiles.
        y (np.ndarray): Paired destination profiles.
        queries (np.ndarray): Source measurements of the same targets to predict.
        settings (BaselineSettings): Two unscaled ridge penalties and rank limit.

    Returns:
        np.ndarray: Predicted destination responses before agreement scaling.
    """
    if x.shape[1] > settings.zo1_rank_limit:
        raise ValueError("The Zo-1 mean adaptation requires a panel within the rank limit.")
    source = x - x.mean(axis=0)
    destination = y - y.mean(axis=0)
    slopes = (source * destination).sum(axis=0) / (
        settings.zo1_diagonal_penalty + (source * source).sum(axis=0)
    )
    residual = destination - source * slopes
    gram = source.T @ source + settings.zo1_residual_penalty * np.eye(x.shape[1])
    weights = solve(gram, source.T @ residual, assume_a="pos")
    return y.mean(axis=0) + (queries - x.mean(axis=0)) @ (np.diag(slopes) + weights)


def kernel_grid(kernel: np.ndarray, y: np.ndarray, penalties: tuple[float, ...]) -> np.ndarray:
    """Predict with each ridge penalty and a destination mean intercept.

    Args:
        kernel (np.ndarray): Fitting rows then prediction rows against fitting columns.
        y (np.ndarray): Fitting destinations in column order.
        penalties (tuple[float, ...]): Positive diagonal regularisers.

    Returns:
        np.ndarray: Predictions indexed by penalty, target and readout.
    """
    count = len(y)
    mean = y.mean(axis=0)
    identity = np.eye(count)
    return np.stack(
        [
            mean
            + kernel[count:]
            @ solve(kernel[:count] + penalty * identity, y - mean, assume_a="pos")
            for penalty in penalties
        ]
    )


def _linear_kernel(x: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """Centre the linear kernel and scale by its mean fitting diagonal.

    Args:
        x (np.ndarray): Fitting source profiles.
        queries (np.ndarray): Additional source profiles.

    Returns:
        np.ndarray: Unit-scale products or a zero matrix for constant profiles.
    """
    gram = np.vstack((x, queries)) @ x.T
    gram -= gram[: len(x)].mean(axis=0)
    gram -= gram.mean(axis=1, keepdims=True)
    scale = np.trace(gram[: len(x)]) / len(x)
    return gram / scale if scale > np.finfo(float).eps else np.zeros_like(gram)


def direct_ridge(
    x: np.ndarray,
    y: np.ndarray,
    queries: np.ndarray,
    folds: np.ndarray,
    settings: BaselineSettings,
) -> np.ndarray:
    """Select the direct ridge penalty by mean per-anchor validation RMSE.

    Args:
        x (np.ndarray): Source anchor profiles.
        y (np.ndarray): Paired destination profiles.
        queries (np.ndarray): Source profiles to map.
        folds (np.ndarray): Fold label of each anchor.
        settings (BaselineSettings): Penalties in units of mean centred source energy.

    Returns:
        np.ndarray: Predictions from a ridge fit to all anchors.
    """
    penalties = settings.ridge_penalties
    predictions = np.empty((len(penalties), *y.shape))
    for fit, held in anchor_folds(folds):
        kernel = _linear_kernel(x[fit], x[held])
        predictions[:, held] = kernel_grid(kernel, y[fit], penalties)
    rmse = np.sqrt(np.mean((predictions - y) ** 2, axis=-1)).mean(axis=-1)
    chosen = penalties[int(rmse.argmin())]
    return kernel_grid(_linear_kernel(x, queries), y, (chosen,))[0]


def _diffusion(
    graph: np.ndarray, anchors: np.ndarray, queries: np.ndarray
) -> np.ndarray:
    """Solve the harmonic extension of anchor errors over STRING affinities.

    Args:
        graph (np.ndarray): Symmetric similarities including query-to-query edges.
        anchors (np.ndarray): Nodes with known residuals.
        queries (np.ndarray): Unlabelled nodes in this subgraph.

    Returns:
        np.ndarray: Query-by-anchor weights, zero for components without anchors.
    """
    within = np.maximum(graph[np.ix_(queries, queries)], 0.0)
    np.fill_diagonal(within, 0.0)
    cross = np.maximum(graph[np.ix_(queries, anchors)], 0.0)
    _, components = connected_components(within, directed=False)
    connected = np.isin(components, components[cross.sum(axis=1) > 0])
    weights = np.zeros_like(cross)
    if connected.any():
        degree = within.sum(axis=1) + cross.sum(axis=1)
        laplacian = np.diag(degree) - within
        weights[connected] = solve(
            laplacian[np.ix_(connected, connected)], cross[connected], assume_a="pos"
        )
        if weights.min() < -1e-8 or not np.allclose(
            weights[connected].sum(axis=1), 1.0, rtol=1e-7, atol=1e-9
        ):
            raise ArithmeticError("Harmonic weights must be nonnegative and sum to one.")
    return weights


def corrected_ridge(
    x: np.ndarray,
    y: np.ndarray,
    queries: np.ndarray,
    folds: np.ndarray,
    graph: np.ndarray,
    settings: BaselineSettings,
) -> tuple[np.ndarray, np.ndarray]:
    """Tune the scale of propagated training errors on held-out anchors.

    The held-out fold determines the scale. The residuals sent through STRING
    always come from the training rows of the corresponding ridge fit.

    Args:
        x (np.ndarray): Source anchors.
        y (np.ndarray): Paired destination profiles.
        queries (np.ndarray): Source query profiles.
        folds (np.ndarray): Outer validation labels.
        graph (np.ndarray): STRING similarities in anchor then query order.
        settings (BaselineSettings): Regression grid and upper bound on correction.

    Returns:
        tuple[np.ndarray, np.ndarray]: Direct ridge and graph-corrected predictions.
    """
    held_errors = np.empty_like(y)
    corrections = np.empty_like(y)
    for fit, held in anchor_folds(folds):
        inner_folds = np.arange(len(fit)) % 3
        profiles = np.vstack((x[fit], x[held]))
        base = direct_ridge(x[fit], y[fit], profiles, inner_folds, settings)
        held_errors[held] = y[held] - base[len(fit) :]
        corrections[held] = _diffusion(graph, fit, held) @ (y[fit] - base[: len(fit)])

    def objective(scale: float) -> float:
        """Compute the mean held-anchor RMSE after propagation.

        Args:
            scale (float): Multiplier applied to the harmonic correction.

        Returns:
            float: Target-weighted validation error.
        """
        residual = held_errors - scale * corrections
        return float(np.sqrt(np.mean(residual**2, axis=1)).mean())

    bounds = (0.0, settings.correction_limit)
    optimum = minimize_scalar(objective, method="bounded", bounds=bounds)
    if not optimum.success or not np.isfinite(optimum.fun):
        raise ArithmeticError(optimum.message)
    _, scale = min((objective(value), value) for value in (*bounds, optimum.x))
    full = direct_ridge(x, y, np.vstack((x, queries)), folds, settings)
    weights = _diffusion(graph, np.arange(len(x)), np.arange(len(x), len(graph)))
    base = full[len(x) :]
    return base, base + scale * (weights @ (y - full[: len(x)]))
