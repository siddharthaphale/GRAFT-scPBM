"""KiPERT covariance transport, kernel alignment and RELAY signed regression."""

import numpy as np
from sklearn.preprocessing import normalize

from .ridge import anchor_folds, kernel_grid
from .settings import BaselineSettings


def _power(matrix: np.ndarray, exponent: float) -> np.ndarray:
    """Compute a symmetric matrix power after clipping roundoff below zero.

    Args:
        matrix (np.ndarray): Positive semidefinite covariance product.
        exponent (float): Square-root or inverse square-root exponent.

    Returns:
        np.ndarray: Matrix in the original readout coordinates.
    """
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    if exponent < 0 and values.min() <= 0:
        raise ValueError("Source covariance is singular after regularisation.")
    return (vectors * np.maximum(values, 0.0) ** exponent) @ vectors.T


def bures_map(covariances: np.ndarray) -> np.ndarray:
    """Match source and destination control covariances with the KiPERT map.

    Args:
        covariances (np.ndarray): Aligned control covariances, source first.

    Returns:
        np.ndarray: Gaussian transport matrix for the source effects.
    """
    source, destination = [
        matrix + max(1e-8 * np.trace(matrix) / len(matrix), 1e-12) * np.eye(len(matrix))
        for matrix in covariances
    ]
    root = _power(source, 0.5)
    inverse = _power(source, -0.5)
    transform = inverse @ _power(root @ destination @ root, 0.5) @ inverse
    if not np.allclose(transform @ source @ transform.T, destination, atol=1e-7, rtol=1e-6):
        raise ArithmeticError("The transport map did not recover the destination covariance.")
    return transform


def _centre(kernel: np.ndarray, count: int) -> np.ndarray:
    """Centre kernel rows and columns with respect to fitting anchors only.

    Args:
        kernel (np.ndarray): Products with the fitting anchors, fitting rows first.
        count (int): Number of fitting anchors.

    Returns:
        np.ndarray: Centred inner products.
    """
    shifted = kernel - kernel[:count].mean(axis=0)
    return shifted - shifted.mean(axis=1, keepdims=True)


def _aligned_kernel(
    views: list[np.ndarray], y: np.ndarray, alignment_fraction: float
) -> np.ndarray:
    """Blend uniform weights with positive off-diagonal response alignment.

    Args:
        views (list[np.ndarray]): Products with fitting anchors in each view.
        y (np.ndarray): Fitting destination profiles.
        alignment_fraction (float): Share allocated by alignment when positive.

    Returns:
        np.ndarray: Centred KiPERT kernel against fitting anchors.
    """
    count = len(y)
    unit = normalize(y - y.mean(axis=0))
    mask = ~np.eye(count, dtype=bool)
    target = _centre(unit @ unit.T, count)[mask]
    centred = np.stack([_centre(view, count) for view in views])
    features = centred[:, :count][:, mask]
    normaliser = np.linalg.norm(features, axis=1) * np.linalg.norm(target)
    alignment = np.maximum(0.0, (features @ target) / np.maximum(1e-14, normaliser))
    weights = np.full(len(views), 1.0 / len(views))
    if alignment.sum() > 1e-14:
        weights = (1 - alignment_fraction) * weights + alignment_fraction * (
            alignment / alignment.sum()
        )
    return np.einsum("i,ijk->jk", weights, centred)


def _profiles(
    source: np.ndarray,
    y: np.ndarray,
    kernels: list[np.ndarray],
    fit: np.ndarray,
    held: np.ndarray,
    settings: BaselineSettings,
) -> dict[str, np.ndarray]:
    """Compare kernel predictors with and without measured source similarity.

    Args:
        source (np.ndarray): All source profiles in anchor then query order.
        y (np.ndarray): Destination profiles of fitting anchors only.
        kernels (list[np.ndarray]): Four response-independent biological kernels.
        fit (np.ndarray): Fitting indices in the source array.
        held (np.ndarray): Validation or query indices.
        settings (BaselineSettings): Penalties and alignment weight.

    Returns:
        dict[str, np.ndarray]: Predictions by method, penalty, target and readout.
    """
    unit = normalize(source - source[fit].mean(axis=0))
    cosine = unit @ unit.T
    rows = np.concatenate((fit, held))
    index = np.ix_(rows, fit)
    forecasts = {}
    for suffix, views in (("", kernels), ("_source", [*kernels, cosine])):
        products = [view[index] for view in views]
        aligned = _aligned_kernel(products, y, settings.kipert_alignment_fraction)
        forecasts["kipert" + suffix] = kernel_grid(aligned, y, settings.kipert_penalties)

        # RELAY normalises the sum by the active views of each target.
        diagonal = np.sum([np.diag(view) for view in views], axis=0)
        norms = np.sqrt(np.maximum(diagonal, 0.0))
        joint = sum(products) / np.maximum(norms[rows, None] * norms[None, fit], 1e-10)
        forecasts["relay" + suffix] = kernel_grid(joint, y, settings.relay_penalties)
    return forecasts


def kernel_predictions(
    x: np.ndarray,
    y: np.ndarray,
    queries: np.ndarray,
    folds: np.ndarray,
    kernels: dict[str, np.ndarray],
    settings: BaselineSettings,
) -> dict[str, np.ndarray]:
    """Select penalties separately for each signed or aligned predictor.

    Args:
        x (np.ndarray): Anchor source profiles.
        y (np.ndarray): Anchor destination profiles.
        queries (np.ndarray): Query source profiles.
        folds (np.ndarray): Three-way anchor assignments.
        kernels (dict[str, np.ndarray]): Raw GenePT cosine, GO, Reactome and STRING.
        settings (BaselineSettings): Similarity exponent, alignment and penalty grids.

    Returns:
        dict[str, np.ndarray]: Predictions on the query rows before agreement scaling.
    """
    source = np.vstack((x, queries))
    views = [
        kernels["genept"] ** settings.genept_power,
        kernels["go"],
        kernels["reactome"],
        kernels["string"],
    ]
    losses = {}
    for fit, held in anchor_folds(folds):
        predictions = _profiles(source, y[fit], views, fit, held, settings)
        for method, grid in predictions.items():
            errors = np.sqrt(np.mean((grid - y[held]) ** 2, axis=-1))
            if method not in losses:
                losses[method] = np.zeros(len(grid))
            losses[method] += errors.sum(axis=1)
    fit = np.arange(len(x))
    held = np.arange(len(x), len(source))
    predictions = _profiles(source, y, views, fit, held, settings)
    return {method: grid[losses[method].argmin()] for method, grid in predictions.items()}
