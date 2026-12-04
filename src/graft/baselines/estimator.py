"""Matched baseline estimators for paired cross-context predictions."""

import numpy as np
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from graft.models.responses import response_matrix

from .kernels import bures_map, kernel_predictions
from .perturbmap import coordinates, perturbmap
from .ridge import corrected_ridge, zo1
from .settings import BaselineSettings


def _profiles(
    x: np.ndarray, y: np.ndarray, queries: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Check anchor pairing and the common source and destination readout axis.

    Args:
        x (np.ndarray): Measured source anchors.
        y (np.ndarray): Measured destination anchors.
        queries (np.ndarray): Measured source queries.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: Three aligned double-precision matrices.
    """
    x = response_matrix(x, "source anchors")
    y = response_matrix(y, "destination anchors")
    queries = response_matrix(queries, "source queries")
    if x.shape != y.shape or x.shape[1] != queries.shape[1]:
        raise ValueError("Anchors must be paired and every profile must share the readout axis.")
    return x, y, queries


def _assignments(folds: np.ndarray, count: int) -> np.ndarray:
    """Check three outer folds and enough fitting anchors for inner selection.

    Args:
        folds (np.ndarray): Anchor fold assignments.
        count (int): Expected anchor count.

    Returns:
        np.ndarray: Integer labels with all three folds represented.
    """
    labels = np.asarray(folds)
    if labels.shape != (count,) or labels.dtype.kind not in "iu":
        raise ValueError("Each anchor needs one integer fold label.")
    values, sizes = np.unique(labels, return_counts=True)
    if not np.array_equal(values, np.arange(3)) or count - sizes.max() < 3:
        raise ValueError("Each outer split must leave enough anchors for three inner folds.")
    return labels


def _similarity(values: np.ndarray, size: int, name: str) -> np.ndarray:
    """Check one target-by-target kernel before fitting.

    Args:
        values (np.ndarray): Target similarity matrix.
        size (int): Expected number of targets.
        name (str): Biological representation.

    Returns:
        np.ndarray: Symmetric finite products.
    """
    matrix = response_matrix(values, name)
    if matrix.shape != (size, size) or not np.allclose(matrix, matrix.T, atol=1e-8):
        raise ValueError(f"{name} must be symmetric with one row and column per target.")
    if name == "string" and matrix.min() < -1e-8:
        raise ValueError("STRING affinities must be nonnegative.")
    return matrix


def _validate_seed(seed: int) -> None:
    """Check the common seed range for the projection and descriptor network.

    Args:
        seed (int): Seed shared across anchor sets.

    Returns:
        None: Raise if the seed cannot initialise both generators.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("Expected a nonnegative 32-bit integer seed.")


@dataclass(config=ConfigDict(strict=True, extra="forbid", frozen=True))
class BaselineEstimator:
    """Estimate raw destination responses before applying source agreement."""

    settings: BaselineSettings

    def predict_zo1(self, x: np.ndarray, y: np.ndarray, queries: np.ndarray) -> np.ndarray:
        """Predict from the retrieved source with the adapted Zo-1 mean operator.

        Args:
            x (np.ndarray): Source anchors.
            y (np.ndarray): Destination anchors in the same order.
            queries (np.ndarray): Measured source query profiles.

        Returns:
            np.ndarray: One predicted destination profile per query.
        """
        x, y, queries = _profiles(x, y, queries)
        return zo1(x, y, queries, self.settings)

    def predict_correct_and_smooth(
        self,
        x: np.ndarray,
        y: np.ndarray,
        queries: np.ndarray,
        folds: np.ndarray,
        string: np.ndarray,
    ) -> np.ndarray:
        """Propagate training errors over STRING without final label smoothing.

        Args:
            x (np.ndarray): Source anchors.
            y (np.ndarray): Destination anchors in the same order.
            queries (np.ndarray): Measured source query profiles.
            folds (np.ndarray): Integer fold labels for the selected anchors.
            string (np.ndarray): Full symmetric kernel, selected anchors before queries.

        Returns:
            np.ndarray: Ridge predictions corrected by harmonic extension.
        """
        x, y, queries = _profiles(x, y, queries)
        labels = _assignments(folds, len(x))
        graph = _similarity(string, len(x) + len(queries), "string")
        _, corrected = corrected_ridge(x, y, queries, labels, graph, self.settings)
        return corrected

    def genept_coordinates(
        self, genept: np.ndarray, n_candidates: int, seed: int
    ) -> np.ndarray:
        """Prepare PerturbMap descriptors before selecting paired anchors.

        Args:
            genept (np.ndarray): Raw GenePT cosines, all candidates then queries.
            n_candidates (int): Number of candidates available before anchor selection.
            seed (int): Seed for the randomised projection.

        Returns:
            np.ndarray: Candidate-standardised coordinates in the input order.
        """
        _validate_seed(seed)
        genept = _similarity(genept, len(genept), "genept")
        if (
            isinstance(n_candidates, bool)
            or not isinstance(n_candidates, int)
            or not self.settings.genept_components < n_candidates <= len(genept)
        ):
            raise ValueError("The candidate count must exceed the requested feature dimension.")
        return coordinates(genept, n_candidates, seed, self.settings)

    def predict_benchmarks(
        self,
        x: np.ndarray,
        y: np.ndarray,
        queries: np.ndarray,
        folds: np.ndarray,
        kernels: dict[str, np.ndarray],
        covariances: np.ndarray,
        seed: int,
        genept_coordinates: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Fit all mean-response adaptations on the same paired measurements.

        All target arrays place selected anchors first and queries last. No query
        destination responses enter fitting or model selection.

        Args:
            x (np.ndarray): Source anchor profiles.
            y (np.ndarray): Paired destination profiles.
            queries (np.ndarray): Measured source query profiles.
            folds (np.ndarray): Three-way anchor assignments.
            kernels (dict[str, np.ndarray]): Raw genept, go, reactome and string kernels.
            covariances (np.ndarray): Control covariances on the readouts, source first.
            seed (int): Common seed for the PerturbMap network and minibatches.
            genept_coordinates (np.ndarray): Candidate-standardised descriptors on these rows.

        Returns:
            dict[str, np.ndarray]: Raw query predictions keyed by adapted method.
        """
        _validate_seed(seed)
        x, y, queries = _profiles(x, y, queries)
        labels = _assignments(folds, len(x))
        size = len(x) + len(queries)
        views = {
            name: _similarity(kernels[name], size, name)
            for name in ("genept", "go", "reactome", "string")
        }
        descriptors = response_matrix(genept_coordinates, "GenePT coordinates")
        if descriptors.shape != (size, self.settings.genept_components):
            raise ValueError("GenePT coordinates must align with the targets and feature count.")
        covariance = np.asarray(covariances)
        if (
            covariance.shape != (2, x.shape[1], x.shape[1])
            or covariance.dtype.kind not in "fiu"
            or not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.transpose(0, 2, 1))
            or np.linalg.eigvalsh(covariance.astype(float)).min() < -1e-8
        ):
            raise ValueError("Expected two symmetric positive semidefinite control covariances.")
        predictions = {
            "zo1": zo1(x, y, queries, self.settings),
            "kipert_bures": queries @ bures_map(covariance.astype(float)),
        }
        predictions["direct_ridge"], predictions["correct_and_smooth"] = corrected_ridge(
            x, y, queries, labels, views["string"], self.settings
        )
        predictions.update(kernel_predictions(x, y, queries, labels, views, self.settings))
        predictions["perturbmap_local"], predictions["perturbmap"] = perturbmap(
            np.vstack((x, queries)), y, labels, descriptors, seed, self.settings
        )
        if any(not np.isfinite(value).all() for value in predictions.values()):
            raise ArithmeticError("A baseline produced non-finite predictions.")
        return predictions
