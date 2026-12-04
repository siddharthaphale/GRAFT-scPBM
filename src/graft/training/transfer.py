"""Fit response branches once, then compare biological networks on the same anchors."""

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as validated_dataclass

from graft.models.responses import ResponseBranches, response_matrix

from .selection import (
    HeldPredictions,
    TransferSettings,
    fit_blend,
    fit_branches,
    mixture_weight,
    prior_weights,
)


def _similarity(values: np.ndarray, rows: int, anchors: int) -> np.ndarray:
    """Check the order-dependent dimensions and range of biological similarities.

    Args:
        values (np.ndarray): Against-anchor similarity matrix.
        rows (int): Number of queries, including anchor rows when fitting a coefficient.
        anchors (int): Number of selected anchors.

    Returns:
        np.ndarray: Finite similarities with the expected shape.
    """
    matrix = response_matrix(values, "similarity")
    if matrix.shape != (rows, anchors):
        raise ValueError(f"Expected similarity shape {(rows, anchors)}, got {matrix.shape}.")
    if matrix.min() < -1e-7 or matrix.max() > 1.0 + 1e-7:
        raise ValueError("Biological similarities must lie between zero and one.")
    return matrix


@dataclass(frozen=True)
class FittedTransfer:
    """One response blend and the held-anchor predictions used to compare networks."""

    settings: TransferSettings
    branches: ResponseBranches
    alpha: float
    _destination: np.ndarray
    _held: tuple[HeldPredictions, ...]

    @property
    def beta(self) -> float:
        """Read the selected inverse temperature.

        Returns:
            float: Concentration of local attention.
        """
        return self.branches.beta

    @property
    def scale(self) -> float:
        """Read the selected local correction scale.

        Returns:
            float: Multiplier on aggregated residuals.
        """
        return self.branches.scale

    @property
    def ridge_penalty(self) -> float:
        """Read the selected ridge penalty.

        Returns:
            float: Penalty on the trace-normalised kernel.
        """
        return self.branches.ridge_penalty

    @property
    def ridge_scale(self) -> float:
        """Read the selected global correction scale.

        Returns:
            float: Multiplier on the ridge predictions of residuals.
        """
        return self.branches.ridge_scale

    def _inputs(
        self, queries: np.ndarray, agreement: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Align query responses with their source reliability coefficients.

        Args:
            queries (np.ndarray): Source perturbation profiles.
            agreement (np.ndarray): One coefficient per query.

        Returns:
            tuple[np.ndarray, np.ndarray]: Profiles and a column of shrinkage factors.
        """
        profiles = response_matrix(queries, "queries")
        if profiles.shape[1] != self._destination.shape[1]:
            raise ValueError("Queries and anchors must use the same readout axis.")
        rho = np.asarray(agreement)
        if rho.shape != (len(profiles),) or rho.dtype.kind not in "fiu":
            raise ValueError("Supply one real agreement value per query.")
        if not np.isfinite(rho).all() or np.any((rho < 0) | (rho > 1)):
            raise ValueError("Agreement values must be finite and in [0, 1].")
        return profiles, rho[:, None]

    def predict_ridge(self, queries: np.ndarray, agreement: np.ndarray) -> np.ndarray:
        """Predict from calibration and the global correction only.

        Args:
            queries (np.ndarray): Source query profiles.
            agreement (np.ndarray): Source reliability per query.

        Returns:
            np.ndarray: Shrunk calibrated ridge predictions.
        """
        profiles, rho = self._inputs(queries, agreement)
        return rho * self.branches.predict_ridge(profiles)

    def predict(
        self, queries: np.ndarray, similarity: np.ndarray | None, agreement: np.ndarray
    ) -> np.ndarray:
        """Transfer responses with a fixed graph contribution or omit the graph.

        Args:
            queries (np.ndarray): Source query profiles.
            similarity (np.ndarray | None): Query-by-anchor similarities or None for omission.
            agreement (np.ndarray): Source reliability per query.

        Returns:
            np.ndarray: Destination predictions with one row per query.
        """
        profiles, rho = self._inputs(queries, agreement)
        response = self.branches.predict(profiles)
        prediction = response.blend(self.alpha)
        if similarity is not None:
            graph = _similarity(similarity, len(profiles), len(self._destination))
            prediction += response.correction(graph, self.alpha)
        return rho * prediction

    @cached_property
    def _validation(self) -> tuple[np.ndarray, tuple[float, ...]]:
        """Learn fold-specific mixtures without the corresponding held outcomes.

        Returns:
            tuple[np.ndarray, tuple[float, ...]]: Held predictions and local weights by fold.
        """
        # The branch fits for each outer complement already exist from fitting alpha.
        # Only its local weight needs a further nested validation on that complement.
        source = self.branches.calibration.source
        held = np.empty_like(self._destination)
        weights = []
        for fold in self._held:
            rows = fold.training
            inner = np.arange(len(rows)) % self.settings.folds
            alpha, _ = fit_blend(source[rows], self._destination[rows], inner, self.settings)
            held[fold.held] = fold.predictions.blend(alpha)
            weights.append(alpha)
        return held, tuple(weights)

    def _held_increment(self, graph: np.ndarray) -> np.ndarray:
        """Evaluate a network on disjoint anchor folds with cached response fits.

        Args:
            graph (np.ndarray): Biological similarities with anchors in the first rows.

        Returns:
            np.ndarray: Out-of-fold changes in predicted responses.
        """
        base, weights = self._validation
        delta = np.empty_like(base)
        for fold, alpha in zip(self._held, weights, strict=True):
            block = graph[np.ix_(fold.held, fold.training)]
            delta[fold.held] = fold.predictions.correction(block, alpha)
        return delta

    def graph_weight(self, anchor_similarity: np.ndarray) -> float:
        """Choose a graph multiplier using held anchors before applying agreement.

        Args:
            anchor_similarity (np.ndarray): Square biological kernel on the fitting anchors.

        Returns:
            float: Fitted fraction of the graph increment in [0, 1].
        """
        n = len(self._destination)
        graph = _similarity(anchor_similarity, n, n)
        base, _ = self._validation
        return mixture_weight(base, self._held_increment(graph), self._destination)

    def predict_adaptive(
        self, queries: np.ndarray, kernel: np.ndarray, agreement: np.ndarray
    ) -> np.ndarray:
        """Fit the network contribution on anchors, then apply it to the queries.

        Args:
            queries (np.ndarray): Source query profiles.
            kernel (np.ndarray): Anchor rows followed by query rows, against anchors only.
            agreement (np.ndarray): Source reliability per query.

        Returns:
            np.ndarray: Destination predictions with an anchor-estimated graph contribution.
        """
        profiles, rho = self._inputs(queries, agreement)
        n = len(self._destination)
        graph = _similarity(kernel, n + len(profiles), n)
        base, _ = self._validation
        weight = mixture_weight(base, self._held_increment(graph), self._destination)
        response = self.branches.predict(profiles)
        delta = response.correction(graph[n:], self.alpha)
        return rho * (response.blend(self.alpha) + weight * delta)

    def predict_with_priors(
        self,
        queries: np.ndarray,
        genept: np.ndarray,
        pathways: np.ndarray,
        string: np.ndarray | None,
        agreement: np.ndarray,
    ) -> np.ndarray:
        """Hold the jointly fitted annotation predictor fixed when adding STRING.

        All kernels have anchor rows followed by query rows and only anchor columns.
        Each increment is relative to the same response-only prediction.

        Args:
            queries (np.ndarray): Source query profiles.
            genept (np.ndarray): Fourth powers of GenePT cosines.
            pathways (np.ndarray): Mean of the GO and Reactome kernels.
            string (np.ndarray | None): STRING kernel or None for the annotation reference.
            agreement (np.ndarray): Source reliability per query.

        Returns:
            np.ndarray: Predictions after applying source agreement once to the full sum.
        """
        profiles, rho = self._inputs(queries, agreement)
        n = len(self._destination)
        rows = n + len(profiles)
        genept = _similarity(genept, rows, n)
        pathways = _similarity(pathways, rows, n)
        if string is not None:
            string = _similarity(string, rows, n)
        base, _ = self._validation
        description = self._held_increment(genept)
        pathway = self._held_increment(pathways)
        a, b = prior_weights(
            base, description, pathway, self._destination, self.settings.prior_tolerance
        )
        response = self.branches.predict(profiles)
        predicted = response.blend(self.alpha)
        predicted += a * response.correction(genept[n:], self.alpha)
        predicted += b * response.correction(pathways[n:], self.alpha)
        if string is not None:
            reference = base + a * description + b * pathway
            graph_delta = self._held_increment(string)
            weight = mixture_weight(reference, graph_delta, self._destination)
            predicted += weight * response.correction(string[n:], self.alpha)
        return rho * predicted


@validated_dataclass(config=ConfigDict(strict=True, extra="forbid", frozen=True))
class TransferEstimator:
    """Fit a transferable response blend without seeing query outcomes or graph scores."""

    settings: TransferSettings = field(default_factory=TransferSettings)

    def fit(self, x: np.ndarray, y: np.ndarray, folds: np.ndarray) -> FittedTransfer:
        """Select the blend on held anchors and refit the branches on all anchors.

        Args:
            x (np.ndarray): Source profiles of the selected anchors.
            y (np.ndarray): Destination profiles on identical anchor and readout axes.
            folds (np.ndarray): Integer validation labels from zero to the fold count minus one.

        Returns:
            FittedTransfer: Fitted coefficients and branch predictions for graph comparisons.
        """
        source = response_matrix(x, "x").copy()
        destination = response_matrix(y, "y").copy()
        if source.shape != destination.shape:
            raise ValueError("Paired source and destination profiles must have identical axes.")
        labels = np.asarray(folds)
        if labels.shape != (len(source),) or labels.dtype.kind not in "iu":
            raise ValueError("Supply one integer fold label per anchor.")
        if self.settings.folds > len(source) or not np.array_equal(
            np.unique(labels), np.arange(self.settings.folds)
        ):
            raise ValueError("Fold labels must cover all folds starting at zero.")
        alpha, held = fit_blend(source, destination, labels, self.settings)
        model = fit_branches(source, destination, labels, self.settings)
        return FittedTransfer(self.settings, model, alpha, destination, held)
