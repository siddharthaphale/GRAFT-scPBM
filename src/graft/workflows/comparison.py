"""Paired transfer, biological priors and graph controls on common anchor sets."""

from functools import cached_property
from typing import Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt, model_validator
from sklearn.preprocessing import normalize

from graft.baselines import BaselineEstimator
from graft.data_loaders.profiles import BiologicalPriors, PairedProfiles
from graft.graphs import BiologicalGraph
from graft.settings import ComparisonSettings
from graft.training import FittedTransfer, TransferEstimator

from .predictions import DestinationPredictions


class TransferComparison(BaseModel):
    """Share the paired fit across graph variants without using query outcomes."""

    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", arbitrary_types_allowed=True
    )

    profiles: PairedProfiles
    graph: BiologicalGraph
    settings: ComparisonSettings
    start: NonNegativeInt = 0
    count: PositiveInt | None = None

    @model_validator(mode="after")
    def check_graph(self) -> Self:
        """Require matching targets for message passing and fitting.

        Returns:
            Self: Comparison with aligned graph and response inputs.
        """
        self.graph.check_panel(self.profiles.targets, len(self.profiles.folds), self.settings.graph)
        return self

    @cached_property
    def anchors(self) -> np.ndarray:
        """Select the same paired target identities for each predictor.

        Returns:
            np.ndarray: Anchor positions in the candidate matrices.
        """
        return self.profiles.select_anchors(self.count or self.settings.anchor_sets, self.start)

    @cached_property
    def models(self) -> tuple[FittedTransfer, ...]:
        """Fit the response branches using only paired anchors.

        Returns:
            tuple[FittedTransfer, ...]: One reusable model per anchor set.
        """
        p = self.profiles
        estimator = TransferEstimator(self.settings.transfer)
        return tuple(
            estimator.fit(p.anchor_source[a], p.anchor_destination[a], p.folds[a])
            for a in self.anchors
        )

    @cached_property
    def coverage(self) -> np.ndarray:
        """Measure each query's connectivity to the actual anchors.

        Returns:
            np.ndarray: Anchor sets by queries, using intact STRING.
        """
        return np.stack([self.graph.coverage(a) for a in self.anchors])

    def _combine(self, panels: list[dict[str, np.ndarray]]) -> DestinationPredictions:
        """Collect corresponding forecasts from each selection of anchors.

        Args:
            panels (list[dict[str, np.ndarray]]): Named predictions for each selection.

        Returns:
            DestinationPredictions: Aligned forecasts for subsequent scoring.
        """
        return DestinationPredictions(
            targets=self.profiles.queries,
            readouts=self.profiles.readouts,
            groups=self.profiles.groups,
            coverage=self.coverage,
            methods={name: np.stack([panel[name] for panel in panels]) for name in panels[0]},
        )

    def predict(
        self,
        *,
        adaptive: bool = False,
        include_references: bool = False,
        include_zo1: bool = True,
        include_zero: bool = False,
    ) -> DestinationPredictions:
        """Compare response attention with fixed or learned graph corrections.

        Args:
            adaptive (bool): Estimate the STRING multiplier on held-out anchors.
            include_references (bool): Include calibrated ridge and Correct and Smooth.
            include_zo1 (bool): Include the adapted Zo-1 mean predictor.
            include_zero (bool): Include the no-response predictor.

        Returns:
            DestinationPredictions: Common forecasts retaining all query targets.
        """
        p = self.profiles
        q, rho = p.query_source, p.agreement
        baseline = BaselineEstimator(self.settings.baselines)
        panels = []
        for a, model in zip(self.anchors, self.models, strict=True):
            x, y = p.anchor_source[a], p.anchor_destination[a]
            kernel = self.graph.similarities(a)
            panel = {
                "response_only": model.predict(q, None, rho),
                "fixed_string": model.predict(q, kernel[len(a) :], rho),
            }
            if adaptive:
                panel["fitted_string"] = model.predict_adaptive(q, kernel, rho)
            if include_zero:
                panel["zero"] = np.zeros_like(q)
            if include_zo1:
                panel["zo1"] = baseline.predict_zo1(x, y, q) * rho[:, None]
            if include_references:
                panel["calibrated_ridge"] = model.predict_ridge(q, rho)
                corrected = baseline.predict_correct_and_smooth(
                    x, y, q, p.folds[a], self.graph.full_similarity(a)
                )
                panel["correct_and_smooth"] = corrected * rho[:, None]
            panels.append(panel)
        return self._combine(panels)

    def predict_benchmarks(
        self, priors: BiologicalPriors, covariances: np.ndarray
    ) -> DestinationPredictions:
        """Compare mean-response adaptations using the same agreement adjustment.

        Args:
            priors (BiologicalPriors): Aligned target kernels and descriptors.
            covariances (np.ndarray): Matched control covariances, source first.

        Returns:
            DestinationPredictions: Forecasts for all benchmark variants.
        """
        p = self.profiles
        estimator = BaselineEstimator(self.settings.baselines)
        panels = []
        for a in self.anchors:
            views, coordinates = priors.subset(a, len(p.folds), square=True)
            views["string"] = self.graph.full_similarity(a)
            forecasts = estimator.predict_benchmarks(
                p.anchor_source[a],
                p.anchor_destination[a],
                p.query_source,
                p.folds[a],
                views,
                covariances,
                self.settings.seed,
                coordinates,
            )
            panels.append({key: value * p.agreement[:, None] for key, value in forecasts.items()})
        return self._combine(panels)

    def predict_with_priors(self, priors: BiologicalPriors) -> DestinationPredictions:
        """Compare an annotation predictor with and without the extra graph term.

        Args:
            priors (BiologicalPriors): GenePT, GO biological processes and Reactome views.

        Returns:
            DestinationPredictions: Matched forecasts with fixed annotation contributions.
        """
        p = self.profiles
        panels = []
        for a, model in zip(self.anchors, self.models, strict=True):
            views, _ = priors.subset(a, len(p.folds), square=False)
            genept = views["genept"] ** self.settings.baselines.genept_power
            pathways = (views["go"] + views["reactome"]) / 2
            panels.append(
                {
                    name: model.predict_with_priors(
                        p.query_source, genept, pathways, network, p.agreement
                    )
                    for name, network in (
                        ("annotations", None),
                        ("annotations_string", self.graph.similarities(a)),
                    )
                }
            )
        return self._combine(panels)

    def predict_control(
        self, control: Literal["rewire", "permutation"], draw: int, *, adaptive: bool
    ) -> DestinationPredictions:
        """Apply one alternative network to all anchor sets.

        Args:
            control (str): Degree-preserving rewiring or matched label permutation.
            draw (int): Zero-based alternative graph index.
            adaptive (bool): Refit the graph multiplier for this network on paired anchors.

        Returns:
            DestinationPredictions: Forecasts for one alternative network.
        """
        if control not in ("rewire", "permutation"):
            raise ValueError("Expected a rewiring or label permutation.")
        p = self.profiles
        panels = []
        for a, model in zip(self.anchors, self.models, strict=True):
            kernel = self.graph.similarities(a, control=control, draw=draw)
            if adaptive:
                forecast = model.predict_adaptive(p.query_source, kernel, p.agreement)
            else:
                forecast = model.predict(p.query_source, kernel[len(a) :], p.agreement)
            panels.append({control: forecast})
        return self._combine(panels)

    def control_errors(
        self,
        observed: np.ndarray,
        control: Literal["rewire", "permutation"],
        draws: int,
        *,
        adaptive: bool,
    ) -> np.ndarray:
        """Retain target-level errors while considering one alternative graph at a time.

        Args:
            observed (np.ndarray): Aligned destination gallery.
            control (str): Graph randomisation family.
            draws (int): Number of alternative networks.
            adaptive (bool): Estimate the graph multiplier separately on each network.

        Returns:
            np.ndarray: One row per graph and one column per query.
        """
        if type(draws) is not int or not 1 <= draws <= self.settings.expanded_controls:
            raise ValueError("Choose a positive number of graphs within the comparison budget.")
        if observed.shape != self.profiles.query_source.shape or not np.isfinite(observed).all():
            raise ValueError("Expected a finite destination gallery aligned with the queries.")
        errors = []
        for draw in range(draws):
            panel = self.predict_control(control, draw, adaptive=adaptive)
            residual = panel.methods[control] - observed
            errors.append(np.sqrt(np.mean(np.square(residual), axis=2)).mean(axis=0))
        return np.stack(errors)

    def change_cosines(
        self,
        source_first: np.ndarray,
        source_second: np.ndarray,
        destination_second: np.ndarray,
        shuffle_seed: int = 8203,
    ) -> dict[str, np.ndarray]:
        """Compare predicted shifts with measurements from disjoint cells.

        Args:
            source_first (np.ndarray): Source responses for forecasting.
            source_second (np.ndarray): Independent source estimates for evaluation.
            destination_second (np.ndarray): Destination estimates for evaluation.
            shuffle_seed (int): Stream identifier for the common target permutation.

        Returns:
            dict[str, np.ndarray]: Change cosines for every anchor set and query.
        """
        p = self.profiles
        for half in (source_first, source_second, destination_second):
            if half.shape != p.query_source.shape or not np.isfinite(half).all():
                raise ValueError("The three half-sample matrices must match the query panel.")
        rng = np.random.default_rng([self.settings.seed, shuffle_seed])
        order = rng.permutation(len(source_first))
        truth = normalize(destination_second - source_second)
        agreement = np.ones(len(source_first))
        scores = []
        for a, model in zip(self.anchors, self.models, strict=True):
            kernel = self.graph.similarities(a)[len(a) :]
            full = model.predict(source_first, kernel, agreement) - source_first
            shifts = {
                "fixed_string": full,
                "response_only": model.predict(source_first, None, agreement) - source_first,
                "constant": (p.anchor_destination[a] - p.anchor_source[a]).mean(axis=0),
                "shuffled": full[order],
            }
            scores.append(
                {
                    name: (normalize(np.broadcast_to(shift, truth.shape)) * truth).sum(axis=1)
                    for name, shift in shifts.items()
                }
            )
        return {name: np.stack([panel[name] for panel in scores]) for name in scores[0]}
