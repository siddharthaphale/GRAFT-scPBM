"""Separate destination forecasts from evaluation on measured responses."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Self

import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator

from graft.evaluation import PanelScores, profile_scores


class DestinationPredictions(BaseModel):
    """Predictions for a fixed gallery in anchor-set, target and readout order."""

    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", arbitrary_types_allowed=True
    )

    targets: np.ndarray
    readouts: np.ndarray
    groups: np.ndarray
    coverage: np.ndarray
    methods: Mapping[str, np.ndarray]

    @model_validator(mode="after")
    def validate_axes(self) -> Self:
        """Protect aligned predictions before opening the destination measurements.

        Returns:
            Self: Predictions on a common gallery with read-only arrays.
        """
        if self.targets.ndim != 1 or self.groups.shape != self.targets.shape:
            raise ValueError("Expected one group per query.")
        if self.coverage.ndim != 2 or self.coverage.shape[1] != len(self.targets):
            raise ValueError("Expected one coverage indicator per anchor set and query.")
        if not self.methods or self.readouts.ndim != 1 or not len(self.readouts):
            raise ValueError("Expected at least one predictor and one readout.")
        for name, values in self.methods.items():
            if values.shape != (*self.coverage.shape, len(self.readouts)):
                raise ValueError(f"Misaligned predictions for {name}.")
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite predictions for {name}.")
            values.setflags(write=False)
        object.__setattr__(self, "methods", MappingProxyType(dict(self.methods)))
        return self

    def score(self, observed: np.ndarray) -> PanelScores:
        """Compare every predictor to the same destination gallery.

        Args:
            observed (np.ndarray): Query measurements aligned by target and readout.

        Returns:
            PanelScores: Errors and ranks on all anchor sets.
        """
        if observed.shape != (len(self.targets), len(self.readouts)):
            raise ValueError("Measurements must match the predicted gallery.")
        methods = {
            name: np.stack([profile_scores(panel, observed) for panel in panels])
            for name, panels in self.methods.items()
        }
        return PanelScores(groups=self.groups, coverage=self.coverage, methods=methods)
