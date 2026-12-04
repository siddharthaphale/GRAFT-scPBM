"""Aligned, response-level inputs shared by the perturbation screens."""

from typing import Self

import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator


class PairedProfiles(BaseModel):
    """Keep destination query measurements outside the prediction interface."""

    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", arbitrary_types_allowed=True
    )

    targets: np.ndarray
    readouts: np.ndarray
    anchor_source: np.ndarray
    anchor_destination: np.ndarray
    query_source: np.ndarray
    agreement: np.ndarray
    groups: np.ndarray
    folds: np.ndarray
    anchors: np.ndarray

    @model_validator(mode="after")
    def validate_alignment(self) -> Self:
        """Check response axes, anchor membership and split separation.

        Returns:
            Self: Inputs with aligned profiles, identifiers and groups.
        """
        if self.anchor_source.ndim != 2 or self.query_source.ndim != 2:
            raise ValueError("Anchor and query profiles must be matrices.")
        n, width = self.anchor_source.shape
        count = len(self.query_source)
        if n < 1 or width < 1 or count < 2:
            raise ValueError("Expected anchors, readouts and at least two queries.")
        for ids, size in ((self.targets, n + count), (self.readouts, width)):
            if ids.shape != (size,) or len(np.unique(ids)) != size or ids.dtype.kind != "U":
                raise ValueError("Expected one unique symbol for every target and readout.")
            if np.any(np.char.strip(ids) == ""):
                raise ValueError("Gene identifiers cannot be blank.")
        if self.anchor_destination.shape != (n, width) or self.query_source.shape != (count, width):
            raise ValueError("All profiles must share the readout axis.")
        if self.agreement.shape != (count,) or self.groups.shape != (count,):
            raise ValueError("Agreement and CORUM groups must match the query axis.")
        if self.groups.dtype.kind not in "iu" or self.folds.dtype.kind not in "iu":
            raise ValueError("Fold and component identifiers must be integers.")
        if self.folds.shape != (n,) or self.anchors.ndim != 2 or not self.anchors.size:
            raise ValueError("Expected one fold per candidate and a matrix of anchor sets.")
        if (
            self.anchors.dtype.kind not in "iu"
            or np.any(self.anchors < 0)
            or self.anchors.max() >= n
        ):
            raise ValueError("Anchor indices must refer only to candidate rows.")
        if np.any(np.diff(np.sort(self.anchors, axis=1), axis=1) == 0):
            raise ValueError("Anchor indices must be distinct within each set.")
        matrices = (self.anchor_source, self.anchor_destination, self.query_source)
        for values in (*matrices, self.agreement):
            if values.dtype.kind != "f" or not np.isfinite(values).all():
                raise ValueError("Expected finite floating-point measurements.")
        if np.any((self.agreement < 0) | (self.agreement > 1)):
            raise ValueError("Source agreement must be between zero and one.")
        return self

    @property
    def queries(self) -> np.ndarray:
        """Identify the targets held out of paired fitting.

        Returns:
            np.ndarray: Query gene symbols in scoring order.
        """
        return self.targets[len(self.folds) :]

    def select_anchors(self, count: int, start: int = 0) -> np.ndarray:
        """Select a contiguous collection of paired perturbation sets.

        Args:
            count (int): Number of sets.
            start (int): First set index.

        Returns:
            np.ndarray: One row of distinct candidate positions per set.
        """
        if type(count) is not int or type(start) is not int or start < 0 or count < 1:
            raise ValueError("Expected a positive set count and a nonnegative offset.")
        if start + count > len(self.anchors):
            raise ValueError("The requested sets exceed the available assignments.")
        return self.anchors[start : start + count]


class BiologicalPriors(BaseModel):
    """Aligned biological similarity matrices and target descriptors."""

    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", arbitrary_types_allowed=True
    )

    genept: np.ndarray
    biological_processes: np.ndarray
    reactome: np.ndarray
    genept_coordinates: np.ndarray

    @model_validator(mode="after")
    def validate_priors(self) -> Self:
        """Check the shared target dimension and finiteness.

        Returns:
            Self: Priors in candidate then query order.
        """
        if self.genept_coordinates.ndim != 2 or not np.isfinite(self.genept_coordinates).all():
            raise ValueError("Expected a finite matrix of GenePT coordinates.")
        n = len(self.genept_coordinates)
        for matrix in (self.genept, self.biological_processes, self.reactome):
            if matrix.shape != (n, n) or not np.isfinite(matrix).all():
                raise ValueError("Biological similarities must be square and finite.")
        return self

    def subset(
        self, anchors: np.ndarray, candidates: int, *, square: bool
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Select the same anchors and all query genes in each biological view.

        Args:
            anchors (np.ndarray): Positions of the selected candidates.
            candidates (int): Total candidate count.
            square (bool): Include query columns for graph diffusion and baseline alignment.

        Returns:
            tuple[dict[str, np.ndarray], np.ndarray]: Kernels and aligned GenePT coordinates.
        """
        if (
            type(candidates) is not int
            or not 0 < candidates < len(self.genept)
            or anchors.ndim != 1
            or anchors.dtype.kind not in "iu"
            or not len(anchors)
            or len(np.unique(anchors)) != len(anchors)
            or np.any(anchors < 0)
            or np.any(anchors >= candidates)
        ):
            raise ValueError("Prior rows must refer to distinct candidate anchors.")
        rows = np.r_[anchors, candidates : len(self.genept)]
        index = np.ix_(rows, rows if square else anchors)
        kernels = {
            "genept": self.genept[index],
            "go": self.biological_processes[index],
            "reactome": self.reactome[index],
        }
        return kernels, self.genept_coordinates[rows]
