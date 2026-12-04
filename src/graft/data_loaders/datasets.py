"""Read cross-context panels with prediction and evaluation kept separate."""

import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from graft.graphs import BiologicalGraph, GraphSettings

from .profiles import BiologicalPriors, PairedProfiles


def load_array(folder: Path, name: str) -> np.ndarray:
    """Read a named array without deserialising Python objects.

    Args:
        folder (Path): Directory containing aligned arrays.
        name (str): Descriptive array name without extension.

    Returns:
        np.ndarray: Read-only numerical or string values.
    """
    return np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)


class ResponseDataset(BaseModel):
    """Access a panel by its dataset and source context from one shared data root."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    root: Path
    dataset: Literal["orion", "telohaec", "stem_cells"]
    source: Literal["hct116", "hek293t"] | None = None

    @property
    def folder(self) -> Path:
        """Resolve a prepared panel using its source-specific readout axis.

        Returns:
            Path: Directory of model inputs.
        """
        base = self.root / "prepared" / self.dataset
        if self.dataset == "orion" and self.source is not None:
            return base / self.source
        if self.dataset == "orion" or self.source is not None:
            raise ValueError("Specify the source cell line for Orion only.")
        return base

    def load_profiles(self) -> PairedProfiles:
        """Load prediction inputs, excluding the reserved destination outcomes.

        Returns:
            PairedProfiles: Profiles and identities for a common transfer interface.
        """
        inputs = self.folder
        split = self.root / "splits" / self.dataset
        targets = load_array(split, "targets")
        folds = load_array(split, "folds")
        groups = load_array(split, "groups")
        n, q = len(folds), len(groups)
        agreement = load_array(inputs, "agreement")

        if self.dataset == "stem_cells":
            # The essential-gene gallery precedes a separate supplementary population.
            source = load_array(inputs, "source_profiles")
            if len(source) != len(targets) or len(agreement) != len(targets) - n:
                raise ValueError("Stem-cell source profiles do not match the target identities.")
            anchor_source, query_source = source[:n], source[n : n + q]
            anchor_destination = load_array(inputs, "anchor_destination")
            names = load_array(split, "gene_names")
            positions = load_array(split, "readout_positions")
            if (
                positions.dtype.kind not in "iu"
                or positions.ndim != 1
                or np.any(positions < 0)
                or np.any(positions >= len(names))
            ):
                raise ValueError("Invalid readout positions in the stem-cell panel.")
            readouts = names[positions]
            targets, agreement = targets[: n + q], agreement[:q]
        else:
            query_source = load_array(inputs, "query_source")
            if self.dataset == "telohaec":
                anchor_source, anchor_destination = load_array(inputs, "anchor_profiles")
                readouts = load_array(split, "readouts")
            else:
                anchor_source = load_array(inputs, "anchor_source")
                anchor_destination = load_array(inputs, "anchor_destination")
                readouts = load_array(split, f"{self.source}_readouts")

        return PairedProfiles(
            targets=targets,
            readouts=readouts,
            anchor_source=anchor_source,
            anchor_destination=anchor_destination,
            query_source=query_source,
            agreement=agreement,
            groups=groups,
            folds=folds,
            anchors=load_array(split, "anchors"),
        )

    def load_destination(self, profiles: PairedProfiles) -> np.ndarray:
        """Open destination measurements for scoring a specified gallery.

        Args:
            profiles (PairedProfiles): Prediction inputs defining the expected axes.

        Returns:
            np.ndarray: Destination effects in query and readout order.
        """
        reference = self.load_profiles()
        for name in ("targets", "readouts"):
            if not np.array_equal(getattr(profiles, name), getattr(reference, name)):
                raise ValueError(f"Scoring panel differs on {name}.")
        destination = load_array(self.folder, "query_destination")
        if self.dataset == "stem_cells":
            size = len(profiles.queries)
            symbols = load_array(self.folder, "query_targets")
            if not np.array_equal(symbols[:size], profiles.queries):
                raise ValueError("Destination targets differ from the prediction gallery.")
            destination = destination[:size]
        if destination.shape != profiles.query_source.shape or not np.isfinite(destination).all():
            raise ValueError("Expected aligned and finite destination responses.")
        return destination

    def load_graph(self, profiles: PairedProfiles, settings: GraphSettings) -> BiologicalGraph:
        """Index the same STRING network for a panel and its candidate pool.

        Args:
            profiles (PairedProfiles): Ordered candidates and query symbols.
            settings (GraphSettings): Matched network control settings.

        Returns:
            BiologicalGraph: Weighted neighbourhoods on the specified targets.
        """
        folder = self.root / "prepared" / "graph"
        genes = json.loads((folder / "genes.json").read_text(encoding="utf-8"))
        return BiologicalGraph(
            genes, load_array(folder, "edges"), profiles.targets, len(profiles.folds), settings
        )

    def load_priors(self, profiles: PairedProfiles) -> BiologicalPriors:
        """Read aligned GenePT, GO and Reactome representations.

        Args:
            profiles (PairedProfiles): Target order for the essential Orion panel.

        Returns:
            BiologicalPriors: Pairwise views and low-dimensional target descriptors.
        """
        if self.dataset != "orion" or not np.array_equal(
            profiles.targets, load_array(self.root / "splits" / "orion", "targets")
        ):
            raise ValueError("The prior comparison requires the essential Orion panel.")
        folder = self.folder.parent / "priors"
        priors = BiologicalPriors(
            genept=load_array(folder, "genept"),
            genept_coordinates=load_array(folder, "genept_coordinates"),
            biological_processes=load_array(folder, "biological_processes"),
            reactome=load_array(folder, "reactome"),
        )
        if len(priors.genept) != len(profiles.targets):
            raise ValueError("The prior and profile target axes differ.")
        return priors

    def load_control_covariances(self) -> np.ndarray:
        """Load the matched pair of source and destination control covariances.

        Returns:
            np.ndarray: Two readout covariance matrices for the KiPERT comparison.
        """
        return load_array(self.folder, "control_covariances")
