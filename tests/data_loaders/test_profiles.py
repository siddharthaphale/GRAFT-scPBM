"""Small synthetic panels for checking target order and measurement separation."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pydantic import ValidationError

from graft.data_loaders import PairedProfiles, ResponseDataset
from graft.graphs import GraphSettings


class ProfileTests(unittest.TestCase):
    """Construct prepared panels from small arrays with identifiable rows."""

    def setUp(self) -> None:
        """Create a temporary data root, six candidates and two query genes.

        Returns:
            None: Register the temporary directory for cleanup after the test.
        """
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.targets = np.array(list("ABCDEFGH"))
        self.source = np.arange(16, dtype=float).reshape(8, 2)
        self.anchors = np.array([[2, 0, 1], [5, 3, 4]])

    def _write_panel(self, dataset: ResponseDataset) -> None:
        """Write only the quantities available for prediction on a common split.

        Args:
            dataset (ResponseDataset): Reader that defines the panel layout.

        Returns:
            None: Store the split and source measurements without query outcomes.
        """
        split = self.root / "splits" / dataset.dataset
        split.mkdir(parents=True)
        folder = dataset.folder
        folder.mkdir(parents=True)
        np.save(split / "folds.npy", np.arange(6) % 3)
        np.save(split / "groups.npy", [0, 1])
        np.save(split / "anchors.npy", self.anchors)
        if dataset.dataset == "stem_cells":
            np.save(split / "targets.npy", np.append(self.targets, "I"))
            np.save(split / "gene_names.npy", ["X", "Y", "Z"])
            np.save(split / "readout_positions.npy", [2, 0])
            np.save(folder / "source_profiles.npy", np.vstack((self.source, [[30.0, 31.0]])))
            np.save(folder / "anchor_destination.npy", -self.source[:6])
            np.save(folder / "agreement.npy", [0.0, 0.75, 1.0])
            return
        np.save(split / "targets.npy", self.targets)
        np.save(folder / "query_source.npy", self.source[6:])
        np.save(folder / "agreement.npy", [0.0, 0.75])
        if dataset.dataset == "orion":
            np.save(split / f"{dataset.source}_readouts.npy", ["X", "Y"])
            np.save(folder / "anchor_source.npy", self.source[:6])
            np.save(folder / "anchor_destination.npy", -self.source[:6])
        else:
            np.save(split / "readouts.npy", ["X", "Y"])
            np.save(folder / "anchor_profiles.npy", [self.source[:6], -self.source[:6]])

    def test_orion_query_outcomes_open_separately(self) -> None:
        """Select anchors in their prescribed order before adding the destination file.

        Returns:
            None: Check profile separation and rejection of reordered scoring inputs.
        """
        dataset = ResponseDataset(root=self.root, dataset="orion", source="hct116")
        self._write_panel(dataset)
        profiles = dataset.load_profiles()
        np.testing.assert_array_equal(profiles.queries, ["G", "H"])
        np.testing.assert_array_equal(profiles.select_anchors(1, start=1), self.anchors[1:])
        with self.assertRaises(ValueError):
            profiles.select_anchors(2, start=1)
        np.save(dataset.folder / "query_destination.npy", -self.source[6:])
        np.testing.assert_array_equal(dataset.load_destination(profiles), -self.source[6:])
        reversed_panel = profiles.model_copy(update={"readouts": profiles.readouts[::-1]})
        with self.assertRaises(ValueError):
            dataset.load_destination(reversed_panel)

    def test_orion_biological_views(self) -> None:
        """Check that graph and annotation rows use the same ordered selection.

        Returns:
            None: Verify rectangular and square kernels, coordinates and covariance order.
        """
        dataset = ResponseDataset(root=self.root, dataset="orion", source="hek293t")
        self._write_panel(dataset)
        profiles = dataset.load_profiles()
        graph_folder = self.root / "prepared" / "graph"
        graph_folder.mkdir()
        (graph_folder / "genes.json").write_text(json.dumps(self.targets.tolist()), "utf-8")
        np.save(graph_folder / "edges.npy", [[2], [6]])
        graph = dataset.load_graph(profiles, GraphSettings())
        selected = self.anchors[0]
        np.testing.assert_array_equal(graph.coverage(selected), [2, 0])

        folder = dataset.folder.parent / "priors"
        folder.mkdir()
        similarity = np.eye(len(self.targets))
        similarity[2, 6] = similarity[6, 2] = 0.5
        for name in ("genept", "biological_processes", "reactome"):
            np.save(folder / f"{name}.npy", similarity)
        np.save(folder / "genept_coordinates.npy", self.source)
        priors = dataset.load_priors(profiles)
        for indices in ([-1, 0], [1, 1], [1, 6]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                priors.subset(np.array(indices), 6, square=False)
        rows = np.r_[selected, 6, 7]
        for square in (False, True):
            kernels, coordinates = priors.subset(selected, 6, square=square)
            np.testing.assert_array_equal(coordinates, self.source[rows])
            for kernel in kernels.values():
                expected = similarity[np.ix_(rows, rows if square else selected)]
                np.testing.assert_allclose(kernel, expected)
        covariance = np.stack([np.eye(2), 2 * np.eye(2)])
        np.save(dataset.folder / "control_covariances.npy", covariance)
        np.testing.assert_array_equal(dataset.load_control_covariances(), covariance)

    def test_stem_cell_gallery(self) -> None:
        """Exclude supplementary genes while retaining the selected readout order.

        Returns:
            None: Check the same target slice for profiles, agreement and scoring.
        """
        dataset = ResponseDataset(root=self.root, dataset="stem_cells")
        self._write_panel(dataset)
        profiles = dataset.load_profiles()
        np.testing.assert_array_equal(profiles.readouts, ["Z", "X"])
        np.testing.assert_array_equal(profiles.query_source, self.source[6:])
        np.testing.assert_array_equal(profiles.agreement, [0.0, 0.75])
        np.save(dataset.folder / "query_targets.npy", ["G", "H", "I"])
        np.save(dataset.folder / "query_destination.npy", [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        np.testing.assert_array_equal(dataset.load_destination(profiles), [[1, 2], [3, 4]])
        np.save(dataset.folder / "query_targets.npy", ["H", "G", "I"])
        with self.assertRaises(ValueError):
            dataset.load_destination(profiles)
        np.save(self.root / "splits/stem_cells/readout_positions.npy", [-1, 0])
        with self.assertRaises(ValueError):
            dataset.load_profiles()

    def test_telohaec_alignment_and_invalid_inputs(self) -> None:
        """Read basal and stimulated profiles and reject invalid pairings.

        Returns:
            None: Exercise anchor exclusions, finite values and shared axes.
        """
        dataset = ResponseDataset(root=self.root, dataset="telohaec")
        self._write_panel(dataset)
        profiles = dataset.load_profiles()
        np.testing.assert_array_equal(profiles.anchor_source, self.source[:6])
        np.testing.assert_array_equal(profiles.anchor_destination, -self.source[:6])
        for name, invalid in (
            ("targets", np.array(list("ABCDEFGG"))),
            ("anchors", np.array([[0, 1, 6]])),
            ("anchors", np.array([[0, 0, 2]])),
            ("agreement", np.array([0.5, np.nan])),
            ("agreement", np.array([0.5, 2.0])),
            ("query_source", np.ones((2, 3))),
        ):
            with self.subTest(name=name), self.assertRaises(ValidationError):
                PairedProfiles.model_validate({**profiles.model_dump(), name: invalid})
