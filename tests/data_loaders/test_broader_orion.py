"""Check both Orion anchor populations against a common set of held-out targets."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from graft.data_loaders import BroaderOrion
from graft.data_loaders.broader_orion import _split_cells


class BroaderOrionTest(unittest.TestCase):
    """Use distinguishable batches, halves, cell lines and source readouts."""

    def setUp(self) -> None:
        """Create a target partition and two source-specific readout panels.

        Returns:
            None: Attach the split and control arrays to the test case.
        """
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.split = self.root / "splits" / "broader"
        self.prepared = self.root / "prepared" / "broader"
        orion = self.root / "splits" / "orion"
        for folder in (self.split, self.prepared, orion):
            folder.mkdir(parents=True)
        np.savez(
            self.split / "cohort.npz",
            ids=["a", "b", "c", "d"],
            target=["A", "B", "C", "D"],
            order=[1, 3, 0, 2],
            groups=[0, 1],
        )
        np.savez(
            self.split / "readouts.npz",
            fold=[0, 1],
            orders=[[0, 1], [1, 0]],
            columns=[2, 0],
            axes=[[1], [0]],
            held=[0, 2],
            representative=["b", "d"],
            ids=["a", "c"],
            target=["A", "C"],
            groups=[0, 1],
        )
        np.save(orion / "targets.npy", ["E", "F"])
        np.save(orion / "hct116_readouts.npy", ["g0"])
        np.save(orion / "hek293t_readouts.npy", ["g2"])
        np.save(self.split / "gene_names.npy", ["g0", "g1", "g2"])
        for line in ("hct116", "hek293t"):
            np.save(self.split / f"{line}_samples.npy", [f"{line}_0", f"{line}_1"])
            controls = np.zeros((2, 2, 3))
            controls[:, :, 0] = [[1, 3], [2, 4]]
            np.save(self.prepared / f"{line}_control_sums.npy", controls)
            np.save(self.prepared / f"{line}_control_counts.npy", np.ones((2, 2), dtype=int))
        self.data = BroaderOrion(root=self.root, source="hct116", panel="representative")

    def _moments(self, line: str, queries: bool) -> None:
        """Supply candidate summaries and optionally the corresponding query rows.

        Args:
            line (str): Cell line to populate.
            queries (bool): Include held-out measurements.

        Returns:
            None: Save distinguishable effects for each half and line.
        """
        cells = np.array([[[1, 0], [0, 1]], [[1, 0], [0, 1]]])
        sums = np.zeros((2, 2, 2))
        sums[:, :, 1] = [[5, 8], [5, 9]]
        if line == "hek293t":
            sums += 10
        extra = {"query_sums": sums, "query_cells": cells} if queries else {}
        np.savez(
            self.prepared / f"{line}_moments.npz",
            targets=["B", "D", "A", "C"],
            columns=[2, 0],
            samples=[f"{line}_0", f"{line}_1"],
            candidate_sums=sums + 1,
            candidate_cells=cells,
            **extra,
        )

    def test_control_conventions_and_held_out_queries(self) -> None:
        """Compare pooled queries, matched anchors and split controls by hand.

        Returns:
            None: Check prediction inputs before supplying any destination query data.
        """
        self._moments("hct116", queries=True)
        self._moments("hek293t", queries=False)
        profiles = self.data.load_profiles()
        np.testing.assert_array_equal(profiles.targets, ["B", "D", "A", "C"])
        np.testing.assert_allclose(profiles.anchor_source[:, 0], [5, 6.5])
        np.testing.assert_allclose(profiles.anchor_destination[:, 0], [15, 16.5])
        np.testing.assert_allclose(profiles.query_source[:, 0], [3, 6.5])
        np.testing.assert_allclose(profiles.agreement, [0.75, 25 / 30.25])
        self._moments("hek293t", queries=True)
        np.testing.assert_allclose(self.data.load_destination(profiles)[:, 0], [13, 16.5])
        first, second, destination = self.data.load_halves()
        np.testing.assert_allclose(first[:, 0], [4, 5])
        np.testing.assert_allclose(second[:, 0], [3, 5])
        np.testing.assert_allclose(destination[:, 0], [13, 15])
        reverse = BroaderOrion(root=self.root, source="hek293t", panel="representative")
        with self.assertRaisesRegex(ValueError, "readouts"):
            reverse.load_destination(profiles)

    def test_essential_anchors_share_the_same_queries(self) -> None:
        """Replace only the anchor pool in the broader prediction inputs.

        Returns:
            None: Verify the query identities, expression and agreement are unchanged.
        """
        self._moments("hct116", queries=True)
        self._moments("hek293t", queries=False)
        anchor = self.root / "prepared" / "orion" / "hct116"
        anchor.mkdir(parents=True)
        np.save(anchor / "anchor_source.npy", [[1.0], [2.0]])
        np.save(anchor / "anchor_destination.npy", [[3.0], [4.0]])
        data = BroaderOrion(root=self.root, source="hct116", panel="essential")
        essential = data.load_profiles()
        reference = self.data.load_profiles()
        np.testing.assert_array_equal(essential.targets, ["E", "F", "A", "C"])
        np.testing.assert_array_equal(essential.anchor_destination[:, 0], [3, 4])
        np.testing.assert_array_equal(essential.query_source, reference.query_source)
        np.testing.assert_array_equal(essential.agreement, reference.agreement)
        with self.assertRaisesRegex(ValueError, "representative"):
            data.load_changes()

    def test_retained_comparisons_do_not_require_counts(self) -> None:
        """Recover the predictor and control labels from stored per-target results.

        Returns:
            None: Check the method, query and anchor-set axes independently.
        """
        prefix = "representative_hct116"
        for index, method in enumerate(("string", "response_only", "zo1")):
            np.save(self.prepared / f"{prefix}_{method}.npy", np.full((2, 2, 2), index / 3))
        np.save(self.prepared / f"{prefix}_coverage.npy", [[0, 1], [2, 1]])
        changes = np.arange(16).reshape(2, 4, 2) / 16
        np.save(self.prepared / f"{prefix}_changes.npy", changes)
        scores = self.data.load_scores()
        np.testing.assert_array_equal(scores.coverage, [[0, 1], [2, 1]])
        np.testing.assert_allclose(scores.ranks("response_only"), [1 / 3, 1 / 3])
        np.testing.assert_allclose(scores.errors("fixed_string"), [0, 0])
        np.testing.assert_allclose(scores.errors("zo1"), [2 / 3, 2 / 3])
        observed = self.data.load_changes()
        for index, name in enumerate(("fixed_string", "response_only", "constant", "shuffled")):
            np.testing.assert_array_equal(observed[name], changes[:, index])

    def test_cell_balance_with_singleton_batches(self) -> None:
        """Check that singleton batches do not all favour the same half.

        Returns:
            None: Check the number of cells per target and per batch.
        """
        owner = np.repeat([0, 1], 6)
        batch = np.tile([0, 0, 1, 2, 3, 4], 2)
        half = _split_cells(owner, batch)
        for target in (0, 1):
            np.testing.assert_array_equal(np.bincount(half[owner == target]), [3, 3])
            pair = half[(owner == target) & (batch == 0)]
            np.testing.assert_array_equal(np.bincount(pair), [1, 1])

    @unittest.skipUnless(find_spec("polars") is not None, "Parquet inputs require Polars.")
    def test_preparation_normalises_before_selecting_readouts(self) -> None:
        """Reconstruct both directions with a third gene outside the readout union.

        Returns:
            None: Check that every library includes the omitted gene during normalisation.
        """
        import polars as pl

        raw = self.root / "raw" / "orion"
        raw.mkdir(parents=True)
        np.save(self.split / "gene_tokens.npy", [3, 4, 5])
        pl.DataFrame(
            {
                "stable": list("abcd"),
                "gene_target": list("ABCD"),
                "hct_cells": [12] * 4,
                "hek_cells": [12] * 4,
            }
        ).write_csv(self.split / "targets.csv")
        for line in ("hct116", "hek293t"):
            for i in range(2):
                sample = f"{line}_{i}"
                pl.DataFrame(
                    {
                        "sample": [sample] * 24,
                        "cell_barcode": [f"{sample}_{j}" for j in range(24)],
                        "gene_target": list("ABCD") * 6,
                        "pass_guide_filter": [1] * 24,
                        "num_features": [2] * 24,
                        "gene_token_id": [[3, 5, 90]] * 24,
                        "gene_expression": [[1, 2, 1]] * 24,
                        "total_counts": [4] * 24,
                    }
                ).write_parquet(raw / f"{sample}.parquet")
        self.data.prepare()
        reverse = BroaderOrion(root=self.root, source="hek293t", panel="representative")
        np.testing.assert_allclose(self.data.load_profiles().query_source, np.log1p(1000) - 2)
        np.testing.assert_allclose(reverse.load_profiles().query_source, np.log1p(2000))
