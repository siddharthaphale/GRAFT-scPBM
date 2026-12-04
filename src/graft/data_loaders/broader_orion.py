"""Compare two anchor populations on the same broader Orion query panel."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from graft.evaluation import PanelScores
from graft.graphs import BiologicalGraph, GraphSettings
from graft.models import agreement

from .datasets import ResponseDataset, load_array
from .profiles import PairedProfiles

if TYPE_CHECKING:
    import polars as pl


@dataclass(frozen=True)
class _Design:
    """Common target partition, anchor sets and source-specific readout positions."""

    ids: np.ndarray
    symbols: np.ndarray
    order: np.ndarray
    groups: np.ndarray
    folds: np.ndarray
    anchors: np.ndarray
    columns: np.ndarray
    axis: np.ndarray
    readouts: np.ndarray


def _split_cells(owner: np.ndarray, batch: np.ndarray, seed: int = 2_026_120_104) -> np.ndarray:
    """Alternate halves within targets after randomly ordering batches and cells.

    Args:
        owner (np.ndarray): Target index of each eligible cell in sample and barcode order.
        batch (np.ndarray): Sample position of each cell in that same order.
        seed (int): Randomisation seed shared by the two cell lines.

    Returns:
        np.ndarray: Half zero or one for each cell, balanced even for singleton batches.
    """
    rng = np.random.default_rng(seed)
    groups = (owner + 1) * (int(batch.max()) + 1) + batch
    keys, codes = np.unique(groups, return_inverse=True)
    order = np.lexsort((rng.random(len(owner)), rng.permutation(len(keys))[codes], owner))
    positions = np.arange(len(order))
    starts = np.maximum.accumulate(np.where(np.r_[True, np.diff(owner[order]) != 0], positions, 0))
    # Index zero in the random offsets belongs to non-targeting controls.
    flip = rng.integers(2, size=int(owner.max()) + 2)
    half = np.empty(len(owner), dtype=np.int8)
    half[order] = (positions - starts + flip[owner[order] + 1]) % 2
    return half


def _batch_sums(
    frame: pl.DataFrame,
    owner: np.ndarray,
    half: np.ndarray,
    tokens: np.ndarray,
    count: int,
    target_sum: float = 4_000.0,
    block_size: int = 512,
) -> np.ndarray:
    """Normalise each full library before retaining the readout union.

    Args:
        frame (pl.DataFrame): Sparse counts for one sample in barcode order.
        owner (np.ndarray): Target position per cell.
        half (np.ndarray): Assigned half per cell.
        tokens (np.ndarray): Ordered tokens for both source panels together.
        count (int): Total number of targets.
        target_sum (float): Library size used for both treated cells and controls.
        block_size (int): Number of sparse cell libraries to process together.

    Returns:
        np.ndarray: Sums of log-transformed expression by half, target and readout.
    """
    sums = np.zeros((2, count, len(tokens)))
    lookup = np.full(int(tokens.max()) + 1, -1)
    lookup[tokens] = np.arange(len(tokens))
    for start in range(0, len(frame), block_size):
        block = frame.slice(start, block_size)
        ids, counts = block["gene_token_id"], block["gene_expression"]
        lengths = ids.list.len()
        if (
            (lengths == 0).any()
            or not lengths.equals(counts.list.len())
            or not lengths.equals(ids.list.n_unique())
        ):
            raise ValueError("Expected distinct gene tokens and one count per token.")
        gene = ids.explode().to_numpy()
        values = counts.explode().to_numpy()
        if (
            gene.dtype.kind not in "iu"
            or gene.min() < 0
            or not np.isfinite(values).all()
            or values.min() < 0
            or np.any(values != np.floor(values))
        ):
            raise ValueError("Gene tokens and counts must be nonnegative integers.")
        ends = lengths.to_numpy().cumsum(dtype=np.intp)
        totals = np.add.reduceat(values, np.r_[0, ends[:-1]], dtype=np.float64)
        if totals.min() <= 0 or not np.array_equal(totals, block["total_counts"].to_numpy()):
            raise ValueError("Inconsistent library sizes in Orion counts.")
        keep = np.flatnonzero(gene < len(lookup))
        keep = keep[lookup[gene[keep]] >= 0]
        cells = np.searchsorted(ends, keep, side="right")
        transformed = np.log1p(values[keep] * (target_sum / totals[cells]))
        indices = half[start + cells], owner[start + cells], lookup[gene[keep]]
        np.add.at(sums, indices, transformed)
    return sums


def _effects(
    sums: np.ndarray, cells: np.ndarray, control_sums: np.ndarray, controls: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct full and split responses under the two control conventions.

    Args:
        sums (np.ndarray): Expression sums by half, target and readout.
        cells (np.ndarray): Cell counts by half, target and sample.
        control_sums (np.ndarray): Control expression sums by half, sample and readout.
        controls (np.ndarray): Number of control cells by half and sample.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: Matched full effects, pooled effects and
            the two effects using each half's own matched controls.
    """
    if (
        sums.ndim != 3
        or sums.shape[0] != 2
        or cells.ndim != 3
        or cells.shape[:2] != sums.shape[:2]
        or controls.shape != (2, cells.shape[2])
        or control_sums.shape != (*controls.shape, sums.shape[2])
        or any(a.dtype.kind not in "iu" for a in (cells, controls))
        or np.any(cells < 0)
        or np.any(cells.sum(axis=2) == 0)
        or np.any(controls <= 0)
        or not np.isfinite(sums).all()
        or not np.isfinite(control_sums).all()
    ):
        raise ValueError("Expected aligned counts and expression sums in both halves.")
    means = control_sums / controls[:, :, None]
    total = cells.sum(axis=(0, 2))[:, None]
    treated = sums.sum(axis=0) / total
    matched = treated - cells.sum(axis=0) @ means[0] / total
    pooled = treated - control_sums[0].sum(axis=0) / controls[0].sum()
    halves = (sums - cells @ means) / cells.sum(axis=2)[:, :, None]
    return matched, pooled, halves


class BroaderOrion(BaseModel):
    """Access paired Orion profiles or the corresponding per-target comparisons."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    root: Path
    source: Literal["hct116", "hek293t"]
    panel: Literal["essential", "representative"]

    @property
    def _split(self) -> Path:
        """Locate target, sample and gene assignments.

        Returns:
            Path: Common split directory.
        """
        return self.root / "splits" / "broader"

    @property
    def _folder(self) -> Path:
        """Locate local counts, controls and per-target scores.

        Returns:
            Path: Prepared broader Orion directory.
        """
        return self.root / "prepared" / "broader"

    @property
    def _destination(self) -> str:
        """Identify the opposite cell line.

        Returns:
            str: Destination cell line in the selected direction.
        """
        return "hek293t" if self.source == "hct116" else "hct116"

    @cached_property
    def _design(self) -> _Design:
        """Check that both anchor policies refer to the same ordered queries.

        Returns:
            _Design: Candidate and query assignments and the selected gene panel.
        """
        with np.load(self._split / "cohort.npz", allow_pickle=False) as cohort:
            ids, symbols, order = (cohort[key] for key in ("ids", "target", "order"))
            groups = cohort["groups"]
        with np.load(self._split / "readouts.npz", allow_pickle=False) as split:
            folds, anchors = split["fold"], split["orders"]
            columns = split["columns"]
            axis = split["axes"][int(self.source == "hek293t")]
            n = len(folds)
            held = order[n:]
            if (
                order.dtype.kind not in "iu"
                or not np.array_equal(np.sort(order), np.arange(len(ids)))
                or not np.array_equal(ids, np.unique(ids))
                or symbols.shape != ids.shape
                or len(np.unique(symbols)) != len(ids)
                or groups.shape != held.shape
                or not np.array_equal(held, split["held"])
                or not np.array_equal(ids[order[:n]], split["representative"])
                or not np.array_equal(ids[held], split["ids"])
                or not np.array_equal(symbols[held], split["target"])
                or not np.array_equal(groups, split["groups"])
            ):
                raise ValueError("Inconsistent broader Orion target assignments.")
        readouts = load_array(self.root / "splits" / "orion", f"{self.source}_readouts")
        names = load_array(self._split, "gene_names")
        if (
            columns.ndim != 1
            or columns.dtype.kind not in "iu"
            or axis.ndim != 1
            or axis.dtype.kind not in "iu"
            or np.any(columns < 0)
            or np.any(columns >= len(names))
            or np.any(axis < 0)
            or np.any(axis >= len(columns))
            or not np.array_equal(names[columns[axis]], readouts)
        ):
            raise ValueError("Broader and essential Orion readouts differ.")
        return _Design(ids, symbols, order, groups, folds, anchors, columns, axis, readouts)

    def prepare(self) -> None:
        """Aggregate local Orion Parquet samples once for both directions and anchor policies.

        Returns:
            None: Save the missing cell-line summaries with separate candidate and query arrays.
        """
        for line in ("hct116", "hek293t"):
            output = self._folder / f"{line}_moments.npz"
            if output.exists():
                continue
            sums, cells = self._aggregate(line)
            design = self._design
            candidates = design.order[: len(design.folds)]
            queries = design.order[len(design.folds) :]
            self._folder.mkdir(parents=True, exist_ok=True)
            with output.open("xb") as file:
                np.savez_compressed(
                    file,
                    targets=design.symbols[design.order],
                    columns=design.columns,
                    samples=load_array(self._split, f"{line}_samples"),
                    candidate_sums=sums[:, candidates],
                    candidate_cells=cells[:, candidates],
                    query_sums=sums[:, queries],
                    query_cells=cells[:, queries],
                )

    def _aggregate(self, line: str, minimum_per_half: int = 6) -> tuple[np.ndarray, np.ndarray]:
        """Assign cells in sample and barcode order before summing each sample.

        Args:
            line (str): Orion cell line whose raw samples to read.
            minimum_per_half (int): Minimum number of cells in each half for each target.

        Returns:
            tuple[np.ndarray, np.ndarray]: Expression sums and sample counts by half and target.
        """
        import polars as pl

        design = self._design
        targets = pl.read_csv(self._split / "targets.csv")
        if not np.array_equal(targets["stable"].to_numpy(), design.ids) or not np.array_equal(
            targets["gene_target"].to_numpy(), design.symbols
        ):
            raise ValueError("Target symbols or stable IDs do not match the broader cohort.")
        samples = load_array(self._split, f"{line}_samples")
        tokens = load_array(self._split, "gene_tokens")[design.columns]
        if (
            not np.array_equal(samples, np.unique(samples))
            or tokens.dtype.kind not in "iu"
            or np.any(tokens < 0)
            or len(np.unique(tokens)) != len(tokens)
        ):
            raise ValueError("Expected sorted unique samples and distinct gene tokens.")
        paths = [self.root / "raw" / "orion" / f"{sample}.parquet" for sample in samples]
        # Every retained target has a unique symbol and a known count in each cell line.
        eligible = (
            (pl.col("pass_guide_filter") == 1)
            & (pl.col("num_features") == 2)
            & pl.col("gene_target").is_in(design.symbols.tolist())
        )
        metadata = (
            pl.scan_parquet(paths)
            .filter(eligible)
            .select("sample", "cell_barcode", "gene_target")
            .collect()
            .sort("sample", "cell_barcode")
        )
        unique_cells = metadata["cell_barcode"].n_unique()
        if unique_cells != len(metadata) or sum(metadata.null_count().row(0)):
            raise ValueError("Expected one complete assignment per cell barcode.")
        mapping = {symbol: i for i, symbol in enumerate(design.symbols.tolist())}
        owner = metadata["gene_target"].replace_strict(mapping, return_dtype=pl.Int64).to_numpy()
        batches = {sample: i for i, sample in enumerate(samples.tolist())}
        batch = metadata["sample"].replace_strict(batches, return_dtype=pl.Int64).to_numpy()
        key = "hct_cells" if line == "hct116" else "hek_cells"
        if not np.array_equal(np.bincount(owner, minlength=len(targets)), targets[key].to_numpy()):
            raise ValueError(f"Cell counts differ from the broader {line} target panel.")
        half = _split_cells(owner, batch)
        cells = np.zeros((2, len(targets), len(samples)), dtype=np.int64)
        np.add.at(cells, (half, owner, batch), 1)
        if cells.sum(axis=2).min() < minimum_per_half:
            raise ValueError(f"Each target requires at least {minimum_per_half} cells per half.")
        sums = np.zeros((2, len(targets), len(tokens)))
        bounds = np.searchsorted(batch, np.arange(len(samples) + 1))
        for i, path in enumerate(paths):
            rows = slice(int(bounds[i]), int(bounds[i + 1]))
            if rows.start == rows.stop:
                continue
            frame = (
                pl.scan_parquet(path)
                .filter(eligible)
                .select(*metadata.columns, "gene_token_id", "gene_expression", "total_counts")
                .collect()
                .sort("cell_barcode")
            )
            subset = metadata.slice(rows.start, rows.stop - rows.start)
            if not frame.select(metadata.columns).equals(subset) or sum(frame.null_count().row(0)):
                raise ValueError(f"Cell assignments or measurements differ for {samples[i]}.")
            sums += _batch_sums(frame, owner[rows], half[rows], tokens, len(targets))
        return sums, cells

    def _responses(
        self, line: str, role: Literal["candidate", "query"]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read only the requested population on the source-selected gene panel.

        Args:
            line (str): Cell line containing the measurements.
            role (str): Representative candidate pool or the shared queries.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: Matched, pooled and split responses.
        """
        design = self._design
        path = self._folder / f"{line}_moments.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Use prepare() with the local Orion samples.")
        samples = load_array(self._split, f"{line}_samples")
        with np.load(path, allow_pickle=False) as data:
            if (
                not np.array_equal(data["targets"], design.symbols[design.order])
                or not np.array_equal(data["columns"], design.columns)
                or not np.array_equal(data["samples"], samples)
            ):
                raise ValueError("Orion expression summaries do not match the requested axes.")
            sums = data[f"{role}_sums"]
            cells = data[f"{role}_cells"]
            count = len(design.folds) if role == "candidate" else len(design.groups)
            expression_shape = (2, count, len(design.columns))
            cell_shape = (2, count, len(samples))
            if sums.shape != expression_shape or cells.shape != cell_shape:
                raise ValueError(f"Inconsistent {role} summary dimensions.")
        columns = design.columns[design.axis]
        control_sums = load_array(self._folder, f"{line}_control_sums")[:, :, columns]
        controls = load_array(self._folder, f"{line}_control_counts")
        return _effects(sums[:, :, design.axis], cells, control_sums, controls)

    def load_profiles(self) -> PairedProfiles:
        """Assemble paired candidates and source queries without destination query data.

        Returns:
            PairedProfiles: Prediction inputs for the selected anchor policy.
        """
        design = self._design
        n = len(design.folds)
        matched, query, halves = self._responses(self.source, "query")
        if self.panel == "essential":
            folder = self.root / "prepared" / "orion" / self.source
            source = load_array(folder, "anchor_source")
            destination = load_array(folder, "anchor_destination")
            candidates = load_array(self.root / "splits" / "orion", "targets")[:n]
        else:
            source = self._responses(self.source, "candidate")[0]
            destination = self._responses(self._destination, "candidate")[0]
            candidates = design.symbols[design.order[:n]]
        return PairedProfiles(
            targets=np.concatenate((candidates, design.symbols[design.order[n:]])),
            readouts=design.readouts,
            anchor_source=source,
            anchor_destination=destination,
            query_source=query,
            agreement=agreement(halves[0], halves[1], matched),
            groups=design.groups,
            folds=design.folds,
            anchors=design.anchors,
        )

    def load_graph(self, profiles: PairedProfiles, settings: GraphSettings) -> BiologicalGraph:
        """Use the common STRING graph with the requested candidate population.

        Args:
            profiles (PairedProfiles): Candidate and query symbols in prediction order.
            settings (GraphSettings): Matched graph controls.

        Returns:
            BiologicalGraph: STRING neighbourhoods for the given profiles.
        """
        dataset = ResponseDataset(root=self.root, dataset="orion", source=self.source)
        return dataset.load_graph(profiles, settings)

    def load_destination(self, profiles: PairedProfiles) -> np.ndarray:
        """Read pooled destination query effects on the prediction axes.

        Args:
            profiles (PairedProfiles): Inputs describing the held-out queries and readouts.

        Returns:
            np.ndarray: Measured destination responses in query order.
        """
        design = self._design
        queries = design.symbols[design.order[len(design.folds) :]]
        if not np.array_equal(profiles.queries, queries) or not np.array_equal(
            profiles.readouts, design.readouts
        ):
            raise ValueError("Destination scoring requires matching queries and readouts.")
        return self._responses(self._destination, "query")[1]

    def load_halves(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Separate prediction cells from cells used to measure cross-context changes.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: Source halves zero and one followed by
                destination half one, all with batch-matched controls.
        """
        source = self._responses(self.source, "query")[2]
        destination = self._responses(self._destination, "query")[2]
        return source[0], source[1], destination[1]

    def load_scores(self) -> PanelScores:
        """Load the paired prediction errors and ranks without raw cell counts.

        Returns:
            PanelScores: Scores and network coverage for each anchor set and query.
        """
        prefix = f"{self.panel}_{self.source}"
        methods = {
            "fixed_string": load_array(self._folder, f"{prefix}_string"),
            "response_only": load_array(self._folder, f"{prefix}_response_only"),
            "zo1": load_array(self._folder, f"{prefix}_zo1"),
        }
        coverage = load_array(self._folder, f"{prefix}_coverage")
        if len(coverage) != len(self._design.anchors):
            raise ValueError("Broader Orion scores must cover the selected anchor sets.")
        return PanelScores(groups=self._design.groups, methods=methods, coverage=coverage)

    def load_changes(self) -> dict[str, np.ndarray]:
        """Read the representative-anchor comparison of predicted and measured changes.

        Returns:
            dict[str, np.ndarray]: Cosines by anchor set and query for each method.
        """
        if self.panel != "representative":
            raise ValueError("The change comparison uses representative anchors.")
        values = load_array(self._folder, f"representative_{self.source}_changes")
        names = ("fixed_string", "response_only", "constant", "shuffled")
        expected = (len(self._design.anchors), len(names), len(self._design.groups))
        if (
            values.shape != expected
            or not np.isfinite(values).all()
            or np.any(np.abs(values) > 1.0 + 1e-12)
        ):
            raise ValueError("Expected one valid change cosine per anchor set, method and query.")
        return {name: values[:, i] for i, name in enumerate(names)}
