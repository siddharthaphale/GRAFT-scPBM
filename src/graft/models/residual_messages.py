"""Optional PyTorch Geometric implementation of the residual messages."""

from math import isfinite

import torch
from torch import Tensor
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax


class AnchorMessages(MessagePassing):
    """Send anchor residuals along all edges of a directed bipartite graph."""

    def __init__(self) -> None:
        """Sum messages after normalising the incoming weights for each query.

        Returns:
            None: Initialise the message aggregation rule.
        """
        super().__init__(aggr="add")

    def forward(
        self, residual: Tensor, similarity: Tensor, overlap: Tensor, beta: float
    ) -> Tensor:
        """Construct the message graph and aggregate incoming residuals.

        Args:
            residual (Tensor): Anchor-by-readout calibration residuals.
            similarity (Tensor): Query-by-anchor source cosines.
            overlap (Tensor): Biological similarities on the same axes.
            beta (float): Positive inverse temperature.

        Returns:
            Tensor: Aggregated correction for each query and readout.
        """
        for matrix in (residual, similarity, overlap):
            if matrix.ndim != 2 or not matrix.numel() or not matrix.is_floating_point():
                raise ValueError("Messages and similarities must be nonempty floating matrices.")
            if matrix.device != residual.device or matrix.dtype != residual.dtype:
                raise ValueError("All message tensors must share a dtype and device.")
            if not torch.isfinite(matrix).all():
                raise ValueError("Messages and similarities must be finite.")
        if similarity.shape != overlap.shape or similarity.size(1) != residual.size(0):
            raise ValueError("Similarity columns must align with anchor residuals.")
        if isinstance(beta, bool) or not isfinite(beta) or beta <= 0:
            raise ValueError("Inverse temperature must be positive and finite.")

        n_query, n_anchor = similarity.shape
        send = torch.arange(n_anchor, device=residual.device).repeat(n_query)
        receive = torch.arange(n_query, device=residual.device).repeat_interleave(n_anchor)
        edges = torch.stack([send, receive])
        logits = beta * (similarity + overlap).flatten()
        weight = softmax(logits, index=receive, num_nodes=n_query)
        return self.propagate(
            edges, size=(n_anchor, n_query), x=(residual, None), weight=weight
        )

    def message(self, x_j: Tensor, weight: Tensor) -> Tensor:
        """Scale each sender's residual by its edge weight.

        Args:
            x_j (Tensor): Anchor profiles gathered in edge order.
            weight (Tensor): One normalised weight per edge.

        Returns:
            Tensor: Edge-by-readout messages.
        """
        return weight[:, None] * x_j
