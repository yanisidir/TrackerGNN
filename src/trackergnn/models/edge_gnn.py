"""First PyTorch Geometric edge-classification GNN."""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import SAGEConv


class EdgeGNN(nn.Module):
    """Simple message-passing model for TrackML edge classification."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        edge_feature_dim: int = 0,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        if hidden_channels < 2:
            raise ValueError("hidden_channels must be at least 2")
        if edge_feature_dim < 0:
            raise ValueError("edge_feature_dim must be non-negative")

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.dropout = dropout
        self.edge_feature_dim = edge_feature_dim
        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        for _ in range(num_layers - 1):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))

        edge_mlp_input_dim = 2 * hidden_channels + edge_feature_dim
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_mlp_input_dim, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, 1),
        )

    def encode_nodes(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Build node embeddings with SAGEConv message passing."""
        for conv in self.convs:
            x = conv(x, edge_index)
            x = torch.relu(x)
            x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        return x

    def classify_edges(
        self,
        node_embeddings: torch.Tensor,
        edge_label_index: torch.Tensor,
        edge_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Classify candidate edges from source and target node embeddings."""
        source, target = edge_label_index
        edge_embeddings = torch.cat([node_embeddings[source], node_embeddings[target]], dim=1)
        if self.edge_feature_dim:
            if edge_features is None:
                raise ValueError("edge_features are required when edge_feature_dim is nonzero")
            edge_embeddings = torch.cat([edge_embeddings, edge_features], dim=1)
        return self.edge_mlp(edge_embeddings).squeeze(-1)

    def forward(
        self,
        x: torch.Tensor,
        message_edge_index: torch.Tensor,
        edge_label_index: torch.Tensor | None = None,
        edge_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return edge logits for `edge_label_index` candidates."""
        if edge_label_index is None:
            edge_label_index = message_edge_index
        node_embeddings = self.encode_nodes(x, message_edge_index)
        return self.classify_edges(node_embeddings, edge_label_index, edge_features=edge_features)
