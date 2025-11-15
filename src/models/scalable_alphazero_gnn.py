"""
ScalableAlphaZero GNN Architecture for Abalone

Based on the paper: "Train on Small, Play the Large: Scaling Up Board Games
with AlphaZero and GNN" (arXiv:2107.08387)

Uses PyTorch Geometric's official GINConv implementation.

Key features:
- Graph Isomorphism Network (GIN) with 3 layers
- Hidden dimension: 512
- Layer normalization
- Concatenation of intermediate representations
- Dual-head output (policy + value)
- Compatible interface with existing trainer

Author: Based on Ben-Assayag & El-Yaniv (2021)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_mean_pool
from typing import Dict, Tuple, Optional


class ScalableAlphaZeroGNN(nn.Module):
    """
    ScalableAlphaZero GNN architecture using PyTorch Geometric.

    Architecture:
    - 3 GINConv layers with hidden dimension 512
    - Residual connections within each GIN layer
    - Layer normalization after each GIN layer
    - Concatenation of all intermediate representations
    - 2 fully-connected layers with layer normalization
    - Dual output heads (policy and value)
    """

    def __init__(
        self,
        node_feature_dim: int = 6,  # 5 from state + 1 is_global flag
        hidden_dim: int = 512,
        num_gin_layers: int = 3,
        dropout: float = 0.3,
        edge_feature_dim: int = 6,  # 6 directions (zeros for global edges)
        mlp_layers: int = 1  # Number of layers in GIN MLP (start simple)
    ):
        """
        Args:
            node_feature_dim: Dimension of input node features (default: 6)
                              [0]: empty (1/0)
                              [1]: black marble (1/0)
                              [2]: white marble (1/0)
                              [3]: distance to center (normalized)
                              [4]: distance to edge (normalized)
                              [5]: is_global flag (1 for global node, 0 for board nodes)
            hidden_dim: Hidden dimension for GIN layers
            num_gin_layers: Number of GIN layers (default: 3)
            dropout: Dropout probability
            edge_feature_dim: Dimension of edge features (default: 6)
                             6 hex directions (all zeros for global edges)
            mlp_layers: Number of layers in each GIN MLP (1 or 2, default: 1)
        """
        super().__init__()

        self.node_feature_dim = node_feature_dim
        self.hidden_dim = hidden_dim
        self.num_gin_layers = num_gin_layers
        self.edge_feature_dim = edge_feature_dim
        self.mlp_layers = mlp_layers

        # Initial projection to hidden dimension
        self.input_projection = nn.Linear(node_feature_dim, hidden_dim)

        # GIN layers using PyTorch Geometric's GINEConv (with edge features)
        self.gin_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()

        for i in range(num_gin_layers):
            # Create MLP for this GIN layer
            # The paper doesn't specify MLP depth, so we make it configurable
            if mlp_layers == 1:
                # Single layer: just a linear transformation
                mlp = nn.Linear(hidden_dim, hidden_dim)
            elif mlp_layers == 2:
                # Two layers: Linear -> ReLU -> Linear (common choice)
                mlp = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim)
                )
            else:
                raise ValueError(f"mlp_layers must be 1 or 2, got {mlp_layers}")

            # GINEConv incorporates edge features into message passing
            # This is crucial for Abalone where edge directions matter!
            self.gin_layers.append(GINEConv(mlp, edge_dim=edge_feature_dim, train_eps=True))
            self.layer_norms.append(nn.LayerNorm(hidden_dim))

        # After concatenation, we have num_gin_layers * hidden_dim + node_feature_dim
        # (concatenate GIN outputs + original input features)
        # With global node: 3 * 512 + 6 = 1542
        concat_dim = num_gin_layers * hidden_dim + node_feature_dim

        # Two fully-connected layers (shared by both heads) as specified in the paper
        self.fc1 = nn.Linear(concat_dim, hidden_dim * 2)
        self.bn1 = nn.BatchNorm1d(hidden_dim * 2)
        self.fc2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(dropout)

        # Policy head (per-node): two components for Abalone's action structure
        # 1. Node selection: probability of using this node
        self.policy_node_selection = nn.Linear(hidden_dim, 1)
        # 2. Action on node: which of the 6*7=42 actions to take from this node
        self.policy_node_action = nn.Linear(hidden_dim, 6 * 7)

        # Value head (per-node, then pooled)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        graph_data: Dict[str, torch.Tensor],
        valid_actions: Optional[torch.Tensor] = None,
        return_value: bool = False
    ) -> torch.Tensor:
        """
        Forward pass using PyTorch Geometric's GINConv.

        Args:
            graph_data: Dictionary containing:
                - 'node_features': Node features [num_nodes, node_feature_dim]
                - 'edge_index': Edge connectivity [2, num_edges]
                - 'batch': Batch assignment [num_nodes] (optional)
            valid_actions: Valid action mask [batch_size, action_dim] (optional)
            return_value: Whether to also return value prediction

        Returns:
            If return_value=False: Policy probabilities [batch_size, action_dim]
            If return_value=True: Tuple of (policy, value)
        """
        x = graph_data['node_features']
        edge_index = graph_data['edge_index']
        batch = graph_data.get('batch', None)

        # Determine batch size
        if batch is not None:
            batch_size = batch.max().item() + 1
        else:
            batch_size = 1
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        # Node features already have correct dimension (6) from graph builder
        # [0]: empty, [1]: black, [2]: white, [3]: dist_center, [4]: dist_edge, [5]: is_global
        # No feature selection needed!

        # Store original node features for concatenation
        node_features_orig = x  # [num_nodes, 6]

        # Initial projection
        x = self.input_projection(x)
        x = F.relu(x)

        # Store intermediate representations for concatenation
        layer_outputs = []

        # Get edge features from graph_data
        edge_attr = graph_data.get('edge_attr', None)

        # Pass through GIN layers with residual connections
        # (using PyTorch Geometric's GINEConv with edge features)
        for gin_layer, layer_norm in zip(self.gin_layers, self.layer_norms):
            # Residual connection: add input to GIN output
            identity = x
            x = gin_layer(x, edge_index, edge_attr)  # Pass edge features to GINEConv
            x = x + identity  # Residual/skip connection
            x = layer_norm(x)
            x = F.relu(x)
            layer_outputs.append(x)

        # Concatenate: all GIN layer outputs + original input features
        # [num_nodes, num_gin_layers * hidden_dim + node_feature_dim]
        # With global node: 3 * 512 + 6 = 1542
        x = torch.cat(layer_outputs + [node_features_orig], dim=-1)

        # Two fully-connected layers with batch norm, ReLU, and dropout
        # Note: BatchNorm needs to handle variable node counts per graph
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)
        # Now x has shape [num_nodes, hidden_dim]

        # Policy head: factorized into node selection × action per node
        # This is scalable to different board sizes!

        # 1. Node selection logits (per-node score for being selected)
        node_selection_logits = self.policy_node_selection(x).squeeze(-1)  # [num_nodes]

        # 2. Action distribution at each node (6 directions × 7 pushes = 42 actions per node)
        node_action_logits = self.policy_node_action(x)  # [num_nodes, 42]

        # For each graph in batch, compute factorized policy
        actions_per_node = 42  # 6 directions × 7 pushes

        batch_policy = []
        for b in range(batch_size):
            mask = (batch == b)
            num_nodes_in_graph = mask.sum().item()

            # Get this graph's nodes (exclude global node which is last)
            # num_nodes_in_graph = total nodes (board positions + 1 global)
            # Actual board positions = num_nodes_in_graph - 1 (dynamic for different board sizes)
            num_board_nodes = num_nodes_in_graph - 1

            # Node selection: apply softmax over valid board nodes only (not out-of-bounds)
            b_node_sel_logits = node_selection_logits[mask][:num_board_nodes]  # [num_board_nodes]
            b_node_sel_probs = F.softmax(b_node_sel_logits, dim=0)  # [num_board_nodes]

            # Action per node: apply softmax over 42 actions for each node
            b_node_act_logits = node_action_logits[mask][:num_board_nodes]  # [num_board_nodes, 42]
            b_node_act_probs = F.softmax(b_node_act_logits, dim=1)  # [num_board_nodes, 42]

            # Combine: P(action) = P(node) × P(action|node)
            # Shape: [num_board_nodes, 1] × [num_board_nodes, 42] = [num_board_nodes, 42]
            b_node_sel_expanded = b_node_sel_probs.unsqueeze(-1).expand(-1, actions_per_node)
            combined_probs = b_node_sel_expanded * b_node_act_probs  # [num_board_nodes, 42]

            # Flatten to get policy over all actions
            # Total actions = num_board_nodes × 42
            flat_policy = combined_probs.reshape(-1)  # [num_board_nodes * 42]

            batch_policy.append(flat_policy)

        # Stack policies: [batch_size, num_board_nodes * 42]
        # Output dimension varies with board size - that's the whole point of scalability!
        policy = torch.stack(batch_policy, dim=0)

        # Apply valid action masking if provided
        # Note: masking happens after factorization, so invalid actions get zero probability
        if valid_actions is not None:
            policy = policy * valid_actions  # Zero out invalid actions
            # Renormalize
            policy = policy / (policy.sum(dim=-1, keepdim=True) + 1e-10)

        if not return_value:
            return policy

        # Value head: per-node value, then mean-pooled
        value_per_node = self.value_head(x)  # [num_nodes, 1]
        value = global_mean_pool(value_per_node, batch)  # [batch_size, 1]
        value = torch.tanh(value)  # Bounded to [-1, 1] as in the paper

        return policy, value


class SharedScalableAlphaZeroGNN(nn.Module):
    """
    Shared backbone version of ScalableAlphaZero GNN.

    This wraps the ScalableAlphaZero GNN to provide a shared_network
    interface compatible with the existing trainer.
    """

    def __init__(
        self,
        node_feature_dim: int = 6,  # 5 from state + 1 is_global
        hidden_dim: int = 512,
        num_gin_layers: int = 3,
        dropout: float = 0.3,
        edge_feature_dim: int = 6,  # 6 directions (zeros for global)
        mlp_layers: int = 1
    ):
        super().__init__()

        self.backbone = ScalableAlphaZeroGNN(
            node_feature_dim=node_feature_dim,
            hidden_dim=hidden_dim,
            num_gin_layers=num_gin_layers,
            dropout=dropout,
            edge_feature_dim=edge_feature_dim,
            mlp_layers=mlp_layers
        )

    def forward(
        self,
        graph_data: Dict[str, torch.Tensor],
        valid_actions: Optional[torch.Tensor] = None,
        return_value: bool = False
    ) -> torch.Tensor:
        """Forward pass through shared network."""
        return self.backbone(graph_data, valid_actions, return_value)


class ScalableAlphaZeroPolicyNet(nn.Module):
    """Policy network wrapper for compatibility."""

    def __init__(self, shared_network: SharedScalableAlphaZeroGNN):
        super().__init__()
        self.shared_network = shared_network

    def forward(
        self,
        graph_data: Dict[str, torch.Tensor],
        valid_actions: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass returning only policy."""
        return self.shared_network(graph_data, valid_actions, return_value=False)


class ScalableAlphaZeroValueNet(nn.Module):
    """Value network wrapper for compatibility."""

    def __init__(self, shared_network: SharedScalableAlphaZeroGNN):
        super().__init__()
        self.shared_network = shared_network

    def forward(self, graph_data: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Forward pass returning only value."""
        _, value = self.shared_network(graph_data, return_value=True)
        return value


def create_scalable_alphazero_networks(
    state_dim: Tuple[int, int] = (9, 61),
    action_dim: int = 2562,  # Ignored - output dim is dynamic
    hidden_dim: int = 512,
    num_layers: int = 3,
    dropout: float = 0.3,
    device: str = 'cuda',
    edge_feature_dim: int = 6,  # 6 hex directions
    mlp_layers: int = 1,  # Number of layers in GIN MLP (1 or 2, start simple)
    **kwargs  # Absorb extra args for compatibility
) -> Tuple[ScalableAlphaZeroPolicyNet, ScalableAlphaZeroValueNet]:
    """
    Create ScalableAlphaZero policy and value networks with shared backbone.

    Uses PyTorch Geometric's GINEConv for edge-aware message passing.
    Uses global node representation from graph builder.

    The policy output dimension is dynamic: num_board_nodes × 42.
    This varies with board size, enabling true scalability.

    Args:
        state_dim: State dimensions (channels, positions) - for compatibility
        action_dim: Ignored - output dimension is dynamic based on board size
        hidden_dim: Hidden dimension for GIN layers
        num_layers: Number of GIN layers
        dropout: Dropout probability
        device: Device to place networks on
        edge_feature_dim: Dimension of edge features (6 hex directions)
        mlp_layers: Number of layers in each GIN MLP (1 or 2, default: 1)
        **kwargs: Additional arguments for compatibility (ignored)

    Returns:
        Tuple of (policy_net, value_net) with shared backbone
    """
    # Node features from graph builder with global node:
    # 5 from state (empty, black, white, dist_center, dist_edge) + 1 is_global flag
    node_feature_dim = 6

    # Create shared backbone with edge-aware GIN layers
    shared_network = SharedScalableAlphaZeroGNN(
        node_feature_dim=node_feature_dim,
        hidden_dim=hidden_dim,
        num_gin_layers=num_layers,
        dropout=dropout,
        edge_feature_dim=edge_feature_dim,
        mlp_layers=mlp_layers
    ).to(device)

    # Create policy and value networks
    policy_net = ScalableAlphaZeroPolicyNet(shared_network).to(device)
    value_net = ScalableAlphaZeroValueNet(shared_network).to(device)

    return policy_net, value_net
