import torch
import numpy as np
from typing import Tuple, Dict, List, Set
from src.environment.board import AbaloneBoard
import torch.nn as nn
from numba import njit


@njit
def _jit_build_node_features(state, state_indices, normalized_coords, num_nodes, out_of_bounds_idx):
    """
    JIT-compiled function to build node features from state.

    Args:
        state: State array [channels, 61]
        state_indices: Index mapping [61]
        normalized_coords: Normalized coordinates [61, 2]
        num_nodes: Total number of nodes (62)
        out_of_bounds_idx: Index of out-of-bounds node (61)

    Returns:
        features: Node features array [num_nodes, 8]
    """
    # Initialize feature array
    features = np.zeros((num_nodes, 8), dtype=np.float32)

    # Set out-of-bounds node features
    features[out_of_bounds_idx, 3] = 1.0

    # Extract features for all valid positions using vectorized indexing
    num_pos = len(state_indices)

    # Occupancy features (channels 0-2)
    for i in range(num_pos):
        idx = state_indices[i]
        features[i, 0] = state[0, idx]  # Black
        features[i, 1] = state[1, idx]  # White
        features[i, 2] = state[2, idx]  # Empty
        features[i, 4] = state[3, idx]  # Distance to center
        features[i, 5] = state[4, idx]  # Distance to border

    # Normalized coordinates
    for i in range(num_pos):
        features[i, 6] = normalized_coords[i, 0]
        features[i, 7] = normalized_coords[i, 1]

    return features


@njit
def _jit_build_batch_features(states, state_indices, normalized_coords, num_nodes, out_of_bounds_idx):
    """
    JIT-compiled function to build node features from batch of states.

    Args:
        states: Batch of state arrays [batch_size, channels, 61]
        state_indices: Index mapping [61]
        normalized_coords: Normalized coordinates [61, 2]
        num_nodes: Total number of nodes (62)
        out_of_bounds_idx: Index of out-of-bounds node (61)

    Returns:
        features: Batched node features array [batch_size * num_nodes, 8]
    """
    batch_size = states.shape[0]
    total_nodes = batch_size * num_nodes
    features = np.zeros((total_nodes, 8), dtype=np.float32)

    num_pos = len(state_indices)

    for b in range(batch_size):
        offset = b * num_nodes
        state = states[b]

        # Set out-of-bounds node features
        features[offset + out_of_bounds_idx, 3] = 1.0

        # Extract features for all valid positions
        for i in range(num_pos):
            idx = state_indices[i]
            node_idx = offset + i
            features[node_idx, 0] = state[0, idx]  # Black
            features[node_idx, 1] = state[1, idx]  # White
            features[node_idx, 2] = state[2, idx]  # Empty
            features[node_idx, 4] = state[3, idx]  # Distance to center
            features[node_idx, 5] = state[4, idx]  # Distance to border
            features[node_idx, 6] = normalized_coords[i, 0]
            features[node_idx, 7] = normalized_coords[i, 1]

    return features


class AbaloneGraphBuilder:
    """
    Class to convert Abalone board states to graph representations for GNN processing.
    Leverages existing AbaloneBoard functionality to avoid code duplication.
    """
    
    def __init__(self, board_size: int = 9):
        """
        Initialize the graph builder with pre-computed graph structure.
        
        Args:
            board_size: Size of the Abalone board (standard is 9)
        """
        self.board_size = board_size
        
        # Create a temporary board to access its methods
        self.board = AbaloneBoard(board_size)
        
        # Use the directions from the board
        self.directions = self.board.directions
        
        # Pre-compute valid positions using board's hex_to_idx dictionary
        # Sort positions by their flat index for consistent ordering
        self.valid_positions = sorted(self.board._hex_to_idx.keys(),
                                     key=lambda pos: self.board._hex_to_idx[pos])

        self.position_to_index = {pos: idx for idx, pos in enumerate(self.valid_positions)}

        # Add special node for out-of-bounds
        self.out_of_bounds_idx = len(self.valid_positions)
        self.num_nodes = self.out_of_bounds_idx + 1

        # Pre-compute index mapping for vectorized state extraction
        self._state_indices = np.array([self.board._hex_to_idx[pos] for pos in self.valid_positions], dtype=np.int32)

        # Pre-compute normalized coordinates for all positions (store as numpy for JIT)
        self._normalized_coords_np = np.array(self.valid_positions, dtype=np.float32) / 4.0
        self._normalized_coords = torch.from_numpy(self._normalized_coords_np).float()
        
        # Direction encodings as one-hot vectors
        self.direction_encodings = {
            (1, 0): [1, 0, 0, 0, 0, 0],    # right
            (-1, 0): [0, 1, 0, 0, 0, 0],   # left
            (0, 1): [0, 0, 1, 0, 0, 0],    # up-left
            (0, -1): [0, 0, 0, 1, 0, 0],   # down-right
            (1, 1): [0, 0, 0, 0, 1, 0],    # up-right
            (-1, -1): [0, 0, 0, 0, 0, 1]   # down-left
        }
        
        # Build edge index and edge features for the graph
        self.edge_index, self.edge_features = self._build_edge_index_with_features()
    
    def _build_edge_index_with_features(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build edge index tensor with edge features for PyTorch Geometric.
        Edge features encode the direction of the connection.
        Only allows edges from out-of-bounds to valid positions, not vice versa.
        
        Returns:
            Tuple of:
             - edge_index: Tensor of shape [2, num_edges] containing source and target node indices
             - edge_attr: Tensor of shape [num_edges, 6] containing one-hot encoded direction features
        """
        # Initialize empty lists for source and target nodes
        edge_sources = []
        edge_targets = []
        edge_features = []
        
        # For each valid position, add edges to valid neighbors only
        for pos in self.valid_positions:
            pos_idx = self.position_to_index[pos]
            
            # Add edges to all six neighboring positions
            for direction in self.directions:
                neighbor = (pos[0] + direction[0], pos[1] + direction[1])

                # Only add edge if neighbor is valid (no edges to out-of-bounds)
                if neighbor in self.board._hex_to_idx:
                    neighbor_idx = self.position_to_index[neighbor]
                    # Add edge and its direction encoding
                    edge_sources.append(pos_idx)
                    edge_targets.append(neighbor_idx)
                    edge_features.append(self.direction_encodings[direction])
                else:
                    # Add edge FROM out-of-bounds TO this position
                    # Using opposite direction for the edge feature
                    opp_direction = (-direction[0], -direction[1])
                    edge_sources.append(self.out_of_bounds_idx)
                    edge_targets.append(pos_idx)
                    edge_features.append(self.direction_encodings[opp_direction])
        
        # Create and return the edge index tensor and edge features
        edge_index = torch.tensor([edge_sources, edge_targets], dtype=torch.long)
        edge_attr = torch.tensor(edge_features, dtype=torch.float)
        
        return edge_index, edge_attr
    
    def _build_edge_index(self) -> torch.Tensor:
        """
        Legacy method to build edge index tensor without edge features.
        This is kept for backward compatibility.
        
        Returns:
            torch.Tensor of shape [2, num_edges] containing source and target node indices
        """
        # Initialize empty lists for source and target nodes
        edge_sources = []
        edge_targets = []
        
        # For each valid position, add edges to all neighbors
        for pos in self.valid_positions:
            pos_idx = self.position_to_index[pos]
            
            # Add edges to all six neighboring positions using board's adjacency logic
            for direction in self.directions:
                neighbor = (pos[0] + direction[0], pos[1] + direction[1])

                # If neighbor is valid, connect to it; otherwise, connect to out-of-bounds node
                if neighbor in self.board._hex_to_idx:
                    neighbor_idx = self.position_to_index[neighbor]
                else:
                    neighbor_idx = self.out_of_bounds_idx

                # Add edge in both directions for undirected graph
                edge_sources.append(pos_idx)
                edge_targets.append(neighbor_idx)
        
        # Create and return the edge index tensor
        edge_index = torch.tensor([edge_sources, edge_targets], dtype=torch.long)
        return edge_index
    
    def state_to_graph_features(self, state: np.ndarray) -> torch.Tensor:
        """
        Convert Abalone board state to node features for GNN.

        Args:
            state: Numpy array of board state from env.get_state(fast_mode=True)
                  Typically shape [9, 61] where channels include player pieces and board info

        Returns:
            torch.Tensor of shape [num_nodes, num_features] containing node features
        """
        # State channels in standard environment format:
        # 0: Black pieces
        # 1: White pieces
        # 2: Empty spaces
        # 3: Distance to center (normalized)
        # 4: Distance to border (normalized)
        # Additional channels may include valid moves, etc.

        # Node feature vector will contain:
        # [0]: has black marble (1/0)
        # [1]: has white marble (1/0)
        # [2]: is empty (1/0)
        # [3]: is out-of-bounds (1/0)
        # [4]: distance from center (0-1) - from channel 3
        # [5]: distance from border (0-1) - from channel 4
        # [6]: normalized x coordinate (-1 to 1)
        # [7]: normalized y coordinate (-1 to 1)

        # Use JIT-compiled function to build features in numpy
        features_np = _jit_build_node_features(
            state,
            self._state_indices,
            self._normalized_coords_np,
            self.num_nodes,
            self.out_of_bounds_idx
        )

        # Convert to torch tensor (ensure float32 for MPS compatibility)
        return torch.from_numpy(features_np).float()
    
    def batch_state_to_graph(self, states: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Convert a batch of states to a batched graph for efficient processing.

        Args:
            states: Batch of states, shape [batch_size, 9, 61]

        Returns:
            Tuple of (node_features, edge_index, edge_features, batch_indices) for PyTorch Geometric
        """
        batch_size = states.shape[0]

        # Use JIT-compiled batch function to build all features at once
        features_np = _jit_build_batch_features(
            states,
            self._state_indices,
            self._normalized_coords_np,
            self.num_nodes,
            self.out_of_bounds_idx
        )
        node_features = torch.from_numpy(features_np).float()
        
        # Create batched edge_index by offsetting indices for each batch item
        edge_indices = []
        edge_features_list = []
        for i in range(batch_size):
            offset = i * self.num_nodes
            # Clone edge index and add offset
            batch_edge_index = self.edge_index.clone()
            batch_edge_index[0, :] += offset
            batch_edge_index[1, :] += offset
            edge_indices.append(batch_edge_index)
            
            # Add edge features (same for each batch)
            edge_features_list.append(self.edge_features.clone())
        
        batched_edge_index = torch.cat(edge_indices, dim=1)
        batched_edge_features = torch.cat(edge_features_list, dim=0)
        
        # Create batch assignment tensor (indicating which nodes belong to which batch item)
        batch = torch.zeros(node_features.shape[0], dtype=torch.long)
        for i in range(batch_size):
            batch[i * self.num_nodes:(i + 1) * self.num_nodes] = i
        
        return node_features, batched_edge_index, batched_edge_features, batch 

class GINConvWithEdgeFeatures(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, output_dim: int, aggregation: str = 'sum'):
        super().__init__()
        self.aggregation = aggregation
        self.eps = nn.Parameter(torch.zeros(1))
        
        # Enhanced message MLP with wider hidden layer
        message_hidden_dim = 4 * node_dim  # Expand to 4x for higher expressivity
        self.message_mlp = nn.Sequential(
            nn.Linear(node_dim + edge_dim, message_hidden_dim),
            nn.ReLU(),
            nn.Linear(message_hidden_dim, node_dim),
            nn.ReLU()
        )
        
        # Enhanced node transformation MLP with wider hidden layer
        node_hidden_dim = 2 * output_dim
        self.node_mlp = nn.Sequential(
            nn.Linear(node_dim, node_hidden_dim),
            nn.ReLU(),
            nn.Linear(node_hidden_dim, output_dim)
        )
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        # Get source and target indices
        source, target = edge_index
        
        # Directly concatenate node features with edge features
        # without pre-processing edge features
        messages = torch.cat([x[source], edge_attr], dim=1)
        
        # Process concatenated features with MLP to get final messages
        messages = self.message_mlp(messages)
        
        # Aggregate messages
        aggr_messages = torch.zeros_like(x)
        
        if self.aggregation == 'sum':
            aggr_messages.index_add_(0, target, messages)
        elif self.aggregation == 'mean':
            # Count number of neighbors for each node
            counts = torch.zeros(x.size(0), 1, device=x.device)
            counts.index_add_(0, target, torch.ones(source.size(0), 1, device=x.device))
            # Sum messages
            aggr_messages.index_add_(0, target, messages)
            # Divide by counts (avoid division by zero)
            counts = torch.clamp(counts, min=1.0)
            aggr_messages = aggr_messages / counts
        elif self.aggregation == 'max':
            # Use scatter_reduce for max aggregation
            for i in range(messages.size(1)):
                # Initialize with -inf
                init = torch.full_like(aggr_messages[:, i], -float('inf'))
                # Use scatter_reduce with max reduction
                aggr_messages[:, i] = torch.scatter_reduce(
                    input=init,
                    dim=0,
                    index=target,
                    src=messages[:, i],
                    reduce='amax'  # Use 'amax' for maximum reduction
                )
            # Replace -inf with zeros (where no messages were received)
            aggr_messages[torch.isinf(aggr_messages)] = 0
        
        # GIN update rule: (1 + eps) * x + messages
        h = (1 + self.eps) * x + aggr_messages
        
        # Transform with node MLP
        h = self.node_mlp(h)
        
        return h 