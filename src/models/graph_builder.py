import torch
import numpy as np
from typing import Tuple, Dict, List, Set
from environment.board import AbaloneBoard
import torch.nn as nn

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
        
        # Pre-compute valid positions
        # Generate all possible positions and filter using is_valid_position
        self.valid_positions = []
        for x in range(-4, 5):
            for y in range(-4, 5):
                pos = (x, y)
                if self.board.is_valid_position(pos):
                    self.valid_positions.append(pos)
        
        self.position_to_index = {pos: idx for idx, pos in enumerate(self.valid_positions)}
        
        # Add special node for out-of-bounds
        self.out_of_bounds_idx = len(self.valid_positions)
        self.num_nodes = self.out_of_bounds_idx + 1
        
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
                if self.board.is_valid_position(neighbor):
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
                if self.board.is_valid_position(neighbor):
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
        
        # Initialize feature tensor for all nodes (including out-of-bounds)
        features = torch.zeros((self.num_nodes, 8), dtype=torch.float)
        
        # Set out-of-bounds node features
        features[self.out_of_bounds_idx, 3] = 1.0
        features[self.out_of_bounds_idx, 4] = 0.0  # It does not make sense to provide this information for the out-of-bounds node
        features[self.out_of_bounds_idx, 5] = 0.0  # It does not make sense to provide this information for the out-of-bounds node
        
        # Process all valid positions
        for pos_idx, (x, y) in enumerate(self.valid_positions):
            # Get the index in the state tensor
            index = self.board._coord_to_index((x, y))
            
            # Convert numpy values to Python floats before assigning to PyTorch tensor
            features[pos_idx, 0] = float(state[0, index])  # Black marble
            features[pos_idx, 1] = float(state[1, index])  # White marble
            features[pos_idx, 2] = float(state[2, index])  # Empty space
            
            # Use the distance values directly from the state
            features[pos_idx, 4] = float(state[3, index])  # Distance from center
            features[pos_idx, 5] = float(state[4, index])  # Distance from border
            
            # We still compute normalized coordinates as they're not in the state
            features[pos_idx, 6] = x / 4.0  # x ranges from -4 to 4
            features[pos_idx, 7] = y / 4.0  # y ranges from -4 to 4
        
        return features
    
    def batch_state_to_graph(self, states: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Convert a batch of states to a batched graph for efficient processing.
        
        Args:
            states: Batch of states, shape [batch_size, 9, 61]
            
        Returns:
            Tuple of (node_features, edge_index, edge_features, batch_indices) for PyTorch Geometric
        """
        batch_size = states.shape[0]
        
        # Process each state and collect features
        all_features = []
        for i in range(batch_size):
            features = self.state_to_graph_features(states[i])
            all_features.append(features)
        
        # Stack features into a single tensor
        node_features = torch.cat(all_features, dim=0)
        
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