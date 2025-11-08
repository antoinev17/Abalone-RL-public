from environment.board import AbaloneBoard
import random
import numpy as np
from typing import List, Tuple, Dict
from environment import AbaloneBoard
from environment import AbaloneEnv
from agents.heuristic_agent import HeuristicAgent

class AggressiveHeuristicAgent(HeuristicAgent):
    """A more aggressive version of the heuristic agent focused on pushing marbles off the board."""
    
    def __init__(self, player: int, max_check_moves: int = 100, aggression: float = 2.0):
        """Initialize the agent.
        
        Args:
            player: The player number (1 for black, 2 for white)
            max_check_moves: Maximum number of moves to check
            aggression: How aggressive the agent should be (higher = more aggressive)
        """
        super().__init__(player, max_check_moves)
        self.aggression = aggression
        
    def _evaluate_position(self, board_state) -> float:
        """Evaluate the current board position with a focus on aggression."""
        state = board_state
        
        # 1. Material advantage (marble count difference) - most important
        my_marbles = np.sum(state[self.player])
        opponent_marbles = np.sum(state[self.opponent])
        material_score = 25.0 * (my_marbles - opponent_marbles)
        
        # Get positions of marbles (only calculate once)
        my_positions = np.where(state[self.player] == 1)[0].tolist()
        opponent_positions = np.where(state[self.opponent] == 1)[0].tolist()
        
        # 2. Position control - we want to move toward edges to push off opponent marbles
        # Modify position weights to prefer edges rather than center
        edge_position_score = self._calculate_edge_control(my_positions, opponent_positions)
        
        # 3. Group cohesion - keep marbles together but less important
        cohesion_score = 1.0 * self._calculate_cohesion_fast(my_positions)
        
        # 4. Pushing potential - heavily weighted
        pushing_score = 10.0 * self.aggression * self._calculate_pushing_potential_fast(board_state, my_positions, opponent_positions)
        
        # 5. Marble line formation - reward forming lines (which can push more effectively)
        line_score = 5.0 * self._calculate_line_formations(my_positions)
        
        return material_score + edge_position_score + cohesion_score + pushing_score + line_score
    
    def _calculate_edge_control(self, my_positions: List[int], opponent_positions: List[int]) -> float:
        """Calculate control of edge positions to enable pushing opponent marbles off."""
        # Identify edge positions on the board
        edge_coords = []
        for x in range(-4, 5):
            for y in range(-4, 5):
                # Check if position is on the edge of the board
                if (abs(x) == 4 or abs(y) == 4) and self.env.board.is_valid_position((x, y)):
                    edge_coords.append((x, y))
        
        edge_indices = [self._coord_to_index(pos) for pos in edge_coords]
        
        # Count my pieces near edges
        my_edge_count = sum(1 for pos in my_positions if pos in edge_indices)
        
        # Count opponent pieces near edges (this is dangerous for them)
        opp_edge_count = sum(1 for pos in opponent_positions if pos in edge_indices)
        
        # We want to have our marbles near edges but not too many (to avoid being pushed off)
        # And we want opponent marbles near edges (to push them off)
        return 2.0 * opp_edge_count - 1.0 * my_edge_count
    
    def _calculate_line_formations(self, positions: List[int]) -> float:
        """Calculate how well marbles are arranged in lines (good for pushing)."""
        if len(positions) < 2:
            return 0.0
        
        # Get coordinates of all positions
        coords = [self._index_to_coord(pos) for pos in positions]
        
        # Count marbles in lines in each of the 6 directions
        directions = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)]
        
        max_line_length = 0
        total_lines = 0
        
        # For each direction, check for lines
        for dx, dy in directions:
            # Group marbles by lines in this direction
            # Use perpendicular coordinate as the line identifier
            if dx == 0:  # Vertical line
                perp_coord = lambda x, y: x
            elif dy == 0:  # Horizontal line
                perp_coord = lambda x, y: y
            else:  # Diagonal
                perp_coord = lambda x, y: x - y if dx == dy else x + y
            
            # Group positions by their line
            lines = {}
            for x, y in coords:
                line_id = perp_coord(x, y)
                if line_id not in lines:
                    lines[line_id] = []
                lines[line_id].append((x, y))
            
            # Count lines with 2 or more marbles
            for line in lines.values():
                if len(line) >= 2:
                    total_lines += 1
                    max_line_length = max(max_line_length, len(line))
        
        # Score is based on longest line and total number of lines
        return max_line_length + 0.5 * total_lines
    
    def _calculate_pushing_potential_fast(self, board_state: AbaloneBoard,
                                        my_positions: List[int],
                                        opponent_positions: List[int]) -> float:
        """Enhanced pushing potential calculation that heavily weights edge-pushing."""
        if not opponent_positions:
            return 0.0
        
        pushing_score = 0.0
        my_pos_set = set(my_positions)
        opp_pos_set = set(opponent_positions)
        
        # Identify edge positions
        edge_indices = []
        for x in range(-4, 5):
            for y in range(-4, 5):
                if (abs(x) == 4 or abs(y) == 4) and self.env.board.is_valid_position((x, y)):
                    edge_indices.append(self._coord_to_index((x, y)))
        
        # Only check positions near opponent marbles
        for opp_pos in opponent_positions:
            x, y = self._index_to_coord(opp_pos)
            
            # Check the six Abalone directions
            for dx, dy in [(1,0), (-1,0), (0,1), (0,-1), (1,1), (-1,-1)]:
                # Look backwards to see if we can push
                if self.env.board.is_valid_position((x - dx, y - dy)):
                    push_from = self._coord_to_index((x - dx, y - dy))
                    
                    # Look forwards to see where we're pushing to
                    if self.env.board.is_valid_position((x + dx, y + dy)):
                        push_to = self._coord_to_index((x + dx, y + dy))
                        can_push = push_from in my_pos_set and push_to not in opp_pos_set
                    else:
                        # Pushing off the board is even better!
                        can_push = push_from in my_pos_set
                        if can_push:
                            pushing_score += 10.0  # Much higher reward for pushing off board
                            continue
                    
                    if can_push:
                        # Basic push potential
                        pushing_score += 1.0
                        
                        # Extra reward if pushing toward an edge
                        if push_to in edge_indices:
                            pushing_score += 2.0
        
        return pushing_score 