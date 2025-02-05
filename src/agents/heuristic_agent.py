import random
import numpy as np
from typing import List, Tuple, Dict
from environment.board import AbaloneBoard

class HeuristicAgent:
    """A smarter agent that uses heuristics to evaluate moves."""
    
    def __init__(self, player: int):
        """Initialize the agent.
        
        Args:
            player: The player number (1 for black, 2 for white)
        """
        self.player = player
        self.opponent = 3 - player
        
        # Position weights for board evaluation (center positions are worth more)
        self.position_weights = self._initialize_position_weights()
        
    def _initialize_position_weights(self) -> np.ndarray:
        """Initialize weights for each position on the board.
        Center positions are worth more than edge positions.
        """
        weights = np.zeros(61)
        for i in range(61):
            x, y = self._index_to_coord(i)
            # Calculate distance from center (0,0)
            distance = max(abs(x), abs(y))
            # Assign weight based on distance (4 is max distance)
            weights[i] = 1.0 - (distance / 4.0)
        return weights
        
    def select_action(self, board: AbaloneBoard) -> int:
        """Select the best move based on heuristic evaluation.
        
        Args:
            board: The current game board
            
        Returns:
            An integer representing the best action index
        """
        # Get valid moves first
        valid_moves = board.get_valid_moves(self.player)
        if not valid_moves:
            return -1
            
        # Try up to 20 random valid moves instead of all possible moves
        best_action = None
        best_score = float('-inf')
        moves_to_try = min(20, len(valid_moves))
        sampled_moves = random.sample(list(valid_moves.keys()), moves_to_try)
        
        # Create a board copy once
        board_copy = board.board.copy()
        
        for move in sampled_moves:
            # Apply the move
            board.make_move(list(move), self.player)
            
            # Evaluate the resulting position
            score = self._evaluate_position(board)
            
            # Restore the board
            board.board = board_copy.copy()
            
            # Update best move if this is better
            if score > best_score:
                best_score = score
                best_action = self._encode_move(move)
        
        return best_action if best_action is not None else self._get_random_valid_action(board)
    
    def _evaluate_position(self, board: AbaloneBoard) -> float:
        """Evaluate the current board position."""
        state = board.get_state()
        
        # 1. Material advantage (marble count difference)
        my_marbles = np.sum(state[self.player])
        opponent_marbles = np.sum(state[self.opponent])
        score = 15.0 * (my_marbles - opponent_marbles)
        
        # Get positions of marbles (only calculate once)
        my_positions = np.where(state[self.player] == 1)[0].tolist()
        opponent_positions = np.where(state[self.opponent] == 1)[0].tolist()
        
        # 2. Position control
        my_position_score = sum(self.position_weights[pos] for pos in my_positions)
        opp_position_score = sum(self.position_weights[pos] for pos in opponent_positions)
        score += 3.0 * (my_position_score - opp_position_score)
        
        # 3. Group cohesion (simplified)
        score += 3.0 * self._calculate_cohesion_fast(my_positions)
        
        # 4. Pushing potential (simplified)
        score += 2.0 * self._calculate_pushing_potential_fast(board, my_positions, opponent_positions)
        
        return score
    
    def _calculate_cohesion_fast(self, positions: List[int]) -> float:
        """Faster cohesion calculation focusing on immediate neighbors."""
        if not positions:
            return 0.0
            
        # Convert positions to set for O(1) lookup
        pos_set = set(positions)
        cohesion = 0.0
        
        # Only check immediate neighbors
        for pos in positions:
            x, y = self._index_to_coord(pos)
            # Check the six adjacent positions
            for dx, dy in [(1,0), (-1,0), (0,1), (0,-1), (1,1), (-1,-1)]:
                neighbor_pos = self._coord_to_index((x + dx, y + dy))
                if neighbor_pos in pos_set:
                    cohesion += 1.0
                    
        return cohesion / 2.0  # Divide by 2 as each connection is counted twice
    
    def _calculate_pushing_potential_fast(self, board: AbaloneBoard,
                                        my_positions: List[int],
                                        opponent_positions: List[int]) -> float:
        """Simplified pushing potential calculation."""
        if not opponent_positions:
            return 0.0
            
        pushing_score = 0.0
        my_pos_set = set(my_positions)
        opp_pos_set = set(opponent_positions)
        
        # Only check positions near opponent marbles
        for opp_pos in opponent_positions:
            x, y = self._index_to_coord(opp_pos)
            
            # Check each direction
            for dx, dy in [(1,0), (-1,0), (0,1), (0,-1), (1,1), (-1,-1)]:
                push_from = self._coord_to_index((x - dx, y - dy))
                push_to = self._coord_to_index((x + dx, y + dy))
                
                if push_from in my_pos_set:
                    if push_to not in opp_pos_set:
                        pushing_score += 1.0
                        
        return pushing_score
    
    def _encode_move(self, move: Tuple) -> int:
        """Convert a move to an action index."""
        # Get the first position and direction from the move
        from_pos, to_pos = move[0]
        dx = to_pos[0] - from_pos[0]
        dy = to_pos[1] - from_pos[1]
        
        # Determine direction index
        directions = [(1,0), (-1,0), (0,1), (0,-1), (1,1), (-1,-1)]
        direction_idx = directions.index((dx, dy))
        
        # Determine group size
        group_size = len(move)
        
        # Determine move type (0 for inline, 1 or 2 for broadside)
        move_type = 0
        if group_size > 1:
            # Check if it's a broadside move
            first_from, _ = move[0]
            second_from, _ = move[1]
            if (second_from[0] - first_from[0], second_from[1] - first_from[1]) != (-dx, -dy):
                move_type = 1  # or 2, but it doesn't matter much for our purposes
        
        # Convert first position to index
        pos_index = self._coord_to_index(from_pos)
        
        # Encode the action
        action = pos_index
        action = action * 3 + (group_size - 1)
        action = action * 6 + direction_idx
        action = action * 3 + move_type
        
        return action
    
    def _get_random_valid_action(self, board: AbaloneBoard) -> int:
        """Get a random valid action."""
        valid_moves = board.get_valid_moves(self.player)
        if not valid_moves:
            return -1
        move = random.choice(list(valid_moves.keys()))
        return self._encode_move(move)
        
    def _action_to_move(self, action: int, board: AbaloneBoard) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
        """Convert action index to actual move coordinates."""
        directions = [
            (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)
        ]
        
        move_type = action % 3
        action = action // 3
        direction_idx = action % 6
        action = action // 6
        group_size = (action % 3) + 1
        action = action // 3
        hex_position = action % 61
        start_pos = self._index_to_coord(hex_position)
        
        direction = directions[direction_idx]
        marble_positions = []
        
        if group_size == 1:
            if move_type != 0:
                return []
            marble_positions = [start_pos]
        else:
            if move_type == 0:
                for i in range(group_size):
                    pos = (
                        start_pos[0] - i * direction[0],
                        start_pos[1] - i * direction[1]
                    )
                    marble_positions.append(pos)
            else:
                if direction_idx in [0, 1]:
                    perp1 = (0, 1)
                    perp2 = (1, 1)
                elif direction_idx in [2, 3]:
                    perp1 = (1, 0)
                    perp2 = (1, 1)
                else:
                    perp1 = (1, 0)
                    perp2 = (0, 1)
                
                perp_dir = perp1 if move_type == 1 else perp2
                
                for i in range(group_size):
                    pos = (
                        start_pos[0] + i * perp_dir[0],
                        start_pos[1] + i * perp_dir[1]
                    )
                    marble_positions.append(pos)
        
        move = []
        for pos in marble_positions:
            to_pos = (
                pos[0] + direction[0],
                pos[1] + direction[1]
            )
            move.append((pos, to_pos))
        
        return move
        
    def _index_to_coord(self, index: int) -> Tuple[int, int]:
        """Convert 1D index (0-60) to board coordinates."""
        row = 0
        row_start = 0
        while index >= row_start + (5 + row if row <= 4 else 13 - row):
            row_start += 5 + row if row <= 4 else 13 - row
            row += 1
            
        y = 4 - row
        
        if row <= 4:
            x = (index - row_start) + (-row)
        else:
            x = (index - row_start) + (-4)
            
        return (x, y)
        
    def _coord_to_index(self, pos: Tuple[int, int]) -> int:
        """Convert board coordinates to 1D index (0-60)."""
        x, y = pos
        row = 4 - y
        
        row_start = sum(5 + i if i <= 4 else 13 - i for i in range(row))
        
        if row <= 4:
            x_offset = x - (-row)
        else:
            x_offset = x - (-4)
            
        return row_start + x_offset 