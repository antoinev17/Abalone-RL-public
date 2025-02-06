import random
import numpy as np
from typing import List, Tuple, Dict
from environment import AbaloneBoard
from environment import AbaloneEnv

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
        # Create an environment instance for move conversion
        config = type('Config', (), {'environment': type('Env', (), {'board_size': 9})})()
        self.env = AbaloneEnv(config)
        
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
        """Select the best move based on heuristic evaluation."""
        # Get valid moves first
        valid_moves = board.get_valid_moves(self.player)
        if not valid_moves:
            return -1
            
        # Try up to 20 random valid moves instead of all possible moves
        best_action = None
        best_score = float('-inf')
        moves_to_try = min(20, len(valid_moves))
        
        # Sample from valid_moves and keep both player moves and complete moves
        move_pairs = random.sample(list(valid_moves.items()), moves_to_try)
        
        # Create a board copy once
        board_copy = board.board.copy()
        
        for player_move, complete_move in move_pairs:
            # First verify that encoding and decoding preserves the move
            encoded_action = self._encode_move(player_move)
            decoded_move = self.env._action_to_move(encoded_action)
            
            # Skip this move if encoding/decoding doesn't preserve it
            if not decoded_move or set(map(tuple, decoded_move)) != set(map(tuple, list(player_move))):
                continue
                
            # Apply the complete move to see the full effect including pushed marbles
            for from_pos, to_pos in complete_move:
                if to_pos is None:  # Marble pushed off the board
                    board.board[from_pos] = 0
                else:
                    board.board[to_pos] = board.board[from_pos]
                    board.board[from_pos] = 0
            
            # Evaluate the resulting position
            score = self._evaluate_position(board)
            
            # Restore the board
            board.board = board_copy.copy()
            
            # Update best move if this is better
            if score > best_score:
                best_score = score
                best_action = encoded_action
        
        if best_action is None:
            # If no valid moves were found after encoding/decoding, try random valid move
            return self._get_random_valid_action(board)
        return best_action
    
    def _evaluate_position(self, board: AbaloneBoard) -> float:
        """Evaluate the current board position."""
        state = board.get_state()
        
        # 1. Material advantage (marble count difference) - most important
        my_marbles = np.sum(state[self.player])
        opponent_marbles = np.sum(state[self.opponent])
        score = 15.0 * (my_marbles - opponent_marbles)
        
        # Get positions of marbles (only calculate once)
        my_positions = np.where(state[self.player] == 1)[0].tolist()
        opponent_positions = np.where(state[self.opponent] == 1)[0].tolist()
        
        # 2. Position control - control center
        my_position_score = sum(self.position_weights[pos] for pos in my_positions)
        opp_position_score = sum(self.position_weights[pos] for pos in opponent_positions)
        score += 3.0 * (my_position_score - opp_position_score)
        
        # 3. Group cohesion - keep marbles together
        score += 3.0 * self._calculate_cohesion_fast(my_positions)
        
        # 4. Pushing potential - reward positions that can push opponent marbles
        pushing_score = self._calculate_pushing_potential_fast(board, my_positions, opponent_positions)
        score += 2.0 * pushing_score
        
        # 5. Extra reward for moves that push marbles off the board
        if opponent_marbles < 14:  # Some marbles were pushed off
            score += 20.0 * (14 - opponent_marbles)
        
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
            second_dir = (second_from[0] - first_from[0], second_from[1] - first_from[1])
            if second_dir != (-dx, -dy):  # Not inline
                # Determine which perpendicular direction we're using
                if direction_idx in [0, 1]:  # moving right/left
                    perp1, perp2 = (0, 1), (1, 1)  # up-left, up-right
                elif direction_idx in [2, 3]:  # moving up-left/down-right
                    perp1, perp2 = (1, 0), (1, 1)  # right, up-right
                else:  # moving up-right/down-left
                    perp1, perp2 = (1, 0), (0, 1)  # right, up-left
                
                # Set move_type based on which perpendicular direction matches
                if second_dir == perp1:
                    move_type = 1
                elif second_dir == perp2:
                    move_type = 2
        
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
            
        # Try moves until we find one that survives encoding/decoding
        max_attempts = 50
        for _ in range(max_attempts):
            player_move = random.choice(list(valid_moves.keys()))
            encoded_action = self._encode_move(player_move)
            decoded_move = self.env._action_to_move(encoded_action)
            
            # Verify the move is preserved through encoding/decoding
            if decoded_move and set(map(tuple, decoded_move)) == set(map(tuple, list(player_move))):
                return encoded_action
                
        return -1  # If no valid moves found after max attempts
        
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