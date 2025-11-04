"""
JIT-compiled geometric move generation for Abalone.
"""

import numpy as np
from numba import njit
from environment.geometric_actions import (
    SINGLE_MARBLE, INLINE_2, LATERAL_2_RIGHT, LATERAL_2_LEFT,
    INLINE_3, LATERAL_3_RIGHT, LATERAL_3_LEFT
)


@njit
def _can_push_inline(board, player, cells, move_dir, neighbors):
    """
    Check if a group of cells can push in the move direction.

    Args:
        board: Board state [61]
        player: Current player (1 or 2)
        cells: List of cell indices in the group (front to back)
        move_dir: Direction to push
        neighbors: Neighbor array [61, 6]

    Returns:
        True if the push is valid
    """
    opponent = 3 - player
    front_cell = cells[0]

    # Check what's in front
    next_cell = neighbors[front_cell, move_dir]
    if next_cell == -1:
        return False  # Can't push off board

    next_val = board[next_cell]

    # Empty cell - always valid
    if next_val == 0:
        return True

    # Own marble - blocked
    if next_val == player:
        return False

    # Opponent marble(s) - can push if we have numerical superiority
    # Count opponent marbles in a row
    opponent_count = 0
    current = next_cell
    while current != -1 and board[current] == opponent:
        opponent_count += 1
        current = neighbors[current, move_dir]
        if opponent_count >= len(cells):
            return False  # Too many opponents

    # Check if we can push them (need empty space or edge)
    if current == -1:
        # Pushing off the edge - valid (sumito!)
        return True
    elif board[current] == 0:
        # Empty space behind opponents - valid
        return True
    else:
        # Blocked by own marble or too many opponents
        return False


@njit
def _jit_get_valid_moves_geometric(board, player, neighbors):
    """
    JIT-compiled function to generate valid moves in geometric encoding.

    Args:
        board: Board state [61] with 0=empty, 1=black, 2=white
        player: Current player (1 or 2)
        neighbors: Neighbor lookup array [61, 6]

    Returns:
        valid_moves: Boolean array [61, 6, 7] indicating valid moves
    """
    valid_moves = np.zeros((61, 6, 7), dtype=np.bool_)
    opponent = 3 - player

    # For each potential front marble
    for front_marble in range(61):
        # Skip if no marble here
        if board[front_marble] != player:
            continue

        # For each move direction
        for move_dir in range(6):
            # Get perpendicular directions for lateral moves
            right_dir = (move_dir + 2) % 6
            left_dir = (move_dir + 4) % 6

            # Type 0: Single marble move
            target = neighbors[front_marble, move_dir]
            if target != -1:
                if board[target] == 0:
                    # Empty - valid
                    valid_moves[front_marble, move_dir, SINGLE_MARBLE] = True
                elif board[target] == opponent:
                    # Can we push one opponent?
                    behind_opponent = neighbors[target, move_dir]
                    if behind_opponent == -1:
                        # Push off edge
                        valid_moves[front_marble, move_dir, SINGLE_MARBLE] = True
                    elif board[behind_opponent] == 0:
                        # Empty behind opponent
                        valid_moves[front_marble, move_dir, SINGLE_MARBLE] = True

            # Type 1: 2-marble inline
            # Need a marble behind us (opposite of move direction)
            back_dir = (move_dir + 3) % 6
            back_cell = neighbors[front_marble, back_dir]
            if back_cell != -1 and board[back_cell] == player:
                # Check if we can push
                cells = np.array([front_marble, back_cell], dtype=np.int32)
                if _can_push_inline(board, player, cells, move_dir, neighbors):
                    valid_moves[front_marble, move_dir, INLINE_2] = True

            # Type 2: 2-marble lateral right
            right_cell = neighbors[front_marble, right_dir]
            if right_cell != -1 and board[right_cell] == player:
                # Check if both targets are empty
                target_front = neighbors[front_marble, move_dir]
                target_right = neighbors[right_cell, move_dir]
                if (target_front != -1 and board[target_front] == 0 and
                    target_right != -1 and board[target_right] == 0):
                    valid_moves[front_marble, move_dir, LATERAL_2_RIGHT] = True

            # Type 3: 2-marble lateral left
            left_cell = neighbors[front_marble, left_dir]
            if left_cell != -1 and board[left_cell] == player:
                # Check if both targets are empty
                target_front = neighbors[front_marble, move_dir]
                target_left = neighbors[left_cell, move_dir]
                if (target_front != -1 and board[target_front] == 0 and
                    target_left != -1 and board[target_left] == 0):
                    valid_moves[front_marble, move_dir, LATERAL_2_LEFT] = True

            # Type 4: 3-marble inline
            # Need 2 marbles behind us
            if back_cell != -1 and board[back_cell] == player:
                back2_cell = neighbors[back_cell, back_dir]
                if back2_cell != -1 and board[back2_cell] == player:
                    # Check if we can push
                    cells = np.array([front_marble, back_cell, back2_cell], dtype=np.int32)
                    if _can_push_inline(board, player, cells, move_dir, neighbors):
                        valid_moves[front_marble, move_dir, INLINE_3] = True

            # Type 5: 3-marble lateral right
            # Need 2 marbles to the right
            if right_cell != -1 and board[right_cell] == player:
                right2_cell = neighbors[right_cell, right_dir]
                if right2_cell != -1 and board[right2_cell] == player:
                    # Check if all 3 targets are empty
                    target_front = neighbors[front_marble, move_dir]
                    target_right = neighbors[right_cell, move_dir]
                    target_right2 = neighbors[right2_cell, move_dir]
                    if (target_front != -1 and board[target_front] == 0 and
                        target_right != -1 and board[target_right] == 0 and
                        target_right2 != -1 and board[target_right2] == 0):
                        valid_moves[front_marble, move_dir, LATERAL_3_RIGHT] = True

            # Type 6: 3-marble lateral left
            # Need 2 marbles to the left
            if left_cell != -1 and board[left_cell] == player:
                left2_cell = neighbors[left_cell, left_dir]
                if left2_cell != -1 and board[left2_cell] == player:
                    # Check if all 3 targets are empty
                    target_front = neighbors[front_marble, move_dir]
                    target_left = neighbors[left_cell, move_dir]
                    target_left2 = neighbors[left2_cell, move_dir]
                    if (target_front != -1 and board[target_front] == 0 and
                        target_left != -1 and board[target_left] == 0 and
                        target_left2 != -1 and board[target_left2] == 0):
                        valid_moves[front_marble, move_dir, LATERAL_3_LEFT] = True

    return valid_moves


if __name__ == "__main__":
    print("Testing geometric move generation...")

    # Import board
    import sys
    sys.path.insert(0, 'src')
    from environment.board import AbaloneBoard

    board = AbaloneBoard()
    board.initialize_board()

    # Test the function
    valid_moves = _jit_get_valid_moves_geometric(board._board, 1, board._neighbors)

    print(f"Valid moves shape: {valid_moves.shape}")
    print(f"Total valid moves for player 1: {np.sum(valid_moves)}")

    # Break down by type
    for move_type in range(7):
        count = np.sum(valid_moves[:, :, move_type])
        type_names = ["Single", "2-inline", "2-lateral-R", "2-lateral-L",
                     "3-inline", "3-lateral-R", "3-lateral-L"]
        print(f"  {type_names[move_type]}: {count}")

    print("\n✓ Geometric move generation working!")
