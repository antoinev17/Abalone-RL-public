"""
Conversion utilities between old action encoding and new geometric encoding.

This module provides backward compatibility during migration.
"""

import numpy as np
from .geometric_actions import (
    encode_geometric_action, decode_geometric_action,
    SINGLE_MARBLE, INLINE_2, LATERAL_2_RIGHT, LATERAL_2_LEFT,
    INLINE_3, LATERAL_3_RIGHT, LATERAL_3_LEFT
)


def old_to_geometric_action(cell_idx: int, group_dir_idx: int, group_size_idx: int,
                           move_dir: int, board, neighbors) -> tuple:
    """
    Convert old action encoding to geometric encoding.

    Args:
        cell_idx: Starting cell (0-60)
        group_dir_idx: Group direction (0-2)
        group_size_idx: Group size (0=1, 1=2, 2=3)
        move_dir: Move direction (0-5)
        board: Board array [61]
        neighbors: Neighbor array [61, 6]

    Returns:
        (front_marble, move_direction, move_type) or None if invalid
    """
    # Get group direction
    group_directions = [0, 2, 4]  # right, top-left, bottom-left
    group_dir = group_directions[group_dir_idx] if group_size_idx > 0 else 0

    # Single marble
    if group_size_idx == 0:
        return (cell_idx, move_dir, SINGLE_MARBLE)

    # Multi-marble moves
    # Determine if inline or lateral
    opposite_group_dir = (group_dir + 3) % 6
    is_inline = (move_dir == group_dir or move_dir == opposite_group_dir)

    # Build group cells
    group_cells = [cell_idx]
    current = cell_idx
    for _ in range(group_size_idx):
        next_cell = neighbors[current, group_dir]
        if next_cell == -1:
            return None
        group_cells.append(next_cell)
        current = next_cell

    # Determine front marble
    if is_inline:
        # Front is the marble in the direction of movement
        if move_dir == group_dir:
            front_marble = group_cells[-1]
        else:  # move_dir == opposite_group_dir
            front_marble = group_cells[0]

        # Determine move type
        if group_size_idx == 1:  # 2 marbles
            move_type = INLINE_2
        else:  # 3 marbles
            move_type = INLINE_3

    else:  # Lateral move
        # For lateral, front marble is arbitrary (we use first)
        front_marble = cell_idx

        # Determine left vs right
        right_dir = (move_dir + 2) % 6
        left_dir = (move_dir + 4) % 6

        # Check if perpendicular neighbor is to the right or left
        perp_neighbor = group_cells[1]
        is_right = (neighbors[cell_idx, right_dir] == perp_neighbor)

        if group_size_idx == 1:  # 2 marbles
            move_type = LATERAL_2_RIGHT if is_right else LATERAL_2_LEFT
        else:  # 3 marbles
            move_type = LATERAL_3_RIGHT if is_right else LATERAL_3_LEFT

    return (front_marble, move_dir, move_type)


def geometric_to_old_action(front_marble: int, move_direction: int, move_type: int,
                            board, neighbors) -> tuple:
    """
    Convert geometric encoding to old action encoding.

    Args:
        front_marble: Front marble (0-60)
        move_direction: Move direction (0-5)
        move_type: Move type (0-6)
        board: Board array [61]
        neighbors: Neighbor array [61, 6]

    Returns:
        (cell_idx, group_dir_idx, group_size_idx, move_dir) or None if not representable
    """
    group_directions = [0, 2, 4]  # right, top-left, bottom-left

    # Single marble
    if move_type == SINGLE_MARBLE:
        return (front_marble, 0, 0, move_direction)

    # Inline moves
    if move_type == INLINE_2:
        # Find the back marble
        back_dir = (move_direction + 3) % 6  # Opposite direction
        back_marble = neighbors[front_marble, back_dir]
        if back_marble == -1:
            return None

        # Determine which is the reference cell (based on group_directions)
        for gd_idx, gd in enumerate(group_directions):
            if neighbors[back_marble, gd] == front_marble:
                return (back_marble, gd_idx, 1, move_direction)
            elif neighbors[front_marble, (gd + 3) % 6] == back_marble:
                return (front_marble, gd_idx, 1, move_direction)

    elif move_type == INLINE_3:
        # Find back marbles
        back_dir = (move_direction + 3) % 6
        mid_marble = neighbors[front_marble, back_dir]
        if mid_marble == -1:
            return None
        back_marble = neighbors[mid_marble, back_dir]
        if back_marble == -1:
            return None

        # Determine reference
        for gd_idx, gd in enumerate(group_directions):
            if neighbors[back_marble, gd] == mid_marble and neighbors[mid_marble, gd] == front_marble:
                return (back_marble, gd_idx, 2, move_direction)

    # Lateral moves - more complex, may not have unique representation
    # For now, return None (lateral moves are harder to reverse-map)
    return None


def convert_old_valid_moves_to_geometric(old_valid_moves, board, neighbors):
    """
    Convert old-style valid moves array to geometric encoding.

    Args:
        old_valid_moves: Array [61, 3, 3, 6]
        board: Board array [61]
        neighbors: Neighbor array [61, 6]

    Returns:
        geometric_valid_moves: Array [61, 6, 7]
    """
    geometric_moves = np.zeros((61, 6, 7), dtype=bool)

    for cell_idx in range(61):
        for group_dir_idx in range(3):
            for group_size_idx in range(3):
                for move_dir in range(6):
                    if old_valid_moves[cell_idx, group_dir_idx, group_size_idx, move_dir]:
                        result = old_to_geometric_action(
                            cell_idx, group_dir_idx, group_size_idx, move_dir,
                            board, neighbors
                        )
                        if result:
                            front, direction, mtype = result
                            geometric_moves[front, direction, mtype] = True

    return geometric_moves


if __name__ == "__main__":
    print("Testing action conversion...")

    import sys
    sys.path.insert(0, 'src')
    from .board import AbaloneBoard

    board = AbaloneBoard()
    board.initialize_board()

    # Test single marble conversion
    old_action = (30, 0, 0, 0)  # cell 30, single marble, move right
    geo = old_to_geometric_action(*old_action, board._board, board._neighbors)
    print(f"Old {old_action} → Geometric {geo}")

    if geo:
        back = geometric_to_old_action(*geo, board._board, board._neighbors)
        print(f"Geometric {geo} → Old {back}")

    print("\n✓ Action conversion module ready")
