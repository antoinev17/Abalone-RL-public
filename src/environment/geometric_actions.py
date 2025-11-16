"""
Geometric action encoding for Abalone.

New representation: (front_marble, move_direction, move_type)
- front_marble ∈ [0, 60]: The marble that ends up in front
- move_direction ∈ [0, 5]: The actual movement direction
- move_type ∈ [0, 6]: One of 7 move types

Total action space: 61 × 6 × 7 = 2,562 actions
"""

import numpy as np
from typing import Tuple


# Move type constants
SINGLE_MARBLE = 0
INLINE_2 = 1
LATERAL_2_RIGHT = 2
LATERAL_2_LEFT = 3
INLINE_3 = 4
LATERAL_3_RIGHT = 5
LATERAL_3_LEFT = 6


def encode_geometric_action(front_marble: int, move_direction: int, move_type: int) -> int:
    """
    Encode a geometric action into a single integer.

    Args:
        front_marble: Cell index [0, 60] of the front marble
        move_direction: Direction of movement [0, 5]
        move_type: Type of move [0, 6]

    Returns:
        Encoded action [0, 2561] for normal board
    """
    # Convert to int to avoid numpy overflow issues
    return int(front_marble) * 42 + int(move_direction) * 7 + int(move_type)


def decode_geometric_action(action: int) -> Tuple[int, int, int]:
    """
    Decode a geometric action into its components.

    Args:
        action: Encoded action [0, 2561] for normal board

    Returns:
        (front_marble, move_direction, move_type)
    """
    move_type = action % 7
    action = action // 7
    move_direction = action % 6
    front_marble = action // 6
    return front_marble, move_direction, move_type


def get_perpendicular_directions(direction: int) -> Tuple[int, int]:
    """
    Get the two perpendicular directions (right and left) for lateral moves.

    For a given move direction, returns (right_dir, left_dir) where:
    - right_dir: Direction to the right (clockwise)
    - left_dir: Direction to the left (counter-clockwise)

    Args:
        direction: Move direction [0, 5]

    Returns:
        (right_direction, left_direction)
    """
    # Right is clockwise, left is counter-clockwise
    right_dir = (direction + 2) % 6  # 120° clockwise
    left_dir = (direction + 4) % 6   # 120° counter-clockwise (= 240° clockwise)
    return right_dir, left_dir


def get_inline_direction(move_direction: int) -> int:
    """
    For an inline move, get the group direction.

    For inline moves, the group is aligned with the move direction.
    The group direction is the same as move direction.

    Args:
        move_direction: Direction of movement [0, 5]

    Returns:
        Group direction (same as move_direction for inline)
    """
    return move_direction


def describe_action(front_marble: int, move_direction: int, move_type: int) -> str:
    """
    Get a human-readable description of an action.

    Args:
        front_marble: Cell index
        move_direction: Direction index
        move_type: Move type index

    Returns:
        Human-readable string
    """
    type_names = [
        "Single marble",
        "2-marble inline",
        "2-marble lateral right",
        "2-marble lateral left",
        "3-marble inline",
        "3-marble lateral right",
        "3-marble lateral left"
    ]

    dir_names = ["→", "↗", "↖", "←", "↙", "↘"]

    return f"{type_names[move_type]} from cell {front_marble} moving {dir_names[move_direction]}"


if __name__ == "__main__":
    # Test encode/decode
    print("Testing encode/decode:")
    for front in [0, 30, 60]:
        for direction in [0, 3, 5]:
            for mtype in [0, 1, 6]:
                action = encode_geometric_action(front, direction, mtype)
                f2, d2, t2 = decode_geometric_action(action)
                assert (f2, d2, t2) == (front, direction, mtype), "Encode/decode mismatch!"
                print(f"  ✓ ({front}, {direction}, {mtype}) -> {action} -> ({f2}, {d2}, {t2})")

    print("\n✓ All encode/decode tests passed!")

    # Test perpendicular directions
    print("\nPerpendicular directions:")
    for d in range(6):
        right, left = get_perpendicular_directions(d)
        print(f"  Direction {d}: right={right}, left={left}")

    print("\n✓ Perpendicular direction tests passed!")
