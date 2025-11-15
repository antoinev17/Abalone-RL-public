def visualize_board(board) -> str:
    """Returns a string representation of the current board state.
    Args:
        board: AbaloneBoard instance
    Returns:
        str: Visual representation where:
        Empty: ·  Black: ●  White: ○
    """
    output = []
    radius = board.radius

    # For each row
    for y in range(radius, -radius - 1, -1):
        row = []

        # Add positions for this row
        # Add an extra space at the start of alternating rows
        # The alternation should mirror across the middle row
        if (radius - abs(y)) % 2 == 1:
            row.append(" ")

        for x in range(-radius, radius + 1):
            if board._is_valid_hex_position((x, y), radius):
                idx = board._hex_to_idx[(x, y)]
                value = board._board[idx]
                if value == 0:
                    row.append("·  ")
                elif value == 1:
                    row.append("●  ")
                else:  # value == 2
                    row.append("○  ")

        # Center the row in the display
        line = "".join(row)
        # Calculate padding based on the row's position
        row_width = len(line)
        # Max width is the middle row (2*radius + 1 positions * 3 chars each + stagger space)
        max_width = (2 * radius + 1) * 3 + 1
        padding = (max_width - row_width) // 2
        output.append(" " * padding + line)

    return "\n".join(output)
