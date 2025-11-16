"""
Watch a trained model play - FIXED version showing real board state.
"""
print("Starting...", flush=True)

import sys
sys.path.insert(0, 'src')

import torch
import numpy as np
from models.scalable_alphazero_gnn import create_scalable_alphazero_networks
from training.alphazero_trainer import AlphaZeroTrainer
from mcts.abalone_game import AbaloneGame
from environment.board import AbaloneBoard

print("Loading checkpoint...", flush=True)
checkpoint = torch.load("./checkpoints/alphazero_small/interrupted.pth.tar",
                       map_location='cpu', weights_only=False)

# Create network
policy_net, value_net = create_scalable_alphazero_networks(
    state_dim=(9, 19),
    action_dim=798,
    hidden_dim=256,
    num_layers=3,
    dropout=0.1,
    edge_feature_dim=6,
    mlp_layers=1,
    device='cpu'
)
policy_net.shared_network.load_state_dict(checkpoint['shared_network_state_dict'])
policy_net.eval()

print("Model loaded!\n", flush=True)

# Create trainer
args = {
    'numMCTSSims': 10,  # Fast for testing
    'cpuct': 1.0,
    'tempThreshold': 10,
    'maxMoves': 200,
    'board_size': 5,
    'hidden_dim': 256,
    'num_layers': 3,
    'dropout': 0.1,
    'mlp_layers': 1
}

trainer = AlphaZeroTrainer(policy_net, args, use_wandb=False)
game = AbaloneGame(board_size=5)

# Play game
board, current_player = game.getInitBoardAndPlayer()

print("=" * 60)
print("STARTING GAME")
print("=" * 60)
print(board)
print(f"Starting player: {current_player}")
print(f"Black: {np.count_nonzero(board._board == 1)}, White: {np.count_nonzero(board._board == 2)}")
print()

move_count = 0
max_moves = 50  # Short game for quick analysis
push_count = 0
capture_count = 0

while move_count < max_moves:
    prev_black = np.count_nonzero(board._board == 1)
    prev_white = np.count_nonzero(board._board == 2)

    # Get action from MCTS
    canonical_board = game.getCanonicalForm(board, current_player)
    pi = trainer.mcts.getActionProb(canonical_board, temp=0 if move_count > 10 else 1)
    action_canonical = np.argmax(pi)

    # Flip for player 2
    if current_player == 2:
        action_real = AbaloneBoard.flip_action_for_player_2(action_canonical, radius=2)
    else:
        action_real = action_canonical

    # Decode the REAL action
    front_marble = action_real // 42
    remainder = action_real % 42
    direction = remainder // 7
    move_type = remainder % 7

    is_push = move_type in [1, 2, 3, 4]
    if is_push:
        push_count += 1

    # Execute move
    board, current_player = game.getNextState(board, current_player, action_real)

    # Check for captures
    new_black = np.count_nonzero(board._board == 1)
    new_white = np.count_nonzero(board._board == 2)

    if new_black < prev_black or new_white < prev_white:
        capture_count += 1
        print(f"\nMove {move_count + 1}: *** CAPTURE! *** (push type {move_type})")
        print(f"  Black: {prev_black} -> {new_black}, White: {prev_white} -> {new_white}")
    else:
        move_type_name = "PUSH" if is_push else "move"
        print(f"Move {move_count + 1}: {move_type_name} (type={move_type})")

    # Check if game ended
    r = game.getGameEnded(board, current_player)
    if r != 0:
        winner = current_player if r == 1 else (3 - current_player)
        print(f"\n{'=' * 60}")
        print(f"GAME ENDED - Winner: Player {winner}")
        print(f"{'=' * 60}")
        print(board)
        print(f"Black: {new_black}, White: {new_white}")
        print(f"Total moves: {move_count + 1}")
        print(f"Push moves: {push_count}")
        print(f"Captures: {capture_count}")
        break

    move_count += 1

    if move_count % 10 == 0:
        print(f"\n--- After {move_count} moves ---")
        print(board)
        print(f"Black: {new_black}, White: {new_white}")
        print(f"Pushes so far: {push_count}, Captures: {capture_count}\n")

if move_count >= max_moves:
    print(f"\n{'=' * 60}")
    print("GAME TIMED OUT")
    print(f"{'=' * 60}")
    print(board)
    print(f"Black: {np.count_nonzero(board._board == 1)}, White: {np.count_nonzero(board._board == 2)}")
    print(f"Total moves: {max_moves}")
    print(f"Push moves: {push_count}")
    print(f"Captures: {capture_count}")
    print()

    if push_count < 5:
        print(">>> MODEL IS PLAYING VERY CONSERVATIVELY - Few/no pushes")
    elif capture_count == 0:
        print(">>> MODEL IS PUSHING BUT NOT CAPTURING - Pushes aren't effective")
    else:
        print(">>> Game is competitive but didn't finish in time")
