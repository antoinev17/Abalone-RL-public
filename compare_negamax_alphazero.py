"""
Compare trained AlphaZero model vs NegaMax agent with Alpha-Beta pruning.

The NegaMax agent is based on "Play it!: An investigation into strategy game Abalone"
by Maastricht University (2020). The paper found that NegaMax with Alpha-Beta pruning
and move ordering significantly outperformed both basic MiniMax and MCTS.

Key findings from the paper:
- Alpha-Beta + move ordering reduced nodes by 12x at depth 4 (225K vs 12.7M nodes)
- NegaMax beat MCTS with score 6.00 to 1.90 (10s time limit)
- Optimal heuristic weights via Simulated Annealing: {100, -0.878, 0.143}

Usage:
    python compare_negamax_alphazero.py [board_size] [checkpoint_path] [num_games] [mcts_sims] [negamax_depth]

Examples:
    python compare_negamax_alphazero.py 9 checkpoints_alphazero/best.pth.tar 5 250 2
    python compare_negamax_alphazero.py 9 checkpoints_alphazero/best.pth.tar 20 250 3
"""
import sys
sys.path.insert(0, 'src')

import torch
import numpy as np
from src.models.scalable_alphazero_gnn import create_scalable_alphazero_networks
from src.mcts.abalone_game import AbaloneGame
from src.mcts.mcts import MCTS
from src.agents.negamax_agent import NegaMaxAgent

# Parse command line arguments
board_size = int(sys.argv[1]) if len(sys.argv) > 1 else 9
checkpoint_path = sys.argv[2] if len(sys.argv) > 2 else 'checkpoints_alphazero/best.pth.tar'
num_games = int(sys.argv[3]) if len(sys.argv) > 3 else 10
mcts_sims = int(sys.argv[4]) if len(sys.argv) > 4 else 250
negamax_depth = int(sys.argv[5]) if len(sys.argv) > 5 else 3

# Validate board size
if board_size not in [5, 7, 9]:
    print(f"Error: Board size must be 5, 7, or 9 (got {board_size})")
    sys.exit(1)

print("="*70)
print("ALPHAZERO vs NEGAMAX AGENT (Alpha-Beta + Move Ordering)")
print("="*70)
print()

# Calculate board dimensions dynamically
num_positions = {5: 19, 7: 37, 9: 61}[board_size]
action_dim = num_positions * 6 * 7

print(f"Loading checkpoint: {checkpoint_path}")
print(f"Board size: {board_size} ({num_positions} positions, {action_dim} actions)")
print()

# Load AlphaZero model
checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

# Read network architecture from checkpoint args (with defaults for older checkpoints)
checkpoint_args = checkpoint.get('args', {})
hidden_dim = checkpoint_args.get('hidden_dim', 256)
num_layers = checkpoint_args.get('num_layers', 5)
dropout = checkpoint_args.get('dropout', 0.1)
mlp_layers = checkpoint_args.get('mlp_layers', 1)

print(f"Network architecture from checkpoint:")
print(f"  hidden_dim={hidden_dim}, num_layers={num_layers}, dropout={dropout}, mlp_layers={mlp_layers}")
print()

policy_net, _ = create_scalable_alphazero_networks(
    state_dim=(9, num_positions),
    action_dim=action_dim,
    hidden_dim=hidden_dim,
    num_layers=num_layers,
    dropout=dropout,
    edge_feature_dim=6,
    mlp_layers=mlp_layers,
    device='cpu'
)

policy_net.shared_network.load_state_dict(checkpoint['shared_network_state_dict'])
policy_net.eval()

game = AbaloneGame(board_size=board_size)

# Create agents
args = {
    'numMCTSSims': mcts_sims,
    'cpuct': 1.0,
    'maxDepth': 50,
    'dirichlet_epsilon': 0.0,  # No noise during evaluation
    'dirichlet_alpha': 0.25
}

alphazero_mcts = MCTS(game, policy_net.shared_network, args)

# NegaMax agents with optimized weights from Simulated Annealing
# Create separate agents for each player (don't reassign player attribute!)
negamax_p1 = NegaMaxAgent(
    player=1,
    board_size=board_size,
    search_depth=negamax_depth,
    material_weight=100.0,
    center_proximity_weight=0.878,
    cohesion_weight=0.143
)
negamax_p2 = NegaMaxAgent(
    player=2,
    board_size=board_size,
    search_depth=negamax_depth,
    material_weight=100.0,
    center_proximity_weight=0.878,
    cohesion_weight=0.143
)

print("Configuration:")
print(f"  Board size: {board_size}")
print(f"  AlphaZero MCTS simulations: {args['numMCTSSims']}")
print(f"  NegaMax Player 1: {negamax_p1}")
print(f"  NegaMax Player 2: {negamax_p2}")
print()

# Play games
results = []

for game_idx in range(num_games):
    print(f"\n{'='*70}")
    print(f"GAME {game_idx + 1}/{num_games}")
    print(f"{'='*70}")

    # Alternate which player AlphaZero is (matches training evaluation)
    alphazero_player = 1 if game_idx % 2 == 0 else 2
    negamax_player = 2 if alphazero_player == 1 else 1

    print(f"AlphaZero plays as Player {alphazero_player} ({'Black' if alphazero_player == 1 else 'White'})")
    print(f"NegaMax plays as Player {negamax_player} ({'Black' if negamax_player == 1 else 'White'})")

    # Reset with randomized starting player (matches training evaluation)
    board, current_player = game.getInitBoardAndPlayer()
    move_count = 0
    max_moves = 500  # Match training evaluation (was 200)

    starting_agent = "AlphaZero" if current_player == alphazero_player else "NegaMax"
    print(f"Starting player: Player {current_player} ({starting_agent} moves first)")
    print()
    print(board)
    print()

    eliminations = 0
    total_nodes_evaluated = 0

    while move_count < max_moves:
        move_count += 1

        # Get canonical form
        canonical_board = game.getCanonicalForm(board, current_player)

        # Select action based on who is playing
        if current_player == alphazero_player:
            # AlphaZero's turn
            pi = alphazero_mcts.getActionProb(canonical_board, temp=0)
            action = np.argmax(pi)
            agent_name = "AlphaZero"
            nodes = 0
        else:
            # NegaMax's turn - select correct agent (don't reassign player!)
            negamax_agent = negamax_p1 if current_player == 1 else negamax_p2
            action = negamax_agent.select_action(board)
            agent_name = "NegaMax"
            nodes = negamax_agent.nodes_evaluated
            total_nodes_evaluated += nodes

            if action is None:
                print(f"Move {move_count}: {agent_name} has no valid moves!")
                break

        # Count marbles before
        black_before = np.count_nonzero(board._board == 1)
        white_before = np.count_nonzero(board._board == 2)

        # Execute move
        board, current_player = game.getNextState(board, current_player, action)

        # Count marbles after
        black_after = np.count_nonzero(board._board == 1)
        white_after = np.count_nonzero(board._board == 2)

        # Check for eliminations
        if black_after < black_before or white_after < white_before:
            eliminated = (black_before - black_after) + (white_before - white_after)
            eliminations += eliminated
            if nodes > 0:
                print(f"Move {move_count}: {agent_name} eliminated {eliminated} marble(s)! ({nodes} nodes evaluated)")
            else:
                print(f"Move {move_count}: {agent_name} eliminated {eliminated} marble(s)!")
        elif move_count % 25 == 0:
            if nodes > 0:
                print(f"Move {move_count}: Black={black_after}, White={white_after} ({agent_name} evaluated {nodes} nodes)")
            else:
                print(f"Move {move_count}: Black={black_after}, White={white_after}")
            print(board)
        # Check if game ended
        r = game.getGameEnded(board, current_player)

        if r != 0:
            winner = current_player if r == 1 else (3 - current_player)
            winner_name = "AlphaZero" if winner == alphazero_player else "NegaMax"

            print(f"\n{'='*70}")
            print(f"GAME OVER after {move_count} moves")
            print(f"Winner: {winner_name} (Player {winner})")
            print(f"Total eliminations: {eliminations}")
            print(f"Total nodes evaluated by NegaMax: {total_nodes_evaluated:,}")
            print(f"Average nodes per NegaMax move: {total_nodes_evaluated / max(1, move_count // 2):,.1f}")
            print(f"{'='*70}")
            print()
            print(board)
            print(f"Black: {black_after}, White: {white_after}")

            results.append({
                'winner': winner_name,
                'moves': move_count,
                'eliminations': eliminations,
                'total_nodes': total_nodes_evaluated,
            })
            break
    else:
        # Timeout
        print(f"\n{'='*70}")
        print(f"GAME TIMEOUT after {move_count} moves")
        print(f"Total nodes evaluated by NegaMax: {total_nodes_evaluated:,}")
        print(f"{'='*70}")
        print()
        print(board)
        black_count = np.count_nonzero(board._board == 1)
        white_count = np.count_nonzero(board._board == 2)
        print(f"Black: {black_count}, White: {white_count}")

        results.append({
            'winner': 'Draw',
            'moves': move_count,
            'eliminations': eliminations,
            'total_nodes': total_nodes_evaluated,
        })

# Summary
print(f"\n{'='*70}")
print("MATCH SUMMARY")
print(f"{'='*70}")

alphazero_wins = sum(1 for r in results if r['winner'] == 'AlphaZero')
negamax_wins = sum(1 for r in results if r['winner'] == 'NegaMax')
draws = sum(1 for r in results if r['winner'] == 'Draw')

print(f"Games played: {num_games}")
print(f"AlphaZero wins: {alphazero_wins}")
print(f"NegaMax wins: {negamax_wins}")
print(f"Draws: {draws}")
print()

avg_nodes = sum(r['total_nodes'] for r in results) / len(results)
print(f"Average nodes evaluated by NegaMax per game: {avg_nodes:,.0f}")
print()

if alphazero_wins > negamax_wins:
    print(f"AlphaZero wins the match!")
elif negamax_wins > alphazero_wins:
    print(f"NegaMax agent wins the match!")
else:
    print(f"Match is tied!")

print()
print("Paper Reference:")
print("  'Play it!: An investigation into strategy game Abalone'")
print("  Maastricht University (2020)")
print(f"  NegaMax depth: {negamax_depth}")
print("  Optimized weights via Simulated Annealing: {100, -0.878, 0.143}")
print("  Algorithm: NegaMax with Alpha-Beta pruning and move ordering")
