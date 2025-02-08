from environment.abalone_env import AbaloneEnv
from agents.heuristic_agent import HeuristicAgent
from agents.simple_agent import SimpleRandomAgent
from types import SimpleNamespace
import numpy as np

def test_agents(num_games=10, max_moves=200):
    """Test heuristic agent against random agent for multiple games."""
    
    # Initialize environment
    config = SimpleNamespace()
    config.environment = SimpleNamespace()
    config.environment.board_size = 9
    env = AbaloneEnv(config)
    
    heuristic_player = 1# White
    random_player = 2 # Black

    # Initialize agents - Switch positions so heuristic plays as black
    heuristic_agent = HeuristicAgent(player=heuristic_player)  
    random_agent = SimpleRandomAgent(player=random_player) 
    
    # Statistics
    black_wins = 0
    white_wins = 0
    game_lengths = []
    
    for game in range(num_games):
        print(f"\nStarting game {game + 1}/{num_games}")
        state = env.reset()[0]
        done = False
        moves = 0
        
        while not done and moves < max_moves:
            # Get current player
            current_player = env.current_player
            
            # Select action based on current player
            if current_player == heuristic_player:
                action = heuristic_agent.select_action(env.board)
                player_name = "Heuristic (Black)"
            else:
                action = random_agent.select_action(env.board)
                player_name = "Random (White)"
            
            if action == -1:
                print(f"{player_name} has no valid moves!")
                break
                
            # Take step
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            moves += 1
            
            # Print board state every 10 moves
            if moves % 10 == 0:
                print(f"\nMove {moves}:")
                print(env.board)
                # Count marbles
                state_tensor = np.array(next_state)
                black_marbles = np.sum(state_tensor[1])
                white_marbles = np.sum(state_tensor[2])
                print(f"Marble count - Black: {black_marbles}, White: {white_marbles}")
            
            if done:
                print(f"\nGame finished after {moves} moves")
                print(f"Final board state:")
                print(env.board)
                if info.get('winner'):
                    winner = "Black " if info['winner'] == heuristic_player else "White"
                    print(f"Winner: {winner}")
                    if info['winner'] == 1:
                        black_wins += 1
                    else:
                        white_wins += 1
                break
            
            state = next_state
        
        if moves >= max_moves:
            print(f"\nGame stopped after maximum moves ({max_moves})")
            print(f"Final board state:")
            print(env.board)
            # Count marbles to determine winner
            state_tensor = np.array(state)
            black_marbles = np.sum(state_tensor[1])
            white_marbles = np.sum(state_tensor[2])
            print(f"Final marble count - Black: {black_marbles}, White: {white_marbles}")
            if black_marbles > white_marbles:
                black_wins += 1
                print("Black wins on marble count")
            elif white_marbles > black_marbles:
                white_wins += 1
                print("White wins on marble count")
            else:
                print("Game drawn on marble count")
        
        game_lengths.append(moves)
    
    # Print summary statistics
    print("\nTest Results:")
    print(f"Games played: {num_games}")
    print(f"Black wins: {black_wins}")
    print(f"White wins: {white_wins}")
    print(f"Average game length: {np.mean(game_lengths):.1f} moves")
    print(f"Shortest game: {min(game_lengths)} moves")
    print(f"Longest game: {max(game_lengths)} moves")
    print(f"Win rate for Heuristic: {black_wins/num_games:.1%}")

if __name__ == "__main__":
    test_agents(num_games=10) 