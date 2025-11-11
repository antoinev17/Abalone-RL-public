"""
Proper parallel self-play using torch.multiprocessing with shared memory.

This approach shares the model weights across processes using shared memory,
avoiding the need to copy the entire model to each worker.
"""

import torch
import torch.multiprocessing as mp
import numpy as np
from pathlib import Path


def self_play_worker(worker_id, model_state_dict, args, num_episodes, result_queue):
    """
    Worker function for parallel self-play.

    Args:
        worker_id: ID of this worker
        model_state_dict: Shared model weights (in CPU memory)
        args: MCTS and training arguments
        num_episodes: Number of episodes this worker should play
        result_queue: Queue to send results back
    """
    import sys
    project_root = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(project_root))

    from src.mcts.mcts import MCTS
    from src.mcts.abalone_game import AbaloneGame
    from src.models.shared_gnn import create_shared_gnn_networks
    from src.environment.board import AbaloneBoard

    print(f"Worker {worker_id}: Starting {num_episodes} episodes")

    # Create CPU model for this worker
    policy_net, _ = create_shared_gnn_networks(
        state_dim=(9, 61),
        action_dim=2562,
        hidden_dim=args['hidden_dim'],
        num_layers=args['num_layers'],
        head_dim=args['head_dim'],
        device='cpu'
    )

    # Load shared weights
    policy_net.shared_network.load_state_dict(model_state_dict)
    policy_net.eval()

    game = AbaloneGame()
    mcts = MCTS(game, policy_net, args)

    all_examples = []

    for ep_idx in range(num_episodes):
        # Execute one episode
        trainExamples = []
        board = game.getInitBoard()
        current_player = 1
        episode_step = 0
        max_moves = args.get('maxMoves', 500)

        while episode_step < max_moves:
            episode_step += 1

            canonical_board = game.getCanonicalForm(board, current_player)
            temp = int(episode_step < args.get('tempThreshold', 15))
            pi = mcts.getActionProb(canonical_board, temp=temp)

            trainExamples.append([canonical_board, current_player, pi, None])

            action = np.random.choice(len(pi), p=pi)

            # Flip action for player 2
            if current_player == 2:
                front_marble = action // 42
                remainder = action % 42
                move_direction = remainder // 7
                move_type = remainder % 7

                hex_pos = AbaloneBoard.idx_to_hex(front_marble)
                flipped_hex = (-hex_pos[0], -hex_pos[1])
                flipped_front_marble = AbaloneBoard.hex_to_idx(flipped_hex)
                flipped_direction = (move_direction + 3) % 6

                action = flipped_front_marble * 42 + flipped_direction * 7 + move_type

            board, current_player = game.getNextState(board, current_player, action)
            r = game.getGameEnded(board, current_player)

            if r != 0:
                # Game ended
                result = [
                    (x[0], x[2], r * ((-1) ** (x[1] != current_player)))
                    for x in trainExamples
                ]
                all_examples.extend(result)
                print(f"Worker {worker_id}: Episode {ep_idx+1}/{num_episodes} complete "
                      f"({'Player ' + str(1 if r == 1 else 2) + ' won'}, {episode_step} moves)")
                break

        if r == 0:
            # Timeout
            result = [(x[0], x[2], 0) for x in trainExamples]
            all_examples.extend(result)
            print(f"Worker {worker_id}: Episode {ep_idx+1}/{num_episodes} timeout ({episode_step} moves)")

    # Send results back
    result_queue.put({
        'worker_id': worker_id,
        'examples': all_examples,
        'num_episodes': num_episodes
    })

    print(f"Worker {worker_id}: Finished")


def parallel_self_play(network, args, num_episodes, num_workers=4):
    """
    Execute self-play episodes in parallel.

    Args:
        network: Neural network (will be copied to CPU and shared)
        args: Training arguments
        num_episodes: Total number of episodes to run
        num_workers: Number of parallel workers

    Returns:
        List of training examples
    """
    import time

    print(f"\n{'='*60}")
    print(f"Parallel Self-Play: {num_workers} workers, {num_episodes} episodes")
    print(f"{'='*60}")

    # Move network to CPU and get state dict for sharing
    cpu_network = network.to('cpu')
    model_state_dict = cpu_network.shared_network.state_dict()

    # Share the state dict across processes
    for key in model_state_dict:
        model_state_dict[key] = model_state_dict[key].share_memory_()

    # Calculate episodes per worker
    episodes_per_worker = num_episodes // num_workers
    extra_episodes = num_episodes % num_workers

    print(f"\nDistribution:")
    for worker_id in range(num_workers):
        worker_episodes = episodes_per_worker + (1 if worker_id < extra_episodes else 0)
        print(f"  Worker {worker_id}: {worker_episodes} episodes")

    # Create result queue
    mp.set_start_method('spawn', force=True)
    result_queue = mp.Queue()

    # Create worker processes
    print(f"\nStarting workers...")
    start_time = time.time()
    processes = []
    for worker_id in range(num_workers):
        worker_episodes = episodes_per_worker + (1 if worker_id < extra_episodes else 0)

        p = mp.Process(
            target=self_play_worker,
            args=(worker_id, model_state_dict, args, worker_episodes, result_queue)
        )
        p.start()
        processes.append(p)
        print(f"  Worker {worker_id} started (PID: {p.pid})")

    # Collect results with progress tracking
    print(f"\nCollecting results...")
    all_examples = []
    completed_workers = 0
    for _ in range(num_workers):
        result = result_queue.get()
        completed_workers += 1
        all_examples.extend(result['examples'])
        elapsed = time.time() - start_time
        print(f"  [{completed_workers}/{num_workers}] Worker {result['worker_id']} completed "
              f"({len(result['examples'])} examples, {elapsed:.1f}s elapsed)")

    # Wait for all processes to finish
    for p in processes:
        p.join()

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Parallel self-play complete!")
    print(f"  Total time: {total_time:.1f}s ({total_time/num_episodes:.1f}s per episode)")
    print(f"  Total examples: {len(all_examples)}")
    print(f"  Episodes/second: {num_episodes/total_time:.2f}")
    print(f"{'='*60}\n")

    return all_examples
