"""Test performance of heuristic agent after bug fixes"""

import pytest
import time
from environment.board import AbaloneBoard
from environment.abalone_env import AbaloneEnv
from agents.heuristic_agent import HeuristicAgent
from types import SimpleNamespace
import numpy as np


class TestHeuristicPerformance:
    @pytest.fixture
    def env(self):
        config = SimpleNamespace()
        config.environment = SimpleNamespace()
        config.environment.board_size = 9
        return AbaloneEnv(config)

    @pytest.fixture
    def agent(self):
        return HeuristicAgent(player=1, max_check_moves=50)

    def test_select_action_performance_initial_position(self, env, agent):
        """Measure time to select action from initial board position"""
        env.reset()

        # Warm-up run (JIT compilation)
        _ = agent.select_action(env.board)

        # Measure actual performance
        times = []
        num_runs = 10

        for i in range(num_runs):
            env.reset()
            start = time.time()
            action = agent.select_action(env.board)
            elapsed = time.time() - start
            times.append(elapsed)

            assert action is not None, f"Agent should return a valid action (run {i+1})"

        avg_time = np.mean(times)
        std_time = np.std(times)
        min_time = np.min(times)
        max_time = np.max(times)

        print(f"\n{'='*70}")
        print(f"Heuristic Agent Performance (Initial Position)")
        print(f"{'='*70}")
        print(f"Number of runs: {num_runs}")
        print(f"Average time: {avg_time*1000:.2f} ms")
        print(f"Std dev: {std_time*1000:.2f} ms")
        print(f"Min time: {min_time*1000:.2f} ms")
        print(f"Max time: {max_time*1000:.2f} ms")
        print(f"{'='*70}")

        # Assert reasonable performance (should be under 1 second for 50 moves checked)
        assert avg_time < 1.0, f"Average time {avg_time:.3f}s is too slow (should be < 1s)"

    def test_select_action_performance_mid_game(self, env, agent):
        """Measure time to select action from a mid-game position"""
        # Create a mid-game scenario
        env.reset()

        # Make some random moves to get to mid-game
        for _ in range(10):
            valid_moves = env.board.get_valid_moves(env.current_player)
            valid_indices = np.argwhere(valid_moves)
            if len(valid_indices) > 0:
                front_marble, move_direction, move_type = valid_indices[np.random.randint(len(valid_indices))]
                action = env.encode_action(front_marble, move_direction, move_type)
                env.step(action, fast_mode=True)

        # Warm-up
        _ = agent.select_action(env.board)

        # Measure
        times = []
        num_runs = 10

        for i in range(num_runs):
            # Save board state
            board_copy = env.board._board.copy()

            start = time.time()
            action = agent.select_action(env.board)
            elapsed = time.time() - start
            times.append(elapsed)

            # Restore board state for next run
            env.board._board = board_copy
            env.board._move_cache.clear()

            assert action is not None, f"Agent should return a valid action (run {i+1})"

        avg_time = np.mean(times)
        std_time = np.std(times)
        min_time = np.min(times)
        max_time = np.max(times)

        print(f"\n{'='*70}")
        print(f"Heuristic Agent Performance (Mid-Game Position)")
        print(f"{'='*70}")
        print(f"Number of runs: {num_runs}")
        print(f"Average time: {avg_time*1000:.2f} ms")
        print(f"Std dev: {std_time*1000:.2f} ms")
        print(f"Min time: {min_time*1000:.2f} ms")
        print(f"Max time: {max_time*1000:.2f} ms")
        print(f"{'='*70}")

        assert avg_time < 1.0, f"Average time {avg_time:.3f}s is too slow (should be < 1s)"

    def test_select_action_performance_different_move_counts(self, env):
        """Compare performance with different max_check_moves settings"""
        env.reset()

        settings = [10, 20, 50, 100]
        results = {}

        print(f"\n{'='*70}")
        print(f"Performance vs max_check_moves")
        print(f"{'='*70}")

        for max_moves in settings:
            agent = HeuristicAgent(player=1, max_check_moves=max_moves)

            # Warm-up
            _ = agent.select_action(env.board)

            # Measure
            times = []
            for _ in range(5):
                env.reset()
                start = time.time()
                action = agent.select_action(env.board)
                elapsed = time.time() - start
                times.append(elapsed)

            avg_time = np.mean(times)
            results[max_moves] = avg_time

            print(f"max_check_moves={max_moves:3d}: {avg_time*1000:6.2f} ms avg")

        print(f"{'='*70}")

        # Check that time scales somewhat linearly with move count
        # (allowing for some variance due to JIT and caching)
        ratio_50_10 = results[50] / results[10]
        print(f"\nTime ratio (50/10 moves): {ratio_50_10:.2f}x")
        assert ratio_50_10 < 10, "Performance should scale better than linear"

    def test_full_game_performance(self, env, agent):
        """Measure performance of a full game with heuristic agents"""
        agent1 = HeuristicAgent(player=1, max_check_moves=50)
        agent2 = HeuristicAgent(player=2, max_check_moves=50)

        env.reset()

        move_times = []
        move_count = 0
        max_moves = 100  # Limit to avoid infinite games

        print(f"\n{'='*70}")
        print(f"Full Game Performance Test")
        print(f"{'='*70}")

        start_game = time.time()

        while move_count < max_moves:
            current_agent = agent1 if env.current_player == 1 else agent2
            current_agent.player = env.current_player

            start = time.time()
            action = current_agent.select_action(env.board)
            elapsed = time.time() - start
            move_times.append(elapsed)

            if action is None:
                print(f"No valid moves for player {env.current_player}")
                break

            state, reward, done, truncated, info = env.step(action, fast_mode=True)

            if done or truncated:
                if info.get('winner'):
                    winner = "Black" if info['winner'] == 1 else "White"
                    print(f"Game ended after {move_count + 1} moves. Winner: {winner}")
                break

            move_count += 1

        total_game_time = time.time() - start_game

        avg_move_time = np.mean(move_times)
        total_moves = len(move_times)

        print(f"Total moves: {total_moves}")
        print(f"Total game time: {total_game_time:.2f} s")
        print(f"Average move time: {avg_move_time*1000:.2f} ms")
        print(f"Moves per second: {total_moves/total_game_time:.2f}")
        print(f"{'='*70}")

        assert avg_move_time < 1.0, "Average move time should be under 1 second"
        assert total_moves > 0, "Should have made at least one move"

    def test_action_validity_after_bug_fix(self, env, agent):
        """Verify that all actions selected by agent are valid after 1v1 push fix"""
        num_tests = 20
        invalid_count = 0

        for test_num in range(num_tests):
            env.reset()

            # Make some random moves to vary the position
            for _ in range(test_num % 5):
                valid_moves = env.board.get_valid_moves(env.current_player)
                valid_indices = np.argwhere(valid_moves)
                if len(valid_indices) > 0:
                    front_marble, move_direction, move_type = valid_indices[np.random.randint(len(valid_indices))]
                    action = env.encode_action(front_marble, move_direction, move_type)
                    env.step(action, fast_mode=True)

            # Test agent selection
            agent.player = env.current_player
            action = agent.select_action(env.board)

            if action is not None:
                state, reward, done, truncated, info = env.step(action, fast_mode=True)

                if info.get('invalid_move', False):
                    invalid_count += 1
                    print(f"Test {test_num + 1}: Agent selected INVALID move!")

        print(f"\n{'='*70}")
        print(f"Action Validity Test (After 1v1 Push Fix)")
        print(f"{'='*70}")
        print(f"Total tests: {num_tests}")
        print(f"Invalid moves: {invalid_count}")
        print(f"Success rate: {(num_tests - invalid_count) / num_tests * 100:.1f}%")
        print(f"{'='*70}")

        assert invalid_count == 0, f"Agent should not select invalid moves (found {invalid_count})"
