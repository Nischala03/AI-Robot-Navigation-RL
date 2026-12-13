import os
import numpy as np

from environment import RobotEnvironment
from agent import QLearningAgent


def run_trial(q_table):
    env = RobotEnvironment()
    agent = QLearningAgent()
    agent.q_table = q_table
    agent.epsilon = 0.0

    position = env.reset()
    total_reward = 0
    blocked_moves = 0

    for step in range(1, env.max_steps + 1):
        state = agent.get_state(position, env.phase)
        action = agent.choose_action(state)
        next_position, reward, done = env.step(action)

        if reward == -10 and next_position == position:
            blocked_moves += 1

        position = next_position
        total_reward += reward

        if done:
            break

    return position == env.goal, step, total_reward, blocked_moves


def main():
    q_path = "results/dynamic_q_table.npy"
    if not os.path.exists(q_path):
        raise FileNotFoundError("Run 'python train.py' before evaluation.")

    q_table = np.load(q_path)
    trials = 100
    results = [run_trial(q_table) for _ in range(trials)]

    successes = sum(result[0] for result in results)
    success_rate = successes / trials * 100
    average_steps = np.mean([r[1] for r in results])
    average_reward = np.mean([r[2] for r in results])
    total_blocked = sum(r[3] for r in results)

    print("\n--- 100-TRIAL EVALUATION ---")
    print(f"Successful trials: {successes}/{trials}")
    print(f"Success rate: {success_rate:.2f}%")
    print(f"Average steps: {average_steps:.2f}")
    print(f"Average reward: {average_reward:.2f}")
    print(f"Blocked move attempts across trials: {total_blocked}")
    print("\nNote: The environment resets to the same start and obstacle phase")
    print("for every trial, so these trials measure repeatability, not varied starts.")


if __name__ == "__main__":
    main()
