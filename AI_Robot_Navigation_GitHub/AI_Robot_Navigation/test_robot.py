import os
import numpy as np

from environment import RobotEnvironment
from agent import QLearningAgent


def main():
    q_path = "results/dynamic_q_table.npy"
    if not os.path.exists(q_path):
        raise FileNotFoundError(
            "Trained Q-table not found. Run 'python train.py' first."
        )

    env = RobotEnvironment()
    agent = QLearningAgent()
    agent.q_table = np.load(q_path)
    agent.epsilon = 0.0  # Use learned actions; no random exploration.

    position = env.reset()
    path = [position]
    total_reward = 0
    collision_attempts = 0

    print("DYNAMIC ROBOT TEST\n")

    for step in range(1, env.max_steps + 1):
        state = agent.get_state(position, env.phase)
        action = agent.choose_action(state)
        next_position, reward, done = env.step(action)

        if reward == -10 and next_position == position:
            collision_attempts += 1

        total_reward += reward
        position = next_position
        path.append(position)

        print(
            f"Step {step:02d} | Action: "
            f"{['UP', 'DOWN', 'LEFT', 'RIGHT'][action]:5s} | "
            f"Robot: {position} | "
            f"Moving obstacle: {env.get_dynamic_obstacle()} | "
            f"Reward: {reward}"
        )

        if done:
            break

    success = position == env.goal
    print("\n--- TEST RESULTS ---")
    print(f"Destination reached: {success}")
    print(f"Steps taken: {step}")
    print(f"Total reward: {total_reward}")
    print(f"Blocked move attempts: {collision_attempts}")
    print("Path:", " -> ".join(map(str, path)))


if __name__ == "__main__":
    main()
