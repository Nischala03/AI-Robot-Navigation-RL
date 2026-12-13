import os
import numpy as np
import matplotlib.pyplot as plt

from environment import RobotEnvironment
from agent import QLearningAgent


EPISODES = 10_000
MAX_STEPS = 100
SEED = 42


def main():
    os.makedirs("results", exist_ok=True)

    env = RobotEnvironment()
    agent = QLearningAgent(seed=SEED)

    rewards_history = []
    success_history = []

    print("DYNAMIC ROBOT TRAINING STARTED\n")

    for episode in range(EPISODES):
        position = env.reset()
        total_reward = 0
        success = False

        for _ in range(MAX_STEPS):
            state = agent.get_state(position, env.phase)
            action = agent.choose_action(state)

            next_position, reward, done = env.step(action)
            next_state = agent.get_state(next_position, env.phase)

            agent.learn(state, action, reward, next_state, done)

            position = next_position
            total_reward += reward

            if done:
                success = position == env.goal
                break

        agent.reduce_epsilon()
        rewards_history.append(total_reward)
        success_history.append(int(success))

        if (episode + 1) % 1000 == 0:
            recent_rate = np.mean(success_history[-1000:]) * 100
            print(
                f"Episode {episode + 1:5d}/{EPISODES} | "
                f"Success rate (last 1000): {recent_rate:6.2f}% | "
                f"Epsilon: {agent.epsilon:.3f}"
            )

    np.save("results/dynamic_q_table.npy", agent.q_table)
    np.save("results/training_rewards.npy", np.array(rewards_history))
    np.save("results/success_history.npy", np.array(success_history))

    final_rate = np.mean(success_history[-1000:]) * 100
    print("\nTRAINING COMPLETED")
    print(f"Success rate in final 1000 episodes: {final_rate:.2f}%")
    print("Saved Q-table: results/dynamic_q_table.npy")

    # Plot episode rewards.
    plt.figure(figsize=(10, 5))
    plt.plot(rewards_history, linewidth=0.8)
    plt.title("Dynamic Robot Training Rewards")
    plt.xlabel("Episode")
    plt.ylabel("Total reward")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/dynamic_rewards.png", dpi=150)
    plt.close()

    # Plot rolling success rate.
    window = 100
    rolling = [
        np.mean(success_history[max(0, i - window + 1): i + 1]) * 100
        for i in range(len(success_history))
    ]
    plt.figure(figsize=(10, 5))
    plt.plot(rolling)
    plt.title(f"Robot Success Rate (rolling window: {window} episodes)")
    plt.xlabel("Episode")
    plt.ylabel("Success rate (%)")
    plt.ylim(0, 105)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/dynamic_success_rate.png", dpi=150)
    plt.close()

    print("Saved graphs in the results/ folder.")


if __name__ == "__main__":
    main()
