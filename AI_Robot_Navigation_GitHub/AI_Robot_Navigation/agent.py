import random
import numpy as np


class QLearningAgent:
    """Tabular Q-Learning agent for the 144-state dynamic grid world."""

    def __init__(
        self,
        learning_rate=0.1,
        discount_factor=0.9,
        epsilon=1.0,
        epsilon_decay=0.999,
        min_epsilon=0.05,
        seed=None,
    ):
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # 6 rows * 6 columns * 4 moving-obstacle phases; 4 actions.
        self.q_table = np.zeros((144, 4), dtype=float)

    @staticmethod
    def get_state(position, phase):
        row, col = position
        return phase * 36 + row * 6 + col

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.randrange(4)
        return int(np.argmax(self.q_table[state]))

    def learn(self, state, action, reward, next_state, done):
        old_value = self.q_table[state, action]
        future_value = 0 if done else np.max(self.q_table[next_state])

        target = reward + self.discount_factor * future_value
        self.q_table[state, action] = old_value + self.learning_rate * (
            target - old_value
        )

    def reduce_epsilon(self):
        self.epsilon = max(
            self.min_epsilon,
            self.epsilon * self.epsilon_decay,
        )
