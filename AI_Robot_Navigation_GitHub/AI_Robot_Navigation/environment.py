class RobotEnvironment:
    """6x6 grid world with fixed obstacles and a cyclic moving obstacle."""

    def __init__(self):
        self.rows = 6
        self.cols = 6
        self.start = (0, 0)
        self.goal = (5, 5)

        self.obstacles = {
            (1, 1), (1, 3), (2, 3), (3, 1), (4, 3)
        }

        # The moving obstacle advances one phase after every action.
        self.dynamic_path = [
            (0, 3), (1, 4), (2, 4), (3, 4)
        ]

        self.actions = {
            0: (-1, 0),  # Up
            1: (1, 0),   # Down
            2: (0, -1),  # Left
            3: (0, 1),   # Right
        }

        self.max_steps = 100
        self.reset()

    def get_dynamic_obstacle(self, phase=None):
        if phase is None:
            phase = self.phase
        return self.dynamic_path[phase]

    def reset(self):
        self.position = self.start
        self.phase = 0
        self.steps = 0
        return self.position

    def step(self, action):
        if action not in self.actions:
            raise ValueError("Action must be 0, 1, 2, or 3.")

        row, col = self.position
        dr, dc = self.actions[action]
        candidate = (row + dr, col + dc)

        # The obstacle advances during this action. The agent observes
        # the resulting phase in the next state.
        next_phase = (self.phase + 1) % len(self.dynamic_path)
        next_obstacle = self.get_dynamic_obstacle(next_phase)
        self.phase = next_phase
        self.steps += 1

        in_bounds = (
            0 <= candidate[0] < self.rows
            and 0 <= candidate[1] < self.cols
        )

        if not in_bounds or candidate in self.obstacles or candidate == next_obstacle:
            reward = -10
            done = self.steps >= self.max_steps
            return self.position, reward, done

        self.position = candidate

        if self.position == self.goal:
            return self.position, 100, True

        if self.steps >= self.max_steps:
            return self.position, -10, True

        return self.position, -1, False

    def display(self):
        print("\nROBOT ENVIRONMENT")
        for row in range(self.rows):
            cells = []
            for col in range(self.cols):
                cell = (row, col)
                if cell == self.position:
                    symbol = " R "
                elif cell == self.start:
                    symbol = " S "
                elif cell == self.goal:
                    symbol = " G "
                elif cell == self.get_dynamic_obstacle():
                    symbol = " M "
                elif cell in self.obstacles:
                    symbol = " # "
                else:
                    symbol = " . "
                cells.append(symbol)
            print("".join(cells))
