# AI Robot Navigation Using Reinforcement Learning

A Python grid-world simulation in which an autonomous agent learns to reach a goal while avoiding fixed obstacles and a moving obstacle using tabular Q-Learning.

## Features

- 6 × 6 grid-world environment
- Four actions: up, down, left, right
- Fixed obstacles and a cyclic moving obstacle
- Tabular Q-Learning with an epsilon-greedy policy
- Training reward and rolling success-rate graphs
- Command-line navigation test
- Pygame visualization
- Repeated-trial evaluation

## Project structure

```text
AI_Robot_Navigation/
├── agent.py
├── environment.py
├── train.py
├── test_robot.py
├── evaluation.py
├── visualization.py
├── requirements.txt
├── .gitignore
├── README.md
└── results/                 # Created/populated by training
```

## Requirements

- Python 3.10 or newer recommended
- pip

## Installation

Open a terminal in this project folder and run:

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the project

### 1. Train the agent

```bash
python train.py
```

Training creates these files inside `results/`:

- `dynamic_q_table.npy` — learned Q-values
- `training_rewards.npy` — episode rewards
- `success_history.npy` — episode success indicators
- `dynamic_rewards.png` — reward graph
- `dynamic_success_rate.png` — rolling success-rate graph

### 2. Test one navigation run

```bash
python test_robot.py
```

### 3. Evaluate over repeated trials

```bash
python evaluation.py
```

The evaluation resets the robot and moving obstacle to the same initial state for each trial. It therefore measures repeatability from that starting condition, not generalization across random starts.

### 4. Open the graphical simulation

```bash
python visualization.py
```

Press **R** in the simulation window to restart the robot.

## How Q-Learning works

The agent observes a state, chooses an action, receives a reward, and updates its Q-table.

The state includes:
- Robot row and column
- Current phase of the moving obstacle

There are 6 × 6 × 4 = 144 possible states and four actions.

The update rule is:

\[
Q(s,a) \leftarrow Q(s,a) + \alpha
\left[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\right]
\]

Where:
- `alpha` is the learning rate
- `gamma` is the discount factor
- `r` is the immediate reward
- `s` is the current state
- `s'` is the next state

The agent uses epsilon-greedy action selection: it explores randomly with probability epsilon and otherwise chooses the action with the highest learned Q-value.

## Reward design

- Reaching the goal: +100
- Normal movement: -1
- Attempting to move outside the grid or into an obstacle: -10

The moving obstacle follows a repeating four-phase route. The agent observes the phase as part of its state.

## Important notes

- The project is a simulation, not a physical robot controller.
- The moving obstacle follows a known repeating cycle; this is not real-time sensor perception.
- Training results can vary if the code or random seed is changed.
- A high training success rate does not guarantee success in every possible environment. Use the independent test and evaluation scripts to report measured results.
- The evaluation script uses a fixed start and obstacle phase, so it is a repeatability check rather than a test across varied initial conditions.

## Future improvements

- Randomize start and goal positions
- Add multiple moving obstacles
- Compare Q-Learning hyperparameters
- Implement Deep Q-Networks (DQN)
- Connect to a physical robot and real sensors

## License

Choose a license before publishing this repository. For example, MIT License.
