import os
import numpy as np
import pygame

from environment import RobotEnvironment
from agent import QLearningAgent


CELL = 100
TOP_BAR = 70
WIDTH = 600
HEIGHT = TOP_BAR + 600
MOVE_DELAY_MS = 500


def main():
    q_path = "results/dynamic_q_table.npy"
    if not os.path.exists(q_path):
        raise FileNotFoundError("Run 'python train.py' before visualization.")

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("AI Robot Navigation - Dynamic Q-Learning")
    clock = pygame.time.Clock()

    colors = {
        "white": (250, 250, 250),
        "black": (35, 35, 35),
        "green": (55, 175, 95),
        "red": (215, 65, 65),
        "blue": (45, 105, 220),
        "yellow": (255, 220, 90),
        "orange": (245, 145, 35),
        "grid": (190, 190, 190),
        "text": (25, 25, 25),
    }

    font = pygame.font.SysFont("Arial", 22)
    small_font = pygame.font.SysFont("Arial", 16)

    env = RobotEnvironment()
    agent = QLearningAgent()
    agent.q_table = np.load(q_path)
    agent.epsilon = 0.0

    position = env.reset()
    path = [position]
    done = False
    success = False
    last_move = pygame.time.get_ticks()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                position = env.reset()
                path = [position]
                done = False
                success = False
                last_move = pygame.time.get_ticks()

        now = pygame.time.get_ticks()
        if not done and now - last_move >= MOVE_DELAY_MS:
            state = agent.get_state(position, env.phase)
            action = agent.choose_action(state)
            next_position, _, done = env.step(action)
            position = next_position
            path.append(position)
            success = position == env.goal
            last_move = now

        screen.fill(colors["white"])

        status = "GOAL REACHED!" if success else (
            "Navigation stopped" if done else "Robot navigating..."
        )
        screen.blit(font.render(status, True, colors["text"]), (10, 8))
        screen.blit(
            small_font.render("Blue: robot | Orange: moving obstacle | R: restart",
                              True, colors["text"]),
            (10, 40),
        )

        moving_obstacle = env.get_dynamic_obstacle()

        for row in range(env.rows):
            for col in range(env.cols):
                cell = (row, col)
                rect = pygame.Rect(
                    col * CELL, TOP_BAR + row * CELL, CELL, CELL
                )

                if cell in env.obstacles:
                    color = colors["black"]
                elif cell == env.start:
                    color = colors["green"]
                elif cell == env.goal:
                    color = colors["red"]
                elif cell in path:
                    color = colors["yellow"]
                else:
                    color = colors["white"]

                pygame.draw.rect(screen, color, rect)
                pygame.draw.rect(screen, colors["grid"], rect, 2)

        ox = moving_obstacle[1] * CELL + CELL // 2
        oy = TOP_BAR + moving_obstacle[0] * CELL + CELL // 2
        pygame.draw.circle(screen, colors["orange"], (ox, oy), 24)

        rx = position[1] * CELL + CELL // 2
        ry = TOP_BAR + position[0] * CELL + CELL // 2
        pygame.draw.circle(screen, colors["blue"], (rx, ry), 25)

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
