import os
import sys

import numpy as np

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
import pygame

from fluid import *

TITLE = "Fluid Dynamics Simulation"
CANVAS_WIDTH = 800
CANVAS_HEIGHT = 400
SCROLL_SENSITIVITY = 0.01
FRAME_RATE = 60

BACKGROUND_COLOUR = (229, 229, 229)
SMOKE_COLOUR = (15, 20, 40)
OBSTACLE_COLOUR = (255, 80, 80)

DOMAIN_HEIGHT = 1.0
RESOLUTION = 200
DENSITY = 1000.0
INLET_VELOCITY = 2.0
INLET_SIZE = 0.1  # % of domain height
GRAVITY = 0.0
DELTA_TIME = 1.0 / 120.0

DEFAULT_OBSTACLES = [[0.5, 0.5, 0.2]]  # List of [x, y, radius]


def main():
    screen, clock = setup_pygame()

    domainWidth = DOMAIN_HEIGHT / CANVAS_HEIGHT * CANVAS_WIDTH
    grid_width = DOMAIN_HEIGHT / RESOLUTION

    f = Fluid(
        density=DENSITY,
        numX=int(domainWidth / grid_width),
        numY=int(DOMAIN_HEIGHT / grid_width),
        grid_width=grid_width,
    )

    # Initial tunnel setup
    for i in range(f.numX):
        for j in range(f.numY):
            state = 1.0  # Permitted flow
            if i == 0 or j == 0 or j == f.numY - 1:
                # No flow (boundary)
                state = 0.0
            f.state[i * f.numY + j] = state

    # Define inlet region centred vertically on left side
    inlet_height = INLET_SIZE * f.numY
    inlet_min_j = int(0.5 * f.numY - 0.5 * inlet_height)
    inlet_max_j = int(0.5 * f.numY + 0.5 * inlet_height)

    obstacles = DEFAULT_OBSTACLES.copy()
    selected_idx = None

    surface = pygame.Surface((f.numX, f.numY))
    running = True

    # MAIN LOOP
    while running:
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.MOUSEBUTTONDOWN:
                mx_sim = (event.pos[0] / CANVAS_WIDTH) * domainWidth
                my_sim = (1.0 - event.pos[1] / CANVAS_HEIGHT) * DOMAIN_HEIGHT
                hovered = get_hovered_obs(mx_sim, my_sim, obstacles)

                if event.button == 1:  # Left click
                    if hovered is not None:
                        selected_idx = hovered
                    else:
                        # Create new object
                        obstacles.append([mx_sim, my_sim, 0.1])
                        selected_idx = len(obstacles) - 1

                elif event.button == 3:  # Right click
                    if hovered is not None:
                        # Remove object
                        obstacles.pop(hovered)
                        selected_idx = None

            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    selected_idx = None

            elif event.type == pygame.MOUSEMOTION:
                if selected_idx is not None:
                    # Move selected object
                    mx_sim = (event.pos[0] / CANVAS_WIDTH) * domainWidth
                    my_sim = (1.0 - event.pos[1] / CANVAS_HEIGHT) * DOMAIN_HEIGHT
                    obstacles[selected_idx][0] = mx_sim
                    obstacles[selected_idx][1] = my_sim

            elif event.type == pygame.MOUSEWHEEL:
                mx_sim = (pygame.mouse.get_pos()[0] / CANVAS_WIDTH) * domainWidth
                my_sim = (
                    1.0 - pygame.mouse.get_pos()[1] / CANVAS_HEIGHT
                ) * DOMAIN_HEIGHT
                hovered = get_hovered_obs(mx_sim, my_sim, obstacles)
                if hovered is not None:
                    # Adjust radius with scroll
                    obstacles[hovered][2] += event.y * SCROLL_SENSITIVITY

        f.set_obstacles(obstacles)

        # Add smoke at inlet
        for j in range(inlet_min_j, inlet_max_j):
            f.smoke_density[j] = 0.0

        # Add constant flow at inlet
        for j in range(f.numY):
            if (
                f.state[1 * f.numY + j] == 1.0
            ):  # Only set velocity if not blocked by obstacle
                f.u[1 * f.numY + j] = INLET_VELOCITY

        f.simulate(DELTA_TIME, GRAVITY)

        # render
        smoke_density_2d = f.smoke_density.reshape((f.numX, f.numY))
        state_2d = f.state.reshape((f.numX, f.numY))
        colour_array = gen_colour_array(smoke_density_2d, state_2d)
        pygame.surfarray.blit_array(surface, colour_array)

        scaled_surface = pygame.transform.scale(surface, (CANVAS_WIDTH, CANVAS_HEIGHT))
        screen.blit(scaled_surface, (0, 0))

        pygame.display.flip()
        pygame.display.set_caption(f"{TITLE} - FPS: {int(clock.get_fps())}")
        clock.tick(FRAME_RATE)

    pygame.quit()
    sys.exit()


def setup_pygame():
    """Initializes Pygame Window

    Returns:
        tuple: A tuple containing the Pygame screen and clock objects.
    """
    pygame.init()
    screen = pygame.display.set_mode((CANVAS_WIDTH, CANVAS_HEIGHT))
    pygame.display.set_caption(TITLE)
    clock = pygame.time.Clock()
    return screen, clock


def gen_colour_array(smoke_density_2d, state_2d):
    """Generates a colour array for rendering based on smoke density and obstacle state

    Args:
        smoke_density_2d (ndarray): 2D array of smoke density values
        state_2d (ndarray): 2D array of obstacle state values
    Returns:
        ndarray: 3D array of RGB colour values for each cell
    """
    # Interpolate colours for smoke
    smoke_display_2D = np.clip(1.0 - smoke_density_2d, 0.0, 1.0)
    R = (
        BACKGROUND_COLOUR[0]
        + smoke_display_2D * (SMOKE_COLOUR[0] - BACKGROUND_COLOUR[0])
    ).astype(np.uint8)
    G = (
        BACKGROUND_COLOUR[1]
        + smoke_display_2D * (SMOKE_COLOUR[1] - BACKGROUND_COLOUR[1])
    ).astype(np.uint8)
    B = (
        BACKGROUND_COLOUR[2]
        + smoke_display_2D * (SMOKE_COLOUR[2] - BACKGROUND_COLOUR[2])
    ).astype(np.uint8)

    colour_array = np.dstack((R, G, B))
    colour_array[state_2d == 0.0] = OBSTACLE_COLOUR
    colour_array = colour_array[:, ::-1, :]
    return colour_array


def get_hovered_obs(mx, my, obstacles):
    """Determines the obstacle hovered by the mouse

    Args:
        mx (int): Mouse X
        my (int): Mouse Y
        obstacles (list): List of obstacles

    Returns:
        int: Index of hovered obstacle, or None if no obstacle is hovered
    """
    for i, (ox, oy, orad) in enumerate(
        reversed(obstacles)
    ):  # Reverse to select top-most
        dx = mx - ox
        dy = my - oy
        if dx * dx + dy * dy <= orad * orad:
            return len(obstacles) - 1 - i
    return None


if __name__ == "__main__":
    main()
