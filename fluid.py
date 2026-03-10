import numpy as np
from numba import njit

NUM_ITERS = 40
OVER_RELAXATION = 1.9


class Fluid:

    def __init__(self, density, numX, numY, grid_width):
        self.density = density
        self.numX = numX + 2  # Add ghost cells for boundary conditions
        self.numY = numY + 2
        self.numCells = self.numX * self.numY
        self.grid_width = grid_width
        self.u = np.zeros(self.numCells, dtype=np.float32)
        self.v = np.zeros(self.numCells, dtype=np.float32)
        self.newU = np.zeros(self.numCells, dtype=np.float32)
        self.newV = np.zeros(self.numCells, dtype=np.float32)
        self.p = np.zeros(self.numCells, dtype=np.float32)
        self.state = np.zeros(self.numCells, dtype=np.float32)
        self.smoke_density = np.ones(
            self.numCells, dtype=np.float32
        )  # 0 = Smoke, 1 = Clear
        self.newM = np.zeros(self.numCells, dtype=np.float32)

    def set_obstacles(self, obstacles_list):
        """Sets the obstacles in the fluid domain.

        Args:
            obstacles_list (list): List of obstacles, each defined by [x, y, radius].
        """
        if len(obstacles_list) > 0:
            obs_array = np.array(obstacles_list, dtype=np.float32)
        else:
            obs_array = np.empty((0, 3), dtype=np.float32)

        update_obstacles(
            self.state,
            self.smoke_density,
            self.u,
            self.v,
            self.numX,
            self.numY,
            self.grid_width,
            obs_array,
        )

    def simulate(self, dt, gravity):
        """Simulates the fluid dynamics for a single time step.

        Args:
            dt (float): Time step duration.
            gravity (float): Gravitational acceleration.
        """
        apply_gravity(self.v, self.state, self.numX, self.numY, gravity, dt)
        self.p.fill(0.0)  # Reset pressure field before solving
        solve_incompressibility(
            self.u,
            self.v,
            self.p,
            self.state,
            self.numX,
            self.numY,
            dt,
            self.grid_width,
            self.density,
        )
        extrapolate_to_boundaries(self.u, self.v, self.numX, self.numY)
        advect_velocity(
            self.u,
            self.v,
            self.newU,
            self.newV,
            self.state,
            self.numX,
            self.numY,
            self.grid_width,
            dt,
        )
        advect_smoke(
            self.smoke_density,
            self.newM,
            self.u,
            self.v,
            self.state,
            self.numX,
            self.numY,
            self.grid_width,
            dt,
        )


@njit(fastmath=True, cache=True)
def apply_gravity(v, state, numX, numY, gravity, dt):
    """Integrates the velocity field with gravity.

    Args:
        v (np.ndarray): Vertical velocity field.
        state (np.ndarray): State field.
        numX (int): Number of cells in the X direction.
        numY (int): Number of cells in the Y direction.
        gravity (float): Gravitational acceleration.
        dt (float): Time step duration.
    """
    n = numY
    for i in range(1, numX):
        for j in range(1, numY - 1):
            if (
                state[i * n + j] != 0.0 and state[i * n + j - 1] != 0.0
            ):  # Only apply gravity if not blocked by obstacle below
                v[i * n + j] += gravity * dt  # Apply gravity to vertical velocity


@njit(fastmath=True, cache=True)
def solve_incompressibility(u, v, p, state, numX, numY, dt, grid_width, density):
    """Solves the incompressibility condition for the fluid.

    Args:
        u (np.ndarray): Horizontal velocity field.
        v (np.ndarray): Vertical velocity field.
        p (np.ndarray): Pressure field.
        state (np.ndarray): State field.
        numX (int): Number of cells in the X direction.
        numY (int): Number of cells in the Y direction.
        dt (float): Time step duration.
        grid_width (float): Grid cell size.
        density (float): Fluid density.
    """
    cp = density * grid_width / dt  # Scaling factor for pressure correction
    for _ in range(NUM_ITERS):
        for i in range(1, numX - 1):
            for j in range(1, numY - 1):
                if state[i * numY + j] == 0.0:  # Skip obstacles
                    continue

                state_x0 = state[(i - 1) * numY + j]
                state_x1 = state[(i + 1) * numY + j]
                state_y0 = state[i * numY + j - 1]
                state_y1 = state[i * numY + j + 1]

                s_val = state_x0 + state_x1 + state_y0 + state_y1
                if s_val == 0.0:  # Skip if neighbours are all obstacles
                    continue

                div = (  # Divergence of velocity field at (i, j)
                    u[(i + 1) * numY + j]
                    - u[i * numY + j]
                    + v[i * numY + j + 1]
                    - v[i * numY + j]
                )

                p_val = (
                    -div / s_val
                ) * OVER_RELAXATION  # Scale pressure correction by number of fluid neighbours and over-relaxation factor to speed up convergence

                # Update pressure
                p[i * numY + j] += cp * p_val

                # Update velocities based on pressure correction if not blocked by obstacles
                u[i * numY + j] -= state_x0 * p_val
                u[(i + 1) * numY + j] += state_x1 * p_val
                v[i * numY + j] -= state_y0 * p_val
                v[i * numY + j + 1] += state_y1 * p_val


@njit(fastmath=True, cache=True)
def extrapolate_to_boundaries(u, v, numX, numY):
    """Extrapolates the velocity field to the boundaries. The function copies the velocity values from the inner cells to the ghost cells at the boundaries, effectively creating a "no-slip" condition where the fluid velocity at the boundary is equal to the velocity of the adjacent fluid cell.

    Args:
        u (np.ndarray): Horizontal velocity field.
        v (np.ndarray): Vertical velocity field.
        numX (int): Number of cells in the X direction.
        numY (int): Number of cells in the Y direction.
    """
    for i in range(numX):
        u[i * numY + 0] = u[i * numY + 1]  # Extrapolate bottom row
        u[i * numY + numY - 1] = u[i * numY + numY - 2]  # Extrapolate top row
    for j in range(numY):
        v[j] = v[1 * numY + j]  # Extrapolate left column
        v[(numX - 1) * numY + j] = v[(numX - 2) * numY + j]  # Extrapolate right column


@njit(fastmath=True)
def bilinearly_interpolate_field(x, y, field, numX, numY, grid_width, dx, dy):
    """Samples the value of a field at a given position using bilinear interpolation. The function first determines the four grid points surrounding the sample position, then calculates the weights for interpolation based on the relative position of the sample point within the grid cell. Finally, it returns the interpolated value from the field.

    Args:
        x (float): X-coordinate of the sample position.
        y (float): Y-coordinate of the sample position.
        field (np.ndarray): Field to sample.
        numX (int): Number of cells in the X direction.
        numY (int): Number of cells in the Y direction.
        grid_width (float): Width of a grid cell.
        dx (float): X-offset for sampling.
        dy (float): Y-offset for sampling.

    Returns:
        float: Interpolated value at the sample position.
    """
    # Clamp sample position to be within the domain (excluding ghost cells)
    x = max(min(x, numX * grid_width), grid_width)
    y = max(min(y, numY * grid_width), grid_width)

    # Indices of grid points to top-left of sample position
    x0 = min(int((x - dx) / grid_width), numX - 1)
    y0 = min(int((y - dy) / grid_width), numY - 1)

    # Indices of grid points to bottom-right of sample position
    x1 = min(x0 + 1, numX - 1)
    y1 = min(y0 + 1, numY - 1)

    # Percent distance of sample position from top-left grid point to bottom-right grid point
    tx = ((x - dx) - x0 * grid_width) / grid_width
    ty = ((y - dy) - y0 * grid_width) / grid_width

    # Bilinear interpolation of field value at sample position
    return (
        (1 - tx) * (1 - ty) * field[x0 * numY + y0]
        + tx * (1 - ty) * field[x1 * numY + y0]
        + tx * ty * field[x1 * numY + y1]
        + (1 - tx) * ty * field[x0 * numY + y1]
    )


@njit(fastmath=True, cache=True)
def advect_velocity(u, v, newU, newV, state, numX, numY, grid_width, dt):
    """Advects the velocity field using the semi-Lagrangian method. The function iterates over each cell in the velocity field, tracing backwards along the velocity vector to find the source position of the fluid that will arrive at the current cell. It then uses bilinear interpolation to sample the velocity values from the previous time step at the source position and updates the velocity field accordingly.

    Args:
        u (np.ndarray): X-component of the velocity field.
        v (np.ndarray): Y-component of the velocity field.
        newU (np.ndarray): X-component of the updated velocity field.
        newV (np.ndarray): Y-component of the updated velocity field.
        state (np.ndarray): Solid mask.
        numX (int): Number of cells in the X direction.
        numY (int): Number of cells in the Y direction.
        grid_width (float): Width of a grid cell.
        dt (float): Time step.
    """
    newU = np.copy(u)
    newV = np.copy(v)

    for i in range(1, numX):
        for j in range(1, numY):
            if (
                state[i * numY + j] != 0.0
                and state[(i - 1) * numY + j] != 0.0
                and j < numY - 1
            ):  # Only advect if not obstacle and not block by obstacle to the left
                x = i * grid_width
                y = j * grid_width + grid_width / 2

                u_val = u[i * numY + j]  # U velocity is on the edge of the cell
                v_val = (
                    v[(i - 1) * numY + j]
                    + v[i * numY + j]
                    + v[(i - 1) * numY + j + 1]
                    + v[i * numY + j + 1]
                ) * 0.25  # V velocity is at the centre of the cell, so average from 4 surrounding values

                # Backtrace along velocity vector to find source position of fluid arriving at (i, j)
                # Sample velocity from prior time step at source position and update current cell based on bilinear interpolation
                newU[i * numY + j] = bilinearly_interpolate_field(
                    x - dt * u_val,
                    y - dt * v_val,
                    u,
                    numX,
                    numY,
                    grid_width,
                    0.0,
                    grid_width / 2,
                )

            if (
                state[i * numY + j] != 0.0
                and state[i * numY + j - 1] != 0.0
                and i < numX - 1
            ):  # Only advect if not obstacle and not block by obstacle below
                x = i * grid_width + grid_width / 2
                y = j * grid_width

                u_val = (
                    u[i * numY + j - 1]
                    + u[i * numY + j]
                    + u[(i + 1) * numY + j - 1]
                    + u[(i + 1) * numY + j]
                ) * 0.25  # U velocity is at the centre of the cell, so average from 4 surrounding values
                v_val = v[i * numY + j]  # Vertical velocity is on the edge of the cell

                # Backtrace along velocity vector to find source position of fluid arriving at (i, j)
                # Sample velocity from prior time step at source position and update current cell based on bilinear interpolation
                newV[i * numY + j] = bilinearly_interpolate_field(
                    x - dt * u_val,
                    y - dt * v_val,
                    v,
                    numX,
                    numY,
                    grid_width,
                    grid_width / 2,
                    0.0,
                )

    u[:] = newU[:]
    v[:] = newV[:]


@njit(fastmath=True, cache=True)
def advect_smoke(
    smoke_density, new_smoke_density, u, v, state, numX, numY, grid_width, dt
):
    new_smoke_density = np.copy(smoke_density)

    for i in range(1, numX - 1):
        for j in range(1, numY - 1):
            if state[i * numY + j] != 0.0:  # Only advect if not obstacle
                # Average velocity at cell center for backtracing
                u_val = (u[i * numY + j] + u[(i + 1) * numY + j]) * 0.5
                v_val = (v[i * numY + j] + v[i * numY + j + 1]) * 0.5

                # Backtrace to find source position of smoke at the prior time step
                x = i * grid_width + grid_width / 2 - dt * u_val
                y = j * grid_width + grid_width / 2 - dt * v_val

                # Interpolate smoke density from prior time step at source position and update current cell
                new_smoke_density[i * numY + j] = bilinearly_interpolate_field(
                    x,
                    y,
                    smoke_density,
                    numX,
                    numY,
                    grid_width,
                    grid_width / 2,
                    grid_width / 2,
                )

    smoke_density[:] = new_smoke_density[:]


@njit(fastmath=True, cache=True)
def update_obstacles(state, smoke_density, u, v, numX, numY, grid_width, obs_array):

    # Reset inner grid to fluid
    for i in range(1, numX - 1):
        for j in range(1, numY - 1):
            state[i * numY + j] = 1.0

    # Carve out all obstacles in the array
    for obs_idx in range(len(obs_array)):
        obsX, obsY, obsR = obs_array[obs_idx]
        obsR_sq = obsR**2

        for i in range(1, numX - 1):
            for j in range(1, numY - 1):
                dx = (i + 0.5) * grid_width - obsX
                dy = (j + 0.5) * grid_width - obsY

                if dx**2 + dy**2 < obsR_sq:
                    state[i * numY + j] = 0.0  # Mark cell as solid
                    smoke_density[i * numY + j] = 1.0  # Clear smoke inside solid

                    # Set velocity to 0 inside solid and at boundaries to prevent fluid from flowing through obstacles
                    u[i * numY + j] = 0.0
                    u[(i + 1) * numY + j] = 0.0
                    v[i * numY + j] = 0.0
                    v[i * numY + j + 1] = 0.0
