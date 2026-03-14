"""Utilities for procedural environment generation."""

import random
from collections import deque
from typing import Optional

import numpy as np


def generate_frozen_lake_grid(
    grid_size: int,
    frozen_prob: float,
    seed: Optional[int] = None,
) -> dict:
    """Generate a FrozenLake grid instance with guaranteed solvability.
    
    Following the paper: abstract symbols (A=agent, B=goal, C=hole, D=safe).
    
    Args:
        grid_size: Size of the n×n grid (2 to 9).
        frozen_prob: Probability of a tile being safe/frozen (0.6 to 0.85).
        seed: Random seed for reproducibility.
        
    Returns:
        Dictionary with grid configuration.
    """
    if seed is not None:
        rng = random.Random(seed)
        np_rng = np.random.RandomState(seed)
    else:
        rng = random.Random()
        np_rng = np.random.RandomState()
    
    max_attempts = 1000
    
    for _ in range(max_attempts):
        # Random start and goal positions (distinct)
        all_positions = [(r, c) for r in range(grid_size) for c in range(grid_size)]
        start_pos, goal_pos = rng.sample(all_positions, 2)
        
        # Generate grid: each non-special tile is frozen or hole
        grid = []
        for r in range(grid_size):
            row = []
            for c in range(grid_size):
                pos = (r, c)
                if pos == start_pos:
                    row.append("A")  # Agent
                elif pos == goal_pos:
                    row.append("B")  # Goal
                elif np_rng.random() < frozen_prob:
                    row.append("D")  # Safe frozen tile
                else:
                    row.append("C")  # Hole
            grid.append(row)
        
        # Verify solvability with BFS
        if _is_solvable(grid, start_pos, goal_pos, grid_size):
            return {
                "grid": grid,
                "grid_size": grid_size,
                "start_pos": start_pos,
                "goal_pos": goal_pos,
                "frozen_prob": frozen_prob,
            }
    
    # Fallback: create a trivially solvable grid
    grid = [["D"] * grid_size for _ in range(grid_size)]
    start_pos = (0, 0)
    goal_pos = (grid_size - 1, grid_size - 1)
    grid[start_pos[0]][start_pos[1]] = "A"
    grid[goal_pos[0]][goal_pos[1]] = "B"
    
    return {
        "grid": grid,
        "grid_size": grid_size,
        "start_pos": start_pos,
        "goal_pos": goal_pos,
        "frozen_prob": frozen_prob,
    }


def _is_solvable(
    grid: list[list[str]],
    start: tuple[int, int],
    goal: tuple[int, int],
    grid_size: int,
) -> bool:
    """BFS check for path existence from start to goal avoiding holes."""
    visited = set()
    queue = deque([start])
    visited.add(start)
    
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    
    while queue:
        r, c = queue.popleft()
        if (r, c) == goal:
            return True
        
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if (0 <= nr < grid_size and 0 <= nc < grid_size 
                    and (nr, nc) not in visited
                    and grid[nr][nc] != "C"):
                visited.add((nr, nc))
                queue.append((nr, nc))
    
    return False


def grid_to_text(grid: list[list[str]]) -> str:
    """Convert a grid to its text representation.
    
    Produces the format used in the paper:
        D    D    C    D
        A    D    D    C
        D    C    D    D
        D    D    B    D
    """
    return "\n".join("    ".join(row) for row in grid)


def generate_dataset(
    num_instances: int,
    grid_size_min: int = 2,
    grid_size_max: int = 9,
    frozen_prob_min: float = 0.6,
    frozen_prob_max: float = 0.85,
    base_seed: int = 42,
) -> list[dict]:
    """Generate a dataset of FrozenLake instances.
    
    Args:
        num_instances: Number of instances to generate.
        grid_size_min: Minimum grid size.
        grid_size_max: Maximum grid size.
        frozen_prob_min: Minimum frozen probability.
        frozen_prob_max: Maximum frozen probability.
        base_seed: Base seed for reproducibility.
        
    Returns:
        List of instance configurations.
    """
    rng = random.Random(base_seed)
    instances = []
    
    for i in range(num_instances):
        grid_size = rng.randint(grid_size_min, grid_size_max)
        frozen_prob = rng.uniform(frozen_prob_min, frozen_prob_max)
        seed = base_seed + i
        
        instance = generate_frozen_lake_grid(grid_size, frozen_prob, seed=seed)
        instance["instance_id"] = i
        instances.append(instance)
    
    return instances
