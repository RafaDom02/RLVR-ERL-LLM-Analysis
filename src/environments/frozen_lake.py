"""FrozenLake grid environment for LLM agents.

Implements the FrozenLake environment from the ERL paper (Shi et al., 2026),
where an agent navigates a grid using abstract symbols:
    A = agent position
    B = goal tile
    C = hole (terminal failure)
    D = safe frozen tile

The agent receives sparse rewards: +1 for reaching the goal, 0 otherwise.
No game rules are provided — the model must infer dynamics through interaction.
"""

import copy
from typing import Optional

from .base_env import BaseEnvironment, EnvFeedback
from .env_utils import generate_frozen_lake_grid, grid_to_text


# Action mapping
ACTION_MAP = {
    "up": (-1, 0),
    "down": (1, 0),
    "left": (0, -1),
    "right": (0, 1),
}


class FrozenLakeEnv(BaseEnvironment):
    """Text-based FrozenLake environment for LLM training.
    
    Following the paper's design:
    - Abstract symbols (A, B, C, D) to avoid pretrained priors
    - Sparse reward (0 or 1)
    - Deterministic transitions
    - Textual feedback after each action
    """
    
    def __init__(
        self,
        max_steps: int = 8,
        grid_size_min: int = 2,
        grid_size_max: int = 9,
        frozen_prob_min: float = 0.6,
        frozen_prob_max: float = 0.85,
    ):
        super().__init__(max_steps=max_steps)
        self.grid_size_min = grid_size_min
        self.grid_size_max = grid_size_max
        self.frozen_prob_min = frozen_prob_min
        self.frozen_prob_max = frozen_prob_max
        
        # State
        self.grid: list[list[str]] = []
        self.agent_pos: tuple[int, int] = (0, 0)
        self.goal_pos: tuple[int, int] = (0, 0)
        self.grid_size: int = 0
        self.trajectory: list[dict] = []
    
    def reset(self, instance: Optional[dict] = None) -> str:
        """Reset environment with optional pre-generated instance."""
        self.current_step = 0
        self._done = False
        self.trajectory = []
        
        if instance is not None:
            self.grid = copy.deepcopy(instance["grid"])
            self.grid_size = instance["grid_size"]
            self.agent_pos = tuple(instance["start_pos"])
            self.goal_pos = tuple(instance["goal_pos"])
        else:
            import random
            grid_size = random.randint(self.grid_size_min, self.grid_size_max)
            frozen_prob = random.uniform(self.frozen_prob_min, self.frozen_prob_max)
            instance = generate_frozen_lake_grid(grid_size, frozen_prob)
            self.grid = instance["grid"]
            self.grid_size = instance["grid_size"]
            self.agent_pos = instance["start_pos"]
            self.goal_pos = instance["goal_pos"]
        
        return self.render()
    
    def step(self, action: str) -> EnvFeedback:
        """Execute an action and return feedback.
        
        Feedback messages follow the paper exactly:
        - "The agent reached the goal" → reward 1.0, done
        - "The agent fell into the hole" → reward 0.0, done
        - "Hit the max step limit" → reward 0.0, done
        - "No valid actions were recorded." → reward 0.0, continue
        """
        if self._done:
            return EnvFeedback(
                observation=self.render(),
                feedback_text="Episode already ended.",
                reward=0.0,
                done=True,
                info=self.get_episode_info(),
            )
        
        self.current_step += 1
        action_lower = action.strip().lower()
        
        # Parse action
        if action_lower not in ACTION_MAP:
            feedback = self._handle_invalid_action()
        else:
            dr, dc = ACTION_MAP[action_lower]
            new_r = self.agent_pos[0] + dr
            new_c = self.agent_pos[1] + dc
            
            # Check bounds
            if not (0 <= new_r < self.grid_size and 0 <= new_c < self.grid_size):
                feedback = self._handle_invalid_action()
            else:
                # Move agent
                old_r, old_c = self.agent_pos
                self.grid[old_r][old_c] = "D"  # Restore to safe tile
                
                new_tile = self.grid[new_r][new_c]
                self.agent_pos = (new_r, new_c)
                
                if (new_r, new_c) == self.goal_pos:
                    # Reached goal
                    self.grid[new_r][new_c] = "A"
                    self._done = True
                    feedback = EnvFeedback(
                        observation=self.render(),
                        feedback_text="The agent reached the goal",
                        reward=1.0,
                        done=True,
                        info=self.get_episode_info(),
                    )
                elif new_tile == "C":
                    # Fell in hole
                    self.grid[new_r][new_c] = "A"
                    self._done = True
                    feedback = EnvFeedback(
                        observation=self.render(),
                        feedback_text="The agent fell into the hole",
                        reward=0.0,
                        done=True,
                        info=self.get_episode_info(),
                    )
                else:
                    # Valid move, continue
                    self.grid[new_r][new_c] = "A"
                    feedback = self._check_step_limit()
        
        # Check max steps
        if not self._done and self.current_step >= self.max_steps:
            self._done = True
            feedback = EnvFeedback(
                observation=self.render(),
                feedback_text="Hit the max step limit",
                reward=0.0,
                done=True,
                info=self.get_episode_info(),
            )
        
        # Record trajectory
        self.trajectory.append({
            "step": self.current_step,
            "action": action,
            "feedback": feedback.feedback_text,
            "reward": feedback.reward,
            "done": feedback.done,
        })
        
        return feedback
    
    def _handle_invalid_action(self) -> EnvFeedback:
        """Handle invalid or boundary-hitting actions."""
        return EnvFeedback(
            observation=self.render(),
            feedback_text="No valid actions were recorded.",
            reward=0.0,
            done=False,
            info=self.get_episode_info(),
        )
    
    def _check_step_limit(self) -> EnvFeedback:
        """Return feedback for a valid non-terminal step."""
        return EnvFeedback(
            observation=self.render(),
            feedback_text="You have not achieved the goal yet. Please give the next action.",
            reward=0.0,
            done=False,
            info=self.get_episode_info(),
        )
    
    def get_action_space(self) -> list[str]:
        return ["Up", "Down", "Left", "Right"]
    
    def render(self) -> str:
        return grid_to_text(self.grid)
    
    def get_trajectory_text(self) -> str:
        """Get the full interaction trajectory as text for reflection."""
        lines = [f"Initial Observation:\n{self.trajectory[0]['action'] if self.trajectory else self.render()}"]
        for step in self.trajectory:
            lines.append(f"\nAction {step['step']}: {step['action']}")
            lines.append(f"Feedback: {step['feedback']}")
        return "\n".join(lines)
    
    def get_full_episode_text(self) -> str:
        """Get the complete episode including grid states for ERL reflection context."""
        text_parts = [f"Grid ({self.grid_size}x{self.grid_size}):"]
        text_parts.append(self.render())
        text_parts.append(f"\nTotal steps: {self.current_step}/{self.max_steps}")
        if self.trajectory:
            final = self.trajectory[-1]
            text_parts.append(f"Final feedback: {final['feedback']}")
            text_parts.append(f"Reward: {final['reward']}")
        return "\n".join(text_parts)
