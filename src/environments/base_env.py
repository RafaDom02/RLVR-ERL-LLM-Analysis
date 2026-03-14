"""Abstract base class for text-based environments."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class EnvFeedback:
    """Structured feedback from an environment step."""
    observation: str        # Current state as text
    feedback_text: str      # Human-readable feedback message
    reward: float           # Scalar reward (0.0 or 1.0 for sparse)
    done: bool              # Whether the episode has ended
    info: dict              # Additional info (step count, etc.)


class BaseEnvironment(ABC):
    """Abstract interface for text-based RL environments.
    
    All environments expose state as text and accept text actions,
    following the paradigm from the ERL paper where LLMs interact
    with environments purely through natural language.
    """
    
    def __init__(self, max_steps: int = 8):
        self.max_steps = max_steps
        self.current_step = 0
        self._done = False
    
    @abstractmethod
    def reset(self, instance: Optional[dict] = None) -> str:
        """Reset the environment and return the initial observation as text.
        
        Args:
            instance: Optional pre-generated instance configuration.
            
        Returns:
            Text representation of the initial state.
        """
        pass
    
    @abstractmethod
    def step(self, action: str) -> EnvFeedback:
        """Execute an action and return structured feedback.
        
        Args:
            action: Text action from the LLM (e.g., "Up", "Down", etc.)
            
        Returns:
            EnvFeedback with observation, feedback, reward, and done flag.
        """
        pass
    
    @abstractmethod
    def get_action_space(self) -> list[str]:
        """Return the list of valid action strings."""
        pass
    
    @abstractmethod
    def render(self) -> str:
        """Return text representation of current state."""
        pass
    
    @property
    def is_done(self) -> bool:
        return self._done
    
    def get_episode_info(self) -> dict:
        """Return episode-level metadata."""
        return {
            "steps_taken": self.current_step,
            "max_steps": self.max_steps,
            "done": self._done,
        }
