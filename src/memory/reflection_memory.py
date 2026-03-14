"""Cross-episode reflection memory for ERL.

Implements the reflection memory (m) from the ERL paper that stores
successful reflections for reuse in future episodes. This enables
corrective knowledge to accumulate across training episodes.

From Algorithm 1/2:
    m ← Δ if r^(2) > τ
"""

from dataclasses import dataclass, field
from typing import Optional
import json
import os


@dataclass
class ReflectionEntry:
    """A stored reflection from a successful episode."""
    reflection_text: str       # The reflection Δ that led to improvement
    task_description: str      # Brief description of the task context
    reward_before: float       # r^(1) - reward of first attempt
    reward_after: float        # r^(2) - reward of second attempt
    improvement: float         # r^(2) - r^(1)
    episode_id: int            # Training episode number
    
    def to_dict(self) -> dict:
        return {
            "reflection_text": self.reflection_text,
            "task_description": self.task_description,
            "reward_before": self.reward_before,
            "reward_after": self.reward_after,
            "improvement": self.improvement,
            "episode_id": self.episode_id,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "ReflectionEntry":
        return cls(**data)


class ReflectionMemory:
    """Cross-episode reflection memory store.
    
    The ERL paper uses a simple overwrite strategy for memory (m ← Δ),
    but we provide a slightly richer implementation that can store
    multiple reflections and select the most relevant ones.
    
    Memory is provided to the model as part of the reflection prompt context,
    allowing it to build on previously successful corrective patterns.
    """
    
    def __init__(
        self,
        max_size: int = 50,
        update_strategy: str = "overwrite",
    ):
        """Initialize reflection memory.
        
        Args:
            max_size: Maximum number of reflections to store.
            update_strategy: "overwrite" (paper default) or "fifo" or "best".
        """
        self.max_size = max_size
        self.update_strategy = update_strategy
        self.entries: list[ReflectionEntry] = []
        self._current_text: str = ""  # For simple overwrite mode
    
    def update(self, entry: ReflectionEntry) -> None:
        """Store a successful reflection in memory.
        
        Following Algorithm 1: m ← Δ if r^(2) > τ
        
        Args:
            entry: The reflection entry to store.
        """
        if self.update_strategy == "overwrite":
            # Paper default: simple overwrite
            self._current_text = entry.reflection_text
            self.entries = [entry]
            
        elif self.update_strategy == "fifo":
            # FIFO queue
            self.entries.append(entry)
            if len(self.entries) > self.max_size:
                self.entries.pop(0)
                
        elif self.update_strategy == "best":
            # Keep the best reflections by improvement
            self.entries.append(entry)
            if len(self.entries) > self.max_size:
                self.entries.sort(key=lambda e: e.improvement, reverse=True)
                self.entries = self.entries[:self.max_size]
    
    def get_memory_text(self, max_entries: int = 5) -> str:
        """Get the stored reflection memory as text for prompt injection.
        
        This text is injected into the reflection prompt as context (m)
        so the model can build on previously successful corrections.
        
        Args:
            max_entries: Maximum number of entries to include.
            
        Returns:
            Formatted memory text string.
        """
        if self.update_strategy == "overwrite":
            return self._current_text
        
        if not self.entries:
            return ""
        
        # Select most recent entries
        selected = self.entries[-max_entries:]
        
        parts = []
        for i, entry in enumerate(selected, 1):
            parts.append(
                f"--- Reflection {i} (improvement: {entry.improvement:.2f}) ---\n"
                f"{entry.reflection_text}"
            )
        
        return "\n\n".join(parts)
    
    def is_empty(self) -> bool:
        return len(self.entries) == 0
    
    def clear(self) -> None:
        self.entries = []
        self._current_text = ""
    
    def save(self, path: str) -> None:
        """Save memory to a JSON file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = {
            "max_size": self.max_size,
            "update_strategy": self.update_strategy,
            "current_text": self._current_text,
            "entries": [e.to_dict() for e in self.entries],
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> "ReflectionMemory":
        """Load memory from a JSON file."""
        with open(path) as f:
            data = json.load(f)
        
        memory = cls(
            max_size=data["max_size"],
            update_strategy=data["update_strategy"],
        )
        memory._current_text = data.get("current_text", "")
        memory.entries = [ReflectionEntry.from_dict(e) for e in data["entries"]]
        
        return memory
    
    def get_stats(self) -> dict:
        """Return statistics about the stored reflections."""
        if not self.entries:
            return {"count": 0}
        
        improvements = [e.improvement for e in self.entries]
        return {
            "count": len(self.entries),
            "mean_improvement": sum(improvements) / len(improvements),
            "max_improvement": max(improvements),
            "total_episodes_stored": len(set(e.episode_id for e in self.entries)),
        }
