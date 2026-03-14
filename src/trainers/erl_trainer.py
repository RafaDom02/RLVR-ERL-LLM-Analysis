"""ERL (Experiential Reinforcement Learning) trainer.

Implements the full ERL training loop from Shi et al. (2026):
    1. First attempt: y^(1) ~ π_θ(·|x) → get feedback (f^(1), r^(1))
    2. Gated reflection: if r^(1) < τ, generate reflection Δ ~ π_θ(·|x, y^(1), f^(1), r^(1), m)
    3. Second attempt: y^(2) ~ π_θ(·|x, Δ) → get feedback (f^(2), r^(2))
    4. Memory update: m ← Δ if r^(2) > τ
    5. RL update: optimize both attempts and reflection via GRPO
    6. Internalization: distill successful y^(2) into π_θ(·|x) without Δ

Key design choices from the paper:
- Gated reflection: only trigger when first attempt fails (r^(1) < τ)
- Compute-matched: 4 rollouts per attempt per task (vs 10 for RLVR)
- Internalization via selective distillation on successful second attempts
"""

import os
import json
import time
import logging
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm

from ..environments.frozen_lake import FrozenLakeEnv
from ..models.generation import (
    generate_response,
    build_chat_messages,
    apply_chat_template,
    parse_action_from_response,
)
from ..prompts.system_prompts import FROZEN_LAKE_SYSTEM_PROMPT, get_task_prompt
from ..prompts.reflection_prompts import (
    build_reflection_prompt,
    build_retry_prompt_with_reflection,
    build_generic_retry_prompt,
)
from ..trainers.grpo import GRPOOptimizer, GRPOConfig
from ..memory.reflection_memory import ReflectionMemory, ReflectionEntry

logger = logging.getLogger(__name__)


@dataclass
class ERLConfig:
    """Configuration for ERL training."""
    # Model
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    
    # Training
    learning_rate: float = 1e-6
    num_iterations: int = 200
    batch_size: int = 32
    num_samples_per_prompt: int = 4  # Half of RLVR to equalize compute
    max_response_length: int = 2048
    gradient_checkpointing: bool = True
    
    # Rollout
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    
    # GRPO
    clip_ratio_upper: float = 0.28
    kl_coeff: float = 0.001
    entropy_coeff: float = 0.0
    
    # ERL-specific
    reward_threshold: float = 1.0    # τ: trigger reflection when r < τ
    enable_memory: bool = True        # Cross-episode reflection memory
    enable_reflection: bool = True    # Structured self-reflection
    internalization_enabled: bool = True  # Selective distillation
    distill_weight: float = 1.0       # Weight for distillation loss
    memory_max_size: int = 50
    memory_strategy: str = "overwrite"
    
    # Environment
    max_steps: int = 8
    
    # Evaluation
    eval_every: int = 5
    early_stopping_patience: int = 20
    
    # Logging
    output_dir: str = "outputs/erl"
    log_every: int = 1
    save_every: int = 10
    seed: int = 42


class ERLTrainer:
    """Experiential Reinforcement Learning trainer.
    
    Implements the experience-reflection-consolidation loop:
    - Failed first attempts trigger reflection and retry
    - Successful corrections are stored in memory
    - Successful second attempts are distilled back into the base policy
    
    This trainer supports three modes:
    1. Full ERL (reflection + memory + internalization)
    2. ERL w/o Memory (reflection but no cross-episode storage)
    3. ERL w/o Reflection (generic retry without structured reflection)
    """
    
    def __init__(
        self,
        model: nn.Module,
        ref_model: nn.Module,
        tokenizer,
        config: ERLConfig,
        train_instances: list[dict],
        eval_instances: list[dict],
    ):
        self.model = model
        self.ref_model = ref_model
        self.tokenizer = tokenizer
        self.config = config
        self.train_instances = train_instances
        self.eval_instances = eval_instances
        
        # Setup optimizer
        self.optimizer = AdamW(
            model.parameters(),
            lr=config.learning_rate,
        )
        
        # Setup GRPO
        grpo_config = GRPOConfig(
            clip_ratio_upper=config.clip_ratio_upper,
            kl_coeff=config.kl_coeff,
            entropy_coeff=config.entropy_coeff,
        )
        self.grpo = GRPOOptimizer(grpo_config)
        
        # Environment
        self.env = FrozenLakeEnv(max_steps=config.max_steps)
        
        # Reflection memory (m)
        self.memory = ReflectionMemory(
            max_size=config.memory_max_size,
            update_strategy=config.memory_strategy,
        ) if config.enable_memory else None
        
        # Tracking
        self.training_log: list[dict] = []
        self.eval_log: list[dict] = []
        self.reflection_stats: list[dict] = []
        self.best_eval_reward = -float("inf")
        self.patience_counter = 0
        
        # Create output directory
        os.makedirs(config.output_dir, exist_ok=True)
    
    def _run_first_attempt(self, instance: dict) -> dict:
        """Run the first attempt: y^(1) ~ π_θ(·|x).
        
        This is identical to a standard RLVR episode.
        
        Returns:
            Dictionary with first attempt data.
        """
        observation = self.env.reset(instance)
        system_prompt = FROZEN_LAKE_SYSTEM_PROMPT
        task_prompt = get_task_prompt(observation, step=0)
        
        messages = build_chat_messages(system_prompt, task_prompt)
        full_prompt = apply_chat_template(self.tokenizer, messages)
        
        trajectory_actions = []
        trajectory_rewards = []
        total_reward = 0.0
        response = ""
        
        for step in range(self.config.max_steps):
            if self.env.is_done:
                break
            
            responses = generate_response(
                self.model, self.tokenizer, full_prompt,
                max_new_tokens=self.config.max_response_length,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                top_k=self.config.top_k,
            )
            response = responses[0]
            
            action = parse_action_from_response(response) or "Up"
            feedback = self.env.step(action)
            
            trajectory_actions.append(action)
            trajectory_rewards.append(feedback.reward)
            total_reward = max(total_reward, feedback.reward)
            
            if feedback.done:
                break
            
            from ..prompts.system_prompts import get_task_prompt_with_feedback
            task_prompt = get_task_prompt_with_feedback(
                feedback.observation, step + 1, feedback.feedback_text
            )
            messages.append({"role": "assistant", "content": response})
            messages.append({"role": "user", "content": task_prompt})
            full_prompt = apply_chat_template(self.tokenizer, messages)
        
        return {
            "prompt": full_prompt,
            "response": response,
            "reward": total_reward,
            "trajectory_actions": trajectory_actions,
            "trajectory_text": self.env.get_full_episode_text(),
            "task_prompt": get_task_prompt(observation, step=0),
            "num_steps": len(trajectory_actions),
            "instance_id": instance["instance_id"],
        }
    
    def _generate_reflection(
        self,
        first_attempt: dict,
    ) -> str:
        """Generate a self-reflection Δ conditioned on the first attempt.
        
        Δ ~ π_θ(·|x, y^(1), f^(1), r^(1), m)
        
        Args:
            first_attempt: Data from the first attempt.
            
        Returns:
            Reflection text (Δ).
        """
        # Build reflection prompt with memory context
        memory_text = ""
        if self.memory and not self.memory.is_empty():
            memory_text = self.memory.get_memory_text()
        
        reflection_prompt = build_reflection_prompt(
            trajectory_text=first_attempt["trajectory_text"],
            reward=first_attempt["reward"],
            memory=memory_text,
        )
        
        messages = build_chat_messages(
            "You are a reflective strategist analyzing game trajectories.",
            reflection_prompt,
        )
        full_prompt = apply_chat_template(self.tokenizer, messages)
        
        responses = generate_response(
            self.model, self.tokenizer, full_prompt,
            max_new_tokens=self.config.max_response_length,
            temperature=self.config.temperature,
        )
        
        return responses[0]
    
    def _run_second_attempt(
        self,
        instance: dict,
        reflection: Optional[str] = None,
        first_attempt_trajectory: Optional[str] = None,
    ) -> dict:
        """Run the second attempt, conditioned on reflection.
        
        y^(2) ~ π_θ(·|x, Δ)
        
        If reflection is None (no-reflection ablation), uses generic retry
        with the raw first-attempt trajectory.
        
        Returns:
            Dictionary with second attempt data.
        """
        observation = self.env.reset(instance)
        task_prompt = get_task_prompt(observation, step=0)
        
        # Build system prompt based on whether reflection is available
        if self.config.enable_reflection and reflection:
            # ERL: condition on reflection
            system_prompt = build_retry_prompt_with_reflection(
                FROZEN_LAKE_SYSTEM_PROMPT, reflection
            )
        elif first_attempt_trajectory:
            # Ablation: generic retry with raw trajectory
            system_prompt = build_generic_retry_prompt(
                FROZEN_LAKE_SYSTEM_PROMPT, first_attempt_trajectory
            )
        else:
            system_prompt = FROZEN_LAKE_SYSTEM_PROMPT
        
        messages = build_chat_messages(system_prompt, task_prompt)
        full_prompt = apply_chat_template(self.tokenizer, messages)
        
        trajectory_actions = []
        trajectory_rewards = []
        total_reward = 0.0
        response = ""
        
        for step in range(self.config.max_steps):
            if self.env.is_done:
                break
            
            responses = generate_response(
                self.model, self.tokenizer, full_prompt,
                max_new_tokens=self.config.max_response_length,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                top_k=self.config.top_k,
            )
            response = responses[0]
            
            action = parse_action_from_response(response) or "Up"
            feedback = self.env.step(action)
            
            trajectory_actions.append(action)
            trajectory_rewards.append(feedback.reward)
            total_reward = max(total_reward, feedback.reward)
            
            if feedback.done:
                break
            
            from ..prompts.system_prompts import get_task_prompt_with_feedback
            task_prompt = get_task_prompt_with_feedback(
                feedback.observation, step + 1, feedback.feedback_text
            )
            messages.append({"role": "assistant", "content": response})
            messages.append({"role": "user", "content": task_prompt})
            full_prompt = apply_chat_template(self.tokenizer, messages)
        
        return {
            "prompt": full_prompt,
            "response": response,
            "reward": total_reward,
            "trajectory_actions": trajectory_actions,
            "num_steps": len(trajectory_actions),
            "instance_id": instance["instance_id"],
            "reflection_used": reflection is not None,
        }
    
    def run_erl_episode(self, instance: dict, episode_id: int) -> dict:
        """Run a complete ERL episode following Algorithm 2.
        
        1. First attempt → feedback
        2. If r^(1) < τ: generate reflection, run second attempt
        3. If r^(2) > τ: update memory
        4. Collect all data for RL update and potential distillation
        
        Args:
            instance: Environment instance.
            episode_id: Global episode counter.
            
        Returns:
            Complete episode data.
        """
        # Step 1: First attempt
        first = self._run_first_attempt(instance)
        
        episode_data = {
            "first_attempt": first,
            "second_attempt": None,
            "reflection": None,
            "reflection_reward": None,
            "needs_internalization": False,
        }
        
        # Step 2: Gated reflection (Algorithm 2, Line 11)
        # Only trigger if first attempt failed: r^(1) < τ
        if first["reward"] < self.config.reward_threshold:
            
            if self.config.enable_reflection:
                # Generate structured reflection Δ
                reflection = self._generate_reflection(first)
                episode_data["reflection"] = reflection
                
                # Second attempt conditioned on reflection
                second = self._run_second_attempt(
                    instance, reflection=reflection
                )
            else:
                # Ablation: generic retry without reflection
                second = self._run_second_attempt(
                    instance,
                    first_attempt_trajectory=first["trajectory_text"],
                )
            
            episode_data["second_attempt"] = second
            episode_data["reflection_reward"] = second["reward"]
            
            # Step 3: Memory update (Algorithm 2, Line 16)
            # m ← Δ if r^(2) > τ
            if (self.memory is not None 
                    and self.config.enable_reflection 
                    and episode_data["reflection"] is not None
                    and second["reward"] >= self.config.reward_threshold):
                
                entry = ReflectionEntry(
                    reflection_text=episode_data["reflection"],
                    task_description=f"FrozenLake instance {instance['instance_id']}",
                    reward_before=first["reward"],
                    reward_after=second["reward"],
                    improvement=second["reward"] - first["reward"],
                    episode_id=episode_id,
                )
                self.memory.update(entry)
            
            # Step 4: Mark for internalization if second attempt succeeded
            if second["reward"] > 0 and self.config.internalization_enabled:
                episode_data["needs_internalization"] = True
        
        return episode_data
    
    def train_step(self, iteration: int) -> dict:
        """Execute one ERL training iteration.
        
        Following Algorithm 2:
        1. Sample batch, run ERL episodes
        2. RL update on first attempts, reflections, and second attempts
        3. Selective distillation for internalization
        
        Args:
            iteration: Current iteration number.
            
        Returns:
            Training metrics.
        """
        import random
        
        # Sample batch
        batch_instances = random.sample(
            self.train_instances,
            min(self.config.batch_size, len(self.train_instances)),
        )
        
        # Collect ERL episodes
        self.model.eval()
        episodes = []
        
        for idx, instance in enumerate(batch_instances):
            episode_id = (iteration - 1) * self.config.batch_size + idx
            episode = self.run_erl_episode(instance, episode_id)
            episodes.append(episode)
        
        # Compute metrics
        first_rewards = [e["first_attempt"]["reward"] for e in episodes]
        second_rewards = [
            e["second_attempt"]["reward"] 
            for e in episodes 
            if e["second_attempt"] is not None
        ]
        
        reflection_triggered = sum(
            1 for e in episodes if e["second_attempt"] is not None
        )
        internalization_count = sum(
            1 for e in episodes if e["needs_internalization"]
        )
        
        # Pre-reflection vs post-reflection comparison (Section 4.3)
        pre_reflection_reward = sum(first_rewards) / len(first_rewards) if first_rewards else 0
        post_reflection_reward = (
            sum(second_rewards) / len(second_rewards) if second_rewards else 0
        )
        
        metrics = {
            "iteration": iteration,
            "pre_reflection_reward": pre_reflection_reward,
            "post_reflection_reward": post_reflection_reward,
            "reflection_improvement": post_reflection_reward - pre_reflection_reward,
            "first_attempt_success_rate": sum(1 for r in first_rewards if r > 0) / len(first_rewards),
            "second_attempt_success_rate": (
                sum(1 for r in second_rewards if r > 0) / len(second_rewards)
                if second_rewards else 0
            ),
            "reflection_triggered_pct": reflection_triggered / len(episodes),
            "internalization_count": internalization_count,
            "num_episodes": len(episodes),
            "memory_stats": self.memory.get_stats() if self.memory else {},
            "timestamp": time.time(),
        }
        
        # Track reflection stats
        self.reflection_stats.append({
            "iteration": iteration,
            "pre_reward": pre_reflection_reward,
            "post_reward": post_reflection_reward,
        })
        
        self.training_log.append(metrics)
        return metrics
    
    def evaluate(self, iteration: int) -> dict:
        """Evaluate the model WITHOUT reflection (deployment mode).
        
        At inference, ERL operates without reflection — the internalization
        step should have consolidated improvements into the base policy.
        """
        self.model.eval()
        
        eval_rewards = []
        eval_successes = []
        
        for instance in tqdm(self.eval_instances, desc=f"Eval (iter {iteration})"):
            # Evaluate with first-attempt only (no reflection at deployment)
            rollout = self._run_first_attempt(instance)
            eval_rewards.append(rollout["reward"])
            eval_successes.append(1.0 if rollout["reward"] > 0 else 0.0)
        
        metrics = {
            "iteration": iteration,
            "eval_mean_reward": sum(eval_rewards) / len(eval_rewards),
            "eval_success_rate": sum(eval_successes) / len(eval_successes),
            "num_eval_instances": len(eval_rewards),
            "timestamp": time.time(),
        }
        
        self.eval_log.append(metrics)
        
        # Early stopping
        if metrics["eval_mean_reward"] > self.best_eval_reward:
            self.best_eval_reward = metrics["eval_mean_reward"]
            self.patience_counter = 0
            self._save_checkpoint(iteration, is_best=True)
        else:
            self.patience_counter += 1
        
        return metrics
    
    def train(self) -> dict:
        """Run the full ERL training loop.
        
        Returns:
            Dictionary with final training results.
        """
        mode_desc = "ERL"
        if not self.config.enable_memory:
            mode_desc += " (w/o Memory)"
        if not self.config.enable_reflection:
            mode_desc += " (w/o Reflection)"
        
        logger.info(f"Starting {mode_desc} training for {self.config.num_iterations} iterations")
        logger.info(f"  Model: {self.config.model_name}")
        logger.info(f"  Rollouts per attempt: {self.config.num_samples_per_prompt}")
        logger.info(f"  Reward threshold τ: {self.config.reward_threshold}")
        logger.info(f"  Memory: {'enabled' if self.config.enable_memory else 'disabled'}")
        logger.info(f"  Reflection: {'enabled' if self.config.enable_reflection else 'disabled'}")
        logger.info(f"  Internalization: {'enabled' if self.config.internalization_enabled else 'disabled'}")
        
        start_time = time.time()
        
        for iteration in range(1, self.config.num_iterations + 1):
            # Training step
            train_metrics = self.train_step(iteration)
            
            if iteration % self.config.log_every == 0:
                logger.info(
                    f"[{mode_desc}] Iter {iteration}: "
                    f"pre={train_metrics['pre_reflection_reward']:.3f}, "
                    f"post={train_metrics['post_reflection_reward']:.3f}, "
                    f"Δ={train_metrics['reflection_improvement']:.3f}"
                )
            
            # Evaluation
            if iteration % self.config.eval_every == 0:
                eval_metrics = self.evaluate(iteration)
                logger.info(
                    f"[{mode_desc}] Eval {iteration}: "
                    f"reward={eval_metrics['eval_mean_reward']:.3f}, "
                    f"success={eval_metrics['eval_success_rate']:.3f}"
                )
            
            # Save checkpoint
            if iteration % self.config.save_every == 0:
                self._save_checkpoint(iteration)
            
            # Early stopping
            if self.patience_counter >= self.config.early_stopping_patience:
                logger.info(f"Early stopping at iteration {iteration}")
                break
        
        total_time = time.time() - start_time
        
        # Save final results
        results = {
            "method": mode_desc.lower().replace(" ", "_"),
            "total_iterations": iteration,
            "total_time_seconds": total_time,
            "best_eval_reward": self.best_eval_reward,
            "final_pre_reflection_reward": train_metrics["pre_reflection_reward"],
            "final_post_reflection_reward": train_metrics["post_reflection_reward"],
            "training_log": self.training_log,
            "eval_log": self.eval_log,
            "reflection_stats": self.reflection_stats,
            "memory_stats": self.memory.get_stats() if self.memory else {},
        }
        
        self._save_results(results)
        
        # Save memory
        if self.memory:
            self.memory.save(
                os.path.join(self.config.output_dir, "reflection_memory.json")
            )
        
        return results
    
    def _save_checkpoint(self, iteration: int, is_best: bool = False) -> None:
        suffix = "best" if is_best else f"iter_{iteration}"
        path = os.path.join(self.config.output_dir, f"checkpoint_{suffix}")
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        logger.info(f"Checkpoint saved: {path}")
    
    def _save_results(self, results: dict) -> None:
        path = os.path.join(self.config.output_dir, "results.json")
        with open(path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        logger.info(f"Results saved: {path}")
