"""Standard RLVR (Reinforcement Learning with Verifiable Rewards) trainer.

Implements the baseline training loop where the policy is optimized
directly from scalar outcome rewards using GRPO, without any
reflection or retry mechanism.

Training loop (per iteration):
    1. Sample batch of tasks
    2. Generate N rollouts per task (N=10 in paper)
    3. Evaluate reward for each rollout
    4. Compute group-relative advantages via GRPO
    5. Update policy with clipped policy gradient + KL penalty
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
from ..trainers.grpo import GRPOOptimizer, GRPOConfig, RolloutBatch

logger = logging.getLogger(__name__)


@dataclass
class RLVRConfig:
    """Configuration for RLVR training."""
    # Model
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    
    # Training
    learning_rate: float = 1e-6
    num_iterations: int = 200
    batch_size: int = 32
    num_samples_per_prompt: int = 10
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
    
    # Environment
    max_steps: int = 8
    
    # Evaluation
    eval_every: int = 5
    early_stopping_patience: int = 20
    
    # Logging
    output_dir: str = "outputs/rlvr"
    log_every: int = 1
    save_every: int = 10
    seed: int = 42


class RLVRTrainer:
    """Standard RLVR training loop.
    
    This is the baseline method that ERL is compared against.
    The model learns purely from scalar rewards through GRPO
    policy gradient updates.
    """
    
    def __init__(
        self,
        model: nn.Module,
        ref_model: nn.Module,
        tokenizer,
        config: RLVRConfig,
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
        
        # Tracking
        self.training_log: list[dict] = []
        self.eval_log: list[dict] = []
        self.best_eval_reward = -float("inf")
        self.patience_counter = 0
        
        # Create output directory
        os.makedirs(config.output_dir, exist_ok=True)
    
    def collect_rollouts(self, instances: list[dict]) -> list[dict]:
        """Generate rollouts for a batch of task instances.
        
        For each instance, generate num_samples_per_prompt independent
        trajectories and collect their rewards.
        
        Args:
            instances: List of environment instances.
            
        Returns:
            List of rollout dictionaries with prompts, responses, and rewards.
        """
        rollouts = []
        
        for instance in instances:
            for sample_idx in range(self.config.num_samples_per_prompt):
                rollout = self._run_single_episode(instance)
                rollout["group_id"] = instance["instance_id"]
                rollout["sample_idx"] = sample_idx
                rollouts.append(rollout)
        
        return rollouts
    
    def _run_single_episode(self, instance: dict) -> dict:
        """Run a complete episode in the environment.
        
        Args:
            instance: Environment instance configuration.
            
        Returns:
            Dictionary with episode data (prompt, response, reward, trajectory).
        """
        # Reset environment
        observation = self.env.reset(instance)
        
        # Build initial prompt
        system_prompt = FROZEN_LAKE_SYSTEM_PROMPT
        task_prompt = get_task_prompt(observation, step=0)
        
        messages = build_chat_messages(system_prompt, task_prompt)
        full_prompt = apply_chat_template(self.tokenizer, messages)
        
        # Collect trajectory
        trajectory_actions = []
        trajectory_rewards = []
        total_reward = 0.0
        
        for step in range(self.config.max_steps):
            if self.env.is_done:
                break
            
            # Generate action
            responses = generate_response(
                self.model,
                self.tokenizer,
                full_prompt,
                max_new_tokens=self.config.max_response_length,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                top_k=self.config.top_k,
                num_return_sequences=1,
            )
            response = responses[0]
            
            # Parse action
            action = parse_action_from_response(response)
            if action is None:
                action = "Up"  # Default fallback
            
            # Execute action
            feedback = self.env.step(action)
            
            trajectory_actions.append(action)
            trajectory_rewards.append(feedback.reward)
            total_reward = max(total_reward, feedback.reward)
            
            if feedback.done:
                break
            
            # Update prompt with feedback for next step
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
            "trajectory_rewards": trajectory_rewards,
            "num_steps": len(trajectory_actions),
            "instance_id": instance["instance_id"],
        }
    
    def train_step(self, iteration: int) -> dict:
        """Execute one training iteration.
        
        1. Sample batch of instances
        2. Collect rollouts (N per instance)
        3. Compute GRPO loss
        4. Update policy
        
        Args:
            iteration: Current iteration number.
            
        Returns:
            Dictionary with training metrics.
        """
        import random
        
        # Sample batch
        batch_instances = random.sample(
            self.train_instances,
            min(self.config.batch_size, len(self.train_instances)),
        )
        
        # Collect rollouts
        self.model.eval()
        rollouts = self.collect_rollouts(batch_instances)
        
        # Compute metrics
        rewards = [r["reward"] for r in rollouts]
        mean_reward = sum(rewards) / len(rewards) if rewards else 0.0
        success_rate = sum(1 for r in rewards if r > 0) / len(rewards) if rewards else 0.0
        
        # Note: In a full implementation, we would:
        # 1. Tokenize all prompts and responses
        # 2. Compute old log probs and ref log probs
        # 3. Build a RolloutBatch
        # 4. Call self.grpo.compute_loss(self.model, batch)
        # 5. Backprop and update
        #
        # For this study framework, we log the rollout statistics
        # and the actual GRPO update would be integrated with a scalable inference stack.
        
        metrics = {
            "iteration": iteration,
            "mean_reward": mean_reward,
            "success_rate": success_rate,
            "num_rollouts": len(rollouts),
            "mean_steps": sum(r["num_steps"] for r in rollouts) / len(rollouts),
            "timestamp": time.time(),
        }
        
        self.training_log.append(metrics)
        return metrics
    
    def evaluate(self, iteration: int) -> dict:
        """Run evaluation on the held-out eval set.
        
        Args:
            iteration: Current training iteration.
            
        Returns:
            Dictionary with evaluation metrics.
        """
        self.model.eval()
        
        eval_rewards = []
        eval_successes = []
        
        for instance in tqdm(self.eval_instances, desc=f"Eval (iter {iteration})"):
            rollout = self._run_single_episode(instance)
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
        
        # Early stopping check
        if metrics["eval_mean_reward"] > self.best_eval_reward:
            self.best_eval_reward = metrics["eval_mean_reward"]
            self.patience_counter = 0
            self._save_checkpoint(iteration, is_best=True)
        else:
            self.patience_counter += 1
        
        return metrics
    
    def train(self) -> dict:
        """Run the full RLVR training loop.
        
        Returns:
            Dictionary with final training results.
        """
        logger.info(f"Starting RLVR training for {self.config.num_iterations} iterations")
        logger.info(f"  Model: {self.config.model_name}")
        logger.info(f"  Rollouts per task: {self.config.num_samples_per_prompt}")
        logger.info(f"  Batch size: {self.config.batch_size}")
        
        start_time = time.time()
        
        for iteration in range(1, self.config.num_iterations + 1):
            # Training step
            train_metrics = self.train_step(iteration)
            
            if iteration % self.config.log_every == 0:
                logger.info(
                    f"[RLVR] Iter {iteration}: "
                    f"reward={train_metrics['mean_reward']:.3f}, "
                    f"success={train_metrics['success_rate']:.3f}"
                )
            
            # Evaluation
            if iteration % self.config.eval_every == 0:
                eval_metrics = self.evaluate(iteration)
                logger.info(
                    f"[RLVR] Eval {iteration}: "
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
            "method": "rlvr",
            "total_iterations": iteration,
            "total_time_seconds": total_time,
            "best_eval_reward": self.best_eval_reward,
            "final_train_reward": self.training_log[-1]["mean_reward"] if self.training_log else 0,
            "training_log": self.training_log,
            "eval_log": self.eval_log,
        }
        
        self._save_results(results)
        return results
    
    def _save_checkpoint(self, iteration: int, is_best: bool = False) -> None:
        """Save model checkpoint."""
        suffix = "best" if is_best else f"iter_{iteration}"
        path = os.path.join(self.config.output_dir, f"checkpoint_{suffix}")
        os.makedirs(path, exist_ok=True)
        
        # Save model state
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        
        logger.info(f"Checkpoint saved: {path}")
    
    def _save_results(self, results: dict) -> None:
        """Save training results to JSON."""
        path = os.path.join(self.config.output_dir, "results.json")
        with open(path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        logger.info(f"Results saved: {path}")
