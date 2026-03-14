"""Standalone evaluator for trained models."""

import json
import logging
from typing import Optional

import torch
from tqdm import tqdm

from ..environments.frozen_lake import FrozenLakeEnv
from ..models.generation import (
    generate_response,
    build_chat_messages,
    apply_chat_template,
    parse_action_from_response,
)
from ..prompts.system_prompts import (
    FROZEN_LAKE_SYSTEM_PROMPT,
    get_task_prompt,
    get_task_prompt_with_feedback,
)
from .metrics import compute_mean_reward, compute_success_rate

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluation runner for trained RLVR/ERL models.
    
    Evaluates models in deployment mode (no reflection, no memory)
    to measure the true policy performance.
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        eval_instances: list[dict],
        max_steps: int = 8,
        temperature: float = 0.7,
        top_p: float = 0.8,
        top_k: int = 20,
        num_eval_samples: int = 4,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.eval_instances = eval_instances
        self.max_steps = max_steps
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.num_eval_samples = num_eval_samples
        
        self.env = FrozenLakeEnv(max_steps=max_steps)
    
    @torch.no_grad()
    def evaluate(
        self,
        num_instances: Optional[int] = None,
        verbose: bool = False,
    ) -> dict:
        """Run evaluation on the eval set.
        
        For each instance, generates num_eval_samples rollouts and
        reports the mean/best reward across samples (following paper's
        validation protocol with 4 samples per prompt).
        
        Args:
            num_instances: Limit evaluation to N instances (None = all).
            verbose: Whether to print per-instance results.
            
        Returns:
            Evaluation metrics dictionary.
        """
        self.model.eval()
        
        instances = self.eval_instances
        if num_instances:
            instances = instances[:num_instances]
        
        all_rewards = []
        all_best_rewards = []
        per_instance_results = []
        
        for instance in tqdm(instances, desc="Evaluating"):
            instance_rewards = []
            
            for sample in range(self.num_eval_samples):
                reward = self._run_eval_episode(instance)
                instance_rewards.append(reward)
            
            mean_reward = sum(instance_rewards) / len(instance_rewards)
            best_reward = max(instance_rewards)
            
            all_rewards.append(mean_reward)
            all_best_rewards.append(best_reward)
            
            per_instance_results.append({
                "instance_id": instance["instance_id"],
                "grid_size": instance["grid_size"],
                "mean_reward": mean_reward,
                "best_reward": best_reward,
                "rewards": instance_rewards,
            })
            
            if verbose:
                logger.info(
                    f"Instance {instance['instance_id']}: "
                    f"mean={mean_reward:.3f}, best={best_reward:.3f}"
                )
        
        results = {
            "mean_reward": compute_mean_reward(all_rewards),
            "success_rate": compute_success_rate(all_rewards),
            "mean_best_reward": compute_mean_reward(all_best_rewards),
            "best_success_rate": compute_success_rate(all_best_rewards),
            "num_instances": len(instances),
            "num_samples_per_instance": self.num_eval_samples,
            "per_instance": per_instance_results,
        }
        
        return results
    
    def _run_eval_episode(self, instance: dict) -> float:
        """Run a single evaluation episode.
        
        Returns:
            Episode reward (0.0 or 1.0).
        """
        observation = self.env.reset(instance)
        task_prompt = get_task_prompt(observation, step=0)
        messages = build_chat_messages(FROZEN_LAKE_SYSTEM_PROMPT, task_prompt)
        full_prompt = apply_chat_template(self.tokenizer, messages)
        
        for step in range(self.max_steps):
            if self.env.is_done:
                break
            
            responses = generate_response(
                self.model, self.tokenizer, full_prompt,
                max_new_tokens=2048,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
            )
            response = responses[0]
            action = parse_action_from_response(response) or "Up"
            feedback = self.env.step(action)
            
            if feedback.done:
                return feedback.reward
            
            task_prompt = get_task_prompt_with_feedback(
                feedback.observation, step + 1, feedback.feedback_text
            )
            messages.append({"role": "assistant", "content": response})
            messages.append({"role": "user", "content": task_prompt})
            full_prompt = apply_chat_template(self.tokenizer, messages)
        
        return 0.0
    
    def save_results(self, results: dict, path: str) -> None:
        """Save evaluation results to JSON."""
        with open(path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Evaluation results saved: {path}")
