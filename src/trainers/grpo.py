"""GRPO (Group Relative Policy Optimization) implementation.

GRPO is the policy-gradient optimizer used in both RLVR and ERL training,
as described in Shao et al. (2024) "DeepSeekMath" and used in the ERL paper.

Key features:
- Groups multiple rollouts per prompt and computes relative advantages
- Clipped policy ratio (upper bound 0.28 as in paper)
- KL regularization against a frozen reference model
- Compatible with both on-policy (RLVR) and mixed on/off-policy (ERL) data
"""

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GRPOConfig:
    """Configuration for the GRPO optimizer."""
    clip_ratio_upper: float = 0.28
    clip_ratio_lower: float = -0.28  # Symmetric clipping
    kl_coeff: float = 0.001
    entropy_coeff: float = 0.0
    gamma: float = 1.0  # Discount factor (1.0 for episodic sparse rewards)
    normalize_advantages: bool = True


@dataclass 
class RolloutBatch:
    """A batch of rollout data for GRPO training.
    
    Attributes:
        prompt_ids: Tokenized prompts [batch_size, prompt_len]
        response_ids: Tokenized responses [batch_size, response_len]
        attention_mask: Combined attention mask [batch_size, total_len]
        rewards: Scalar rewards per trajectory [batch_size]
        old_log_probs: Log probs under the policy that generated the data [batch_size, response_len]
        ref_log_probs: Log probs under the reference model [batch_size, response_len]
        group_ids: Identifies which prompt each rollout belongs to [batch_size]
    """
    prompt_ids: torch.Tensor
    response_ids: torch.Tensor
    attention_mask: torch.Tensor
    rewards: torch.Tensor
    old_log_probs: torch.Tensor
    ref_log_probs: torch.Tensor
    group_ids: torch.Tensor


class GRPOOptimizer:
    """Group Relative Policy Optimization.
    
    Computes policy gradient updates using group-relative advantages
    and clipped importance sampling, with KL regularization.
    """
    
    def __init__(self, config: GRPOConfig):
        self.config = config
    
    def compute_advantages(self, rewards: torch.Tensor, group_ids: torch.Tensor) -> torch.Tensor:
        """Compute group-relative advantages.
        
        For each group of rollouts from the same prompt, advantage is
        computed as the reward minus the group mean, normalized by group std.
        
        Args:
            rewards: Per-trajectory rewards [batch_size]
            group_ids: Which prompt each rollout belongs to [batch_size]
            
        Returns:
            Normalized advantages [batch_size]
        """
        advantages = torch.zeros_like(rewards)
        
        unique_groups = group_ids.unique()
        for gid in unique_groups:
            mask = group_ids == gid
            group_rewards = rewards[mask]
            
            mean = group_rewards.mean()
            std = group_rewards.std()
            
            if std > 1e-8:
                advantages[mask] = (group_rewards - mean) / std
            else:
                advantages[mask] = group_rewards - mean
        
        return advantages
    
    def compute_loss(
        self,
        model: nn.Module,
        batch: RolloutBatch,
    ) -> dict[str, torch.Tensor]:
        """Compute the GRPO policy loss with clipping and KL regularization.
        
        L_policy(θ) = -E[A · log π_θ(y|x)]
        
        With importance sampling ratio clipping and KL penalty:
        L = L_policy + kl_coeff * KL(π_θ || π_ref) - entropy_coeff * H(π_θ)
        
        Args:
            model: The policy model being trained.
            batch: Rollout batch with all necessary data.
            
        Returns:
            Dictionary with 'loss', 'policy_loss', 'kl_loss', 'entropy'.
        """
        # Forward pass to get current log probs
        combined_ids = torch.cat([batch.prompt_ids, batch.response_ids], dim=1)
        outputs = model(
            input_ids=combined_ids,
            attention_mask=batch.attention_mask,
        )
        logits = outputs.logits
        
        # Extract response logits (skip prompt positions)
        prompt_len = batch.prompt_ids.shape[1]
        response_logits = logits[:, prompt_len - 1:-1, :]  # Shifted by 1 for next-token prediction
        
        # Compute current log probs
        log_probs = F.log_softmax(response_logits, dim=-1)
        current_log_probs = torch.gather(
            log_probs,
            dim=-1,
            index=batch.response_ids.unsqueeze(-1),
        ).squeeze(-1)
        
        # Response-level mask (ignore padding)
        response_mask = (batch.response_ids != 0).float()
        
        # Per-token importance sampling ratio
        log_ratio = current_log_probs - batch.old_log_probs
        ratio = torch.exp(log_ratio)
        
        # Compute group-relative advantages
        advantages = self.compute_advantages(batch.rewards, batch.group_ids)
        # Expand advantages to token level
        advantages_expanded = advantages.unsqueeze(-1).expand_as(current_log_probs)
        
        # Clipped policy loss (PPO-style)
        unclipped = ratio * advantages_expanded
        clipped_ratio = torch.clamp(
            ratio,
            1.0 + self.config.clip_ratio_lower,
            1.0 + self.config.clip_ratio_upper,
        )
        clipped = clipped_ratio * advantages_expanded
        
        policy_loss = -torch.min(unclipped, clipped)
        policy_loss = (policy_loss * response_mask).sum() / response_mask.sum().clamp(min=1)
        
        # KL divergence against reference model
        kl_div = (current_log_probs - batch.ref_log_probs) * response_mask
        kl_loss = kl_div.sum() / response_mask.sum().clamp(min=1)
        
        # Entropy bonus/penalty
        probs = F.softmax(response_logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1)
        entropy = (entropy * response_mask).sum() / response_mask.sum().clamp(min=1)
        
        # Total loss
        total_loss = (
            policy_loss
            + self.config.kl_coeff * kl_loss
            - self.config.entropy_coeff * entropy
        )
        
        return {
            "loss": total_loss,
            "policy_loss": policy_loss.detach(),
            "kl_loss": kl_loss.detach(),
            "entropy": entropy.detach(),
            "mean_ratio": ratio.mean().detach(),
            "mean_advantage": advantages.mean().detach(),
        }
    
    def compute_distillation_loss(
        self,
        model: nn.Module,
        prompt_ids: torch.Tensor,
        target_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        success_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute selective distillation loss for ERL internalization.
        
        L_distill(θ) = -E[I(r^(2) > 0) · log π_θ(y^(2) | x)]
        
        Only successful second attempts are distilled, without reflection context.
        
        Args:
            model: The policy model.
            prompt_ids: Original task prompts (without reflection) [batch_size, prompt_len]
            target_ids: Successful second-attempt responses [batch_size, response_len]
            attention_mask: Attention mask for the full sequence.
            success_mask: Binary mask for successful episodes [batch_size].
            
        Returns:
            Distillation loss scalar.
        """
        if success_mask.sum() == 0:
            return torch.tensor(0.0, device=prompt_ids.device)
        
        # Filter to successful episodes only
        prompt_ids = prompt_ids[success_mask]
        target_ids = target_ids[success_mask]
        attention_mask = attention_mask[success_mask]
        
        # Forward pass
        combined_ids = torch.cat([prompt_ids, target_ids], dim=1)
        outputs = model(input_ids=combined_ids, attention_mask=attention_mask)
        logits = outputs.logits
        
        # Extract response logits
        prompt_len = prompt_ids.shape[1]
        response_logits = logits[:, prompt_len - 1:-1, :]
        
        # Cross-entropy loss on target tokens
        log_probs = F.log_softmax(response_logits, dim=-1)
        token_log_probs = torch.gather(
            log_probs,
            dim=-1,
            index=target_ids.unsqueeze(-1),
        ).squeeze(-1)
        
        # Mask padding
        response_mask = (target_ids != 0).float()
        loss = -(token_log_probs * response_mask).sum() / response_mask.sum().clamp(min=1)
        
        return loss
