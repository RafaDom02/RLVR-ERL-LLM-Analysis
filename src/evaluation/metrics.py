"""Evaluation metrics for the comparative study."""

from typing import Optional
import numpy as np


def compute_success_rate(rewards: list[float], threshold: float = 0.0) -> float:
    """Compute the fraction of episodes with reward > threshold."""
    if not rewards:
        return 0.0
    return sum(1 for r in rewards if r > threshold) / len(rewards)


def compute_mean_reward(rewards: list[float]) -> float:
    """Compute mean reward across episodes."""
    if not rewards:
        return 0.0
    return sum(rewards) / len(rewards)


def compute_convergence_step(
    rewards_over_time: list[float],
    target_fraction: float = 0.9,
) -> Optional[int]:
    """Find the first step where reward reaches target_fraction of max.
    
    Used to measure learning efficiency: how quickly does each method
    reach near-optimal performance?
    
    Args:
        rewards_over_time: Reward values indexed by training step.
        target_fraction: Fraction of maximum reward to consider "converged".
        
    Returns:
        Step number where convergence was reached, or None if never reached.
    """
    if not rewards_over_time:
        return None
    
    max_reward = max(rewards_over_time)
    if max_reward <= 0:
        return None
    
    target = target_fraction * max_reward
    
    for step, reward in enumerate(rewards_over_time):
        if reward >= target:
            return step
    
    return None


def compute_reflection_effectiveness(
    pre_reflection_rewards: list[float],
    post_reflection_rewards: list[float],
) -> dict:
    """Compute metrics for the mechanistic role of reflection (Section 4.3).
    
    Compares rewards before and after the reflection step to measure
    the immediate within-episode effect of reflection.
    
    Args:
        pre_reflection_rewards: Rewards from first attempts (before reflection).
        post_reflection_rewards: Rewards from second attempts (after reflection).
        
    Returns:
        Dictionary with reflection effectiveness metrics.
    """
    if not pre_reflection_rewards or not post_reflection_rewards:
        return {"error": "insufficient data"}
    
    pre = np.array(pre_reflection_rewards)
    post = np.array(post_reflection_rewards)
    
    # Only compare episodes where reflection was triggered (pre < threshold)
    improvement = post - pre
    
    return {
        "mean_pre_reward": float(pre.mean()),
        "mean_post_reward": float(post.mean()),
        "mean_improvement": float(improvement.mean()),
        "improvement_std": float(improvement.std()),
        "improvement_rate": float((improvement > 0).mean()),
        "degradation_rate": float((improvement < 0).mean()),
        "no_change_rate": float((improvement == 0).mean()),
    }


def compute_ablation_comparison(results: dict[str, list[float]]) -> dict:
    """Compare performance across ablation variants.
    
    Args:
        results: Dict mapping method name to list of eval rewards.
            Expected keys: "rlvr", "erl", "erl_no_memory", "erl_no_reflection"
            
    Returns:
        Comparison table as dictionary.
    """
    comparison = {}
    
    for method, rewards in results.items():
        comparison[method] = {
            "mean_reward": compute_mean_reward(rewards),
            "success_rate": compute_success_rate(rewards),
            "std": float(np.std(rewards)) if rewards else 0.0,
            "num_episodes": len(rewards),
        }
    
    # Compute relative gains vs RLVR baseline
    if "rlvr" in comparison and comparison["rlvr"]["mean_reward"] > 0:
        baseline = comparison["rlvr"]["mean_reward"]
        for method in comparison:
            if method != "rlvr":
                gain = comparison[method]["mean_reward"] - baseline
                comparison[method]["gain_vs_rlvr"] = gain
                comparison[method]["relative_gain_pct"] = (gain / baseline) * 100
    
    return comparison


def smooth_rewards(rewards: list[float], window_size: int = 5) -> list[float]:
    """Apply trailing moving average smoothing (as done in the paper's figures).
    
    Args:
        rewards: Raw reward values.
        window_size: Moving average window (paper uses 5).
        
    Returns:
        Smoothed reward values.
    """
    if len(rewards) <= window_size:
        return rewards
    
    smoothed = []
    for i in range(len(rewards)):
        start = max(0, i - window_size + 1)
        window = rewards[start:i + 1]
        smoothed.append(sum(window) / len(window))
    
    return smoothed
