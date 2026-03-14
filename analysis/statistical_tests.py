"""Statistical significance tests for RLVR vs ERL comparison.

Tests whether the performance difference between methods is
statistically significant, following standard ML evaluation practices.

Usage:
    python analysis/statistical_tests.py --results_dir outputs/
"""

import argparse
import json
import os

import numpy as np
from scipy import stats


def load_eval_rewards(results_dir: str) -> dict[str, list[float]]:
    """Load per-instance evaluation rewards for all methods."""
    rewards = {}
    
    method_dirs = {
        "rlvr": os.path.join(results_dir, "rlvr"),
        "erl": os.path.join(results_dir, "erl"),
        "erl_no_memory": os.path.join(results_dir, "erl_no_memory"),
        "erl_no_reflection": os.path.join(results_dir, "erl_no_reflection"),
    }
    
    ablations_dir = os.path.join(results_dir, "ablations")
    if os.path.exists(ablations_dir):
        method_dirs["erl_no_memory"] = os.path.join(ablations_dir, "erl_no_memory")
        method_dirs["erl_no_reflection"] = os.path.join(ablations_dir, "erl_no_reflection")
    
    for method, dir_path in method_dirs.items():
        results_file = os.path.join(dir_path, "results.json")
        if os.path.exists(results_file):
            with open(results_file) as f:
                data = json.load(f)
            
            # Extract per-iteration eval rewards
            eval_log = data.get("eval_log", [])
            if eval_log:
                # Use the last evaluation's rewards
                rewards[method] = [e["eval_mean_reward"] for e in eval_log]
    
    return rewards


def paired_t_test(a: list[float], b: list[float], name_a: str, name_b: str) -> dict:
    """Run a paired t-test comparing two methods."""
    min_len = min(len(a), len(b))
    a, b = a[:min_len], b[:min_len]
    
    t_stat, p_value = stats.ttest_rel(a, b)
    
    mean_diff = np.mean(np.array(a) - np.array(b))
    
    return {
        "comparison": f"{name_a} vs {name_b}",
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_difference": float(mean_diff),
        "t_statistic": float(t_stat),
        "p_value": float(p_value),
        "significant_005": p_value < 0.05,
        "significant_001": p_value < 0.01,
        "n_samples": min_len,
    }


def wilcoxon_test(a: list[float], b: list[float], name_a: str, name_b: str) -> dict:
    """Run a Wilcoxon signed-rank test (non-parametric alternative)."""
    min_len = min(len(a), len(b))
    a, b = a[:min_len], b[:min_len]
    
    try:
        stat, p_value = stats.wilcoxon(a, b)
    except ValueError:
        # All differences are zero
        stat, p_value = 0.0, 1.0
    
    return {
        "comparison": f"{name_a} vs {name_b}",
        "w_statistic": float(stat),
        "p_value": float(p_value),
        "significant_005": p_value < 0.05,
    }


def compute_effect_size(a: list[float], b: list[float]) -> float:
    """Compute Cohen's d effect size."""
    a, b = np.array(a), np.array(b)
    diff = a - b
    
    d = np.mean(diff) / (np.std(diff) + 1e-8)
    return float(d)


def main():
    parser = argparse.ArgumentParser(description="Statistical tests for RLVR vs ERL")
    parser.add_argument("--results_dir", type=str, default="outputs")
    parser.add_argument("--output", type=str, default="results/tables/statistical_tests.json")
    args = parser.parse_args()
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    rewards = load_eval_rewards(args.results_dir)
    
    if len(rewards) < 2:
        print("Need at least 2 methods' results for comparison. Run training first.")
        return
    
    print(f"Loaded results for: {', '.join(rewards.keys())}")
    
    # Run statistical tests
    all_tests = []
    
    comparisons = [
        ("erl", "rlvr"),
        ("erl_no_memory", "rlvr"),
        ("erl_no_reflection", "rlvr"),
        ("erl", "erl_no_memory"),
        ("erl", "erl_no_reflection"),
    ]
    
    LABELS = {
        "rlvr": "RLVR",
        "erl": "ERL",
        "erl_no_memory": "ERL w/o Mem",
        "erl_no_reflection": "ERL w/o Refl",
    }
    
    print("\n" + "=" * 70)
    print("Statistical Significance Tests")
    print("=" * 70)
    
    for method_a, method_b in comparisons:
        if method_a not in rewards or method_b not in rewards:
            continue
        
        a = rewards[method_a]
        b = rewards[method_b]
        label_a = LABELS.get(method_a, method_a)
        label_b = LABELS.get(method_b, method_b)
        
        t_result = paired_t_test(a, b, label_a, label_b)
        effect_d = compute_effect_size(a[:min(len(a), len(b))], b[:min(len(a), len(b))])
        
        t_result["cohens_d"] = effect_d
        all_tests.append(t_result)
        
        sig_str = "***" if t_result["significant_001"] else ("*" if t_result["significant_005"] else "n.s.")
        print(f"\n{label_a} vs {label_b}:")
        print(f"  Mean {label_a}: {t_result['mean_a']:.4f}")
        print(f"  Mean {label_b}: {t_result['mean_b']:.4f}")
        print(f"  Diff: {t_result['mean_difference']:+.4f}")
        print(f"  t={t_result['t_statistic']:.3f}, p={t_result['p_value']:.4f} {sig_str}")
        print(f"  Cohen's d: {effect_d:.3f}")
    
    # Save results
    with open(args.output, "w") as f:
        json.dump(all_tests, f, indent=2)
    
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
