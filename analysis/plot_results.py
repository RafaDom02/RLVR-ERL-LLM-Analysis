"""Generate comparison plots for RLVR vs ERL study.

Produces figures matching the paper's visualization style:
- Figure 4: Validation reward over training time
- Figure 5: Final evaluation reward bar chart
- Figure 6: Pre-reflection vs post-reflection reward curves
- Figure 7: Ablation study comparison

Usage:
    python analysis/plot_results.py --results_dir outputs/
"""

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import matplotlib
import numpy as np

matplotlib.rcParams.update({
    "font.size": 12,
    "font.family": "serif",
    "axes.labelsize": 14,
    "axes.titlesize": 16,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Color palette
COLORS = {
    "rlvr": "#2196F3",         # Blue
    "erl": "#FF5722",          # Red-Orange
    "erl_no_memory": "#9C27B0",   # Purple
    "erl_no_reflection": "#4CAF50",  # Green
    "pre_reflection": "#FFC107",   # Amber
    "post_reflection": "#E91E63",  # Pink
}

LABELS = {
    "rlvr": "RLVR",
    "erl": "ERL",
    "erl_no_memory": "ERL w/o Memory",
    "erl_no_reflection": "ERL w/o Reflection",
}


def load_results(results_dir: str) -> dict:
    """Load all experiment results from the output directory."""
    results = {}
    
    method_dirs = {
        "rlvr": os.path.join(results_dir, "rlvr"),
        "erl": os.path.join(results_dir, "erl"),
        "erl_no_memory": os.path.join(results_dir, "erl_no_memory"),
        "erl_no_reflection": os.path.join(results_dir, "erl_no_reflection"),
    }
    
    # Also check ablations subdirectory
    ablations_dir = os.path.join(results_dir, "ablations")
    if os.path.exists(ablations_dir):
        method_dirs["erl_no_memory"] = os.path.join(ablations_dir, "erl_no_memory")
        method_dirs["erl_no_reflection"] = os.path.join(ablations_dir, "erl_no_reflection")
    
    for method, dir_path in method_dirs.items():
        results_file = os.path.join(dir_path, "results.json")
        if os.path.exists(results_file):
            with open(results_file) as f:
                results[method] = json.load(f)
    
    return results


def smooth(values: list[float], window: int = 5) -> list[float]:
    """Trailing moving average (paper uses window=5)."""
    smoothed = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        window_vals = values[start:i + 1]
        smoothed.append(sum(window_vals) / len(window_vals))
    return smoothed


def plot_validation_reward_curves(results: dict, output_dir: str):
    """Figure 4 equivalent: Validation reward vs training steps.
    
    Shows how quickly each method learns, with ERL expected to
    reach higher reward faster.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for method, data in results.items():
        eval_log = data.get("eval_log", [])
        if not eval_log:
            continue
        
        iterations = [e["iteration"] for e in eval_log]
        rewards = [e["eval_mean_reward"] for e in eval_log]
        rewards_smooth = smooth(rewards)
        
        ax.plot(
            iterations, rewards_smooth,
            color=COLORS.get(method, "gray"),
            label=LABELS.get(method, method),
            linewidth=2,
            alpha=0.9,
        )
        # Light raw data
        ax.plot(
            iterations, rewards,
            color=COLORS.get(method, "gray"),
            alpha=0.2,
            linewidth=1,
        )
    
    ax.set_xlabel("Training Iteration")
    ax.set_ylabel("Evaluation Reward")
    ax.set_title("Validation Reward over Training (FrozenLake)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig4_validation_reward_curves.png"))
    plt.savefig(os.path.join(output_dir, "fig4_validation_reward_curves.pdf"))
    plt.close()
    print("  → fig4_validation_reward_curves.png")


def plot_final_reward_bar_chart(results: dict, output_dir: str):
    """Figure 5 equivalent: Final evaluation reward comparison."""
    fig, ax = plt.subplots(figsize=(8, 5))
    
    methods = []
    rewards = []
    colors = []
    
    for method in ["rlvr", "erl", "erl_no_memory", "erl_no_reflection"]:
        if method in results:
            methods.append(LABELS.get(method, method))
            rewards.append(results[method].get("best_eval_reward", 0))
            colors.append(COLORS.get(method, "gray"))
    
    bars = ax.bar(methods, rewards, color=colors, width=0.6, edgecolor="black", linewidth=0.5)
    
    # Add value labels
    for bar, reward in zip(bars, rewards):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{reward:.3f}",
            ha="center", va="bottom",
            fontsize=11, fontweight="bold",
        )
    
    ax.set_ylabel("Final Evaluation Reward")
    ax.set_title("Final Performance Comparison (FrozenLake)")
    ax.set_ylim(0, 1.15)
    ax.grid(True, alpha=0.3, axis="y")
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig5_final_reward_comparison.png"))
    plt.savefig(os.path.join(output_dir, "fig5_final_reward_comparison.pdf"))
    plt.close()
    print("  → fig5_final_reward_comparison.png")


def plot_reflection_effectiveness(results: dict, output_dir: str):
    """Figure 6 equivalent: Training reward for RLVR, ERL pre-reflection, ERL post-reflection."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # RLVR training reward
    if "rlvr" in results:
        rlvr_log = results["rlvr"].get("training_log", [])
        if rlvr_log:
            iters = [e["iteration"] for e in rlvr_log]
            rewards = smooth([e["mean_reward"] for e in rlvr_log])
            ax.plot(iters, rewards, color=COLORS["rlvr"], label="RLVR", linewidth=2)
    
    # ERL pre-reflection and post-reflection
    if "erl" in results:
        erl_stats = results["erl"].get("reflection_stats", [])
        if erl_stats:
            iters = [e["iteration"] for e in erl_stats]
            pre = smooth([e["pre_reward"] for e in erl_stats])
            post = smooth([e["post_reward"] for e in erl_stats])
            
            ax.plot(
                iters, pre,
                color=COLORS["pre_reflection"],
                label="ERL (pre-reflection)",
                linewidth=2, linestyle="--",
            )
            ax.plot(
                iters, post,
                color=COLORS["post_reflection"],
                label="ERL (post-reflection)",
                linewidth=2,
            )
    
    ax.set_xlabel("Training Iteration")
    ax.set_ylabel("Training Reward")
    ax.set_title("Mechanistic Role of Reflection (FrozenLake)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig6_reflection_effectiveness.png"))
    plt.savefig(os.path.join(output_dir, "fig6_reflection_effectiveness.pdf"))
    plt.close()
    print("  → fig6_reflection_effectiveness.png")


def plot_ablation_study(results: dict, output_dir: str):
    """Figure 7 equivalent: Ablation learning curves."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for method in ["rlvr", "erl", "erl_no_memory", "erl_no_reflection"]:
        if method not in results:
            continue
        
        eval_log = results[method].get("eval_log", [])
        if not eval_log:
            continue
        
        iters = [e["iteration"] for e in eval_log]
        rewards = smooth([e["eval_mean_reward"] for e in eval_log])
        
        ax.plot(
            iters, rewards,
            color=COLORS.get(method, "gray"),
            label=LABELS.get(method, method),
            linewidth=2,
        )
    
    ax.set_xlabel("Training Iteration")
    ax.set_ylabel("Evaluation Reward")
    ax.set_title("Ablation Study (FrozenLake)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig7_ablation_study.png"))
    plt.savefig(os.path.join(output_dir, "fig7_ablation_study.pdf"))
    plt.close()
    print("  → fig7_ablation_study.png")


def main():
    parser = argparse.ArgumentParser(description="Generate comparison plots")
    parser.add_argument("--results_dir", type=str, default="outputs")
    parser.add_argument("--output_dir", type=str, default="results/figures")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"Loading results from {args.results_dir}...")
    results = load_results(args.results_dir)
    
    if not results:
        print("No results found. Run training experiments first.")
        return
    
    print(f"Found results for: {', '.join(results.keys())}")
    print(f"\nGenerating plots in {args.output_dir}/...")
    
    plot_validation_reward_curves(results, args.output_dir)
    plot_final_reward_bar_chart(results, args.output_dir)
    plot_reflection_effectiveness(results, args.output_dir)
    plot_ablation_study(results, args.output_dir)
    
    print(f"\nAll plots saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
