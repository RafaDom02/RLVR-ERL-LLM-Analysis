"""Auto-generate a Markdown report from experiment results.

Produces a structured report with tables and figure references
summarizing the RLVR vs ERL comparative study.

Usage:
    python analysis/generate_report.py --results_dir outputs/
"""

import argparse
import json
import os
from datetime import datetime


LABELS = {
    "rlvr": "RLVR",
    "erl": "ERL",
    "erl_no_memory": "ERL w/o Memory",
    "erl_no_reflection": "ERL w/o Reflection",
}


def load_all_results(results_dir: str) -> dict:
    """Load results from all methods."""
    results = {}
    
    method_dirs = {
        "rlvr": os.path.join(results_dir, "rlvr"),
        "erl": os.path.join(results_dir, "erl"),
    }
    
    for subdir in ["erl_no_memory", "erl_no_reflection"]:
        for parent in [results_dir, os.path.join(results_dir, "ablations")]:
            path = os.path.join(parent, subdir)
            if os.path.exists(os.path.join(path, "results.json")):
                method_dirs[subdir] = path
                break
    
    for method, dir_path in method_dirs.items():
        fpath = os.path.join(dir_path, "results.json")
        if os.path.exists(fpath):
            with open(fpath) as f:
                results[method] = json.load(f)
    
    return results


def generate_report(results: dict, output_path: str):
    """Generate a Markdown report."""
    lines = []
    
    lines.append("# RLVR vs ERL: Comparative Study Report")
    lines.append(f"\n*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n")
    
    # --- Executive Summary ---
    lines.append("## Executive Summary\n")
    
    if "rlvr" in results and "erl" in results:
        rlvr_best = results["rlvr"].get("best_eval_reward", 0)
        erl_best = results["erl"].get("best_eval_reward", 0)
        gain = erl_best - rlvr_best
        rel_gain = (gain / rlvr_best * 100) if rlvr_best > 0 else 0
        
        if erl_best > rlvr_best:
            lines.append(
                f"**ERL outperforms RLVR** on FrozenLake with a best evaluation reward of "
                f"**{erl_best:.4f}** vs **{rlvr_best:.4f}** (Δ = +{gain:.4f}, +{rel_gain:.1f}%)."
            )
        elif erl_best < rlvr_best:
            lines.append(
                f"**RLVR outperforms ERL** on FrozenLake with a best evaluation reward of "
                f"**{rlvr_best:.4f}** vs **{erl_best:.4f}**."
            )
        else:
            lines.append(
                f"Both methods achieve comparable performance with reward **{rlvr_best:.4f}**."
            )
    
    # --- Results Table ---
    lines.append("\n## Final Evaluation Rewards\n")
    lines.append("| Method | Best Eval Reward | Total Time (s) | Iterations |")
    lines.append("|--------|-----------------|-----------------|------------|")
    
    for method in ["rlvr", "erl", "erl_no_memory", "erl_no_reflection"]:
        if method not in results:
            continue
        data = results[method]
        label = LABELS.get(method, method)
        reward = data.get("best_eval_reward", 0)
        time_s = data.get("total_time_seconds", 0)
        iters = data.get("total_iterations", 0)
        
        # Bold the best
        reward_str = f"**{reward:.4f}**" if method == "erl" else f"{reward:.4f}"
        
        lines.append(f"| {label} | {reward_str} | {time_s:.1f} | {iters} |")
    
    # --- ERL Reflection Analysis ---
    if "erl" in results:
        erl = results["erl"]
        lines.append("\n## Reflection Analysis\n")
        
        reflection_stats = erl.get("reflection_stats", [])
        if reflection_stats:
            last = reflection_stats[-1]
            lines.append(f"- **Pre-reflection reward** (final): {last.get('pre_reward', 0):.4f}")
            lines.append(f"- **Post-reflection reward** (final): {last.get('post_reward', 0):.4f}")
            lines.append(
                f"- **Reflection improvement**: "
                f"{last.get('post_reward', 0) - last.get('pre_reward', 0):+.4f}"
            )
        
        memory_stats = erl.get("memory_stats", {})
        if memory_stats:
            lines.append(f"\n### Memory Statistics")
            lines.append(f"- Reflections stored: {memory_stats.get('count', 0)}")
            lines.append(f"- Mean improvement: {memory_stats.get('mean_improvement', 0):.4f}")
    
    # --- Ablation Analysis ---
    lines.append("\n## Ablation Analysis\n")
    lines.append(
        "Following Table 1 of Shi et al. (2026), we compare ERL variants "
        "to isolate the contribution of each component:\n"
    )
    
    lines.append("| Component Removed | Effect | Interpretation |")
    lines.append("|-------------------|--------|----------------|")
    
    if "erl" in results and "erl_no_memory" in results:
        erl_r = results["erl"].get("best_eval_reward", 0)
        no_mem_r = results["erl_no_memory"].get("best_eval_reward", 0)
        delta = no_mem_r - erl_r
        lines.append(
            f"| Memory | Δ = {delta:+.4f} | "
            f"{'Memory helps' if delta < 0 else 'Memory not critical'} |"
        )
    
    if "erl" in results and "erl_no_reflection" in results:
        erl_r = results["erl"].get("best_eval_reward", 0)
        no_ref_r = results["erl_no_reflection"].get("best_eval_reward", 0)
        delta = no_ref_r - erl_r
        lines.append(
            f"| Reflection | Δ = {delta:+.4f} | "
            f"{'Reflection is critical' if delta < -0.05 else 'Moderate effect'} |"
        )
    
    # --- Figures ---
    lines.append("\n## Figures\n")
    lines.append("| Figure | Description |")
    lines.append("|--------|-------------|")
    lines.append("| `fig4_validation_reward_curves.png` | Validation reward over training iterations |")
    lines.append("| `fig5_final_reward_comparison.png` | Final evaluation reward bar chart |")
    lines.append("| `fig6_reflection_effectiveness.png` | Pre- vs post-reflection training reward |")
    lines.append("| `fig7_ablation_study.png` | Ablation study learning curves |")
    
    # --- Methodology ---
    lines.append("\n## Methodology Summary\n")
    lines.append("- **Environment**: FrozenLake (2×2 to 9×9 grids, sparse reward)")
    lines.append("- **Optimizer**: GRPO with clipping (ε=0.28) and KL penalty (β=0.001)")
    lines.append("- **RLVR**: 10 rollouts per task, standard policy gradient")
    lines.append("- **ERL**: 4 rollouts per attempt, reflection + retry + internalization")
    lines.append("- **Evaluation**: 100 held-out instances, 4 samples per instance")
    
    # --- References ---
    lines.append("\n## Reference\n")
    lines.append(
        "Shi, T., Chen, S., Jiang, B., Song, L., Yang, L., & Zhao, J. (2026). "
        "*Experiential Reinforcement Learning*. arXiv:2602.13949."
    )
    
    # Write report
    report = "\n".join(lines)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        f.write(report)
    
    print(f"Report generated: {output_path}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Generate study report")
    parser.add_argument("--results_dir", type=str, default="outputs")
    parser.add_argument("--output", type=str, default="results/REPORT.md")
    args = parser.parse_args()
    
    results = load_all_results(args.results_dir)
    
    if not results:
        print("No results found. Run experiments first.")
        return
    
    print(f"Found results for: {', '.join(results.keys())}")
    report = generate_report(results, args.output)
    print(f"\nReport preview:\n{'='*60}")
    print(report[:500] + "...")


if __name__ == "__main__":
    main()
