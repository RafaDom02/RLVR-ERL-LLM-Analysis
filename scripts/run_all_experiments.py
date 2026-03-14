"""Run the complete RLVR vs ERL comparative study pipeline.

This script orchestrates the full experimental pipeline:
1. Generate environment data
2. Run RLVR baseline
3. Run ERL (full)
4. Run ERL ablations (w/o Memory, w/o Reflection)
5. Generate comparison plots and report

Usage:
    python scripts/run_all_experiments.py
    python scripts/run_all_experiments.py --phase generate_data
    python scripts/run_all_experiments.py --phase train
    python scripts/run_all_experiments.py --phase analyze
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_command(cmd: list[str], description: str) -> bool:
    """Run a subprocess command with logging."""
    logger.info(f"\n{'='*60}")
    logger.info(f"Phase: {description}")
    logger.info(f"Command: {' '.join(cmd)}")
    logger.info(f"{'='*60}")
    
    start = time.time()
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    elapsed = time.time() - start
    
    if result.returncode == 0:
        logger.info(f"✓ {description} completed in {elapsed:.1f}s")
        return True
    else:
        logger.error(f"✗ {description} failed (code {result.returncode})")
        return False


def generate_data(seed: int = 42):
    """Generate training and evaluation data."""
    logger.info("Generating FrozenLake datasets...")
    
    sys.path.insert(0, PROJECT_ROOT)
    from src.environments.env_utils import generate_dataset
    
    data_dir = os.path.join(PROJECT_ROOT, "data", "train")
    os.makedirs(data_dir, exist_ok=True)
    
    # Training data
    train_path = os.path.join(data_dir, "frozen_lake_train.json")
    if not os.path.exists(train_path):
        train = generate_dataset(num_instances=10000, base_seed=seed)
        with open(train_path, "w") as f:
            json.dump(train, f)
        logger.info(f"Generated {len(train)} training instances")
    else:
        logger.info("Training data already exists")
    
    # Evaluation data
    eval_path = os.path.join(data_dir, "frozen_lake_eval.json")
    if not os.path.exists(eval_path):
        eval_data = generate_dataset(num_instances=100, base_seed=seed + 100000)
        with open(eval_path, "w") as f:
            json.dump(eval_data, f)
        logger.info(f"Generated {len(eval_data)} evaluation instances")
    else:
        logger.info("Evaluation data already exists")


def run_training(seed: int = 42, model: str = None):
    """Run all training experiments."""
    python = sys.executable
    
    experiments = [
        {
            "name": "RLVR Baseline",
            "script": "scripts/run_rlvr.py",
            "config": "configs/rlvr_config.yaml",
            "extra_args": [],
        },
        {
            "name": "ERL (Full)",
            "script": "scripts/run_erl.py",
            "config": "configs/erl_config.yaml",
            "extra_args": [],
        },
        {
            "name": "ERL w/o Memory",
            "script": "scripts/run_erl.py",
            "config": "configs/erl_config.yaml",
            "extra_args": ["--no_memory"],
        },
        {
            "name": "ERL w/o Reflection",
            "script": "scripts/run_erl.py",
            "config": "configs/erl_config.yaml",
            "extra_args": ["--no_reflection"],
        },
    ]
    
    results = {}
    for exp in experiments:
        cmd = [
            python, exp["script"],
            "--config", exp["config"],
            "--seed", str(seed),
        ] + exp["extra_args"]
        
        if model:
            cmd.extend(["--model", model])
        
        success = run_command(cmd, exp["name"])
        results[exp["name"]] = "success" if success else "failed"
    
    logger.info("\n" + "=" * 60)
    logger.info("Training Summary:")
    for name, status in results.items():
        logger.info(f"  {name}: {status}")
    logger.info("=" * 60)


def run_analysis():
    """Run analysis and generate plots."""
    python = sys.executable
    
    run_command(
        [python, "analysis/plot_results.py", "--results_dir", "outputs"],
        "Generate Comparison Plots",
    )
    run_command(
        [python, "analysis/statistical_tests.py", "--results_dir", "outputs"],
        "Statistical Tests",
    )
    run_command(
        [python, "analysis/generate_report.py", "--results_dir", "outputs"],
        "Generate Report",
    )


def main():
    parser = argparse.ArgumentParser(description="Run complete RLVR vs ERL study")
    parser.add_argument(
        "--phase",
        type=str,
        choices=["generate_data", "train", "analyze", "all"],
        default="all",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default=None)
    args = parser.parse_args()
    
    total_start = time.time()
    
    if args.phase in ("generate_data", "all"):
        generate_data(args.seed)
    
    if args.phase in ("train", "all"):
        run_training(args.seed, args.model)
    
    if args.phase in ("analyze", "all"):
        run_analysis()
    
    total_time = time.time() - total_start
    logger.info(f"\nTotal pipeline time: {total_time / 3600:.1f} hours")


if __name__ == "__main__":
    main()
