"""Launch ablation experiments for ERL.

Runs ERL variants to isolate the contribution of each component:
1. ERL (full) — reflection + memory + internalization
2. ERL w/o Memory — reflection + internalization, no cross-episode memory
3. ERL w/o Reflection — generic retry, no structured reflection

Usage:
    python scripts/run_ablation.py --config configs/erl_config.yaml --ablation no_memory
    python scripts/run_ablation.py --config configs/erl_config.yaml --ablation no_reflection
    python scripts/run_ablation.py --config configs/erl_config.yaml --ablation all
"""

import argparse
import logging
import os
import subprocess
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Run ERL ablation experiments")
    parser.add_argument("--config", type=str, default="configs/erl_config.yaml")
    parser.add_argument(
        "--ablation",
        type=str,
        choices=["no_memory", "no_reflection", "all"],
        required=True,
        help="Which ablation to run",
    )
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    python_cmd = sys.executable
    erl_script = os.path.join("scripts", "run_erl.py")
    
    experiments = []
    
    if args.ablation in ("no_memory", "all"):
        experiments.append({
            "name": "ERL w/o Memory",
            "flags": ["--no_memory"],
            "output": "outputs/ablations/erl_no_memory",
        })
    
    if args.ablation in ("no_reflection", "all"):
        experiments.append({
            "name": "ERL w/o Reflection",
            "flags": ["--no_reflection"],
            "output": "outputs/ablations/erl_no_reflection",
        })
    
    for exp in experiments:
        logger.info("=" * 60)
        logger.info(f"Running ablation: {exp['name']}")
        logger.info("=" * 60)
        
        cmd = [
            python_cmd, erl_script,
            "--config", args.config,
            "--output", exp["output"],
            "--seed", str(args.seed),
        ] + exp["flags"]
        
        if args.model:
            cmd.extend(["--model", args.model])
        
        logger.info(f"Command: {' '.join(cmd)}")
        result = subprocess.run(cmd, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        
        if result.returncode != 0:
            logger.error(f"Ablation {exp['name']} failed with return code {result.returncode}")
        else:
            logger.info(f"Ablation {exp['name']} completed successfully")
    
    logger.info("All ablation experiments complete.")


if __name__ == "__main__":
    main()
