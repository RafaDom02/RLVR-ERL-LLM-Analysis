"""Standalone evaluation script.

Usage:
    python scripts/run_evaluation.py --checkpoint outputs/rlvr/checkpoint_best --output results/rlvr_eval.json
    python scripts/run_evaluation.py --checkpoint outputs/erl/checkpoint_best --output results/erl_eval.json
"""

import argparse
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.model_loader import load_model_and_tokenizer
from src.evaluation.evaluator import Evaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--eval_data", type=str, default="data/train/frozen_lake_eval.json")
    parser.add_argument("--output", type=str, default="results/evaluation.json")
    parser.add_argument("--num_samples", type=int, default=4, help="Samples per instance")
    parser.add_argument("--num_instances", type=int, default=None, help="Limit eval instances")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    
    # Load eval data
    logger.info(f"Loading eval data from {args.eval_data}")
    with open(args.eval_data) as f:
        eval_instances = json.load(f)
    
    # Load model
    logger.info(f"Loading model from {args.checkpoint}")
    model, tokenizer = load_model_and_tokenizer(args.checkpoint)
    
    # Run evaluation
    evaluator = Evaluator(
        model=model,
        tokenizer=tokenizer,
        eval_instances=eval_instances,
        num_eval_samples=args.num_samples,
        temperature=args.temperature,
    )
    
    results = evaluator.evaluate(
        num_instances=args.num_instances,
        verbose=args.verbose,
    )
    
    # Save results
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    evaluator.save_results(results, args.output)
    
    logger.info(f"\nEvaluation Results:")
    logger.info(f"  Mean reward: {results['mean_reward']:.4f}")
    logger.info(f"  Success rate: {results['success_rate']:.4f}")
    logger.info(f"  Instances evaluated: {results['num_instances']}")


if __name__ == "__main__":
    main()
