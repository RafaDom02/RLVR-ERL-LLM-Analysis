"""Launch RLVR baseline training.

Usage:
    python scripts/run_rlvr.py --config configs/rlvr_config.yaml
    python scripts/run_rlvr.py --model Qwen/Qwen2.5-1.5B-Instruct --output outputs/rlvr
"""

import argparse
import json
import logging
import os
import sys
import random

import yaml
import torch
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.environments.env_utils import generate_dataset
from src.models.model_loader import load_model_and_tokenizer, load_reference_model
from src.trainers.rlvr_trainer import RLVRTrainer, RLVRConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load and merge configuration from YAML files."""
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Load base config if specified
    if "_base_" in config:
        base_path = os.path.join(os.path.dirname(config_path), config["_base_"])
        with open(base_path) as f:
            base_config = yaml.safe_load(f)
        # Merge: specific config overrides base
        merged = {**base_config, **config}
        del merged["_base_"]
        return merged
    
    return config


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="Run RLVR baseline training")
    parser.add_argument("--config", type=str, default="configs/rlvr_config.yaml")
    parser.add_argument("--model", type=str, default=None, help="Override model name")
    parser.add_argument("--output", type=str, default=None, help="Override output directory")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument("--num_iterations", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    args = parser.parse_args()
    
    # Load config
    logger.info(f"Loading config from {args.config}")
    config = load_config(args.config)
    
    # Apply CLI overrides
    if args.model:
        config["model"]["name"] = args.model
    if args.output:
        config["output_dir"] = args.output
    if args.seed:
        config["seed"] = args.seed
    if args.num_iterations:
        config["training"]["num_iterations"] = args.num_iterations
    if args.batch_size:
        config["training"]["batch_size"] = args.batch_size
    
    # Set seed
    seed = config.get("seed", 42)
    set_seed(seed)
    logger.info(f"Random seed: {seed}")
    
    # Build trainer config
    trainer_config = RLVRConfig(
        model_name=config["model"]["name"],
        learning_rate=config["training"]["optimizer"]["learning_rate"],
        num_iterations=config["training"]["num_iterations"],
        batch_size=config["training"]["batch_size"],
        num_samples_per_prompt=config["rollout"]["num_samples_per_prompt"],
        max_response_length=config["training"]["max_response_length"],
        gradient_checkpointing=config["training"]["gradient_checkpointing"],
        temperature=config["rollout"]["temperature"],
        top_p=config["rollout"]["top_p"],
        top_k=config["rollout"]["top_k"],
        clip_ratio_upper=config["rl"]["clip_ratio_upper"],
        kl_coeff=config["rl"]["kl_coeff"],
        entropy_coeff=config["rl"]["entropy_coeff"],
        max_steps=config["environment"]["max_steps"],
        eval_every=config["training"]["eval_every"],
        early_stopping_patience=config["training"]["early_stopping_patience"],
        output_dir=config.get("output_dir", "outputs/rlvr"),
        seed=seed,
    )
    
    # Generate or load training data
    env_config = config["environment"]
    data_dir = os.path.join("data", "train")
    os.makedirs(data_dir, exist_ok=True)
    
    train_data_path = os.path.join(data_dir, "frozen_lake_train.json")
    eval_data_path = os.path.join(data_dir, "frozen_lake_eval.json")
    
    if os.path.exists(train_data_path) and os.path.exists(eval_data_path):
        logger.info("Loading existing data...")
        with open(train_data_path) as f:
            train_instances = json.load(f)
        with open(eval_data_path) as f:
            eval_instances = json.load(f)
    else:
        logger.info("Generating training data...")
        train_instances = generate_dataset(
            num_instances=env_config["num_train_instances"],
            grid_size_min=env_config["grid_size_min"],
            grid_size_max=env_config["grid_size_max"],
            frozen_prob_min=env_config["frozen_prob_min"],
            frozen_prob_max=env_config["frozen_prob_max"],
            base_seed=seed,
        )
        eval_instances = generate_dataset(
            num_instances=env_config["num_eval_instances"],
            grid_size_min=env_config["grid_size_min"],
            grid_size_max=env_config["grid_size_max"],
            frozen_prob_min=env_config["frozen_prob_min"],
            frozen_prob_max=env_config["frozen_prob_max"],
            base_seed=seed + 100000,
        )
        
        with open(train_data_path, "w") as f:
            json.dump(train_instances, f)
        with open(eval_data_path, "w") as f:
            json.dump(eval_instances, f)
        logger.info(f"Generated {len(train_instances)} train + {len(eval_instances)} eval instances")
    
    # Load model
    logger.info(f"Loading model: {trainer_config.model_name}")
    model, tokenizer = load_model_and_tokenizer(
        trainer_config.model_name,
        dtype=config["model"]["dtype"],
    )
    
    # Load reference model (frozen copy for KL regularization)
    logger.info("Loading reference model...")
    ref_model = load_reference_model(
        trainer_config.model_name,
        dtype=config["model"]["dtype"],
    )
    
    # Create trainer and run
    trainer = RLVRTrainer(
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        config=trainer_config,
        train_instances=train_instances,
        eval_instances=eval_instances,
    )
    
    logger.info("=" * 60)
    logger.info("Starting RLVR Training")
    logger.info("=" * 60)
    
    results = trainer.train()
    
    logger.info("=" * 60)
    logger.info("RLVR Training Complete")
    logger.info(f"Best eval reward: {results['best_eval_reward']:.4f}")
    logger.info(f"Total time: {results['total_time_seconds']:.1f}s")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
