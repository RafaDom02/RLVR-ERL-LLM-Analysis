"""Launch ERL (Experiential Reinforcement Learning) training.

Usage:
    python scripts/run_erl.py --config configs/erl_config.yaml
    python scripts/run_erl.py --model Qwen/Qwen2.5-1.5B-Instruct --output outputs/erl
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.environments.env_utils import generate_dataset
from src.models.model_loader import load_model_and_tokenizer, load_reference_model
from src.trainers.erl_trainer import ERLTrainer, ERLConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        config = yaml.safe_load(f)
    if "_base_" in config:
        base_path = os.path.join(os.path.dirname(config_path), config["_base_"])
        with open(base_path) as f:
            base_config = yaml.safe_load(f)
        merged = {**base_config, **config}
        del merged["_base_"]
        return merged
    return config


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="Run ERL training")
    parser.add_argument("--config", type=str, default="configs/erl_config.yaml")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num_iterations", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--no_memory", action="store_true", help="Ablation: disable memory")
    parser.add_argument("--no_reflection", action="store_true", help="Ablation: disable reflection")
    args = parser.parse_args()
    
    logger.info(f"Loading config from {args.config}")
    config = load_config(args.config)
    
    # CLI overrides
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
    
    seed = config.get("seed", 42)
    set_seed(seed)
    
    # Determine ERL mode
    enable_memory = config.get("erl", {}).get("enable_memory", True)
    enable_reflection = config.get("erl", {}).get("enable_reflection", True)
    
    if args.no_memory:
        enable_memory = False
    if args.no_reflection:
        enable_reflection = False
        enable_memory = False  # No memory without reflection
    
    # Build ERL config
    erl_section = config.get("erl", {})
    trainer_config = ERLConfig(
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
        reward_threshold=erl_section.get("reward_threshold", 1.0),
        enable_memory=enable_memory,
        enable_reflection=enable_reflection,
        internalization_enabled=erl_section.get("internalization", {}).get("enabled", True),
        distill_weight=erl_section.get("internalization", {}).get("distill_weight", 1.0),
        memory_max_size=erl_section.get("memory", {}).get("max_size", 50),
        memory_strategy=erl_section.get("memory", {}).get("update_strategy", "overwrite"),
        max_steps=config["environment"]["max_steps"],
        eval_every=config["training"]["eval_every"],
        early_stopping_patience=config["training"]["early_stopping_patience"],
        output_dir=config.get("output_dir", "outputs/erl"),
        seed=seed,
    )
    
    # Adjust output dir based on ablation mode
    if not enable_reflection:
        trainer_config.output_dir = trainer_config.output_dir.rstrip("/") + "_no_reflection"
    elif not enable_memory:
        trainer_config.output_dir = trainer_config.output_dir.rstrip("/") + "_no_memory"
    
    # Generate/load data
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
    
    logger.info("Loading reference model...")
    ref_model = load_reference_model(
        trainer_config.model_name,
        dtype=config["model"]["dtype"],
    )
    
    # Create trainer
    trainer = ERLTrainer(
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        config=trainer_config,
        train_instances=train_instances,
        eval_instances=eval_instances,
    )
    
    mode_label = "ERL"
    if not enable_memory:
        mode_label += " (w/o Memory)"
    if not enable_reflection:
        mode_label = "ERL (w/o Reflection)"
    
    logger.info("=" * 60)
    logger.info(f"Starting {mode_label} Training")
    logger.info("=" * 60)
    
    results = trainer.train()
    
    logger.info("=" * 60)
    logger.info(f"{mode_label} Training Complete")
    logger.info(f"Best eval reward: {results['best_eval_reward']:.4f}")
    logger.info(f"Total time: {results['total_time_seconds']:.1f}s")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
