# RLVR vs ERL: Comparative Study for LLM Training

## Overview

This project implements a comparative study between **classic RLVR** (Reinforcement Learning with Verifiable Rewards) and **ERL** (Experiential Reinforcement Learning), the novel training paradigm proposed in [Shi et al., 2026](https://arxiv.org/abs/2602.13949).

### Key Research Question
> **Is the experience–reflection–consolidation loop of ERL superior to standard RLVR for training LLM agents in sparse-reward environments?**

## 🔬 What is ERL?

ERL augments standard RLVR with an explicit **experience–reflection–consolidation** loop:

1. **Attempt**: The model generates an initial response to a task
2. **Feedback**: The environment provides sparse reward and textual feedback
3. **Reflection**: The model generates a self-reflection analyzing what went wrong
4. **Retry**: A refined second attempt is produced, guided by the reflection
5. **Internalization**: Successful corrections are distilled into the base policy (no reflection needed at inference)
6. **Memory**: Effective reflections are stored for cross-episode reuse

```
RLVR:  Task → Attempt → Reward → Policy Update (repeat)
ERL:   Task → Attempt₁ → Feedback → Reflection → Attempt₂ → Reward → Policy Update + Distillation
```

## Project Structure

```
RLVR-ERL-LLM-Analysis/
├── README.md                       # This file
├── requirements.txt                # Python dependencies
├── configs/
│   ├── base_config.yaml            # Shared training configuration
│   ├── rlvr_config.yaml            # RLVR-specific settings
│   └── erl_config.yaml             # ERL-specific settings
├── src/
│   ├── __init__.py
│   ├── environments/
│   │   ├── __init__.py
│   │   ├── base_env.py             # Abstract environment interface
│   │   ├── frozen_lake.py          # FrozenLake grid environment
│   │   └── env_utils.py            # Procedural generation utilities
│   ├── models/
│   │   ├── __init__.py
│   │   ├── model_loader.py         # HuggingFace model loading
│   │   └── generation.py           # Sampling and generation helpers
│   ├── trainers/
│   │   ├── __init__.py
│   │   ├── grpo.py                 # GRPO optimizer (shared backbone)
│   │   ├── rlvr_trainer.py         # Standard RLVR training loop
│   │   └── erl_trainer.py          # ERL training loop (reflection + internalization)
│   ├── memory/
│   │   ├── __init__.py
│   │   └── reflection_memory.py    # Cross-episode reflection memory store
│   ├── prompts/
│   │   ├── __init__.py
│   │   ├── system_prompts.py       # System prompts for environments
│   │   └── reflection_prompts.py   # Self-reflection prompt templates
│   └── evaluation/
│       ├── __init__.py
│       ├── evaluator.py            # Evaluation loop
│       └── metrics.py              # Reward, success rate, etc.
├── scripts/
│   ├── run_rlvr.py                 # Launch RLVR training
│   ├── run_erl.py                  # Launch ERL training
│   ├── run_ablation.py             # Launch ablation experiments
│   ├── run_evaluation.py           # Standalone evaluation
│   └── run_all_experiments.py      # Full comparative pipeline
├── analysis/
│   ├── plot_results.py             # Generate comparison plots
│   ├── statistical_tests.py        # Significance testing
│   └── generate_report.py          # Auto-generate LaTeX/Markdown report
├── data/
│   ├── train/                      # Generated training instances
│   └── eval/                       # Generated evaluation instances
├── outputs/                        # Training checkpoints & logs
│   ├── rlvr/
│   ├── erl/
│   └── ablations/
└── results/                        # Final results & figures
    ├── figures/
    └── tables/
```

## Experimental Design

### Environments
| Environment | Grid Size | Reward | Episodes | Eval Set |
|-------------|-----------|--------|----------|----------|
| FrozenLake  | 2×2 to 9×9 | Sparse (0/1) | 10,000 | 100 |

### Models
| Model | Parameters | Purpose |
|-------|-----------|---------|
| Qwen2.5-1.5B-Instruct | 1.5B | Primary (GPU-friendly) |
| Qwen2.5-3B-Instruct | 3B | Scale comparison (optional) |

### Methods Compared
| Method | Description | Rollouts/Task |
|--------|-------------|---------------|
| **RLVR** | Standard policy gradient with outcome reward | 10 |
| **ERL** | Experience-reflection-consolidation loop | 4 per attempt |
| **ERL w/o Memory** | ERL without cross-episode reflection storage | 4 per attempt |
| **ERL w/o Reflection** | Two attempts with generic retry (no structured reflection) | 4 per attempt |

### Metrics
- **Final Evaluation Reward**: Average reward on held-out eval set
- **Learning Efficiency**: Reward curve vs training steps / wall-clock time
- **Reflection Effectiveness**: Pre-reflection vs post-reflection reward
- **Convergence Speed**: Steps to reach X% of maximum reward

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Environment Data
```bash
python scripts/run_all_experiments.py --phase generate_data
```

### 3. Run Full Comparative Study
```bash
# Run RLVR baseline
python scripts/run_rlvr.py --config configs/rlvr_config.yaml

# Run ERL
python scripts/run_erl.py --config configs/erl_config.yaml

# Run ablations
python scripts/run_ablation.py --config configs/erl_config.yaml --ablation no_memory
python scripts/run_ablation.py --config configs/erl_config.yaml --ablation no_reflection
```

### 4. Generate Analysis & Report
```bash
python analysis/plot_results.py --results_dir outputs/
python analysis/generate_report.py
```

## Expected Results (Based on Paper)

| Task | RLVR | ERL | ERL w/o Mem | ERL w/o Refl |
|------|------|-----|-------------|--------------|
| FrozenLake (Qwen3-4B) | 0.86 | **0.94** | 0.86 | 0.60 |
| FrozenLake (OLMo-7B) | 0.39 | **0.66** | 0.64 | 0.54 |

> Note: Our experiments use smaller models (1.5B/3B), so absolute numbers will differ. The study focuses on **relative differences** between methods.

## Hardware Requirements

| Configuration | GPUs | VRAM | Estimated Time |
|--------------|------|------|----------------|
| Minimum (1.5B model) | 1× A100/H100 | 40 GB | ~12h per method |
| Recommended (1.5B model) | 2× A100/H100 | 80 GB total | ~6h per method |
| Full paper setup (7B model) | 8× H100 | 640 GB total | ~24h per method |

For this small test, an RTX 3060 Ti was used with minimized hyperparameters.

## References

```bibtex
@article{shi2026erl,
  title={Experiential Reinforcement Learning},
  author={Shi, Taiwei and Chen, Sihao and Jiang, Bowen and Song, Linxin and Yang, Longqi and Zhao, Jieyu},
  journal={arXiv preprint arXiv:2602.13949},
  year={2026}
}
```

## License

MIT License - See LICENSE for details.
