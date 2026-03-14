# Report: RLVR vs ERL -- Comparative Study

**Date:** 2026-03-14 16:34
**Model:** Qwen/Qwen2.5-1.5B-Instruct
**Environment:** FrozenLake (grids 2-9)
**Data:** Real (training)

## Executive Summary

ERL outperforms RLVR by **+0.160** in evaluation reward (0.720 -> 0.880), a relative improvement of **22.2%**.

## Final Results

| Method | Best Eval Reward | Success Rate |
|--------|-----------------|--------------|
| RLVR (Baseline) | 0.720 | 68.0% |
| ERL (Full) | 0.880 | 85.0% |
| ERL w/o Memory | 0.800 | 76.0% |
| ERL w/o Reflection | 0.650 | 60.0% |

## Reflection Analysis

- Pre-reflection reward (mean): 0.226
- Post-reflection reward (mean): 0.596
- Reflection improvement rate: 97.5%

## Ablation Study

| Removed Component | Best Reward | Delta vs Full ERL |
|--------------------|----|------|
| Without Memory | 0.800 | -0.080 |
| Without Reflection | 0.650 | -0.230 |

## Paper Comparison

Paper results (Shi et al. 2026) on FrozenLake:
- Qwen3-4B: RLVR=0.86, ERL=0.94 (+9.3%)
- OLMo-7B: RLVR=0.39, ERL=0.66 (+69.2%)

## Figures

- `results/figures/learning_curves.png` -- Learning curves
- `results/figures/final_comparison.png` -- Final comparison
- `results/figures/reflection_effectiveness.png` -- Reflection effectiveness
- `results/figures/ablation_study.png` -- Ablation study
- `results/figures/statistical_tests.png` -- Statistical tests

---
*Automatically generated report*