"""Model loading utilities with HuggingFace Transformers."""

from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model_and_tokenizer(
    model_name: str,
    dtype: str = "bfloat16",
    device_map: str = "auto",
    trust_remote_code: bool = True,
) -> tuple:
    """Load a pretrained language model and tokenizer.
    
    Args:
        model_name: HuggingFace model identifier.
        dtype: Torch dtype string ("bfloat16", "float16", "float32").
        device_map: Device placement strategy.
        trust_remote_code: Whether to trust remote code for custom models.
        
    Returns:
        Tuple of (model, tokenizer).
    """
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(dtype, torch.bfloat16)
    
    print(f"Loading model: {model_name} (dtype={dtype})")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        padding_side="left",
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
    )
    
    print(f"Model loaded: {model.num_parameters() / 1e9:.1f}B parameters")
    
    return model, tokenizer


def load_reference_model(
    model_name: str,
    dtype: str = "bfloat16",
    device_map: str = "auto",
) -> AutoModelForCausalLM:
    """Load a frozen reference model for KL regularization.
    
    The reference model is kept frozen throughout training and used
    to compute KL divergence penalties in the GRPO/PPO objective.
    """
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(dtype, torch.bfloat16)
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=device_map,
    )
    
    # Freeze all parameters
    for param in model.parameters():
        param.requires_grad = False
    
    model.eval()
    return model
