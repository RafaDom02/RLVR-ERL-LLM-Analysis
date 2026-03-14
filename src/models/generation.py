"""Generation utilities for sampling responses from LLMs."""

from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.no_grad()
def generate_response(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    max_new_tokens: int = 2048,
    temperature: float = 0.7,
    top_p: float = 0.8,
    top_k: int = 20,
    num_return_sequences: int = 1,
    do_sample: bool = True,
) -> list[str]:
    """Generate one or more responses from a model given a prompt.
    
    Args:
        model: The language model.
        tokenizer: The tokenizer.
        prompt: Input prompt text.
        max_new_tokens: Maximum tokens to generate.
        temperature: Sampling temperature.
        top_p: Nucleus sampling threshold.
        top_k: Top-k sampling.
        num_return_sequences: Number of completions to return.
        do_sample: Whether to sample (True) or greedy decode (False).
        
    Returns:
        List of generated response strings.
    """
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "temperature": temperature if do_sample else 1.0,
        "top_p": top_p if do_sample else 1.0,
        "top_k": top_k if do_sample else 0,
        "num_return_sequences": num_return_sequences,
        "pad_token_id": tokenizer.pad_token_id,
    }
    
    outputs = model.generate(**inputs, **generation_kwargs)
    
    # Decode only the new tokens (excluding the prompt)
    prompt_length = inputs["input_ids"].shape[1]
    responses = []
    for output in outputs:
        response_tokens = output[prompt_length:]
        response_text = tokenizer.decode(response_tokens, skip_special_tokens=True)
        responses.append(response_text)
    
    return responses


def build_chat_messages(
    system_prompt: str,
    user_message: str,
    history: Optional[list[dict]] = None,
) -> list[dict]:
    """Build chat messages in the standard format.
    
    Args:
        system_prompt: System-level instruction.
        user_message: The current user message.
        history: Optional conversation history.
        
    Returns:
        List of message dicts for chat template formatting.
    """
    messages = [{"role": "system", "content": system_prompt}]
    
    if history:
        messages.extend(history)
    
    messages.append({"role": "user", "content": user_message})
    
    return messages


def apply_chat_template(
    tokenizer: AutoTokenizer,
    messages: list[dict],
    add_generation_prompt: bool = True,
) -> str:
    """Apply the tokenizer's chat template to format messages.
    
    Args:
        tokenizer: The tokenizer with a chat template.
        messages: List of message dicts.
        add_generation_prompt: Whether to add the assistant prefix.
        
    Returns:
        Formatted prompt string.
    """
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )


def parse_action_from_response(response: str) -> Optional[str]:
    """Extract the action from an LLM response.
    
    The paper's format expects the action inside triple backticks:
        ```Up```
    
    Args:
        response: The full model response.
        
    Returns:
        Extracted action string or None if parsing fails.
    """
    import re
    
    # Try to find action in triple backticks
    pattern = r"```\s*(\w+)\s*```"
    matches = re.findall(pattern, response)
    
    if matches:
        return matches[-1]  # Take the last match (final action)
    
    # Fallback: look for action keywords in the last line
    valid_actions = {"up", "down", "left", "right"}
    lines = response.strip().split("\n")
    
    for line in reversed(lines):
        line_lower = line.strip().lower()
        for action in valid_actions:
            if action in line_lower:
                return action.capitalize()
    
    return None
