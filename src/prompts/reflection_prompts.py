"""Self-reflection and retry prompt templates for ERL.

Based on the ERL paper (Shi et al., 2026), Tables 4-5 and Table 9.
"""

# Table 4: Self-reflection prompt for FrozenLake/Sokoban
REFLECTION_PROMPT = """You are a chief scientific strategist and master tactician.

Your mission is to analyze extensive field data from numerous operations to distill and refine \
the Master Rulebook of a complex game.

You will be presented with a large collection of highly successful trajectories and critical \
failure trajectories, collected over a long period.

Your primary task is to perform a deep, comparative analysis to understand the fundamental \
principles of victory and defeat.

Act as a grand strategist, identifying universal patterns and high-level causal relationships. \
Your goal is to synthesize these insights to produce the next generation's Master Rulebook, \
making it more robust, accurate, and effective.

Core Principles:
- Think Long-Term: focus on universal, strategic truths that hold across diverse scenarios.
- Learn from Contrast: extract insights by comparing winners and losers.
- Synthesize and Consolidate: produce a single unified theory.
- Be Authoritative and Concise: state rules as definitive principles.

Your output MUST be a single consolidated <prompt> block representing the new Master Rulebook:

<prompt>
<game_rules>
**1. Symbol Meanings:** [...]
**2. Information & Interpretation:** [...]
**3. Gameplay & Actions:** [...]
**4. Action Effects:** [...]
**5. Game Objective & Termination:** [...]
</game_rules>
<strategy>
**1. Core Strategies:** [...]
**2. Tactical Tips:** [...]
</strategy>
</prompt>"""


# Table 9: Generic second-attempt prompt (used in no-reflection ablation)
GENERIC_RETRY_PROMPT = """You will be presented with a previous attempt's observations, actions, \
rewards, and feedback. Use this information as context to make a better next-attempt decision policy. \
Follow the action/output format exactly.

{trajectory}"""


def build_reflection_prompt(
    trajectory_text: str,
    reward: float,
    memory: str = "",
) -> str:
    """Build the full reflection prompt for ERL.
    
    This is the prompt given to the model after a failed first attempt,
    asking it to analyze what went wrong and produce a reflection (Δ).
    
    Args:
        trajectory_text: Full text of the first attempt's interaction.
        reward: Reward received from the first attempt.
        memory: Optional cross-episode reflection memory (m).
        
    Returns:
        Complete reflection prompt.
    """
    parts = [REFLECTION_PROMPT]
    
    if memory:
        parts.append(f"\n## Previous Successful Reflections (Memory)\n{memory}")
    
    parts.append(f"\n## Current Episode Data")
    parts.append(f"Reward received: {reward}")
    parts.append(f"\n### Interaction Trajectory:\n{trajectory_text}")
    parts.append(
        "\nAnalyze the trajectory above. What went wrong? What patterns lead to "
        "success vs failure? Produce your updated Master Rulebook."
    )
    
    return "\n".join(parts)


def build_retry_prompt_with_reflection(
    task_prompt: str,
    reflection: str,
) -> str:
    """Build the second-attempt prompt conditioned on reflection.
    
    In ERL, the second attempt is guided by the reflection Δ:
        y^(2) ~ π_θ(· | x, Δ)
    
    Args:
        task_prompt: The original task prompt (x).
        reflection: The generated reflection (Δ).
        
    Returns:
        Prompt for the second attempt.
    """
    return f"""Based on your strategic analysis, here is your updated approach:

{reflection}

Now apply this refined strategy to solve the following task:

{task_prompt}"""


def build_generic_retry_prompt(
    task_prompt: str,
    trajectory_text: str,
) -> str:
    """Build a generic retry prompt WITHOUT structured reflection.
    
    Used in the ablation study (ERL w/o Reflection, Table 9 in paper).
    The model gets the raw first-attempt trajectory but no structured
    reflection signal — just a generic instruction to improve.
    
    Args:
        task_prompt: The original task prompt.
        trajectory_text: Full first-attempt trajectory text.
        
    Returns:
        Generic retry prompt.
    """
    return GENERIC_RETRY_PROMPT.format(trajectory=trajectory_text) + f"\n\n{task_prompt}"
