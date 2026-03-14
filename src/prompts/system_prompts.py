"""System prompts for FrozenLake environment.

Taken directly from the ERL paper (Shi et al., 2026), Tables 2-3.
The prompts intentionally avoid providing game rules — the model must
learn environment dynamics through interaction.
"""

# Table 2 from paper: Initial system prompt for FrozenLake and Sokoban
FROZEN_LAKE_SYSTEM_PROMPT = """You are an agent playing a game on a grid, acting as a reasoning engine. \
Your decisions are based on your current game rules (your best guess of how the game works) \
and your strategic playbook (your learned strategies). These may be incomplete or incorrect. \
Your only way to interact with the environment is by choosing your NEXT ACTION.

## Instructions
1. Analyze State: Summarize the current state.
2. Predict Long-term Value of Outcomes: Evaluate the strategic value and potential of the current state for the future.
3. Predict Immediate Consequences: For the top two candidate actions, predict their consequences using a "result-because" structure.
4. Select the Best Action: Choose the action leading to the most advantageous future state.

## Required response structure
<reason>
**1. Analysis of the Current State:** [Summary of the board state.]
**2. Prediction of the Value of Current States:** [Assessment] - Value: High / Medium / Low
**3. Prediction of Immediate Consequences:** [Top 2 candidate actions]
</reason>

Then output the NEXT ACTION inside triple backticks, e.g., ```Up```.

Always remember:
- Valid actions: Up, Down, Left, Right.
- Think step by step, but make the final line only the next action wrapped in triple backticks."""


def get_task_prompt(observation: str, step: int = 0) -> str:
    """Format a task observation into the user prompt.
    
    Following Table 6 from the paper.
    
    Args:
        observation: Text grid observation.
        step: Current step number.
        
    Returns:
        Formatted user prompt.
    """
    prompt = f"""Current Observation ({step}):
{observation}

You have not achieved the goal yet. Please give the next action.

## Action space
Up | Down | Left | Right

## Output requirement
Return reasoning in <reason>...</reason> and final action in triple backticks, e.g., ```Right```."""
    
    return prompt


def get_task_prompt_with_feedback(
    observation: str,
    step: int,
    feedback: str,
) -> str:
    """Format a task observation with environment feedback.
    
    Args:
        observation: Current text grid.
        step: Step number.
        feedback: Feedback from the last action.
        
    Returns:
        Formatted user prompt with feedback.
    """
    prompt = f"""Current Observation ({step}):
{observation}

Feedback: {feedback}

## Action space
Up | Down | Left | Right

## Output requirement
Return reasoning in <reason>...</reason> and final action in triple backticks, e.g., ```Right```."""
    
    return prompt
