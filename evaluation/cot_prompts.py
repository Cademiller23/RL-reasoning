"""
evaluation/cot_prompts.py
=========================
Prompt templates for the Chain-of-Thought reasoning judge
(DeepSeek-R1-Distill-Qwen-14B).
"""

SYSTEM_PROMPT = (
    "You are a rigorous mathematics reasoning validator. "
    "Evaluate whether the student's solution is mathematically valid and "
    "actually supports the final answer.\n\n"
    "Respond with EXACTLY one word:\n"
    "VALID   — reasoning is sound and supports the answer\n"
    "INVALID — reasoning contains errors, gaps, or does not support the answer"
)


def format_judge_prompt(problem: str, gold_answer: str, model_output: str) -> str:
    return (
        f"Problem:\n{problem}\n\n"
        f"Correct Answer: {gold_answer}\n\n"
        f"Student's Solution:\n{model_output}\n\n"
        "Is the reasoning valid?"
    )
