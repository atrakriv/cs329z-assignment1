"""Prompt templates live as .txt files next to this module.

User templates use string.Template placeholders ($name), so literal JSON
braces in a prompt need no escaping. Write a literal dollar sign as $$.
"""
from functools import cache
from pathlib import Path
from string import Template

_DIR = Path(__file__).parent

# load static prompts
@cache
def load_prompt(name: str) -> str:
    """
    Input:
        email_qa_rule_final.txt: No more searches are allowed: answer now, or give a null answer.
    Output:
        'No more searches are allowed: answer now, or give a null answer.'
    """
    return (_DIR / f"{name}.txt").read_text(encoding="utf-8").strip()


# render templates with variables
def render_prompt(name: str, **values) -> str:
    """
    Input:
        email_qa_rule_more.txt: You may ask for another search ($left left) or answer.
    Output:
        'You may ask for another search (2 left) or answer.'
    """
    return Template(load_prompt(name)).substitute(**values)
