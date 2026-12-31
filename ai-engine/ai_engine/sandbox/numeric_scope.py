"""Compatibility checks for restricted numeric repair.

Uses the existing AST interpreter's validation rules.
Never executes source or broadens supported Python syntax.
"""

from ai_engine.sandbox.behavioral import (
    UnsupportedBehavior,
    prepare,
)


NUMERIC_SCOPE_PROMPT = (
    " Restricted numeric repair mode is active. "
    "Use numeric literals, existing positional parameters, "
    "arithmetic, explicit binary comparisons, return statements, "
    "if/else statements and conditional expressions. "
    "Supported arithmetic: +, -, *, /, //, %. "
    "Conditions must use one explicit comparison: "
    "==, !=, <, <=, > or >=. "
    "Do not use function calls, including min, max or abs. "
    "Express numeric bounds with explicit comparisons and branches. "
    "Do not use numeric truthiness as a condition. "
    "Do not use assignments, imports, attributes, loops, "
    "containers, boolean operators or exponentiation. "
    "Never hardcode results for individual example inputs. "
    "If the repair cannot fit this scope, abstain."
)


def scoped_prompt(base_prompt):
    return base_prompt + NUMERIC_SCOPE_PROMPT


def compatibility_reason(source, function_name):
    """Return None when AST validation accepts the target."""

    try:
        prepare(source, function_name)

    except (
        UnsupportedBehavior,
        UnicodeError,
        RecursionError,
        OverflowError,
    ) as error:

        return str(error)

    return None
