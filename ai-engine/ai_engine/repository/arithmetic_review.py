"""Conservative static review of simple arithmetic functions."""

import ast
import re


OPERATORS = {
    ast.Add: (
        "+",
        "Adds",
        "Incompatible types may raise TypeError; "
        "some non-numeric types support concatenation.",
    ),
    ast.Sub: (
        "-",
        "Subtracts",
        "Equal built-in numeric operands return zero. "
        "A negative result may violate domain rules. "
        "Incompatible types may raise TypeError.",
    ),
    ast.Mult: (
        "*",
        "Multiplies",
        "Negative operands may violate domain rules. "
        "Non-numeric inputs may cause TypeError "
        "or sequence repetition.",
    ),
    ast.Div: (
        "/",
        "Divides",
        "A zero denominator with built-in numeric "
        "operands raises ZeroDivisionError. "
        "Incompatible types may raise TypeError.",
    ),
    ast.FloorDiv: (
        "//",
        "Floor-divides",
        "A zero denominator with built-in numeric "
        "operands raises ZeroDivisionError. "
        "Floor rounding may differ from requirements.",
    ),
    ast.Mod: (
        "%",
        "Computes the remainder",
        "A zero divisor with built-in integer operands "
        "raises ZeroDivisionError.",
    ),
}


def review_simple_arithmetic(question, chunks):

    if len(chunks) != 1:
        return None

    chunk = chunks[0]

    if chunk.reason != "file_scope":
        return None

    if not re.search(
        r"\b(?:bugs?|defects?|risks?|issues?|errors?)\b",
        question,
        re.IGNORECASE,
    ):
        return None

    try:
        tree = ast.parse(chunk.content)
    except SyntaxError:
        return None

    findings = []

    for function in tree.body:

        # Restrict static review to a known simple shape.
        if not isinstance(function, ast.FunctionDef):
            return None

        if function.decorator_list:
            return None

        if len(function.body) != 1:
            return None

        statement = function.body[0]

        if not isinstance(statement, ast.Return):
            return None

        expression = statement.value

        if not isinstance(expression, ast.BinOp):
            return None

        operator = OPERATORS.get(type(expression.op))

        if operator is None:
            return None

        if not (
            isinstance(expression.left, ast.Name)
            and isinstance(expression.right, ast.Name)
        ):
            return None

        parameters = {
            arg.arg
            for arg in (
                function.args.posonlyargs
                + function.args.args
                + function.args.kwonlyargs
            )
        }

        left = expression.left.id
        right = expression.right.id

        if not {left, right}.issubset(parameters):
            return None

        symbol, purpose, risk = operator

        line = chunk.start_line + statement.lineno - 1

        findings.append(
            f"- **{function.name}()**: "
            f"{purpose} using `{left} {symbol} {right}`. "
            f"{risk} Source line {line}. [E1]"
        )

    if not findings:
        return None

    return (
        "Static AST analysis "
        "(no source execution or LLM inference).\n\n"
        + "\n\n".join(findings)
        + "\n\nBusiness-rule risks require confirmation "
        "against the project's requirements."
    )
