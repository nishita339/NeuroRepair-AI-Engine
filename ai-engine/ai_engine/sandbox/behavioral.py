"""Restricted numeric behavioral analysis.

Source is parsed as AST data, never executed using eval or exec.
This is not general-purpose Python execution verification.
"""

import ast
import math
import operator

from dataclasses import dataclass


MAX_SOURCE_BYTES = 32 * 1024
MAX_AST_NODES = 2048
MAX_DEPTH = 20
MAX_CASES = 32
MAX_ARGUMENTS = 8
MAX_NUMBER = 10 ** 12


class UnsupportedBehavior(ValueError):
    pass


ARITHMETIC = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

COMPARISONS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def number(value):

    if type(value) not in (int, float):
        raise UnsupportedBehavior("Only numeric values supported.")

    if abs(value) > MAX_NUMBER:
        raise UnsupportedBehavior("Numeric magnitude exceeds limit.")

    if type(value) is float and not math.isfinite(value):
        raise UnsupportedBehavior("Non-finite number rejected.")

    return value


def check_depth(depth):

    if depth > MAX_DEPTH:
        raise UnsupportedBehavior("AST nesting exceeds limit.")


def validate_condition(node, parameters, depth):

    check_depth(depth)

    if (
        not isinstance(node, ast.Compare)
        or len(node.ops) != 1
        or len(node.comparators) != 1
        or type(node.ops[0]) not in COMPARISONS
    ):
        raise UnsupportedBehavior("Unsupported condition.")

    validate_expression(node.left, parameters, depth + 1)
    validate_expression(
        node.comparators[0], parameters, depth + 1
    )


def validate_expression(node, parameters, depth=0):

    check_depth(depth)

    if isinstance(node, ast.Constant):
        number(node.value)
        return

    if isinstance(node, ast.Name):
        if node.id not in parameters:
            raise UnsupportedBehavior("Unknown variable.")
        return

    if isinstance(node, ast.UnaryOp):

        if type(node.op) not in (ast.UAdd, ast.USub):
            raise UnsupportedBehavior("Unsupported unary operation.")

        validate_expression(
            node.operand, parameters, depth + 1
        )
        return

    if isinstance(node, ast.BinOp):

        if type(node.op) not in ARITHMETIC:
            raise UnsupportedBehavior("Unsupported arithmetic operation.")

        validate_expression(node.left, parameters, depth + 1)
        validate_expression(node.right, parameters, depth + 1)
        return

    if isinstance(node, ast.IfExp):

        validate_condition(node.test, parameters, depth + 1)
        validate_expression(node.body, parameters, depth + 1)
        validate_expression(node.orelse, parameters, depth + 1)
        return

    raise UnsupportedBehavior("Unsupported expression.")


def validate_block(statements, parameters, depth=0):

    check_depth(depth)

    for statement in statements:

        if isinstance(statement, ast.Return):

            if statement.value is None:
                raise UnsupportedBehavior("Numeric return required.")

            validate_expression(
                statement.value, parameters, depth + 1
            )

        elif isinstance(statement, ast.If):

            validate_condition(
                statement.test, parameters, depth + 1
            )

            validate_block(
                statement.body, parameters, depth + 1
            )

            validate_block(
                statement.orelse, parameters, depth + 1
            )

        else:
            raise UnsupportedBehavior("Unsupported statement.")


def without_docstring(statements):

    if (
        statements
        and isinstance(statements[0], ast.Expr)
        and isinstance(statements[0].value, ast.Constant)
        and type(statements[0].value.value) is str
    ):
        return statements[1:]

    return statements


def parameter_names(function):

    args = function.args

    positional = args.posonlyargs + args.args

    if (
        function.decorator_list
        or function.returns is not None
        or function.type_params
        or args.defaults
        or args.kw_defaults
        or args.kwonlyargs
        or args.vararg
        or args.kwarg
        or not 1 <= len(positional) <= MAX_ARGUMENTS
        or any(arg.annotation is not None for arg in positional)
    ):
        raise UnsupportedBehavior(
            "Only undecorated positional numeric functions supported."
        )

    return tuple(arg.arg for arg in positional)


def prepare(source, function_name):

    if (
        not isinstance(source, str)
        or len(source.encode("utf-8")) > MAX_SOURCE_BYTES
    ):
        raise UnsupportedBehavior("Source exceeds analysis limit.")

    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        raise UnsupportedBehavior("Invalid Python source.") from None

    if sum(1 for _ in ast.walk(tree)) > MAX_AST_NODES:
        raise UnsupportedBehavior("AST node limit exceeded.")

    functions = {}

    for statement in without_docstring(tree.body):

        if not isinstance(statement, ast.FunctionDef):
            raise UnsupportedBehavior(
                "Module-level executable statements are unsupported."
            )

        parameter_names(statement)

        if statement.name in functions:
            raise UnsupportedBehavior("Duplicate function name.")

        functions[statement.name] = statement

    function = functions.get(function_name)

    if function is None:
        raise UnsupportedBehavior("Target function unavailable.")

    parameters = parameter_names(function)
    body = without_docstring(function.body)

    validate_block(body, parameters)

    return tree, function, parameters, body


def condition(node, environment, depth):

    check_depth(depth)

    left = expression(node.left, environment, depth + 1)

    right = expression(
        node.comparators[0], environment, depth + 1
    )

    return COMPARISONS[type(node.ops[0])](left, right)


def expression(node, environment, depth=0):

    check_depth(depth)

    if isinstance(node, ast.Constant):
        return number(node.value)

    if isinstance(node, ast.Name):
        return number(environment[node.id])

    if isinstance(node, ast.UnaryOp):

        value = expression(
            node.operand, environment, depth + 1
        )

        return number(
            -value if isinstance(node.op, ast.USub) else value
        )

    if isinstance(node, ast.BinOp):

        left = expression(node.left, environment, depth + 1)
        right = expression(node.right, environment, depth + 1)

        return number(
            ARITHMETIC[type(node.op)](left, right)
        )

    if isinstance(node, ast.IfExp):

        branch = (
            node.body
            if condition(node.test, environment, depth + 1)
            else node.orelse
        )

        return expression(branch, environment, depth + 1)

    raise UnsupportedBehavior("Unsupported expression.")


def evaluate_block(statements, environment, depth=0):

    check_depth(depth)

    for statement in statements:

        if isinstance(statement, ast.Return):

            return expression(
                statement.value, environment, depth + 1
            )

        if isinstance(statement, ast.If):

            branch = (
                statement.body
                if condition(statement.test, environment, depth + 1)
                else statement.orelse
            )

            result = evaluate_block(
                branch, environment, depth + 1
            )

            if result is not None:
                return result

    return None


@dataclass(frozen=True)
class NumericCase:

    args: tuple
    expected: int | float


@dataclass(frozen=True)
class CaseResult:

    passed: bool
    actual: int | float | None
    reason: str


@dataclass(frozen=True)
class BehavioralResult:

    status: str
    reason: str
    behavior_checks_passed: bool = False
    execution_verified: bool = False
    baseline: tuple[CaseResult, ...] = ()
    patched: tuple[CaseResult, ...] = ()


def run_case(parameters, body, case):

    environment = dict(zip(parameters, case.args))

    try:
        actual = evaluate_block(body, environment)

    except ZeroDivisionError:
        return CaseResult(False, None, "zero_division")

    if actual is None:
        raise UnsupportedBehavior("Function has no numeric return.")

    if type(actual) is int and type(case.expected) is int:
        passed = actual == case.expected
    else:
        passed = math.isclose(
            actual,
            case.expected,
            rel_tol=0,
            abs_tol=1e-9,
        )

    return CaseResult(
        passed,
        actual,
        "matched" if passed else "incorrect_value",
    )


def verify_numeric_behavior(
    original,
    patched,
    function_name,
    cases,
):

    try:

        if (
            type(cases) not in (list, tuple)
            or not 2 <= len(cases) <= MAX_CASES
        ):
            raise UnsupportedBehavior("Provide 2 to 32 test cases.")

        old_tree, old_fn, parameters, old_body = prepare(
            original, function_name
        )

        new_tree, new_fn, new_parameters, new_body = prepare(
            patched, function_name
        )

        if parameters != new_parameters:
            raise UnsupportedBehavior("Function signature changed.")

        # Preserve all AST content outside the target body.
        old_fn.body = [ast.Pass()]
        new_fn.body = [ast.Pass()]

        if (
            ast.dump(old_tree, include_attributes=False)
            != ast.dump(new_tree, include_attributes=False)
        ):
            raise UnsupportedBehavior("Unrelated source changed.")

        seen = set()

        for case in cases:

            if type(case) is not NumericCase:
                raise UnsupportedBehavior("Invalid test case.")

            if (
                type(case.args) is not tuple
                or len(case.args) != len(parameters)
            ):
                raise UnsupportedBehavior("Invalid argument count.")

            for value in case.args:
                number(value)

            number(case.expected)

            if case.args in seen:
                raise UnsupportedBehavior("Duplicate test inputs.")

            seen.add(case.args)

        baseline = tuple(
            run_case(parameters, old_body, case)
            for case in cases
        )

        candidate = tuple(
            run_case(parameters, new_body, case)
            for case in cases
        )

        if all(item.passed for item in baseline):

            return BehavioralResult(
                "not_reproduced",
                "Baseline already passes every supplied case.",
                baseline=baseline,
                patched=candidate,
            )

        if not all(item.passed for item in candidate):

            return BehavioralResult(
                "failed",
                "Candidate fails one or more supplied cases.",
                baseline=baseline,
                patched=candidate,
            )

        return BehavioralResult(
            "behavior_passed",
            "Baseline defect reproduced; candidate passes supplied cases.",
            behavior_checks_passed=True,
            baseline=baseline,
            patched=candidate,
        )

    except (
        UnsupportedBehavior,
        UnicodeError,
        RecursionError,
        OverflowError,
    ) as error:

        return BehavioralResult(
            "inconclusive",
            str(error),
        )
