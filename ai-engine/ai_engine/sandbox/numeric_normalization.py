"""Bounded normalization of restricted numeric expressions.

Only rewrites simple return expressions containing
min, max or abs under an isolated numeric AST model.

No arbitrary calls, source execution or inferred requirements.
"""

import ast

from itertools import islice

from ai_engine.sandbox.behavioral import (
    MAX_SOURCE_BYTES,
    MAX_AST_NODES,
    UnsupportedBehavior,
)

from ai_engine.sandbox.numeric_scope import (
    compatibility_reason,
)


MAX_REWRITES = 6


class NumericNormalizer(ast.NodeTransformer):

    def __init__(self, shadowed):

        self.shadowed = set(shadowed)
        self.rewrites = 0

    def visit_Call(self, node):

        if (
            not isinstance(node.func, ast.Name)
            or node.func.id not in {"min", "max", "abs"}
            or node.func.id in self.shadowed
            or node.keywords
        ):

            raise UnsupportedBehavior(
                "Unsupported or shadowed function call."
            )

        name = node.func.id

        expected_arity = 1 if name == "abs" else 2

        if len(node.args) != expected_arity:

            raise UnsupportedBehavior(
                "Unsupported function argument count."
            )

        if any(
            isinstance(arg, ast.Starred)
            for arg in node.args
        ):

            raise UnsupportedBehavior(
                "Starred arguments unsupported."
            )

        args = [
            self.visit(arg)
            for arg in node.args
        ]

        self.rewrites += 1

        if self.rewrites > MAX_REWRITES:

            raise UnsupportedBehavior(
                "Normalization budget exceeded."
            )

        if name == "abs":

            value = args[0]

            return ast.IfExp(
                test=ast.Compare(
                    left=value,
                    ops=[ast.Lt()],
                    comparators=[
                        ast.Constant(value=0)
                    ],
                ),
                body=ast.UnaryOp(
                    op=ast.USub(),
                    operand=value,
                ),
                orelse=ast.BinOp(
                    left=value,
                    op=ast.Add(),
                    right=ast.Constant(value=0),
                ),
            )

        left, right = args

        comparison = (
            ast.LtE()
            if name == "min"
            else ast.GtE()
        )

        return ast.IfExp(
            test=ast.Compare(
                left=left,
                ops=[comparison],
                comparators=[right],
            ),
            body=left,
            orelse=right,
        )


def node_limit_exceeded(tree):

    return sum(
        1 for _ in islice(
            ast.walk(tree),
            MAX_AST_NODES + 1,
        )
    ) > MAX_AST_NODES


def normalize_numeric_body(source, function_name):
    """Return a compatible replacement body or abstain."""

    try:

        if (
            not isinstance(source, str)
            or len(source.encode("utf-8"))
                > MAX_SOURCE_BYTES
        ):

            return None

        tree = ast.parse(source)

        if node_limit_exceeded(tree):

            return None

        # Refuse module-level executable statements.
        # This also excludes arbitrary global bindings.

        if any(
            not isinstance(node, ast.FunctionDef)
            for node in tree.body
        ):

            return None

        functions = [
            node for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == function_name
        ]

        if len(functions) != 1:

            return None

        function = functions[0]

        # Conservative first version:
        # normalize only a single return statement.

        if (
            len(function.body) != 1
            or not isinstance(
                function.body[0],
                ast.Return,
            )
            or function.body[0].value is None
        ):

            return None

        parameters = (
            function.args.posonlyargs
            + function.args.args
        )

        shadowed = {
            arg.arg for arg in parameters
        }

        shadowed.update(
            node.name for node in tree.body
        )

        normalizer = NumericNormalizer(shadowed)

        function.body[0].value = normalizer.visit(
            function.body[0].value
        )

        if normalizer.rewrites == 0:

            return None

        if node_limit_exceeded(tree):

            return None

        ast.fix_missing_locations(tree)

        normalized_source = ast.unparse(tree) + "\n"

        # Reuse the original interpreter's validator.
        # Unsupported syntax remains unsupported.

        if compatibility_reason(
            normalized_source,
            function_name,
        ) is not None:

            return None

        original_line = source.splitlines()[
            function.body[0].lineno - 1
        ]

        indent = original_line[
            :len(original_line)
            - len(original_line.lstrip())
        ]

        if not indent or indent.strip():

            return None

        return (
            indent
            + ast.unparse(function.body[0])
            + "\n"
        )

    except (
        UnsupportedBehavior,
        SyntaxError,
        ValueError,
        UnicodeError,
        RecursionError,
        OverflowError,
        IndexError,
        TypeError,
    ):

        return None
