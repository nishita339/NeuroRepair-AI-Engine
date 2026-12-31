import ast
import json
import hashlib

from ai_engine.repository.ast_schemas import (
    ParsedPythonModule,
)

from ai_engine.repository.symbol_schemas import (
    SourceSymbol,
    SymbolIndex,
)

from ai_engine.repository.exceptions import (
    RepositoryLimitError,
)


class SymbolExtractor:
    """Extract named definitions from Python AST."""

    def __init__(
        self,
        max_symbols: int = 2000,
    ):

        if (
            type(max_symbols) is not int
            or max_symbols < 1
        ):

            raise ValueError(
                "Maximum symbols must be positive."
            )

        self.max_symbols = max_symbols

    @staticmethod
    def _argument_names(
        node: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> tuple[str, ...]:

        arguments = node.args

        names = [
            argument.arg
            for argument in arguments.posonlyargs
        ]

        names.extend(
            argument.arg
            for argument in arguments.args
        )

        if arguments.vararg is not None:

            names.append(
                arguments.vararg.arg
            )

        names.extend(
            argument.arg
            for argument in arguments.kwonlyargs
        )

        if arguments.kwarg is not None:

            names.append(
                arguments.kwarg.arg
            )

        return tuple(names)

    @staticmethod
    def _symbol_id(
        relative_path,
        qualified_name,
        kind,
        line,
        column,
    ):

        identity = json.dumps(
            [
                relative_path,
                qualified_name,
                kind,
                line,
                column,
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )

        return hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()

    def extract(
        self,
        module: ParsedPythonModule,
    ) -> SymbolIndex:

        symbols = []

        pending = [
            (module.tree, None)
        ]

        while pending:

            node, parent = pending.pop()

            if isinstance(
                node,
                (
                    ast.ClassDef,
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                ),
            ):

                if len(symbols) >= self.max_symbols:

                    raise RepositoryLimitError(
                        "Source symbol limit exceeded."
                    )

                if parent is None:

                    qualified_name = node.name

                    parent_name = None

                else:

                    parent_name = (
                        parent.qualified_name
                    )

                    if parent.kind in {
                        "function",
                        "method",
                    }:

                        qualified_name = (
                            f"{parent_name}.<locals>."
                            f"{node.name}"
                        )

                    else:

                        qualified_name = (
                            f"{parent_name}.{node.name}"
                        )

                if isinstance(node, ast.ClassDef):

                    kind = "class"

                    arguments = ()

                    is_async = False

                else:

                    kind = (
                        "method"
                        if (
                            parent is not None
                            and parent.kind == "class"
                        )
                        else "function"
                    )

                    arguments = (
                        self._argument_names(node)
                    )

                    is_async = isinstance(
                        node,
                        ast.AsyncFunctionDef,
                    )

                start_line = min(
                    [node.lineno]
                    + [
                        decorator.lineno
                        for decorator
                        in node.decorator_list
                    ]
                )

                symbol = SourceSymbol(
                    symbol_id=self._symbol_id(
                        module.relative_path,
                        qualified_name,
                        kind,
                        node.lineno,
                        node.col_offset,
                    ),
                    name=node.name,
                    qualified_name=qualified_name,
                    kind=kind,
                    relative_path=(
                        module.relative_path
                    ),
                    parent=parent_name,
                    start_line=start_line,
                    definition_line=node.lineno,
                    end_line=(
                        node.end_lineno
                        or node.lineno
                    ),
                    column_offset=node.col_offset,
                    arguments=arguments,
                    is_async=is_async,
                    decorator_count=len(
                        node.decorator_list
                    ),
                )

                symbols.append(symbol)

                for child in reversed(node.body):

                    pending.append(
                        (child, symbol)
                    )

            else:

                children = list(
                    ast.iter_child_nodes(node)
                )

                for child in reversed(children):

                    pending.append(
                        (child, parent)
                    )

        symbols.sort(
            key=lambda symbol: (
                symbol.definition_line,
                symbol.column_offset,
                symbol.qualified_name,
            )
        )

        return SymbolIndex(
            relative_path=module.relative_path,
            source_sha256=module.source_sha256,
            symbols=tuple(symbols),
        )
