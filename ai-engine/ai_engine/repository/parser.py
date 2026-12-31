import ast

from ai_engine.repository.schemas import (
    SourceDocument,
)

from ai_engine.repository.ast_schemas import (
    ParsedPythonModule,
)

from ai_engine.repository.exceptions import (
    SourceParseError,
    RepositoryLimitError,
)


class PythonASTParser:
    """Parse Python source without executing repository code."""

    def __init__(
        self,
        max_source_characters: int = 256 * 1024,
        max_nodes: int = 50000,
        max_depth: int = 128,
    ):

        limits = (
            max_source_characters,
            max_nodes,
            max_depth,
        )

        if any(
            type(value) is not int or value < 1
            for value in limits
        ):

            raise ValueError(
                "AST parser limits must be positive integers."
            )

        self.max_source_characters = (
            max_source_characters
        )

        self.max_nodes = max_nodes
        self.max_depth = max_depth

    def parse(
        self,
        document: SourceDocument,
    ) -> ParsedPythonModule:

        if document.language != "python":

            raise SourceParseError(
                "Only Python source is supported."
            )

        if (
            len(document.content)
            > self.max_source_characters
        ):

            raise RepositoryLimitError(
                "Source character limit exceeded."
            )

        try:

            tree = ast.parse(
                document.content,
                filename="<repository-source>",
                mode="exec",
            )

        except SyntaxError as error:

            raise SourceParseError(
                "Invalid Python syntax.",
                line=error.lineno,
                column=error.offset,
            ) from None

        except RecursionError:

            raise RepositoryLimitError(
                "Source syntax nesting limit exceeded."
            ) from None

        except (
            ValueError,
            UnicodeError,
            OverflowError,
        ):

            raise SourceParseError(
                "Unable to parse Python source."
            ) from None

        pending = [
            (tree, 0)
        ]

        node_count = 0
        maximum_depth = 0

        while pending:

            node, depth = pending.pop()

            node_count += 1

            if node_count > self.max_nodes:

                raise RepositoryLimitError(
                    "AST node limit exceeded."
                )

            if depth > self.max_depth:

                raise RepositoryLimitError(
                    "AST depth limit exceeded."
                )

            maximum_depth = max(
                maximum_depth,
                depth,
            )

            for child in ast.iter_child_nodes(node):

                pending.append(
                    (child, depth + 1)
                )

        return ParsedPythonModule(
            relative_path=document.relative_path,
            source_sha256=document.sha256,
            line_count=document.line_count,
            node_count=node_count,
            max_depth=maximum_depth,
            top_level_statement_count=len(
                tree.body
            ),
            tree=tree,
        )
