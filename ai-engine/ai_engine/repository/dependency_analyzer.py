import ast
import keyword

from pathlib import PurePosixPath

from collections.abc import Iterable

from ai_engine.repository.ast_schemas import (
    ParsedPythonModule,
)

from ai_engine.repository.dependency_schemas import (
    ImportReference,
    DependencyEdge,
    DependencyGraph,
)

from ai_engine.repository.exceptions import (
    RepositoryLimitError,
)


class DependencyAnalyzer:
    """Static import analysis for local Python modules."""

    def __init__(
        self,
        max_modules: int = 1000,
        max_imports: int = 20000,
        max_edges: int = 20000,
    ):

        limits = (
            max_modules,
            max_imports,
            max_edges,
        )

        if any(
            type(value) is not int or value < 1
            for value in limits
        ):

            raise ValueError(
                "Dependency limits must be positive."
            )

        self.max_modules = max_modules
        self.max_imports = max_imports
        self.max_edges = max_edges

    @staticmethod
    def _module_name(
        relative_path: str,
    ) -> str | None:

        path = PurePosixPath(
            relative_path
        )

        if path.suffix != ".py":

            return None

        parts = list(
            path.with_suffix("").parts
        )

        if parts[-1] == "__init__":

            parts.pop()

        if not parts:

            return None

        if any(
            not part.isidentifier()
            or keyword.iskeyword(part)
            for part in parts
        ):

            return None

        return ".".join(parts)

    def _current_package(
        self,
        relative_path: str,
    ) -> str | None:

        module_name = self._module_name(
            relative_path
        )

        if module_name is None:

            return None

        if PurePosixPath(
            relative_path
        ).name == "__init__.py":

            return module_name

        parent, _, _ = (
            module_name.rpartition(".")
        )

        return parent or None

    def _resolve_base(
        self,
        source_path: str,
        node: ast.ImportFrom,
    ) -> str | None:

        if node.level == 0:

            return node.module or None

        package = self._current_package(
            source_path
        )

        if not package:

            return None

        parts = package.split(".")

        if node.level > len(parts):

            return None

        keep = (
            len(parts) - node.level + 1
        )

        base_parts = parts[:keep]

        if node.module:

            base_parts.extend(
                node.module.split(".")
            )

        return ".".join(base_parts)

    @staticmethod
    def _resolve_candidates(
        candidates,
        module_map,
    ):

        resolved = set()

        ambiguous = False

        for candidate in candidates:

            paths = module_map.get(
                candidate,
                set(),
            )

            if len(paths) == 1:

                resolved.update(paths)

            elif len(paths) > 1:

                ambiguous = True

        if ambiguous:

            status = "ambiguous"

        elif resolved:

            status = "local"

        else:

            status = "unresolved"

        return (
            tuple(sorted(resolved)),
            status,
        )

    def build(
        self,
        modules: Iterable[ParsedPythonModule],
    ) -> DependencyGraph:

        parsed_modules = {}

        module_map = {}

        for module in modules:

            if (
                len(parsed_modules)
                >= self.max_modules
            ):

                raise RepositoryLimitError(
                    "Dependency module limit exceeded."
                )

            source_path = module.relative_path

            if source_path in parsed_modules:

                raise ValueError(
                    "Duplicate repository module path."
                )

            parsed_modules[source_path] = module

            module_name = self._module_name(
                source_path
            )

            if module_name is not None:

                module_map.setdefault(
                    module_name,
                    set(),
                ).add(source_path)

        references = []

        edges = set()

        import_count = 0

        def record_reference(
            source_path,
            line,
            requested_module,
            imported_names,
            kind,
            candidates,
        ):

            nonlocal import_count

            import_count += max(
                1,
                len(imported_names),
            )

            if import_count > self.max_imports:

                raise RepositoryLimitError(
                    "Dependency import limit exceeded."
                )

            resolved, status = (
                self._resolve_candidates(
                    candidates,
                    module_map,
                )
            )

            references.append(
                ImportReference(
                    source_path=source_path,
                    line=line,
                    requested_module=requested_module,
                    imported_names=imported_names,
                    kind=kind,
                    resolved_paths=resolved,
                    status=status,
                )
            )

            for target_path in resolved:

                if target_path == source_path:

                    continue

                edges.add(
                    (
                        source_path,
                        target_path,
                    )
                )

                if len(edges) > self.max_edges:

                    raise RepositoryLimitError(
                        "Dependency edge limit exceeded."
                    )

        for source_path in sorted(
            parsed_modules
        ):

            module = parsed_modules[
                source_path
            ]

            for node in ast.walk(module.tree):

                if isinstance(node, ast.Import):

                    for alias in node.names:

                        record_reference(
                            source_path=source_path,
                            line=node.lineno,
                            requested_module=alias.name,
                            imported_names=(),
                            kind="import",
                            candidates=[alias.name],
                        )

                elif isinstance(
                    node,
                    ast.ImportFrom,
                ):

                    names = tuple(
                        alias.name
                        for alias in node.names
                    )

                    base = self._resolve_base(
                        source_path,
                        node,
                    )

                    requested = (
                        "." * node.level
                        + (node.module or "")
                    )

                    candidates = []

                    if base:

                        candidates.append(base)

                        for name in names:

                            if name != "*":

                                candidates.append(
                                    f"{base}.{name}"
                                )

                    record_reference(
                        source_path=source_path,
                        line=node.lineno,
                        requested_module=requested,
                        imported_names=names,
                        kind="from",
                        candidates=candidates,
                    )

        references.sort(
            key=lambda reference: (
                reference.source_path,
                reference.line,
                reference.requested_module,
            )
        )

        return DependencyGraph(
            files=tuple(
                sorted(parsed_modules)
            ),
            references=tuple(references),
            edges=tuple(
                DependencyEdge(
                    source_path=source,
                    target_path=target,
                )
                for source, target in sorted(edges)
            ),
        )
