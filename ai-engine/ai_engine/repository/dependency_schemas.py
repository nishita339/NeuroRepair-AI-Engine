from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class ImportReference:

    source_path: str
    line: int

    requested_module: str

    imported_names: tuple[str, ...]

    kind: Literal["import", "from"]

    resolved_paths: tuple[str, ...]

    status: Literal[
        "local",
        "unresolved",
        "ambiguous",
    ]


@dataclass(frozen=True, slots=True)
class DependencyEdge:

    source_path: str
    target_path: str


@dataclass(frozen=True, slots=True)
class DependencyGraph:

    files: tuple[str, ...]

    references: tuple[ImportReference, ...]

    edges: tuple[DependencyEdge, ...]

    @property
    def file_count(self) -> int:

        return len(self.files)

    @property
    def edge_count(self) -> int:

        return len(self.edges)

    def dependencies_of(
        self,
        source_path: str,
    ) -> tuple[str, ...]:

        return tuple(sorted({
            edge.target_path
            for edge in self.edges
            if edge.source_path == source_path
        }))

    def dependents_of(
        self,
        target_path: str,
    ) -> tuple[str, ...]:

        return tuple(sorted({
            edge.source_path
            for edge in self.edges
            if edge.target_path == target_path
        }))

    def reachable_dependencies(
        self,
        source_path: str,
        max_hops: int = 2,
    ) -> tuple[str, ...]:

        if (
            type(max_hops) is not int
            or max_hops < 0
        ):

            raise ValueError(
                "Maximum hops must be non-negative."
            )

        if source_path not in self.files:

            return ()

        adjacency = {}

        for edge in self.edges:

            adjacency.setdefault(
                edge.source_path,
                set(),
            ).add(edge.target_path)

        visited = {source_path}
        frontier = {source_path}

        for _ in range(max_hops):

            next_frontier = set()

            for current in frontier:

                next_frontier.update(
                    adjacency.get(
                        current,
                        set(),
                    )
                )

            next_frontier -= visited

            if not next_frontier:

                break

            visited.update(next_frontier)

            frontier = next_frontier

        visited.discard(source_path)

        return tuple(sorted(visited))
