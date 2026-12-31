import json
import sqlite3

from dataclasses import dataclass
from collections.abc import Iterable

from ai_engine.repository.schemas import (
    SourceDocument,
)

from ai_engine.repository.symbol_schemas import (
    SourceSymbol,
    SymbolIndex,
)

from ai_engine.repository.dependency_schemas import (
    DependencyGraph,
)

from ai_engine.repository.search import (
    create_search_schema,
    rebuild_search_index,
    search_files,
    search_symbols,
)

from ai_engine.repository.exceptions import (
    RepositoryIndexError,
    RepositoryLimitError,
)


@dataclass(frozen=True, slots=True)
class IndexStats:

    file_count: int
    symbol_count: int
    dependency_count: int
    source_bytes: int


class RepositoryIndex:
    """Process-local, in-memory SQLite repository index."""

    def __init__(
        self,
        max_files: int = 1000,
        max_symbols: int = 30000,
        max_edges: int = 20000,
        max_source_bytes: int = 32 * 1024 * 1024,
    ):

        limits = (
            max_files,
            max_symbols,
            max_edges,
            max_source_bytes,
        )

        if any(
            type(value) is not int or value < 1
            for value in limits
        ):

            raise ValueError(
                "Index limits must be positive integers."
            )

        self.max_files = max_files
        self.max_symbols = max_symbols
        self.max_edges = max_edges
        self.max_source_bytes = max_source_bytes

        self._connection = sqlite3.connect(
            ":memory:"
        )

        self._connection.row_factory = (
            sqlite3.Row
        )

        self._connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        self._create_schema()

        try:
            create_search_schema(self._connection)

        except sqlite3.Error:
            self._connection.close()
            raise RepositoryIndexError(
                "Unable to initialize full-text search."
            ) from None

    def __enter__(self):

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        self.close()

    def close(self):

        self._connection.close()

    def _create_schema(self):

        self._connection.executescript("""
            CREATE TABLE files (
                relative_path TEXT PRIMARY KEY,
                language TEXT NOT NULL,
                encoding TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                line_count INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                content TEXT NOT NULL
            );

            CREATE TABLE symbols (
                symbol_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                qualified_name TEXT NOT NULL,
                kind TEXT NOT NULL,
                relative_path TEXT NOT NULL,
                parent TEXT,
                start_line INTEGER NOT NULL,
                definition_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                column_offset INTEGER NOT NULL,
                arguments TEXT NOT NULL,
                is_async INTEGER NOT NULL,
                decorator_count INTEGER NOT NULL,

                FOREIGN KEY (relative_path)
                    REFERENCES files(relative_path)
                    ON DELETE CASCADE
            );

            CREATE TABLE dependencies (
                source_path TEXT NOT NULL,
                target_path TEXT NOT NULL,

                PRIMARY KEY (
                    source_path,
                    target_path
                ),

                FOREIGN KEY (source_path)
                    REFERENCES files(relative_path)
                    ON DELETE CASCADE,

                FOREIGN KEY (target_path)
                    REFERENCES files(relative_path)
                    ON DELETE CASCADE
            );

            CREATE INDEX idx_symbol_name
                ON symbols(name);

            CREATE INDEX idx_symbol_qualified_name
                ON symbols(qualified_name);

            CREATE INDEX idx_symbol_file
                ON symbols(relative_path);

            CREATE INDEX idx_dependency_target
                ON dependencies(target_path);
        """)

    def replace_snapshot(
        self,
        documents: Iterable[SourceDocument],
        symbol_indexes: Iterable[SymbolIndex],
        graph: DependencyGraph,
    ) -> IndexStats:

        docs = {}

        source_bytes = 0
        stored_text_bytes = 0

        for document in documents:

            if len(docs) >= self.max_files:

                raise RepositoryLimitError(
                    "Index file limit exceeded."
                )

            if document.relative_path in docs:

                raise RepositoryIndexError(
                    "Duplicate source document."
                )

            source_bytes += document.size_bytes

            stored_text_bytes += len(
                document.content.encode("utf-8")
            )

            if (
                source_bytes > self.max_source_bytes
                or stored_text_bytes > self.max_source_bytes
            ):

                raise RepositoryLimitError(
                    "Index source size limit exceeded."
                )

            docs[document.relative_path] = document

        if (
            set(graph.files) != set(docs)
            or len(graph.files) != len(docs)
        ):

            raise RepositoryIndexError(
                "Dependency graph and source snapshot differ."
            )

        if len(graph.edges) > self.max_edges:

            raise RepositoryLimitError(
                "Index dependency limit exceeded."
            )

        indexes = {}

        symbol_count = 0

        for index in symbol_indexes:

            document = docs.get(
                index.relative_path
            )

            if document is None:

                raise RepositoryIndexError(
                    "Symbol index source is missing."
                )

            if index.relative_path in indexes:

                raise RepositoryIndexError(
                    "Duplicate file symbol index."
                )

            if index.source_sha256 != document.sha256:

                raise RepositoryIndexError(
                    "Source and symbol fingerprints differ."
                )

            symbol_count += index.symbol_count

            if symbol_count > self.max_symbols:

                raise RepositoryLimitError(
                    "Index symbol limit exceeded."
                )

            for symbol in index.symbols:

                if (
                    symbol.relative_path
                    != index.relative_path
                ):

                    raise RepositoryIndexError(
                        "Symbol references the wrong file."
                    )

            indexes[index.relative_path] = index

        if set(indexes) != set(docs):

            raise RepositoryIndexError(
                "Source snapshot has missing symbol indexes."
            )

        try:

            with self._connection:

                self._connection.execute(
                    "DELETE FROM files"
                )

                for document in docs.values():

                    self._connection.execute(
                        """
                        INSERT INTO files VALUES (
                            ?, ?, ?, ?, ?, ?, ?
                        )
                        """,
                        (
                            document.relative_path,
                            document.language,
                            document.encoding,
                            document.size_bytes,
                            document.line_count,
                            document.sha256,
                            document.content,
                        ),
                    )

                for index in indexes.values():

                    for symbol in index.symbols:

                        self._connection.execute(
                            """
                            INSERT INTO symbols VALUES (
                                ?, ?, ?, ?, ?, ?, ?,
                                ?, ?, ?, ?, ?, ?
                            )
                            """,
                            (
                                symbol.symbol_id,
                                symbol.name,
                                symbol.qualified_name,
                                symbol.kind,
                                symbol.relative_path,
                                symbol.parent,
                                symbol.start_line,
                                symbol.definition_line,
                                symbol.end_line,
                                symbol.column_offset,
                                json.dumps(
                                    symbol.arguments
                                ),
                                int(symbol.is_async),
                                symbol.decorator_count,
                            ),
                        )

                for edge in graph.edges:

                    self._connection.execute(
                        """
                        INSERT INTO dependencies
                            VALUES (?, ?)
                        """,
                        (
                            edge.source_path,
                            edge.target_path,
                        ),
                    )

                rebuild_search_index(
                    self._connection,
                    docs,
                    indexes,
                )

        except sqlite3.Error:

            raise RepositoryIndexError(
                "Repository indexing transaction failed."
            ) from None

        return self.stats()

    def stats(self) -> IndexStats:

        files = self._connection.execute(
            """
            SELECT
                COUNT(*) AS count,
                COALESCE(
                    SUM(size_bytes),
                    0
                ) AS source_bytes
            FROM files
            """
        ).fetchone()

        symbols = self._connection.execute(
            "SELECT COUNT(*) FROM symbols"
        ).fetchone()[0]

        edges = self._connection.execute(
            "SELECT COUNT(*) FROM dependencies"
        ).fetchone()[0]

        return IndexStats(
            file_count=files["count"],
            symbol_count=symbols,
            dependency_count=edges,
            source_bytes=files["source_bytes"],
        )

    def get_document(
        self,
        relative_path: str,
    ) -> SourceDocument | None:

        row = self._connection.execute(
            """
            SELECT * FROM files
            WHERE relative_path = ?
            """,
            (relative_path,),
        ).fetchone()

        if row is None:

            return None

        return SourceDocument(
            relative_path=row["relative_path"],
            language=row["language"],
            encoding=row["encoding"],
            size_bytes=row["size_bytes"],
            line_count=row["line_count"],
            sha256=row["sha256"],
            content=row["content"],
        )

    def find_symbols(
        self,
        name: str,
        limit: int = 100,
    ) -> tuple[SourceSymbol, ...]:

        if (
            type(limit) is not int
            or not 1 <= limit <= 1000
        ):

            raise ValueError(
                "Symbol result limit must be 1 to 1000."
            )

        rows = self._connection.execute(
            """
            SELECT * FROM symbols

            WHERE name = ?
               OR qualified_name = ?

            ORDER BY
                relative_path,
                definition_line,
                column_offset

            LIMIT ?
            """,
            (name, name, limit),
        ).fetchall()

        return tuple(
            SourceSymbol(
                symbol_id=row["symbol_id"],
                name=row["name"],
                qualified_name=row["qualified_name"],
                kind=row["kind"],
                relative_path=row["relative_path"],
                parent=row["parent"],
                start_line=row["start_line"],
                definition_line=row["definition_line"],
                end_line=row["end_line"],
                column_offset=row["column_offset"],
                arguments=tuple(
                    json.loads(row["arguments"])
                ),
                is_async=bool(row["is_async"]),
                decorator_count=row["decorator_count"],
            )
            for row in rows
        )

    def dependencies_of(
        self,
        relative_path: str,
    ) -> tuple[str, ...]:

        rows = self._connection.execute(
            """
            SELECT target_path
            FROM dependencies

            WHERE source_path = ?

            ORDER BY target_path
            """,
            (relative_path,),
        ).fetchall()

        return tuple(
            row["target_path"]
            for row in rows
        )

    def dependents_of(
        self,
        relative_path: str,
    ) -> tuple[str, ...]:

        rows = self._connection.execute(
            """
            SELECT source_path
            FROM dependencies

            WHERE target_path = ?

            ORDER BY source_path
            """,
            (relative_path,),
        ).fetchall()

        return tuple(
            row["source_path"]
            for row in rows
        )

    def search_files(
        self,
        query: str,
        limit: int = 10,
    ):

        return search_files(
            self._connection,
            query,
            limit,
        )

    def search_symbols(
        self,
        query: str,
        limit: int = 10,
    ):

        return search_symbols(
            self._connection,
            query,
            limit,
        )
