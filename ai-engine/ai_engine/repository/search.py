import re
import sqlite3

from ai_engine.repository.search_schemas import (
    FileSearchHit,
    SymbolSearchHit,
)

from ai_engine.repository.exceptions import (
    RepositoryLimitError,
)


MAX_QUERY_CHARACTERS = 1000
MAX_QUERY_TERMS = 32

MAX_SYMBOL_TEXT_CHARACTERS = 16000

MAX_SYMBOL_INDEX_BYTES = (
    32 * 1024 * 1024
)


STOP_WORDS = frozenset({
    "a", "an", "the", "is", "are",
    "was", "were", "what", "why",
    "how", "where", "when", "to",
    "of", "in", "on", "for", "and",
    "or", "with", "it", "this",
    "that", "my", "please",
})


def normalize_query(query: str) -> str:

    if not isinstance(query, str):

        raise ValueError(
            "Search query must be text."
        )

    if len(query) > MAX_QUERY_CHARACTERS:

        raise RepositoryLimitError(
            "Search query length exceeded."
        )

    tokens = re.findall(
        r"[^\W_]+",
        query.casefold(),
        flags=re.UNICODE,
    )

    terms = list(
        dict.fromkeys(
            token
            for token in tokens
            if token not in STOP_WORDS
        )
    )

    if len(terms) > MAX_QUERY_TERMS:

        raise RepositoryLimitError(
            "Search query term limit exceeded."
        )

    return " OR ".join(
        f'"{term}"'
        for term in terms
    )


def validate_limit(limit: int):

    if (
        type(limit) is not int
        or not 1 <= limit <= 100
    ):

        raise ValueError(
            "Search result limit must be 1 to 100."
        )


def create_search_schema(
    connection: sqlite3.Connection,
):

    connection.executescript("""
        CREATE VIRTUAL TABLE file_search
        USING fts5(
            relative_path,
            content,
            tokenize = 'unicode61'
        );

        CREATE VIRTUAL TABLE symbol_search
        USING fts5(
            symbol_id UNINDEXED,
            name,
            qualified_name,
            relative_path,
            content,
            tokenize = 'unicode61'
        );
    """)


def rebuild_search_index(
    connection,
    documents,
    symbol_indexes,
):

    connection.execute(
        "DELETE FROM file_search"
    )

    connection.execute(
        "DELETE FROM symbol_search"
    )

    symbol_index_bytes = 0

    for path, document in documents.items():

        connection.execute(
            """
            INSERT INTO file_search (
                relative_path,
                content
            )
            VALUES (?, ?)
            """,
            (
                path,
                document.content,
            ),
        )

        lines = (
            document.content
            .replace("\r\n", "\n")
            .replace("\r", "\n")
            .split("\n")
        )

        index = symbol_indexes[path]

        for symbol in index.symbols:

            snippet = "\n".join(
                lines[
                    symbol.start_line - 1:
                    symbol.end_line
                ]
            )

            snippet = snippet[
                :MAX_SYMBOL_TEXT_CHARACTERS
            ]

            symbol_index_bytes += len(
                snippet.encode("utf-8")
            )

            if (
                symbol_index_bytes
                > MAX_SYMBOL_INDEX_BYTES
            ):

                raise RepositoryLimitError(
                    "Symbol search index size exceeded."
                )

            connection.execute(
                """
                INSERT INTO symbol_search (
                    symbol_id,
                    name,
                    qualified_name,
                    relative_path,
                    content
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    symbol.symbol_id,
                    symbol.name,
                    symbol.qualified_name,
                    symbol.relative_path,
                    snippet,
                ),
            )


def search_files(
    connection,
    query: str,
    limit: int = 10,
) -> tuple[FileSearchHit, ...]:

    validate_limit(limit)

    normalized = normalize_query(query)

    if not normalized:

        return ()

    rows = connection.execute(
        """
        SELECT
            relative_path,
            bm25(
                file_search,
                3.0,
                1.0
            ) AS score

        FROM file_search

        WHERE file_search MATCH ?

        ORDER BY
            score ASC,
            relative_path ASC

        LIMIT ?
        """,
        (
            normalized,
            limit,
        ),
    ).fetchall()

    return tuple(
        FileSearchHit(
            relative_path=row["relative_path"],
            score=row["score"],
        )
        for row in rows
    )


def search_symbols(
    connection,
    query: str,
    limit: int = 10,
) -> tuple[SymbolSearchHit, ...]:

    validate_limit(limit)

    normalized = normalize_query(query)

    if not normalized:

        return ()

    rows = connection.execute(
        """
        SELECT
            symbols.symbol_id,
            symbols.name,
            symbols.qualified_name,
            symbols.relative_path,
            symbols.start_line,
            symbols.end_line,

            bm25(
                symbol_search,
                0.0,
                5.0,
                4.0,
                1.0,
                1.0
            ) AS score

        FROM symbol_search

        JOIN symbols
            ON symbol_search.symbol_id
            = symbols.symbol_id

        WHERE symbol_search MATCH ?

        ORDER BY
            score ASC,
            symbols.relative_path ASC,
            symbols.start_line ASC

        LIMIT ?
        """,
        (
            normalized,
            limit,
        ),
    ).fetchall()

    return tuple(
        SymbolSearchHit(
            symbol_id=row["symbol_id"],
            name=row["name"],
            qualified_name=row["qualified_name"],
            relative_path=row["relative_path"],
            start_line=row["start_line"],
            end_line=row["end_line"],
            score=row["score"],
        )
        for row in rows
    )
