import re
from dataclasses import dataclass

from ai_engine.providers.base import BaseModelProvider

from ai_engine.repository.scanner import RepositoryScanner
from ai_engine.repository.reader import SourceReader
from ai_engine.repository.parser import PythonASTParser
from ai_engine.repository.symbol_extractor import SymbolExtractor
from ai_engine.repository.dependency_analyzer import DependencyAnalyzer
from ai_engine.repository.indexer import RepositoryIndex
from ai_engine.repository.assistant import RepositoryAssistant

from ai_engine.repository.exceptions import RepositoryLimitError
from ai_engine.repository.search import normalize_query

from ai_engine.repository.answer_schemas import RepositoryAnswer

from ai_engine.bug_localization.schemas import BugReport

from ai_engine.bug_localization.ranker import (
    BugLocalizer,
    LocalizationResult,
)

from ai_engine.bug_localization.git_history import (
    GitHistoryAnalyzer,
    HistoryEvidence,
    fuse_history,
)


@dataclass(frozen=True, slots=True)
class BugAnalysis:

    localization: LocalizationResult

    history: tuple[HistoryEvidence, ...]

    explanation: RepositoryAnswer | None



def build_localization_retrieval_query(report, result):
    """Build a bounded search query from ranked bug evidence."""

    fragments = []

    for candidate in result.functions[:3]:
        fragments.extend([
            candidate.qualified_name,
            candidate.relative_path,
        ])

    if result.exception_type:
        fragments.append(result.exception_type)

    for candidate in result.files[:3]:
        fragments.append(candidate.relative_path)

    fragments.append(report.title)

    terms = []
    seen = set()

    for fragment in fragments:

        for term in re.findall(r"\w+", fragment):

            normalized = term.casefold()

            if normalized in seen or len(term) > 64:
                continue

            trial = " ".join([*terms, term])

            if len(trial) > 1000:
                continue

            try:
                normalize_query(trial)
            except (RepositoryLimitError, ValueError):
                continue

            terms.append(term)
            seen.add(normalized)

    query = " ".join(terms)

    if not query:
        raise RepositoryLimitError(
            "No usable localization retrieval terms."
        )

    return query


class BugLocalizationService:

    MAX_FILES = 256
    MAX_SOURCE_BYTES = 8 * 1024 * 1024
    MAX_AST_NODES = 400_000

    def __init__(
        self,
        provider: BaseModelProvider,
    ):

        self.provider = provider

    def analyze(
        self,
        repository_path: str,
        report: BugReport,
        *,
        explain: bool = False,
        use_history: bool = True,
    ) -> BugAnalysis:

        scanner = RepositoryScanner(
            max_files=self.MAX_FILES
        )

        inventory = scanner.scan(repository_path)

        if inventory.total_size_bytes > self.MAX_SOURCE_BYTES:

            raise RepositoryLimitError(
                "Repository source limit exceeded."
            )

        reader = SourceReader()
        parser = PythonASTParser()
        extractor = SymbolExtractor()

        documents = []
        modules = []
        symbol_indexes = []

        size = 0
        nodes = 0

        for file in inventory.files:

            document = reader.read_file(
                repository_path,
                file
            )

            size += document.size_bytes

            if size > self.MAX_SOURCE_BYTES:
                raise RepositoryLimitError(
                    "Repository source limit exceeded."
                )

            parsed = parser.parse(document)

            nodes += parsed.node_count

            if nodes > self.MAX_AST_NODES:
                raise RepositoryLimitError(
                    "Repository AST limit exceeded."
                )

            documents.append(document)
            modules.append(parsed)
            symbol_indexes.append(
                extractor.extract(parsed)
            )

        graph = DependencyAnalyzer().build(modules)

        with RepositoryIndex() as index:

            index.replace_snapshot(
                documents,
                symbol_indexes,
                graph
            )

            result = BugLocalizer().localize(
                index,
                report,
                symbol_indexes,
                graph
            )

            history = ()

            if use_history and result.files:

                history = GitHistoryAnalyzer().collect(
                    repository_path,
                    [
                        candidate.relative_path
                        for candidate in result.files
                    ]
                )

                result = fuse_history(
                    result,
                    history
                )

            explanation = None

            if explain and result.files:

                candidates = ", ".join(
                    f"{item.relative_path}:{item.qualified_name}"
                    for item in result.functions[:3]
                )

                if not candidates:

                    candidates = ", ".join(
                        item.relative_path
                        for item in result.files[:3]
                    )

                question = (
                    "Explain the possible cause of the reported bug "
                    "using source evidence. Treat candidate locations "
                    "as hypotheses, not proven causes. Cite evidence. "
                    f"Bug: {report.title[:150]}. "
                    f"Description: {report.description[:220]}. "
                    f"Exception: {result.exception_type or 'unknown'}. "
                    f"Candidates: {candidates[:280]}"
                )[:1000]

                explanation = RepositoryAssistant(
                    index=index,
                    provider=self.provider,
                ).ask(
                    question,
                    retrieval_query=build_localization_retrieval_query(
                        report,
                        result,
                    ),
                    preferred_symbol=(
                        result.functions[0]
                        if result.functions
                        else None
                    ),
                )

            return BugAnalysis(
                localization=result,
                history=history,
                explanation=explanation
            )
