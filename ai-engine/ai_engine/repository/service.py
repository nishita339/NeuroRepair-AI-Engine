from pathlib import Path

from ai_engine.providers.base import BaseModelProvider

from ai_engine.repository.scanner import RepositoryScanner
from ai_engine.repository.reader import SourceReader
from ai_engine.repository.parser import PythonASTParser
from ai_engine.repository.symbol_extractor import SymbolExtractor
from ai_engine.repository.dependency_analyzer import DependencyAnalyzer
from ai_engine.repository.indexer import RepositoryIndex
from ai_engine.repository.assistant import RepositoryAssistant

from ai_engine.repository.answer_schemas import RepositoryAnswer
from ai_engine.repository.exceptions import RepositoryLimitError


class RepositoryAnalysisService:
    """Read-only, request-scoped repository analysis."""

    MAX_FILES = 256
    MAX_SOURCE_BYTES = 8 * 1024 * 1024
    MAX_AST_NODES = 400_000

    def __init__(self, provider: BaseModelProvider):

        self.provider = provider

    def analyze(
        self,
        repository_path: str,
        question: str,
    ) -> RepositoryAnswer:

        if not question.strip() or len(question) > 1000:
            raise ValueError("Invalid repository question.")

        root = Path(repository_path)

        scanner = RepositoryScanner(
            max_files=self.MAX_FILES
        )

        reader = SourceReader()
        parser = PythonASTParser()
        extractor = SymbolExtractor()
        analyzer = DependencyAnalyzer()

        inventory = scanner.scan(str(root))

        if inventory.total_size_bytes > self.MAX_SOURCE_BYTES:
            raise RepositoryLimitError(
                "Repository source size limit exceeded."
            )

        documents = []
        modules = []
        symbol_indexes = []

        source_bytes = 0
        ast_nodes = 0

        for file in inventory.files:

            document = reader.read_file(
                str(root),
                file
            )

            source_bytes += document.size_bytes

            if source_bytes > self.MAX_SOURCE_BYTES:
                raise RepositoryLimitError(
                    "Repository source size limit exceeded."
                )

            parsed = parser.parse(document)

            ast_nodes += parsed.node_count

            if ast_nodes > self.MAX_AST_NODES:
                raise RepositoryLimitError(
                    "Repository AST size limit exceeded."
                )

            documents.append(document)
            modules.append(parsed)

            symbol_indexes.append(
                extractor.extract(parsed)
            )

        graph = analyzer.build(modules)

        with RepositoryIndex() as index:

            index.replace_snapshot(
                documents,
                symbol_indexes,
                graph
            )

            assistant = RepositoryAssistant(
                index=index,
                provider=self.provider
            )

            return assistant.ask(question)