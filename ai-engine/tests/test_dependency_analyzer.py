import hashlib
import unittest

from ai_engine.repository.schemas import (
    SourceDocument,
)

from ai_engine.repository.parser import (
    PythonASTParser,
)

from ai_engine.repository.dependency_analyzer import (
    DependencyAnalyzer,
)

from ai_engine.repository.exceptions import (
    RepositoryLimitError,
)


class TestDependencyAnalyzer(unittest.TestCase):

    def setUp(self):

        self.parser = PythonASTParser()

        self.analyzer = DependencyAnalyzer()

    def module(
        self,
        path,
        content="",
    ):

        raw = content.encode("utf-8")

        document = SourceDocument(
            relative_path=path,
            language="python",
            encoding="utf-8",
            size_bytes=len(raw),
            line_count=len(
                content.splitlines()
            ),
            sha256=hashlib.sha256(
                raw
            ).hexdigest(),
            content=content,
        )

        return self.parser.parse(
            document
        )

    def graph(self, files):

        return self.analyzer.build(
            self.module(path, content)
            for path, content in files.items()
        )

    def test_absolute_import(self):

        graph = self.graph({
            "app.py": "import service\n",
            "service.py": "",
        })

        self.assertEqual(
            graph.dependencies_of("app.py"),
            ("service.py",),
        )

    def test_from_import(self):

        graph = self.graph({
            "app.py": "from service import run\n",
            "service.py": "def run():\n    pass\n",
        })

        self.assertEqual(
            graph.dependencies_of("app.py"),
            ("service.py",),
        )

    def test_package_member_import(self):

        graph = self.graph({
            "app.py": "from pkg import utils\n",
            "pkg/__init__.py": "",
            "pkg/utils.py": "",
        })

        self.assertEqual(
            graph.dependencies_of("app.py"),
            (
                "pkg/__init__.py",
                "pkg/utils.py",
            ),
        )

    def test_relative_import(self):

        graph = self.graph({
            "pkg/service.py": "from .utils import run\n",
            "pkg/utils.py": "",
        })

        self.assertEqual(
            graph.dependencies_of("pkg/service.py"),
            ("pkg/utils.py",),
        )

    def test_parent_relative_import(self):

        graph = self.graph({
            "pkg/sub/service.py":
                "from ..utils import run\n",
            "pkg/utils.py": "",
        })

        self.assertEqual(
            graph.dependencies_of(
                "pkg/sub/service.py"
            ),
            ("pkg/utils.py",),
        )

    def test_init_relative_import(self):

        graph = self.graph({
            "pkg/__init__.py":
                "from .utils import run\n",
            "pkg/utils.py": "",
        })

        self.assertEqual(
            graph.dependencies_of(
                "pkg/__init__.py"
            ),
            ("pkg/utils.py",),
        )

    def test_unresolved_import(self):

        graph = self.graph({
            "app.py": "import unknown_package\n",
        })

        self.assertEqual(
            graph.edge_count,
            0,
        )

        self.assertEqual(
            graph.references[0].status,
            "unresolved",
        )

    def test_ambiguous_module(self):

        graph = self.graph({
            "app.py": "import pkg\n",
            "pkg.py": "",
            "pkg/__init__.py": "",
        })

        self.assertEqual(
            graph.references[0].status,
            "ambiguous",
        )

        self.assertEqual(
            graph.edge_count,
            0,
        )

    def test_conditional_import(self):

        graph = self.graph({
            "app.py":
                "if True:\n"
                "    import service\n",
            "service.py": "",
        })

        self.assertEqual(
            graph.dependencies_of("app.py"),
            ("service.py",),
        )

    def test_cyclic_dependencies(self):

        graph = self.graph({
            "a.py": "import b\n",
            "b.py": "import c\n",
            "c.py": "import a\n",
        })

        self.assertEqual(
            graph.reachable_dependencies(
                "a.py",
                max_hops=10,
            ),
            ("b.py", "c.py"),
        )

    def test_reverse_dependencies(self):

        graph = self.graph({
            "app.py": "import service\n",
            "other.py": "import service\n",
            "service.py": "",
        })

        self.assertEqual(
            graph.dependents_of("service.py"),
            ("app.py", "other.py"),
        )

    def test_self_dependency_excluded(self):

        graph = self.graph({
            "app.py": "import app\n",
        })

        self.assertEqual(
            graph.edge_count,
            0,
        )

        self.assertEqual(
            graph.references[0].status,
            "local",
        )

    def test_multiple_import_aliases(self):

        graph = self.graph({
            "app.py":
                "import service as s, utils as u\n",
            "service.py": "",
            "utils.py": "",
        })

        self.assertEqual(
            graph.dependencies_of("app.py"),
            ("service.py", "utils.py"),
        )

    def test_import_limit(self):

        analyzer = DependencyAnalyzer(
            max_imports=1
        )

        modules = [
            self.module(
                "app.py",
                "import a\nimport b\n",
            ),
        ]

        with self.assertRaises(
            RepositoryLimitError
        ):

            analyzer.build(modules)

    def test_invalid_relative_import(self):

        graph = self.graph({
            "app.py": "from .utils import run\n",
            "utils.py": "",
        })

        self.assertEqual(
            graph.references[0].status,
            "unresolved",
        )

        self.assertEqual(
            graph.edge_count,
            0,
        )

    def test_duplicate_module_path(self):

        modules = [
            self.module("app.py"),
            self.module("app.py"),
        ]

        with self.assertRaises(ValueError):

            self.analyzer.build(modules)


if __name__ == "__main__":
    unittest.main()
