import hashlib
import unittest

from ai_engine.repository.schemas import (
    SourceDocument,
)

from ai_engine.repository.parser import (
    PythonASTParser,
)

from ai_engine.repository.symbol_extractor import (
    SymbolExtractor,
)

from ai_engine.repository.exceptions import (
    RepositoryLimitError,
)


class TestSymbolExtractor(unittest.TestCase):

    def setUp(self):

        self.parser = PythonASTParser()

        self.extractor = SymbolExtractor()

    def parse(self, content):

        raw = content.encode("utf-8")

        document = SourceDocument(
            relative_path="example.py",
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

    def extract(self, content):

        return self.extractor.extract(
            self.parse(content)
        )

    def test_top_level_function(self):

        index = self.extract(
            "def add(a, b):\n"
            "    return a + b\n"
        )

        self.assertEqual(
            index.symbol_count,
            1,
        )

        symbol = index.symbols[0]

        self.assertEqual(symbol.name, "add")
        self.assertEqual(symbol.kind, "function")

        self.assertEqual(
            symbol.arguments,
            ("a", "b"),
        )

        self.assertIsNone(symbol.parent)

    def test_class_and_methods(self):

        index = self.extract(
            "class Calculator:\n"
            "    def add(self, a, b):\n"
            "        return a + b\n"
            "    def subtract(self, a, b):\n"
            "        return a - b\n"
        )

        self.assertEqual(index.class_count, 1)
        self.assertEqual(index.method_count, 2)

        names = [
            symbol.qualified_name
            for symbol in index.symbols
        ]

        self.assertEqual(
            names,
            [
                "Calculator",
                "Calculator.add",
                "Calculator.subtract",
            ],
        )

    def test_nested_function(self):

        index = self.extract(
            "def outer():\n"
            "    def inner():\n"
            "        return 1\n"
            "    return inner()\n"
        )

        self.assertEqual(
            index.symbols[1].qualified_name,
            "outer.<locals>.inner",
        )

        self.assertEqual(
            index.symbols[1].parent,
            "outer",
        )

    def test_nested_class(self):

        index = self.extract(
            "class Outer:\n"
            "    class Inner:\n"
            "        pass\n"
        )

        self.assertEqual(
            index.class_count,
            2,
        )

        self.assertEqual(
            index.symbols[1].qualified_name,
            "Outer.Inner",
        )

    def test_async_function(self):

        index = self.extract(
            "async def fetch():\n"
            "    return 1\n"
        )

        self.assertTrue(
            index.symbols[0].is_async
        )

    def test_async_method(self):

        index = self.extract(
            "class Client:\n"
            "    async def fetch(self):\n"
            "        return 1\n"
        )

        symbol = index.symbols[1]

        self.assertEqual(
            symbol.kind,
            "method",
        )

        self.assertTrue(symbol.is_async)

    def test_decorator_line_range(self):

        index = self.extract(
            "@decorator\n"
            "def example():\n"
            "    return True\n"
        )

        symbol = index.symbols[0]

        self.assertEqual(
            symbol.start_line,
            1,
        )

        self.assertEqual(
            symbol.definition_line,
            2,
        )

        self.assertEqual(
            symbol.end_line,
            3,
        )

        self.assertEqual(
            symbol.decorator_count,
            1,
        )

    def test_argument_types(self):

        index = self.extract(
            "def example(a, /, b, *args, c, **kwargs):\n"
            "    pass\n"
        )

        self.assertEqual(
            index.symbols[0].arguments,
            ("a", "b", "args", "c", "kwargs"),
        )

    def test_duplicate_names_different_classes(self):

        index = self.extract(
            "class A:\n"
            "    def save(self):\n"
            "        pass\n"
            "class B:\n"
            "    def save(self):\n"
            "        pass\n"
        )

        methods = [
            symbol
            for symbol in index.symbols
            if symbol.kind == "method"
        ]

        self.assertEqual(
            [
                symbol.qualified_name
                for symbol in methods
            ],
            ["A.save", "B.save"],
        )

        self.assertNotEqual(
            methods[0].symbol_id,
            methods[1].symbol_id,
        )

    def test_redefined_function_distinct_ids(self):

        index = self.extract(
            "def example():\n"
            "    pass\n"
            "def example():\n"
            "    pass\n"
        )

        self.assertEqual(
            index.symbol_count,
            2,
        )

        self.assertNotEqual(
            index.symbols[0].symbol_id,
            index.symbols[1].symbol_id,
        )

    def test_symbol_id_deterministic(self):

        content = (
            "def example():\n"
            "    return 1\n"
        )

        first = self.extract(content)
        second = self.extract(content)

        self.assertEqual(
            first.symbols[0].symbol_id,
            second.symbols[0].symbol_id,
        )

    def test_conditional_definition(self):

        index = self.extract(
            "if True:\n"
            "    def conditional():\n"
            "        pass\n"
        )

        self.assertEqual(
            index.symbols[0].qualified_name,
            "conditional",
        )

        self.assertIsNone(
            index.symbols[0].parent
        )

    def test_empty_symbol_index(self):

        index = self.extract(
            "x = 1\n"
        )

        self.assertEqual(
            index.symbol_count,
            0,
        )

    def test_symbol_limit(self):

        extractor = SymbolExtractor(
            max_symbols=1
        )

        parsed = self.parse(
            "def first():\n"
            "    pass\n"
            "def second():\n"
            "    pass\n"
        )

        with self.assertRaises(
            RepositoryLimitError
        ):

            extractor.extract(parsed)


if __name__ == "__main__":
    unittest.main()
