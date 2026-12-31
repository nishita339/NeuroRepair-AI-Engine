import unittest

from types import SimpleNamespace
from unittest.mock import Mock, patch

from ai_engine.repository.assistant import RepositoryAssistant

from ai_engine.repository.reasoning_audit import (
    audit_numeric_claims,
    MAX_CLAIMS,
)


ADDITION = (
    "def calculate(a, b):\n"
    "    return a + b\n"
)

MULTIPLICATION = (
    "def calculate(a, b):\n"
    "    return a * b\n"
)


def chunk(path, source):

    return SimpleNamespace(
        relative_path=path,
        start_line=1,
        end_line=2,
        reason="symbol",
        content=source.rstrip("\n"),
    )


class ReasoningAuditTests(unittest.TestCase):

    def setUp(self):

        self.index = Mock()

        self.documents = {
            "addition.py": SimpleNamespace(
                content=ADDITION
            ),
            "multiplication.py": SimpleNamespace(
                content=MULTIPLICATION
            ),
        }

        self.index.get_document.side_effect = (
            self.documents.get
        )

        self.chunks = (
            chunk("addition.py", ADDITION),
            chunk("multiplication.py", MULTIPLICATION),
        )

    def audit(self, answer):

        return audit_numeric_claims(
            answer,
            self.chunks,
            self.index,
        )

    def test_correct_claim_supported(self):

        result = self.audit(
            "Numeric claim: calculate(2,3) = 5 [E1]"
        )[0]

        self.assertEqual(result.status, "supported")
        self.assertEqual(result.actual, 5)

    def test_incorrect_claim_contradicted(self):

        result = self.audit(
            "Numeric claim: calculate(2,3) = 6 [E1]"
        )[0]

        self.assertEqual(result.status, "contradicted")
        self.assertEqual(result.actual, 5)

    def test_same_function_name_uses_cited_file(self):

        result = self.audit(
            "Numeric claim: calculate(2,3) = 6 [E2]"
        )[0]

        self.assertEqual(result.status, "supported")

        self.index.get_document.assert_called_once_with(
            "multiplication.py"
        )

    def test_arithmetic_scope_distinguished(self):

        result = self.audit(
            "Numeric claim: 200 - 20 = 180 [E1]"
        )[0]

        self.assertEqual(result.scope, "arithmetic")
        self.assertEqual(result.status, "supported")

        self.index.get_document.assert_not_called()

    def test_unknown_evidence_never_resolves_source(self):

        results = self.audit(
            "Numeric claim: calculate(2,3) = 5 [E9]"
        )

        self.assertEqual(results, ())

        self.index.get_document.assert_not_called()

    def test_incomplete_function_evidence(self):

        evidence = chunk("addition.py", ADDITION)

        evidence.end_line = 1
        evidence.content = "def calculate(a, b):"

        result = audit_numeric_claims(
            "Numeric claim: calculate(2,3) = 5 [E1]",
            (evidence,),
            self.index,
        )[0]

        self.assertEqual(result.status, "inconclusive")

        self.assertEqual(
            result.reason,
            "incomplete_function_evidence",
        )

    def test_source_chunk_mismatch_rejected(self):

        evidence = chunk(
            "addition.py",
            MULTIPLICATION,
        )

        result = audit_numeric_claims(
            "Numeric claim: calculate(2,3) = 5 [E1]",
            (evidence,),
            self.index,
        )[0]

        self.assertEqual(result.status, "inconclusive")

        self.assertEqual(
            result.reason,
            "source_evidence_mismatch",
        )

    def test_fenced_examples_not_treated_as_claims(self):

        results = self.audit(
            "```\n"
            "Numeric claim: calculate(2,3) = 5 [E1]\n"
            "```"
        )

        self.assertEqual(results, ())

    def test_duplicate_claims_checked_once(self):

        line = "Numeric claim: calculate(2,3) = 5 [E1]"

        results = self.audit(
            "\n".join([line, line])
        )

        self.assertEqual(len(results), 1)

    def test_numeric_claim_budget_bounded(self):

        answer = "\n".join(
            f"Numeric claim: {i} + 1 = {i + 1} [E1]"
            for i in range(MAX_CLAIMS + 5)
        )

        results = self.audit(answer)

        self.assertEqual(
            len(results),
            MAX_CLAIMS,
        )

    def test_natural_language_not_declared_verified(self):

        results = self.audit(
            "The calculate function is correct. [E1]"
        )

        self.assertEqual(results, ())

    def test_repository_assistant_attaches_audit(self):

        provider = Mock()

        provider.chat.return_value = SimpleNamespace(
            done=True,
            done_reason="stop",
            answer=(
                "Numeric claim: "
                "calculate(2,3) = 6 [E1]"
            ),
        )

        assistant = RepositoryAssistant(
            index=self.index,
            provider=provider,
        )

        selection = SimpleNamespace(
            chunks=(self.chunks[0],),
            rendered_bytes=100,
        )

        with (
            patch(
                "ai_engine.repository.assistant.AdaptiveContextPruner"
            ) as pruner,

            patch.object(
                assistant._builder,
                "build",
                return_value=[],
            ),

            patch(
                "ai_engine.repository.assistant.review_simple_arithmetic",
                return_value=None,
            ),
        ):

            pruner.return_value.select.return_value = (
                selection
            )

            result = assistant.ask(
                "Explain this numeric calculation."
            )

        self.assertEqual(
            len(result.numeric_claim_checks),
            1,
        )

        self.assertEqual(
            result.numeric_claim_checks[0].status,
            "contradicted",
        )

        self.assertEqual(
            result.numeric_claim_checks[0].actual,
            5,
        )


if __name__ == "__main__":
    unittest.main()
