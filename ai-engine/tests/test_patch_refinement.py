import hashlib
import json
import unittest

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx

from ai_engine.providers.ollama import OllamaProvider
from ai_engine.config import TEMPERATURE

from ai_engine.repository.project_registry import ProjectRegistry
from ai_engine.repository.scanner import RepositoryScanner
from ai_engine.repository.reader import SourceReader
from ai_engine.repository.parser import PythonASTParser
from ai_engine.repository.symbol_extractor import SymbolExtractor

from ai_engine.patch_generation.service import PatchProposal

from ai_engine.patch_generation.validator import (
    validate_patch,
)

from ai_engine.patch_generation.refinement import (
    refine_project_patch,
    REFINEMENT_RESPONSE_SCHEMA,
)

from ai_engine.sandbox.behavioral import NumericCase

from ai_engine.sandbox.project_behavior import (
    verify_project_proposal,
)

from ai_engine.sandbox.repair_feedback import (
    build_repair_feedback,
)

from ai_engine.sandbox.adaptive_repair import (
    run_adaptive_repair,
    candidate_identity,
)


SOURCE = (
    "def discount(price, percent):\n"
    "    return price - percent\n"
)

WRONG = (
    "    return price * (1 - percent / 200)\n"
)

CORRECT = (
    "    return price * (1 - percent / 100)\n"
)

CASES = (
    NumericCase((200, 20), 160),
    NumericCase((500, 10), 450),
    NumericCase((800, 0), 800),
)


class PatchRefinementTests(unittest.TestCase):

    def setUp(self):

        self.registry = ProjectRegistry()
        self.addCleanup(self.registry.close)

        project = self.registry.register(
            "Refinement test",
            [("shared.py", SOURCE.encode())],
        )

        self.root = self.registry.root_for_analysis(
            project.repository_id
        )

        inventory = RepositoryScanner(
            max_files=128
        ).scan(str(self.root))

        document = SourceReader().read_file(
            str(self.root),
            inventory.files[0],
        )

        symbols = SymbolExtractor().extract(
            PythonASTParser().parse(document)
        )

        target = next(
            symbol for symbol in symbols.symbols
            if symbol.name == "discount"
        )

        self.target = target

        self.proposal = self.make_proposal(WRONG)

        self.feedback = build_repair_feedback(
            CASES,
            verify_project_proposal(
                self.root,
                self.proposal,
                CASES,
            ),
        )

        self.assertIsNotNone(self.feedback)

        self.provider = Mock()

        self.answer({
            "replacement": CORRECT,
        })

    def make_proposal(self, replacement):

        patch = validate_patch(
            source=SOURCE,
            relative_path="shared.py",
            name=self.target.name,
            definition_line=self.target.definition_line,
            column_offset=self.target.column_offset,
            replacement=replacement,
        )

        return PatchProposal(
            status="proposed",
            reason="Test candidate.",
            relative_path="shared.py",
            source_sha256=hashlib.sha256(
                SOURCE.encode()
            ).hexdigest(),
            symbol_id=self.target.symbol_id,
            target_function="discount",
            body_start_line=patch.body_start_line,
            body_end_line=patch.body_end_line,
            replacement=patch.replacement,
            diff=patch.diff,
            changed_lines=patch.changed_lines,
            syntax_valid=True,
            execution_verified=False,
        )

    def answer(self, payload):

        self.provider.chat.return_value = SimpleNamespace(
            answer=json.dumps(payload),
            done=True,
            done_reason="stop",
        )

    def refine(self):

        return refine_project_patch(
            self.provider,
            self.root,
            self.proposal,
            self.feedback,
        )

    def test_refined_candidate_passes_behavior(self):

        refined = self.refine()

        self.assertEqual(refined.status, "proposed")

        result = verify_project_proposal(
            self.root,
            refined,
            CASES,
        )

        self.assertEqual(result.status, "behavior_passed")
        self.provider.chat.assert_called_once()

    def test_original_identity_preserved(self):

        refined = self.refine()

        self.assertEqual(
            candidate_identity(refined),
            candidate_identity(self.proposal),
        )

    def test_original_source_bytes_preserved(self):

        self.refine()

        self.assertEqual(
            (self.root / "shared.py").read_bytes(),
            SOURCE.encode(),
        )

    def test_tampered_feedback_rejected(self):

        invalid = replace(
            self.feedback,
            failed_count=0,
        )

        result = refine_project_patch(
            self.provider,
            self.root,
            self.proposal,
            invalid,
        )

        self.assertEqual(result.status, "rejected")
        self.provider.chat.assert_not_called()

    def test_wrong_source_fingerprint_rejected(self):

        proposal = replace(
            self.proposal,
            source_sha256="a" * 64,
        )

        result = refine_project_patch(
            self.provider,
            self.root,
            proposal,
            self.feedback,
        )

        self.assertEqual(result.status, "rejected")
        self.provider.chat.assert_not_called()

    def test_model_abstention_preserved(self):

        self.answer({"abstain": True})

        result = self.refine()

        self.assertEqual(result.status, "abstained")
        self.provider.chat.assert_called_once()

    def test_incomplete_response_rejected(self):

        self.provider.chat.return_value.done = False

        result = self.refine()

        self.assertEqual(result.status, "rejected")
        self.provider.chat.assert_called_once()

    def test_invalid_json_no_format_retry(self):

        self.provider.chat.return_value.answer = "invalid"

        result = self.refine()

        self.assertEqual(result.status, "rejected")
        self.provider.chat.assert_called_once()

    def test_wrong_json_key_rejected_with_clear_reason(self):

        self.answer({
            "replacement_body": CORRECT,
        })

        result = self.refine()

        self.assertEqual(result.status, "rejected")
        self.assertEqual(
            result.reason,
            "Model did not return the required replacement JSON.",
        )
        self.provider.chat.assert_called_once()

    def test_repeated_candidate_not_accepted(self):

        self.answer({
            "replacement": WRONG,
        })

        def verify(candidate, cases):

            return verify_project_proposal(
                self.root,
                candidate,
                cases,
            )

        def refine(candidate, feedback):

            return refine_project_patch(
                self.provider,
                self.root,
                candidate,
                feedback,
            )

        result = run_adaptive_repair(
            self.proposal,
            CASES,
            verify,
            refine,
        )

        self.assertEqual(
            result.status, "duplicate_candidate"
        )
        self.assertFalse(result.behavior_checks_passed)

    def test_compact_feedback_keeps_all_cases(self):

        self.refine()

        messages = str(
            self.provider.chat.call_args.args[0]
        )

        self.assertIn("behavioral_cases", messages)
        self.assertIn("previous_actual", messages)
        self.assertIn("previous_passed", messages)
        self.assertIn("800", messages)

    def test_invalid_python_rejected(self):

        self.answer({
            "replacement": "    return (\n"
        })

        result = self.refine()

        self.assertEqual(result.status, "rejected")

    def test_already_successful_candidate_not_refined(self):

        result = refine_project_patch(
            self.provider,
            self.root,
            self.make_proposal(CORRECT),
            self.feedback,
        )

        self.assertEqual(result.status, "rejected")
        self.provider.chat.assert_not_called()

    def test_controller_and_refinement_integration(self):

        def verify(candidate, cases):

            return verify_project_proposal(
                self.root,
                candidate,
                cases,
            )

        def refine(candidate, feedback):

            return refine_project_patch(
                self.provider,
                self.root,
                candidate,
                feedback,
            )

        result = run_adaptive_repair(
            self.proposal,
            CASES,
            verify,
            refine,
        )

        self.assertEqual(result.status, "behavior_passed")
        self.assertEqual(len(result.attempts), 2)
        self.assertEqual(result.refinement_requests, 1)
        self.assertFalse(result.execution_verified)
        self.assertFalse(result.applied)

        self.provider.chat.assert_called_once()

    def test_cross_project_source_rejected(self):

        other = self.registry.register(
            "Other project",
            [
                (
                    "shared.py",
                    SOURCE.replace(
                        "price - percent",
                        "price + percent",
                    ).encode(),
                ),
            ],
        )

        result = refine_project_patch(
            self.provider,
            self.registry.root_for_analysis(
                other.repository_id
            ),
            self.proposal,
            self.feedback,
        )

        self.assertEqual(result.status, "rejected")
        self.provider.chat.assert_not_called()


    def ollama_response(self, answer):

        return httpx.Response(
            200,
            request=httpx.Request(
                "POST",
                "http://localhost:11434/api/chat",
            ),
            json={
                "message": {"content": answer},
                "model": "local-test-model",
                "prompt_eval_count": 100,
                "eval_count": 30,
                "total_duration": 1000000,
                "load_duration": 100000,
                "eval_duration": 500000,
                "done": True,
                "done_reason": "stop",
            },
        )

    def test_structured_ollama_refinement(self):

        self.provider = OllamaProvider()

        response = self.ollama_response(
            json.dumps({"replacement": CORRECT})
        )

        with patch(
            "ai_engine.providers.ollama.httpx.post",
            return_value=response,
        ) as post:

            refined = self.refine()

        post.assert_called_once()

        payload = post.call_args.kwargs["json"]

        self.assertEqual(
            payload["format"],
            REFINEMENT_RESPONSE_SCHEMA,
        )

        self.assertEqual(
            payload["options"]["temperature"],
            0,
        )

        self.assertFalse(payload["stream"])

        self.assertEqual(refined.status, "proposed")

        result = verify_project_proposal(
            self.root,
            refined,
            CASES,
        )

        self.assertEqual(result.status, "behavior_passed")

    def test_structured_response_still_validated(self):

        self.provider = OllamaProvider()

        response = self.ollama_response(
            json.dumps({"replacement_body": CORRECT})
        )

        with patch(
            "ai_engine.providers.ollama.httpx.post",
            return_value=response,
        ) as post:

            result = self.refine()

        post.assert_called_once()

        self.assertEqual(result.status, "rejected")

        self.assertEqual(
            result.reason,
            "Model did not return the required replacement JSON.",
        )

    def test_structured_abstention_preserved(self):

        self.provider = OllamaProvider()

        response = self.ollama_response(
            '{"abstain":true}'
        )

        with patch(
            "ai_engine.providers.ollama.httpx.post",
            return_value=response,
        ) as post:

            result = self.refine()

        post.assert_called_once()

        self.assertEqual(result.status, "abstained")

    def test_normal_ollama_chat_unchanged(self):

        response = self.ollama_response("Normal response")

        with patch(
            "ai_engine.providers.ollama.httpx.post",
            return_value=response,
        ) as post:

            result = OllamaProvider().chat([])

        post.assert_called_once()

        payload = post.call_args.kwargs["json"]

        self.assertNotIn("format", payload)

        self.assertEqual(
            payload["options"]["temperature"],
            TEMPERATURE,
        )

        self.assertEqual(
            result.answer,
            "Normal response",
        )


if __name__ == "__main__":
    unittest.main()
