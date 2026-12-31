import unittest

from pydantic import ValidationError

from ai_engine.bug_localization.schemas import (
    BugReport,
    StackFrame,
)


class TestBugSchemas(unittest.TestCase):

    def make_report(self, **changes):

        data = {
            "title": "Division error",
            "description": "Division by zero in calculator.",
        }

        data.update(changes)

        return BugReport(**data)

    def test_valid_bug_report(self):

        report = self.make_report()

        self.assertEqual(
            report.title,
            "Division error"
        )

        self.assertEqual(
            report.language,
            "python"
        )

    def test_optional_traceback(self):

        report = self.make_report()

        self.assertIsNone(report.traceback)

    def test_traceback_formatting_preserved(self):

        traceback = (
            'Traceback (most recent call last):\n'
            '  File "calculator.py", line 5, in divide\n'
            '    return a / b\n'
            'ZeroDivisionError: division by zero\n'
        )

        report = self.make_report(
            traceback=traceback
        )

        self.assertEqual(
            report.traceback,
            traceback
        )

    def test_blank_title_rejected(self):

        with self.assertRaises(ValidationError):

            self.make_report(title="   ")

    def test_blank_description_rejected(self):

        with self.assertRaises(ValidationError):

            self.make_report(description="  ")

    def test_blank_traceback_rejected(self):

        with self.assertRaises(ValidationError):

            self.make_report(traceback=" \n ")

    def test_unsupported_language_rejected(self):

        with self.assertRaises(ValidationError):

            self.make_report(language="java")

    def test_title_limit(self):

        with self.assertRaises(ValidationError):

            self.make_report(title="a" * 201)

    def test_description_limit(self):

        with self.assertRaises(ValidationError):

            self.make_report(
                description="a" * 6001
            )

    def test_traceback_limit(self):

        with self.assertRaises(ValidationError):

            self.make_report(
                traceback="a" * 16001
            )

    def test_unexpected_field_rejected(self):

        with self.assertRaises(ValidationError):

            self.make_report(
                repository_path="/etc"
            )

    def test_immutable_report(self):

        report = self.make_report()

        with self.assertRaises(ValidationError):

            report.title = "Modified"

    def test_private_content_not_in_repr(self):

        report = self.make_report(
            description="DEMO_PRIVATE_DESCRIPTION",
            traceback="DEMO_PRIVATE_TRACEBACK"
        )

        representation = repr(report)

        self.assertNotIn(
            "DEMO_PRIVATE_DESCRIPTION",
            representation
        )

        self.assertNotIn(
            "DEMO_PRIVATE_TRACEBACK",
            representation
        )

    def test_valid_stack_frame(self):

        frame = StackFrame(
            reported_path="calculator.py",
            line_number=5,
            function_name="divide"
        )

        self.assertEqual(frame.line_number, 5)

        self.assertEqual(
            frame.function_name,
            "divide"
        )

    def test_invalid_line_number(self):

        for number in (0, -1, "5"):

            with self.subTest(number=number):

                with self.assertRaises(ValidationError):

                    StackFrame(
                        reported_path="calculator.py",
                        line_number=number
                    )

    def test_control_character_rejected(self):

        with self.assertRaises(ValidationError):

            StackFrame(
                reported_path="invalid\x00.py",
                line_number=1
            )


if __name__ == "__main__":

    unittest.main()
