from dataclasses import dataclass, field

from ai_engine.bug_localization.schemas import BugReport

from ai_engine.bug_localization.traceback_parser import (
    TracebackEvidence,
    TracebackParser,
)


@dataclass(frozen=True, slots=True)
class BugEvidence:

    query: str = field(repr=False)

    traceback: TracebackEvidence = field(repr=False)


class BugEvidenceExtractor:

    MAX_QUERY_LENGTH = 1000

    def extract(self, report: BugReport) -> BugEvidence:

        parsed = TracebackParser().parse(
            report.traceback
        )

        parts = [report.title]

        if parsed.exception_type:
            parts.append(parsed.exception_type)

        # Prefer the deepest reported stack frames.
        for frame in reversed(parsed.frames[-8:]):

            if frame.function_name:
                parts.append(frame.function_name)

            filename = (
                frame.reported_path
                .replace("\\", "/")
                .rsplit("/", 1)[-1]
            )

            parts.append(filename)

        parts.append(report.description)

        query = " ".join(parts)

        return BugEvidence(
            query=query[:self.MAX_QUERY_LENGTH],
            traceback=parsed,
        )
