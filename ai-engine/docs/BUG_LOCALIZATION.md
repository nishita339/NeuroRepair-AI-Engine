# NeuroRepair Bug Localization Engine

Development milestone: v0.5.0

## Implemented features

- Validated bug reports
- Python traceback parsing
- Error and function extraction
- BM25 file and symbol retrieval
- Stack-frame-to-source matching
- Suspicious file ranking
- Suspicious function ranking
- Static dependency evidence
- Optional bounded Git commit-history scoring
- Hybrid ranking
- Optional local LLM explanation with source citations
- Protected localization API

## Endpoint

POST /api/repository/localize

The repository root is configured on the server.

Client-supplied repository paths are rejected.

The API returns ranked suspected files and functions,
optional Git history evidence and an optional explanation.

Ranking scores are heuristic, not probabilities.

The diagnosis_verified field remains false because
automated execution verification is not implemented.

## Experimental results

Initial automated suite: 303 tests passed.

Route uniqueness regression test has been added.

The controlled synthetic benchmark contains four small
bug examples, evaluated with and without traceback input.

Observed file-level and function-level Top-1, Top-5
and mean reciprocal rank: 1.0 in both configurations.

These results are limited to simple synthetic examples
and do not establish real-world fault localization accuracy.

The initial real-model smoke test correctly localized
calculator.py and divide. The explanation system abstained
rather than produce a cited diagnosis.

## Verification commands

python -m unittest discover -s tests -v

python -m scripts.benchmark_localization

python -u -m scripts.smoke_localization

python -u -m scripts.smoke_localization_http

## Limitations

- Python repositories only.
- Static dependencies are incomplete.
- Traceback paths and reported line numbers are untrusted.
- Stack frames may describe symptoms rather than root causes.
- Git history scoring is a simple commit-frequency heuristic.
- No advanced Git blame analysis.
- Optional LLM explanations may abstain or be inaccurate.
- No automated patch generation or execution verification.
- Research evaluation on realistic repositories is pending.
- Production authentication and user isolation are pending.

## Next development milestone

v0.6.0: constrained AI patch generation.

## Final HTTP Verification

Automated regression tests: 304/304 passed.

Unique API route and OpenAPI operation checks passed.

The real Uvicorn HTTP smoke test returned a cited
explanation for the controlled division-by-zero example.

Model input tokens: 224

Model output tokens: 131

Observed model response time: 5.373 seconds.

Source file integrity was preserved.

This explanation remains an unverified diagnosis.
Execution-based repair verification is pending.
