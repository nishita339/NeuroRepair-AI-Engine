# NeuroRepair AI Engine

A local neuro-symbolic research engine for evidence-grounded
Python bug localization, constrained patch generation, and
behavioral repair verification.

## Research objective

Improve the reliability of small language models for software
maintenance through structural code analysis, symbolic
reasoning and independently checked repair feedback.

## Core capabilities

- AST-based fault localization
- Repository context pruning
- Evidence-grounded code reasoning
- Local Qwen 2.5 7B integration through Ollama
- Function-body-constrained patch generation
- Restricted numeric behavioral verification
- Requirement-driven test case extraction
- Scope-aware repair generation
- Symbolic normalization of numeric expressions
- Failure-guided adaptive repair
- Candidate provenance and source integrity tracking
- Reproducible synthetic repair benchmarks

## Technology stack

- Python
- FastAPI
- Python AST
- Ollama
- Qwen 2.5 7B
- Pydantic
- Restricted symbolic interpretation
- Unittest
- JSON and CSV experiment reporting

## Benchmark results

The V2 synthetic dataset contains 30 tasks, comprising
24 repair tasks and six controls.

The dataset contains 120 visible and 120 separate held-out
numeric examples.

| Strategy | Held-out repairs | Success rate |
|---|---:|---:|
| General AI | 14/24 | 58.33% |
| Scope-aware AI | 10/24 | 41.67% |
| Normalized AI | 15/24 | 62.50% |
| Adaptive neural | 16/24 | 66.67% |
| Full neuro-symbolic | 16/24 | 66.67% |

Symbolic normalization recovered five additional tasks
relative to scope-aware generation without additional
logical model requests.

These are synthetic benchmark results, not measurements
of general real-world legacy repository repair accuracy.

One infrastructure failure and two visible-only hybrid
repairs were recorded. The benchmark was resumed after
an interrupted run.

## Safety boundaries

- No arbitrary imported source execution.
- Original source fingerprints are preserved.
- Candidate patches are independently checked.
- Unsupported behavior is reported as inconclusive.
- Behavioral verification is not equivalent to Docker
  execution verification.
- No automatic application of patches.

## Project organization

- ai-engine/ — AI and symbolic reasoning implementation
- benchmarks/ — Frozen datasets and evaluation tools
- SOURCE_ATTRIBUTION.txt — Original project reference

## Validation

The source project checkpoint passed 717 AI Engine tests.

The personal repository must also pass its standalone
regression checks before publication.

## Attribution

This research-focused source snapshot is derived from
the collaborative NeuroRepair project.

Original repository:
https://github.com/Monikajangid5396/NeuroRepair

See SOURCE_ATTRIBUTION.txt for the original branch and
commit fingerprint.

This repository preserves acknowledgement of the team
project and does not claim sole authorship of shared code.

## Docker Deployment

### Requirements

- Docker Desktop and Docker Compose
- Host-installed Ollama
- Qwen 2.5 7B Instruct Q4_K_M
- Host networking enabled when applicable

### Validated Environment

- Python 3.12
- NVIDIA RTX 4060 GPU
- 717 passing regression tests
- 42 benchmark tasks
- 312 numeric examples
- Docker image approximately 347 MB

### Usage

Start host Ollama before deployment.

Set NEUROREPAIR_LAB_TOKEN to a randomly generated session token.

Start: `docker compose up -d --build --wait`

Stop: `docker compose down`

Health: http://localhost:18001/health

Swagger: http://localhost:18001/docs

Use the same shell and token when stopping the service.

### Security and Limitations

- Non-root container execution.
- Localhost-bound API.
- Temporary project storage.
- Cloud inference disabled.
- No automatic patch application.
- Restricted numeric behavioral verification.
- Host networking is intended for trusted local development.
- Base image and system packages are not immutable-pinned.

## Independent Real-World Research Evaluation

- 50 selected BugsInPy bugs across 10 Python projects.
- 550 real-world localization strategy evaluations.
- 30 independent holdout tasks.
- 797 passing regression tests.
- 42 synthetic repair tasks and 312 numeric examples.
- 73.33% holdout file Top-1 accuracy for the proposed hybrid.
- 0.8389 holdout file MRR@10 for the proposed hybrid.
- Local Qwen 2.5 7B inference on NVIDIA RTX 4060.

The original engine achieved 16.67% holdout file Top-1.
The proposed hybrid achieved 73.33%. Test-guided lexical
retrieval achieved the same Top-1 and a slightly higher
MRR@10 of 0.8444.

Function-level localization and large-repository support
remain limitations. Real-world localization does not
establish successful real-world patch repair.

### Research artifacts

- [Independent results and methodology](benchmarks/realworld_localization_holdout/README.md)
- [Frozen protocol](benchmarks/realworld_localization_holdout/protocol.json)
- [Statistical reproduction](benchmarks/realworld_localization_holdout/analyze_results.py)
- [Development benchmark](benchmarks/realworld_localization_pilot/)

Recompute the recorded metrics using:

    python3 benchmarks/realworld_localization_holdout/analyze_results.py

The optional bootstrap analysis requires NumPy 2.3.5
and the --bootstrap command-line flag.
