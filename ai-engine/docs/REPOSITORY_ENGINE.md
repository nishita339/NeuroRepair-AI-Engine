
# NeuroRepair Repository Intelligence Engine

## Version

Development milestone: v0.4.0

Status: Verified local development prototype

## 1. Overview

The Repository Intelligence Engine enables NeuroRepair
to analyse Python repositories and generate evidence-based
answers using a locally hosted language model.

The system retrieves relevant source code instead of
sending the complete repository to the language model.

## 2. Objectives

- Repository-aware artificial intelligence
- Reduced source context volume
- Evidence-based repository analysis
- Local model inference
- Read-only source code analysis
- Resource-bounded repository processing
- Foundation for automated bug localization

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12 |
| API framework | FastAPI |
| Application server | Uvicorn |
| Source parsing | Python AST |
| Repository indexing | SQLite |
| Full-text retrieval | SQLite FTS5 |
| Lexical ranking | BM25 |
| Dependency analysis | Static Python imports |
| Context pruning | Hybrid lexical and dependency retrieval |
| Model runtime | Ollama |
| Language model | Qwen 2.5 7B Instruct Q4_K_M |
| Testing | Python unittest and HTTPX |
| Version control | Git |

## 4. Processing Pipeline

Repository
    -> Repository Scanner
    -> Safe Source Reader
    -> AST Parser
    -> Symbol Extraction
    -> Dependency Graph
    -> In-Memory SQLite Index
    -> BM25 Search
    -> Adaptive Context Pruning
    -> Repository Prompt Construction
    -> Local Language Model
    -> Evidence-Based Answer

## 5. Implemented Modules

### Repository Scanner

Discovers eligible Python source files while excluding
hidden directories, sensitive filenames, dependency
directories, symbolic links and unsupported files.

### Source Reader

Reads bounded source files with path validation,
encoding detection, formatting preservation and
SHA-256 fingerprints.

### AST Parser

Parses Python source without importing or executing
repository code.

### Symbol Extraction

Extracts classes, functions, methods, qualified names,
arguments and source line ranges.

### Dependency Analysis

Constructs a static dependency graph from Python imports.

Supports forward and reverse dependency retrieval.

### Repository Index

Maintains an in-memory SQLite index for files,
symbols, dependencies and full-text retrieval.

### Full-Text Search

Uses SQLite FTS5 and BM25 ranking to retrieve relevant
files and symbols.

### Adaptive Context Pruning

Combines lexical retrieval, symbol retrieval and
dependency relationships to select bounded context.

### Repository Assistant

Constructs repository-aware prompts and generates
answers containing evidence citations.

Unknown evidence identifiers are rejected.

When no relevant evidence is retrieved, the system
returns an insufficient-evidence response without
calling the language model.

### Repository Analysis Service

Orchestrates repository scanning, parsing, indexing,
retrieval and answer generation.

The in-memory index is rebuilt for each analysis
request and closed when analysis finishes.

## 6. API Contract

Endpoint:

    POST /api/repository/analyze

Required header:

    X-NeuroRepair-Lab-Token

Server environment variables:

    NEUROREPAIR_LAB_TOKEN
    NEUROREPAIR_REPOSITORY_ROOT

The repository root must be explicitly configured
by the server operator.

The API does not accept client-supplied filesystem paths.

Example request:

    {
        "question": "What does the health function return?"
    }

Response fields:

- answer
- evidence
- cited_evidence_ids
- context_bytes
- selected_context_budget
- metrics

Evidence metadata includes:

- evidence_id
- relative_path
- start_line
- end_line
- reason

Model metrics include:

- model
- input_tokens
- output_tokens
- total_time

Metrics may be null when no model call is required.

## 7. Resource Limits

| Resource | Current Limit |
|---|---|
| Repository files per analysis | 256 |
| Individual source file size | 256 KiB |
| Aggregate source size | 8 MiB |
| Aggregate AST nodes | 400,000 |
| Question length | 1,000 characters |
| Default pruning budget | 2,400 bytes |
| Model context length | 4,096 tokens |
| Maximum generation length | 1,024 tokens |
| Context safety margin | 128 tokens |

These limits are initial local-development settings,
not measured maximum hardware capacities.

## 8. Privacy and Security

- Local Ollama inference
- Request-scoped in-memory repository indexing
- Token-protected repository API
- Server-configured repository root
- Source access restrictions
- Bounded repository processing
- Sanitized API errors
- No automatic repository code execution
- No automatic source code modifications
- No-store headers on successful protected responses

Repository code and comments are treated as untrusted
input during model prompt construction.

These measures do not establish production security
or complete protection against prompt injection.

## 9. Verification Results

Verification date: 25 December 2026

Automated tests:

    256/256 passed

Repository API tests:

    11/11 passed

Real repository-aware AI test:

    Passed

Real API test using TestClient:

    Passed

Real Uvicorn HTTP smoke test:

    8/8 checks passed

The HTTP smoke test verified:

- Server health
- Missing token rejection
- Invalid token rejection
- Arbitrary path rejection
- Real AI repository analysis
- Insufficient evidence handling
- Validation input privacy
- Tested source file integrity

## 10. Experimental Observations

### Repository-Aware AI Experiment

Indexed Python files: 74

Indexed symbols: 532

Selected context: 1,753 bytes

Actual model input: 662 tokens

Actual model output: 27 tokens

The model correctly identified the health function
response from api_server.py and cited relevant evidence.

### Adaptive Context Pruning Experiment

Original repository source size: 292,373 bytes

Selected context across three sample queries:
approximately 2,342 to 2,384 bytes.

Observed source-volume reduction:
approximately 99.18% to 99.20%.

This measures selected source-context volume reduction.
It does not independently establish equivalent token
cost reduction, retrieval accuracy or repair accuracy.

### Real HTTP Smoke Test

Test repository: Controlled temporary Python fixture.

Selected context: 92 bytes

Input tokens: 188

Output tokens: 24

Observed model response time: approximately 0.829 seconds.

This measurement is specific to the tested request
and model state. It is not a general latency benchmark.

## 11. Running Tests

Run the complete automated test suite:

    python -m unittest discover -s tests -v

Start the local model server:

    sudo systemctl start ollama

Run the repository HTTP smoke test:

    python -u scripts/smoke_repository_http.py

## 12. Current Limitations

- Python source repositories only.
- Static imports do not capture all runtime dependencies.
- AST parsing does not establish program correctness.
- Evidence ID validation does not verify factual entailment.
- Model answers may contain inaccurate interpretations.
- Context budgeting uses approximate token estimation.
- Prompt-injection protection is incomplete.
- Sensitive filename filtering is not full secret detection.
- In-memory storage does not guarantee secure erasure.
- Repository index rebuilding increases request overhead.
- Repository analysis concurrency control is process-local.
- Large repository performance is not yet benchmarked.
- Production authentication and user isolation are pending.
- ZIP upload and GitHub ingestion are pending.
- Frontend and shared backend integration are pending.
- Bug localization and automated repair are not implemented.

## 13. Future Development

The repository intelligence engine provides the
foundation for:

1. Bug report analysis
2. Stack trace parsing
3. Fault localization
4. Git history-aware context retrieval
5. Suspicious function ranking
6. Minimal patch generation
7. Sandboxed execution
8. Automated repair verification
9. Cost and accuracy evaluation
10. Research benchmarking and ablation studies
