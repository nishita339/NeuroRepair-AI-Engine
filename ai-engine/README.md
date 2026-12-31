# NeuroRepair AI Engine

## Overview

NeuroRepair AI Engine is a modular local language model
integration system developed using Python, Ollama,
HTTPX, Pydantic and FastAPI.

## Technology Stack

- Python 3.12.3
- Ollama 0.40.26
- Qwen2.5 7B Instruct Q4_K_M
- HTTPX 0.29.0
- Pydantic 2.14.4
- FastAPI 0.168.4
- Uvicorn 0.58.0

## Hardware Used

- Intel Core i7-13620H
- NVIDIA RTX 4060
- 8 GB VRAM
- 16 GB RAM
- WSL2 Ubuntu 24.04.3 LTS

## Current Features

- Local LLM inference
- General question answering
- Basic multilingual responses
- System prompt configuration
- Modular model provider interface
- Request and response validation
- Error handling
- Timeout management
- Token consumption measurement
- Inference speed measurement
- Local FastAPI integration

## Installation

Create a Python virtual environment:

    python3 -m venv .venv

Activate the environment:

    source .venv/bin/activate

Install required dependencies:

    python -m pip install -r requirements.txt

Install Ollama using its official Linux instructions.

Download the model:

    ollama pull qwen2.5:7b-instruct-q4_K_M

## Run AI Engine

    python run_engine.py

## Run Local API Server

    python -m uvicorn api_server:app --host 127.0.0.1 --port 8001

## API Documentation

http://localhost:8001/docs

## API Endpoints

- GET / - Service information
- GET /health - API liveness
- POST /api/chat - Generate AI response

## Request Example

    {
        "message": "What is machine learning?"
    }

## Architecture

Client -> FastAPI -> AI Engine -> Ollama -> Qwen Model

## Privacy

The current prototype uses a locally hosted AI model.
Do not submit sensitive personal data or credentials.

## Current Limitations

- No production authentication
- No persistent conversation memory
- No streaming responses
- Multilingual accuracy requires further evaluation
- No automated code execution or repair verification
- No production-grade privacy enforcement
- Main backend integration is pending

## Development Status

Initial local AI engine prototype completed.
Further integration and testing are in progress.

## Automated Testing

Run all automated tests:

    python -m unittest discover -s tests -v

Verified test results:

- Provider unit tests: 8/8 passed
- API integration tests: 9/9 passed
- Total: 17/17 passed
- Errors: 0
- Failures: 0

Provider and API tests use mocked responses.
These tests do not establish language model accuracy
or correctness of generated code.


## Development Milestone v0.2.0

The NeuroRepair Conversation Management prototype is
implemented and verified locally.

### Completed

- Real multi-turn AI conversations
- In-memory conversation management
- Context budget management
- Structured prompt construction
- Output generation limit enforcement
- Local protected conversation APIs
- Conversation expiry and temporary chat lifecycle
- Automatic background memory cleanup

### Verification

- Automated tests: 80/80 passed
- Real HTTP smoke test: Passed
- Local model memory recall test: Passed
- Conversation deletion verification: Passed
- Configuration consistency: Passed

Run all automated tests:

    python -m unittest discover -s tests -v

Run the real HTTP smoke test:

    python scripts/smoke_http.py

### Detailed Documentation

See [Conversation Engine Documentation](docs/CONVERSATION_ENGINE.md).

### Status

This is a tested local development prototype.
Production authentication, user isolation, persistent
storage, frontend integration and advanced AI repair
capabilities are not yet implemented.


## Development Milestone v0.3.0

The NeuroRepair Streaming Response Engine has been
implemented and verified locally.

### Completed

- Real-time AI response streaming
- Structured SSE events
- Multi-turn streaming conversations
- Shared normal and streaming conversation history
- Shared concurrency control
- Privacy-safe streaming errors
- Partial-response protection
- HTTP disconnect and recovery verification

### Verification

- Automated tests: 128/128 passed
- Real HTTP streaming smoke test: Passed
- Multi-turn model context recall: Passed
- HTTP disconnect test with simulated provider: Passed
- Generator cleanup and lock release: Passed

Run automated tests:

    python -m unittest discover -s tests -v

Run real HTTP streaming testing:

    python -u scripts/smoke_streaming_http.py

Run HTTP disconnect testing:

    python -u -m scripts.smoke_streaming_disconnect

### Documentation

See [Streaming Engine Documentation](docs/STREAMING_ENGINE.md).

### Status

This is a verified local development prototype.
Production authentication, persistent storage, actual
frontend integration, repository intelligence and advanced
execution-verified AI repair are pending.


## Development Milestone v0.4.0

The NeuroRepair Repository Intelligence prototype
has been implemented and verified locally.

### Implemented Features

- Python repository scanning
- Bounded source reading
- AST-based code analysis
- Function and class symbol extraction
- Static dependency graph construction
- In-memory SQLite repository indexing
- FTS5 and BM25 retrieval
- Adaptive repository context pruning
- Evidence-based AI answers
- Protected repository analysis API
- Read-only repository analysis
- Real HTTP integration testing

### Verification Results

- Automated tests: 256/256 passed
- Repository API tests: 11/11 passed
- Real repository-aware AI test: Passed
- Repository HTTP smoke test: 8/8 checks passed

### Repository Analysis Endpoint

    POST /api/repository/analyze

### Run Automated Tests

    python -m unittest discover -s tests -v

### Run Real HTTP Smoke Test

    python -u scripts/smoke_repository_http.py

### Detailed Documentation

See [Repository Intelligence Documentation](docs/REPOSITORY_ENGINE.md).

### Current Status

Local AI inference, conversation management,
streaming responses and Python repository intelligence
are implemented and verified as development prototypes.

Bug localization, patch generation, execution
verification, production security and frontend
integration remain under development.

## Development Milestone v0.5.0

The Bug Localization prototype provides:

- Bug report validation
- Python traceback analysis
- Suspicious file and function ranking
- Dependency-aware localization
- Optional Git history scoring
- Optional evidence-based AI explanations
- Protected bug localization API

Endpoint:

    POST /api/repository/localize

See [Bug Localization Documentation](docs/BUG_LOCALIZATION.md).

Ranking results are hypotheses, not verified diagnoses.


## Development Milestone v0.6.0

Constrained AI patch generation is implemented.

Features:
- Single-function patch proposals
- Unified diffs
- Source fingerprints
- Static AST and compilation validation
- Protected patch generation API

Verification: 316 automated tests passed.

See [Patch Generation Documentation](docs/PATCH_GENERATION.md).


## Core AI Repair Engine v0.8.0

The local NeuroRepair prototype combines:

- Ollama-based AI inference
- Multi-turn conversation management
- Streaming responses
- Repository indexing and dependency analysis
- Evidence-driven bug localization
- Constrained minimal patch generation
- Docker execution verification
- End-to-end protected repair API

The repair endpoint returns verification evidence
without automatically modifying source repositories.

See docs/AUTOMATED_REPAIR.md for details.
