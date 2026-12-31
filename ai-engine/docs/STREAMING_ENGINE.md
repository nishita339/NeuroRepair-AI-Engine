# NeuroRepair Streaming Response Engine

## Milestone

Version: v0.3.0

Status: Locally verified development prototype

## Overview

The NeuroRepair Streaming Response Engine enables real-time
AI response delivery through Server-Sent Events (SSE).

It integrates local LLM inference, structured response
events, context management, conversation memory, concurrency
control and privacy-aware error handling.

## Technology Stack

- Python 3.12
- FastAPI
- Uvicorn
- HTTPX
- AnyIO
- Pydantic
- Ollama
- Qwen 2.5 7B Instruct Q4_K_M
- NVIDIA RTX 4060 8 GB GPU
- WSL2 Ubuntu
- Python unittest

## Implemented Features

- Real-time LLM response streaming
- NDJSON response parsing
- Structured delta and completion events
- Complete response assembly
- First-chunk latency measurement
- Token usage tracking
- Output token limit enforcement
- Multi-turn conversational context
- Shared normal and streaming conversation history
- Shared memory-aware generation lock
- Fail-fast busy request handling
- Privacy-safe error events
- Incomplete response rejection
- Generator resource cleanup
- Temporary conversation lifecycle
- Protected local SSE endpoints

## API Endpoint

POST /api/conversations/{conversation_id}/chat/stream

Request headers:

    Content-Type: application/json
    X-NeuroRepair-Lab-Token: <local-development-token>

Request body:

    {"message": "Explain Python."}

Response content type:

    text/event-stream

## Event Types

### Delta

Contains a piece of generated text.

    event: delta
    data: {"type":"delta","content":"Python"}

### Completed

Contains the complete response and generation metrics.

The successful conversation turn is recorded before
the completion event is emitted.

### Error

Contains a controlled error code and a privacy-safe message.

Errors occurring after response streaming starts are
delivered through SSE rather than a new HTTP status code.

## Architecture

HTTP client
    |
FastAPI SSE endpoint
    |
Streaming Conversation Service
    |
Shared concurrency control
    |
Conversation Manager and Prompt Builder
    |
Ollama Streaming Provider
    |
Local Qwen LLM

## Memory Safety

Only successfully completed conversation turns are saved.

Provider failures, incomplete generation and cancellation
before completion do not persist partial turns.

Conversation history is maintained in memory and is lost
when the application process restarts.

## Test Results

Verified on December 25, 2026.

- Automated tests: 128/128 passed
- Real HTTP streaming smoke test: Passed
- Real model multi-turn recall: Passed
- Shared concurrency tests: Passed
- HTTP disconnect smoke test: Passed
- Partial messages saved after cancellation: 0
- Recovery after disconnect: Passed
- Clean application shutdown: Passed

## Observed HTTP Performance

Hardware: NVIDIA RTX 4060 8 GB

Local model: qwen2.5:7b-instruct-q4_K_M

First request, cold model:

- First text chunk: 11.285 seconds
- Total HTTP response time: 11.517 seconds
- Input tokens: 336
- Output tokens: 11

Second request, warm model:

- First text chunk: 0.079 seconds
- Total HTTP response time: 0.166 seconds
- Input tokens: 369
- Output tokens: 5

These measurements are observations from two short requests,
not a comprehensive model performance benchmark.

## Run Automated Tests

    python -m unittest discover -s tests -v

## Run Real HTTP Streaming Smoke Test

Ensure Ollama is running.

    sudo systemctl start ollama

    python -u scripts/smoke_streaming_http.py

## Run HTTP Disconnect Smoke Test

    python -u -m scripts.smoke_streaming_disconnect

The disconnect test uses a real HTTP server and a simulated
slow AI provider for deterministic cancellation verification.

## Known Limitations

- Local development prototype, not production infrastructure.
- Conversation memory is process-local and non-persistent.
- Local token protection is not production authentication.
- Tenant isolation and persistent storage are not implemented.
- The shared generation lock covers memory-aware requests,
  not the separate stateless chat endpoint.
- HTTP disconnect behavior was verified using a simulated
  slow provider; immediate cancellation of real Ollama
  inference has not been established.
- Synchronous upstream reads may delay cancellation.
- Context token estimation is approximate.
- Frontend integration remains pending.
- Repository analysis and execution-verified repair
  remain future development milestones.

The v0.3.0 Git tag identifies the development milestone.
Existing API version metadata remains unchanged.

## Proposed Next Milestone

Repository Intelligence Engine:

- Safe repository ingestion
- Python AST parsing
- Source code indexing
- Dependency graph construction
- Function and class extraction
- Relevant context retrieval
- Adaptive context pruning
