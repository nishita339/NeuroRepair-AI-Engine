
# NeuroRepair Conversation Management Engine

## Version

Development checkpoint: v0.2.0
Status: Local prototype implemented and tested.

## Overview

The Conversation Management Engine extends the
NeuroRepair local AI engine with multi-turn conversations,
temporary memory, context selection, prompt construction,
conversation lifecycle management and protected local APIs.

## Technology Stack

- Python 3.12
- Ollama
- Qwen2.5 7B Instruct Q4_K_M
- HTTPX
- Pydantic
- FastAPI
- Uvicorn
- Asyncio
- Python threading
- unittest
- Git

## Architecture

HTTP Client
    -> FastAPI
    -> Conversation Service
    -> Conversation Manager
    -> Context Manager
    -> Prompt Builder
    -> Ollama Provider
    -> Qwen Model

Conversation storage is managed through an in-memory store.

## Implemented Features

- Unique conversation identifiers
- Validated user and assistant messages
- Multi-turn conversation history
- In-memory conversation storage
- Conversation creation and deletion
- Recent complete-turn context selection
- Approximate token budget management
- Structured prompt construction
- Configurable maximum output tokens
- Truncated response detection
- Model provider error handling
- Local development access token
- Privacy-safe validation responses
- Normal and temporary conversation expiry
- Automatic background cleanup
- Local conversation API endpoints
- Real HTTP smoke testing

## Default Configuration

- Context length: 4096 tokens
- Maximum output: 1024 tokens
- Safety margin: 128 tokens
- Estimated input budget: 2944 tokens
- Maximum conversations: 100
- Maximum messages per conversation: 40
- Normal conversation idle TTL: 3600 seconds
- Temporary conversation absolute TTL: 900 seconds
- Background cleanup interval: 30 seconds

## API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | / | Service information |
| GET | /health | Health check |
| POST | /api/chat | Stateless chat |
| POST | /api/conversations | Create conversation |
| GET | /api/conversations/{id} | Retrieve conversation |
| POST | /api/conversations/{id}/chat | Multi-turn chat |
| DELETE | /api/conversations/{id} | Delete conversation |

Conversation endpoints require the local development
access token in the X-NeuroRepair-Lab-Token header.

The original stateless endpoints do not implement
production authentication.

## Automated Testing

Test command:

    python -m unittest discover -s tests -v

Verified results:

- Provider tests: 11/11
- Original API tests: 9/9
- Conversation schema tests: 6/6
- Memory store tests: 6/6
- Conversation manager tests: 8/8
- Context manager tests: 8/8
- Prompt builder tests: 6/6
- Conversation service tests: 6/6
- Conversation API tests: 8/8
- Memory lifecycle tests: 8/8
- Background cleanup tests: 4/4

Total: 80/80 automated tests passed.

## Real HTTP Verification

Run:

    python scripts/smoke_http.py

Verified checks:

1. Health endpoint: HTTP 200
2. Unauthorized access: HTTP 401
3. Conversation creation: HTTP 201
4. Actual local multi-turn AI inference
5. Conversation history retrieval
6. Conversation deletion: HTTP 204
7. Access after deletion: HTTP 404

The smoke-test server starts and shuts down automatically.

## Observed Local Performance

Hardware: NVIDIA RTX 4060 with 8 GB VRAM.

Live Silver Falcon memory test:

- First response: approximately 0.934 seconds
- Follow-up response: approximately 0.148 seconds

These measurements represent individual short-answer
requests, not a comprehensive performance benchmark.

## Privacy and Security

- Conversation records are stored in process memory.
- Expired conversations are removed from application storage.
- Temporary conversations have an absolute lifetime.
- Logs do not intentionally contain raw chat messages.
- A development access token protects conversation routes.
- The HTTP smoke test generates its token at runtime.
- The local service must not be exposed to the internet.

## Current Limitations

- No production authentication or individual user ownership.
- No persistent conversation database.
- No production tenant isolation.
- Token consumption estimation is approximate.
- Context selection uses recency rather than semantic relevance.
- Truncated model outputs are rejected in this prototype.
- Memory deletion is not secure physical memory erasure.
- No distributed concurrency or multi-worker shared memory.
- No streaming responses.
- No comprehensive multilingual or hallucination benchmark.
- Main backend and frontend integration are pending.
- Starlette TestClient dependency deprecation requires review.

## Future Development

- Streaming AI inference
- Intelligent request routing
- Research assistance
- Document intelligence and RAG
- Multimodal processing
- Repository and ZIP project analysis
- Neuro-symbolic fault localization
- Minimal patch generation
- Sandboxed execution verification
- Model evaluation and fine-tuning

## Repository

Shared NeuroRepair integration repository:

https://github.com/Monikajangid5396/NeuroRepair

Local prototype integration must be reviewed before
merging into the shared project.
