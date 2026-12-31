from repair_api import build_repair_router
from repository_api import build_repository_router
from patch_api import build_patch_router
from bug_localization_api import build_bug_localization_router
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from pydantic import BaseModel, Field, field_validator

from conversation_api import build_conversation_router
from system_prompt import SYSTEM_PROMPT

from ai_engine.schemas import ChatMessage, ChatResult
from ai_engine.providers.ollama import OllamaProvider
from ai_engine.exceptions import ProviderError


# Initialize FastAPI application

app = FastAPI(
    title="NeuroRepair AI Engine",
    description="Local AI engine integration API",
    version="0.1.0"
)


# Initialize AI model provider

provider = OllamaProvider()


# Privacy-safe validation error handler

@app.exception_handler(RequestValidationError)
async def validation_error_handler(request, exc):

    return JSONResponse(
        status_code=422,
        content={
            "detail": {
                "code": "INVALID_REQUEST",
                "message": "Please provide a valid message."
            }
        }
    )


# Request validation schema

class ChatRequest(BaseModel):

    message: str = Field(
        min_length=1,
        max_length=3000
    )

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError("Message cannot be empty.")

        return value


# Home endpoint

@app.get("/")
def home():

    return {
        "service": "NeuroRepair AI Engine",
        "version": "0.1.0",
        "mode": "local-development"
    }


# Health endpoint

@app.get("/health")
def health():

    return {
        "status": "ok"
    }


# AI Chat endpoint

@app.post("/api/chat", response_model=ChatResult)
def chat(request: ChatRequest):

    messages = [
        ChatMessage(
            role="system",
            content=SYSTEM_PROMPT
        ),
        ChatMessage(
            role="user",
            content=request.message
        )
    ]

    try:

        result = provider.chat(messages)

        return result

    except ProviderError as error:

        status_map = {
            "REQUEST_TIMEOUT": 504,
            "SERVER_UNAVAILABLE": 503,
            "MODEL_OR_ENDPOINT_NOT_FOUND": 503
        }

        status_code = status_map.get(
            error.code,
            502
        )

        raise HTTPException(
            status_code=status_code,
            detail={
                "code": error.code,
                "message": str(error)
            }
        ) from None


# Register Conversation API router
# This must remain outside all functions.

app.include_router(
    build_conversation_router(provider)
)


from project_api import build_project_router
import atexit

from ai_engine.repository.registry_config import (
    create_project_registry,
)

project_registry = create_project_registry()

atexit.register(project_registry.close)

app.include_router(
    build_repository_router(provider, project_registry)
)

app.include_router(
    build_bug_localization_router(provider, project_registry)
)

app.include_router(
    build_patch_router(provider, project_registry)
)

app.include_router(build_repair_router(provider))


app.include_router(
    build_project_router(project_registry)
)
