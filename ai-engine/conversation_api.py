
import os
import secrets

from contextlib import asynccontextmanager
from threading import Lock
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    Header,
    HTTPException,
    Response,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from system_prompt import SYSTEM_PROMPT

from ai_engine.schemas import ChatResult
from ai_engine.exceptions import ProviderError
from ai_engine.providers.base import BaseModelProvider

from ai_engine.conversation.schemas import Conversation
from ai_engine.conversation.store import InMemoryConversationStore
from ai_engine.conversation.manager import ConversationManager
from ai_engine.conversation.context_manager import ContextManager
from ai_engine.conversation.prompt_builder import PromptBuilder
from ai_engine.conversation.service import ConversationService
from ai_engine.streaming.provider import OllamaStreamingProvider
from ai_engine.streaming.service import StreamingConversationService
from ai_engine.streaming.sse import ClosingStreamingResponse, stream_sse

from ai_engine.conversation.cleanup import (
    memory_cleanup_lifespan,
)

from ai_engine.conversation.exceptions import (
    ConversationNotFoundError,
    ConversationCapacityError,
    ContextBudgetError,
)


# Request schema for creating a conversation

class CreateConversationRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    temporary: bool = False


# Request schema for conversation chat

class ConversationChatRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    message: str = Field(
        min_length=1,
        max_length=3000
    )

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:

        if not value.strip():
            raise ValueError("Message cannot be empty.")

        return value


# Local development access protection

def require_lab_token(
    response: Response,
    token: str | None = Header(
        default=None,
        alias="X-NeuroRepair-Lab-Token"
    ),
):
    """Protect local development conversation endpoints."""

    expected_token = os.getenv(
        "NEUROREPAIR_LAB_TOKEN"
    )

    if not expected_token:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "LAB_TOKEN_NOT_CONFIGURED",
                "message": "Local access token is not configured."
            }
        )

    if token is None or not secrets.compare_digest(
        token.encode("utf-8"),
        expected_token.encode("utf-8")
    ):
        raise HTTPException(
            status_code=401,
            detail={
                "code": "UNAUTHORIZED",
                "message": "Invalid or missing access token."
            }
        )

    response.headers["Cache-Control"] = "no-store"


# Build Conversation API router

def build_conversation_router(
    provider: BaseModelProvider,
    *,
    store: InMemoryConversationStore | None = None,
    cleanup_interval_seconds: float = 30,
) -> APIRouter:
    """Build conversation routes and background cleanup lifecycle."""

    # Initialize or reuse the conversation store

    if store is None:

        store = InMemoryConversationStore()

    # Background cleanup lifespan

    @asynccontextmanager
    async def lifespan(app):

        async with memory_cleanup_lifespan(
            store=store,
            interval_seconds=cleanup_interval_seconds
        ):
            yield

    # Initialize API router

    router = APIRouter(
        prefix="/api/conversations",
        tags=["Conversations"],
        dependencies=[Depends(require_lab_token)],
        lifespan=lifespan,
    )

    # Initialize conversation components

    manager = ConversationManager(store)

    builder = PromptBuilder(
        ContextManager(),
        SYSTEM_PROMPT
    )

    shared_turn_lock = Lock()

    service = ConversationService(
        manager=manager,
        prompt_builder=builder,
        provider=provider,
        turn_lock=shared_turn_lock,
    )

    streaming_service = StreamingConversationService(
        manager=manager,
        prompt_builder=builder,
        provider=OllamaStreamingProvider(),
        turn_lock=shared_turn_lock,
    )

    # Endpoint 1: Create conversation

    @router.post(
        "",
        response_model=Conversation,
        status_code=201
    )
    def create_conversation(
        request: CreateConversationRequest,
    ):

        try:

            return manager.create_conversation(
                temporary=request.temporary
            )

        except ConversationCapacityError:

            raise HTTPException(
                status_code=409,
                detail={
                    "code": "CONVERSATION_LIMIT",
                    "message": "Conversation storage limit reached."
                }
            )

    # Endpoint 2: Retrieve conversation

    @router.get(
        "/{conversation_id}",
        response_model=Conversation
    )
    def get_conversation(conversation_id: UUID):

        try:

            return manager.get_conversation(
                conversation_id
            )

        except ConversationNotFoundError:

            raise HTTPException(
                status_code=404,
                detail={
                    "code": "CONVERSATION_NOT_FOUND",
                    "message": "Conversation not found."
                }
            )

    # Endpoint 3: Memory-aware AI conversation

    @router.post(
        "/{conversation_id}/chat",
        response_model=ChatResult
    )
    def conversation_chat(
        conversation_id: UUID,
        request: ConversationChatRequest,
    ):

        try:

            return service.chat(
                conversation_id=conversation_id,
                user_message=request.message
            )

        except ConversationNotFoundError:

            raise HTTPException(
                status_code=404,
                detail={
                    "code": "CONVERSATION_NOT_FOUND",
                    "message": "Conversation not found."
                }
            )

        except ContextBudgetError:

            raise HTTPException(
                status_code=422,
                detail={
                    "code": "CONTEXT_BUDGET_EXCEEDED",
                    "message": "The request exceeds the context budget."
                }
            )

        except ConversationCapacityError:

            raise HTTPException(
                status_code=409,
                detail={
                    "code": "CONVERSATION_LIMIT",
                    "message": "Conversation capacity reached."
                }
            )

        except ProviderError as error:

            status_codes = {
                "CONVERSATION_BUSY": 409,
                "REQUEST_TIMEOUT": 504,
                "SERVER_UNAVAILABLE": 503,
                "MODEL_OR_ENDPOINT_NOT_FOUND": 503,
            }

            raise HTTPException(
                status_code=status_codes.get(
                    error.code, 502
                ),
                detail={
                    "code": error.code,
                    "message": "Unable to generate an AI response."
                }
            )

    # Streaming conversation endpoint

    @router.post(
        "/{conversation_id}/chat/stream",
        response_class=ClosingStreamingResponse,
    )
    def conversation_stream(
        conversation_id: UUID,
        request: ConversationChatRequest,
    ):

        try:

            manager.get_conversation(
                conversation_id
            )

        except ConversationNotFoundError:

            raise HTTPException(
                status_code=404,
                detail={
                    "code": "CONVERSATION_NOT_FOUND",
                    "message": "Conversation not found."
                }
            )

        stream = streaming_service.stream_chat(
            conversation_id=conversation_id,
            user_message=request.message,
        )

        return ClosingStreamingResponse(
            stream_sse(stream),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-store",
                "X-Accel-Buffering": "no",
            },
        )

    # Endpoint 4: Delete conversation

    @router.delete(
        "/{conversation_id}",
        status_code=204,
        response_class=Response
    )
    def delete_conversation(conversation_id: UUID):

        try:

            manager.delete_conversation(
                conversation_id
            )

            return Response(
                status_code=204,
                headers={
                    "Cache-Control": "no-store"
                }
            )

        except ConversationNotFoundError:

            raise HTTPException(
                status_code=404,
                detail={
                    "code": "CONVERSATION_NOT_FOUND",
                    "message": "Conversation not found."
                }
            )

    return router
