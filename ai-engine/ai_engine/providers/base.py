from abc import ABC, abstractmethod

from ai_engine.schemas import ChatMessage, ChatResult


class BaseModelProvider(ABC):

    @abstractmethod
    def chat(
        self,
        messages: list[ChatMessage]
    ) -> ChatResult:
        pass